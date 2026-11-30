"""
Queue behaviour through the real orchestrator path.

`test_queue.py` pins the queue data structure. These tests pin the thing the
user actually asked for: two tabs can both enqueue, the second waits for the
backend rather than corrupting the first, and completing one starts the next.
"""

from tests.fixtures.kits import inert_kit_expander, inert_pins
import pytest
from unittest.mock import AsyncMock, Mock, patch

from src.features.generation.queue import QueuedGeneration
from src.features.generation.scheduling import FAIR, SchedulingPolicy
from src.features.generation.status_tracker import GenerationState


@pytest.fixture(autouse=True)
def _bind_form_passthrough():
    """See tests/core/generation/test_orchestrator.py::_bind_form_passthrough."""
    from src.features.forms.binding import BoundForm

    def _passthrough(preset_template, mode, form_name, raw_form_data, user_id, storage_dir=None, field_overrides=None):
        return BoundForm(values=dict(raw_form_data or {}), form_name=form_name or 'custom', coercions=[], stripped=[])

    with patch('src.features.generation.orchestrator.bind_form', side_effect=_passthrough):
        yield


@pytest.fixture
def backends():
    """A native backend and a comfy backend, each idle."""
    def _backend(backend_id, engine):
        b = Mock()
        b.backend_id = backend_id
        b.name = backend_id
        b.engine = engine
        b.start_generation = AsyncMock()
        b.cancel_generation = AsyncMock(return_value=True)
        return b

    return {
        'native': _backend('native_1', 'native'),
        'comfy': _backend('comfy_1', 'comfyui'),
    }


@pytest.fixture
def orchestrator(backends):
    from src.features.backends.backend_registry import BackendRegistry
    from src.features.generation.orchestrator import GenerationOrchestrator
    from src.features.generation.pipeline_builder import BuiltPipeline, PipelineBuilder

    def _build_pipeline(*, form_data=None, **_kwargs):
        # A `model_loader/*` pipe carrying whatever form_data this build was
        # called with, so `_resolve_model_key`'s enqueue-time build sees any
        # `model:<id>` reference a test's request.form_data sets up, exactly
        # as a real preset's loader pipe would surface it in its config.
        return BuiltPipeline(
            generation_id='x',
            preset_id='p',
            preset_template=Mock(version='1.0.0'),
            pipes=[
                {'name': 'generator', 'enabled': True, 'config': {}},
                {'name': 'model_loader/x', 'enabled': True, 'config': dict(form_data or {})},
            ],
        )

    builder = Mock(spec=PipelineBuilder)
    builder.build_pipeline = Mock(side_effect=_build_pipeline)

    registry = Mock(spec=BackendRegistry)
    registry.select_backend_for_generation = Mock(
        side_effect=lambda engine, **kw: backends['native'] if engine == 'native' else backends['comfy']
    )
    registry.get_backend = Mock(side_effect=lambda bid: next(
        (b for b in backends.values() if b.backend_id == bid), None
    ))

    loader = Mock()
    preset = Mock()
    preset.engine = 'native'
    loader.load_preset_by_id = Mock(return_value=preset)

    processor = Mock()
    processor.process_output = AsyncMock(return_value={'processed': True})

    return GenerationOrchestrator(
        pipeline_builder=builder,
        backend_registry=registry,
        connection_hub=Mock(),
        settings=Mock(),
        output_processor=processor,
        preset_template_loader=loader, kit_expander=inert_kit_expander(), backend_pins=inert_pins(),
    )


def _request(tab_id, preset_id='p'):
    r = Mock()
    r.preset_id = preset_id
    r.form_data = {'steps': 20}
    r.prompt = 'x'
    r.negative_prompt = ''
    r.prompts = None
    r.prompt_state = None
    r.mode = 'txt2img'
    r.backend_id = None
    r.tag_ids = None
    r.segments = None
    r.tab_id = tab_id
    return r


@pytest.fixture
def repo():
    with patch('src.features.generation.orchestrator.generation_repo') as mock_repo, \
         patch('src.features.generation.status_tracker.generation_repo', mock_repo):
        mock_repo.create = Mock()
        mock_repo.update_status = Mock()
        mock_repo.get_by_id = Mock(return_value=None)
        yield mock_repo


async def _start(orchestrator, tab, gen_id):
    with patch('src.features.generation.orchestrator.generate_ulid', return_value=gen_id):
        return await orchestrator.start_generation(_request(tab), 'user_1')


@pytest.mark.asyncio
class TestQueueingThroughTheOrchestrator:
    async def test_a_second_generation_on_a_busy_backend_waits(self, orchestrator, backends, repo):
        first = await _start(orchestrator, 'tab_a', 'gen_1')
        second = await _start(orchestrator, 'tab_b', 'gen_2')

        assert first['status']['status'] == 'running'
        assert first['queue_position'] is None

        assert second['status']['status'] == 'pending'
        assert second['queue_position'] == 0

        # The crux: the busy backend was only ever driven once.
        assert backends['native'].start_generation.await_count == 1

    async def test_completing_the_first_dispatches_the_second(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')

        await orchestrator._handle_generation_completion('gen_1', None)

        assert backends['native'].start_generation.await_count == 2
        assert orchestrator.status_tracker.get('gen_2').state == GenerationState.RUNNING
        assert orchestrator.queue.position('gen_2') is None

    async def test_different_backends_run_in_parallel(self, orchestrator, backends, repo):
        native_preset, comfy_preset = Mock(engine='native'), Mock(engine='comfyui')
        orchestrator.preset_template_loader.load_preset_by_id = Mock(
            side_effect=lambda pid: native_preset if pid == 'p' else comfy_preset
        )

        await _start(orchestrator, 'tab_a', 'gen_1')
        with patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_2'):
            second = await orchestrator.start_generation(_request('tab_b', preset_id='comfy'), 'user_1')

        assert second['queue_position'] is None, "a different backend must not queue behind native"
        assert backends['native'].start_generation.await_count == 1
        assert backends['comfy'].start_generation.await_count == 1

    async def test_cancelling_a_queued_generation_never_reaches_the_backend(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')

        assert await orchestrator.cancel_generation('gen_2') is True

        # It never ran, so the backend must not be asked to cancel it - that is
        # what used to abort the *other* tab's generation.
        backends['native'].cancel_generation.assert_not_awaited()
        assert orchestrator.status_tracker.get('gen_2').state == GenerationState.CANCELLED
        assert orchestrator.queue.position('gen_2') is None

    async def test_cancelling_the_running_generation_goes_to_the_backend(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')

        assert await orchestrator.cancel_generation('gen_1') is True

        backends['native'].cancel_generation.assert_awaited_once_with('gen_1')

    async def test_a_cancelled_queued_generation_is_skipped_on_dispatch(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')
        await _start(orchestrator, 'tab_b', 'gen_3')

        await orchestrator.cancel_generation('gen_2')
        await orchestrator._handle_generation_completion('gen_1', None)

        # gen_3 runs, gen_2 stays dead.
        assert orchestrator.status_tracker.get('gen_3').state == GenerationState.RUNNING
        assert orchestrator.status_tracker.get('gen_2').state == GenerationState.CANCELLED

    async def test_clear_tab_queue_drops_only_that_tabs_pending_work(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')  # runs
        await _start(orchestrator, 'tab_b', 'gen_2')  # pending
        await _start(orchestrator, 'tab_a', 'gen_3')  # pending
        await _start(orchestrator, 'tab_b', 'gen_4')  # pending

        cleared = await orchestrator.clear_tab_queue('user_1', 'tab_b')

        assert sorted(cleared) == ['gen_2', 'gen_4']
        assert orchestrator.status_tracker.get('gen_3').state == GenerationState.PENDING
        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.RUNNING

    async def test_clear_tab_queue_leaves_the_running_generation_alone(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')

        cleared = await orchestrator.clear_tab_queue('user_1', 'tab_a')

        assert cleared == []
        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.RUNNING

    async def test_tab_id_is_persisted_on_the_generation_row(self, orchestrator, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')

        created = repo.create.call_args[0][0]
        assert created.tab_id == 'tab_a'

    async def test_queue_snapshot_is_scoped_to_the_calling_user(self, orchestrator, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        with patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_2'):
            await orchestrator.start_generation(_request('tab_x'), 'user_2')

        mine = orchestrator.get_queue_snapshot('user_1')
        theirs = orchestrator.get_queue_snapshot('user_2')

        assert [r['generation_id'] for r in mine['running']] == ['gen_1']
        assert mine['running'][0]['tab_id'] == 'tab_a'
        assert mine['pending'] == [], "user_1 must not see user_2's queued generation"
        assert [p['generation_id'] for p in theirs['pending']] == ['gen_2']

    async def test_all_queue_snapshot_lists_every_users_work_with_owners(self, orchestrator, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        with patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_2'):
            await orchestrator.start_generation(_request('tab_x'), 'user_2')

        snapshot = orchestrator.get_all_queue_snapshot()

        assert [r['generation_id'] for r in snapshot['running']] == ['gen_1']
        assert snapshot['running'][0]['user_id'] == 'user_1'
        assert snapshot['running'][0]['started_at'] is not None
        assert [p['generation_id'] for p in snapshot['pending']] == ['gen_2']
        assert snapshot['pending'][0]['user_id'] == 'user_2'
        assert snapshot['pending'][0]['queue_position'] == 0
        assert snapshot['pending'][0]['created_at'] is not None

    async def test_queue_update_is_published_for_pending_and_running(self, orchestrator, repo):
        seen = []
        orchestrator.set_queue_listener(AsyncMock(side_effect=lambda gid, msg: seen.append(msg)))

        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')

        running = [m for m in seen if m['status'] == 'running']
        pending = [m for m in seen if m['status'] == 'pending']

        assert running[0]['generation_id'] == 'gen_1'
        assert running[0]['queue_position'] is None
        assert {key: pending[-1][key] for key in (
            'type', 'generation_id', 'tab_id', 'status', 'queue_position',
        )} == {
            'type': 'queue_update',
            'generation_id': 'gen_2',
            'tab_id': 'tab_b',
            'status': 'pending',
            'queue_position': 0,
        }
        assert pending[-1]['queue_depth'] == 1
        assert pending[-1]['waiting_reason'] is None
        assert pending[-1]['admin_detail'] == {'backend_id': 'native_1', 'backend_name': 'native_1'}

    async def test_started_at_is_only_set_on_dispatch(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')

        # gen_2 is still queued: it has not started, so it has no start time and
        # its eventual duration must not include the wait.
        assert orchestrator.status_tracker.get('gen_1').started_at is not None
        assert orchestrator.status_tracker.get('gen_2').started_at is None

    async def test_enqueued_item_carries_the_forms_checkpoint_reference_as_its_key(
        self, orchestrator, backends, repo
    ):
        """The scheduling "fair" policy's model affinity keys off `model_key`,
        stamped at enqueue from the checkpoint-class `model:<id>` reference an
        active loader pipe's config carries (resolved via the model index) -
        see GenerationOrchestrator._resolve_model_key and
        src.features.generation.model_identity.resolve_model_identity."""
        from src.features.models.records import Model

        orchestrator._scheduling_policy_for = lambda backend_id: SchedulingPolicy(name=FAIR)
        request = _request('tab_a')
        request.form_data = {'checkpoint': 'model:sdxl-base', 'steps': 20}

        checkpoint = Model(id='sdxl-base', model_type='checkpoint', sha256='deadbeef')
        with patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy, patch(
            # Resolving `model:<id>` into a backend-native path needs an
            # availability row this test doesn't set up; irrelevant to what's
            # under test here, so pass the form through unchanged.
            'src.features.generation.orchestrator.resolve_form_model_refs',
            side_effect=lambda form_data, backend_id, locator=None: form_data,
        ), patch(
            'src.features.models.repository.model_repo.get_by_id', return_value=checkpoint
        ), patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_1'):
            await orchestrator.start_generation(request, 'user_1')

        assert spy.call_args.kwargs['model_key'] == 'deadbeef'

    async def test_fifo_submit_skips_model_key_resolution(self, orchestrator, backends, repo):
        with patch.object(orchestrator, '_resolve_model_key') as resolve, patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy:
            await _start(orchestrator, 'tab_a', 'gen_1')

        resolve.assert_not_called()
        orchestrator.pipeline_builder.build_pipeline.assert_called_once()
        assert spy.call_args.kwargs['model_key'] is None

    async def test_output_processing_uses_the_tracked_user_without_reloading_the_row(
        self, orchestrator, backends, repo
    ):
        from src.pipelines.outputs import TimerGenerationOutput

        await _start(orchestrator, 'tab_a', 'gen_1')
        repo.get_by_id.reset_mock()

        await orchestrator._handle_generation_output(
            'gen_1', TimerGenerationOutput(name='t', value=1.0), 'native', None
        )

        repo.get_by_id.assert_not_called()
        assert orchestrator.output_processor.process_output.await_args.args[2] == 'user_1'

    async def test_server_only_output_uses_the_tracked_user_without_reloading_the_row(
        self, orchestrator, backends, repo
    ):
        from src.features.generation.output_types import output_type_registry
        from src.pipelines.outputs import TimerGenerationOutput

        await _start(orchestrator, 'tab_a', 'gen_1')
        repo.get_by_id.reset_mock()

        with patch.object(output_type_registry, 'is_server_only', return_value=True):
            await orchestrator._handle_generation_output(
                'gen_1', TimerGenerationOutput(name='t', value=1.0), 'native', None
            )

        repo.get_by_id.assert_not_called()
        assert orchestrator.output_processor.process_output.await_args.args[2] == 'user_1'

    async def test_fair_submit_resolves_model_key(self, orchestrator, backends, repo):
        orchestrator._scheduling_policy_for = lambda backend_id: SchedulingPolicy(name=FAIR)
        with patch.object(orchestrator, '_resolve_model_key', return_value='k') as resolve, patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy:
            await _start(orchestrator, 'tab_a', 'gen_1')

        resolve.assert_called_once()
        assert spy.call_args.kwargs['model_key'] == 'k'

    async def test_enqueued_item_ignores_a_lora_reference_ahead_of_the_checkpoint(
        self, orchestrator, backends, repo
    ):
        """Field order says nothing about which reference is the checkpoint -
        a LoRA reference earlier in the form must never win over a checkpoint
        reference later in it."""
        from src.features.models.records import Model

        orchestrator._scheduling_policy_for = lambda backend_id: SchedulingPolicy(name=FAIR)
        request = _request('tab_a')
        request.form_data = {'lora': 'model:some-lora', 'checkpoint': 'model:sdxl-base', 'steps': 20}

        records = {
            'some-lora': Model(id='some-lora', model_type='lora', sha256='lorahash'),
            'sdxl-base': Model(id='sdxl-base', model_type='checkpoint', sha256='deadbeef'),
        }
        with patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy, patch(
            'src.features.generation.orchestrator.resolve_form_model_refs',
            side_effect=lambda form_data, backend_id, locator=None: form_data,
        ), patch(
            'src.features.models.repository.model_repo.get_by_id',
            side_effect=lambda model_id, **kw: records.get(model_id),
        ), patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_1'):
            await orchestrator.start_generation(request, 'user_1')

        assert spy.call_args.kwargs['model_key'] == 'deadbeef'

    async def test_enqueued_item_resolves_to_none_with_no_checkpoint_reference(
        self, orchestrator, backends, repo
    ):
        """No model picker at all, and (separately) a form whose only
        reference is auxiliary or unresolvable both disable affinity for the
        job rather than falling back to the preset id - two presets can
        target the same checkpoint, so the preset id would hide that."""
        with patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy:
            await _start(orchestrator, 'tab_a', 'gen_1')

        assert spy.call_args.kwargs['model_key'] is None

    async def test_enqueued_item_resolves_to_none_when_only_auxiliary_or_unresolvable_refs_exist(
        self, orchestrator, backends, repo
    ):
        from src.features.models.records import Model

        request = _request('tab_a')
        request.form_data = {'vae': 'model:some-vae', 'unknown': 'model:missing-id', 'steps': 20}

        records = {'some-vae': Model(id='some-vae', model_type='vae', sha256='vaehash')}
        with patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy, patch(
            'src.features.generation.orchestrator.resolve_form_model_refs',
            side_effect=lambda form_data, backend_id, locator=None: form_data,
        ), patch(
            'src.features.models.repository.model_repo.get_by_id',
            side_effect=lambda model_id, **kw: records.get(model_id),
        ), patch('src.features.generation.orchestrator.generate_ulid', return_value='gen_1'):
            await orchestrator.start_generation(request, 'user_1')

        assert spy.call_args.kwargs['model_key'] is None

    async def test_a_pipeline_build_failure_at_enqueue_disables_affinity_without_failing_the_generation(
        self, orchestrator, backends, repo
    ):
        """The enqueue-time pipeline build (model identity only) is best-
        effort: a failure there must not surface as a generation failure -
        the separate dispatch-time build (still called afterwards, with
        `generation_id` set) is what actually reports build errors."""
        from src.features.generation.pipeline_builder import BuiltPipeline

        def _build_pipeline(*, generation_id=None, **_kwargs):
            if generation_id is None:
                raise ValueError("boom")
            return BuiltPipeline(
                generation_id=generation_id,
                preset_id='p',
                preset_template=Mock(version='1.0.0'),
                pipes=[],
            )

        orchestrator.pipeline_builder.build_pipeline = Mock(side_effect=_build_pipeline)

        with patch(
            'src.features.generation.orchestrator.QueuedGeneration', side_effect=QueuedGeneration
        ) as spy:
            result = await _start(orchestrator, 'tab_a', 'gen_1')

        assert spy.call_args.kwargs['model_key'] is None
        assert result['status']['status'] == 'running'


@pytest.mark.asyncio
class TestCancellingARunningGeneration:
    async def test_a_backend_that_refuses_leaves_the_run_running(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        backends['native'].cancel_generation.return_value = False

        assert await orchestrator.cancel_generation('gen_1') is False

        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.RUNNING

    async def test_a_backend_that_raises_leaves_the_run_running(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        backends['native'].cancel_generation.side_effect = RuntimeError('boom')

        assert await orchestrator.cancel_generation('gen_1') is False

        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.RUNNING

    async def test_a_missing_backend_leaves_the_run_running(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        orchestrator._run_backends.clear()
        orchestrator.backend_registry.get_backend = Mock(return_value=None)

        assert await orchestrator.cancel_generation('gen_1') is False

        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.RUNNING

    async def test_a_confirmed_cancel_marks_the_run_cancelled(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')

        assert await orchestrator.cancel_generation('gen_1') is True

        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.CANCELLED

    async def test_a_refused_cancel_can_be_retried(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        backends['native'].cancel_generation.return_value = False
        assert await orchestrator.cancel_generation('gen_1') is False

        backends['native'].cancel_generation.return_value = True

        assert await orchestrator.cancel_generation('gen_1') is True

    async def test_cancel_reaches_the_backend_that_started_the_run_after_a_refresh(
        self, orchestrator, backends, repo
    ):
        started_on = backends['native']
        await _start(orchestrator, 'tab_a', 'gen_1')

        replacement = Mock()
        replacement.backend_id = started_on.backend_id
        replacement.name = started_on.name
        replacement.engine = started_on.engine
        replacement.cancel_generation = AsyncMock(return_value=False)
        backends['native'] = replacement

        assert await orchestrator.cancel_generation('gen_1') is True

        started_on.cancel_generation.assert_awaited_once_with('gen_1')
        replacement.cancel_generation.assert_not_awaited()

    async def test_the_run_record_is_dropped_on_completion(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        assert 'gen_1' in orchestrator._run_backends

        await orchestrator._handle_generation_completion('gen_1', None)

        assert orchestrator._run_backends == {}

    async def test_the_run_record_is_dropped_after_a_cancelled_run_completes(
        self, orchestrator, backends, repo
    ):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await orchestrator.cancel_generation('gen_1')

        await orchestrator._handle_generation_completion('gen_1', None)

        assert orchestrator._run_backends == {}

    async def test_the_run_record_is_dropped_when_the_backend_fails_to_start(
        self, orchestrator, backends, repo
    ):
        backends['native'].start_generation.side_effect = RuntimeError('no start')

        with pytest.raises(Exception):
            await _start(orchestrator, 'tab_a', 'gen_1')

        assert orchestrator._run_backends == {}

    async def test_the_run_record_is_dropped_when_the_run_failed(self, orchestrator, backends, repo):
        from src.features.generation.failure import failure_for_code

        await _start(orchestrator, 'tab_a', 'gen_1')
        await orchestrator._record_failure('gen_1', failure_for_code('generation_failed'))
        assert orchestrator.status_tracker.get('gen_1').state == GenerationState.FAILED

        await orchestrator._handle_generation_completion('gen_1', None)

        assert orchestrator._run_backends == {}

    @pytest.mark.parametrize('failure', ['refuse', 'raise'])
    async def test_a_run_that_never_started_is_cancelled_even_if_the_backend_cannot(
        self, orchestrator, backends, repo, failure
    ):
        orchestrator.status_tracker.create(id='gen_p', backend_id='native_1')
        if failure == 'refuse':
            backends['native'].cancel_generation.return_value = False
        else:
            backends['native'].cancel_generation.side_effect = RuntimeError('boom')

        assert await orchestrator.cancel_generation('gen_p') is True

        assert orchestrator.status_tracker.get('gen_p').state == GenerationState.CANCELLED
        backends['native'].cancel_generation.assert_awaited_once_with('gen_p')


@pytest.mark.asyncio
class TestTheProfilerCensusWaitsForCompletion:
    async def test_an_idle_queue_releases_the_census_after_the_slot_is_freed(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        profiler = Mock()
        seen = []
        profiler.release_census = Mock(side_effect=lambda gid: seen.append(
            (gid, orchestrator.queue.running_generation_ids('native_1'), orchestrator.status_tracker.get(gid).state)
        ))

        with patch('src.features.generation.orchestrator.get_profiler', return_value=profiler):
            await orchestrator._handle_generation_completion('gen_1', None)

        assert seen == [('gen_1', [], GenerationState.COMPLETED)]
        profiler.skip_census.assert_not_called()

    async def test_a_queued_generation_skips_the_census(self, orchestrator, backends, repo):
        await _start(orchestrator, 'tab_a', 'gen_1')
        await _start(orchestrator, 'tab_b', 'gen_2')
        profiler = Mock()

        with patch('src.features.generation.orchestrator.get_profiler', return_value=profiler):
            await orchestrator._handle_generation_completion('gen_1', None)

        profiler.skip_census.assert_called_once_with('gen_1', 'queue_busy')
        profiler.release_census.assert_not_called()
