"""`generation.smoke` against a fake orchestrator - never a real backend/GPU
(see the executor's own docstring). Fixture-form construction is monkeypatched
out; it's exercised for real by `test_pipeline_render.py`'s shared helper."""

import asyncio
from types import SimpleNamespace

import pytest

import src.features.recipes.executors.generation_smoke as generation_smoke
from src.features.recipes.executors.base import StepContext
from src.features.recipes.executors.generation_smoke import GenerationSmokeExecutor
from src.features.recipes.schema import Recipe, RecipeSmokeRef, RecipeStep
from src.features.recipes.records import RecipeRun, RecipeRunStatus


class FakePresetTemplate:
    def __init__(self, name="SDXL Starter", modes=("txt2img",)):
        self.name = name
        self.modes = {m: object() for m in modes}


class FakePresetLoader:
    def __init__(self, template):
        self.template = template

    def load_preset_by_id(self, preset_id):
        return self.template


class FakeFileRepository:
    def __init__(self, files=()):
        self.files = list(files)

    def get_generation_files(self, generation_id, user_id=None, file_type=None, is_final=None):
        return self.files


class FakeOrchestrator:
    """`start_generation` immediately calls the collector with one saved
    image, then a completion signal - so the executor's wait loop returns on
    its first check, no sleeping."""

    def __init__(self, images=1, error=None):
        self.images = images
        self.error = error
        self.cancelled = []
        self.loops = []
        self.authority = []

    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from src.pipelines.outputs import ErrorGenerationOutput, ImageGenerationOutput

        self.authority.append(acts_as_admin)
        self.loops.append(asyncio.get_running_loop())
        if self.error:
            await output_callback("gen-1", ErrorGenerationOutput(error=self.error))
        else:
            for _ in range(self.images):
                await output_callback("gen-1", ImageGenerationOutput(image=None, temporary=False))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}

    async def get_generation_status(self, generation_id):
        return {"status": "failed" if self.error else "completed"}

    async def cancel_generation(self, generation_id):
        self.cancelled.append(generation_id)
        return True


def _context(recipe):
    run = RecipeRun(id="r1", recipe_id="x", recipe_version=1, scope="instance", status=RecipeRunStatus.RUNNING, created_by="owner-1")
    step = next(s for s in recipe.steps if s.kind == "generation.smoke")
    return StepContext(run=run, recipe=recipe, step=step)


def _recipe(smoke=None):
    return Recipe(
        id="x",
        schema_version=1,
        version=1,
        name="X",
        engine="native",
        smoke=smoke or RecipeSmokeRef(preset_id="p1", mode="txt2img"),
        steps=[RecipeStep(key="generation.smoke", kind="generation.smoke", title="Smoke", params={"preset_id": "p1", "mode": "txt2img"})],
    )


@pytest.fixture(autouse=True)
def _fake_fixture_form(monkeypatch):
    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", lambda *a, **k: {"seed": 1})


def test_successful_generation_reports_generation_id_and_file():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    orchestrator = FakeOrchestrator(images=1)
    file_repo = FakeFileRepository(files=[SimpleNamespace(file_path="images/gen-1/out.png")])
    executor = GenerationSmokeExecutor(loader, object(), orchestrator, file_repo)

    result = executor.execute(_context(_recipe()))

    assert result.success is True
    assert result.safe_output["generation_id"] == "gen-1"
    assert result.safe_output["output_count"] == 1
    assert result.safe_output["filename"] == "out.png"
    assert result.safe_output["file_path"] == "images/gen-1/out.png"


def test_the_setup_test_generation_runs_as_the_administrator_who_runs_the_recipe():
    orchestrator = FakeOrchestrator(images=1)
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator,
        FakeFileRepository(files=[SimpleNamespace(file_path="images/gen-1/out.png")]),
    )

    executor.execute(_context(_recipe()))

    assert orchestrator.authority == [True]


class FakeMediaOrchestrator(FakeOrchestrator):
    """Emits one final video, audio and mesh output - the shapes the video,
    song and img2mesh presets produce - plus a temporary video that must not
    count."""

    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from pathlib import Path
        from src.pipelines.outputs import AudioGenerationOutput, MeshGenerationOutput, VideoGenerationOutput

        await output_callback("gen-1", VideoGenerationOutput(video_path=Path("v.mp4"), temporary=True))
        await output_callback("gen-1", VideoGenerationOutput(video_path=Path("v.mp4"), temporary=False))
        await output_callback("gen-1", AudioGenerationOutput(audio_path=Path("a.wav"), temporary=False))
        await output_callback("gen-1", MeshGenerationOutput(mesh_path=Path("m.glb"), temporary=False))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}


class FakeAudioGalleryOrchestrator(FakeOrchestrator):

    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from pathlib import Path
        from src.pipelines.outputs import AudioGenerationOutput, GalleryGenerationOutput

        await output_callback("gen-1", GalleryGenerationOutput(
            images=[],
            audios=[
                AudioGenerationOutput(audio_path=Path("preview.wav"), temporary=True),
                AudioGenerationOutput(audio_path=Path("a.wav"), temporary=False),
            ],
        ))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}


def test_audio_inside_a_gallery_counts_as_output():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    file_repo = FakeFileRepository(files=[SimpleNamespace(file_path="audio/gen-1/a.wav")])
    executor = GenerationSmokeExecutor(loader, object(), FakeAudioGalleryOrchestrator(), file_repo)

    result = executor.execute(_context(_recipe()))

    assert result.success is True
    assert result.safe_output["output_count"] == 1


class FakeVectorOrchestrator(FakeOrchestrator):

    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from src.pipelines.outputs import GalleryGenerationOutput, VectorGenerationOutput

        await output_callback("gen-1", VectorGenerationOutput(svg="<svg/>", temporary=False))
        await output_callback("gen-1", GalleryGenerationOutput(
            images=[],
            vectors=[
                VectorGenerationOutput(svg="<svg/>", temporary=True),
                VectorGenerationOutput(svg="<svg/>", temporary=False),
            ],
        ))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}


def test_a_vector_counts_as_output_alone_and_inside_a_gallery():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    file_repo = FakeFileRepository(files=[SimpleNamespace(file_path="generations/gen-1/1.svg")])
    executor = GenerationSmokeExecutor(loader, object(), FakeVectorOrchestrator(), file_repo)

    result = executor.execute(_context(_recipe()))

    assert result.success is True
    assert result.safe_output["output_count"] == 2


class FakeSamplingOrchestrator(FakeOrchestrator):
    """Emits sampling progress before the final image, the way a real
    generator does."""

    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from src.pipelines.outputs import ImageGenerationOutput, Progress, ProgressGenerationOutput

        for step in (1, 2, 3):
            await output_callback("gen-1", ProgressGenerationOutput(state="sampling", progress=Progress(current=step, max=3)))
        await output_callback("gen-1", ImageGenerationOutput(image=None, temporary=False))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}


def test_sampling_progress_is_reported_as_step_progress():
    """While the generation runs, the step row shows 'N of M steps' instead
    of sitting silent until the image lands (first and last ticks always
    reach the row)."""
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    file_repo = FakeFileRepository(files=[SimpleNamespace(file_path="images/gen-1/out.png")])
    executor = GenerationSmokeExecutor(loader, object(), FakeSamplingOrchestrator(), file_repo)
    reports = []
    context = _context(_recipe())
    context.report_progress = lambda **kwargs: reports.append(kwargs)

    result = executor.execute(context)

    assert result.success is True
    assert reports[0] == {"progress_current": 1, "progress_total": 3, "progress_unit": "steps"}
    assert reports[-1] == {"progress_current": 3, "progress_total": 3, "progress_unit": "steps"}


def test_video_audio_and_mesh_outputs_count_as_final_outputs():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    file_repo = FakeFileRepository(files=[SimpleNamespace(file_path="videos/gen-1/v.mp4")])
    executor = GenerationSmokeExecutor(loader, object(), FakeMediaOrchestrator(), file_repo)

    result = executor.execute(_context(_recipe()))

    assert result.success is True
    assert result.safe_output["output_count"] == 3


def test_generation_error_fails_with_plain_message_and_repair():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    orchestrator = FakeOrchestrator(error="backend unavailable")
    executor = GenerationSmokeExecutor(loader, object(), orchestrator, FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.error_code == "GENERATION_SMOKE_FAILED"
    assert "backend unavailable" not in result.safe_error_detail
    assert result.safe_error_detail.startswith("The test didn't finish:")
    assert result.technical_detail == "backend unavailable"
    assert result.suggested_repair


class StatusOnlyFailureOrchestrator(FakeOrchestrator):
    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}

    async def get_generation_status(self, generation_id):
        return {"status": "failed", "error": "CUDA out of memory while loading the text encoder"}


def test_failure_reported_only_on_the_status_record_reaches_the_step():
    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    executor = GenerationSmokeExecutor(loader, object(), StatusOnlyFailureOrchestrator(), FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.safe_error_detail == "The test didn't finish: ran out of GPU memory (VRAM) during generation."
    assert "CUDA out of memory" not in result.safe_error_detail
    assert result.technical_detail == "CUDA out of memory while loading the text encoder"


class SafeAndRawErrorOrchestrator(FakeOrchestrator):
    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        from src.pipelines.outputs import ErrorGenerationOutput

        await output_callback("gen-1", ErrorGenerationOutput(
            error="FileNotFoundError: /srv/models/unet.safetensors",
            message="A model file this preset needs is missing.",
            error_code="missing_model_file",
        ))
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}

    async def get_generation_status(self, generation_id):
        return {"status": "failed", "message": "A model file this preset needs is missing."}


def test_the_raw_error_goes_to_the_technical_field_not_the_sentence():
    executor = GenerationSmokeExecutor(FakePresetLoader(FakePresetTemplate()), object(), SafeAndRawErrorOrchestrator(), FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.technical_detail == "FileNotFoundError: /srv/models/unet.safetensors"
    assert "FileNotFoundError" not in result.safe_error_detail
    assert result.safe_error_detail == "The test didn't finish: a model file this preset needs is missing."


class SafeStatusOnlyFailureOrchestrator(FakeOrchestrator):
    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        await output_callback("gen-1", None)
        return {"generation_id": "gen-1"}

    async def get_generation_status(self, generation_id):
        return {"status": "failed", "message": "Something went wrong while generating."}


def test_a_status_only_failure_keeps_the_stored_detail_as_technical_text(monkeypatch):
    monkeypatch.setattr(
        GenerationSmokeExecutor,
        "_stored_failure_detail",
        staticmethod(lambda generation_id: "KeyError: 'unet' at /srv/app/src/pipe.py:12"),
    )
    executor = GenerationSmokeExecutor(FakePresetLoader(FakePresetTemplate()), object(), SafeStatusOnlyFailureOrchestrator(), FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.technical_detail == "KeyError: 'unet' at /srv/app/src/pipe.py:12"
    assert "KeyError" not in result.safe_error_detail


def test_missing_preset_fails_clearly():
    loader = FakePresetLoader(None)
    executor = GenerationSmokeExecutor(loader, object(), FakeOrchestrator(), FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.error_code == "PRESET_MISSING_ON_DISK"


def test_unknown_mode_fails_clearly():
    template = FakePresetTemplate(modes=("img2img",))
    loader = FakePresetLoader(template)
    executor = GenerationSmokeExecutor(loader, object(), FakeOrchestrator(), FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.error_code == "MODE_NOT_FOUND"


# --- a missing real model fails loud, before the orchestrator ------


def test_required_model_missing_fails_up_front_by_name(monkeypatch):
    """`build_fixture_form_data` raising `RequiredModelMissing` (see
    `_fixture_form.py` - real resolution against the recipe's declared
    artifacts) must fail the step with the missing file named, and must never
    reach the orchestrator (contrast `test_generation_error_fails_with_plain_
    message_and_repair`, whose message is about a real orchestrator failure -
    this must not say anything about a backend)."""
    from src.features.recipes.executors._fixture_form import RequiredModelMissing

    def _raise(*a, **k):
        raise RequiredModelMissing("CyberRealistic Pony v18.0", "cyberrealisticPony.safetensors")

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", _raise)

    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    orchestrator = FakeOrchestrator()
    executor = GenerationSmokeExecutor(loader, object(), orchestrator, FakeFileRepository())

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.error_code == "GENERATION_SMOKE_MODEL_MISSING"
    assert "cyberrealisticPony.safetensors" in result.safe_error_detail
    assert "CyberRealistic Pony v18.0" in result.safe_error_detail
    # Never the backend-not-running message this failure mode used to be
    # lumped into (see GENERATION_SMOKE_FAILED's suggested_repair below).
    assert "backend" not in result.safe_error_detail.lower()
    assert result.suggested_repair


def test_model_repository_and_recipe_are_passed_to_form_building(monkeypatch):
    """The executor must hand its own `model_repository` and the step's
    `recipe` through to `build_fixture_form_data` - this is the seam that
    turns real-model resolution on (see `_fixture_form.build_fixture_form_data`'s
    docstring: `pipeline.render` never passes `recipe`, only this does)."""
    captured = {}

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        return {"seed": 1}

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", _capture)

    template = FakePresetTemplate()
    loader = FakePresetLoader(template)
    sentinel_repo = object()
    executor = GenerationSmokeExecutor(loader, object(), FakeOrchestrator(), FakeFileRepository(), sentinel_repo)

    recipe = _recipe()
    context = _context(recipe)
    context.selections = {"dit": "nvfp4"}
    executor.execute(context)

    assert captured["recipe"] is recipe
    assert captured["model_repository"] is sentinel_repo
    assert captured["selections"] == {"dit": "nvfp4"}


def test_smoke_prompt_is_passed_to_form_building(monkeypatch):
    captured = {}

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        return {"seed": 1}

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", _capture)

    template = FakePresetTemplate()
    executor = GenerationSmokeExecutor(FakePresetLoader(template), object(), FakeOrchestrator(), FakeFileRepository(), object())
    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", prompt="a red kite over dunes"))
    executor.execute(_context(recipe))

    assert captured["prompt"] == "a red kite over dunes"


def test_default_model_repository_is_lazily_constructed():
    """No `model_repository` passed - the constructor must fall back to the
    real singleton (mirrors `file_repository`'s existing default) rather than
    leaving `self.model_repository` `None` and silently skipping resolution."""
    executor = GenerationSmokeExecutor(FakePresetLoader(None), object(), FakeOrchestrator())

    assert executor.model_repository is not None


class NeverCompletingOrchestrator(FakeOrchestrator):
    async def start_generation(self, request, user_id, output_callback, acts_as_admin=False):
        self.loops.append(asyncio.get_running_loop())
        return {"generation_id": "gen-1"}

    async def get_generation_status(self, generation_id):
        return {"status": "running"}


def _spy_on_the_completion_wait(monkeypatch, *, expire=False):
    seen = []
    real_wait_for = asyncio.wait_for

    async def spy(awaitable, timeout=None):
        if timeout is not None and timeout >= 1:
            seen.append(timeout)
            if expire:
                awaitable.close()
                raise asyncio.TimeoutError
        return await real_wait_for(awaitable, timeout=timeout)

    monkeypatch.setattr(asyncio, "wait_for", spy)
    return seen


def _executor(orchestrator=None):
    return GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator or FakeOrchestrator(), FakeFileRepository()
    )


def test_the_wait_is_300_seconds_when_the_recipe_gives_no_timeout(monkeypatch):
    seen = _spy_on_the_completion_wait(monkeypatch)

    result = _executor().execute(_context(_recipe()))

    assert result.success is True
    assert seen == [300]


def test_the_recipe_timeout_is_what_the_step_waits_for(monkeypatch):
    seen = _spy_on_the_completion_wait(monkeypatch)
    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", timeout_seconds=600))

    result = _executor().execute(_context(recipe))

    assert result.success is True
    assert seen == [600]


def test_the_timeout_failure_names_the_recipe_timeout(monkeypatch):
    _spy_on_the_completion_wait(monkeypatch, expire=True)
    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", timeout_seconds=900))

    result = _executor(NeverCompletingOrchestrator()).execute(_context(recipe))

    assert result.success is False
    assert result.error_code == "GENERATION_SMOKE_FAILED"
    assert result.safe_error_detail == "The test didn't finish: it took longer than 15 minutes."
    assert "timed out waiting for completion after 900s" == result.technical_detail


def test_a_generation_that_never_finishes_fails_once_the_recipe_timeout_elapses():
    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", timeout_seconds=1))

    result = _executor(NeverCompletingOrchestrator()).execute(_context(recipe))

    assert result.success is False
    assert result.safe_error_detail == "The test didn't finish: it took longer than 1 second."
    assert result.technical_detail == "timed out waiting for completion after 1s"


def test_a_generation_left_behind_by_the_timeout_is_cancelled():
    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", timeout_seconds=1))
    orchestrator = NeverCompletingOrchestrator()

    _executor(orchestrator).execute(_context(recipe))

    assert orchestrator.cancelled == ["gen-1"]


def test_a_cancel_that_fails_after_the_timeout_still_reports_the_timeout():
    class CancelRefusingOrchestrator(NeverCompletingOrchestrator):
        async def cancel_generation(self, generation_id):
            raise RuntimeError("backend gone")

    recipe = _recipe(RecipeSmokeRef(preset_id="p1", mode="txt2img", timeout_seconds=1))

    result = _executor(CancelRefusingOrchestrator()).execute(_context(recipe))

    assert result.success is False
    assert result.safe_error_detail == "The test didn't finish: it took longer than 1 second."
    assert result.technical_detail == "timed out waiting for completion after 1s"


def test_a_finished_generation_is_not_cancelled():
    orchestrator = FakeOrchestrator()

    _executor(orchestrator).execute(_context(_recipe()))

    assert orchestrator.cancelled == []


def _cancelled_after(checks):
    seen = []

    def is_cancelled():
        seen.append(None)
        return len(seen) > checks

    return is_cancelled


def test_cancelling_the_run_cancels_its_smoke_generation():
    orchestrator = NeverCompletingOrchestrator()
    context = _context(_recipe())
    context.is_cancelled = _cancelled_after(1)

    result = _executor(orchestrator).execute(context)

    assert orchestrator.cancelled == ["gen-1"]
    assert result.success is False
    assert result.error_code == "GENERATION_SMOKE_CANCELLED"
    assert result.safe_output == {"generation_id": "gen-1"}


def test_a_generation_that_already_finished_is_not_cancelled_by_the_run_cancel():
    orchestrator = FakeOrchestrator()
    context = _context(_recipe())
    context.is_cancelled = lambda: True

    result = _executor(orchestrator).execute(context)

    assert orchestrator.cancelled == []
    assert result.success is True


@pytest.fixture
def app_loop():
    import threading

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def test_the_generation_starts_on_the_app_loop_when_one_is_running(app_loop):
    orchestrator = FakeOrchestrator()
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator, FakeFileRepository(),
        app_loop=lambda: app_loop,
    )

    result = executor.execute(_context(_recipe()))

    assert result.success is True
    assert orchestrator.loops == [app_loop]


def test_cancelling_the_run_cancels_the_generation_on_the_app_loop(app_loop):
    orchestrator = NeverCompletingOrchestrator()
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator, FakeFileRepository(),
        app_loop=lambda: app_loop,
    )
    context = _context(_recipe())
    context.is_cancelled = _cancelled_after(1)

    result = executor.execute(context)

    assert orchestrator.loops == [app_loop]
    assert orchestrator.cancelled == ["gen-1"]
    assert result.error_code == "GENERATION_SMOKE_CANCELLED"


def test_a_missing_app_loop_fails_clearly_without_starting_a_generation(monkeypatch):
    import src.platform.plugins.runtime_registries as runtime_registries

    monkeypatch.setattr(runtime_registries, "_container", SimpleNamespace(app_loop=None))
    orchestrator = FakeOrchestrator()
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator, FakeFileRepository(),
        app_loop=runtime_registries.get_app_loop,
    )

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.error_code == "GENERATION_SMOKE_NO_APP_LOOP"
    assert "Application event loop" not in result.safe_error_detail
    assert "Application event loop not available yet" in result.technical_detail
    assert orchestrator.loops == []


def test_an_app_loop_that_is_not_running_fails_clearly_without_starting_a_generation():
    idle = asyncio.new_event_loop()
    orchestrator = FakeOrchestrator()
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), orchestrator, FakeFileRepository(),
        app_loop=lambda: idle,
    )
    try:
        result = executor.execute(_context(_recipe()))
    finally:
        idle.close()

    assert result.error_code == "GENERATION_SMOKE_NO_APP_LOOP"
    assert "Application event loop" not in result.safe_error_detail
    assert "Application event loop is not running" in result.technical_detail
    assert orchestrator.loops == []


class FakePresetDbRepo:
    def __init__(self, overrides):
        self.overrides = overrides
        self.asked = []

    def get_preset_form_overrides(self, preset_id):
        self.asked.append(preset_id)
        return self.overrides


def test_the_admin_defaults_of_the_smoke_mode_are_passed_to_form_building(monkeypatch):
    captured = {}

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        return {"seed": 1}

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", _capture)
    db_repo = FakePresetDbRepo({
        "txt2img": {"vae": {"default": "vae.safetensors"}, "steps": {"visible": False}},
        "img2img": {"vae": {"default": "other.safetensors"}},
    })
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), FakeOrchestrator(), FakeFileRepository(), preset_db_repo=db_repo
    )

    executor.execute(_context(_recipe()))

    assert db_repo.asked == ["p1"]
    assert captured["admin_defaults"] == {"vae": "vae.safetensors", "steps": None}


def test_without_a_preset_store_the_smoke_passes_no_admin_defaults(monkeypatch):
    captured = {}

    def _capture(*args, **kwargs):
        captured.update(kwargs)
        return {"seed": 1}

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", _capture)
    executor = GenerationSmokeExecutor(FakePresetLoader(FakePresetTemplate()), object(), FakeOrchestrator(), FakeFileRepository())

    executor.execute(_context(_recipe()))

    assert captured["admin_defaults"] == {}


def test_the_smoke_step_is_advisory():
    assert GenerationSmokeExecutor.advisory is True


@pytest.mark.parametrize(
    "raw, reason",
    [
        ("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", "ran out of GPU memory (VRAM) during generation"),
        ("HTTPConnectionPool(host='127.0.0.1', port=8188): connection refused", "could not reach the configured backend"),
        ("IndexError: list index out of range at /srv/app/pipe.py:44", "something went wrong while generating"),
    ],
)
def test_a_failed_test_says_why_in_plain_words_and_keeps_the_raw_text_apart(raw, reason):
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), FakeOrchestrator(error=raw), FakeFileRepository()
    )

    result = executor.execute(_context(_recipe()))

    assert result.success is False
    assert result.safe_error_detail == f"The test didn't finish: {reason}."
    assert result.technical_detail == raw
    assert result.to_safe_output()["technical_detail"] == raw


def test_an_exception_from_the_run_is_kept_out_of_the_sentence(monkeypatch):
    def boom(coro, loop=None):
        coro.close()
        raise RuntimeError("CUDA out of memory in /srv/app/native/loader.py")

    monkeypatch.setattr(generation_smoke, "run_sync", boom)
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), FakeOrchestrator(), FakeFileRepository()
    )

    result = executor.execute(_context(_recipe()))

    assert result.safe_error_detail == "The test didn't finish: ran out of GPU memory (VRAM) during generation."
    assert "loader.py" in result.technical_detail
    assert "loader.py" not in result.safe_error_detail


def test_a_form_that_cannot_be_prepared_keeps_the_exception_out_of_the_sentence(monkeypatch):
    def raise_form(*a, **k):
        raise KeyError("unet_path")

    monkeypatch.setattr(generation_smoke, "build_fixture_form_data", raise_form)
    executor = GenerationSmokeExecutor(
        FakePresetLoader(FakePresetTemplate()), object(), FakeOrchestrator(), FakeFileRepository()
    )

    result = executor.execute(_context(_recipe()))

    assert result.error_code == "GENERATION_SMOKE_FORM_FAILED"
    assert "unet_path" not in result.safe_error_detail
    assert "unet_path" in result.technical_detail
