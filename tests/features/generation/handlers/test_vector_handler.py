import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.features.generation.handlers.vector_handler import (
    VectorGenerationOutputHandler,
    serialize_vector_output,
    vector_api_path,
)
from src.features.generation.output_serializer import GenerationOutputSerializer
from src.features.generation.output_types import SerializeContext, output_type_registry
from src.features.generation.repository import generation_repo
from src.pipelines.contracts import IOType
from src.pipelines.outputs import GalleryGenerationOutput, VectorGenerationOutput
from src.platform.filesystem.vector_formats import sanitize_svg
from src.platform.settings.settings import Settings
from src.platform.util.ids import generate_ulid

SVG_NS = "http://www.w3.org/2000/svg"
CLEAN_SVG = (
    f'<svg xmlns="{SVG_NS}" width="1024" height="768" viewBox="0 0 1024 768">'
    '<defs><linearGradient id="g"><stop offset="0" stop-color="#fff"/></linearGradient></defs>'
    '<rect width="1024" height="768" fill="url(#g)"/><text x="10" y="40" font-size="32">Hi</text></svg>'
)
HOSTILE_SVG = (
    f'<svg xmlns="{SVG_NS}" width="10" height="10" onload="alert(1)">'
    '<script>alert(1)</script><use href="https://evil.example/x.svg#a"/><rect width="1" height="1"/></svg>'
)


@pytest.fixture
def settings(test_storage):
    settings = Mock(spec=Settings)
    settings.get_file_storage_directory.return_value = str(test_storage)
    return settings


@pytest.fixture
def repos_on_test_db(mock_db):
    with patch('src.platform.database.database.db', mock_db):
        yield mock_db


@pytest.fixture
def generation_id(repos_on_test_db):
    mock_db = repos_on_test_db
    user_id = generate_ulid()
    gen_id = generate_ulid()

    with mock_db.get_cursor() as cursor:
        cursor.execute(
            "INSERT INTO users (id, username, email, password_hash) VALUES (?, ?, ?, ?)",
            (user_id, 'vector_tester', 'vector@example.com', 'hashed'),
        )
        cursor.execute(
            """
            INSERT INTO generations (id, preset_id, preset_version, form_data, user_id, status, progress)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (gen_id, 'workbench/vector/test', '1.0.0', '{}', user_id, 'running', 0.0),
        )

    return gen_id, user_id


def test_vector_io_type_exists():
    assert IOType("VECTOR") is IOType.VECTOR


class TestVectorSavePath:

    def test_final_svg_is_written_and_recorded_as_vector(self, generation_id, settings, test_storage):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        output = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False)
        metadata = handler.handle(output)

        assert metadata['processed'] is True
        on_disk = test_storage / metadata['saved_path']
        assert on_disk.suffix == '.svg'
        assert on_disk.read_text(encoding='utf-8') == sanitize_svg(CLEAN_SVG)

        files = generation_repo.get_files(gen_id, is_final=True)
        assert len(files) == 1
        record = files[0]
        assert record.file_type == 'VECTOR'
        assert record.file_path == metadata['saved_path']
        assert record.file_size == on_disk.stat().st_size
        assert (record.width, record.height) == (1024, 768)
        assert record.thumbnail_small is None
        assert metadata['file_record']['id'] == record.id

    def test_hostile_svg_is_stored_sanitized(self, generation_id, settings, test_storage):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        output = VectorGenerationOutput(svg=HOSTILE_SVG, temporary=False)
        metadata = handler.handle(output)

        stored = (test_storage / metadata['saved_path']).read_text(encoding='utf-8')
        for fragment in ('script', 'onload', 'evil', 'href'):
            assert fragment not in stored
        assert '<rect width="1" height="1"/>' in stored
        assert output.svg == stored

    def test_dimensions_come_from_the_svg_unless_the_pipe_set_them(self, generation_id, settings):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        probed = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False)
        handler.handle(probed)
        preset = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False, width=512.0, height=384.0)
        handler.handle(preset)

        assert (probed.width, probed.height, probed.view_box) == (1024.0, 768.0, (0.0, 0.0, 1024.0, 768.0))
        assert (preset.width, preset.height) == (512.0, 384.0)

    def test_temporary_svg_goes_to_tmp_without_a_record(self, generation_id, settings, test_storage):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        metadata = handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=True))

        saved = Path(metadata['saved_path'])
        assert saved.parts[0] == 'tmp'
        assert saved.suffix == '.svg'
        assert (test_storage / saved).exists()
        assert metadata['file_record'] is None
        assert generation_repo.get_files(gen_id) == []

    def test_temporary_svgs_are_removed_when_the_generation_ends(self, generation_id, settings, test_storage):
        from src.features.generation.temp_source_tracker import temp_source_tracker

        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        previews = [handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=True)) for _ in range(3)]
        kept = handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=False))

        assert temp_source_tracker.cleanup(gen_id) == 1
        assert not any((test_storage / preview['saved_path']).exists() for preview in previews)
        assert (test_storage / kept['saved_path']).exists()

    def test_only_the_latest_temporary_svg_is_kept_while_the_generation_runs(
        self, generation_id, settings, test_storage,
    ):
        from src.features.generation.temp_source_tracker import temp_source_tracker

        gen_id, user_id = generation_id
        previews = [
            VectorGenerationOutputHandler(gen_id, user_id, settings).handle(
                VectorGenerationOutput(svg=CLEAN_SVG, temporary=True)
            )
            for _ in range(3)
        ]

        assert [(test_storage / preview['saved_path']).exists() for preview in previews] == [False, False, True]
        assert temp_source_tracker.cleanup(gen_id) == 1

    def test_two_final_svgs_do_not_overwrite_each_other(self, generation_id, settings, test_storage):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        first = handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=False))
        second = handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=False))

        assert first['saved_path'] != second['saved_path']
        assert [f.file_type for f in generation_repo.get_files(gen_id, is_final=True)] == ['VECTOR', 'VECTOR']

    @pytest.mark.parametrize("svg", [
        '<!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="http://www.w3.org/2000/svg"/>',
        '<html xmlns="http://www.w3.org/1999/xhtml"/>',
        'not xml at all',
    ])
    def test_invalid_svg_is_refused_and_nothing_is_stored(self, generation_id, settings, test_storage, svg):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        metadata = handler.handle(VectorGenerationOutput(svg=svg, temporary=False))

        assert metadata['processed'] is False
        assert metadata['save_error'].startswith('Invalid SVG')
        assert metadata['saved_path'] is None
        assert generation_repo.get_files(gen_id) == []
        assert list(test_storage.glob('**/*.svg')) == []

    @pytest.mark.parametrize("width", [float("nan"), float("inf"), 1e300, -7.0])
    def test_a_size_the_record_cannot_hold_is_left_out_of_it(self, generation_id, settings, width):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)

        metadata = handler.handle(VectorGenerationOutput(svg=CLEAN_SVG, temporary=False, width=width))

        assert metadata['processed'] is True
        record = generation_repo.get_files(gen_id, is_final=True)[0]
        assert (record.width, record.height) == (None, 768)

    def test_a_final_svg_whose_record_cannot_be_written_fails_the_save(
        self, generation_id, settings, test_storage, monkeypatch
    ):
        gen_id, user_id = generation_id
        handler = VectorGenerationOutputHandler(gen_id, user_id, settings)
        monkeypatch.setattr(generation_repo, 'add_file', Mock(side_effect=RuntimeError("no row")))
        output = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False)

        metadata = handler.handle(output)

        assert metadata['processed'] is False
        assert metadata['save_error'] == 'Failed to save SVG'
        assert metadata['saved_path'] is None
        assert vector_api_path(output, gen_id) is None
        assert list(test_storage.glob('**/*.svg')) == []

    def test_an_empty_final_output_fails_the_save(self, generation_id, settings):
        gen_id, user_id = generation_id

        metadata = VectorGenerationOutputHandler(gen_id, user_id, settings).handle(
            VectorGenerationOutput(svg='', temporary=False)
        )

        assert metadata['processed'] is False
        assert metadata['save_error'] == 'Empty SVG'
        assert metadata['saved_path'] is None

    def test_an_empty_temporary_output_is_a_no_op(self, generation_id, settings):
        gen_id, user_id = generation_id

        metadata = VectorGenerationOutputHandler(gen_id, user_id, settings).handle(
            VectorGenerationOutput(svg='', temporary=True)
        )

        assert metadata['processed'] is True
        assert metadata['saved_path'] is None

    @pytest.mark.parametrize("temporary", [True, False])
    def test_a_refused_svg_is_cleared_from_the_output(self, generation_id, settings, temporary):
        gen_id, user_id = generation_id
        output = VectorGenerationOutput(svg='not xml at all', temporary=temporary)

        metadata = VectorGenerationOutputHandler(gen_id, user_id, settings).handle(output)

        assert metadata['processed'] is False
        assert metadata['save_error'].startswith('Invalid SVG')
        assert output.svg is None

    def test_stripped_content_is_counted_and_logged(self, generation_id, settings, caplog):
        gen_id, user_id = generation_id

        with caplog.at_level('INFO'):
            metadata = VectorGenerationOutputHandler(gen_id, user_id, settings).handle(
                VectorGenerationOutput(svg=HOSTILE_SVG, temporary=False)
            )

        assert metadata['sanitizer_removed'] >= 3
        assert 'SVG sanitized' in caplog.text


class TestVectorRegistrationAndEnvelope:

    def test_spec_is_registered(self):
        output = VectorGenerationOutput(svg=CLEAN_SVG)
        spec = output_type_registry.spec_for(output)

        assert spec.key == 'vector'
        assert spec.resolve_message_type(output) == 'workbench_update'
        assert spec.handler_cls is VectorGenerationOutputHandler
        assert spec.serializer is serialize_vector_output

    @pytest.mark.asyncio
    async def test_processor_routes_an_svg_to_its_handler(self, generation_id, settings):
        from src.features.generation.output_processor import OutputProcessor

        gen_id, user_id = generation_id
        output = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False)

        metadata = await OutputProcessor(settings).process_output(gen_id, output, user_id)

        assert metadata['handler'] == 'VectorGenerationOutputHandler'
        assert [f.file_type for f in generation_repo.get_files(gen_id, is_final=True)] == ['VECTOR']

    def test_final_svg_envelope(self, generation_id, settings):
        gen_id, user_id = generation_id
        output = VectorGenerationOutput(svg=CLEAN_SVG, temporary=False, seed=7)
        output.pipe_id = 2
        output.pipe_name = 'vectorizer'
        metadata = VectorGenerationOutputHandler(gen_id, user_id, settings).handle(output)

        message = GenerationOutputSerializer(generation_id=gen_id).serialize_output(output)

        filename = Path(metadata['saved_path']).name
        assert message == {
            'type': 'workbench_update',
            'generation_id': gen_id,
            'pipe_id': 2,
            'pipe_name': 'vectorizer',
            'output_type': 'vector',
            'file_type': 'vector',
            'vector_format': 'svg',
            'temporary': False,
            'derived': False,
            'seed': 7,
            'width': 1024.0,
            'height': 768.0,
            'view_box': [0.0, 0.0, 1024.0, 768.0],
            'path': f'/api/media/generations/{gen_id}/{filename}',
            'vector_name': filename,
        }
        assert 'svg' not in message
        json.dumps(message)

    def test_unsaved_svg_carries_no_path(self):
        message = serialize_vector_output(VectorGenerationOutput(svg=CLEAN_SVG), SerializeContext(generation_id='g'))

        assert message['file_type'] == 'vector'
        assert 'path' not in message


class TestVectorInGallery:

    @pytest.mark.asyncio
    async def test_plugin_gallery_persists_svgs_and_serializes_urls(self, generation_id, settings, test_storage):
        from src.features.generation.output_processor import OutputProcessor
        from src.plugin_api.pipes import (
            GalleryGenerationOutput as PluginGallery,
            VectorGenerationOutput as PluginVector,
        )

        gen_id, user_id = generation_id
        gallery = PluginGallery(
            images=[],
            vectors=[
                PluginVector(svg=CLEAN_SVG, temporary=False, seed=1),
                PluginVector(svg=HOSTILE_SVG, temporary=False, derived=True),
            ],
        )

        metadata = await OutputProcessor(settings).process_output(gen_id, gallery, user_id)

        assert metadata['handler'] == 'GalleryGenerationOutputHandler'
        assert metadata['vector_count'] == 2
        assert [item['processed'] for item in metadata['processed_vectors']] == [True, True]
        files = generation_repo.get_files(gen_id, is_final=True)
        assert [f.file_type for f in files] == ['VECTOR', 'VECTOR']
        assert 'script' not in (test_storage / files[1].file_path).read_text(encoding='utf-8')

        message = GenerationOutputSerializer(generation_id=gen_id).serialize_output(gallery)
        assert message['type'] == 'gallery_update'
        assert [v['file_type'] for v in message['vectors']] == ['vector', 'vector']
        assert [v['path'] for v in message['vector_urls_list']] == [
            f"/api/media/generations/{gen_id}/{Path(f.file_path).name}" for f in files
        ]
        assert message['vectors'][1]['derived'] is True

    def test_invalid_gallery_svg_fails_the_final_save(self, generation_id, settings):
        from src.features.generation.handlers.gallery_handler import GalleryGenerationOutputHandler
        from src.features.generation.orchestrator import GenerationOrchestrator

        gen_id, user_id = generation_id
        gallery = GalleryGenerationOutput(images=[], vectors=[VectorGenerationOutput(svg='<p/>', temporary=False)])

        metadata = GalleryGenerationOutputHandler(gen_id, user_id, settings).handle(gallery)

        assert GenerationOrchestrator._final_save_error(gallery, metadata).startswith('Invalid SVG')

    def test_gallery_without_vectors_is_unchanged(self):
        from src.features.generation.handlers.gallery_handler import serialize_gallery_output

        payload = serialize_gallery_output(GalleryGenerationOutput(images=[]), SerializeContext(generation_id='g'))

        assert payload['vectors'] == []
        assert payload['vector_urls_list'] == []
