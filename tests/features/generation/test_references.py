import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from src.features.generation.history_query import GenerationHistoryQuery
from src.features.generation.references import collect_references, media_field_labels
from src.features.generation.repository import GenerationRepository
from tests.fixtures.persistence_base import PersistenceTestBase


def _touch(root: Path, relative: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"x")


def _loader(preset_id, mode, fields, form_name="main"):
    form = SimpleNamespace(name=form_name, order=0, default=True, fields=fields)
    preset = SimpleNamespace(modes={mode: SimpleNamespace(forms=[form])}, editor_modes={})

    class Loader:
        def get(self, requested):
            return preset if requested == preset_id else None

    return Loader()


def _field(name, label, type_="image", children=None):
    return SimpleNamespace(name=name, label=label, type=type_, children=children)


def test_a_single_image_dict_resolves_to_a_served_url(tmp_path):
    _touch(tmp_path, "uploads/a.png")

    refs = collect_references({"source_image": {"relative_path": "uploads/a.png", "name": "me.png"}}, tmp_path, {"source_image": "Source"})

    assert refs == [{
        "field": "source_image", "label": "Source", "kind": "image",
        "url": "/api/media/uploads/a.png", "name": "me.png", "available": True,
    }]


def test_a_multi_field_mixes_kinds_and_keeps_item_captions(tmp_path):
    _touch(tmp_path, "uploads/a.png")
    _touch(tmp_path, "uploads/v.mp3")
    form_data = {"references": [
        {"path": "uploads/a.png", "label": "first frame"},
        {"path": "uploads/v.mp3", "label": "the voice"},
    ]}

    refs = collect_references(form_data, tmp_path)

    assert [(r["kind"], r["caption"], r["label"]) for r in refs] == [
        ("image", "first frame", "references"), ("audio", "the voice", "references"),
    ]


def test_a_generation_output_maps_to_the_generation_route(tmp_path):
    _touch(tmp_path, "generations/2026-10-02/GEN1/1.mp4")

    refs = collect_references({"input_video": {"relative_path": "generations/2026-10-02/GEN1/1.mp4"}}, tmp_path)

    assert refs[0]["url"] == "/api/media/generations/GEN1/1.mp4"
    assert refs[0]["kind"] == "video" and refs[0]["available"] is True


def test_an_http_url_is_kept_as_is(tmp_path):
    refs = collect_references({"ref": {"url": "https://example.test/cat.webp"}}, tmp_path)

    assert refs == [{
        "field": "ref", "label": "ref", "kind": "image",
        "url": "https://example.test/cat.webp", "name": "cat.webp", "available": True,
    }]


def test_a_deleted_file_is_listed_as_unavailable(tmp_path):
    refs = collect_references({"voice": "uploads/gone.wav"}, tmp_path)

    assert refs[0]["available"] is False and refs[0]["kind"] == "audio"


def test_base64_secrets_and_escaping_paths_are_skipped(tmp_path):
    form_data = {
        "blob": "data:image/png;base64,AAAA",
        "blob_dict": {"url": "data:image/png;base64,AAAA"},
        "api_key": "uploads/key.png",
        "escape": "uploads/../../etc/passwd.png",
        "absolute": {"path": "/etc/passwd.png"},
        "prompt": "a cat on uploads/ road",
        "steps": 20,
        "ref__origin": {"path": "uploads/o.png"},
    }

    assert collect_references(form_data, tmp_path) == []


def test_labels_come_from_the_preset_form_including_nested_fields():
    loader = _loader("p", "txt2img", [_field("group", None, "group", [_field("portrait", "Portrait")]), _field("steps", "Steps", "number")])

    assert media_field_labels(loader, "p", "txt2img", None) == {"portrait": "Portrait"}


def test_an_unknown_preset_or_mode_falls_back_to_no_labels():
    loader = _loader("p", "txt2img", [_field("portrait", "Portrait")])

    assert media_field_labels(loader, "deleted", "txt2img", None) == {}
    assert media_field_labels(loader, "p", "gone", None) == {}
    assert media_field_labels(None, "p", "txt2img", None) == {}


class TestHistoryQueryReferences(PersistenceTestBase):
    def setUp(self):
        super().setUp()
        self.user_id = self.create_test_user()
        self._storage_holder = tempfile.TemporaryDirectory()
        self.addCleanup(self._storage_holder.cleanup)
        self.storage = Path(self._storage_holder.name)
        _touch(self.storage, "uploads/face.png")
        loader = _loader("p1", "img2img", [_field("portrait", "Portrait")])
        resolver = SimpleNamespace(preset_loader=loader, name_map=lambda: {})
        self.query = GenerationHistoryQuery(
            generation_repo=GenerationRepository(),
            file_service=SimpleNamespace(base_storage_dir=self.storage),
            preset_name_resolver=resolver,
        )
        gid = self.create_test_generation(generation_id="g1", user_id=self.user_id, preset_id="p1")
        form_data = {"portrait": {"relative_path": "uploads/face.png"}, "refs": ["uploads/missing.mp3"]}
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "UPDATE generations SET form_data = ?, mode = ? WHERE id = ?",
                (json.dumps(form_data), "img2img", gid),
            )

    def test_get_params_returns_labelled_references_additively(self):
        result = self.query.get_params("g1", 0, self.user_id)

        assert [(r["field"], r["label"], r["kind"], r["available"]) for r in result["references"]] == [
            ("portrait", "Portrait", "image", True),
            ("refs", "refs", "audio", False),
        ]
        assert {"parameters", "models", "parameter_meta", "parameter_order"} <= set(result)

    def test_get_by_id_carries_the_same_references(self):
        detail = self.query.get_by_id("g1", self.user_id, True, False)

        assert [r["field"] for r in detail["references"]] == ["portrait", "refs"]
