import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from src.features.llm.tools.base import ToolContext
from src.features.llm.tools.builtin.generation_loop_tools import GetGenerationResultsTool
from src.features.llm.tools.builtin.notes_tools import (
    AddNoteTool,
    GetNoteTool,
    ListNotesTool,
    ReplyToNoteTool,
    ResolveNoteTool,
)
from src.features.llm.tools.registry import ToolRegistry
from src.features.llm.tools.builtin import register_builtin_tools
from src.features.mcp.catalog import build_catalog
from src.features.mcp.tool_policy import POLICY_ALL_ON, POLICY_READ_ONLY_ON, LevelPolicy, ToolState, resolve_state
from src.features.notes.manager import Actor
from tests.features.notes.support import ManagerTestBase

ORIGIN = {"kind": "mcp", "key_id": "k1", "key_name": "Claude Desktop"}


class ToolBase(ManagerTestBase):
    def context(self, user_id="u1", notes="manager", origin=ORIGIN, **extra):
        return ToolContext(
            user_id=user_id,
            origin=origin,
            notes=self.manager if notes == "manager" else notes,
            session_metadata={"request_origin": "http://potion.test"},
            **extra,
        )

    def call(self, tool, user_id="u1", notes="manager", origin=ORIGIN, **arguments):
        result = asyncio.run(tool.execute(self.context(user_id, notes, origin), **arguments))
        return result, (json.loads(result.data) if result.success else None)

    def note(self, **body):
        body.setdefault("text", "left hand has six fingers")
        return self.manager.create_for_output("u1", "f1", body)["id"]


class TestListNotes(ToolBase):
    def test_lists_notes_with_time_in_seconds(self):
        self.manager.create_for_output(
            "u1", "v1", {"text": "jitter", "tags": ["motion"], "time": {"start_ms": 2400, "end_ms": 3100}}
        )

        result, data = self.call(ListNotesTool())

        assert result.success
        assert data["next_cursor"] is None
        note = data["notes"][0]
        assert note["text"] == "jitter" and note["tags"] == ["motion"] and note["status"] == "open"
        assert note["time"] == {"start_s": 2.417, "end_s": 3.083}
        assert note["target"] == {"kind": "output", "generation_id": "gv", "output_id": "v1"}
        assert note["has_unread_reply"] is False and note["pin"] is None

    def test_filters_and_paging(self):
        for text in ("a", "b", "c"):
            self.note(text=text)
        resolved = self.note(text="done")
        self.manager.resolve("u1", resolved)

        first = (self.call(ListNotesTool(), limit=2, status="open"))[1]
        second = (self.call(ListNotesTool(), limit=2, status="open", cursor=first["next_cursor"]))[1]
        closed = (self.call(ListNotesTool(), status="resolved"))[1]

        assert [n["text"] for n in first["notes"]] == ["c", "b"]
        assert [n["text"] for n in second["notes"]] == ["a"]
        assert [n["text"] for n in closed["notes"]] == ["done"]

    def test_bad_arguments_are_refused(self):
        for arguments in ({"source": "x"}, {"status": "x"}, {"limit": "many"}, {"bogus": 1}):
            result, _ = self.call(ListNotesTool(), **arguments)

            assert not result.success

    def test_only_the_key_owners_notes_are_listed(self):
        self.note()

        _, data = self.call(ListNotesTool(), user_id="u2")

        assert data["notes"] == []

    def test_an_admin_key_owner_sees_nobody_elses_notes(self):
        self.note()
        self.create_test_user("admin", "admin", "admin@example.com")

        context = self.context("admin")
        context.is_admin = True
        context.acts_as_admin = True
        result = asyncio.run(ListNotesTool().execute(context))

        assert json.loads(result.data)["notes"] == []


class TestGetNote(ToolBase):
    def test_returns_the_note_in_full(self):
        note_id = self.note(pin={"kind": "point", "x": 0.4, "y": 0.6}, tags=["hands"])
        self.manager.add_message("u1", note_id, "on it", actor=Actor("mcp", "Claude Desktop", "k1"))
        facade = Mock()
        facade.get_by_id_async = AsyncMock(return_value={
            "preset_id": "native/SDXL/x", "mode": "txt2img", "status": "completed",
            "parameters": {"seed": [7]}, "error_message": None,
        })

        result = asyncio.run(GetNoteTool().execute(self.context(generation_history_facade=facade), note_id=note_id))
        data = json.loads(result.data)

        assert result.success
        assert data["id"] == note_id and data["pin"] == {"kind": "point", "x": 0.4, "y": 0.6}
        assert data["output"] == {"file_id": "f1", "url": "http://potion.test/api/media/files/f1", "media_type": "image", "width": 100, "height": 50}
        assert data["generation"] == {"id": "g1", "preset_id": "native/SDXL/x", "mode": "txt2img", "status": "completed", "params": {"seed": [7]}}
        assert data["run_errors"] == []
        assert [m["author"] for m in data["thread"]] == ["mcp"]
        assert data["thread"][0]["origin_label"] == "Claude Desktop"
        assert data["details_url"] == f"http://potion.test/history?generation=g1&note={note_id}"
        assert data["linked_generations"] == []

    def test_a_video_note_reports_time_and_fps(self):
        note_id = self.manager.create_for_output("u1", "v1", {"text": "x", "time": {"start_ms": 1000}})["id"]

        _, data = self.call(GetNoteTool(), note_id=note_id)

        assert data["time"] == {"start_s": 1.0, "end_s": 1.0, "fps": 24.0}

    def test_a_library_upload_note_has_no_generation(self):
        self.add_upload("up1")
        note_id = self.manager.create_for_library_item("u1", "up1", {"text": "soft"})["id"]

        _, data = self.call(GetNoteTool(), note_id=note_id)

        assert "generation" not in data and data["run_errors"] == []
        assert data["output"]["library_item_id"] == "up1" and "file_id" not in data["output"]
        assert data["details_url"] == f"http://potion.test/library?item=up1&note={note_id}"

    def test_failed_runs_are_reported(self):
        note_id = self.note()
        facade = Mock()
        facade.get_by_id_async = AsyncMock(return_value={
            "preset_id": "p", "mode": "txt2img", "status": "failed", "error_code": "oom", "error_user_message": "Out of memory",
        })

        result = asyncio.run(GetNoteTool().execute(self.context(generation_history_facade=facade), note_id=note_id))

        assert json.loads(result.data)["run_errors"] == [{"error_code": "oom", "error_user_message": "Out of memory"}]

    def test_reading_does_not_mark_anything_read(self):
        note_id = self.manager.create_for_output(
            "u1", "f1", {"text": "x"}, Actor("mcp", "C", "k1")
        )["id"]

        self.call(GetNoteTool(), note_id=note_id)

        assert self.manager.get("u1", note_id)["unread_count"] == 1

    def test_another_users_note_looks_like_a_missing_one(self):
        note_id = self.note()

        missing = self.call(GetNoteTool(), note_id="nope")
        foreign = self.call(GetNoteTool(), user_id="u2", note_id=note_id)

        assert not missing[0].success and not foreign[0].success
        assert missing[0].error == foreign[0].error


class TestWrites(ToolBase):
    def test_reply_is_stored_as_the_client_and_notifies(self):
        note_id = self.note()
        sent = []
        self.manager.observe(lambda event, note, actor, message: sent.append((event, actor.label)))

        _, data = self.call(ReplyToNoteTool(), note_id=note_id, text="Looking at it")

        detail = self.manager.get("u1", note_id)
        assert data == {"note_id": note_id, "message_id": detail["thread"][0]["id"], "status": "open"}
        assert (detail["thread"][0]["author"], detail["thread"][0]["origin_label"]) == ("mcp", "Claude Desktop")
        assert sent == [("message", "Claude Desktop")]

    def test_reply_can_link_a_follow_up_generation(self):
        note_id = self.note()
        self.add_generation("g9")

        self.call(ReplyToNoteTool(), note_id=note_id, text="rerun", follow_up_generation_id="g9")

        assert self.manager.get("u1", note_id)["linked_generation_ids"] == ["g9"]

    def test_resolve_is_idempotent_and_labelled(self):
        note_id = self.note()

        first = (self.call(ResolveNoteTool(), note_id=note_id, text="fixed"))[1]
        second = (self.call(ResolveNoteTool(), note_id=note_id))[1]

        detail = self.manager.get("u1", note_id)
        assert first == second == {"note_id": note_id, "status": "resolved"}
        assert (detail["resolved_by"], detail["resolved_by_label"]) == ("mcp", "Claude Desktop")
        assert [m["kind"] for m in detail["thread"]] == ["resolve"]

    def test_add_note_on_an_output_with_a_pin_and_time_in_seconds(self):
        _, data = self.call(
            AddNoteTool(), output_id="v1", text="flicker", tags=["motion"],
            pin={"kind": "box", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}, time={"start_s": 2.4, "end_s": 3.1},
        )

        detail = self.manager.get("u1", data["note_id"])
        assert data["status"] == "open"
        assert detail["origin"] == "mcp" and detail["origin_label"] == "Claude Desktop"
        assert detail["time"] == {"start_ms": 2417, "end_ms": 3083} and detail["pin"]["kind"] == "box"
        assert detail["unread_count"] == 1

    def test_add_note_on_a_library_item(self):
        self.add_upload("up1")

        _, data = self.call(AddNoteTool(), library_item_id="up1", text="soft focus")

        assert self.manager.get("u1", data["note_id"])["target"]["library_item_id"] == "up1"

    def test_non_finite_numbers_are_refused(self):
        for arguments in (
            {"output_id": "f1", "text": "x", "pin": {"kind": "point", "x": float("nan"), "y": 0.1}},
            {"output_id": "v1", "text": "x", "time": {"start_s": float("inf")}},
            {"output_id": "v1", "text": "x", "time": {"start_s": 1, "end_s": float("nan")}},
        ):
            result, _ = self.call(AddNoteTool(), **arguments)

            assert not result.success, arguments

    def test_add_note_needs_exactly_one_target(self):
        for arguments in ({"text": "x"}, {"text": "x", "output_id": "f1", "library_item_id": "up1"}):
            result, _ = self.call(AddNoteTool(), **arguments)

            assert not result.success and "exactly one" in result.error

    def test_bad_input_is_reported_in_plain_words(self):
        note_id = self.note()
        cases = [
            (AddNoteTool(), {"output_id": "f1", "text": "x", "tags": ["nope"]}, "nope"),
            (AddNoteTool(), {"output_id": "f1", "text": "x", "pin": {"kind": "point", "x": 2, "y": 0}}, "pin"),
            (AddNoteTool(), {"output_id": "f1", "text": "x", "time": {"start_s": 1}}, "time"),
            (AddNoteTool(), {"output_id": "missing", "text": "x"}, "output"),
            (ReplyToNoteTool(), {"note_id": note_id, "text": ""}, "text"),
            (ReplyToNoteTool(), {"note_id": note_id, "text": "x", "follow_up_generation_id": "zzz"}, "follow_up"),
            (ResolveNoteTool(), {"note_id": "zzz"}, "not found"),
        ]
        for tool, arguments, fragment in cases:
            result, _ = self.call(tool, **arguments)

            assert not result.success and fragment in result.error, (tool.name, result.error)

    def test_nobody_can_write_to_another_users_note(self):
        note_id = self.note()

        for tool, arguments in (
            (ReplyToNoteTool(), {"note_id": note_id, "text": "x"}),
            (ResolveNoteTool(), {"note_id": note_id}),
            (AddNoteTool(), {"output_id": "f1", "text": "x"}),
        ):
            result, _ = self.call(tool, user_id="u2", **arguments)

            assert not result.success

        assert self.manager.get("u1", note_id)["thread"] == []


class TestAvailability(ToolBase):
    def test_every_tool_says_so_when_notes_are_not_wired(self):
        for tool in (ListNotesTool(), GetNoteTool(), ReplyToNoteTool(), ResolveNoteTool(), AddNoteTool()):
            result, _ = self.call(tool, notes=None)

            assert not result.success and "not available" in result.error

    def test_tools_are_mcp_tools_in_the_notes_group_and_only_the_three_writes_write(self):
        tools = [ListNotesTool(), GetNoteTool(), ReplyToNoteTool(), ResolveNoteTool(), AddNoteTool()]

        assert all(tool.mcp and tool.group == "Notes" for tool in tools)
        assert {tool.name for tool in tools if tool.writes} == {"reply_to_note", "resolve_note", "add_note"}

    def test_writes_are_off_by_default_under_the_read_only_policy_and_reads_are_on(self):
        registry = ToolRegistry()
        register_builtin_tools(registry)
        catalogue = {entry.name: entry for entry in build_catalog(registry)}
        ceiling, default = LevelPolicy(POLICY_ALL_ON), LevelPolicy(POLICY_READ_ONLY_ON)

        states = {
            name: resolve_state(name, catalogue[name].writes, catalogue[name].unavailable_reason, ceiling, default)
            for name in ("list_notes", "get_note", "reply_to_note", "resolve_note", "add_note")
        }

        assert states == {
            "list_notes": ToolState.ON, "get_note": ToolState.ON,
            "reply_to_note": ToolState.OFF, "resolve_note": ToolState.OFF, "add_note": ToolState.OFF,
        }


class TestExtendedTools(ToolBase):
    def test_generation_results_carry_each_outputs_notes(self):
        open_id = self.note(tags=["hands"], pin={"kind": "point", "x": 0.2, "y": 0.2})
        done_id = self.note(text="done")
        self.manager.resolve("u1", done_id)
        facade = Mock()
        facade.get_by_id_async = AsyncMock(return_value={
            "files": [
                {"id": "f1", "file_type": "image", "is_final": True, "file_path": "a.png"},
                {"id": "f2", "file_type": "image", "is_final": True, "file_path": "b.png"},
            ],
            "parameters": {}, "preset_id": "p", "mode": "txt2img",
        })
        from src.features.llm.tools.builtin import generation_loop_tools as loop

        async def finished(context, generation_id):
            return object()

        async def status(context, generation_id, run):
            return {"status": "completed", "finished": True}

        original = (loop.find_run, loop.status_payload)
        loop.find_run, loop.status_payload = finished, status
        try:
            result = asyncio.run(GetGenerationResultsTool().execute(
                self.context(generation_history_facade=facade), generation_id="g1", max_images=0
            ))
        finally:
            loop.find_run, loop.status_payload = original

        files = {f["file_id"]: f for f in json.loads(result.data)["files"]}
        assert files["f1"]["open_notes"] == 1
        assert [n["id"] for n in files["f1"]["notes"]] == [open_id, done_id]
        assert files["f1"]["notes"][0] == {
            "id": open_id, "status": "open", "tags": ["hands"], "text": "left hand has six fingers",
            "pin": {"kind": "point", "x": 0.2, "y": 0.2}, "time": None,
        }
        assert files["f2"]["open_notes"] == 0 and files["f2"]["notes"] == []

    def test_generation_results_are_unchanged_without_the_notes_service(self):
        facade = Mock()
        facade.get_by_id_async = AsyncMock(return_value={
            "files": [{"id": "f1", "file_type": "image", "is_final": True, "file_path": "a.png"}],
            "parameters": {}, "preset_id": "p", "mode": "txt2img",
        })
        from src.features.llm.tools.builtin import generation_loop_tools as loop

        async def finished(context, generation_id):
            return object()

        async def status(context, generation_id, run):
            return {"status": "completed", "finished": True}

        original = (loop.find_run, loop.status_payload)
        loop.find_run, loop.status_payload = finished, status
        try:
            result = asyncio.run(GetGenerationResultsTool().execute(
                self.context(notes=None, generation_history_facade=facade), generation_id="g1", max_images=0
            ))
        finally:
            loop.find_run, loop.status_payload = original

        entry = json.loads(result.data)["files"][0]
        assert "notes" not in entry and "open_notes" not in entry

    def test_search_gallery_filters_and_reports_note_counts(self):
        from src.features.llm.tools.builtin.search_gallery_tool import SearchGalleryTool

        self.note(tags=["faces"])
        self.manager.create_for_output("u1", "v1", {"text": "x", "tags": ["hands"]})
        resolved = self.note(text="old", tags=["colour"])
        self.manager.resolve("u1", resolved)
        self.add_generation("g-clean")
        indexer = Mock()
        indexer.vision_embedder = None
        indexer.search_gallery.return_value = [
            {"file_id": "f1", "generation_id": "g1", "similarity": 0.9},
            {"file_id": "v1", "generation_id": "gv", "similarity": 0.8},
            {"file_id": "x", "generation_id": "g-clean", "similarity": 0.7},
        ]
        indexer.describe_files.return_value = {}
        tool = SearchGalleryTool()

        def search(**arguments):
            result = asyncio.run(tool.execute(self.context(media_indexer=indexer), queries=["hand"], **arguments))
            return json.loads(result.data)["results"][0]["matches"]

        everything = search()
        open_only = search(has_open_notes=True)
        faces = search(note_tag="faces")
        colour_open = search(note_tag="colour", has_open_notes=True)

        assert {m["generation_id"]: (m["notes_open"], m["notes_total"]) for m in everything if "notes_open" in m} == {
            "g1": (1, 2), "gv": (1, 1), "g-clean": (0, 0),
        }
        assert [m["generation_id"] for m in open_only] == ["g1", "gv"]
        assert [m["generation_id"] for m in faces] == ["g1"]
        assert colour_open == []

    def test_search_gallery_without_the_notes_service_refuses_note_filters_but_otherwise_works(self):
        from src.features.llm.tools.builtin.search_gallery_tool import SearchGalleryTool

        indexer = Mock()
        indexer.vision_embedder = None
        indexer.search_gallery.return_value = [{"file_id": "f1", "generation_id": "g1", "similarity": 0.9}]
        indexer.describe_files.return_value = {}
        context = self.context(notes=None, media_indexer=indexer)

        refused = asyncio.run(SearchGalleryTool().execute(context, queries=["x"], has_open_notes=True))
        plain = asyncio.run(SearchGalleryTool().execute(context, queries=["x"]))

        assert not refused.success
        assert "notes_open" not in json.loads(plain.data)["results"][0]["matches"][0]

    def test_list_library_items_reports_and_filters_by_open_notes(self):
        from types import SimpleNamespace

        from src.features.library.collaborators import LibraryCollaborators
        from src.features.library.repository import LibraryRepository
        from src.features.llm.tools.builtin.library_items_tool import ListLibraryItemsTool
        from src.features.media.upload_repository import UploadRepository

        collaborators = LibraryCollaborators(
            repository=LibraryRepository(),
            upload_repository=UploadRepository(),
            tag_repository=SimpleNamespace(get_upload_tags_bulk=lambda ids: {}, get_upload_tags=lambda i: []),
            file_repository=None, file_resolver=None, file_store=None, storage_driver=None,
            note_counts=self.repository.counts_for_library,
        )
        self.add_upload("copy", source_generation_id="g1", source_output_id="f1")
        self.add_upload("quiet")
        self.note()

        def listing(notes="manager", **arguments):
            result = asyncio.run(ListLibraryItemsTool().execute(
                self.context(notes=notes, library_collaborators=collaborators), **arguments
            ))
            return {item["id"]: item for item in json.loads(result.data)["items"]}

        everything = listing()
        filtered = listing(has_open_notes=True)
        bare = listing(notes=None)

        assert (everything["copy"]["notes_open"], everything["copy"]["notes_total"]) == (1, 1)
        assert (everything["quiet"]["notes_open"], everything["quiet"]["notes_total"]) == (0, 0)
        assert list(filtered) == ["copy"]
        assert "notes_open" not in bare["copy"]

    def test_search_gallery_note_filters_count_toward_the_limit(self):
        from src.features.llm.tools.builtin.search_gallery_tool import SearchGalleryTool

        hits = []
        for index in range(5):
            generation_id = f"gx{index}"
            self.add_generation(generation_id)
            self.add_output(f"fx{index}", generation_id)
            hits.append({"file_id": f"fx{index}", "generation_id": generation_id, "similarity": 0.9 - index / 10})
        for index in (3, 4):
            self.manager.create_for_output("u1", f"fx{index}", {"text": "bad", "tags": ["faces"]})
        indexer = Mock()
        indexer.vision_embedder = None
        indexer.search_gallery.return_value = hits
        indexer.describe_files.return_value = {}

        def search(**arguments):
            result = asyncio.run(SearchGalleryTool().execute(
                self.context(media_indexer=indexer), queries=["x"], limit=2, **arguments
            ))
            return [m["generation_id"] for m in json.loads(result.data)["results"][0]["matches"]]

        assert search() == ["gx0", "gx1"]
        assert search(has_open_notes=True) == ["gx3", "gx4"]
        assert search(note_tag="faces") == ["gx3", "gx4"]

    def test_search_gallery_text_path_narrows_the_history_query(self):
        from src.features.llm.tools.builtin.search_gallery_tool import SearchGalleryTool

        self.note(tags=["faces"])
        facade = Mock()
        facade.get_history_async = AsyncMock(return_value={"generations": []})

        for arguments, expected in (
            ({"has_open_notes": True}, {"has_open_notes": True}),
            ({"note_tag": "faces"}, {"has_open_notes": False, "note_tag": "faces"}),
            ({"note_tag": "faces", "has_open_notes": True}, {"has_open_notes": True, "note_tag": "faces"}),
        ):
            facade.get_history_async.reset_mock()
            asyncio.run(SearchGalleryTool().execute(
                self.context(generation_history_facade=facade), queries=["x"], **arguments
            ))

            kwargs = facade.get_history_async.call_args.kwargs
            assert {k: kwargs[k] for k in expected} == expected
