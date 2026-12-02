import asyncio
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from backend import core_bridge, service, tools
from backend.core_bridge import ToolContext

from .builders import approved_clip, comment, frame_of, make

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
ALL = [
    tools.StorylineListTool,
    tools.StorylineGetTool,
    tools.StorylineCreateTool,
    tools.StorylineUpdateTool,
    tools.StorylineBlockAddTool,
    tools.StorylineBlockUpdateTool,
    tools.StorylineBlockRemoveTool,
    tools.StorylineFrameSetTool,
    tools.StorylineFrameCandidatesTool,
    tools.StorylineClipGroupTool,
    tools.StorylineClipSetTool,
    tools.StorylineFeedbackTool,
    tools.StorylineCommentAddTool,
]


def run(tool_class, user_id="u1", origin=None, **arguments):
    context = ToolContext(user_id=user_id, origin=origin)
    return asyncio.run(tool_class().execute(context, **arguments))


def data(result):
    assert result.success, result.error
    return json.loads(result.data)


@pytest.fixture(autouse=True)
def capabilities(monkeypatch):
    monkeypatch.setattr(core_bridge, "capabilities", lambda user: {"image_generation": True, "video_generation": False})


def test_tool_names_are_the_documented_ones_and_unique():
    names = [tool().name for tool in ALL]
    assert names == [
        "storyline_list",
        "storyline_get",
        "storyline_create",
        "storyline_update",
        "storyline_block_add",
        "storyline_block_update",
        "storyline_block_remove",
        "storyline_frame_set",
        "storyline_frame_candidates",
        "storyline_clip_group",
        "storyline_clip_set",
        "storyline_feedback",
        "storyline_comment_add",
    ]
    assert len(set(names)) == len(names)


def test_tools_are_global_mcp_tools_with_llm_facing_schemas():
    for tool_class in ALL:
        tool = tool_class()
        assert tool.mcp is True and tool.modes is None and tool.context_group != "core"
        assert len(tool.description) > 40
        schema = tool.parameters
        assert schema["type"] == "object"
        for required in schema.get("required", []):
            assert required in schema["properties"]
        json.dumps(tool.to_schema())
    reads = {tool().name for tool in ALL if tool().read_only}
    assert reads == {"storyline_list", "storyline_get", "storyline_feedback"}


def test_manifest_declares_exactly_these_tools_and_the_hooks():
    manifest = yaml.safe_load((PLUGIN_ROOT / "manifest.yml").read_text())
    declared = [entry["class"].split(":")[1] for entry in manifest["tools"]]
    assert declared == [tool.__name__ for tool in ALL]
    assert all(entry["class"].startswith("backend.tools:") and entry.get("mcp") is True and "modes" not in entry for entry in manifest["tools"])
    hooks = {entry["hook"]: entry["handler"] for entry in manifest["hooks"]["backend"]}
    assert hooks["generation.after_complete"] == "hooks.generation_hooks.on_after_complete"
    assert hooks["notification_type.register"] == "hooks.notification_hooks.register_types"
    assert hooks["plugin.lifecycle.boot"] == "hooks.lifecycle_hooks.on_boot"
    assert manifest["id"] == "storyline" and manifest["license"] == "GPL-3.0" and manifest["category"] == "tools"
    assert manifest["api"]["module"] == "backend/api.py"


def test_manifest_handlers_resolve():
    import importlib

    manifest = yaml.safe_load((PLUGIN_ROOT / "manifest.yml").read_text())
    for entry in manifest["hooks"]["backend"]:
        module, _, function = entry["handler"].rpartition(".")
        assert callable(getattr(importlib.import_module(module), function))
    for entry in manifest["tools"]:
        module, _, name = entry["class"].partition(":")
        assert getattr(importlib.import_module(module), name).name.startswith("storyline_")


def test_create_builds_the_tree_as_the_agent_and_reports_capabilities(world):
    result = data(
        run(
            tools.StorylineCreateTool,
            origin={"kind": "mcp", "key_id": "k", "key_name": "Claude Desktop"},
            title="The last potion",
            brief="A witch",
            aspect="9:16",
            blocks=[
                {"title": "Opening", "intent": "Hook", "duration_s": 3.5, "frames": [{"role": "first", "label": "Start", "output_id": "img1"}]},
                {"title": "Brew"},
            ],
        )
    )
    assert result["aspect"] == "9:16" and (result["width"], result["height"]) == (720, 1280)
    assert [block["title"] for block in result["blocks"]] == ["Opening", "Brew"]
    assert result["blocks"][0]["duration_s"] == 3.5 and result["blocks"][1]["duration_s"] == 4.0
    assert result["blocks"][0]["frames"][0]["label"] == "Start" and result["blocks"][0]["frames"][0]["role"] == "first"
    assert result["blocks"][0]["frames"][0]["current"]["output_id"] == "img1"
    assert result["capabilities"] == {"image_generation": True, "video_generation": False}
    stored = service.get_storyline(world.user, result["id"])
    assert stored["created_by"] == {"kind": "agent", "label": "Claude Desktop"}


def test_chat_origin_labels_the_actor_agent(world):
    result = data(run(tools.StorylineCreateTool, origin={"kind": "chat"}, title="Chat made"))
    assert service.get_storyline(world.user, result["id"])["created_by"] == {"kind": "agent", "label": "Agent"}


def test_list_and_get_are_compact(world):
    tree = make(world.user)
    comment(world.user, tree, "block", tree["blocks"][0]["id"])
    listed = data(run(tools.StorylineListTool))["storylines"]
    assert listed[0]["id"] == tree["id"] and listed[0]["blocks"] == 3 and listed[0]["duration_s"] == 12.0
    compact = data(run(tools.StorylineGetTool, storyline_id=tree["id"]))
    assert compact["blocks"][0]["status"] == "changes_requested" and compact["blocks"][0]["open_comments"] == 1
    assert compact["blocks"][0]["frames"][0]["current"]["number"] == 1
    assert "thumbnail_url" not in json.dumps(compact)


def test_get_of_someone_elses_storyline_is_a_tool_error(world):
    tree = make(world.user)
    result = run(tools.StorylineGetTool, user_id="u2", storyline_id=tree["id"])
    assert not result.success and result.error.startswith("not_found:")


def test_update_and_block_tools(world):
    tree = make(world.user, blocks=1)
    renamed = data(run(tools.StorylineUpdateTool, storyline_id=tree["id"], title="Renamed", brief="New"))
    assert renamed["title"] == "Renamed" and renamed["brief"] == "New"
    added = data(run(tools.StorylineBlockAddTool, storyline_id=tree["id"], title="Coda", intent="End", duration_s=2.5, position=0))
    assert (added["title"], added["duration_ms"], added["position"]) == ("Coda", 2500, 0)
    moved = data(run(tools.StorylineBlockUpdateTool, block_id=added["id"], duration_s=6, position=1, title="Finale"))
    assert (moved["title"], moved["duration_ms"], moved["position"]) == ("Finale", 6000, 1)
    assert data(run(tools.StorylineBlockRemoveTool, block_id=added["id"])) == {"removed": added["id"]}
    assert len(service.get_storyline(world.user, tree["id"])["blocks"]) == 1


def test_bad_arguments_come_back_as_coded_errors(world):
    tree = make(world.user, blocks=1)
    result = run(tools.StorylineBlockUpdateTool, block_id=tree["blocks"][0]["id"], duration_s=0.001)
    assert not result.success and result.error.startswith("validation_error:")
    result = run(tools.StorylineFrameSetTool, block_id=tree["blocks"][0]["id"])
    assert not result.success and result.error.startswith("validation_error:")


def test_frame_set_adds_a_frame_or_revises_one_and_addresses_comments(world):
    tree = make(world.user, blocks=1)
    block_id = tree["blocks"][0]["id"]
    frame = frame_of(tree)
    made = comment(world.user, tree, "frame", frame["id"], "Eyes")
    added = data(run(tools.StorylineFrameSetTool, block_id=block_id, role="angle", label="Side", output_id="img2"))
    assert added["role"] == "angle" and added["label"] == "Side"
    revised = data(
        run(tools.StorylineFrameSetTool, block_id=block_id, frame_id=frame["id"], output_id="img3", message="Fixed", addresses=[made["id"]])
    )
    assert revised["number"] == 2 and revised["addresses"] == [made["id"]] and revised["created_by"]["kind"] == "agent"
    state = service.get_storyline(world.user, tree["id"])
    assert state["comments"][0]["status"] == "addressed"


def test_candidates_tool_and_the_user_picks(world):
    tree = make(world.user, blocks=1)
    frame = frame_of(tree)
    result = data(run(tools.StorylineFrameCandidatesTool, frame_id=frame["id"], message="Which?", sources=[{"output_id": "img2"}, {"generation_id": "gen-img3"}]))
    assert [item["state"] for item in result["candidates"]] == ["ready", "ready"]
    too_few = run(tools.StorylineFrameCandidatesTool, frame_id=frame["id"], sources=[{"output_id": "img2"}])
    assert not too_few.success


def test_clip_group_only_takes_approved_blocks(world):
    tree = make(world.user)
    ids = [block["id"] for block in tree["blocks"]]
    service.approve_block(world.user, ids[0], True)
    refused = run(tools.StorylineClipGroupTool, storyline_id=tree["id"], block_ids=ids[:2])
    assert not refused.success
    assert refused.error.startswith("blocks_not_approved:") and "Scene 2" in refused.error and "Scene 1" not in refused.error
    service.approve_block(world.user, ids[1], True)
    clip = data(run(tools.StorylineClipGroupTool, storyline_id=tree["id"], block_ids=ids[:2], title="Opening"))
    assert clip["block_ids"] == ids[:2] and clip["title"] == "Opening"


def test_clip_set_posts_a_take_and_cannot_approve(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    made = comment(world.user, tree, "clip", clip["id"], "Slow")
    take = data(run(tools.StorylineClipSetTool, clip_id=clip["id"], output_id="vid1", message="Faster", addresses=[made["id"]]))
    assert take["number"] == 1 and take["media_type"] == "video"
    state = service.get_storyline(world.user, tree["id"])
    assert state["clips"][0]["approved_at"] is None and state["comments"][0]["status"] == "addressed"
    wrong = run(tools.StorylineClipSetTool, clip_id=clip["id"], output_id="img2")
    assert not wrong.success and wrong.error.startswith("wrong_media_type:")


def test_comment_tool_writes_and_replies_as_the_agent(world):
    tree = make(world.user, blocks=1)
    block_id = tree["blocks"][0]["id"]
    made = data(run(tools.StorylineCommentAddTool, storyline_id=tree["id"], subject_kind="block", subject_id=block_id, text="Shall I cut it?"))
    assert made["author"]["kind"] == "agent" and made["status"] == "open"
    reply = data(run(tools.StorylineCommentAddTool, storyline_id=tree["id"], text="Or keep it?", parent_id=made["id"]))
    assert reply["parent_id"] == made["id"]
    clip = approved_clip(world.user, tree, [0])
    timed = data(run(tools.StorylineCommentAddTool, storyline_id=tree["id"], subject_kind="clip", subject_id=clip["id"], text="Cut", time_start_s=1.25, time_end_s=2))
    assert (timed["time_start_ms"], timed["time_end_ms"]) == (1250, 2000)


def test_no_tool_can_decide_for_the_user():
    names = {tool().name for tool in ALL}
    assert not [name for name in names if "approve" in name or "resolve" in name or "pick" in name]
    for tool_class in ALL:
        assert "approve" not in tool_class().parameters["properties"]


def test_feedback_attaches_crops_of_pinned_pictures(world, tmp_path):
    tree = make(world.user)
    path = tmp_path / "img1.png"
    Image.new("RGB", (300, 200), (200, 10, 10)).save(path)
    world.media.paths["img1"] = path
    pin = {"kind": "box", "x": 0.2, "y": 0.2, "w": 0.3, "h": 0.3}
    first = comment(world.user, tree, "frame", frame_of(tree)["id"], "Eyes", pin=pin)
    comment(world.user, tree, "block", tree["blocks"][0]["id"], "Plain")
    result = run(tools.StorylineFeedbackTool, storyline_id=tree["id"])
    report = data(result)
    assert [item["comment"]["id"] for item in report["items"]][0] == first["id"]
    assert report["items"][0]["crop_url"].endswith(f"/comments/{first['id']}/crop")
    images = [part for part in result.mcp_content if part["type"] == "image"]
    assert len(images) == 1 and images[0]["mimeType"] == "image/png" and images[0]["data"]
    assert result.image_data == images[0]["data"]


def test_feedback_without_pins_has_no_images(world):
    tree = make(world.user)
    comment(world.user, tree, "block", tree["blocks"][0]["id"], "Plain")
    result = run(tools.StorylineFeedbackTool, storyline_id=tree["id"])
    assert data(result)["items"][0]["crop_url"] is None
    assert result.mcp_content is None and result.image_data is None


def test_feedback_attaches_at_most_six_crops(world, tmp_path):
    tree = make(world.user)
    path = tmp_path / "img1.png"
    Image.new("RGB", (100, 100), (1, 1, 1)).save(path)
    world.media.paths["img1"] = path
    for index in range(8):
        comment(world.user, tree, "frame", frame_of(tree)["id"], f"c{index}", pin={"kind": "point", "x": 0.5, "y": 0.5})
    result = run(tools.StorylineFeedbackTool, storyline_id=tree["id"])
    assert len([part for part in result.mcp_content if part["type"] == "image"]) == tools.MAX_CROPS
    assert len(data(result)["items"]) == 8


def test_unknown_user_is_a_tool_error(world, monkeypatch):
    monkeypatch.setattr(core_bridge, "get_user", lambda user_id: None)
    result = run(tools.StorylineListTool)
    assert not result.success and result.error.startswith("not_found:")
