import pytest

from backend import service

from .builders import approved_clip, comment, frame_of, make


def status_of(world, tree, index=0):
    return service.get_storyline(world.user, tree["id"])["blocks"][index]["status"]


def test_new_block_is_draft(world):
    tree = make(world.user)
    assert [block["status"] for block in tree["blocks"]] == ["draft"] * 3


def test_open_comment_on_block_requests_changes(world):
    tree = make(world.user)
    comment(world.user, tree, "block", tree["blocks"][0]["id"])
    assert status_of(world, tree) == "changes_requested"
    assert status_of(world, tree, 1) == "draft"


def test_open_comment_on_frame_requests_changes_on_its_block(world):
    tree = make(world.user)
    comment(world.user, tree, "frame", frame_of(tree)["id"])
    assert status_of(world, tree) == "changes_requested"


def test_resolved_comment_returns_block_to_draft(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    service.resolve_comment(world.user, made["id"], True)
    assert status_of(world, tree) == "draft"


def test_addressed_comment_still_counts_as_changes_requested(world):
    tree = make(world.user)
    frame = frame_of(tree)
    made = comment(world.user, tree, "frame", frame["id"])
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [made["id"]]})
    block = service.get_storyline(world.user, tree["id"])["blocks"][0]
    assert block["status"] == "changes_requested"
    assert block["addressed_comments"] == 1
    assert block["open_comments"] == 0


def test_approval_wins_over_open_comments(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    comment(world.user, tree, "block", block_id)
    service.approve_block(world.user, block_id, True)
    assert status_of(world, tree) == "approved"


def test_unapprove_goes_back(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    service.approve_block(world.user, block_id, True)
    service.approve_block(world.user, block_id, False)
    assert status_of(world, tree) == "draft"


def test_approved_block_in_clip_without_take_is_in_clip(world):
    tree = make(world.user)
    approved_clip(world.user, tree, [0, 1])
    assert status_of(world, tree) == "in_clip"
    assert status_of(world, tree, 2) == "draft"


def test_clip_with_ready_take_makes_blocks_clip_ready(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0, 1])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    assert status_of(world, tree) == "clip_ready"
    assert status_of(world, tree, 1) == "clip_ready"


def test_open_clip_comment_holds_blocks_back_from_clip_ready(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0, 1])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    comment(world.user, tree, "clip", clip["id"])
    assert status_of(world, tree) == "in_clip"


def test_approved_clip_with_open_comment_is_clip_ready(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    comment(world.user, tree, "clip", clip["id"])
    service.approve_clip(world.user, clip["id"], True)
    assert status_of(world, tree) == "clip_ready"


def test_pending_clip_take_is_not_clip_ready(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    world.media.add_running("genv")
    service.add_clip_revision(world.agent, clip["id"], {"source": {"generation_id": "genv"}})
    assert status_of(world, tree) == "in_clip"


def test_clip_comment_does_not_flag_its_blocks(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0, 1])
    comment(world.user, tree, "clip", clip["id"])
    fresh = service.get_storyline(world.user, tree["id"])
    assert all(block["open_comments"] == 0 for block in fresh["blocks"])
    assert fresh["clips"][0]["open_comments"] == 1


def test_clip_status_walks_queued_generating_done_changes_approved(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])

    def now():
        return service.get_storyline(world.user, tree["id"])["clips"][0]["status"]

    assert now() == "queued"
    world.media.add_running("genv")
    first = service.add_clip_revision(world.agent, clip["id"], {"source": {"generation_id": "genv"}})
    assert now() == "generating"
    world.media.finish("genv", "vidx", kind="video")
    service.complete_pending("genv", "completed")
    assert now() == "done"
    made = comment(world.user, tree, "clip", clip["id"])
    assert now() == "changes_requested"
    service.resolve_comment(world.user, made["id"], True)
    assert now() == "done"
    service.approve_clip(world.user, clip["id"], True)
    assert now() == "approved"
    assert first["state"] == "pending"


def test_latest_pending_take_makes_clip_generating_even_when_current_is_ready(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    world.media.add_running("genv")
    service.add_clip_revision(world.agent, clip["id"], {"source": {"generation_id": "genv"}})
    assert service.get_storyline(world.user, tree["id"])["clips"][0]["status"] == "generating"


def test_summary_counts_cover_and_duration(world):
    tree = make(world.user)
    service.approve_block(world.user, tree["blocks"][0]["id"], True)
    comment(world.user, tree, "block", tree["blocks"][1]["id"])
    summary = service.list_storylines(world.user)["storylines"][0]
    assert summary["block_count"] == 3
    assert summary["duration_ms"] == 12000
    assert summary["status_counts"] == {"draft": 1, "changes_requested": 1, "approved": 1, "in_clip": 0, "clip_ready": 0}
    assert summary["cover_thumbnail_url"] == "/api/media/files/img1?size=medium"
    assert summary["created_by"] == {"kind": "user", "label": "Ada"}


def test_waiting_lists_addressed_comments_candidates_and_done_clips(world):
    tree = make(world.user)
    frame = frame_of(tree)
    made = comment(world.user, tree, "frame", frame["id"])
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [made["id"]]})
    other = frame_of(tree, 1)
    service.add_candidates(world.agent, other["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    clip = approved_clip(world.user, tree, [2])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    waiting = service.get_storyline(world.user, tree["id"])["waiting"]
    assert sorted(item["kind"] for item in waiting) == ["candidates", "clip_review", "comments"]
    by_kind = {item["kind"]: item for item in waiting}
    assert by_kind["comments"]["block_id"] == tree["blocks"][0]["id"]
    assert by_kind["candidates"]["frame_id"] == other["id"] and by_kind["candidates"]["count"] == 2
    assert by_kind["clip_review"]["clip_id"] == clip["id"]
    assert service.list_storylines(world.user)["storylines"][0]["waiting_count"] == 3


def test_waiting_empty_when_nothing_to_check(world):
    tree = make(world.user)
    comment(world.user, tree, "block", tree["blocks"][0]["id"])
    assert service.get_storyline(world.user, tree["id"])["waiting"] == []


@pytest.mark.parametrize("count,expected", [(0, "A"), (1, "B"), (25, "Z"), (26, "AA")])
def test_frame_letters(count, expected):
    from backend import validation

    assert validation.letter(count) == expected


def test_frames_are_lettered_by_position_unless_labelled(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    service.add_frame(world.user, block_id, {"role": "angle", "source": {"output_id": "img2"}})
    service.add_frame(world.user, block_id, {"role": "last", "label": "Dusk", "source": {"output_id": "img3"}})
    frames = service.get_storyline(world.user, tree["id"])["blocks"][0]["frames"]
    assert [frame["label"] for frame in frames] == ["A", "B", "Dusk"]
    assert [frame["role"] for frame in frames] == ["main", "angle", "last"]


def test_comment_numbers_follow_block_scope_and_ignore_replies(world):
    tree = make(world.user)
    block = tree["blocks"][0]
    first = comment(world.user, tree, "block", block["id"], "one")
    second = comment(world.user, tree, "frame", frame_of(tree)["id"], "two")
    service.add_comment(world.user, tree["id"], {"parent_id": first["id"], "text": "reply"})
    third = comment(world.user, tree, "block", block["id"], "three")
    elsewhere = comment(world.user, tree, "block", tree["blocks"][1]["id"], "x")
    clip = approved_clip(world.user, tree, [2])
    on_clip = comment(world.user, tree, "clip", clip["id"], "clip one")
    listed = {item["id"]: item for item in service.get_storyline(world.user, tree["id"])["comments"]}
    assert [listed[item["id"]]["number"] for item in (first, second, third)] == [1, 2, 3]
    assert listed[elsewhere["id"]]["number"] == 1
    assert listed[on_clip["id"]]["number"] == 1
    assert [reply["text"] for reply in listed[first["id"]]["replies"]] == ["reply"]
    assert len(listed) == 5


def test_summary_working_and_cover_thumbnails(world):
    tree = make(world.user, blocks=8)
    summary = service.list_storylines(world.user)["storylines"][0]
    assert summary["working"] is False
    assert summary["cover_thumbnails"] == ["/api/media/files/img1?size=medium"] * 6
    assert summary["cover_thumbnail_url"] == summary["cover_thumbnails"][0]
    world.media.add_running("genw")
    service.add_frame_revision(world.agent, frame_of(tree, 2)["id"], {"source": {"generation_id": "genw"}})
    assert service.list_storylines(world.user)["storylines"][0]["working"] is True
    full = service.get_storyline(world.user, tree["id"])
    assert full["working"] is True and len(full["cover_thumbnails"]) == 6
    world.media.finish("genw", "outw")
    service.complete_pending("genw", "completed")
    assert service.get_storyline(world.user, tree["id"])["working"] is False
