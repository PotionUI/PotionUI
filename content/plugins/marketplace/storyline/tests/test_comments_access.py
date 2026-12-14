import pytest

from backend import service

from .builders import approved_clip, comment, frame_of, make, raises


@pytest.mark.parametrize(
    "action",
    [
        lambda agent, ids: service.approve_block(agent, ids["block"], True),
        lambda agent, ids: service.approve_block(agent, ids["block"], False),
        lambda agent, ids: service.approve_clip(agent, ids["clip"], True),
        lambda agent, ids: service.approve_clip(agent, ids["clip"], False),
        lambda agent, ids: service.resolve_comment(agent, ids["comment"], True),
        lambda agent, ids: service.resolve_comment(agent, ids["comment"], False),
        lambda agent, ids: service.pick_candidate(agent, ids["frame"], ids["candidate"]),
    ],
    ids=["approve_block", "unapprove_block", "approve_clip", "unapprove_clip", "resolve", "reopen", "pick"],
)
def test_the_agent_can_never_decide(world, action):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    candidates = service.add_candidates(world.agent, frame_of(tree, 1)["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    ids = {
        "block": tree["blocks"][1]["id"],
        "clip": clip["id"],
        "comment": comment(world.user, tree, "block", tree["blocks"][1]["id"])["id"],
        "frame": frame_of(tree, 1)["id"],
        "candidate": candidates[0]["id"],
    }
    with raises(403, "agent_not_allowed"):
        action(world.agent, ids)
    after = service.get_storyline(world.user, tree["id"])
    assert after["blocks"][1]["approved_at"] is None
    assert after["clips"][0]["approved_at"] is None
    assert after["comments"][0]["status"] == "open"
    assert after["blocks"][1]["frames"][0]["current_revision_id"] != candidates[0]["id"]


def test_approve_blocks_and_clips_as_the_user(world):
    tree = make(world.user)
    block = service.approve_block(world.user, tree["blocks"][0]["id"], True)
    assert block["approved_at"] and block["status"] == "approved"
    clip = approved_clip(world.user, tree, [1])
    with raises(409, "no_ready_revision"):
        service.approve_clip(world.user, clip["id"], True)
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    approved = service.approve_clip(world.user, clip["id"], True)
    assert approved["approved_at"] and approved["status"] == "approved"
    assert service.approve_clip(world.user, clip["id"], False)["approved_at"] is None


def test_resolve_and_reopen_as_the_user(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    resolved = service.resolve_comment(world.user, made["id"], True)
    assert resolved["status"] == "resolved" and resolved["resolved_at"]
    reopened = service.resolve_comment(world.user, made["id"], False)
    assert reopened["status"] == "open" and reopened["resolved_at"] is None


def test_replies_cannot_be_resolved(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    reply = service.add_comment(world.agent, tree["id"], {"parent_id": made["id"], "text": "On it"})
    with raises(409, "not_top_level"):
        service.resolve_comment(world.user, reply["id"], True)


def test_the_agent_can_comment_and_reply_but_only_the_author_edits_or_deletes(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"], "Make it darker")
    reply = service.add_comment(world.agent, tree["id"], {"parent_id": made["id"], "text": "Darker how?"})
    assert reply["author"] == {"kind": "agent", "label": "Claude"}
    assert reply["parent_id"] == made["id"] and reply["subject_id"] == tree["blocks"][0]["id"]
    with raises(403, "forbidden"):
        service.edit_comment(world.agent, made["id"], "x")
    with raises(403, "forbidden"):
        service.delete_comment(world.agent, made["id"])
    with raises(403, "forbidden"):
        service.edit_comment(world.user, reply["id"], "x")
    edited = service.edit_comment(world.agent, reply["id"], "Darker, like dusk?")
    assert edited["text"] == "Darker, like dusk?"
    service.delete_comment(world.user, made["id"])
    assert service.get_storyline(world.user, tree["id"])["comments"] == []


def test_a_user_and_an_agent_of_the_same_account_are_different_authors(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    with raises(403, "forbidden"):
        service.edit_comment(world.people.agent("u1", "Other"), made["id"], "hijack")


def test_replies_stay_on_the_thread_subject(world):
    tree = make(world.user, blocks=2)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    reply = service.add_comment(world.user, tree["id"], {"parent_id": made["id"], "text": "x", "pin": {"kind": "point", "x": 0.1, "y": 0.1}})
    assert reply["pin"] is None and reply["revision_id"] is None
    with raises(422, "validation_error"):
        service.add_comment(world.user, tree["id"], {"parent_id": made["id"], "subject_kind": "block", "subject_id": tree["blocks"][1]["id"], "text": "x"})
    with raises(422, "validation_error"):
        service.add_comment(world.user, tree["id"], {"parent_id": reply["id"], "text": "nested"})


def test_comment_validation(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    frame_id = frame_of(tree)["id"]
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [block_id]})
    bad = [
        {"subject_kind": "block", "subject_id": block_id, "text": "  "},
        {"subject_kind": "shot", "subject_id": block_id, "text": "x"},
        {"subject_kind": "block", "subject_id": block_id, "text": "x", "pin": {"kind": "point", "x": 0.5, "y": 0.5}},
        {"subject_kind": "frame", "subject_id": frame_id, "text": "x", "pin": {"kind": "point", "x": 1.5, "y": 0.5}},
        {"subject_kind": "frame", "subject_id": frame_id, "text": "x", "pin": {"kind": "box", "x": 0.8, "y": 0.1, "w": 0.5, "h": 0.2}},
        {"subject_kind": "frame", "subject_id": frame_id, "text": "x", "pin": {"kind": "box", "x": 0.1, "y": 0.1}},
        {"subject_kind": "frame", "subject_id": frame_id, "text": "x", "time_start_ms": 100},
        {"subject_kind": "clip", "subject_id": clip["id"], "text": "x", "time_start_ms": 900, "time_end_ms": 100},
        {"subject_kind": "clip", "subject_id": clip["id"], "text": "x", "time_end_ms": 100},
        {"subject_kind": "frame", "subject_id": frame_id, "text": "x", "revision_id": "ghost"},
        {"subject_kind": "block", "subject_id": "ghost", "text": "x"},
        {"subject_kind": "block", "subject_id": block_id, "text": "x" * 4001},
    ]
    for payload in bad:
        with pytest.raises(Exception) as caught:
            service.add_comment(world.user, tree["id"], payload)
        assert caught.value.status in (404, 422), payload


def test_comment_defaults_to_the_current_revision_and_keeps_pin_and_time(world):
    tree = make(world.user)
    frame = frame_of(tree)
    pin = {"kind": "box", "x": 0.2, "y": 0.3, "w": 0.4, "h": 0.2}
    made = comment(world.user, tree, "frame", frame["id"], "Look", pin=pin)
    assert made["revision_id"] == frame["current_revision_id"] and made["revision_number"] == 1
    assert made["pin"] == pin
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [tree["blocks"][0]["id"]]})
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    timed = comment(world.user, tree, "clip", clip["id"], "Cut here", time_start_ms=1000, time_end_ms=2000)
    assert (timed["time_start_ms"], timed["time_end_ms"], timed["revision_number"]) == (1000, 2000, 1)
    point = comment(world.user, tree, "clip", clip["id"], "One moment", time_start_ms=500)
    assert point["time_end_ms"] == 500


def test_comment_can_target_an_older_revision(world):
    tree = make(world.user)
    frame = frame_of(tree)
    first = service.get_storyline(world.user, tree["id"])["blocks"][0]["frames"][0]["revisions"][0]
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}})
    made = comment(world.user, tree, "frame", frame["id"], "Old", revision_id=first["id"])
    assert made["revision_number"] == 1


def test_other_users_cannot_see_or_change_a_storyline(world):
    tree = make(world.user)
    stranger = world.people.caller("u2", "Bob")
    block_id = tree["blocks"][0]["id"]
    with raises(404, "not_found"):
        service.get_storyline(stranger, tree["id"])
    with raises(404, "not_found"):
        service.update_block(stranger, block_id, {"title": "x"})
    with raises(404, "not_found"):
        service.add_comment(stranger, tree["id"], {"subject_kind": "block", "subject_id": block_id, "text": "x"})
    with raises(404, "not_found"):
        service.approve_block(stranger, block_id, True)
    with raises(404, "not_found"):
        service.delete_storyline(stranger, tree["id"])
    assert service.list_storylines(stranger)["storylines"] == []
    assert len(service.list_storylines(world.user)["storylines"]) == 1


def test_an_agent_of_another_account_sees_nothing(world):
    tree = make(world.user)
    with raises(404, "not_found"):
        service.get_storyline(world.people.agent("u2", "Claude"), tree["id"])


def test_admins_read_everything_but_write_nothing_of_others(world):
    tree = make(world.user)
    admin = world.people.caller("root", "Root", admin=True)
    assert service.get_storyline(admin, tree["id"])["id"] == tree["id"]
    assert service.activity(admin, tree["id"])["items"]
    assert service.feedback(admin, tree["id"])["storyline_id"] == tree["id"]
    assert service.list_storylines(admin)["storylines"] == []
    with raises(404, "not_found"):
        service.update_storyline(admin, tree["id"], {"title": "x"})
    with raises(404, "not_found"):
        service.approve_block(admin, tree["blocks"][0]["id"], True)


def test_unknown_ids_are_not_found(world):
    for call in (
        lambda: service.get_storyline(world.user, "ghost"),
        lambda: service.update_block(world.user, "ghost", {}),
        lambda: service.add_frame_revision(world.user, "ghost", {}),
        lambda: service.update_clip(world.user, "ghost", {}),
        lambda: service.resolve_comment(world.user, "ghost", True),
        lambda: service.add_block(world.user, "ghost", {"title": "x"}),
    ):
        with raises(404, "not_found"):
            call()


def test_every_change_is_recorded_in_the_activity_feed_newest_first(world):
    tree = make(world.user, blocks=1)
    block_id = tree["blocks"][0]["id"]
    service.approve_block(world.user, block_id, True)
    service.add_comment(world.agent, tree["id"], {"subject_kind": "block", "subject_id": block_id, "text": "Nice"})
    items = service.activity(world.user, tree["id"])["items"]
    assert [item["verb"] for item in items][:2] == ["comment.added", "block.approved"]
    assert items[0]["actor"] == {"kind": "agent", "label": "Claude"}
    assert items[0]["summary"] == "Claude commented on “Scene 1”"
    assert items[1]["summary"] == "Ada approved “Scene 1”"
    assert items[-1]["verb"] == "storyline.created"


def test_activity_pages_with_before_and_limit(world):
    tree = make(world.user, blocks=1)
    block_id = tree["blocks"][0]["id"]
    for index in range(5):
        service.update_block(world.user, block_id, {"title": f"Name {index}"})
    everything = service.activity(world.user, tree["id"])["items"]
    first = service.activity(world.user, tree["id"], limit=2)["items"]
    second = service.activity(world.user, tree["id"], limit=2, before=first[-1]["id"])["items"]
    assert [item["id"] for item in first + second] == [item["id"] for item in everything[:4]]
    with raises(404, "not_found"):
        service.activity(world.user, tree["id"], before="ghost")
