from backend import service

from .builders import comment, frame_of, make, raises


def frame_state(world, tree, block=0, frame=0):
    return service.get_storyline(world.user, tree["id"])["blocks"][block]["frames"][frame]


def test_first_revision_is_number_one_and_current(world):
    tree = make(world.user)
    frame = frame_state(world, tree)
    revision = frame["revisions"][0]
    assert revision["number"] == 1
    assert frame["current_revision_id"] == revision["id"]
    assert revision["url"] == "/api/media/files/img1"
    assert revision["thumbnail_url"] == "/api/media/files/img1?size=medium"
    assert (revision["width"], revision["height"], revision["media_type"]) == (640, 360, "image")


def test_new_revision_becomes_current_and_numbers_increase(world):
    tree = make(world.user)
    frame = frame_of(tree)
    second = service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "message": "Warmer"})
    third = service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img3"}})
    assert (second["number"], third["number"]) == (2, 3)
    assert second["message"] == "Warmer" and third["message"] is None
    assert second["created_by"] == {"kind": "agent", "label": "Claude"}
    state = frame_state(world, tree)
    assert state["current_revision_id"] == third["id"]
    assert [item["number"] for item in state["revisions"]] == [1, 2, 3]


def test_switching_back_to_an_older_revision(world):
    tree = make(world.user)
    frame = frame_of(tree)
    first = frame_state(world, tree)["revisions"][0]
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}})
    switched = service.set_frame_current(world.user, frame["id"], first["id"])
    assert switched["current_revision_id"] == first["id"]
    with raises(404, "not_found"):
        service.set_frame_current(world.user, frame["id"], "missing")


def test_revision_numbers_are_per_frame(world):
    tree = make(world.user, blocks=2)
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"output_id": "img2"}})
    other = service.add_frame_revision(world.agent, frame_of(tree, 1)["id"], {"source": {"output_id": "img2"}})
    assert other["number"] == 2


def test_addresses_mark_comments_addressed_with_the_revision(world):
    tree = make(world.user)
    frame = frame_of(tree)
    pinned = comment(world.user, tree, "frame", frame["id"], "Eyes", pin={"kind": "point", "x": 0.4, "y": 0.2})
    on_block = comment(world.user, tree, "block", tree["blocks"][0]["id"], "Mood")
    untouched = comment(world.user, tree, "frame", frame["id"], "Other")
    revision = service.add_frame_revision(
        world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [pinned["id"], on_block["id"]]}
    )
    assert revision["addresses"] == [pinned["id"], on_block["id"]]
    listed = {item["id"]: item for item in service.get_storyline(world.user, tree["id"])["comments"]}
    for item in (pinned, on_block):
        assert listed[item["id"]]["status"] == "addressed"
        assert listed[item["id"]]["addressed_revision_id"] == revision["id"]
        assert listed[item["id"]]["addressed_revision_number"] == 2
    assert listed[untouched["id"]]["status"] == "open"
    assert listed[untouched["id"]]["addressed_revision_id"] is None


def test_addressing_a_comment_of_another_subject_is_refused(world):
    tree = make(world.user, blocks=2)
    stranger = comment(world.user, tree, "frame", frame_of(tree, 1)["id"])
    with raises(422, "validation_error"):
        service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"output_id": "img2"}, "addresses": [stranger["id"]]})
    with raises(422, "validation_error"):
        service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"output_id": "img2"}, "addresses": ["nope"]})
    assert len(frame_state(world, tree)["revisions"]) == 1


def test_addressing_does_not_reopen_resolved_comments(world):
    tree = make(world.user)
    frame = frame_of(tree)
    made = comment(world.user, tree, "frame", frame["id"])
    service.resolve_comment(world.user, made["id"], True)
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [made["id"]]})
    assert service.get_storyline(world.user, tree["id"])["comments"][0]["status"] == "resolved"


def test_reopen_clears_the_addressed_revision(world):
    tree = make(world.user)
    frame = frame_of(tree)
    made = comment(world.user, tree, "frame", frame["id"])
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [made["id"]]})
    reopened = service.resolve_comment(world.user, made["id"], False)
    assert reopened["status"] == "open" and reopened["addressed_revision_id"] is None


def test_clip_revisions_address_clip_comments(world):
    tree = make(world.user)
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [tree["blocks"][0]["id"]]})
    made = comment(world.user, tree, "clip", clip["id"], "Too slow", time_start_ms=1000, time_end_ms=2500)
    revision = service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}, "addresses": [made["id"]]})
    state = service.get_storyline(world.user, tree["id"])
    assert state["comments"][0]["status"] == "addressed"
    assert state["comments"][0]["addressed_revision_id"] == revision["id"]
    assert state["clips"][0]["current_revision_id"] == revision["id"]
    assert revision["media_type"] == "video" and revision["duration_ms"] == 4000


def test_frames_take_pictures_and_clips_take_videos(world):
    tree = make(world.user)
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [tree["blocks"][0]["id"]]})
    with raises(422, "wrong_media_type"):
        service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"output_id": "vid1"}})
    with raises(422, "wrong_media_type"):
        service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "img2"}})


def test_unknown_or_missing_sources_are_refused(world):
    tree = make(world.user)
    frame = frame_of(tree)
    with raises(404, "not_found"):
        service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "ghost"}})
    with raises(404, "not_found"):
        service.add_frame_revision(world.agent, frame["id"], {"source": {"library_item_id": "ghost"}})
    with raises(404, "not_found"):
        service.add_frame_revision(world.agent, frame["id"], {"source": {"generation_id": "ghost"}})
    with raises(422, "validation_error"):
        service.add_frame_revision(world.agent, frame["id"], {"source": {}})
    with raises(422, "validation_error"):
        service.add_frame_revision(world.agent, frame["id"], {"source": "img2"})


def test_library_source_gets_size_from_the_file(world, tmp_path):
    tree = make(world.user)
    world.media.add_library("lib1", path=tmp_path / "x.png")
    revision = service.add_frame_revision(world.user, frame_of(tree)["id"], {"source": {"library_item_id": "lib1"}})
    assert revision["library_item_id"] == "lib1"
    assert revision["url"] == "/api/media/uploads/lib1.png"
    assert (revision["width"], revision["height"]) == (320, 200)
    assert revision["created_by"] == {"kind": "user", "label": "Ada"}


def test_generation_source_that_is_done_uses_its_file_and_seed(world):
    tree = make(world.user)
    world.media.add_output("fresh", "genx")
    world.media.seeds["genx"] = 1234
    revision = service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genx"}})
    assert revision["state"] == "ready" and revision["output_id"] == "fresh" and revision["seed"] == 1234
    assert revision["generation_id"] == "genx"


def test_generation_source_still_running_is_pending_and_current(world):
    tree = make(world.user)
    world.media.add_running("genr")
    revision = service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    assert revision["state"] == "pending" and revision["url"] is None and revision["generation_id"] == "genr"
    assert frame_state(world, tree)["current_revision_id"] == revision["id"]


def test_failed_generation_source_does_not_become_current(world):
    tree = make(world.user)
    world.media.add_running("genf", "failed")
    before = frame_state(world, tree)["current_revision_id"]
    revision = service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genf"}})
    assert revision["state"] == "failed"
    assert frame_state(world, tree)["current_revision_id"] == before


def test_candidates_need_two_to_four_sources_and_share_a_group(world):
    tree = make(world.user)
    frame = frame_of(tree)
    with raises(422, "validation_error"):
        service.add_candidates(world.agent, frame["id"], {"sources": [{"output_id": "img2"}]})
    with raises(422, "validation_error"):
        service.add_candidates(world.agent, frame["id"], {"sources": [{"output_id": "img2"}] * 5})
    created = service.add_candidates(
        world.agent, frame["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}, {"output_id": "img4"}], "message": "Pick"}
    )
    assert [item["number"] for item in created] == [2, 3, 4]
    assert len({item["candidate_group"] for item in created}) == 1 and created[0]["candidate_group"]
    assert {item["candidate_state"] for item in created} == {"pending"}
    assert frame_state(world, tree)["current_revision_id"] == frame_state(world, tree)["revisions"][0]["id"]


def test_picking_a_candidate_makes_it_current_and_dismisses_the_rest(world):
    tree = make(world.user)
    frame = frame_of(tree)
    created = service.add_candidates(world.agent, frame["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    picked = service.pick_candidate(world.user, frame["id"], created[1]["id"])
    assert picked["current_revision_id"] == created[1]["id"]
    states = {item["id"]: item["candidate_state"] for item in picked["revisions"]}
    assert states[created[1]["id"]] == "picked" and states[created[0]["id"]] == "dismissed"
    with raises(409, "not_a_candidate"):
        service.pick_candidate(world.user, frame["id"], created[0]["id"])


def test_only_candidates_of_the_frame_can_be_picked(world):
    tree = make(world.user, blocks=2)
    created = service.add_candidates(world.agent, frame_of(tree)["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    with raises(404, "not_found"):
        service.pick_candidate(world.user, frame_of(tree, 1)["id"], created[0]["id"])
    with raises(409, "not_a_candidate"):
        service.pick_candidate(world.user, frame_of(tree)["id"], frame_state(world, tree)["revisions"][0]["id"])


def test_a_pending_candidate_cannot_be_picked_yet(world):
    tree = make(world.user)
    world.media.add_running("genc")
    created = service.add_candidates(world.agent, frame_of(tree)["id"], {"sources": [{"generation_id": "genc"}, {"output_id": "img3"}]})
    with raises(409, "revision_not_ready"):
        service.pick_candidate(world.user, frame_of(tree)["id"], created[0]["id"])


def test_open_or_dismissed_candidates_cannot_be_switched_to(world):
    tree = make(world.user)
    frame = frame_of(tree)
    created = service.add_candidates(world.agent, frame["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    with raises(409, "revision_not_usable"):
        service.set_frame_current(world.user, frame["id"], created[0]["id"])
    service.pick_candidate(world.user, frame["id"], created[0]["id"])
    with raises(409, "revision_not_usable"):
        service.set_frame_current(world.user, frame["id"], created[1]["id"])


def test_frame_update_role_label_and_position(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    second = service.add_frame(world.user, block_id, {"role": "angle", "source": {"output_id": "img2"}})
    service.update_frame(world.user, second["id"], {"role": "last", "label": "Dusk", "position": 0})
    frames = service.get_storyline(world.user, tree["id"])["blocks"][0]["frames"]
    assert [frame["id"] for frame in frames][0] == second["id"]
    assert (frames[0]["role"], frames[0]["label"]) == ("last", "Dusk")
    with raises(422, "validation_error"):
        service.update_frame(world.user, second["id"], {"role": "wide"})


def test_removing_a_frame_drops_its_comments_and_closes_gaps(world):
    tree = make(world.user)
    block_id = tree["blocks"][0]["id"]
    first = frame_of(tree)
    second = service.add_frame(world.user, block_id, {"role": "angle", "source": {"output_id": "img2"}})
    comment(world.user, tree, "frame", first["id"])
    service.remove_frame(world.user, first["id"])
    state = service.get_storyline(world.user, tree["id"])
    assert [frame["id"] for frame in state["blocks"][0]["frames"]] == [second["id"]]
    assert state["blocks"][0]["frames"][0]["position"] == 0
    assert state["comments"] == []


def test_frame_roles_are_restricted(world):
    tree = make(world.user)
    with raises(422, "validation_error"):
        service.add_frame(world.user, tree["blocks"][0]["id"], {"role": "hero", "source": {"output_id": "img2"}})


def offer(world, frame_id, first, second):
    return service.add_candidates(world.agent, frame_id, {"sources": [{"output_id": first}, {"output_id": second}]})


def states(world, tree):
    return {item["id"]: item["candidate_state"] for item in frame_state(world, tree)["revisions"]}


def waiting_candidates(world, tree):
    return [item for item in service.get_storyline(world.user, tree["id"])["waiting"] if item["kind"] == "candidates"]


def test_picking_in_the_newer_group_dismisses_the_older_pending_group(world):
    tree = make(world.user)
    frame = frame_of(tree)
    older = offer(world, frame["id"], "img2", "img3")
    newer = offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    service.pick_candidate(world.user, frame["id"], newer[0]["id"])
    found = states(world, tree)
    assert found[newer[0]["id"]] == "picked" and found[newer[1]["id"]] == "dismissed"
    assert {found[item["id"]] for item in older} == {"dismissed"}
    assert frame_state(world, tree)["current_revision_id"] == newer[0]["id"]
    assert waiting_candidates(world, tree) == []
    assert service.feedback(world.user, tree["id"])["pending_candidates"] == []
    assert len(world.pushes.messages) == 1


def test_picking_in_the_older_group_dismisses_the_newer_pending_group(world):
    tree = make(world.user)
    frame = frame_of(tree)
    older = offer(world, frame["id"], "img2", "img3")
    newer = offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    service.pick_candidate(world.user, frame["id"], older[1]["id"])
    found = states(world, tree)
    assert found[older[1]["id"]] == "picked" and found[older[0]["id"]] == "dismissed"
    assert {found[item["id"]] for item in newer} == {"dismissed"}
    assert waiting_candidates(world, tree) == []
    assert len(world.pushes.messages) == 1


def test_frame_set_dismisses_every_pending_candidate_group(world):
    tree = make(world.user)
    frame = frame_of(tree)
    groups = offer(world, frame["id"], "img2", "img3") + offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img1"}})
    assert {states(world, tree)[item["id"]] for item in groups} == {"dismissed"}
    assert waiting_candidates(world, tree) == []
    assert len(world.pushes.messages) == 1


def test_switching_current_dismisses_pending_candidates_and_keeps_picked(world):
    tree = make(world.user)
    frame = frame_of(tree)
    first = frame_state(world, tree)["revisions"][0]["id"]
    picked = offer(world, frame["id"], "img2", "img3")
    service.pick_candidate(world.user, frame["id"], picked[0]["id"])
    open_set = offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    service.set_frame_current(world.user, frame["id"], first)
    found = states(world, tree)
    assert {found[item["id"]] for item in open_set} == {"dismissed"}
    assert found[picked[0]["id"]] == "picked"
    assert len(world.pushes.messages) == 1


def test_a_failed_revision_leaves_open_candidates_alone(world):
    tree = make(world.user)
    frame = frame_of(tree)
    open_set = offer(world, frame["id"], "img2", "img3")
    world.media.add_running("genf", "failed")
    service.add_frame_revision(world.agent, frame["id"], {"source": {"generation_id": "genf"}})
    assert {states(world, tree)[item["id"]] for item in open_set} == {"pending"}


def test_reject_one_group_leaves_the_other_pending(world):
    tree = make(world.user)
    frame = frame_of(tree)
    first = offer(world, frame["id"], "img2", "img3")
    second = offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    before = frame_state(world, tree)["current_revision_id"]
    state = service.reject_candidates(world.user, frame["id"], {"candidate_group": first[0]["candidate_group"]})
    found = states(world, tree)
    assert {found[item["id"]] for item in first} == {"rejected"}
    assert {found[item["id"]] for item in second} == {"pending"}
    assert state["current_revision_id"] == before
    assert len(world.pushes.messages) == 1
    assert [item["count"] for item in waiting_candidates(world, tree)] == [2]


def test_reject_without_a_group_rejects_every_pending_set_and_logs_it(world):
    tree = make(world.user)
    frame = frame_of(tree)
    groups = offer(world, frame["id"], "img2", "img3") + offer(world, frame["id"], "img4", "img5")
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    service.reject_candidates(world.user, frame["id"], {})
    assert {states(world, tree)[item["id"]] for item in groups} == {"rejected"}
    assert waiting_candidates(world, tree) == []
    assert len(world.pushes.messages) == 1
    assert service.activity(world.user, tree["id"], limit=1)["items"][0]["summary"] == "Ada rejected 4 candidates for “Scene 1”"
    with raises(409, "not_a_candidate"):
        service.reject_candidates(world.user, frame["id"], {})
    with raises(409, "not_a_candidate"):
        service.pick_candidate(world.user, frame["id"], groups[0]["id"])


def test_reject_is_user_only(world):
    tree = make(world.user)
    frame = frame_of(tree)
    offer(world, frame["id"], "img2", "img3")
    with raises(403, "agent_not_allowed"):
        service.reject_candidates(world.agent, frame["id"], {})
    assert len(waiting_candidates(world, tree)) == 1


def test_reject_reason_becomes_an_open_comment_on_the_newest_rejected_revision(world):
    tree = make(world.user)
    frame = frame_of(tree)
    created = offer(world, frame["id"], "img2", "img3")
    service.reject_candidates(world.user, frame["id"], {"reason": "Too dark"})
    listed = service.get_storyline(world.user, tree["id"])["comments"]
    assert [(item["text"], item["status"], item["subject_kind"], item["subject_id"], item["revision_id"], item["author"]["kind"]) for item in listed] == [
        ("Too dark", "open", "frame", frame["id"], created[1]["id"], "user")
    ]
    assert service.get_storyline(world.user, tree["id"])["blocks"][0]["status"] == "changes_requested"


def test_feedback_reports_rejected_sets_until_the_agent_posts_again(world):
    tree = make(world.user)
    frame = frame_of(tree)
    offer(world, frame["id"], "img2", "img3")
    service.reject_candidates(world.user, frame["id"], {"reason": "Too dark"})
    offer(world, frame["id"], "img4", "img5")
    service.reject_candidates(world.user, frame["id"], {})
    report = service.feedback(world.agent, tree["id"])
    assert [(item["count"], item["reason"]) for item in report["rejected_candidates"]] == [(2, "Too dark"), (2, None)]
    assert {item["frame_id"] for item in report["rejected_candidates"]} == {frame["id"]}
    assert report["rejected_candidates"][0]["block_title"] == "Scene 1"
    assert any(item["comment"]["text"] == "Too dark" for item in report["items"])
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img5"}})
    assert service.feedback(world.agent, tree["id"])["rejected_candidates"] == []


def test_rejected_candidates_cannot_be_made_current(world):
    tree = make(world.user)
    frame = frame_of(tree)
    created = offer(world, frame["id"], "img2", "img3")
    service.reject_candidates(world.user, frame["id"], {})
    with raises(409, "revision_not_usable"):
        service.set_frame_current(world.user, frame["id"], created[0]["id"])


def test_reject_route_is_user_only(world):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend import api, core_bridge

    tree = make(world.user)
    frame = frame_of(tree)
    offer(world, frame["id"], "img2", "img3")
    current = {"user": world.people.user("u1", "Ada", key_name="Claude")}
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[core_bridge.get_current_active_user] = lambda: current["user"]
    client = TestClient(app)
    url = f"/api/plugins/storyline/frames/{frame['id']}/candidates/reject"
    assert client.post(url, json={}).json()["detail"]["error"] == "agent_not_allowed"
    current["user"] = world.people.user("u1", "Ada")
    body = client.post(url, json={"reason": "Nope"}).json()
    assert {item["candidate_state"] for item in body["revisions"][1:]} == {"rejected"}
