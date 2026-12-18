from types import SimpleNamespace

from backend import events, notifications, repo, service

from .builders import approved_clip, frame_of, make


def frame_state(world, tree):
    return service.get_storyline(world.user, tree["id"])["blocks"][0]["frames"][0]


def test_revision_from_running_generation_turns_ready_when_it_completes(world):
    tree = make(world.user)
    frame = frame_of(tree)
    world.media.add_running("genr")
    world.media.seeds["genr"] = 77
    pending = service.add_frame_revision(world.agent, frame["id"], {"source": {"generation_id": "genr"}})
    assert pending["state"] == "pending"
    world.media.finish("genr", "outr")
    assert service.complete_pending("genr", "completed") == 1
    revision = frame_state(world, tree)["revisions"][-1]
    assert revision["state"] == "ready"
    assert revision["output_id"] == "outr"
    assert revision["url"] == "/api/media/files/outr" and revision["thumbnail_url"] == "/api/media/files/outr?size=medium"
    assert (revision["width"], revision["height"], revision["seed"]) == (640, 360, 77)
    assert frame_state(world, tree)["current_revision_id"] == pending["id"]


def test_failed_generation_marks_the_revision_failed_and_falls_back(world):
    tree = make(world.user)
    frame = frame_of(tree)
    first = frame_state(world, tree)["revisions"][0]
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame["id"], {"source": {"generation_id": "genr"}})
    world.media.status["genr"] = "failed"
    service.complete_pending("genr", "failed")
    state = frame_state(world, tree)
    assert state["revisions"][-1]["state"] == "failed"
    assert state["current_revision_id"] == first["id"]


def test_cancelled_generation_counts_as_failed(world):
    tree = make(world.user)
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    service.complete_pending("genr", "cancelled")
    assert frame_state(world, tree)["revisions"][-1]["state"] == "failed"


def test_completed_but_without_files_fails_the_revision(world):
    tree = make(world.user)
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    world.media.status["genr"] = "completed"
    service.complete_pending("genr", "completed")
    assert frame_state(world, tree)["revisions"][-1]["state"] == "failed"


def test_unrelated_generations_and_settled_revisions_are_left_alone(world):
    tree = make(world.user)
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    assert service.complete_pending("other", "completed") == 0
    world.media.finish("genr", "outr")
    assert service.complete_pending("genr", "completed") == 1
    assert service.complete_pending("genr", "completed") == 0


def test_pending_clip_take_completes_and_one_hook_settles_every_revision_of_the_generation(world):
    tree = make(world.user, blocks=2)
    clip = approved_clip(world.user, tree, [0])
    world.media.add_running("genv")
    service.add_clip_revision(world.agent, clip["id"], {"source": {"generation_id": "genv"}})
    world.media.add_running("genv2")
    service.add_frame_revision(world.agent, frame_of(tree, 1)["id"], {"source": {"generation_id": "genv2"}})
    world.media.finish("genv", "vout", kind="video")
    service.complete_pending("genv", "completed")
    state = service.get_storyline(world.user, tree["id"])
    assert state["clips"][0]["revisions"][0]["state"] == "ready"
    assert state["clips"][0]["revisions"][0]["duration_ms"] == 4000
    assert state["blocks"][1]["frames"][0]["revisions"][-1]["state"] == "pending"


def test_hook_handler_settles_and_survives_errors(world, monkeypatch):
    import hooks.generation_hooks as hook

    tree = make(world.user)
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    world.media.finish("genr", "outr")
    context = SimpleNamespace(data={"generation_id": "genr", "status": SimpleNamespace(value="completed")})
    assert hook.on_after_complete(context) is context
    assert frame_state(world, tree)["revisions"][-1]["state"] == "ready"
    monkeypatch.setattr(service, "complete_pending", lambda *args: (_ for _ in ()).throw(RuntimeError("boom")))
    assert hook.on_after_complete(context) is context
    quiet = SimpleNamespace(data={})
    assert hook.on_after_complete(quiet) is quiet


def test_completion_pushes_to_the_owner_and_notifies_for_agent_revisions(world):
    tree = make(world.user)
    world.pushes.socket("u1")
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    assert world.notices == []
    world.pushes.messages.clear()
    world.media.finish("genr", "outr")
    service.complete_pending("genr", "completed")
    assert world.pushes.messages == [
        {"user": "u1", "type": "storyline_updated", "storyline_id": tree["id"], "actor": {"kind": "agent", "label": "Claude"}}
    ]
    assert len(world.notices) == 1


def test_user_revisions_never_notify(world):
    tree = make(world.user)
    world.media.add_running("genr")
    service.add_frame_revision(world.user, frame_of(tree)["id"], {"source": {"generation_id": "genr"}})
    world.media.finish("genr", "outr")
    service.complete_pending("genr", "completed")
    assert world.notices == []


def test_every_mutation_pushes_the_actor_to_the_owner_only(world):
    world.pushes.socket("u1")
    world.pushes.socket("u2")
    tree = make(world.user)
    world.pushes.messages.clear()
    service.add_block(world.agent, tree["id"], {"title": "More"})
    service.approve_block(world.user, tree["blocks"][0]["id"], True)
    assert [(item["user"], item["actor"]["kind"], item["storyline_id"]) for item in world.pushes.messages] == [
        ("u1", "agent", tree["id"]),
        ("u1", "user", tree["id"]),
    ]


def test_a_dead_socket_is_dropped_without_failing_the_change(world):
    class Dead:
        async def send_json(self, message):
            raise RuntimeError("gone")

    events.HUB.add("u1", Dead())
    tree = make(world.user)
    assert tree["title"]
    assert events.HUB.count("u1") == 0


def test_push_without_a_running_app_is_harmless(world, monkeypatch):
    from backend import core_bridge

    def refuse(coro):
        coro.close()
        raise RuntimeError("no loop")

    monkeypatch.setattr(core_bridge, "run_on_app_loop", refuse)
    world.pushes.socket("u1")
    tree = make(world.user)
    assert tree["id"]


def test_agent_notification_is_coalesced_per_storyline(world):
    clock = SimpleNamespace(now=1000.0)
    notifier = events.AgentNotifier(lambda: clock.now)
    assert notifier.agent_updated("s1", "u1", "The last potion", ["b1", "b2"], 5)
    assert not notifier.agent_updated("s1", "u1", "The last potion", ["b3"], 6)
    assert notifier.agent_updated("s2", "u1", "Other", ["b9"], 0)
    clock.now += events.COOLDOWN_SECONDS + 1
    assert notifier.agent_updated("s1", "u1", "The last potion", ["b4"], 2)
    sent = world.notices
    assert [item["title"] for item in sent] == [
        "Agent updated 2 blocks in “The last potion”",
        "Agent updated 1 block in “Other”",
        "Agent updated 2 blocks in “The last potion”",
    ]
    assert [item["message"] for item in sent] == ["5 to check", "Ready for your review", "2 to check"]
    assert all(item["notification_type"] == notifications.WAITING and item["user_id"] == "u1" for item in sent)
    assert sent[0]["metadata"]["storyline_id"] == "s1"


def test_agent_changes_notify_once_in_the_window_and_user_changes_never(world):
    tree = make(world.user)
    service.add_frame_revision(world.agent, frame_of(tree)["id"], {"source": {"output_id": "img2"}})
    service.add_frame_revision(world.agent, frame_of(tree, 1)["id"], {"source": {"output_id": "img2"}})
    service.approve_block(world.user, tree["blocks"][0]["id"], True)
    assert len(world.notices) == 1
    assert world.notices[0]["title"] == "Agent updated 1 block in “The last potion”"


def test_candidates_and_clip_takes_from_the_agent_notify(world):
    tree = make(world.user)
    service.add_candidates(world.agent, frame_of(tree)["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    assert len(world.notices) == 1
    events.NOTIFIER.reset()
    clip = approved_clip(world.user, tree, [1, 2])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    assert len(world.notices) == 2
    assert world.notices[1]["title"] == "Agent updated 2 blocks in “The last potion”"


def test_hub_counts_and_removes_sockets():
    hub = events.Hub()
    first, second = object(), object()
    hub.add("u1", first)
    hub.add("u1", second)
    assert hub.count("u1") == 2
    hub.remove("u1", first)
    hub.remove("u1", object())
    assert hub.count("u1") == 1
    hub.remove("u1", second)
    assert hub.count("u1") == 0 and hub.targets("u1") == []


def test_tables_are_created_idempotently(plugin_db):
    from backend import tables

    tables.create_tables()
    tables.create_tables()
    found = {row["name"] for row in repo.rows("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert set(tables.TABLE_NAMES) <= found
    assert tables.TABLE_NAMES == (
        "storylines",
        "storyline_blocks",
        "storyline_frames",
        "storyline_revisions",
        "storyline_clips",
        "storyline_comments",
        "storyline_activity",
    )


def test_a_set_aside_candidate_finishing_later_does_not_notify(world):
    tree = make(world.user)
    frame = frame_of(tree)
    world.media.add_running("genc")
    created = service.add_candidates(world.agent, frame["id"], {"sources": [{"output_id": "img2"}, {"generation_id": "genc"}]})
    service.pick_candidate(world.user, frame["id"], created[0]["id"])
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    world.notices.clear()
    events.NOTIFIER.reset()
    world.media.finish("genc", "outc")
    service.complete_pending("genc", "completed")
    assert world.notices == []
    assert len(world.pushes.messages) == 1
    state = frame_state(world, tree)
    assert state["current_revision_id"] == created[0]["id"]
    assert [r["candidate_state"] for r in state["revisions"] if r["id"] == created[1]["id"]] == ["dismissed"]
