import pytest

from backend import service

from .builders import approved_clip, comment, frame_of, make

BOX = {"kind": "point", "x": 0.5, "y": 0.5}


def prepare(world):
    tree = make(world.user, blocks=3)
    ids = [block["id"] for block in tree["blocks"]]
    frame = frame_of(tree)["id"]
    other_frame = frame_of(tree, 1)["id"]
    first_revision = tree["blocks"][0]["frames"][0]["revisions"][0]["id"]
    thread = comment(world.user, tree, "frame", frame, "Eyes", pin=BOX)
    deletable = comment(world.user, tree, "block", ids[1], "Delete me")
    resolved = comment(world.user, tree, "block", ids[1], "Resolved")
    service.resolve_comment(world.user, resolved["id"], True)
    clip = approved_clip(world.user, tree, [2])
    take = service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    world.media.add_running("genp")
    service.add_frame_revision(world.agent, frame_of(tree, 1)["id"], {"source": {"generation_id": "genp"}})
    candidates = service.add_candidates(world.agent, other_frame, {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    world.media.finish("genp", "outp")
    spare = service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid2"}})
    return dict(tree=tree, ids=ids, frame=frame, other_frame=other_frame, first_revision=first_revision, thread=thread["id"],
                deletable=deletable["id"], resolved=resolved["id"], clip=clip["id"], take=take["id"], spare=spare["id"], candidates=candidates)


MUTATIONS = {
    "update_storyline": lambda w, c: service.update_storyline(w.user, c["tree"]["id"], {"title": "New"}),
    "add_block": lambda w, c: service.add_block(w.agent, c["tree"]["id"], {"title": "More"}),
    "update_block": lambda w, c: service.update_block(w.agent, c["ids"][0], {"title": "Renamed"}),
    "move_block": lambda w, c: service.update_block(w.user, c["ids"][1], {"position": 0}),
    "reorder_blocks": lambda w, c: service.reorder_blocks(w.user, c["tree"]["id"], list(reversed(c["ids"]))),
    "remove_block": lambda w, c: service.remove_block(w.user, c["ids"][1]),
    "approve_block": lambda w, c: service.approve_block(w.user, c["ids"][0], True),
    "unapprove_block": lambda w, c: service.approve_block(w.user, c["ids"][2], False),
    "add_frame": lambda w, c: service.add_frame(w.agent, c["ids"][0], {"role": "angle", "source": {"output_id": "img2"}}),
    "update_frame": lambda w, c: service.update_frame(w.user, c["frame"], {"label": "Hero"}),
    "remove_frame": lambda w, c: service.remove_frame(w.user, c["frame"]),
    "add_frame_revision": lambda w, c: service.add_frame_revision(w.agent, c["frame"], {"source": {"output_id": "img2"}}),
    "set_frame_current": lambda w, c: service.set_frame_current(w.user, c["frame"], c["first_revision"]),
    "add_candidates": lambda w, c: service.add_candidates(w.agent, c["frame"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]}),
    "pick_candidate": lambda w, c: service.pick_candidate(w.user, c["other_frame"], c["candidates"][0]["id"]),
    "create_clip": lambda w, c: service.create_clip(w.user, c["tree"]["id"], {"block_ids": [c["ids"][0]]}),
    "update_clip": lambda w, c: service.update_clip(w.user, c["clip"], {"title": "Finale"}),
    "remove_clip": lambda w, c: service.remove_clip(w.user, c["clip"]),
    "add_clip_revision": lambda w, c: service.add_clip_revision(w.agent, c["clip"], {"source": {"output_id": "vid2"}}),
    "set_clip_current": lambda w, c: service.set_clip_current(w.user, c["clip"], c["take"]),
    "approve_clip": lambda w, c: service.approve_clip(w.user, c["clip"], True),
    "unapprove_clip": lambda w, c: service.approve_clip(w.user, c["clip"], False),
    "add_comment": lambda w, c: service.add_comment(w.agent, c["tree"]["id"], {"subject_kind": "block", "subject_id": c["ids"][0], "text": "Hi"}),
    "reply_comment": lambda w, c: service.add_comment(w.agent, c["tree"]["id"], {"parent_id": c["thread"], "text": "Reply"}),
    "edit_comment": lambda w, c: service.edit_comment(w.user, c["thread"], "Edited"),
    "delete_comment": lambda w, c: service.delete_comment(w.user, c["deletable"]),
    "resolve_comment": lambda w, c: service.resolve_comment(w.user, c["thread"], True),
    "reopen_comment": lambda w, c: service.resolve_comment(w.user, c["resolved"], False),
    "reject_candidates": lambda w, c: service.reject_candidates(w.user, c["other_frame"], {"reason": "No"}),
    "settle_pending": lambda w, c: service.complete_pending("genp", "completed"),
    "fail_pending": lambda w, c: (w.media.add_running("genq"), service.add_frame_revision(w.agent, c["frame"], {"source": {"generation_id": "genq"}}), w.pushes.messages.clear(), service.complete_pending("genq", "failed")),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_every_mutation_pushes_exactly_once_to_the_owner(world, name):
    context = prepare(world)
    world.pushes.socket("u1")
    world.pushes.socket("u2")
    world.pushes.messages.clear()
    MUTATIONS[name](world, context)
    pushed = [(item["user"], item["type"], item["storyline_id"]) for item in world.pushes.messages]
    assert pushed == [("u1", "storyline_updated", context["tree"]["id"])]


def test_create_and_delete_storyline_push(world):
    world.pushes.socket("u1")
    world.pushes.messages.clear()
    tree = service.create_storyline(world.agent, "Fresh", "", "16:9")
    service.delete_storyline(world.user, tree["id"])
    assert [(item["storyline_id"], item["actor"]["kind"]) for item in world.pushes.messages] == [(tree["id"], "agent"), (tree["id"], "user")]


def test_the_mutation_table_covers_every_public_mutating_function():
    import inspect

    covered = {"update_storyline", "add_block", "update_block", "reorder_blocks", "remove_block", "approve_block", "add_frame", "update_frame",
               "remove_frame", "add_frame_revision", "set_frame_current", "add_candidates", "pick_candidate", "create_clip", "update_clip",
               "remove_clip", "add_clip_revision", "set_clip_current", "approve_clip", "add_comment", "edit_comment", "delete_comment",
               "resolve_comment", "reject_candidates", "complete_pending", "create_storyline", "delete_storyline"}
    readers = {"list_storylines", "get_storyline", "activity", "feedback", "crop_url", "caller_from_user", "caller_for_agent", "comment_board"}
    public = {n for n, f in inspect.getmembers(service, inspect.isfunction) if f.__module__ == service.__name__ and not n.startswith("_")}
    assert public - covered - readers == set()
