from backend import service

from .builders import approved_clip, comment, frame_of, make, raises


def titles(tree):
    return [block["title"] for block in tree["blocks"]]


def test_blocks_are_added_last_by_default_with_default_duration(world):
    tree = make(world.user, blocks=1)
    added = service.add_block(world.user, tree["id"], {"title": "Coda"})
    assert added["position"] == 1
    assert added["duration_ms"] == 4000
    assert added["intent"] == ""
    assert added["status"] == "draft"


def test_block_can_be_inserted_at_a_position(world):
    tree = make(world.user, blocks=3)
    service.add_block(world.user, tree["id"], {"title": "Between", "position": 1})
    assert titles(service.get_storyline(world.user, tree["id"])) == ["Scene 1", "Between", "Scene 2", "Scene 3"]
    positions = [block["position"] for block in service.get_storyline(world.user, tree["id"])["blocks"]]
    assert positions == [0, 1, 2, 3]


def test_block_update_changes_fields_and_validates(world):
    tree = make(world.user, blocks=1)
    block_id = tree["blocks"][0]["id"]
    updated = service.update_block(world.user, block_id, {"title": "New", "intent": "Why", "duration_ms": 2500})
    assert (updated["title"], updated["intent"], updated["duration_ms"]) == ("New", "Why", 2500)
    with raises(422, "validation_error"):
        service.update_block(world.user, block_id, {"duration_ms": 5})
    with raises(422, "validation_error"):
        service.update_block(world.user, block_id, {"title": "  "})


def test_move_block_by_position(world):
    tree = make(world.user, blocks=3)
    service.update_block(world.user, tree["blocks"][2]["id"], {"position": 0})
    assert titles(service.get_storyline(world.user, tree["id"])) == ["Scene 3", "Scene 1", "Scene 2"]


def test_reorder_requires_every_block_once(world):
    tree = make(world.user, blocks=3)
    ids = [block["id"] for block in tree["blocks"]]
    with raises(422, "validation_error"):
        service.reorder_blocks(world.user, tree["id"], ids[:2])
    with raises(422, "validation_error"):
        service.reorder_blocks(world.user, tree["id"], [ids[0], ids[0], ids[1]])
    reordered = service.reorder_blocks(world.user, tree["id"], list(reversed(ids)))
    assert [block["id"] for block in reordered["blocks"]] == list(reversed(ids))


def test_clip_needs_contiguous_blocks(world):
    tree = make(world.user, blocks=4)
    ids = [block["id"] for block in tree["blocks"]]
    with raises(409, "clip_not_contiguous"):
        service.create_clip(world.user, tree["id"], {"block_ids": [ids[0], ids[2]]})
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [ids[2], ids[1]]})
    assert clip["block_ids"] == [ids[1], ids[2]]
    assert clip["duration_ms"] == 8000
    assert clip["status"] == "queued"
    assert clip["title"] == "Clip 1"


def test_clip_cannot_overlap_another_clip(world):
    tree = make(world.user, blocks=4)
    ids = [block["id"] for block in tree["blocks"]]
    service.create_clip(world.user, tree["id"], {"block_ids": ids[:2]})
    with raises(409, "clip_overlap"):
        service.create_clip(world.user, tree["id"], {"block_ids": ids[1:3]})
    other = service.create_clip(world.user, tree["id"], {"block_ids": ids[2:]})
    assert other["title"] == "Clip 2"


def test_clip_validation(world):
    tree = make(world.user, blocks=2)
    with raises(422, "validation_error"):
        service.create_clip(world.user, tree["id"], {"block_ids": []})
    with raises(422, "validation_error"):
        service.create_clip(world.user, tree["id"], {"block_ids": ["nope"]})
    with raises(422, "validation_error"):
        service.create_clip(world.user, tree["id"], {"block_ids": [tree["blocks"][0]["id"]] * 2})


def test_clip_update_regroups_with_same_rules(world):
    tree = make(world.user, blocks=4)
    ids = [block["id"] for block in tree["blocks"]]
    clip = service.create_clip(world.user, tree["id"], {"block_ids": ids[:2]})
    service.create_clip(world.user, tree["id"], {"block_ids": ids[3:]})
    grown = service.update_clip(world.user, clip["id"], {"block_ids": ids[:3], "title": "Opening"})
    assert grown["block_ids"] == ids[:3] and grown["title"] == "Opening"
    with raises(409, "clip_overlap"):
        service.update_clip(world.user, clip["id"], {"block_ids": ids})


def test_reorder_that_splits_a_clip_is_refused(world):
    tree = make(world.user, blocks=3)
    ids = [block["id"] for block in tree["blocks"]]
    service.create_clip(world.user, tree["id"], {"block_ids": ids[:2]})
    with raises(409, "clip_not_contiguous"):
        service.reorder_blocks(world.user, tree["id"], [ids[0], ids[2], ids[1]])
    with raises(409, "clip_not_contiguous"):
        service.update_block(world.user, ids[0], {"position": 2})
    swapped = service.reorder_blocks(world.user, tree["id"], [ids[1], ids[0], ids[2]])
    assert [block["id"] for block in swapped["blocks"]] == [ids[1], ids[0], ids[2]]


def test_inserting_a_block_inside_a_clip_is_refused(world):
    tree = make(world.user, blocks=2)
    ids = [block["id"] for block in tree["blocks"]]
    service.create_clip(world.user, tree["id"], {"block_ids": ids})
    with raises(409, "clip_not_contiguous"):
        service.add_block(world.user, tree["id"], {"title": "Inside", "position": 1})
    service.add_block(world.user, tree["id"], {"title": "After"})


def test_changing_block_duration_leaves_the_clip_and_its_takes_alone(world):
    tree = make(world.user, blocks=2)
    clip = approved_clip(world.user, tree)
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    before = service.get_storyline(world.user, tree["id"])["clips"][0]
    service.update_block(world.user, tree["blocks"][0]["id"], {"duration_ms": 9000})
    after = service.get_storyline(world.user, tree["id"])["clips"][0]
    assert after["current_revision_id"] == before["current_revision_id"]
    assert len(after["revisions"]) == 1
    assert after["status"] == before["status"]
    assert after["duration_ms"] == 13000


def test_removing_a_block_shrinks_its_clip_and_drops_its_comments(world):
    tree = make(world.user, blocks=3)
    ids = [block["id"] for block in tree["blocks"]]
    clip = service.create_clip(world.user, tree["id"], {"block_ids": ids})
    comment(world.user, tree, "block", ids[1])
    comment(world.user, tree, "frame", frame_of(tree, 1)["id"])
    service.remove_block(world.user, ids[1])
    fresh = service.get_storyline(world.user, tree["id"])
    assert [block["id"] for block in fresh["blocks"]] == [ids[0], ids[2]]
    assert [block["position"] for block in fresh["blocks"]] == [0, 1]
    assert fresh["clips"][0]["block_ids"] == [ids[0], ids[2]]
    assert fresh["comments"] == []
    assert fresh["clips"][0]["id"] == clip["id"]


def test_removing_the_last_block_of_a_clip_removes_the_clip(world):
    tree = make(world.user, blocks=2)
    ids = [block["id"] for block in tree["blocks"]]
    clip = service.create_clip(world.user, tree["id"], {"block_ids": [ids[0]]})
    comment(world.user, tree, "clip", clip["id"])
    service.remove_block(world.user, ids[0])
    fresh = service.get_storyline(world.user, tree["id"])
    assert fresh["clips"] == [] and fresh["comments"] == []


def test_removing_a_clip_frees_its_blocks(world):
    tree = make(world.user, blocks=2)
    ids = [block["id"] for block in tree["blocks"]]
    clip = service.create_clip(world.user, tree["id"], {"block_ids": ids})
    service.remove_clip(world.user, clip["id"])
    fresh = service.get_storyline(world.user, tree["id"])
    assert fresh["clips"] == []
    assert all(block["clip_id"] is None for block in fresh["blocks"])


def test_deleting_a_storyline_removes_everything(world):
    tree = make(world.user, blocks=2)
    comment(world.user, tree, "block", tree["blocks"][0]["id"])
    approved_clip(world.user, tree)
    service.delete_storyline(world.user, tree["id"])
    assert service.list_storylines(world.user)["storylines"] == []
    for table in ("storyline_blocks", "storyline_frames", "storyline_revisions", "storyline_clips", "storyline_comments", "storyline_activity"):
        assert world.db is not None
        from backend import repo

        assert repo.rows(f"SELECT id FROM {table}") == []


def test_storyline_aspect_sets_size_and_validates(world):
    tall = service.create_storyline(world.user, "Tall", "", "9:16")
    assert (tall["aspect"], tall["width"], tall["height"]) == ("9:16", 720, 1280)
    wide = service.create_storyline(world.user, "Wide", "", None)
    assert (wide["aspect"], wide["width"], wide["height"]) == ("16:9", 1280, 720)
    with raises(422, "validation_error"):
        service.create_storyline(world.user, "Bad", "", "wide")
    with raises(422, "validation_error"):
        service.create_storyline(world.user, "", "", "16:9")
    changed = service.update_storyline(world.user, wide["id"], {"aspect": "1:1", "title": "Square"})
    assert (changed["title"], changed["width"], changed["height"]) == ("Square", 1280, 1280)


def test_create_with_blocks_and_frames_in_one_call(world):
    tree = make(world.agent)
    assert tree["created_by"] == {"kind": "agent", "label": "Claude"}
    assert [len(block["frames"]) for block in tree["blocks"]] == [1, 1, 1]
    assert tree["blocks"][0]["frames"][0]["revisions"][0]["state"] == "ready"
    assert tree["blocks"][0]["frames"][0]["current_revision_id"] == tree["blocks"][0]["frames"][0]["revisions"][0]["id"]
