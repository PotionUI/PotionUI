import io

import pytest
from PIL import Image

from backend import crop, service

from .builders import approved_clip, comment, frame_of, make, raises

BOX = {"kind": "box", "x": 0.25, "y": 0.5, "w": 0.25, "h": 0.25}


def png(path, size=(400, 200)):
    image = Image.new("RGB", size, (10, 20, 30))
    image.paste((250, 0, 0), (100, 100, 200, 150))
    image.save(path)
    return path


def test_region_pads_a_box_by_fifteen_percent():
    left, top, right, bottom = crop.region(BOX)
    assert (round(left, 4), round(top, 4), round(right, 4), round(bottom, 4)) == (0.2125, 0.4625, 0.5375, 0.7875)


def test_region_of_a_point_is_a_centred_square_clamped_to_the_picture():
    left, top, right, bottom = crop.region({"kind": "point", "x": 0.02, "y": 0.5})
    assert left == 0.0 and right > 0.15 and bottom - top > 0.3
    left, top, right, bottom = crop.region({"kind": "point", "x": 1.0, "y": 1.0})
    assert right == 1.0 and bottom == 1.0 and left < 0.9


def test_crop_bytes_is_a_png_of_the_padded_region(tmp_path):
    source = png(tmp_path / "a.png")
    data = crop.crop_bytes(source, BOX)
    with Image.open(io.BytesIO(data)) as image:
        assert image.format == "PNG"
        assert image.size == (130, 66)
        assert image.getpixel((60, 33)) == (250, 0, 0)


def test_crop_bytes_shrinks_big_pictures(tmp_path):
    source = png(tmp_path / "big.png", (4000, 3000))
    data = crop.crop_bytes(source, {"kind": "box", "x": 0, "y": 0, "w": 1, "h": 1})
    with Image.open(io.BytesIO(data)) as image:
        assert max(image.size) == crop.MAX_SIDE


def test_comment_crop_reads_the_pinned_revision(world, tmp_path):
    tree = make(world.user)
    world.media.paths["img1"] = png(tmp_path / "img1.png")
    made = comment(world.user, tree, "frame", frame_of(tree)["id"], "Eyes", pin=BOX)
    with Image.open(io.BytesIO(crop.comment_crop(world.user, made["id"]))) as image:
        assert image.size == (130, 66)


def test_comment_crop_uses_the_revision_the_comment_was_made_on(world, tmp_path):
    tree = make(world.user)
    frame = frame_of(tree)
    world.media.paths["img1"] = png(tmp_path / "old.png", (200, 100))
    world.media.paths["img2"] = png(tmp_path / "new.png", (800, 400))
    made = comment(world.user, tree, "frame", frame["id"], "Eyes", pin=BOX)
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}})
    with Image.open(io.BytesIO(crop.comment_crop(world.user, made["id"]))) as image:
        assert image.size == (66, 33)


def test_comment_crop_refuses_comments_without_a_pin_or_a_picture(world, tmp_path):
    tree = make(world.user)
    world.media.paths["img1"] = png(tmp_path / "img1.png")
    plain = comment(world.user, tree, "frame", frame_of(tree)["id"], "No pin")
    on_block = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    for target in (plain, on_block):
        with raises(404, "not_found"):
            crop.comment_crop(world.user, target["id"])


def test_comment_crop_refuses_other_users_and_missing_files(world, tmp_path):
    tree = make(world.user)
    made = comment(world.user, tree, "frame", frame_of(tree)["id"], "Eyes", pin=BOX)
    with raises(404, "not_found"):
        crop.comment_crop(world.people.caller("u2", "Bob"), made["id"])
    world.media.paths["img1"] = tmp_path / "missing.png"
    with pytest.raises(Exception):
        crop.comment_crop(world.user, made["id"])


def test_comment_crop_of_a_library_picture(world, tmp_path):
    tree = make(world.user)
    world.media.add_library("lib1", path=png(tmp_path / "lib.png"))
    frame = frame_of(tree)
    service.add_frame_revision(world.user, frame["id"], {"source": {"library_item_id": "lib1"}})
    made = comment(world.user, tree, "frame", frame["id"], "Eyes", pin=BOX)
    assert crop.comment_crop(world.user, made["id"]).startswith(b"\x89PNG")


def test_pending_revision_has_nothing_to_crop(world):
    tree = make(world.user)
    frame = frame_of(tree)
    world.media.add_running("genr")
    service.add_frame_revision(world.agent, frame["id"], {"source": {"generation_id": "genr"}})
    made = comment(world.user, tree, "frame", frame["id"], "Eyes", pin=BOX)
    with raises(404, "not_found"):
        crop.comment_crop(world.user, made["id"])


def test_feedback_lists_open_comments_with_context_and_crop_urls(world):
    tree = make(world.user)
    block = tree["blocks"][0]
    frame = frame_of(tree)
    pinned = comment(world.user, tree, "frame", frame["id"], "Eyes too dark", pin=BOX)
    plain = comment(world.user, tree, "block", block["id"], "More tension")
    addressed = comment(world.user, tree, "block", block["id"], "Done already")
    resolved = comment(world.user, tree, "block", block["id"], "Fine now")
    service.add_frame_revision(world.agent, frame["id"], {"source": {"output_id": "img2"}, "addresses": [addressed["id"]]})
    service.resolve_comment(world.user, resolved["id"], True)
    report = service.feedback(world.agent, tree["id"])
    assert report["storyline_id"] == tree["id"]
    assert [item["comment"]["id"] for item in report["items"]] == [pinned["id"], plain["id"]]
    by_id = {item["comment"]["id"]: item for item in report["items"]}
    assert by_id[pinned["id"]]["crop_url"] == f"/api/plugins/storyline/comments/{pinned['id']}/crop"
    assert by_id[plain["id"]]["crop_url"] is None
    for item in report["items"]:
        assert (item["block_id"], item["block_title"], item["block_intent"]) == (block["id"], "Scene 1", "Intent 1")
    assert by_id[pinned["id"]]["frame_label"] == "A" and by_id[plain["id"]]["frame_label"] is None
    assert by_id[pinned["id"]]["comment"]["pin"] == BOX


def test_feedback_for_clip_comments_and_pending_candidates(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [0])
    service.add_clip_revision(world.agent, clip["id"], {"source": {"output_id": "vid1"}})
    on_clip = comment(world.user, tree, "clip", clip["id"], "Cut earlier", time_start_ms=500)
    service.add_candidates(world.agent, frame_of(tree, 1)["id"], {"sources": [{"output_id": "img2"}, {"output_id": "img3"}]})
    report = service.feedback(world.user, tree["id"])
    item = report["items"][0]
    assert item["comment"]["id"] == on_clip["id"]
    assert (item["block_id"], item["block_title"], item["frame_label"], item["crop_url"]) == (None, None, None, None)
    assert report["pending_candidates"] == [{"frame_id": frame_of(tree, 1)["id"], "block_title": "Scene 2", "count": 2}]


def test_feedback_orders_blocks_before_clips_and_follows_block_order(world):
    tree = make(world.user)
    clip = approved_clip(world.user, tree, [2])
    late = comment(world.user, tree, "block", tree["blocks"][1]["id"], "second")
    early = comment(world.user, tree, "block", tree["blocks"][0]["id"], "first")
    on_clip = comment(world.user, tree, "clip", clip["id"], "clip")
    ids = [item["comment"]["id"] for item in service.feedback(world.user, tree["id"])["items"]]
    assert ids == [early["id"], late["id"], on_clip["id"]]


def test_feedback_carries_replies(world):
    tree = make(world.user)
    made = comment(world.user, tree, "block", tree["blocks"][0]["id"])
    service.add_comment(world.agent, tree["id"], {"parent_id": made["id"], "text": "Question?"})
    item = service.feedback(world.user, tree["id"])["items"][0]
    assert [reply["text"] for reply in item["comment"]["replies"]] == ["Question?"]
