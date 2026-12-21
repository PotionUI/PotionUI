import pytest
from PIL import Image

from src.plugin_api.cloud import CloudError, LocalMedia

from .support import pictures, request_for, submits


async def refused(provider, kling, request, text=None):
    with pytest.raises(CloudError) as raised:
        await provider.submit(request)
    assert raised.value.kind == "invalid_request" and raised.value.request_sent is False
    assert submits(kling) == []
    if text:
        assert text in raised.value.user_message
    return raised.value


@pytest.mark.parametrize("model_id", ["kling-4.0-flash", "kling-3.0-turbo"])
async def test_a_model_without_end_frames_refuses_one_before_sending(provider, kling, tmp_path, model_id):
    first, last = pictures(tmp_path, 2)
    request = await request_for(provider, model_id, task="img2video", inputs={"first_frame": [first], "last_frame": [last]})

    await refused(provider, kling, request, "takes no end picture")


async def test_an_end_picture_alone_is_refused(provider, kling, tmp_path):
    request = await request_for(provider, task="img2video", inputs={"last_frame": pictures(tmp_path, 1)})

    await refused(provider, kling, request)


async def test_image_to_video_needs_a_start_picture(provider, kling):
    await refused(provider, kling, await request_for(provider, task="img2video"), "start from")


async def test_text_to_video_refuses_pictures(provider, kling, tmp_path):
    request = await request_for(provider, inputs={"first_frame": pictures(tmp_path, 1)})

    await refused(provider, kling, request)


async def test_text_to_video_needs_a_prompt(provider, kling):
    await refused(provider, kling, await request_for(provider, prompt=""), "prompt")


async def test_a_model_that_lacks_the_task_is_refused(provider, kling):
    await refused(provider, kling, await request_for(provider, "kling-o1"), "cannot do txt2video")


@pytest.mark.parametrize("model_id,limit", [("kling-2.6", 2500), ("kling-3.0", 3072), ("kling-4.0", 26000)])
async def test_a_prompt_over_the_documented_limit_is_refused(provider, kling, model_id, limit):
    await refused(provider, kling, await request_for(provider, model_id, prompt="a" * (limit + 1)), "too long")


async def test_a_prompt_at_the_limit_is_sent(provider, kling):
    await provider.submit(await request_for(provider, "kling-2.6", prompt="a" * 2500))

    assert len(submits(kling)) == 1


async def test_mixed_language_prompts_share_the_budget(provider, kling):
    prompt = "a" * 20000 + "\u3042" * 6000

    await refused(provider, kling, await request_for(provider, "kling-4.0", prompt=prompt), "too long")


async def test_hdr_needs_a_large_enough_size(provider, kling):
    request = await request_for(provider, "kling-4.0", params={"x.dynamic_range": "hdr", "resolution": "720p"})

    await refused(provider, kling, request, "HDR needs 1080p")


async def test_hdr_at_1080p_is_sent(provider, kling):
    await provider.submit(await request_for(provider, "kling-4.0", params={"x.dynamic_range": "hdr", "resolution": "1080p"}))

    assert submits(kling)[-1]["body"]["settings"]["dynamic_range"] == "hdr"


async def test_native_audio_needs_1080p_on_kling_2_6(provider, kling):
    request = await request_for(provider, "kling-2.6", params={"generate_audio": True, "resolution": "720p"})

    await refused(provider, kling, request, "1080p")


async def test_audio_and_an_end_picture_cannot_be_combined_on_kling_2_6(provider, kling, tmp_path):
    first, last = pictures(tmp_path, 2)
    inputs = {"first_frame": [first], "last_frame": [last]}
    request = await request_for(
        provider, "kling-2.6", task="img2video", inputs=inputs, params={"generate_audio": True, "resolution": "1080p"},
    )

    await refused(provider, kling, request, "end picture")


@pytest.mark.parametrize("model_id", ["kling-2.6", "kling-2.5-turbo"])
async def test_an_end_picture_needs_1080p_on_the_older_models(provider, kling, tmp_path, model_id):
    first, last = pictures(tmp_path, 2)
    inputs = {"first_frame": [first], "last_frame": [last]}

    await refused(provider, kling, await request_for(provider, model_id, task="img2video", inputs=inputs), "1080p")

    await provider.submit(await request_for(provider, model_id, task="img2video", inputs=inputs, params={"resolution": "1080p"}))
    contents = submits(kling)[-1]["body"]["contents"]
    assert [item["type"] for item in contents] == ["prompt", "first_frame", "last_frame"]


async def test_a_start_picture_alone_makes_five_or_ten_seconds_on_o1(provider, kling, tmp_path):
    inputs = {"first_frame": pictures(tmp_path, 1)}
    seven = await request_for(provider, "kling-o1", task="img2video", inputs=inputs, params={"duration_s": 7})

    await refused(provider, kling, seven, "5 or 10")

    await provider.submit(await request_for(provider, "kling-o1", task="img2video", inputs=inputs, params={"duration_s": 10}))
    assert submits(kling)[-1]["path"] == "/omni-video/kling-o1"


async def test_reference_pictures_need_at_least_one_and_at_most_the_limit(provider, kling, tmp_path):
    none = await request_for(provider, "kling-3.0-omni", task="ref2video")
    many = await request_for(provider, "kling-3.0-omni", task="ref2video", inputs={"reference": pictures(tmp_path, 8)})

    await refused(provider, kling, none, "reference picture")
    await refused(provider, kling, many, "at most 7")


async def test_references_are_refused_for_other_tasks(provider, kling, tmp_path):
    request = await request_for(provider, "kling-4.0", inputs={"reference": pictures(tmp_path, 1)})

    await refused(provider, kling, request)


async def test_the_preview_model_takes_its_own_resolutions(provider, kling):
    await provider.submit(await request_for(provider, "kling-4.5-preview", params={"resolution": "480p", "duration_s": 45}))

    settings = submits(kling)[-1]["body"]["settings"]
    assert settings["resolution"] == "480p" and settings["duration"] == 45 and settings["aspect_ratio"] == "adaptive"


async def test_a_start_picture_leaves_the_shape_to_the_picture(provider, kling, tmp_path):
    inputs = {"first_frame": pictures(tmp_path, 1)}

    await provider.submit(await request_for(provider, "kling-4.5-preview", task="img2video", inputs=inputs))

    assert "aspect_ratio" not in submits(kling)[-1]["body"]["settings"]


@pytest.mark.parametrize("size,word", [((200, 200), "300"), ((1000, 300), "too"), ((300, 1000), "too")])
async def test_pictures_outside_klings_limits_are_refused_before_sending(provider, kling, tmp_path, size, word):
    inputs = {"first_frame": pictures(tmp_path, 1, size=size)}

    await refused(provider, kling, await request_for(provider, task="img2video", inputs=inputs), word)


async def test_an_unreadable_picture_is_refused(provider, kling, tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not a picture")
    media = LocalMedia(path, "image/png", path.stat().st_size)

    await refused(provider, kling, await request_for(provider, task="img2video", inputs={"first_frame": [media]}), "could not be read")


async def test_only_jpeg_and_png_are_sent(provider, kling, tmp_path):
    path = tmp_path / "frame.webp"
    Image.new("RGB", (400, 320)).save(path)
    media = LocalMedia(path, "image/webp", path.stat().st_size)

    await refused(provider, kling, await request_for(provider, task="img2video", inputs={"first_frame": [media]}), "JPEG or PNG")


async def test_a_picture_over_the_size_limit_is_refused(provider, kling, tmp_path):
    media = pictures(tmp_path, 1)[0]
    big = LocalMedia(media.path, media.media_type, 31 * 1024 * 1024)

    await refused(provider, kling, await request_for(provider, task="img2video", inputs={"first_frame": [big]}), "30 MB")


async def test_jpeg_frames_are_accepted(provider, kling, tmp_path):
    inputs = {"first_frame": pictures(tmp_path, 1, suffix=".jpg")}

    await provider.submit(await request_for(provider, task="img2video", inputs=inputs))

    assert len(submits(kling)) == 1
