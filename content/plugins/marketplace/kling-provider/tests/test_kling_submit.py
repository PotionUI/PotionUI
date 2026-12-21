import base64

from backend.mapping import build_request

from .fixtures import KEY
from .support import pictures, request_for, submits


async def test_text_to_video_posts_the_model_in_the_path_with_prompt_and_settings(provider, kling):
    job = await provider.submit(await request_for(provider))

    call = submits(kling)[-1]
    assert call["path"] == "/text-to-video/kling-4.0"
    assert call["body"] == {
        "prompt": "a lighthouse at dusk",
        "settings": {"duration": 10, "resolution": "1080p", "aspect_ratio": "16:9"},
    }
    assert job.job_id == "task-1" and job.handle == {"kind": "video"} and job.poll_after_s == 10.0


async def test_chosen_settings_use_the_documented_field_names(provider, kling):
    params = {"duration_s": 7, "resolution": "4k", "aspect_ratio": "9:16", "x.dynamic_range": "hdr"}

    await provider.submit(await request_for(provider, params=params))

    assert submits(kling)[-1]["body"]["settings"] == {
        "duration": 7, "resolution": "4k", "aspect_ratio": "9:16", "dynamic_range": "hdr",
    }


async def test_the_key_goes_in_the_bearer_header_and_nowhere_else(provider, kling):
    await provider.submit(await request_for(provider))

    call = submits(kling)[-1]
    assert call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert KEY not in str(call["body"]) and KEY not in str(call["query"]) and KEY not in call["path"]


async def test_image_to_video_sends_a_contents_list_with_raw_base64_frames(provider, kling, tmp_path):
    first, last = pictures(tmp_path, 2)
    inputs = {"first_frame": [first], "last_frame": [last]}

    await provider.submit(await request_for(provider, task="img2video", inputs=inputs, params={"duration_s": 6}))

    call = submits(kling)[-1]
    assert call["path"] == "/image-to-video/kling-4.0"
    contents = call["body"]["contents"]
    assert [item["type"] for item in contents] == ["prompt", "first_frame", "last_frame"]
    assert contents[0]["text"] == "a lighthouse at dusk"
    assert contents[1]["url"] == base64.b64encode(first.path.read_bytes()).decode("ascii")
    assert not contents[1]["url"].startswith("data:") and not contents[2]["url"].startswith("data:")
    assert call["body"]["settings"] == {"duration": 6, "resolution": "1080p"}
    assert "prompt" not in call["body"]


async def test_reference_to_video_goes_to_the_omni_endpoint_with_numbered_references(provider, kling, tmp_path):
    first = pictures(tmp_path, 1)
    refs = pictures(tmp_path, 2, size=(400, 400))
    inputs = {"first_frame": first, "reference": refs}

    await provider.submit(await request_for(provider, "kling-3.0-omni", task="ref2video", inputs=inputs))

    call = submits(kling)[-1]
    assert call["path"] == "/omni-video/kling-3.0-omni"
    contents = call["body"]["contents"]
    assert [item["type"] for item in contents] == ["prompt", "first_frame", "refer_image", "refer_image"]
    assert [item.get("id") for item in contents if item["type"] == "refer_image"] == ["image_1", "image_2"]
    assert "aspect_ratio" not in call["body"]["settings"]


async def test_a_reference_video_without_a_start_picture_states_the_shape(provider, kling, tmp_path):
    refs = pictures(tmp_path, 1)

    await provider.submit(await request_for(provider, "kling-4.0", task="ref2video", inputs={"reference": refs}))

    assert submits(kling)[-1]["body"]["settings"]["aspect_ratio"] == "16:9"


async def test_omni_models_make_text_only_videos_through_the_omni_endpoint(provider, kling):
    await provider.submit(await request_for(provider, "kling-3.0-omni"))

    call = submits(kling)[-1]
    assert call["path"] == "/omni-video/kling-3.0-omni"
    assert call["body"]["contents"] == [{"type": "prompt", "text": "a lighthouse at dusk"}]
    assert call["body"]["settings"]["aspect_ratio"] == "16:9"


async def test_audio_and_several_shots_use_the_settings_names_kling_documents(provider, kling):
    params = {"generate_audio": True, "x.multi_shot": False, "resolution": "1080p"}

    await provider.submit(await request_for(provider, "kling-3.0", params=params))

    call = submits(kling)[-1]
    assert call["path"] == "/text-to-video/kling-3.0"
    assert call["body"]["settings"]["audio"] == "native" and call["body"]["settings"]["multi_shot"] is False


async def test_audio_off_is_sent_explicitly(provider, kling):
    await provider.submit(await request_for(provider, "kling-3.0", params={"generate_audio": False}))

    assert submits(kling)[-1]["body"]["settings"]["audio"] == "off"


async def test_models_without_audio_never_get_an_audio_setting(provider, kling):
    await provider.submit(await request_for(provider, "kling-4.0", params={"generate_audio": True}))

    assert "audio" not in submits(kling)[-1]["body"]["settings"]


async def test_the_old_models_take_their_documented_paths(provider, kling):
    for model_id, path in (
        ("kling-4.5-preview", "/text-to-video/kling-4.5-preview"),
        ("kling-4.0-flash", "/text-to-video/kling-4.0-flash"),
        ("kling-3.0-turbo", "/text-to-video/kling-3.0-turbo"),
        ("kling-2.6", "/text-to-video/kling-2.6"),
        ("kling-2.5-turbo", "/text-to-video/kling-2.5-turbo"),
    ):
        await provider.submit(await request_for(provider, model_id))
        assert submits(kling)[-1]["path"] == path


async def test_the_older_models_send_their_documented_defaults(provider, kling):
    await provider.submit(await request_for(provider, "kling-2.6"))

    assert submits(kling)[-1]["body"]["settings"] == {"duration": 5, "resolution": "720p", "aspect_ratio": "16:9"}


async def test_no_user_id_seed_or_negative_prompt_is_sent(provider, kling):
    request = await request_for(provider, user_ref="ref-abc", seed=7, negative_prompt="blurry")

    await provider.submit(request)

    call = submits(kling)[-1]
    assert "ref-abc" not in repr(call["body"]) and "ref-abc" not in repr(call["headers"])
    assert "seed" not in repr(call["body"]) and "blurry" not in repr(call["body"])


async def test_building_a_request_needs_no_network(provider, tmp_path):
    path, body = build_request(await request_for(provider, "kling-2.5-turbo"))

    assert path == "/text-to-video/kling-2.5-turbo" and body["settings"]["duration"] == 5
