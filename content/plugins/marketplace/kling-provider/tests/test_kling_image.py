import pytest

from src.plugin_api.cloud import CloudError

from .support import drive, pictures, request_for, submits


async def image_request(provider, task="txt2img", **fields):
    return await request_for(provider, "kling-image-4.0", task=task, **fields)


async def test_text_to_image_uses_the_image_generation_path_with_the_model_slug(provider, kling):
    job = await provider.submit(await image_request(provider, count=3, params={"resolution": "4k", "aspect_ratio": "3:2"}))

    call = submits(kling)[-1]
    assert call["path"] == "/image-generation/kling-4.0"
    assert call["body"] == {
        "contents": [{"type": "prompt", "text": "a lighthouse at dusk"}],
        "settings": {"result_type": "single", "n": 3, "resolution": "4k", "aspect_ratio": "3:2"},
    }
    assert job.handle == {"kind": "image"} and job.poll_after_s == 3.0


async def test_the_documented_defaults_are_sent_when_nothing_is_chosen(provider, kling):
    await provider.submit(await image_request(provider))

    assert submits(kling)[-1]["body"]["settings"] == {"result_type": "single", "n": 1, "resolution": "2k", "aspect_ratio": "auto"}


async def test_editing_sends_reference_images_with_ids(provider, kling, tmp_path):
    refs = pictures(tmp_path, 2)

    await provider.submit(await image_request(provider, task="img_edit", inputs={"reference": refs}))

    contents = submits(kling)[-1]["body"]["contents"]
    assert [item["type"] for item in contents] == ["prompt", "refer_image", "refer_image"]
    assert [item["id"] for item in contents[1:]] == ["image_1", "image_2"]
    assert not contents[1]["url"].startswith("data:")


async def test_editing_without_a_picture_is_refused_before_sending(provider, kling):
    with pytest.raises(CloudError) as raised:
        await provider.submit(await image_request(provider, task="img_edit"))

    assert raised.value.kind == "invalid_request" and raised.value.request_sent is False and submits(kling) == []


async def test_more_than_ten_pictures_are_refused(provider, kling, tmp_path):
    request = await image_request(provider, task="img_edit", inputs={"reference": pictures(tmp_path, 11)})

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert "at most 10" in raised.value.user_message and submits(kling) == []


@pytest.mark.parametrize("count", [0, 10])
async def test_a_picture_count_outside_one_to_nine_is_refused(provider, kling, count):
    with pytest.raises(CloudError) as raised:
        await provider.submit(await image_request(provider, count=count))

    assert raised.value.request_sent is False and submits(kling) == []


async def test_a_crowded_edit_has_a_shorter_prompt_limit(provider, kling, tmp_path):
    refs = pictures(tmp_path, 8)
    request = await image_request(provider, task="img_edit", prompt="a" * 10001, inputs={"reference": refs})

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert "too long" in raised.value.user_message and submits(kling) == []

    await provider.submit(await image_request(provider, prompt="a" * 10001))
    assert len(submits(kling)) == 1


async def test_finished_pictures_become_image_artifacts(provider, kling, tmp_path):
    kling.poll_mode = "image"
    job = await provider.submit(await image_request(provider, count=2))

    status = await drive(provider, job)

    assert status.state == "succeeded"
    assert [(a.modality, a.index, a.media_type) for a in status.result.artifacts] == [("image", 0, "image/png"), ("image", 1, "image/png")]
    path = await provider.fetch(status.result.artifacts[0], tmp_path / "one.png")
    assert path.exists() and len(kling.cdn_requests) == 1
    assert "authorization" not in {name.lower() for name in kling.cdn_requests[0]["headers"]}


async def test_image_polling_is_quicker_than_video(provider, kling):
    kling.poll_mode = "image"
    job = await provider.submit(await image_request(provider))

    status = await provider.poll(job)

    assert status.state == "running" and status.poll_after_s == 5.0
