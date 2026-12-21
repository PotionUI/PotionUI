from src.plugin_api.cloud import load_catalog_file, spec_problems

from backend.provider import KlingProvider

from .support import spec_of

VIDEO_TASKS = {
    "kling-4.5-preview": {"txt2video", "img2video"},
    "kling-4.0": {"txt2video", "img2video", "ref2video"},
    "kling-4.0-flash": {"txt2video", "img2video", "ref2video"},
    "kling-3.0-turbo": {"txt2video", "img2video"},
    "kling-3.0": {"txt2video", "img2video"},
    "kling-3.0-omni": {"txt2video", "img2video", "ref2video"},
    "kling-o1": {"img2video", "ref2video"},
    "kling-2.6": {"txt2video", "img2video"},
    "kling-2.5-turbo": {"txt2video", "img2video"},
}


async def test_every_documented_model_is_listed_with_valid_specs(provider, kling):
    specs = await provider.discover()

    assert {spec.provider_model_id for spec in specs} == set(VIDEO_TASKS) | {"kling-image-4.0"}
    assert all(spec_problems(spec) == [] for spec in specs)
    assert kling.requests == []


async def test_the_tasks_of_each_model_follow_the_documented_endpoints(provider):
    for model_id, tasks in VIDEO_TASKS.items():
        spec = await spec_of(provider, model_id)
        assert set(spec.tasks) == tasks and spec.outputs == {"video"}
        assert set(spec.raw["routes"]) == tasks
    image = await spec_of(provider, "kling-image-4.0")
    assert set(image.tasks) == {"txt2img", "img_edit"} and image.outputs == {"image"}


async def test_the_suggested_models_exist(provider):
    suggested = provider.suggested_model_ids()
    ids = {spec.provider_model_id for spec in await provider.discover()}

    assert len(suggested) >= 2 and set(suggested) <= ids
    assert load_catalog_file(KlingProvider.catalog_file)["checked"]


async def test_no_price_is_invented_because_kling_prices_in_units(provider):
    assert all(spec.pricing == () for spec in await provider.discover())


async def test_durations_follow_each_model(provider):
    flagship = next(p for p in (await spec_of(provider, "kling-4.0")).params if p.name == "duration_s")
    flash = next(p for p in (await spec_of(provider, "kling-4.0-flash")).params if p.name == "duration_s")
    preview = next(p for p in (await spec_of(provider, "kling-4.5-preview")).params if p.name == "duration_s")
    older = next(p for p in (await spec_of(provider, "kling-2.6")).params if p.name == "duration_s")

    assert (flagship.minimum, flagship.maximum) == (3, 30)
    assert (flash.minimum, flash.maximum) == (3, 20)
    assert (preview.minimum, preview.maximum) == (3, 45)
    assert older.kind == "enum" and older.values == (5, 10)


async def test_end_pictures_are_offered_only_where_the_api_takes_them(provider):
    with_end = {"kling-4.5-preview", "kling-4.0", "kling-3.0", "kling-3.0-omni", "kling-o1", "kling-2.6", "kling-2.5-turbo"}
    for model_id in VIDEO_TASKS:
        spec = await spec_of(provider, model_id)
        roles = {item.role for item in spec.inputs}
        assert ("last_frame" in roles) == (model_id in with_end), model_id
        assert "first_frame" in roles


async def test_start_picture_is_required_only_where_every_task_needs_it(provider):
    turbo = await spec_of(provider, "kling-3.0-turbo")
    flagship = await spec_of(provider, "kling-4.0")

    assert next(i for i in turbo.inputs if i.role == "first_frame").min_items == 1
    assert next(i for i in flagship.inputs if i.role == "first_frame").min_items == 0
    assert next(i for i in flagship.inputs if i.role == "reference").max_items == 10
    assert next(i for i in (await spec_of(provider, "kling-3.0-omni")).inputs if i.role == "reference").max_items == 7


async def test_picture_inputs_name_the_documented_formats_and_size(provider):
    spec = await spec_of(provider, "kling-4.0")
    older = await spec_of(provider, "kling-2.6")

    assert set(spec.inputs[0].formats) == {"jpeg", "jpg", "png"}
    assert spec.inputs[0].max_bytes == 30 * 1024 * 1024 and older.inputs[0].max_bytes == 50 * 1024 * 1024


async def test_aspect_ratio_is_not_offered_when_the_picture_decides_the_shape(provider):
    spec = await spec_of(provider, "kling-4.0")
    aspect = next(p for p in spec.params if p.name == "aspect_ratio")

    assert "img2video" not in aspect.tasks and {"txt2video", "ref2video"} == set(aspect.tasks)
    assert "adaptive" not in aspect.values and aspect.default == "16:9"


async def test_extras_and_audio_appear_only_on_the_models_that_have_them(provider):
    names = {}
    for model_id in VIDEO_TASKS:
        names[model_id] = {p.name for p in (await spec_of(provider, model_id)).params}

    assert "x.dynamic_range" in names["kling-4.0"] and "x.dynamic_range" not in names["kling-4.0-flash"]
    assert {"generate_audio", "x.multi_shot"} <= names["kling-3.0"] and {"generate_audio", "x.multi_shot"} <= names["kling-3.0-omni"]
    assert "generate_audio" in names["kling-2.6"] and "generate_audio" not in names["kling-2.5-turbo"]
    assert "generate_audio" not in names["kling-o1"] and "generate_audio" not in names["kling-4.0"]
    assert all("seed" not in n and "negative_prompt" not in n for n in names.values())


async def test_the_image_model_makes_up_to_nine_pictures_at_once(provider):
    spec = await spec_of(provider, "kling-image-4.0")

    assert spec.max_outputs_per_job == 9 and spec.raw["slug"] == "kling-4.0"
    assert {p.name for p in spec.params} == {"aspect_ratio", "resolution"}
    assert next(p for p in spec.params if p.name == "resolution").values == ("2k", "4k", "8k")
    assert [i.role for i in spec.inputs] == ["reference"] and spec.inputs[0].max_items == 10
