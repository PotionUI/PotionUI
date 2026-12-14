import copy

import pytest

from src.features.generation.engine import deep_update, validate_pipe_configuration
from src.features.generation.prompt_batch import MAX_BATCH_IMAGES, PromptBatch
from src.pipelines.catalog import PipeCatalog

GENERATORS = ["generator/moss_image", "generator/qwen_image21", "generator/z_image", "generator/video_ltx"]


@pytest.fixture(scope="module")
def pipe_catalog():
    return PipeCatalog("src/pipelines/pipes", "pipes/custom")


def _quantity_cap(pipe_class):
    return next(spec.max_value for spec in pipe_class.configuration() if spec.name == "quantity")


def _batched_config(pipe_class, count, per_prompt):
    batch = PromptBatch(per_prompt=per_prompt, pairs=[{"positive": "p", "negative": ""}] * (count * per_prompt))
    pipes = [{"name": pipe_class.name, "config": {"quantity": count * per_prompt}}]
    batch.apply_to_pipes(pipes)
    return deep_update(copy.deepcopy(pipe_class.get_default_config() or {}), pipes[0]["config"])


@pytest.mark.parametrize("name", GENERATORS)
def test_a_batch_up_to_the_image_cap_passes_the_generator_spec(name, pipe_catalog):
    pipe_class = pipe_catalog.get_pipe(name)
    per_prompt = min(_quantity_cap(pipe_class), 4)
    count = MAX_BATCH_IMAGES // per_prompt

    validated = validate_pipe_configuration(pipe_class, _batched_config(pipe_class, count, per_prompt))

    assert validated["quantity"] == count * per_prompt


@pytest.mark.parametrize("name", GENERATORS)
def test_a_per_prompt_quantity_over_the_generator_cap_is_still_refused(name, pipe_catalog):
    pipe_class = pipe_catalog.get_pipe(name)
    per_prompt = _quantity_cap(pipe_class) + 1

    with pytest.raises(ValueError, match="quantity"):
        validate_pipe_configuration(pipe_class, _batched_config(pipe_class, 2, per_prompt))


@pytest.mark.parametrize("name", GENERATORS)
def test_a_plain_run_over_the_generator_cap_is_still_refused(name, pipe_catalog):
    pipe_class = pipe_catalog.get_pipe(name)
    config = deep_update(copy.deepcopy(pipe_class.get_default_config() or {}), {"quantity": _quantity_cap(pipe_class) + 1})

    with pytest.raises(ValueError, match="quantity"):
        validate_pipe_configuration(pipe_class, config)


def test_a_marker_that_does_not_match_the_quantity_does_not_lift_the_cap(pipe_catalog):
    pipe_class = pipe_catalog.get_pipe("generator/moss_image")
    config = _batched_config(pipe_class, 3, 4)
    config["quantity"] = 20

    with pytest.raises(ValueError, match="quantity"):
        validate_pipe_configuration(pipe_class, config)


def test_a_marker_over_the_batch_image_cap_does_not_lift_the_cap(pipe_catalog):
    pipe_class = pipe_catalog.get_pipe("generator/moss_image")
    config = _batched_config(pipe_class, MAX_BATCH_IMAGES + 1, 1)

    with pytest.raises(ValueError, match=f"but got: {MAX_BATCH_IMAGES + 1}$"):
        validate_pipe_configuration(pipe_class, config)


def test_a_batched_refusal_reports_the_per_prompt_quantity_it_compared(pipe_catalog):
    pipe_class = pipe_catalog.get_pipe("generator/video_ltx")
    per_prompt = _quantity_cap(pipe_class) + 1

    with pytest.raises(ValueError, match=f"but got: {per_prompt} per prompt$"):
        validate_pipe_configuration(pipe_class, _batched_config(pipe_class, 2, per_prompt))
