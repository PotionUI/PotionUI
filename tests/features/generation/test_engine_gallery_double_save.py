from unittest.mock import Mock

from src.features.generation.engine import GenerationEngine
from src.pipelines.contracts import BasePipe, IOType, PipeInputSpec, PipeOutput, PipeOutputSpec
from src.pipelines.outputs import GalleryGenerationOutput, ImageGenerationOutput
from src.pipelines.pipes.gallery.main import GalleryPipe


class SavingRefiner(BasePipe):
    name = "saving_refiner"
    description = "emits its own final gallery"
    gallery_mirrors_result = True

    def process(self, pipe_input, generation_outputs):
        image = object()
        generation_outputs(GalleryGenerationOutput(images=[ImageGenerationOutput(image=image, temporary=False)]))
        return PipeOutput(output={"image": [image]})

    @classmethod
    def get_default_config(cls):
        return {}

    @classmethod
    def configuration(cls):
        return []

    @classmethod
    def inputs(cls):
        return []

    @classmethod
    def outputs(cls):
        return [PipeOutputSpec("image", IOType.IMAGE, "", True)]


class ShotSaver(SavingRefiner):
    name = "shot_saver"
    description = "saves per-shot clips itself and outputs something else"
    gallery_mirrors_result = False


CATALOG = {"saving_refiner": SavingRefiner, "shot_saver": ShotSaver, "gallery": GalleryPipe}


def _engine():
    catalog = Mock()
    catalog.get_pipe = Mock(side_effect=CATALOG.get)
    return GenerationEngine(
        gpu=Mock(), pipe_catalog=catalog, settings=Mock(), system_monitor=Mock(),
        memory_advisor=Mock(), llm_service=Mock(),
    )


def _pipe(name, inputs=()):
    return {"name": name, "id": None, "enabled": True, "config": {}, "input": list(inputs)}


def _saved_images(pipes):
    outputs = []
    _engine().generate(pipes, outputs.append, generation_id="g1")
    return [
        image
        for output in outputs
        if isinstance(output, GalleryGenerationOutput)
        for image in output.images
        if not image.temporary
    ]


def test_a_pipe_wired_to_a_gallery_pipe_leaves_the_saving_to_it():
    pipes = [_pipe("saving_refiner"), _pipe("gallery", [["image", "saving_refiner", "image"]])]

    assert len(_saved_images(pipes)) == 1


def test_a_pipe_with_no_gallery_pipe_still_saves_its_own_result():
    assert len(_saved_images([_pipe("saving_refiner")])) == 1


def test_a_disabled_gallery_pipe_does_not_take_over_the_saving():
    gallery = _pipe("gallery", [["image", "saving_refiner", "image"]])
    gallery["enabled"] = False

    assert len(_saved_images([_pipe("saving_refiner"), gallery])) == 1


def test_a_pipe_that_does_not_declare_its_gallery_a_mirror_keeps_saving_what_it_emits():
    pipes = [_pipe("shot_saver"), _pipe("gallery", [["image", "shot_saver", "image"]])]

    assert len(_saved_images(pipes)) == 2
