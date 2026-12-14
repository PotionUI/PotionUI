from src.features.generation.orchestrator import GenerationOrchestrator
from src.pipelines.outputs import GalleryGenerationOutput, VideoGenerationOutput


def _gallery_metadata(**video):
    return {
        'handler': 'GalleryGenerationOutputHandler',
        'processed': True,
        'processed_images': [],
        'processed_videos': [video],
        'processed_audios': [],
        'processed_meshes': [],
    }


def test_a_gallery_whose_final_video_failed_to_save_is_a_failure():
    output = GalleryGenerationOutput(images=[], videos=[VideoGenerationOutput(video_path='/x.mp4', temporary=False)])
    metadata = _gallery_metadata(temporary=False, processed=False, save_error="Failed to save video")

    assert GenerationOrchestrator._final_save_error(output, metadata) == "Failed to save video"


def test_a_gallery_whose_temporary_video_failed_to_save_is_not_a_failure():
    output = GalleryGenerationOutput(images=[], videos=[VideoGenerationOutput(video_path='/x.mp4', temporary=True)])
    metadata = _gallery_metadata(temporary=True, processed=True)

    assert GenerationOrchestrator._final_save_error(output, metadata) is None


def test_a_gallery_whose_final_image_save_error_is_reported():
    output = GalleryGenerationOutput(images=[])
    metadata = _gallery_metadata(temporary=False, processed=True)
    metadata['processed_videos'] = []
    metadata['processed_images'] = [{'temporary': False, 'processed': True, 'save_error': "Failed to save image"}]

    assert GenerationOrchestrator._final_save_error(output, metadata) == "Failed to save image"


def test_a_gallery_with_every_item_saved_is_not_a_failure():
    output = GalleryGenerationOutput(images=[])
    metadata = _gallery_metadata(temporary=False, processed=True, saved_path='/out/a.mp4')

    assert GenerationOrchestrator._final_save_error(output, metadata) is None
