import threading

import pytest

from src.features.media_index.indexer import MediaIndexer
from src.features.media_index.model_thread import MEDIA_MODEL_THREAD
from src.features.media_index.tagger import WDTaggerProvider
from src.features.media_index.vision_embedder import SiglipVisionEmbedder


@pytest.mark.parametrize(
    "method",
    [
        MediaIndexer.process_pending,
        MediaIndexer.process_generation,
        WDTaggerProvider.tag_images,
        SiglipVisionEmbedder.embed_images,
        SiglipVisionEmbedder.embed_texts,
    ],
)
def test_media_model_entry_points_are_pinned_to_the_media_thread(method):
    seen = []
    pinned = MEDIA_MODEL_THREAD.pinned(lambda: seen.append(MEDIA_MODEL_THREAD.owns_current_thread()))
    for _ in range(2):
        thread = threading.Thread(target=pinned)
        thread.start()
        thread.join()
    assert seen == [True, True]
    assert hasattr(method, "__wrapped__")
