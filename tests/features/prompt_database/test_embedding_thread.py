import tempfile
import threading
from pathlib import Path

from src.features.prompt_database.embedding import LocalEmbeddingProvider
from tests.fixtures.model_roots import make_roots


async def test_local_embeddings_always_run_on_one_thread():
    provider = LocalEmbeddingProvider(
        resolver=make_roots(Path(tempfile.mkdtemp(prefix="embed-thread-test-")), types=[]),
        model_name="fake/model",
    )
    idents = []
    provider._embed_sync = lambda texts: (idents.append(threading.get_ident()), [[0.0]])[1]

    await provider.embed(["a"])
    await provider.embed(["b"])
    await provider.embed(["c"])

    assert len(set(idents)) == 1
    assert idents[0] != threading.get_ident()
