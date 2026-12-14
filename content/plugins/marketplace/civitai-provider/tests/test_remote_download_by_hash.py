import asyncio

import pytest

from provider.civitai_provider import CivitaiProvider
from src.plugin_api.providers import ProviderNotFoundError

SHA = "ab" * 32
CDN = "https://cdn.invalid/signed/model.safetensors"


def provider(version, *, prepared=CDN):
    instance = CivitaiProvider.__new__(CivitaiProvider)
    instance._initialized = True
    seen = {}

    async def no_wait():
        return None

    async def get_json(url, what=None):
        seen["lookup"] = url
        return 200, version

    async def get_session():
        return None

    async def prepare(session, url, headers):
        seen["prepared"] = url
        return prepared

    instance._rate_limit = no_wait
    instance._get_json = get_json
    instance._get_session = get_session
    instance.prepare_download = prepare
    return instance, seen


def run(coro):
    return asyncio.run(coro)


def test_the_file_whose_hash_matches_is_resolved_not_the_first_one():
    version = {"files": [
        {"hashes": {"SHA256": "cd" * 32}, "downloadUrl": "https://civitai.com/api/download/models/1"},
        {"hashes": {"SHA256": SHA.upper()}, "downloadUrl": "https://civitai.com/api/download/models/2", "sizeKB": 2},
    ]}
    instance, seen = provider(version)

    ref = run(instance.resolve_remote_download_by_hash(SHA))

    assert seen["prepared"].endswith("/models/2")
    assert ref.url == CDN
    assert ref.headers == {}
    assert ref.size_hint == 2048


def test_a_version_with_no_matching_file_is_a_miss():
    instance, _ = provider({"files": [{"hashes": {"SHA256": "cd" * 32}, "downloadUrl": "https://x.invalid/1"}]})

    with pytest.raises(ProviderNotFoundError):
        run(instance.resolve_remote_download_by_hash(SHA))


def test_a_link_that_stays_on_civitai_is_refused_instead_of_handed_to_a_worker():
    version = {"files": [{"hashes": {"SHA256": SHA}, "downloadUrl": "https://civitai.com/api/download/models/2"}]}
    instance, _ = provider(version, prepared="https://civitai.com/api/download/models/2?token=secret")

    with pytest.raises(Exception, match="pre-signed"):
        run(instance.resolve_remote_download_by_hash(SHA))
