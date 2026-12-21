import pytest

from src.plugin_api.cloud import CloudError, CloudJob

from .fixtures import KEY
from .support import build, request_for, submits


@pytest.mark.parametrize("mode,kind", [
    ("moderated", "refused"), ("pack_exhausted_200", "credits"), ("pack_exhausted_429", "credits"),
    ("arrears", "credits"), ("abnormal", "refused"), ("no_permission", "refused"), ("ip", "refused"),
    ("rate", "rate_limited"), ("concurrency", "rate_limited"),
    ("invalid", "invalid_request"), ("invalid_200", "invalid_request"), ("not_found", "invalid_request"),
    ("down", "unavailable"), ("timeout", "unavailable"), ("plain_500", "unavailable"),
    ("unknown_code", "failed"), ("no_id", "failed"), ("not_json_shape", "failed"),
])
async def test_submit_failures_map_to_their_kinds(provider, kling, mode, kind):
    request = await request_for(provider)
    kling.create_mode = mode

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == kind and raised.value.user_message
    assert raised.value.request_sent is True and provider.idempotent_submit is False


async def test_an_error_code_in_an_http_200_answer_is_still_an_error(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "moderated"

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == "refused" and "content filter" in raised.value.user_message
    assert raised.value.detail.startswith("HTTP 200, code 1301")


async def test_a_resource_pack_code_wins_over_the_http_status(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "pack_exhausted_429"

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == "credits" and "resource pack" in raised.value.user_message
    assert raised.value.retry_after_s is None


async def test_a_rate_limit_keeps_the_retry_delay_kling_asked_for(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "rate"

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == "rate_limited" and raised.value.retry_after_s == 3.0
    assert "code 1302" in raised.value.detail


async def test_an_ip_allowlist_refusal_tells_the_admin_what_to_change(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "ip"

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == "refused" and "IP allowlist" in raised.value.user_message


async def test_a_bad_key_is_an_auth_error_that_never_shows_the_key(kling):
    made, http = build(kling, api_key="kling-wrong-key-SECRETVALUE-987654")
    try:
        with pytest.raises(CloudError) as raised:
            await made.submit(await request_for(made))
    finally:
        await http.close()

    error = raised.value
    assert error.kind == "auth" and "API key" in error.user_message
    assert "SECRETVALUE" not in error.detail and "SECRETVALUE" not in error.user_message
    assert error.detail.startswith("HTTP 401, code 1002")


async def test_a_key_echoed_in_a_200_error_is_scrubbed(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "echo_key"

    with pytest.raises(CloudError) as raised:
        await provider.submit(request)

    assert raised.value.kind == "invalid_request"
    assert KEY not in raised.value.detail and "TOPSECRET" not in raised.value.detail and "TOPSECRET" not in raised.value.user_message


async def test_a_failed_submit_sends_exactly_one_request(provider, kling):
    request = await request_for(provider)
    kling.create_mode = "invalid_200"

    with pytest.raises(CloudError):
        await provider.submit(request)

    assert len(submits(kling)) == 1


async def test_polling_a_bad_key_fails_as_auth(kling):
    made, http = build(kling, api_key="kling-wrong-key-SECRETVALUE-987654")
    try:
        with pytest.raises(CloudError) as raised:
            await made.poll(CloudJob(job_id="task-1", handle={"kind": "video"}))
    finally:
        await http.close()

    assert raised.value.kind == "auth" and "SECRETVALUE" not in raised.value.detail


async def test_the_health_check_costs_nothing_and_asks_for_a_recent_window(provider, kling):
    health = await provider.check()

    assert health.ok is True and health.credits_usd is None
    call = kling.requests[-1]
    assert call["path"] == "/account/costs" and int(call["query"]["end_time"]) > int(call["query"]["start_time"])


async def test_the_health_check_reports_a_bad_key_in_plain_words(provider, kling):
    kling.account_mode = "auth"

    health = await provider.check()

    assert health.ok is False and "API key" in health.message
