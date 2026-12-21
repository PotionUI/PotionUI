from decimal import Decimal

import pytest

from src.plugin_api.cloud import CloudError, CloudRequest
from src.plugin_api.cloud_testing import (
    SCENARIO_ASYNC,
    SCENARIO_ASYNC_FAILED,
    SCENARIO_CANCEL,
    ContractCase,
    run_contract,
)

from .fixtures import KEY, MP4
from .support import drive, polls, request_for


async def submitted(provider, model_id="kling-4.0", **fields):
    return await provider.submit(await request_for(provider, model_id, **fields))


async def test_polling_reads_the_task_through_the_shared_tasks_endpoint(provider, kling):
    job = await submitted(provider)

    first = await provider.poll(job)
    second = await provider.poll(job)
    third = await provider.poll(job)

    assert (first.state, second.state, third.state) == ("queued", "running", "succeeded")
    call = polls(kling)[0]
    assert call["query"] == {"task_ids": "task-1"} and call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert first.poll_after_s == 10.0 and second.poll_after_s == 15.0


async def test_a_finished_video_carries_its_file_and_the_cash_cost(provider, kling):
    job = await submitted(provider)

    status = await drive(provider, job)

    artifact = status.result.artifacts[0]
    assert artifact.modality == "video" and artifact.media_type == "video/mp4" and artifact.index == 0
    assert artifact.url == kling.clip()
    assert status.result.provider_job_id == "task-1" and status.progress == 1.0
    assert status.result.cost.amount_usd == Decimal("0.75") and status.result.cost.source == "provider"


@pytest.mark.parametrize("mode,amount", [
    ("unit_billing", None), ("cny_billing", None), ("no_billing", None), ("two_billing", Decimal("0.75")),
])
async def test_only_dollar_cash_charges_become_a_reported_cost(provider, kling, mode, amount):
    kling.poll_mode = mode
    job = await submitted(provider)

    status = await drive(provider, job)

    assert status.state == "succeeded"
    assert (status.result.cost.amount_usd if status.result.cost else None) == amount


async def test_a_failed_task_reports_kling_reason(provider, kling):
    kling.poll_mode = "failed"
    job = await submitted(provider)

    status = await drive(provider, job)

    assert status.state == "failed" and "the model crashed upstream" in status.message


async def test_a_moderated_task_is_a_refusal_with_the_reason_for_the_admin(provider, kling):
    kling.poll_mode = "moderated"
    job = await submitted(provider)

    with pytest.raises(CloudError) as raised:
        await drive(provider, job)

    assert raised.value.kind == "refused" and "content filter" in raised.value.user_message
    assert "risk control" in raised.value.detail and "risk control" not in raised.value.user_message


async def test_an_unknown_task_has_expired(provider, kling):
    kling.poll_mode = "empty"
    job = await submitted(provider)

    status = await provider.poll(job)

    assert status.state == "expired" and "task-1" in status.message


async def test_a_success_without_a_file_address_fails(provider, kling):
    kling.poll_mode = "no_url"
    job = await submitted(provider)

    with pytest.raises(CloudError) as raised:
        await drive(provider, job)

    assert raised.value.kind == "failed"


async def test_the_key_is_removed_from_text_kling_echoes_back(provider, kling):
    kling.poll_mode = "key_in_message"
    job = await submitted(provider)

    status = await drive(provider, job)

    assert status.state == "failed" and KEY not in status.message and "TOPSECRET" not in status.message


async def test_there_is_no_cancel_so_stopping_only_stops_waiting(provider, kling):
    kling.poll_mode = "forever"
    job = await submitted(provider)

    assert provider.supports_cancel is False
    assert await provider.cancel(job) is False
    stopped = await provider.poll(job)
    again = await provider.poll(job)

    assert stopped.state == "cancelled" and "may still finish" in stopped.message
    assert again.state == "running"


async def test_the_download_never_carries_the_api_key_to_the_file_host(provider, kling, tmp_path):
    job = await submitted(provider)
    status = await drive(provider, job)

    path = await provider.fetch(status.result.artifacts[0], tmp_path / "out.mp4")

    assert path.read_bytes() == MP4
    assert len(kling.cdn_requests) == 1
    sent = {name.lower() for name in kling.cdn_requests[0]["headers"]}
    assert "authorization" not in sent and KEY not in repr(kling.cdn_requests)
    assert all(call["headers"]["Authorization"] == f"Bearer {KEY}" for call in kling.requests)


async def test_the_contract_kit_async_scenarios_pass(provider, kling, tmp_path):
    async def advance(seconds):
        return None

    def make_provider(scenario):
        kling.polls = 0
        kling.poll_mode = "failed" if scenario == SCENARIO_ASYNC_FAILED else "forever" if scenario == SCENARIO_CANCEL else "ok"
        return provider

    def make_request(specs, scenario):
        spec = next(spec for spec in specs if spec.provider_model_id == "kling-3.0-turbo")
        return CloudRequest(model=spec, task="txt2video", prompt="a wave", client_reference="contract")

    async def probe(mode):
        kling.create_mode = mode
        try:
            await submitted(provider)
        finally:
            kling.create_mode = "ok"

    case = ContractCase(
        make_provider=make_provider,
        advance=advance,
        scenarios=(SCENARIO_ASYNC, SCENARIO_ASYNC_FAILED, SCENARIO_CANCEL),
        make_request=make_request,
        error_probes={
            "credits": lambda: probe("pack_exhausted_200"),
            "refused": lambda: probe("moderated"),
            "rate_limited": lambda: probe("rate"),
            "invalid_request": lambda: probe("invalid_200"),
            "unavailable": lambda: probe("down"),
            "auth": lambda: probe("bad_key"),
        },
    )

    ran = await run_contract(case, tmp_path)

    assert {"discover_returns_valid_specs", "async_poll_reaches_success", "async_poll_reaches_failure",
            "fetch_writes_artifacts", "cancel_semantics_match_support", "errors_map_to_kinds"} <= set(ran)
