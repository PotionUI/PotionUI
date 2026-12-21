import asyncio
import threading

from src.features.llm.native.runtime import _submit_cancellable


async def _run_on_pool():
    future, _raw, _done, _outcome = _submit_cancellable(threading.get_ident)
    return await future


async def test_local_llm_work_stays_on_a_fixed_pair_of_threads():
    idents = [await _run_on_pool() for _ in range(8)]
    concurrent = await asyncio.gather(*[_run_on_pool() for _ in range(6)])

    assert threading.get_ident() not in idents
    assert len(set(idents + concurrent)) <= 2
