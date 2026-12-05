"""`generation.smoke` - prove the setup actually produces an image, by running
one, for real, through the normal generation path (`GenerationOrchestrator.
start_generation` - the exact entry point the generation API route uses, not
a side door). No fakes here; tests around this executor fake the orchestrator
itself at the constructor boundary (see `tests/features/recipes/executors/
test_generation_smoke.py`) rather than ever touching a real backend/GPU.

Success is "the generation reached `completed` and produced at least one
non-temporary output" - `min_outputs: 1` in spirit, mirroring
`scripts/preset_test_suite.py`'s own case-outcome check. Form data comes from
the same fixture-building `_fixture_form.py` shares with `pipeline.render`,
overlaid with the recipe's `smoke:` section (small resolution/step count,
kept fast on purpose) - see `Recipe.smoke` / `RecipeSmokeRef` in
`recipe_schema.py`.

A missing backend/GPU is a normal, expected failure mode for a fresh
install - it is reported as a plain sentence with a `suggested_repair`, never
an unhandled traceback (the orchestrator's own errors are caught here).

Model-typed fields must resolve to a REAL indexed model, not `_fixture_form.py`'s
`/SETUP-CHECK` dry-run placeholder, or the loader receives a bogus checkpoint
path. This executor passes its own `recipe`/`model_repository` into
`build_fixture_form_data` (see `_fixture_form._resolve_model_fields`); a field
whose recipe artifact isn't indexed yet fails the step up front via
`RequiredModelMissing`, naming the missing file, instead of reaching the loader.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Dict, Optional

from src.features.generation.error_classification import UNCLASSIFIED, classification_for_code, classify_error_text
from src.features.presets.loader import PresetTemplateLoader
from src.features.recipes.executors._async_bridge import run_sync
from src.features.recipes.executors._fixture_form import RequiredModelMissing, build_fixture_form_data
from src.features.recipes.executors.base import StepContext, StepResult
from src.features.recipes.schema import DEFAULT_SMOKE_TIMEOUT_SECONDS
from src.platform.templating import TemplateProcessor

logger = logging.getLogger(__name__)

_TERMINAL_STATES = {"completed", "failed", "cancelled"}


def _span(seconds: int) -> str:
    if seconds >= 120:
        return f"{seconds // 60} minutes"
    return f"{seconds} second" if seconds == 1 else f"{seconds} seconds"


def _plain_reason(raw: Optional[str], code: Optional[str] = None, message: Optional[str] = None) -> str:
    classification = classification_for_code(code) if code else None
    if classification is None or classification.category == UNCLASSIFIED:
        classification = classify_error_text(raw)
    if classification.category == UNCLASSIFIED and message:
        return message.rstrip(".")
    return classification.summary.rstrip(".")


def _did_not_finish(reason: str) -> str:
    return f"The test didn't finish: {reason[:1].lower()}{reason[1:]}."


class GenerationSmokeExecutor:
    advisory = True

    def __init__(
        self,
        preset_template_loader: PresetTemplateLoader,
        template_processor: TemplateProcessor,
        generation_orchestrator: Any,
        file_repository: Any = None,
        model_repository: Any = None,
        app_loop: Optional[Callable[[], Optional[asyncio.AbstractEventLoop]]] = None,
        preset_db_repo: Any = None,
    ):
        self.preset_db_repo = preset_db_repo
        self.preset_template_loader = preset_template_loader
        self.template_processor = template_processor
        self.orchestrator = generation_orchestrator
        self.app_loop = app_loop
        if file_repository is None:
            from src.features.generation.file_repository import FileRepository

            file_repository = FileRepository()
        self.file_repository = file_repository
        if model_repository is None:
            from src.features.models.repository import model_repo as model_repository
        self.model_repository = model_repository

    def _admin_defaults(self, preset_id: str, mode: str) -> Dict[str, Any]:
        if self.preset_db_repo is None:
            return {}
        stored = (self.preset_db_repo.get_preset_form_overrides(preset_id) or {}).get(mode) or {}
        return {name: entry.get("default") for name, entry in stored.items() if isinstance(entry, dict)}

    def _running_app_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        if self.app_loop is None:
            return None
        loop = self.app_loop()
        if loop is None or loop.is_closed() or not loop.is_running():
            raise RuntimeError("Application event loop is not running")
        return loop

    def execute(self, context: StepContext) -> StepResult:
        preset_id = context.step.params.get("preset_id")
        mode = context.step.params.get("mode")
        if not preset_id or not mode:
            return StepResult.fail(
                "GENERATION_SMOKE_MISCONFIGURED",
                "This step doesn't say which preset and mode to run.",
            )

        preset_template = self.preset_template_loader.load_preset_by_id(preset_id)
        if preset_template is None:
            return StepResult.fail(
                "PRESET_MISSING_ON_DISK",
                f"The preset this setup needs ('{preset_id}') isn't available on this installation.",
            )
        if mode not in preset_template.modes:
            return StepResult.fail(
                "MODE_NOT_FOUND",
                f"Preset '{preset_template.name}' has no '{mode}' mode to run.",
            )

        smoke = context.recipe.smoke
        overrides = dict(smoke.form) if smoke else {}
        if smoke and smoke.seed is not None:
            overrides.setdefault("seed", smoke.seed)

        try:
            form_data = build_fixture_form_data(
                preset_template,
                mode,
                overrides=overrides,
                recipe=context.recipe,
                model_repository=self.model_repository,
                selections=context.selections,
                prompt=smoke.prompt if smoke else None,
                admin_defaults=self._admin_defaults(preset_id, mode),
            )
        except RequiredModelMissing as exc:
            return StepResult.fail(
                "GENERATION_SMOKE_MODEL_MISSING",
                f"The test generation needs '{exc.display_name}' ({exc.filename}), "
                "but it isn't indexed on this installation yet.",
                suggested_repair=(
                    "Make sure the file is in your models folder, then retry this step "
                    "(or run 'Find models you already have' again first)."
                ),
            )
        except Exception as exc:
            return StepResult.fail(
                "GENERATION_SMOKE_FORM_FAILED",
                f"The test picture for '{preset_template.name}' couldn't be prepared.",
                technical_detail=f"{type(exc).__name__}: {exc}",
            )

        try:
            app_loop = self._running_app_loop()
        except RuntimeError as exc:
            return StepResult.fail(
                "GENERATION_SMOKE_NO_APP_LOOP",
                "The test didn't start because PotionUI was still starting up.",
                suggested_repair="Wait a moment, then make a picture in Generate to try again.",
                technical_detail=str(exc),
            )

        try:
            outcome = run_sync(
                self._run(
                    preset_id=preset_id,
                    mode=mode,
                    form_data=form_data,
                    user_id=context.owner_user_id,
                    prompt=smoke.prompt if smoke else "",
                    negative_prompt=smoke.negative_prompt if smoke else "",
                    report_progress=context.report_progress,
                    is_cancelled=context.is_cancelled,
                    timeout_seconds=smoke.timeout_seconds if smoke else DEFAULT_SMOKE_TIMEOUT_SECONDS,
                ),
                loop=app_loop,
            )
        except Exception as exc:
            return StepResult.fail(
                "GENERATION_SMOKE_FAILED",
                _did_not_finish(_plain_reason(str(exc))),
                suggested_repair=(
                    "Make sure a backend for this preset's engine is running and reachable, "
                    "then make a picture in Generate to try again."
                ),
                technical_detail=f"{type(exc).__name__}: {exc}",
            )

        if outcome.get("run_cancelled"):
            return StepResult(
                success=False,
                safe_output={"generation_id": outcome["generation_id"]},
                error_code="GENERATION_SMOKE_CANCELLED",
                safe_error_detail="The test generation was stopped because this setup was cancelled.",
            )

        if outcome["state"] != "completed" or outcome["output_count"] < 1:
            raw = outcome.get("error")
            if outcome.get("timed_out"):
                reason = f"it took longer than {_span(outcome['timeout_seconds'])}"
            elif raw:
                reason = _plain_reason(raw, outcome.get("error_code"), outcome.get("message"))
            else:
                reason = "no picture came out"
            return StepResult.fail(
                "GENERATION_SMOKE_FAILED",
                _did_not_finish(reason),
                suggested_repair=outcome.get("hint")
                or (
                    "Check that a backend for this preset's engine (a GPU worker, or a configured "
                    "server) is running, then make a picture in Generate to try again."
                ),
                technical_detail=raw
                or f"The generation ended as '{outcome['state']}' with no output.",
            )

        filename, file_path = self._first_output_file(outcome["generation_id"])
        return StepResult.ok(
            {
                "generation_id": outcome["generation_id"],
                "output_count": outcome["output_count"],
                "preset_id": preset_id,
                "mode": mode,
                "filename": filename,
                "file_path": file_path,
            }
        )

    def _first_output_file(self, generation_id: Optional[str]):
        """The saved output's filename/path (see `src.features.generation.
        file_repository.FileRepository`), so the UI can show the first image
        without a second round trip - `None`/`None` if lookup fails (the
        generation itself already succeeded; this is best-effort)."""
        if generation_id is None:
            return None, None
        try:
            files = self.file_repository.get_generation_files(generation_id)
        except Exception:
            return None, None
        if not files:
            return None, None
        first = files[0]
        file_path = getattr(first, "file_path", None)
        filename = file_path.rsplit("/", 1)[-1] if file_path else None
        return filename, file_path

    async def _run(
        self,
        *,
        preset_id: str,
        mode: str,
        form_data: Dict[str, Any],
        user_id: Optional[str],
        prompt: str,
        negative_prompt: str,
        report_progress=None,
        is_cancelled=None,
        timeout_seconds: int = DEFAULT_SMOKE_TIMEOUT_SECONDS,
    ) -> Dict[str, Any]:
        from src.features.generation.dto import GenerationRequest, PromptPair
        from src.pipelines.outputs import (
            AudioGenerationOutput,
            ErrorGenerationOutput,
            GalleryGenerationOutput,
            ImageGenerationOutput,
            MeshGenerationOutput,
            ProgressGenerationOutput,
            VectorGenerationOutput,
            VideoGenerationOutput,
        )
        final_media = (
            ImageGenerationOutput, VideoGenerationOutput, AudioGenerationOutput, MeshGenerationOutput,
            VectorGenerationOutput,
        )

        output_count = 0
        error_box: Dict[str, Any] = {}
        done_event = asyncio.Event()
        last_progress_at = {"t": 0.0}

        async def _collect(generation_id: str, output) -> None:
            nonlocal output_count
            # The orchestrator AWAITS this callback (see
            # `preset_suite.runner.HeadlessGenerationClient._collect`, the
            # pattern this mirrors) - it must be a coroutine. The final
            # `(generation_id, None)` call is the authoritative completion
            # signal, fired for both success and failure.
            if output is None:
                done_event.set()
                return
            if isinstance(output, final_media) and not getattr(output, "temporary", False):
                output_count += 1
            elif isinstance(output, GalleryGenerationOutput):
                output_count += len(output.images)
                output_count += sum(
                    1 for item in (*output.videos, *output.audios, *output.vectors)
                    if not getattr(item, "temporary", False)
                )
            elif isinstance(output, ErrorGenerationOutput):
                error_box["error"] = " ".join(
                    part for part in (output.error, output.detail) if part
                ) or output.message or "generation error"
                error_box["hint"] = (output.hints or [None])[0]
                error_box["code"] = output.error_code
                error_box["message"] = output.message
            elif isinstance(output, ProgressGenerationOutput) and report_progress is not None:
                # Sampling steps as the step's own progress ("3 of 8 steps"),
                # throttled to about once a second; the first and last tick
                # always get through so the row never shows a stale count.
                progress = output.progress
                if progress is not None and progress.max:
                    now = time.monotonic()
                    is_edge = progress.current <= 1 or progress.current >= progress.max
                    if is_edge or now - last_progress_at["t"] >= 1.0:
                        last_progress_at["t"] = now
                        report_progress(
                            progress_current=progress.current,
                            progress_total=progress.max,
                            progress_unit="steps",
                        )

        prompts = None
        if prompt or negative_prompt:
            prompts = [PromptPair(positive=prompt or "", negative=negative_prompt or "")]

        request = GenerationRequest(preset_id=preset_id, mode=mode, form_data=form_data, prompts=prompts)
        result = await self.orchestrator.start_generation(
            request, user_id or "setup", _collect, acts_as_admin=True
        )
        generation_id = result.get("generation_id")

        try:
            run_cancelled = await asyncio.wait_for(
                self._wait_for_completion(done_event, generation_id, is_cancelled), timeout=timeout_seconds
            )
        except asyncio.TimeoutError:
            await self._abandon(generation_id)
            return {
                "generation_id": generation_id,
                "state": "failed",
                "output_count": output_count,
                "error": f"timed out waiting for completion after {timeout_seconds}s",
                "timed_out": True,
                "timeout_seconds": timeout_seconds,
            }

        if run_cancelled:
            logger.info(f"generation.smoke: the setup run was cancelled, cancelling generation {generation_id}")
            await self._abandon(generation_id)
            return {
                "generation_id": generation_id,
                "state": "cancelled",
                "output_count": output_count,
                "error": None,
                "run_cancelled": True,
            }

        status = await self._status_dict(generation_id)
        state = status.get("status")
        error = error_box.get("error")
        if not error and state == "failed":
            error = self._stored_failure_detail(generation_id) or status.get("error") or status.get("message")
        return {
            "generation_id": generation_id,
            "state": state,
            "output_count": output_count,
            "error": error,
            "hint": error_box.get("hint"),
            "error_code": error_box.get("code"),
            "message": error_box.get("message"),
        }

    async def _abandon(self, generation_id: Optional[str]) -> None:
        if generation_id is None:
            return
        try:
            await self.orchestrator.cancel_generation(generation_id)
        except Exception as exc:
            logger.warning(f"generation.smoke: cancelling generation {generation_id} failed: {exc}")

    async def _wait_for_completion(
        self, done_event: asyncio.Event, generation_id: Optional[str], is_cancelled=None
    ) -> bool:
        while True:
            if done_event.is_set():
                return False
            if await self._terminal_state(generation_id) in _TERMINAL_STATES:
                return False
            if is_cancelled is not None and is_cancelled():
                return True
            try:
                await asyncio.wait_for(done_event.wait(), timeout=0.5)
                return False
            except asyncio.TimeoutError:
                continue

    async def _status_dict(self, generation_id: Optional[str]) -> Dict[str, Any]:
        if generation_id is None:
            return {}
        status = await self.orchestrator.get_generation_status(generation_id)
        if status is None:
            return {}
        if isinstance(status, dict):
            return status
        if hasattr(status, "model_dump"):
            return status.model_dump()
        state = getattr(status, "state", None)
        return {
            "status": getattr(state, "value", None),
            "error": getattr(status, "error", None),
            "message": getattr(status, "message", None),
        }

    @staticmethod
    def _stored_failure_detail(generation_id: Optional[str]) -> Optional[str]:
        if generation_id is None:
            return None
        from src.features.generation.repository import generation_repo

        try:
            generation = generation_repo.get_by_id(generation_id)
        except Exception:
            return None
        return getattr(generation, "error_detail", None) if generation is not None else None

    async def _terminal_state(self, generation_id: Optional[str]) -> Optional[str]:
        return (await self._status_dict(generation_id)).get("status")
