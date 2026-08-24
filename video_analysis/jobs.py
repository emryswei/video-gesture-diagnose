from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from .models import (
    AnalysisJob,
    AnalysisResult,
    JobStatus,
    ProgressStage,
    SOPDefinition,
)
from .video import VideoValidationError
from .vlm import ModelServiceError


class Analyzer(Protocol):
    def analyze(
        self,
        video_path: Path,
        sop: SOPDefinition,
        progress_callback=None,
        model_name: str | None = None,
    ) -> AnalysisResult: ...


class AnalysisInProgress(RuntimeError):
    pass


class AnalysisCancelled(RuntimeError):
    pass


class JobManager:
    def __init__(
        self,
        analyzer: Analyzer,
        retention_minutes: int = 30,
        model_estimated_seconds: float | None = None,
        result_cache_dir: Path | None = None,
    ) -> None:
        self._analyzer = analyzer
        self._retention = timedelta(minutes=retention_minutes)
        self._jobs: dict[str, AnalysisJob] = {}
        self._result_cache: dict[str, AnalysisResult] = {}
        configured_cache_dir = os.getenv("RESULT_CACHE_DIR")
        self._result_cache_dir = result_cache_dir or (
            Path(configured_cache_dir)
            if configured_cache_dir
            else Path(__file__).resolve().parents[1] / ".cache" / "analysis-results"
        )
        self._result_cache_dir.mkdir(parents=True, exist_ok=True)
        self._active_id: str | None = None
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()
        self._job_tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        configured_estimate = model_estimated_seconds or float(
            os.getenv("MODEL_ESTIMATED_SECONDS", "300")
        )
        self._model_estimated_seconds = max(configured_estimate, 1)

    async def has_active_job(self) -> bool:
        async with self._lock:
            return self._active_job_exists()

    async def submit(
        self,
        video_path: Path,
        sop: SOPDefinition,
        model_name: str | None = None,
        *,
        force_reanalyze: bool = False,
    ) -> AnalysisJob:
        selected_model = model_name or os.getenv("MODEL_NAME", "qwen3-vl:4b-instruct")
        async with self._lock:
            self._purge_expired()
            if self._active_job_exists():
                raise AnalysisInProgress
            analysis_id = uuid4().hex
            job = AnalysisJob(
                analysis_id=analysis_id,
                model_name=selected_model,
                status=JobStatus.QUEUED,
                created_at=datetime.now(timezone.utc),
                progress_percent=5,
                progress_stage=ProgressStage.UPLOADED,
                progress_message="Video uploaded; waiting to start analysis.",
            )
            self._jobs[analysis_id] = job
            self._active_id = analysis_id
            cancel_event = threading.Event()
            self._cancel_events[analysis_id] = cancel_event
            task = asyncio.create_task(
                self._run(
                    analysis_id,
                    job,
                    video_path,
                    sop,
                    selected_model,
                    cancel_event,
                    force_reanalyze=force_reanalyze,
                )
            )
            self._tasks.add(task)
            self._job_tasks[analysis_id] = task
            task.add_done_callback(self._tasks.discard)
            return job.model_copy(deep=True)

    async def get(self, analysis_id: str) -> AnalysisJob | None:
        async with self._lock:
            self._purge_expired()
            job = self._jobs.get(analysis_id)
            return job.model_copy(deep=True) if job else None

    async def cancel(self, analysis_id: str) -> bool:
        """Forget a job immediately and stop its worker at the next safe checkpoint."""
        async with self._lock:
            job = self._jobs.get(analysis_id)
            cancel_event = self._cancel_events.get(analysis_id)
            if job is None or cancel_event is None:
                return False
            if job.status not in {JobStatus.QUEUED, JobStatus.ANALYZING}:
                return False
            cancel_event.set()
            self._jobs.pop(analysis_id, None)
            if self._active_id == analysis_id:
                self._active_id = None
            return True

    def _active_job_exists(self) -> bool:
        if self._active_id is None:
            return False
        job = self._jobs.get(self._active_id)
        return job is not None and job.status in {JobStatus.QUEUED, JobStatus.ANALYZING}

    def _purge_expired(self) -> None:
        now = datetime.now(timezone.utc)
        expired = [
            job_id
            for job_id, job in self._jobs.items()
            if job.expires_at is not None and job.expires_at <= now
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)
    @staticmethod
    def _cache_key(video_path: Path, sop: SOPDefinition, model_name: str) -> str:
        digest = hashlib.sha256()
        with video_path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        digest.update(sop.model_dump_json().encode("utf-8"))
        digest.update(model_name.encode("utf-8"))
        digest.update(
            os.getenv("ANALYSIS_PIPELINE_VERSION", "confusable-recheck-v2").encode(
                "utf-8"
            )
        )
        return digest.hexdigest()

    def _get_cached_result(self, cache_key: str) -> AnalysisResult | None:
        cached = self._result_cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(deep=True)

        cache_path = self._result_cache_dir / f"{cache_key}.json"
        try:
            result = AnalysisResult.model_validate_json(cache_path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        self._result_cache[cache_key] = result
        return result.model_copy(deep=True)

    def _store_cached_result(self, cache_key: str, result: AnalysisResult) -> None:
        cached_result = result.model_copy(deep=True)
        self._result_cache[cache_key] = cached_result
        cache_path = self._result_cache_dir / f"{cache_key}.json"
        temp_path = cache_path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp_path.write_text(cached_result.model_dump_json(), encoding="utf-8")
            temp_path.replace(cache_path)
        finally:
            temp_path.unlink(missing_ok=True)

    async def _run(
        self,
        analysis_id: str,
        job: AnalysisJob,
        video_path: Path,
        sop: SOPDefinition,
        model_name: str,
        cancel_event: threading.Event,
        *,
        force_reanalyze: bool,
    ) -> None:
        job.status = JobStatus.ANALYZING
        loop = asyncio.get_running_loop()

        def report_progress(
            percent: int,
            stage: str,
            message: str,
            is_estimated: bool,
        ) -> None:
            if cancel_event.is_set():
                raise AnalysisCancelled
            loop.call_soon_threadsafe(
                self._apply_progress,
                analysis_id,
                percent,
                stage,
                message,
                is_estimated,
            )

        estimate_task: asyncio.Task[None] | None = None
        terminal_status = JobStatus.FAILED
        try:
            cache_key = await asyncio.to_thread(
                self._cache_key,
                video_path,
                sop,
                model_name,
            )
            if cancel_event.is_set():
                raise AnalysisCancelled
            cached_result = None if force_reanalyze else self._get_cached_result(cache_key)
            if cached_result is not None:
                job.cache_hit = True
                job.result = cached_result
                self._apply_progress(
                    analysis_id,
                    100,
                    ProgressStage.COMPLETE,
                    "Analysis loaded from cache.",
                    False,
                )
            else:
                analysis_task = asyncio.create_task(
                    asyncio.to_thread(
                        self._analyzer.analyze,
                        video_path,
                        sop,
                        progress_callback=report_progress,
                        model_name=model_name,
                    )
                )
                estimate_task = asyncio.create_task(
                    self._advance_estimated_progress(analysis_id, analysis_task)
                )
                job.result = await analysis_task
                if cancel_event.is_set():
                    raise AnalysisCancelled
                self._store_cached_result(cache_key, job.result)
                self._apply_progress(
                    analysis_id,
                    100,
                    ProgressStage.COMPLETE,
                    "Analysis complete.",
                    False,
                )
            terminal_status = JobStatus.SUCCEEDED
        except AnalysisCancelled:
            pass
        except (VideoValidationError, ModelServiceError) as exc:
            job.error = str(exc)
            self._mark_failed(job)
        except Exception:
            job.error = "Analysis failed. Please verify the video and model service, then try again."
            self._mark_failed(job)
        finally:
            if estimate_task is not None:
                estimate_task.cancel()
                with suppress(asyncio.CancelledError):
                    await estimate_task
            video_path.unlink(missing_ok=True)
            job.expires_at = datetime.now(timezone.utc) + self._retention
            job.status = terminal_status
            async with self._lock:
                if self._active_id == analysis_id:
                    self._active_id = None
                self._cancel_events.pop(analysis_id, None)
                self._job_tasks.pop(analysis_id, None)

    def _apply_progress(
        self,
        analysis_id: str,
        percent: int,
        stage: str | ProgressStage,
        message: str,
        is_estimated: bool,
    ) -> None:
        job = self._jobs.get(analysis_id)
        if job is None or job.status in {JobStatus.SUCCEEDED, JobStatus.FAILED}:
            return
        job.progress_percent = max(job.progress_percent, min(percent, 100))
        job.progress_stage = ProgressStage(stage)
        job.progress_message = message
        job.progress_is_estimated = is_estimated

    async def _advance_estimated_progress(
        self,
        analysis_id: str,
        analysis_task: asyncio.Task[AnalysisResult],
    ) -> None:
        model_started_at: float | None = None
        while not analysis_task.done():
            job = self._jobs.get(analysis_id)
            if job is None:
                return
            if job.progress_stage == ProgressStage.MODEL_ANALYSIS:
                if model_started_at is None:
                    model_started_at = time.monotonic()
                elapsed = time.monotonic() - model_started_at
                estimated = 25 + int(65 * elapsed / self._model_estimated_seconds)
                self._apply_progress(
                    analysis_id,
                    min(estimated, 90),
                    ProgressStage.MODEL_ANALYSIS,
                    "AI is checking the procedure steps.",
                    True,
                )
            await asyncio.sleep(1)

    @staticmethod
    def _mark_failed(job: AnalysisJob) -> None:
        job.progress_stage = ProgressStage.FAILED
        job.progress_message = "Analysis failed."
        job.progress_is_estimated = False
