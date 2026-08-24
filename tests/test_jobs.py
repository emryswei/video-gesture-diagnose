import asyncio
import time
from pathlib import Path

from video_analysis.analyzer import finalize_result
from video_analysis.jobs import AnalysisInProgress, JobManager
from video_analysis.models import JobStatus, ModelAnalysis, ModelStepResult, StepStatus
from video_analysis.sop import load_sop


class SlowFakeAnalyzer:
    def __init__(self):
        self.model_name = None
        self.calls = 0

    def analyze(self, _video_path: Path, sop, progress_callback=None, model_name=None):
        self.calls += 1
        self.model_name = model_name
        if progress_callback:
            progress_callback(10, "preparing_video", "Preparing video.", False)
            progress_callback(25, "model_analysis", "Analyzing.", True)
        time.sleep(0.08)
        if progress_callback:
            progress_callback(95, "preparing_report", "Preparing report.", False)
        model = ModelAnalysis(
            procedure_start_sec=1,
            procedure_end_sec=25,
            summary=f"Analysis call {self.calls}.",
            steps=[
                ModelStepResult(
                    step_id=step.id,
                    status=StepStatus.PASSED,
                    confidence=0.9,
                    start_sec=1,
                    end_sec=24,
                    observation="Visible.",
                )
                for step in sop.steps
            ],
        )
        return finalize_result(model, sop, source_duration=28)


def test_only_one_job_can_be_active_and_temp_file_is_deleted(tmp_path):
    async def scenario():
        sop = load_sop()
        analyzer = SlowFakeAnalyzer()
        manager = JobManager(analyzer, result_cache_dir=tmp_path / "cache")
        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"temporary")
        second_video = tmp_path / "second.mp4"
        second_video.write_bytes(b"temporary")

        first = await manager.submit(first_video, sop, "qwen3-vl:2b-instruct")
        assert first.status == JobStatus.QUEUED
        assert first.progress_percent == 5
        assert first.model_name == "qwen3-vl:2b-instruct"

        try:
            await manager.submit(second_video, sop, "qwen3-vl:4b-instruct")
            raise AssertionError("The second active job should have been rejected")
        except AnalysisInProgress:
            pass

        for _ in range(50):
            current = await manager.get(first.analysis_id)
            if current and current.status == JobStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.01)

        current = await manager.get(first.analysis_id)
        assert current is not None
        assert current.status == JobStatus.SUCCEEDED
        assert current.progress_percent == 100
        assert current.progress_stage.value == "complete"
        assert current.progress_is_estimated is False
        assert current.model_name == "qwen3-vl:2b-instruct"
        assert analyzer.model_name == "qwen3-vl:2b-instruct"
        assert current.expires_at is not None
        assert not first_video.exists()
        second_video.unlink()

    asyncio.run(scenario())


def test_identical_video_uses_cached_result(tmp_path):
    async def scenario():
        sop = load_sop()
        analyzer = SlowFakeAnalyzer()
        manager = JobManager(analyzer, result_cache_dir=tmp_path / "cache")

        async def submit_and_wait(path: Path):
            job = await manager.submit(path, sop, "qwen3-vl:2b-instruct")
            for _ in range(50):
                current = await manager.get(job.analysis_id)
                if current and current.status == JobStatus.SUCCEEDED:
                    return current
                await asyncio.sleep(0.01)
            raise AssertionError("Analysis did not complete")

        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"same video content")
        first = await submit_and_wait(first_video)

        second_video = tmp_path / "second.mp4"
        second_video.write_bytes(b"same video content")
        second = await submit_and_wait(second_video)

        assert first.cache_hit is False
        assert second.cache_hit is True
        assert second.progress_message == "Analysis loaded from cache."
        assert analyzer.calls == 1
        assert not second_video.exists()

    asyncio.run(scenario())


def test_cached_result_survives_job_manager_restart(tmp_path):
    async def scenario():
        sop = load_sop()
        cache_dir = tmp_path / "cache"
        first_analyzer = SlowFakeAnalyzer()
        first_manager = JobManager(first_analyzer, result_cache_dir=cache_dir)

        async def submit_and_wait(manager: JobManager, path: Path):
            job = await manager.submit(path, sop, "qwen3-vl:2b-instruct")
            for _ in range(50):
                current = await manager.get(job.analysis_id)
                if current and current.status == JobStatus.SUCCEEDED:
                    return current
                await asyncio.sleep(0.01)
            raise AssertionError("Analysis did not complete")

        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"persistent video content")
        first = await submit_and_wait(first_manager, first_video)

        second_analyzer = SlowFakeAnalyzer()
        restarted_manager = JobManager(second_analyzer, result_cache_dir=cache_dir)
        second_video = tmp_path / "second.mp4"
        second_video.write_bytes(b"persistent video content")
        second = await submit_and_wait(restarted_manager, second_video)

        assert first.cache_hit is False
        assert second.cache_hit is True
        assert second_analyzer.calls == 0
        assert len(list(cache_dir.glob("*.json"))) == 1

    asyncio.run(scenario())


def test_cancel_destroys_active_job_and_allows_next_submission(tmp_path):
    async def scenario():
        sop = load_sop()
        analyzer = SlowFakeAnalyzer()
        manager = JobManager(analyzer, result_cache_dir=tmp_path / "cache")
        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"cancel this analysis")

        first = await manager.submit(first_video, sop, "qwen3-vl:2b-instruct")
        assert await manager.cancel(first.analysis_id) is True
        assert await manager.get(first.analysis_id) is None
        assert await manager.has_active_job() is False
        assert await manager.cancel(first.analysis_id) is False

        second_video = tmp_path / "second.mp4"
        second_video.write_bytes(b"run this analysis")
        second = await manager.submit(second_video, sop, "qwen3-vl:2b-instruct")
        assert second.status == JobStatus.QUEUED

        for _ in range(50):
            current = await manager.get(second.analysis_id)
            if current and current.status == JobStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.01)

        current = await manager.get(second.analysis_id)
        assert current is not None
        assert current.status == JobStatus.SUCCEEDED
        for _ in range(50):
            if not first_video.exists():
                break
            await asyncio.sleep(0.01)
        assert not first_video.exists()

    asyncio.run(scenario())


def test_forced_reanalysis_bypasses_and_replaces_cached_result(tmp_path):
    async def scenario():
        sop = load_sop()
        analyzer = SlowFakeAnalyzer()
        manager = JobManager(analyzer, result_cache_dir=tmp_path / "cache")

        async def submit_and_wait(path: Path, *, force_reanalyze: bool = False):
            job = await manager.submit(
                path,
                sop,
                "qwen3-vl:2b-instruct",
                force_reanalyze=force_reanalyze,
            )
            for _ in range(50):
                current = await manager.get(job.analysis_id)
                if current and current.status == JobStatus.SUCCEEDED:
                    return current
                await asyncio.sleep(0.01)
            raise AssertionError("Analysis did not complete")

        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"force refresh video")
        first = await submit_and_wait(first_video)
        assert first.result is not None
        assert first.result.summary == "Analysis call 1."

        forced_video = tmp_path / "forced.mp4"
        forced_video.write_bytes(b"force refresh video")
        forced = await submit_and_wait(forced_video, force_reanalyze=True)
        assert forced.cache_hit is False
        assert forced.result is not None
        assert forced.result.summary == "Analysis call 2."
        assert analyzer.calls == 2

        cached_video = tmp_path / "cached.mp4"
        cached_video.write_bytes(b"force refresh video")
        cached = await submit_and_wait(cached_video)
        assert cached.cache_hit is True
        assert cached.result is not None
        assert cached.result.summary == "Analysis call 2."
        assert analyzer.calls == 2

    asyncio.run(scenario())


def test_pipeline_version_invalidates_persistent_results(tmp_path, monkeypatch):
    async def scenario():
        sop = load_sop()
        cache_dir = tmp_path / "cache"

        async def submit_and_wait(manager: JobManager, path: Path):
            job = await manager.submit(path, sop, "qwen3-vl:2b-instruct")
            for _ in range(50):
                current = await manager.get(job.analysis_id)
                if current and current.status == JobStatus.SUCCEEDED:
                    return current
                await asyncio.sleep(0.01)
            raise AssertionError("Analysis did not complete")

        monkeypatch.setenv("ANALYSIS_PIPELINE_VERSION", "before-trajectories")
        first_analyzer = SlowFakeAnalyzer()
        first_manager = JobManager(first_analyzer, result_cache_dir=cache_dir)
        first_video = tmp_path / "first.mp4"
        first_video.write_bytes(b"versioned video")
        await submit_and_wait(first_manager, first_video)

        monkeypatch.setenv("ANALYSIS_PIPELINE_VERSION", "trajectory-v1")
        second_analyzer = SlowFakeAnalyzer()
        second_manager = JobManager(second_analyzer, result_cache_dir=cache_dir)
        second_video = tmp_path / "second.mp4"
        second_video.write_bytes(b"versioned video")
        second = await submit_and_wait(second_manager, second_video)

        assert second.cache_hit is False
        assert second_analyzer.calls == 1
        assert len(list(cache_dir.glob("*.json"))) == 2

    asyncio.run(scenario())
