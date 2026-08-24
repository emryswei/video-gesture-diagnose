from pathlib import Path

import video_analysis.analyzer as analyzer_module
from video_analysis.analyzer import (
    VideoAnalyzer,
    apply_landmark_guard,
    apply_trajectory_guard,
    backs_candidate_pairs,
    finalize_result,
    merge_segment_analyses,
    merge_segment_classifications,
    open_hand_candidate_windows,
    palm_candidate_windows,
    refine_timeline_ranges,
    serialize_landmark_frames,
    split_frame_segments,
)
from video_analysis.mediapipe_hands import HandFrameEvidence, TrackedHandEvidence
from video_analysis.models import (
    ModelAnalysis,
    ModelSegmentAnalysis,
    ModelStepResult,
    StepStatus,
)
from video_analysis.sop import load_sop
from video_analysis.trajectory import TrajectoryEvidence
from video_analysis.video import SampledFrame, SampledVideo, VisualBoundary


def model_result(status: StepStatus = StepStatus.PASSED) -> ModelAnalysis:
    sop = load_sop()
    return ModelAnalysis(
        procedure_start_sec=2,
        procedure_end_sec=26,
        summary="The required actions are visible.",
        steps=[
            ModelStepResult(
                step_id=step.id,
                status=status,
                confidence=0.9,
                start_sec=2 + index * 3,
                end_sec=4 + index * 3,
                observation="The action is visible.",
            )
            for index, step in enumerate(sop.steps)
        ],
    )


def test_landmark_evidence_is_serialized_for_the_result_api():
    points = tuple((index / 20, index / 40, 0.0) for index in range(21))
    evidence = [
        HandFrameEvidence(
            timestamp_sec=2.5,
            detected_hands=1,
            hands=(
                TrackedHandEvidence(
                    side="Right",
                    confidence=0.91,
                    points=points,
                    bbox=(0.1, 0.2, 0.8, 0.9),
                ),
            ),
        )
    ]

    frames = serialize_landmark_frames(evidence)

    assert len(frames) == 1
    assert frames[0].timestamp_sec == 2.5
    assert frames[0].hands[0].side == "Right"
    assert len(frames[0].hands[0].points) == 21
    assert frames[0].hands[0].bbox == (0.1, 0.2, 0.8, 0.9)


def test_trajectory_guard_rejects_a_clear_but_static_rubbing_window():
    classification = ModelSegmentAnalysis(
        step_id="thumbs",
        status=StepStatus.PASSED,
        confidence=0.9,
        start_sec=20,
        end_sec=22,
        observation="A clasped thumb is visible.",
    )
    trajectory = TrajectoryEvidence(
        start_sec=20,
        end_sec=22,
        sample_count=24,
        hand_visibility_ratio=1,
        two_hand_visibility_ratio=0.9,
        motion_pattern="mostly_static",
        estimated_repetitions=0,
        normalized_speed=0.01,
        rotation_cycles=0,
        mean_hand_distance=0.4,
    )

    result = apply_trajectory_guard(classification, trajectory, load_sop())

    assert result.step_id is None
    assert result.status == StepStatus.UNCERTAIN
    assert result.start_sec is None


def test_trajectory_guard_keeps_motion_and_adds_explainable_evidence():
    classification = ModelSegmentAnalysis(
        step_id="palm_to_palm",
        status=StepStatus.PASSED,
        confidence=0.9,
        start_sec=10,
        end_sec=12,
        observation="Facing palms are visible.",
    )
    trajectory = TrajectoryEvidence(
        start_sec=10,
        end_sec=12,
        sample_count=24,
        hand_visibility_ratio=1,
        two_hand_visibility_ratio=0.8,
        motion_pattern="back_and_forth",
        estimated_repetitions=3,
        normalized_speed=1.2,
        rotation_cycles=0.1,
        mean_hand_distance=0.5,
    )

    result = apply_trajectory_guard(classification, trajectory, load_sop())

    assert result.status == StepStatus.PASSED
    assert "approximately 3 repeated cycle(s)" in result.observation


def test_all_steps_and_duration_must_pass():
    sop = load_sop()

    result = finalize_result(model_result(), sop, source_duration=30)

    assert result.overall_status == StepStatus.PASSED
    assert result.duration_compliant is True
    assert len(result.steps) == len(sop.steps)
    assert [step.step_order for step in result.steps] == list(
        range(1, len(sop.steps) + 1)
    )
    assert result.warnings == []
    assert "score" not in result.model_dump()


def test_missing_model_step_becomes_uncertain():
    sop = load_sop()
    incomplete = model_result().model_copy(
        update={"steps": model_result().steps[:-1]}
    )

    result = finalize_result(incomplete, sop, source_duration=30)

    assert result.overall_status == StepStatus.UNCERTAIN
    assert result.steps[-1].status == StepStatus.UNCERTAIN
    assert result.steps[-1].start_sec is None


def test_definite_failure_wins_over_uncertainty():
    sop = load_sop()
    output = model_result()
    output.steps[0].status = StepStatus.FAILED
    output.steps[1].status = StepStatus.UNCERTAIN

    result = finalize_result(output, sop, source_duration=30)

    assert result.overall_status == StepStatus.FAILED


def test_out_of_range_duration_fails():
    sop = load_sop()
    output = model_result().model_copy(
        update={"procedure_start_sec": 2, "procedure_end_sec": 15}
    )

    result = finalize_result(output, sop, source_duration=30)

    assert result.duration_compliant is False
    assert result.overall_status == StepStatus.FAILED


def test_hk_chp_duration_over_thirty_seconds_is_allowed():
    sop = load_sop()
    output = model_result().model_copy(
        update={"procedure_start_sec": 2, "procedure_end_sec": 40}
    )

    result = finalize_result(output, sop, source_duration=45)

    assert result.duration_compliant is True
    assert result.overall_status == StepStatus.PASSED


def test_passed_step_without_complete_timestamps_becomes_uncertain():
    sop = load_sop()
    output = model_result()
    output.steps[0].end_sec = None

    result = finalize_result(output, sop, source_duration=30)

    assert result.steps[0].status == StepStatus.UNCERTAIN
    assert result.steps[0].start_sec is None
    assert result.steps[0].end_sec is None
    assert result.overall_status == StepStatus.UNCERTAIN


def test_segment_results_merge_visible_evidence_across_the_video():
    sop = load_sop()
    first = ModelAnalysis(
        procedure_start_sec=5,
        procedure_end_sec=12,
        summary="First segment.",
        steps=[
            ModelStepResult(
                step_id=step.id,
                status=StepStatus.PASSED if step.order <= 2 else StepStatus.UNCERTAIN,
                confidence=0.9 if step.order <= 2 else 0.2,
                start_sec=5 if step.order <= 2 else None,
                end_sec=8 if step.order <= 2 else None,
                observation="Visible early." if step.order <= 2 else "Not visible here.",
            )
            for step in sop.steps
        ],
    )
    second = ModelAnalysis(
        procedure_start_sec=28,
        procedure_end_sec=39,
        summary="Second segment.",
        steps=[
            ModelStepResult(
                step_id=step.id,
                status=StepStatus.PASSED if step.order >= 6 else StepStatus.UNCERTAIN,
                confidence=0.92 if step.order >= 6 else 0.3,
                start_sec=31 if step.order >= 6 else None,
                end_sec=36 if step.order >= 6 else None,
                observation="Visible late." if step.order >= 6 else "Not visible here.",
            )
            for step in sop.steps
        ],
    )

    merged = merge_segment_analyses([first, second], sop)

    assert merged.procedure_start_sec == 5
    assert merged.procedure_end_sec == 39
    assert [step.status for step in merged.steps[:2]] == [StepStatus.PASSED] * 2
    assert [step.status for step in merged.steps[-2:]] == [StepStatus.PASSED] * 2
    assert merged.steps[3].status == StepStatus.UNCERTAIN


def test_overlapping_segments_preserve_the_end_of_the_video():
    frames = [
        SampledFrame(timestamp_sec=float(index), jpeg_bytes=b"jpeg")
        for index in range(16)
    ]

    segments = split_frame_segments(frames, target_size=3, overlap=1)

    assert [len(segment) for segment in segments] == [3] * 8
    assert [segment[0].timestamp_sec for segment in segments] == [
        0,
        2,
        4,
        6,
        8,
        10,
        12,
        13,
    ]
    assert segments[-1][-1].timestamp_sec == 15


def test_segment_classifications_are_aggregated_by_step_and_time():
    sop = load_sop()
    first_step = sop.steps[0].id
    last_step = sop.steps[-1].id
    results = [
        ModelSegmentAnalysis(
            step_id=first_step,
            status=StepStatus.PASSED,
            confidence=0.8,
            start_sec=5,
            end_sec=8,
            observation="First action visible.",
        ),
        ModelSegmentAnalysis(
            step_id=first_step,
            status=StepStatus.PASSED,
            confidence=0.9,
            start_sec=7,
            end_sec=10,
            observation="First action continues.",
        ),
        ModelSegmentAnalysis(
            step_id=None,
            status=StepStatus.UNCERTAIN,
            confidence=0.9,
            observation="Title card.",
        ),
        ModelSegmentAnalysis(
            step_id=last_step,
            status=StepStatus.PASSED,
            confidence=0.92,
            start_sec=31,
            end_sec=35,
            observation="Last action visible.",
        ),
    ]

    merged = merge_segment_classifications(results, sop)

    assert merged.procedure_start_sec == 5
    assert merged.procedure_end_sec == 35
    assert merged.steps[0].status == StepStatus.PASSED
    assert merged.steps[0].start_sec == 5
    assert merged.steps[0].end_sec == 10
    assert merged.steps[-1].status == StepStatus.PASSED
    assert merged.steps[3].status == StepStatus.UNCERTAIN


def test_merge_trims_thumb_start_after_confirmed_backs_of_fingers():
    sop = load_sop()
    results = [
        ModelSegmentAnalysis(
            step_id="backs_of_fingers",
            status=StepStatus.PASSED,
            confidence=0.95,
            start_sec=25.492,
            end_sec=27.037,
            observation="Bent knuckles rub the opposite palm.",
        ),
        ModelSegmentAnalysis(
            step_id="thumbs",
            status=StepStatus.PASSED,
            confidence=0.95,
            start_sec=25.492,
            end_sec=31.672,
            observation="The thumb is clasped and rotated.",
        ),
        ModelSegmentAnalysis(
            step_id="thumbs",
            status=StepStatus.PASSED,
            confidence=0.95,
            start_sec=30.127,
            end_sec=34.762,
            observation="Thumb rubbing continues.",
        ),
    ]

    merged = merge_segment_classifications(results, sop)
    by_id = {step.step_id: step for step in merged.steps}

    assert by_id["backs_of_fingers"].end_sec == 27.037
    assert by_id["thumbs"].start_sec == 27.037


def test_landmark_guard_rejects_unconfirmed_backs_of_fingers():
    classification = ModelSegmentAnalysis(
        step_id="backs_of_fingers",
        status=StepStatus.PASSED,
        confidence=0.95,
        start_sec=22,
        end_sec=25,
        observation="Model chose bent fingers.",
    )
    evidence = [
        HandFrameEvidence(22, 1, 0.85, 0.62, 0.9),
        HandFrameEvidence(24, 1, 0.82, 0.58, 0.9),
        HandFrameEvidence(25, 1, 0.64, 0.25, 0.9),
    ]

    guarded = apply_landmark_guard(classification, evidence)

    assert guarded.step_id is None
    assert guarded.status == StepStatus.UNCERTAIN
    assert guarded.start_sec is None


def test_landmark_guard_recovers_interlaced_pair_from_confused_palm_label():
    classification = ModelSegmentAnalysis(
        step_id="palm_to_palm",
        status=StepStatus.PASSED,
        confidence=0.95,
        start_sec=22,
        end_sec=24,
        observation="Model saw facing palms.",
    )
    evidence = [
        HandFrameEvidence(22, 1, 0.85, 0.62, 0.9),
        HandFrameEvidence(24, 1, 0.82, 0.58, 0.9),
    ]

    guarded = apply_landmark_guard(
        classification,
        evidence,
        allow_interlaced_relabel=True,
    )

    assert guarded.step_id == "palms_fingers_interlaced"
    assert guarded.status == StepStatus.PASSED
    assert guarded.confidence == 0.85


def test_landmark_guard_keeps_full_palm_candidate_range():
    classification = ModelSegmentAnalysis(
        step_id="palm_to_palm",
        status=StepStatus.PASSED,
        confidence=0.95,
        start_sec=12.1,
        end_sec=13.6,
        observation="Palms rub together.",
    )
    evidence = [
        HandFrameEvidence(12.1, 1, 0.86, 0.32, 0.9),
        HandFrameEvidence(13.6, 1, 0.88, 0.30, 0.9),
        HandFrameEvidence(14.9, 1, 0.84, 0.34, 0.9),
    ]

    guarded = apply_landmark_guard(
        classification,
        evidence,
        allow_palm_range=True,
    )

    assert guarded.start_sec == 12.1
    assert guarded.end_sec == 14.9


def test_landmark_guard_changes_open_fingers_from_backs_to_dorsum():
    classification = ModelSegmentAnalysis(
        step_id="backs_of_fingers",
        status=StepStatus.PASSED,
        confidence=0.95,
        start_sec=16.2,
        end_sec=20.9,
        observation="Model confused the hand back with folded knuckles.",
    )
    evidence = [
        HandFrameEvidence(16.2, 1, 0.78, 0.62, 0.9),
        HandFrameEvidence(17.8, 1, 0.73, 0.48, 0.9),
        HandFrameEvidence(20.9, 1, 0.77, 0.59, 0.9),
    ]

    guarded = apply_landmark_guard(
        classification,
        evidence,
        allow_dorsum_relabel=True,
    )

    assert guarded.step_id == "palm_over_dorsum"
    assert guarded.start_sec == 16.2
    assert guarded.end_sec == 20.9


def test_landmark_guard_recovers_dorsum_from_a_two_frame_fast_demo_window():
    classification = ModelSegmentAnalysis(
        step_id="backs_of_fingers",
        status=StepStatus.PASSED,
        confidence=0.95,
        start_sec=17.5,
        end_sec=19.5,
        observation="Model confused the hand dorsum with finger backs.",
    )
    evidence = [
        HandFrameEvidence(17.5, 1, 0.78, 0.62, 0.9),
        HandFrameEvidence(19.5, 1, 0.76, 0.55, 0.9),
    ]

    guarded = apply_landmark_guard(
        classification,
        evidence,
        allow_dorsum_relabel=True,
    )

    assert guarded.step_id == "palm_over_dorsum"
    assert guarded.status == StepStatus.PASSED


def test_landmark_guard_changes_confused_interlaced_to_dorsum():
    classification = ModelSegmentAnalysis(
        step_id="palms_fingers_interlaced",
        status=StepStatus.PASSED,
        confidence=0.9,
        start_sec=16.2,
        end_sec=20.9,
        observation="Model confused two similar open-hand actions.",
    )
    evidence = [
        HandFrameEvidence(16.2, 1, 0.78, 0.62, 0.9),
        HandFrameEvidence(17.8, 1, 0.73, 0.48, 0.9),
        HandFrameEvidence(20.9, 1, 0.77, 0.59, 0.9),
    ]

    guarded = apply_landmark_guard(
        classification,
        evidence,
        allow_dorsum_relabel=True,
    )

    assert guarded.step_id == "palm_over_dorsum"
    assert guarded.status == StepStatus.PASSED


def test_backs_candidate_pairs_require_two_consecutive_compact_frames():
    frames = [SampledFrame(index, b"jpeg") for index in range(4)]
    evidence = {
        0: HandFrameEvidence(0, 1, 0.80, 0.60, 0.9),
        1: HandFrameEvidence(1, 1, 0.64, 0.25, 0.9),
        2: HandFrameEvidence(2, 1, 0.55, 0.24, 0.9),
        3: HandFrameEvidence(3, 1, 0.62, 0.45, 0.9),
    }

    pairs = backs_candidate_pairs(frames, evidence)

    assert [[frame.timestamp_sec for frame in pair] for pair in pairs] == [[1, 2]]


def test_open_hand_window_keeps_tracking_across_one_missing_detection():
    frames = [SampledFrame(index, b"jpeg") for index in range(6)]
    evidence = {
        0: HandFrameEvidence(0, 1, 0.60, 0.30, 0.9),
        1: HandFrameEvidence(1, 2, 0.78, 0.62, 0.9),
        2: HandFrameEvidence(2, 1, 0.73, 0.48, 0.9),
        3: HandFrameEvidence(3, 0),
        4: HandFrameEvidence(4, 1, 0.77, 0.59, 0.9),
        5: HandFrameEvidence(5, 1, 0.63, 0.25, 0.9),
    }

    windows = open_hand_candidate_windows(frames, evidence)

    assert [[frame.timestamp_sec for frame in window] for window in windows] == [
        [1, 2, 4]
    ]


def test_palm_candidate_uses_full_continuous_extended_compact_run():
    frames = [SampledFrame(index * 0.25, b"jpeg") for index in range(16)]
    evidence = {
        round(frame.timestamp_sec, 3): HandFrameEvidence(
            frame.timestamp_sec,
            1,
            0.86 if 2 <= index <= 14 else 0.60,
            0.32 if 2 <= index <= 14 else 0.55,
            0.9,
        )
        for index, frame in enumerate(frames)
    }

    windows = palm_candidate_windows(frames, evidence)

    assert len(windows) == 1
    assert [frame.timestamp_sec for frame in windows[0]] == [0.5, 2.0, 3.5]


def test_timeline_ranges_use_visual_changes_between_action_centers():
    analysis = ModelAnalysis(
        procedure_start_sec=10,
        procedure_end_sec=44,
        summary="Detected actions.",
        steps=[
            ModelStepResult(
                step_id="palm_to_palm",
                status=StepStatus.PASSED,
                confidence=0.95,
                start_sec=12.11,
                end_sec=14.857,
                observation="Palms rub together.",
            ),
            ModelStepResult(
                step_id="palm_over_dorsum",
                status=StepStatus.PASSED,
                confidence=0.95,
                start_sec=16.223,
                end_sec=20.857,
                observation="Palm rubs dorsum.",
            ),
            ModelStepResult(
                step_id="palms_fingers_interlaced",
                status=StepStatus.PASSED,
                confidence=0.90,
                start_sec=22.402,
                end_sec=23.947,
                observation="Fingers interlace.",
            ),
        ],
    )
    boundaries = [
        VisualBoundary(15.356, 0.12),
        VisualBoundary(16.105, 0.10),
        VisualBoundary(21.848, 0.11),
        VisualBoundary(22.098, 0.09),
        VisualBoundary(25.344, 0.15),
    ]

    refined = refine_timeline_ranges(analysis, boundaries, source_duration=49.44)
    by_id = {step.step_id: step for step in refined.steps}

    assert by_id["palm_to_palm"].end_sec == 15.356
    assert by_id["palm_over_dorsum"].start_sec == 15.356
    assert by_id["palm_over_dorsum"].end_sec == 21.848
    assert by_id["palms_fingers_interlaced"].start_sec == 21.848


def test_video_analyzer_sends_overlapping_windows_to_segment_classifier(monkeypatch):
    sop = load_sop()
    sampled = SampledVideo(
        duration_sec=24,
        frames=[
            SampledFrame(timestamp_sec=float(index), jpeg_bytes=b"jpeg")
            for index in range(16)
        ],
    )
    monkeypatch.setattr(analyzer_module, "sample_video", lambda *_args, **_kwargs: sampled)
    monkeypatch.setenv("MODEL_FRAMES_PER_SEGMENT", "3")
    monkeypatch.setenv("MODEL_SEGMENT_OVERLAP_FRAMES", "1")

    class RecordingVLM:
        model_name = "qwen3-vl:4b-instruct"

        def __init__(self):
            self.calls = []

        def analyze_segment(self, frames, definition):
            self.calls.append(frames)
            return ModelSegmentAnalysis(
                step_id=None,
                status=StepStatus.UNCERTAIN,
                confidence=0.2,
                observation="Insufficient evidence in this segment.",
            )

    vlm = RecordingVLM()
    analyzer = VideoAnalyzer(vlm=vlm)

    analyzer.analyze(Path("video.mp4"), sop)

    assert [len(call) for call in vlm.calls] == [3] * 8
    assert [call[0].timestamp_sec for call in vlm.calls] == [
        0,
        2,
        4,
        6,
        8,
        10,
        12,
        13,
    ]


def test_video_analyzer_uses_timeline_evidence_for_palm_candidate(monkeypatch):
    sop = load_sop()
    primary = SampledVideo(
        duration_sec=24,
        frames=[SampledFrame(float(index), b"jpeg") for index in range(16)],
    )
    timeline = SampledVideo(
        duration_sec=24,
        frames=[SampledFrame(index * 0.25, b"jpeg") for index in range(16)],
    )

    def fake_sample_video(_path, *, max_frames, **_kwargs):
        return timeline if max_frames == 240 else primary

    monkeypatch.setattr(analyzer_module, "sample_video", fake_sample_video)
    monkeypatch.setattr(analyzer_module, "visual_change_boundaries", lambda _frames: [])
    monkeypatch.setenv("TIMELINE_MAX_FRAMES", "240")
    monkeypatch.setenv("MODEL_TARGETED_RECHECKS", "true")

    class FakeHandAnalyzer:
        def __init__(self):
            self.call_count = 0

        def analyze(self, frames):
            self.call_count += 1
            is_timeline = self.call_count == 1
            return [
                HandFrameEvidence(
                    frame.timestamp_sec,
                    1,
                    0.86 if is_timeline and 2 <= index <= 14 else 0.55,
                    0.32 if is_timeline and 2 <= index <= 14 else 0.60,
                    0.9,
                )
                for index, frame in enumerate(frames)
            ]

    class RecordingVLM:
        model_name = "qwen3-vl:2b-instruct"

        def set_frame_evidence(self, _evidence):
            pass

        def analyze_segment(self, frames, _definition):
            timestamps = [frame.timestamp_sec for frame in frames]
            if timestamps == [0.5, 2.0, 3.5]:
                return ModelSegmentAnalysis(
                    step_id="palm_to_palm",
                    status=StepStatus.PASSED,
                    confidence=0.95,
                    start_sec=0.5,
                    end_sec=2.0,
                    observation="Palms rub together.",
                )
            return ModelSegmentAnalysis(
                step_id=None,
                status=StepStatus.UNCERTAIN,
                confidence=0.2,
                observation="Insufficient evidence in this segment.",
            )

    analyzer = VideoAnalyzer(vlm=RecordingVLM(), hand_analyzer=FakeHandAnalyzer())

    result = analyzer.analyze(Path("video.mp4"), sop)
    palm = next(step for step in result.steps if step.step_id == "palm_to_palm")

    assert palm.status == StepStatus.PASSED
    assert palm.start_sec == 0.5
    assert palm.end_sec == 3.5


def test_fast_demo_mode_uses_twelve_non_overlapping_model_calls(monkeypatch):
    sop = load_sop()
    sampled = SampledVideo(
        duration_sec=48,
        frames=[SampledFrame(float(index * 2), b"jpeg") for index in range(24)],
    )
    monkeypatch.setattr(analyzer_module, "sample_video", lambda *_args, **_kwargs: sampled)
    monkeypatch.setenv("VIDEO_MAX_FRAMES", "24")
    monkeypatch.setenv("VIDEO_MAX_IMAGE_EDGE", "336")
    monkeypatch.setenv("MODEL_FRAMES_PER_SEGMENT", "2")
    monkeypatch.setenv("MODEL_SEGMENT_OVERLAP_FRAMES", "0")

    class RecordingVLM:
        model_name = "qwen3-vl:2b-instruct"

        def __init__(self):
            self.calls = []

        def analyze_segment(self, frames, _definition):
            self.calls.append(frames)
            return ModelSegmentAnalysis(
                step_id=None,
                status=StepStatus.UNCERTAIN,
                confidence=0.2,
                observation="No clear action.",
            )

    vlm = RecordingVLM()
    analyzer = VideoAnalyzer(vlm=vlm)

    analyzer.analyze(Path("video.mp4"), sop)

    assert analyzer.max_frames == 24
    assert analyzer.max_image_edge == 336
    assert analyzer.targeted_rechecks is False
    assert [len(call) for call in vlm.calls] == [2] * 12


def test_fast_demo_uses_timeline_landmarks_to_correct_palm_and_interlaced(monkeypatch):
    sop = load_sop()
    primary = SampledVideo(
        duration_sec=48,
        frames=[
            SampledFrame(12.5, b"jpeg"),
            SampledFrame(15.5, b"jpeg"),
            SampledFrame(21.6, b"jpeg"),
            SampledFrame(23.7, b"jpeg"),
        ],
    )
    timeline = SampledVideo(
        duration_sec=48,
        frames=[
            SampledFrame(12.1, b"jpeg"),
            SampledFrame(13.6, b"jpeg"),
            SampledFrame(14.8, b"jpeg"),
            SampledFrame(21.6, b"jpeg"),
            SampledFrame(21.8, b"jpeg"),
        ],
    )

    def fake_sample_video(_path, *, max_frames, **_kwargs):
        return timeline if max_frames == 720 else primary

    monkeypatch.setattr(analyzer_module, "sample_video", fake_sample_video)
    monkeypatch.setattr(analyzer_module, "visual_change_boundaries", lambda _frames: [])
    monkeypatch.setenv("VIDEO_MAX_FRAMES", "24")
    monkeypatch.setenv("MODEL_FRAMES_PER_SEGMENT", "2")
    monkeypatch.setenv("MODEL_SEGMENT_OVERLAP_FRAMES", "0")
    monkeypatch.setenv("MODEL_TARGETED_RECHECKS", "false")

    class FakeHandAnalyzer:
        def __init__(self):
            self.call_count = 0

        def analyze(self, frames):
            self.call_count += 1
            if self.call_count == 1:
                return [
                    HandFrameEvidence(frame.timestamp_sec, 1, 0.86, 0.32, 0.9)
                    if index < 3
                    else HandFrameEvidence(frame.timestamp_sec, 1, 0.86, 0.62, 0.9)
                    for index, frame in enumerate(frames)
                ]
            return [
                HandFrameEvidence(frame.timestamp_sec, 1, 0.6, 0.5, 0.9)
                for frame in frames
            ]

    class ConfusedVLM:
        model_name = "qwen3-vl:2b-instruct"

        def set_frame_evidence(self, _evidence):
            pass

        def analyze_segment(self, frames, _definition):
            if frames[0].timestamp_sec < 20:
                return ModelSegmentAnalysis(
                    step_id="palm_over_dorsum",
                    status=StepStatus.PASSED,
                    confidence=0.95,
                    start_sec=12.5,
                    end_sec=15.5,
                    observation="Model confused compact palms with the dorsum step.",
                )
            return ModelSegmentAnalysis(
                step_id="palm_to_palm",
                status=StepStatus.PASSED,
                confidence=0.95,
                start_sec=21.6,
                end_sec=23.7,
                observation="Model confused wide interlaced fingers with palms.",
            )

    analyzer = VideoAnalyzer(vlm=ConfusedVLM(), hand_analyzer=FakeHandAnalyzer())

    result = analyzer.analyze(Path("video.mp4"), sop)
    by_id = {step.step_id: step for step in result.steps}

    assert by_id["palm_to_palm"].status == StepStatus.PASSED
    assert by_id["palm_to_palm"].start_sec == 12.1
    assert by_id["palm_to_palm"].end_sec == 14.8
    assert by_id["palms_fingers_interlaced"].status == StepStatus.PASSED
    assert by_id["palms_fingers_interlaced"].start_sec == 21.6
    assert by_id["palms_fingers_interlaced"].end_sec == 21.8


def test_fast_demo_rechecks_confused_fingertips_and_wrists(monkeypatch):
    sop = load_sop()
    primary = SampledVideo(
        duration_sec=48,
        frames=[
            SampledFrame(17.5, b"jpeg"),
            SampledFrame(19.5, b"jpeg"),
            SampledFrame(38.1, b"jpeg"),
            SampledFrame(40.1, b"jpeg"),
            SampledFrame(44.3, b"jpeg"),
            SampledFrame(46.3, b"jpeg"),
        ],
    )
    timeline = SampledVideo(
        duration_sec=48,
        frames=[
            SampledFrame(timestamp / 10, b"jpeg")
            for timestamp in range(170, 201)
        ]
        + [
            SampledFrame(timestamp / 10, b"jpeg")
            for timestamp in range(380, 407)
        ]
        + [
            SampledFrame(timestamp / 10, b"jpeg")
            for timestamp in range(440, 467)
        ],
    )

    def fake_sample_video(_path, *, max_frames, **_kwargs):
        return timeline if max_frames == 720 else primary

    monkeypatch.setattr(analyzer_module, "sample_video", fake_sample_video)
    monkeypatch.setattr(analyzer_module, "visual_change_boundaries", lambda _frames: [])
    monkeypatch.setenv("VIDEO_MAX_FRAMES", "24")
    monkeypatch.setenv("MODEL_FRAMES_PER_SEGMENT", "2")
    monkeypatch.setenv("MODEL_SEGMENT_OVERLAP_FRAMES", "0")
    monkeypatch.setenv("MODEL_TARGETED_RECHECKS", "false")

    class FakeHandAnalyzer:
        def analyze(self, frames):
            return [
                HandFrameEvidence(
                    frame.timestamp_sec,
                    1,
                    0.78 if frame.timestamp_sec < 25 else 0.7,
                    0.55 if frame.timestamp_sec < 25 else 0.42,
                    0.9,
                )
                for frame in frames
            ]

    class ConfusedVLM:
        model_name = "qwen3-vl:2b-instruct"

        def __init__(self):
            self.targeted_calls = []

        def set_frame_evidence(self, _evidence):
            pass

        def analyze_segment(self, frames, _definition):
            step_id = "wrists" if frames[0].timestamp_sec >= 44 else "backs_of_fingers"
            return ModelSegmentAnalysis(
                step_id=step_id,
                status=StepStatus.PASSED,
                confidence=0.95,
                start_sec=frames[0].timestamp_sec,
                end_sec=frames[-1].timestamp_sec,
                observation="Confused initial classification.",
            )

        def analyze_targeted_segment(self, frames, _definition, target_step_ids):
            self.targeted_calls.append((frames, target_step_ids))
            start = frames[0].timestamp_sec
            if start < 25:
                step_id = "palm_over_dorsum"
            elif start < 43:
                step_id = "fingertips_in_palm"
            else:
                step_id = "wrists"
            return ModelSegmentAnalysis(
                step_id=step_id,
                status=StepStatus.PASSED,
                confidence=0.9,
                start_sec=frames[0].timestamp_sec,
                end_sec=frames[-1].timestamp_sec,
                observation="Targeted comparison resolved the gesture.",
            )

    vlm = ConfusedVLM()
    analyzer = VideoAnalyzer(vlm=vlm, hand_analyzer=FakeHandAnalyzer())

    result = analyzer.analyze(Path("video.mp4"), sop)
    by_id = {step.step_id: step for step in result.steps}

    assert by_id["palm_over_dorsum"].status == StepStatus.PASSED
    assert by_id["fingertips_in_palm"].status == StepStatus.PASSED
    assert by_id["wrists"].status == StepStatus.PASSED
    assert by_id["fingertips_in_palm"].end_sec < by_id["wrists"].start_sec
    assert vlm.targeted_calls
