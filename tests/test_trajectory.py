import math

from video_analysis.mediapipe_hands import HandFrameEvidence, TrackedHandEvidence
from video_analysis.trajectory import summarize_trajectory


def make_hand(x: float, y: float, side: str = "Left") -> TrackedHandEvidence:
    points = [(x, y, 0.0) for _ in range(21)]
    points[0] = (x, y + 0.05, 0.0)
    points[5] = (x - 0.05, y, 0.0)
    points[9] = (x, y - 0.04, 0.0)
    points[13] = (x + 0.02, y - 0.02, 0.0)
    points[17] = (x + 0.05, y, 0.0)
    for index in (4, 8, 12, 16, 20):
        points[index] = (x, y - 0.08, 0.0)
    return TrackedHandEvidence(
        side=side,
        confidence=0.95,
        points=tuple(points),
        bbox=(x - 0.06, y - 0.09, x + 0.06, y + 0.06),
    )


def frames_for_path(path: list[tuple[float, float]]) -> list[HandFrameEvidence]:
    return [
        HandFrameEvidence(
            timestamp_sec=index / 12,
            detected_hands=1,
            mean_extension_score=0.8,
            mean_tip_spread_ratio=0.4,
            mean_handedness_confidence=0.95,
            hands=(make_hand(x, y),),
        )
        for index, (x, y) in enumerate(path)
    ]


def test_trajectory_detects_repeated_back_and_forth_motion():
    path = [
        (0.5 + 0.08 * math.sin(2 * math.pi * 2 * index / 24), 0.5)
        for index in range(25)
    ]

    result = summarize_trajectory(frames_for_path(path), 0, 2)

    assert result.reliable
    assert result.motion_pattern == "back_and_forth"
    assert result.estimated_repetitions >= 2
    assert result.normalized_speed > 0.5


def test_trajectory_detects_rotational_motion():
    path = [
        (
            0.5 + 0.08 * math.cos(2 * math.pi * index / 24),
            0.5 + 0.08 * math.sin(2 * math.pi * index / 24),
        )
        for index in range(25)
    ]

    result = summarize_trajectory(frames_for_path(path), 0, 2)

    assert result.motion_pattern == "rotational"
    assert result.rotation_cycles >= 0.75


def test_trajectory_keeps_clear_static_hands_distinct_from_motion():
    result = summarize_trajectory(frames_for_path([(0.5, 0.5)] * 12), 0, 1)

    assert result.reliable
    assert result.motion_pattern == "mostly_static"
    assert result.estimated_repetitions == 0
    assert result.normalized_speed == 0
    assert '"motion_pattern":"mostly_static"' in result.to_prompt_text()


def test_trajectory_recovers_after_a_tracking_gap():
    frames = frames_for_path([(0.5, 0.5)] * 8)
    frames.append(
        HandFrameEvidence(
            timestamp_sec=2.0,
            detected_hands=1,
            hands=(make_hand(0.55, 0.5),),
        )
    )

    result = summarize_trajectory(frames, 0, 2)

    assert result.sample_count == 9
    assert result.hand_visibility_ratio == 1
