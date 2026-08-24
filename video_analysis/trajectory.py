from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .mediapipe_hands import HandFrameEvidence, TrackedHandEvidence


PALM_INDICES = (0, 5, 9, 13, 17)
FINGERTIP_INDICES = (8, 12, 16, 20)


@dataclass(frozen=True)
class TrajectoryEvidence:
    start_sec: float
    end_sec: float
    sample_count: int
    hand_visibility_ratio: float
    two_hand_visibility_ratio: float
    motion_pattern: str
    estimated_repetitions: int
    normalized_speed: float
    rotation_cycles: float
    mean_hand_distance: float | None

    @property
    def reliable(self) -> bool:
        return self.sample_count >= 6 and self.hand_visibility_ratio >= 0.75

    def to_prompt_text(self) -> str:
        payload = {
            "samples": self.sample_count,
            "hand_visibility": round(self.hand_visibility_ratio, 2),
            "two_hand_visibility": round(self.two_hand_visibility_ratio, 2),
            "motion_pattern": self.motion_pattern,
            "estimated_repetitions": self.estimated_repetitions,
            "normalized_speed": round(self.normalized_speed, 2),
            "rotation_cycles": round(self.rotation_cycles, 2),
            "mean_hand_distance": (
                round(self.mean_hand_distance, 2)
                if self.mean_hand_distance is not None
                else None
            ),
        }
        return (
            "Trajectory support (normalized by palm width; supporting evidence only): "
            f"{json.dumps(payload, separators=(',', ':'))}"
        )


def window_key(start_sec: float, end_sec: float) -> tuple[float, float]:
    return round(start_sec, 3), round(end_sec, 3)


def evidence_for_window(
    evidence: list[HandFrameEvidence],
    start_sec: float,
    end_sec: float,
) -> list[HandFrameEvidence]:
    return [
        item
        for item in evidence
        if start_sec - 1e-6 <= item.timestamp_sec <= end_sec + 1e-6
    ]


def _point_mean(
    hand: TrackedHandEvidence,
    indices: tuple[int, ...],
) -> tuple[float, float]:
    return (
        sum(hand.points[index][0] for index in indices) / len(indices),
        sum(hand.points[index][1] for index in indices) / len(indices),
    )


def _palm_center(hand: TrackedHandEvidence) -> tuple[float, float]:
    return _point_mean(hand, PALM_INDICES)


def _palm_scale(hand: TrackedHandEvidence) -> float:
    first = hand.points[5]
    second = hand.points[17]
    return max(math.hypot(first[0] - second[0], first[1] - second[1]), 1e-4)


def _feature_points(hand: TrackedHandEvidence) -> tuple[tuple[float, float], ...]:
    return (
        _palm_center(hand),
        (hand.points[0][0], hand.points[0][1]),
        (hand.points[4][0], hand.points[4][1]),
        _point_mean(hand, FINGERTIP_INDICES),
    )


def _assign_tracks(
    evidence: list[HandFrameEvidence],
) -> dict[tuple[int, int], list[tuple[float, tuple[float, float], float]]]:
    trajectories: dict[
        tuple[int, int], list[tuple[float, tuple[float, float], float]]
    ] = {}
    previous: dict[int, tuple[float, tuple[float, float]]] = {}

    for frame in evidence:
        hands = list(frame.hands[:2])
        centers = [_palm_center(hand) for hand in hands]
        assignments: list[tuple[int, int]] = []
        active_tracks = [
            track_id
            for track_id, (timestamp, _) in previous.items()
            if frame.timestamp_sec - timestamp <= 0.75
        ]

        if len(hands) == 2 and len(active_tracks) == 2:
            first, second = active_tracks
            direct = math.dist(centers[0], previous[first][1]) + math.dist(
                centers[1], previous[second][1]
            )
            crossed = math.dist(centers[0], previous[second][1]) + math.dist(
                centers[1], previous[first][1]
            )
            assignments = (
                [(0, first), (1, second)]
                if direct <= crossed
                else [(0, second), (1, first)]
            )
        else:
            available = set(active_tracks)
            used_tracks: set[int] = set()
            for hand_index, center in enumerate(centers):
                if available:
                    track_id = min(
                        available,
                        key=lambda item: math.dist(center, previous[item][1]),
                    )
                    available.remove(track_id)
                else:
                    track_id = next(item for item in range(2) if item not in used_tracks)
                used_tracks.add(track_id)
                assignments.append((hand_index, track_id))

        for hand_index, track_id in assignments:
            hand = hands[hand_index]
            center = centers[hand_index]
            scale = _palm_scale(hand)
            previous[track_id] = (frame.timestamp_sec, center)
            for feature_index, point in enumerate(_feature_points(hand)):
                trajectories.setdefault((track_id, feature_index), []).append(
                    (frame.timestamp_sec, point, scale)
                )

    return trajectories


def _smooth(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) < 3:
        return points
    return [
        (
            sum(points[item][0] for item in range(max(0, index - 1), min(len(points), index + 2)))
            / len(range(max(0, index - 1), min(len(points), index + 2))),
            sum(points[item][1] for item in range(max(0, index - 1), min(len(points), index + 2)))
            / len(range(max(0, index - 1), min(len(points), index + 2))),
        )
        for index in range(len(points))
    ]


def _path_metrics(
    samples: list[tuple[float, tuple[float, float], float]],
) -> tuple[float, int, float]:
    if len(samples) < 4:
        return 0.0, 0, 0.0
    scale = sorted(item[2] for item in samples)[len(samples) // 2]
    points = _smooth([(item[1][0] / scale, item[1][1] / scale) for item in samples])
    duration = max(samples[-1][0] - samples[0][0], 1e-3)
    path_length = sum(math.dist(left, right) for left, right in zip(points, points[1:]))

    mean_x = sum(point[0] for point in points) / len(points)
    mean_y = sum(point[1] for point in points) / len(points)
    covariance_xx = sum((point[0] - mean_x) ** 2 for point in points)
    covariance_yy = sum((point[1] - mean_y) ** 2 for point in points)
    covariance_xy = sum(
        (point[0] - mean_x) * (point[1] - mean_y) for point in points
    )
    eigen_delta = math.sqrt(
        (covariance_xx - covariance_yy) ** 2 + 4 * covariance_xy**2
    )
    major_variance = (covariance_xx + covariance_yy + eigen_delta) / 2
    minor_variance = (covariance_xx + covariance_yy - eigen_delta) / 2
    planar_ratio = minor_variance / major_variance if major_variance > 1e-9 else 0.0
    axis_angle = 0.5 * math.atan2(2 * covariance_xy, covariance_xx - covariance_yy)
    axis = math.cos(axis_angle), math.sin(axis_angle)
    projected = [point[0] * axis[0] + point[1] * axis[1] for point in points]
    movement_range = max(projected) - min(projected)
    direction_runs: list[int] = []
    for delta in (right - left for left, right in zip(projected, projected[1:])):
        if abs(delta) < 0.025:
            continue
        direction = 1 if delta > 0 else -1
        if not direction_runs or direction_runs[-1] != direction:
            direction_runs.append(direction)
    repetitions = len(direction_runs) // 2 if movement_range >= 0.25 else 0

    center = mean_x, mean_y
    polar = [
        math.atan2(point[1] - center[1], point[0] - center[0]) for point in points
    ]
    rotation = 0.0
    for left, right in zip(polar, polar[1:]):
        delta = right - left
        while delta > math.pi:
            delta -= 2 * math.pi
        while delta < -math.pi:
            delta += 2 * math.pi
        rotation += delta
    rotation_cycles = (
        abs(rotation) / (2 * math.pi)
        if path_length >= 0.5 and planar_ratio >= 0.18
        else 0.0
    )
    normalized_speed = path_length / duration
    return (
        normalized_speed if normalized_speed >= 1e-6 else 0.0,
        repetitions,
        rotation_cycles,
    )


def summarize_trajectory(
    evidence: list[HandFrameEvidence],
    start_sec: float,
    end_sec: float,
) -> TrajectoryEvidence:
    window = evidence_for_window(evidence, start_sec, end_sec)
    total = len(window)
    visible = sum(bool(item.hands) for item in window)
    two_hands = sum(len(item.hands) >= 2 for item in window)
    trajectories = _assign_tracks(window)
    metrics = [_path_metrics(samples) for samples in trajectories.values()]
    normalized_speed = max((item[0] for item in metrics), default=0.0)
    repetitions = max((item[1] for item in metrics), default=0)
    rotation_cycles = max((item[2] for item in metrics), default=0.0)

    distances: list[float] = []
    for frame in window:
        if len(frame.hands) < 2:
            continue
        first, second = frame.hands[:2]
        scale = (_palm_scale(first) + _palm_scale(second)) / 2
        distances.append(math.dist(_palm_center(first), _palm_center(second)) / scale)

    if rotation_cycles >= 0.75:
        pattern = "rotational"
    elif repetitions >= 1:
        pattern = "back_and_forth"
    elif normalized_speed >= 0.18:
        pattern = "directional"
    else:
        pattern = "mostly_static"

    return TrajectoryEvidence(
        start_sec=start_sec,
        end_sec=end_sec,
        sample_count=total,
        hand_visibility_ratio=visible / total if total else 0.0,
        two_hand_visibility_ratio=two_hands / total if total else 0.0,
        motion_pattern=pattern,
        estimated_repetitions=repetitions,
        normalized_speed=normalized_speed,
        rotation_cycles=rotation_cycles,
        mean_hand_distance=sum(distances) / len(distances) if distances else None,
    )
