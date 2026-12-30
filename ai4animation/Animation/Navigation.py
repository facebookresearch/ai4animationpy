# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Live collider-aware ground routing and root trajectory sampling."""

import heapq
from itertools import product

import numpy as np
from ai4animation.Components.Colliders import TerrainCollider
from ai4animation.Math import Rotation, Tensor, Transform
from ai4animation.Modules.RootModule import RootModule

CORNER_MARGIN = 0.001


class Path:
    """Ground polyline with cached XZ arc lengths and no follower state.

    Points retain their input coordinate space and heights. Sampling distances
    measure horizontal travel, not slope length. Each follower owns its cursor.
    """

    def __init__(self, points):
        points = np.array(points, dtype=np.float32, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("Path requires a non-empty (N, 3) waypoint array")
        if not np.isfinite(points).all():
            raise ValueError("Path waypoints must be finite")
        differences = np.diff(points.astype(np.float64), axis=0)
        lengths = np.linalg.norm(differences[:, [0, 2]], axis=1)
        self._Points = points
        self._CumulativeLengths = np.r_[0.0, np.cumsum(lengths)]
        self._Segments = np.flatnonzero(lengths > 0.0)
        self._Differences = differences[self._Segments]
        self._Lengths = lengths[self._Segments]
        self._Points.flags.writeable = False
        self._CumulativeLengths.flags.writeable = False

    @property
    def Points(self):
        """Read-only float32 waypoints shaped (N, 3)."""
        return self._Points.view()

    @property
    def CumulativeLengths(self):
        """Read-only XZ distance from the first point to each waypoint."""
        return self._CumulativeLengths.view()

    @property
    def Length(self):
        """Total horizontal route length."""
        return float(self._CumulativeLengths[-1])

    def Sample(self, distance):
        """Return interpolated positions and unit XZ directions at arc distances.

        Scalar input returns two (3,) arrays; array input appends a final axis of
        size 3. Distances clamp to [0, Length]. Corners use the outgoing direction;
        the endpoint uses the last direction. Stationary paths return zero direction.
        """
        distance = np.asarray(distance, dtype=np.float64)
        if not np.isfinite(distance).all():
            raise ValueError("Sample distances must be finite")
        distance = np.clip(distance, 0.0, self.Length)
        if len(self._Segments) == 0:
            return (
                np.broadcast_to(self._Points[0], (*distance.shape, 3)).copy(),
                np.zeros((*distance.shape, 3), dtype=np.float32),
            )
        indices = np.minimum(
            np.searchsorted(
                self._CumulativeLengths[self._Segments + 1], distance, side="right"
            ),
            len(self._Segments) - 1,
        )
        segments = self._Segments[indices]
        fraction = (distance - self._CumulativeLengths[segments]) / self._Lengths[
            indices
        ]
        positions = (
            self._Points[segments] + fraction[..., None] * self._Differences[indices]
        )
        directions = self._Differences[indices] / self._Lengths[indices, None]
        directions[..., 1] = 0.0
        return positions.astype(np.float32), directions.astype(np.float32)

    def CreateTrajectory(
        self, root, time_series, max_speed, start_distance=0.0, arrival_radius=0.15
    ):
        """Return a RootModule.Series sampled forward from an XZ arc distance.

        For N timestamps, Transforms is (N, 4, 4), Velocities is (N, 3), and
        AngularVelocities is (N,) in degrees/second. Output stays at the root's
        Y height; terrain grounding is external. Arrived paths hold the root.
        Timestamps must be finite, non-negative, and strictly increasing.
        """
        root = np.asarray(root, dtype=np.float32)
        timestamps = np.asarray(time_series.Timestamps, dtype=np.float32)
        if root.shape != (4, 4) or not np.isfinite(root).all():
            raise ValueError("Trajectory root must be a finite (4, 4) transform")
        if (
            timestamps.shape != (time_series.SampleCount,)
            or len(timestamps) == 0
            or not np.isfinite(timestamps).all()
            or np.any(timestamps < 0.0)
            or np.any(np.diff(timestamps) <= 0.0)
        ):
            raise ValueError(
                "Trajectory timestamps must be finite, non-negative, and increasing"
            )
        if (
            not np.isfinite((max_speed, start_distance, arrival_radius)).all()
            or arrival_radius < 0.0
        ):
            raise ValueError(
                "Trajectory parameters must be finite with non-negative arrival radius"
            )
        start_distance = float(np.clip(start_distance, 0.0, self.Length))
        remaining = self.Length - start_distance
        transforms = np.repeat(root[None], len(timestamps), axis=0)
        velocities = np.zeros((len(timestamps), 3), dtype=np.float32)
        angular_velocities = np.zeros(len(timestamps), dtype=np.float32)
        if remaining > arrival_radius:
            speed = min(max(float(max_speed), 0.0), 2.0 * remaining)
            travel = np.minimum(start_distance + speed * timestamps, self.Length)
            positions, directions = self.Sample(travel)
            positions[:, 1] = root[1, 3]
            velocities[:] = directions * speed
            velocities[travel >= self.Length] = 0.0
            yaw = _TrajectoryYaw(root, directions, timestamps)
            transforms = Transform.TR(positions, Rotation.RotationY(np.rad2deg(yaw)))
            if len(timestamps) > 1:
                angular_velocities[:] = np.gradient(np.rad2deg(yaw), timestamps)
        return RootModule.Series(
            time_series,
            transforms=transforms,
            velocities=velocities,
            angular_velocities=angular_velocities,
        )


def _TrajectoryYaw(root, directions, timestamps):
    """Bound turning to 180 degrees/second without rounding the route's corners."""
    yaw = np.empty(len(timestamps), dtype=np.float32)
    yaw[0] = np.arctan2(root[0, 2], root[2, 2])
    for index in range(1, len(timestamps)):
        desired = np.arctan2(directions[index, 0], directions[index, 2])
        delta = np.arctan2(
            np.sin(desired - yaw[index - 1]), np.cos(desired - yaw[index - 1])
        )
        limit = np.pi * float(timestamps[index] - timestamps[index - 1])
        yaw[index] = yaw[index - 1] + np.clip(delta, -limit, limit)
    return yaw


def FindGroundPath(start, target, scene, clearance):
    """Find a route to the target, or a nearby reachable boundary point.

    Bounds are read live. Clearance-only overlaps get a safe recovery segment;
    starts inside physical bounds hold.

    Returns a Path containing ordered world-space waypoints at start[1] height.
    Its Sample and CreateTrajectory methods sample by horizontal arc distance.
    The last point is the target or a reachable fallback;
    a one-point route means hold position. Returns None when there is no target,
    the start is inside physical bounds, or no safe clearance recovery exists.
    """
    if target is None:
        return None
    start = np.asarray(start, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    physical = CollectGroundBounds(start, scene, 0.0)
    bounds = [
        (minimum - clearance, maximum + clearance) for minimum, maximum in physical
    ]
    origin = start[[0, 2]]
    goal = target[[0, 2]]
    prefix = []
    if _Inside(origin, physical):
        return None
    if _Inside(origin, bounds):
        origin = _RecoveryPoint(origin, goal, bounds, physical)
        if origin is None:
            return None
        prefix = [start]
    if not SegmentBlocked(origin, goal, bounds):
        recovered = start.copy()
        recovered[[0, 2]] = origin
        endpoint = target.copy()
        endpoint[1] = start[1]
        return Path([*prefix, recovered, endpoint])

    points = [origin]
    goal_index = None
    if not _Inside(goal, bounds):
        goal_index = len(points)
        points.append(goal)
    for minimum, maximum in bounds:
        low = minimum - CORNER_MARGIN
        high = maximum + CORNER_MARGIN
        candidates = [
            (low[0], low[1]),
            (low[0], high[1]),
            (high[0], low[1]),
            (high[0], high[1]),
            (low[0], np.clip(goal[1], low[1], high[1])),
            (high[0], np.clip(goal[1], low[1], high[1])),
            (np.clip(goal[0], low[0], high[0]), low[1]),
            (np.clip(goal[0], low[0], high[0]), high[1]),
        ]
        for candidate in candidates:
            point = np.asarray(candidate, dtype=np.float32)
            if not _Inside(point, bounds) and not any(
                np.array_equal(point, existing) for existing in points
            ):
                points.append(point)

    neighbors = [[] for _ in points]
    for first in range(len(points)):
        for second in range(first + 1, len(points)):
            if not SegmentBlocked(points[first], points[second], bounds):
                distance = float(np.linalg.norm(points[first] - points[second]))
                neighbors[first].append((second, distance))
                neighbors[second].append((first, distance))
    distances = [float("inf")] * len(points)
    previous = [-1] * len(points)
    distances[0] = 0.0
    queue = [(0.0, 0)]
    while queue:
        distance, index = heapq.heappop(queue)
        if distance > distances[index]:
            continue
        for neighbor, length in neighbors[index]:
            candidate = distance + length
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = index
                heapq.heappush(queue, (candidate, neighbor))
    if goal_index is not None and np.isfinite(distances[goal_index]):
        endpoint = goal_index
    else:
        reachable = [
            index for index, distance in enumerate(distances) if np.isfinite(distance)
        ]
        endpoint = min(
            reachable,
            key=lambda index: (
                float(np.linalg.norm(points[index] - goal)),
                distances[index],
                index,
            ),
        )
    route = []
    while endpoint != -1:
        route.append(points[endpoint])
        endpoint = previous[endpoint]
    route.reverse()
    result = np.empty((len(route), 3), dtype=np.float32)
    result[:, [0, 2]] = route
    result[:, 1] = start[1]
    return Path(
        np.concatenate((np.asarray(prefix, dtype=np.float32), result))
        if prefix
        else result
    )


def CollectGroundBounds(start, scene, clearance):
    """Conservative XZ rectangles intersecting the character's vertical span."""
    bounds = []
    for collider in scene.Geometry.Colliders:
        if not collider.Enabled or not scene.ContainsEntity(collider.Entity):
            continue
        if isinstance(collider, TerrainCollider):
            continue
        geometry = collider.GetWorldBounds()
        if geometry is None:
            continue
        minimum, maximum = (
            Tensor.ToBackend(value, Tensor.Backend.NumPy) for value in geometry
        )
        if maximum[1] < start[1] or minimum[1] > start[1] + 1.8:
            continue
        bounds.append(
            (
                minimum[[0, 2]] - clearance,
                maximum[[0, 2]] + clearance,
            )
        )
    return bounds


def _Inside(point, bounds):
    return any(
        np.all(point >= minimum) and np.all(point <= maximum)
        for minimum, maximum in bounds
    )


def SegmentBlocked(start, end, bounds):
    """Closed slab intersection: touching a rectangle also blocks the segment."""
    direction = end - start
    for minimum, maximum in bounds:
        enter, exit = 0.0, 1.0
        for axis in range(2):
            if abs(float(direction[axis])) < 1e-12:
                if start[axis] < minimum[axis] or start[axis] > maximum[axis]:
                    break
            else:
                first = (minimum[axis] - start[axis]) / direction[axis]
                last = (maximum[axis] - start[axis]) / direction[axis]
                enter = max(enter, min(first, last))
                exit = min(exit, max(first, last))
                if enter > exit:
                    break
        else:
            return True
    return False


def _RecoveryPoint(origin, goal, bounds, physical):
    """Exit overlapping margins without approaching or crossing their obstacles."""
    overlapping = [
        index for index, bound in enumerate(bounds) if _Inside(origin, [bound])
    ]
    remaining = [
        bound for index, bound in enumerate(bounds) if index not in overlapping
    ]
    offsets = [origin - np.clip(origin, *physical[index]) for index in overlapping]
    coordinates = [
        sorted(
            {float(origin[axis])}
            | {
                float(edge[axis] + sign * CORNER_MARGIN)
                for minimum, maximum in bounds
                for edge, sign in ((minimum, -1), (maximum, 1))
            }
        )
        for axis in range(2)
    ]
    candidates = []
    for coordinate in product(*coordinates):
        point = np.asarray(coordinate, dtype=np.float32)
        direction = point - origin
        if _Inside(point, bounds) or any(
            np.dot(offset, direction) < 0.0 for offset in offsets
        ):
            continue
        if SegmentBlocked(origin, point, physical) or SegmentBlocked(
            origin, point, remaining
        ):
            continue
        candidates.append(point)
    return min(
        candidates,
        key=lambda point: (
            float(np.linalg.norm(point - origin)),
            float(np.linalg.norm(point - goal)),
        ),
        default=None,
    )
