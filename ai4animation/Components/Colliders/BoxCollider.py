# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Oriented box collider component."""

import math

from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Collider import Collider
from ai4animation.Math import Tensor, Transform, Vector3
from ai4animation.Physics import CreateVector, PrepareRay, RaycastHit


class BoxCollider(Collider):
    _EDGES = (
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    _FACES = (
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    )

    def __init__(
        self,
        size=(1.0, 1.0, 1.0),
        center=(0.0, 0.0, 0.0),
        layer=None,
    ):
        self._size = tuple(float(v) for v in CreateVector(size))
        if any(not math.isfinite(v) or v <= 0.0 for v in self._size):
            raise ValueError("Collider size must be finite and positive on every axis.")
        super().__init__(center=center, shape=self.Shape.Box, layer=layer)

    @property
    def Size(self):
        return self._size

    def _WorldGeometry(self):
        resolved = self._WorldRoot()
        if resolved is None:
            return None
        root, scale = resolved
        extent = 0.5 * Tensor.Create(self.Size) * Tensor.Abs(scale)
        if any(float(v) <= 0.0 for v in extent):
            return None
        return root, extent

    def GetWorldBounds(self):
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        root, extent = geometry
        center = Transform.GetPosition(root)
        half = Tensor.MatMul(Tensor.Abs(Transform.GetRotation(root)), extent)
        return center - half, center + half

    def GetWorldCorners(self, padding=0.0):
        padding = float(padding)
        if not math.isfinite(padding) or padding < 0.0:
            raise ValueError("Corner padding must be finite and nonnegative.")
        geometry = self._WorldGeometry()
        if geometry is None:
            return Tensor.Zeros(0, 3)
        root, half = geometry
        signs = Tensor.Create(
            [
                (-1, -1, -1),
                (1, -1, -1),
                (-1, 1, -1),
                (1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (-1, 1, 1),
                (1, 1, 1),
            ]
        )
        return Vector3.PositionFrom(signs * (half + padding), root)

    def OverlapsBox(self, transform, size):
        query = self._PrepareQueryBox(transform, size)
        if query is None:
            return False
        geometry = self._WorldGeometry()
        if geometry is None:
            return False
        query_root, query_half = query
        collider_root, collider_half = geometry
        return self._BoxesOverlap(
            query_root,
            query_half,
            collider_root,
            collider_half,
        )

    def ContainsPoint(self, point):
        point = CreateVector(point)
        geometry = self._WorldGeometry()
        if geometry is None:
            return False
        root, extent = geometry
        local = Vector3.PositionTo(point, root)
        return all(float(abs(v) - h) <= 1e-6 for v, h in zip(local, extent))

    def _RaycastBox(self, origin, direction, root, half):
        local_origin = Vector3.PositionTo(origin, root)
        local_direction = Vector3.DirectionTo(direction, root)
        intersection = self._IntersectSlabs(local_origin, local_direction, half)
        if intersection is None:
            return None
        distance, normal_axis = intersection
        if normal_axis is None:
            return None
        normal = Tensor.Create((0.0, 0.0, 0.0))
        normal[normal_axis[0]] = normal_axis[1]
        return RaycastHit(
            self,
            origin + direction * distance,
            Vector3.DirectionFrom(normal, root),
            distance,
        )

    def Raycast(self, origin, direction, max_distance=math.inf):
        origin, direction, max_distance = PrepareRay(origin, direction, max_distance)
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        root, extent = geometry
        hit = self._RaycastBox(origin, direction, root, extent)
        return hit if hit is not None and hit.Distance <= max_distance else None

    def DrawGeometry(self):
        app = AI4Animation
        if app.Draw is None:
            return
        corners = self.GetWorldCorners(padding=0.001)
        if corners.shape[0] == 0:
            return
        faces = [corners[[face[i] for face in self._FACES]] for i in range(4)]
        app.Draw.Quad(*faces, Utility.Opacity(app.Color.CYAN, 0.06))
        app.Draw.Line(
            corners[[edge[0] for edge in self._EDGES]],
            corners[[edge[1] for edge in self._EDGES]],
            app.Color.CYAN,
        )
