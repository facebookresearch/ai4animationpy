# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Sphere collider component."""

import math

from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Collider import Collider
from ai4animation.Math import Tensor, Transform, Vector3
from ai4animation.Physics import CreateVector, PrepareRay, RaycastHit


class SphereCollider(Collider):
    def __init__(self, radius=0.5, center=(0.0, 0.0, 0.0), layer=None):
        self._radius = float(radius)
        if not math.isfinite(self._radius) or self._radius <= 0.0:
            raise ValueError("Collider radius must be finite and positive.")
        super().__init__(center=center, shape=self.Shape.Sphere, layer=layer)

    @property
    def Radius(self):
        return self._radius

    def _WorldGeometry(self):
        resolved = self._WorldRoot()
        if resolved is None:
            return None
        root, scale = resolved
        radius = self.Radius * max(abs(float(v)) for v in scale)
        if radius <= 0.0:
            return None
        return root, radius

    def GetWorldBounds(self):
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        root, radius = geometry
        center = Transform.GetPosition(root)
        return center - radius, center + radius

    def GetWorldCorners(self, padding=0.0):
        padding = float(padding)
        if not math.isfinite(padding) or padding < 0.0:
            raise ValueError("Corner padding must be finite and nonnegative.")
        return Tensor.Zeros(0, 3)

    def OverlapsBox(self, transform, size):
        query = self._PrepareQueryBox(transform, size)
        if query is None:
            return False
        geometry = self._WorldGeometry()
        if geometry is None:
            return False
        query_root, query_half = query
        collider_root, radius = geometry
        local_center = Vector3.PositionTo(
            Transform.GetPosition(collider_root), query_root
        )
        closest = Tensor.Minimum(Tensor.Maximum(local_center, -query_half), query_half)
        delta = local_center - closest
        return sum(float(v) ** 2 for v in delta) <= float(radius) ** 2 + 1e-6

    def ContainsPoint(self, point):
        point = CreateVector(point)
        geometry = self._WorldGeometry()
        if geometry is None:
            return False
        root, radius = geometry
        local = Vector3.PositionTo(point, root)
        return math.hypot(*(float(v) for v in local)) <= radius + 1e-6

    def _RaycastSphere(self, origin, direction, root, radius):
        center = Transform.GetPosition(root)
        offset = origin - center
        projection = sum(float(o) * float(d) for o, d in zip(offset, direction))
        squared = sum(float(o) ** 2 for o in offset) - radius * radius
        discriminant = projection * projection - squared
        if discriminant < 0.0:
            return None
        delta = math.sqrt(discriminant)
        near, far = -projection - delta, -projection + delta
        distance = near if near >= 0.0 else far
        if distance < 0.0:
            return None
        point = origin + direction * distance
        return RaycastHit(self, point, (point - center) / radius, distance)

    def Raycast(self, origin, direction, max_distance=math.inf):
        origin, direction, max_distance = PrepareRay(origin, direction, max_distance)
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        root, radius = geometry
        hit = self._RaycastSphere(origin, direction, root, radius)
        return hit if hit is not None and hit.Distance <= max_distance else None

    def DrawGeometry(self):
        app = AI4Animation
        if app.Draw is None:
            return
        geometry = self._WorldGeometry()
        if geometry is None:
            return
        root, radius = geometry
        center = Transform.GetPosition(root)
        radius += 0.001
        app.Draw.Sphere(
            center,
            size=radius,
            resolution=12,
            color=Utility.Opacity(app.Color.CYAN, 0.06),
        )
        for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            app.Draw.WireCircle(
                center,
                size=radius,
                axis=axis,
                angle=90.0,
                color=app.Color.CYAN,
            )
