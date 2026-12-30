# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Base class and shared geometry helpers for scene collider components."""

import math
from abc import abstractmethod
from enum import Enum

from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Component import Component
from ai4animation.Math import Tensor, Transform, Vector3
from ai4animation.Physics import CollisionLayers, CreateVector


class Collider(Component):
    """Base component for explicit collision geometry."""

    class Shape(Enum):
        Box = "box"
        Sphere = "sphere"
        Terrain = "terrain"

    def __init__(self, center, shape, layer=None):
        if not isinstance(shape, self.Shape):
            raise ValueError("Expected a supported Collider.Shape.")
        self.Type = shape
        self._center = tuple(float(v) for v in CreateVector(center))
        self.Layer = CollisionLayers.Register(layer)
        self._enabled = True
        self._scene = None

    @classmethod
    def Box(cls, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), layer=None):
        """Compatibility factory for a BoxCollider."""
        from ai4animation.Components.Colliders.BoxCollider import BoxCollider

        return BoxCollider(size=size, center=center, layer=layer)

    @classmethod
    def Sphere(cls, radius=0.5, center=(0.0, 0.0, 0.0), layer=None):
        """Compatibility factory for a SphereCollider."""
        from ai4animation.Components.Colliders.SphereCollider import SphereCollider

        return SphereCollider(radius=radius, center=center, layer=layer)

    @classmethod
    def Terrain(cls, vertices, triangles, center=(0.0, 0.0, 0.0), layer=None):
        """Compatibility factory for a TerrainCollider."""
        from ai4animation.Components.Colliders.TerrainCollider import TerrainCollider

        return TerrainCollider(
            vertices=vertices,
            triangles=triangles,
            center=center,
            layer=layer,
        )

    @property
    def Center(self):
        return self._center

    @property
    def Enabled(self):
        return self._enabled

    @Enabled.setter
    def Enabled(self, value):
        value = bool(value)
        if value == self._enabled:
            return
        self._enabled = value
        if self._scene is not None:
            self._scene.MarkDirty((self.Entity.Index,))

    def Start(self):
        scene = AI4Animation.Scene
        self._scene = scene
        try:
            if not scene.ContainsEntity(self.Entity):
                raise ValueError("Collider entity does not belong to this scene.")
            scene.Geometry.Register(self)
        except Exception:
            scene.Geometry.Unregister(self)
            self._scene = None
            raise

    def Destroy(self):
        if self._scene is not None:
            self._scene.Geometry.Unregister(self)
            self._scene = None

    def _WorldRoot(self):
        if not self.Enabled or self._scene is None:
            return None
        entity = self.Entity
        if not self._scene.ContainsEntity(entity):
            return None
        scale = CreateVector(entity.GetScale())
        root = Tensor.Copy(entity.GetTransform())
        Transform.SetPosition(
            root,
            Vector3.PositionFrom(Tensor.Create(self.Center) * scale, root),
        )
        return root, scale

    def _PrepareQueryBox(self, transform, size):
        size = CreateVector(size)
        if any(not math.isfinite(float(v)) or float(v) <= 0.0 for v in size):
            raise ValueError("Overlap box size must be finite and positive.")
        query_root = Tensor.Copy(transform)
        query_half = 0.5 * Tensor.ToBackend(size, Tensor.GetBackend(query_root))
        query_center = Transform.GetPosition(query_root)
        query_bounds_half = Tensor.MatMul(
            Tensor.Abs(Transform.GetRotation(query_root)), query_half
        )
        query_minimum = query_center - query_bounds_half
        query_maximum = query_center + query_bounds_half
        collider_bounds = self.GetWorldBounds()
        if collider_bounds is None:
            return None
        collider_minimum, collider_maximum = collider_bounds
        if any(
            float(query_maximum[axis]) < float(collider_minimum[axis]) - 1e-6
            or float(query_minimum[axis]) > float(collider_maximum[axis]) + 1e-6
            for axis in range(3)
        ):
            return None
        return query_root, query_half

    @staticmethod
    def _BoxesOverlap(first_root, first_half, second_root, second_half):
        """Exact oriented-box overlap using the 15 separating axes."""
        backend = Tensor.Backend.NumPy
        first_rotation = Tensor.ToBackend(
            Transform.GetRotation(first_root), backend
        ).astype(float)
        second_rotation = Tensor.ToBackend(
            Transform.GetRotation(second_root), backend
        ).astype(float)
        first_center = Tensor.ToBackend(
            Transform.GetPosition(first_root), backend
        ).astype(float)
        second_center = Tensor.ToBackend(
            Transform.GetPosition(second_root), backend
        ).astype(float)
        first_half = Tensor.ToBackend(first_half, backend).astype(float)
        second_half = Tensor.ToBackend(second_half, backend).astype(float)

        relative_rotation = first_rotation.T @ second_rotation
        absolute_rotation = abs(relative_rotation) + 1e-8
        offset = first_rotation.T @ (second_center - first_center)

        for axis in range(3):
            first_radius = first_half[axis]
            second_radius = sum(
                second_half[j] * absolute_rotation[axis, j] for j in range(3)
            )
            if abs(offset[axis]) > first_radius + second_radius:
                return False

        for axis in range(3):
            first_radius = sum(
                first_half[i] * absolute_rotation[i, axis] for i in range(3)
            )
            second_radius = second_half[axis]
            distance = abs(
                sum(offset[i] * relative_rotation[i, axis] for i in range(3))
            )
            if distance > first_radius + second_radius:
                return False

        for first_axis in range(3):
            first_next = (first_axis + 1) % 3
            first_last = (first_axis + 2) % 3
            for second_axis in range(3):
                second_next = (second_axis + 1) % 3
                second_last = (second_axis + 2) % 3
                first_radius = (
                    first_half[first_next] * absolute_rotation[first_last, second_axis]
                    + first_half[first_last]
                    * absolute_rotation[first_next, second_axis]
                )
                second_radius = (
                    second_half[second_next]
                    * absolute_rotation[first_axis, second_last]
                    + second_half[second_last]
                    * absolute_rotation[first_axis, second_next]
                )
                distance = abs(
                    offset[first_last] * relative_rotation[first_next, second_axis]
                    - offset[first_next] * relative_rotation[first_last, second_axis]
                )
                if distance > first_radius + second_radius:
                    return False
        return True

    @staticmethod
    def _IntersectSlabs(origin, direction, half):
        enter, leave = -math.inf, math.inf
        enter_normal, leave_normal = None, None
        for axis in range(3):
            o, d, h = float(origin[axis]), float(direction[axis]), float(half[axis])
            if abs(d) < 1e-12:
                if abs(o) > h:
                    return None
                continue
            near, far = (-h - o) / d, (h - o) / d
            sign = -1.0
            if near > far:
                near, far, sign = far, near, 1.0
            if near > enter:
                enter, enter_normal = near, (axis, sign)
            if far < leave:
                leave, leave_normal = far, (axis, -sign)
            if enter > leave:
                return None
        if leave < 0.0:
            return None
        return (enter, enter_normal) if enter >= 0.0 else (leave, leave_normal)

    @abstractmethod
    def _WorldGeometry(self):
        pass

    @abstractmethod
    def GetWorldBounds(self):
        pass

    @abstractmethod
    def GetWorldCorners(self, padding=0.0):
        pass

    @abstractmethod
    def OverlapsBox(self, transform, size):
        pass

    @abstractmethod
    def ContainsPoint(self, point):
        pass

    @abstractmethod
    def Raycast(self, origin, direction, max_distance=math.inf):
        pass

    @abstractmethod
    def DrawGeometry(self):
        pass
