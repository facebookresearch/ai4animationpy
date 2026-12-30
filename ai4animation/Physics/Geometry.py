# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Scene geometry collection backed by a dynamic AABB tree."""

import math

from ai4animation.Math import Tensor, Transform

from .CollisionLayers import CollisionLayers
from .DynamicAABBTree import DynamicAABBTree


def CreateVector(value):
    """Copy one finite three-dimensional vector into the framework backend."""
    vector = Tensor.Create(value).reshape(-1)
    if vector.shape[0] != 3 or not all(math.isfinite(float(v)) for v in vector):
        raise ValueError("Expected a finite vector with three values.")
    return vector


def PrepareRay(origin, direction, max_distance):
    origin = CreateVector(origin)
    direction = CreateVector(direction)
    length = math.hypot(*(float(v) for v in direction))
    if length == 0.0:
        raise ValueError("Ray direction must be nonzero.")
    max_distance = float(max_distance)
    if math.isnan(max_distance) or max_distance < 0.0:
        raise ValueError("Maximum ray distance must be nonnegative.")
    return origin, direction / length, max_distance


class Geometry:
    def __init__(self, scene):
        self._Scene = scene
        self.Colliders = []
        self._Tree = DynamicAABBTree()
        self._Proxies = {}
        self._Order = {}
        self._NextOrder = 0
        self._EntityColliders = {}
        self._Dirty = set()

    def __len__(self):
        return len(self._Tree)

    def Register(self, collider):
        if collider in self._Order:
            return False
        self.Colliders.append(collider)
        self._Order[collider] = self._NextOrder
        self._NextOrder += 1
        self._EntityColliders.setdefault(collider.Entity, set()).add(collider)
        self._Dirty.add(collider)
        try:
            self.Flush()
        except Exception:
            self.Unregister(collider)
            raise
        return True

    def Unregister(self, collider):
        if collider not in self._Order:
            return False
        proxy = self._Proxies.pop(collider, None)
        if proxy is not None:
            self._Tree.DestroyProxy(proxy)
        self.Colliders.remove(collider)
        self._Order.pop(collider)
        self._Dirty.discard(collider)
        colliders = self._EntityColliders.get(collider.Entity)
        if colliders is not None:
            colliders.discard(collider)
            if not colliders:
                self._EntityColliders.pop(collider.Entity)
        return True

    def MarkDirty(self, entities):
        for entity in entities:
            self._Dirty.update(self._EntityColliders.get(entity, ()))

    def Flush(self):
        while self._Dirty:
            collider = self._Dirty.pop()
            if collider not in self._Order:
                continue
            proxy = self._Proxies.get(collider)
            bounds = collider.GetWorldBounds()
            if bounds is None:
                if proxy is not None:
                    self._Tree.DestroyProxy(proxy)
                    self._Proxies.pop(collider)
                continue
            minimum, maximum = bounds
            minimum = tuple(float(value) for value in minimum)
            maximum = tuple(float(value) for value in maximum)
            if proxy is None:
                self._Proxies[collider] = self._Tree.CreateProxy(
                    minimum, maximum, collider
                )
            else:
                self._Tree.MoveProxy(proxy, minimum, maximum)

    def QueryAABB(self, minimum, maximum):
        self.Flush()
        return sorted(
            self._Tree.QueryAABB(minimum, maximum),
            key=self._Order.__getitem__,
        )

    def QueryRay(self, origin, direction, max_distance):
        self.Flush()
        return self._Tree.QueryRay(origin, direction, max_distance)

    def Raycast(self, origin, direction, max_distance=float("inf"), layers=None):
        """Nearest enabled hit in world units; unknown layer names yield no hits."""
        origin, direction, max_distance = PrepareRay(origin, direction, max_distance)
        layer_mask = CollisionLayers.Mask(layers)
        if layer_mask == 0:
            return None
        closest = None
        closest_order = None
        for entry, collider in self.QueryRay(origin, direction, max_distance):
            if closest is not None and entry > closest.Distance:
                break
            if (
                not collider.Enabled
                or not CollisionLayers.Matches(collider.Layer, layer_mask)
                or not self._Scene.ContainsEntity(collider.Entity)
            ):
                continue
            hit = collider.Raycast(origin, direction, max_distance)
            if hit is None:
                continue
            order = self.GetOrder(collider)
            if (
                closest is None
                or hit.Distance < closest.Distance
                or (hit.Distance == closest.Distance and order < closest_order)
            ):
                closest = hit
                closest_order = order
        return closest

    def OverlapPoint(self, point, layers=None):
        """All enabled colliders containing the point, including boundaries."""
        point = CreateVector(point)
        layer_mask = CollisionLayers.Mask(layers)
        candidates = self.QueryAABB(point, point)
        return tuple(
            collider
            for collider in candidates
            if collider.Enabled
            and CollisionLayers.Matches(collider.Layer, layer_mask)
            and self._Scene.ContainsEntity(collider.Entity)
            and collider.ContainsPoint(point)
        )

    def OverlapBox(self, transform, size, layers=None):
        """All enabled colliders intersecting an oriented world-space box."""
        size = CreateVector(size)
        layer_mask = CollisionLayers.Mask(layers)
        if any(float(value) <= 0.0 for value in size):
            raise ValueError("Overlap box size must be positive on every axis.")
        query_half = 0.5 * Tensor.ToBackend(size, Tensor.GetBackend(transform))
        query_center = Transform.GetPosition(transform)
        bounds_half = Tensor.MatMul(
            Tensor.Abs(Transform.GetRotation(transform)), query_half
        )
        candidates = self.QueryAABB(
            query_center - bounds_half, query_center + bounds_half
        )
        return tuple(
            collider
            for collider in candidates
            if collider.Enabled
            and CollisionLayers.Matches(collider.Layer, layer_mask)
            and self._Scene.ContainsEntity(collider.Entity)
            and collider.OverlapsBox(transform, size)
        )

    def GetOrder(self, collider):
        return self._Order[collider]

    def Validate(self):
        return self._Tree.Validate()
