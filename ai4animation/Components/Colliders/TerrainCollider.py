# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Triangle surface collider component for terrain geometry."""

import math

import numpy as np
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Collider import Collider
from ai4animation.Math import Tensor, Transform
from ai4animation.Physics import CreateVector, PrepareRay, RaycastHit

_EPSILON = 1e-7
_MAX_DEBUG_TRIANGLES = 2000


class TerrainCollider(Collider):
    def __init__(
        self,
        vertices,
        triangles,
        center=(0.0, 0.0, 0.0),
        layer=None,
    ):
        vertices = np.asarray(vertices)
        triangles = np.asarray(triangles)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] == 0:
            raise ValueError("Mesh vertices must have shape (N, 3) and be nonempty.")
        if not np.issubdtype(vertices.dtype, np.number) or not np.all(
            np.isfinite(vertices)
        ):
            raise ValueError("Mesh vertices must be finite numbers.")
        if triangles.ndim == 1:
            if triangles.size % 3 != 0:
                raise ValueError(
                    "Flat mesh triangle indices must be divisible by three."
                )
            triangles = triangles.reshape(-1, 3)
        if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] == 0:
            raise ValueError("Mesh triangles must have shape (M, 3) and be nonempty.")
        if not np.issubdtype(triangles.dtype, np.integer):
            raise ValueError("Mesh triangle indices must be integers.")
        if np.any(triangles < 0) or np.any(triangles >= vertices.shape[0]):
            raise ValueError("Mesh triangle index is outside the vertex array.")

        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int64)
        points = vertices[triangles]
        area_vectors = np.cross(
            points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
        )
        valid = np.linalg.norm(area_vectors, axis=1) > _EPSILON
        if not np.any(valid):
            raise ValueError("Mesh must contain at least one nondegenerate triangle.")

        self.Vertices = vertices.copy()
        self.Triangles = triangles[valid].copy()
        self.Vertices.setflags(write=False)
        self.Triangles.setflags(write=False)
        super().__init__(center=center, shape=self.Shape.Terrain, layer=layer)

    def _WorldGeometry(self):
        resolved = self._WorldRoot()
        if resolved is None:
            return None
        root, scale = resolved
        scale = np.asarray(Tensor.ToBackend(scale, Tensor.Backend.NumPy), dtype=float)
        if np.any(~np.isfinite(scale)) or np.any(np.abs(scale) <= _EPSILON):
            return None
        rotation = np.asarray(
            Tensor.ToBackend(Transform.GetRotation(root), Tensor.Backend.NumPy),
            dtype=float,
        )
        position = np.asarray(
            Tensor.ToBackend(Transform.GetPosition(root), Tensor.Backend.NumPy),
            dtype=float,
        )
        vertices = (self.Vertices * scale) @ rotation.T + position
        return vertices, self.Triangles

    def GetWorldBounds(self):
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        vertices, _ = geometry
        return Tensor.Create(vertices.min(axis=0)), Tensor.Create(vertices.max(axis=0))

    def GetWorldCorners(self, padding=0.0):
        padding = float(padding)
        if not math.isfinite(padding) or padding < 0.0:
            raise ValueError("Corner padding must be finite and nonnegative.")
        bounds = self.GetWorldBounds()
        if bounds is None:
            return Tensor.Zeros(0, 3)
        minimum, maximum = (
            np.asarray(Tensor.ToBackend(value, Tensor.Backend.NumPy), dtype=float)
            for value in bounds
        )
        minimum -= padding
        maximum += padding
        return Tensor.Create(
            [
                (x, y, z)
                for z in (minimum[2], maximum[2])
                for y in (minimum[1], maximum[1])
                for x in (minimum[0], maximum[0])
            ]
        )

    @staticmethod
    def _TriangleOverlapsBox(triangle, half):
        triangle_minimum = triangle.min(axis=0)
        triangle_maximum = triangle.max(axis=0)
        if np.any(triangle_minimum > half + _EPSILON) or np.any(
            triangle_maximum < -half - _EPSILON
        ):
            return False

        edges = (
            triangle[1] - triangle[0],
            triangle[2] - triangle[1],
            triangle[0] - triangle[2],
        )
        axes = [np.cross(edges[0], edges[1])]
        box_axes = np.eye(3)
        axes.extend(box_axes)
        axes.extend(np.cross(edge, axis) for edge in edges for axis in box_axes)
        for axis in axes:
            if np.dot(axis, axis) <= _EPSILON * _EPSILON:
                continue
            projections = triangle @ axis
            radius = np.dot(half, np.abs(axis))
            if projections.min() > radius + _EPSILON:
                return False
            if projections.max() < -radius - _EPSILON:
                return False
        return True

    def OverlapsBox(self, transform, size):
        query = self._PrepareQueryBox(transform, size)
        if query is None:
            return False
        geometry = self._WorldGeometry()
        if geometry is None:
            return False
        query_root, query_half = query
        vertices, triangles = geometry
        center = np.asarray(
            Tensor.ToBackend(Transform.GetPosition(query_root), Tensor.Backend.NumPy),
            dtype=float,
        )
        rotation = np.asarray(
            Tensor.ToBackend(Transform.GetRotation(query_root), Tensor.Backend.NumPy),
            dtype=float,
        )
        half = np.asarray(
            Tensor.ToBackend(query_half, Tensor.Backend.NumPy), dtype=float
        )
        query_vertices = (vertices - center) @ rotation
        for triangle in query_vertices[triangles]:
            if self._TriangleOverlapsBox(triangle, half):
                return True
        return False

    def ContainsPoint(self, point):
        CreateVector(point)
        return False

    def Raycast(self, origin, direction, max_distance=math.inf):
        origin, direction, max_distance = PrepareRay(origin, direction, max_distance)
        geometry = self._WorldGeometry()
        if geometry is None:
            return None
        vertices, triangles = geometry
        origin = np.asarray(Tensor.ToBackend(origin, Tensor.Backend.NumPy), dtype=float)
        direction = np.asarray(
            Tensor.ToBackend(direction, Tensor.Backend.NumPy), dtype=float
        )
        points = vertices[triangles]
        edge1 = points[:, 1] - points[:, 0]
        edge2 = points[:, 2] - points[:, 0]
        pvec = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
        determinant = np.einsum("ij,ij->i", edge1, pvec)
        valid = np.abs(determinant) > _EPSILON
        inverse = np.zeros_like(determinant)
        inverse[valid] = 1.0 / determinant[valid]
        tvec = origin - points[:, 0]
        u = np.einsum("ij,ij->i", tvec, pvec) * inverse
        qvec = np.cross(tvec, edge1)
        v = np.einsum("j,ij->i", direction, qvec) * inverse
        distance = np.einsum("ij,ij->i", edge2, qvec) * inverse
        valid &= u >= -_EPSILON
        valid &= v >= -_EPSILON
        valid &= u + v <= 1.0 + _EPSILON
        valid &= distance >= 0.0
        valid &= distance <= max_distance
        if not np.any(valid):
            return None

        candidates = np.where(valid, distance, np.inf)
        index = int(np.argmin(candidates))
        hit_distance = float(distance[index])
        normal = np.cross(edge1[index], edge2[index])
        normal /= np.linalg.norm(normal)
        if np.dot(normal, direction) > 0.0:
            normal = -normal
        return RaycastHit(
            self,
            Tensor.Create(origin + direction * hit_distance),
            Tensor.Create(normal),
            hit_distance,
        )

    def DrawGeometry(self):
        app = AI4Animation
        if app.Draw is None:
            return
        geometry = self._WorldGeometry()
        if geometry is None:
            return
        vertices, triangles = geometry
        stride = max(1, math.ceil(triangles.shape[0] / _MAX_DEBUG_TRIANGLES))
        points = vertices[triangles[::stride]]
        starts = np.concatenate((points[:, 0], points[:, 1], points[:, 2]), axis=0)
        ends = np.concatenate((points[:, 1], points[:, 2], points[:, 0]), axis=0)
        app.Draw.Line(Tensor.Create(starts), Tensor.Create(ends), app.Color.CYAN)
