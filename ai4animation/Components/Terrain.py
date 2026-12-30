# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Procedural rolling-hills terrain with matching rendering and collision."""

import math
from numbers import Integral

import numpy as np
import pyray as pr
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Colliders.TerrainCollider import TerrainCollider
from ai4animation.Components.Component import Component
from ai4animation.Components.MeshRenderer import MeshRenderer
from ai4animation.Math import Tensor
from raylib import ffi, MemAlloc, UnloadMesh, UploadMesh


class Terrain(Component):
    def __init__(
        self,
        seed=23456,
        extent=20.0,
        spacing=0.5,
        amplitude=1.5,
        frequency=0.22,
        octaves=4,
        lacunarity=2.0,
        persistence=0.5,
    ):
        parameters = (extent, spacing, amplitude, frequency, lacunarity, persistence)
        if not all(math.isfinite(value) for value in parameters):
            raise ValueError("Terrain parameters must be finite.")
        if extent <= 0.0 or spacing <= 0.0:
            raise ValueError("extent and spacing must be positive")
        if amplitude < 0.0 or frequency <= 0.0:
            raise ValueError("amplitude must be non-negative and frequency positive")
        if not isinstance(seed, Integral) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if (
            not isinstance(octaves, Integral)
            or isinstance(octaves, bool)
            or octaves <= 0
            or lacunarity <= 0.0
            or persistence <= 0.0
        ):
            raise ValueError(
                "octaves must be a positive integer; lacunarity and persistence must be positive"
            )
        ratio = extent / spacing
        if not math.isfinite(ratio):
            raise ValueError("terrain mesh exceeds the uint16 vertex limit")
        self._CellCount = max(1, int(round(ratio)))
        if (self._CellCount + 1) ** 2 > 65535:
            raise ValueError("terrain mesh exceeds the uint16 vertex limit")

        self.Seed = int(seed)
        self.Extent = extent
        self.Spacing = spacing
        self.Amplitude = amplitude
        self.Frequency = frequency
        self.Octaves = int(octaves)
        self.Lacunarity = lacunarity
        self.Persistence = persistence
        self.RenderVertices = None
        self.Triangles = None
        self.Normals = None
        self.Texcoords = None
        self.Collider = None
        self.Renderer = None
        self._Model = None
        self._Pipeline = None
        self._Enabled = True
        self._Destroyed = False

    @property
    def Enabled(self):
        return self._Enabled

    @Enabled.setter
    def Enabled(self, value):
        self._Enabled = bool(value)
        if self.Collider is not None:
            self.Collider.Enabled = self._Enabled
        self._SyncRenderer()

    def Start(self):
        if self._Destroyed:
            raise ValueError("Destroyed terrain cannot be attached again.")
        if self.Collider is not None:
            return
        if self.Entity is None:
            raise ValueError("Terrain must be attached to an entity.")
        for component_type in (TerrainCollider, MeshRenderer):
            if component_type in self.Entity.Components:
                raise ValueError(
                    "Terrain requires an entity without a TerrainCollider or MeshRenderer."
                )
        self._BuildGeometry()
        self.Collider = TerrainCollider(
            self.RenderVertices.reshape(-1, 3), self.Triangles, layer="Ground"
        )
        self.Collider.Enabled = self.Enabled
        try:
            if self.Entity.AddComponent(self.Collider) is None:
                raise ValueError("Could not attach the terrain collider.")
        except Exception:
            self.Destroy()
            raise

    def Standalone(self):
        if self._Destroyed or self._Model is not None:
            return
        if (
            getattr(AI4Animation, "Standalone", None) is None
            or not pr.is_window_ready()
        ):
            return
        if self.Collider is None:
            raise ValueError("Terrain must be attached before creating its renderer.")
        if MeshRenderer in self.Entity.Components:
            raise ValueError("Terrain requires an entity without a MeshRenderer.")
        try:
            self._Pipeline = AI4Animation.Standalone.RenderPipeline
            self._Model = self._CreateModel()
            self.Renderer = MeshRenderer(self._Model)
            if self.Entity.AddComponent(self.Renderer) is None:
                raise ValueError("Could not attach the terrain renderer.")
            self._SyncRenderer()
        except Exception:
            self.Destroy()
            raise

    def _SyncRenderer(self):
        if self.Renderer is None or self._Model is None:
            return
        self.Renderer.Enabled = self.Enabled
        if self.Enabled:
            if not self._Pipeline.HasModel(self._Model):
                self.Renderer.Model = self._Pipeline.RegisterModel(
                    self.Entity.Name, self._Model, None
                )
            self.Renderer.Model.color = pr.Color(92, 140, 61, 255)
            self.Renderer.Update()
        elif self._Pipeline.HasModel(self._Model):
            self._Pipeline.UnregisterModel(self._Model)

    def Destroy(self):
        if self._Destroyed:
            return
        self._Destroyed = True
        self._Enabled = False
        if self.Collider is not None:
            self.Collider.Enabled = False
            self.Collider.Destroy()
        if self.Renderer is not None:
            self.Renderer.Enabled = False
        if self._Model is not None:
            if self._Pipeline.HasModel(self._Model):
                self._Pipeline.UnregisterModel(self._Model)
            model, self._Model = self._Model, None
            pr.unload_model(model)
        self.Collider = None
        self.Renderer = None
        self._Pipeline = None

    def HeightBatch(self, x, z):
        """Return world-space surface heights, with NaN for rays that miss."""
        x, z = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(z, dtype=np.float64)
        )
        heights = np.full(x.shape, np.nan, dtype=np.float64)
        if self._Destroyed or not self.Enabled or self.Collider is None or x.size == 0:
            return heights
        bounds = self.Collider.GetWorldBounds()
        if bounds is None:
            return heights
        minimum, maximum = (
            np.asarray(Tensor.ToBackend(value, Tensor.Backend.NumPy), dtype=float)
            for value in bounds
        )
        candidates = (
            np.isfinite(x)
            & np.isfinite(z)
            & (x >= minimum[0] - 1e-7)
            & (x <= maximum[0] + 1e-7)
            & (z >= minimum[2] - 1e-7)
            & (z <= maximum[2] + 1e-7)
        )
        # Query the collision triangles, including the entity's rotation and scale.
        origin_y = float(maximum[1]) + 1.0
        distance = float(maximum[1] - minimum[1]) + 2.0
        for index in np.flatnonzero(candidates):
            hit = self.Collider.Raycast(
                (float(x.flat[index]), origin_y, float(z.flat[index])),
                (0.0, -1.0, 0.0),
                distance,
            )
            if hit is not None:
                heights.flat[index] = float(hit.Point[1])
        return heights

    def Height(self, x, z):
        """Return a scalar world height, or None when the ray misses."""
        height = self.HeightBatch(x, z)
        if height.ndim != 0:
            return height
        return float(height) if np.isfinite(height) else None

    @staticmethod
    def _Hash(x, z, seed):
        value = np.sin(x * 127.1 + z * 311.7 + seed * 0.017) * 43758.5453
        fraction = value - np.floor(value)
        return 2.0 * fraction - 1.0

    @classmethod
    def _ValueNoise(cls, x, z, seed):
        x0, z0 = np.floor(x), np.floor(z)
        tx, tz = x - x0, z - z0
        sx, sz = tx * tx * (3.0 - 2.0 * tx), tz * tz * (3.0 - 2.0 * tz)
        n00 = cls._Hash(x0, z0, seed)
        n10 = cls._Hash(x0 + 1.0, z0, seed)
        n01 = cls._Hash(x0, z0 + 1.0, seed)
        n11 = cls._Hash(x0 + 1.0, z0 + 1.0, seed)
        nx0, nx1 = n00 + sx * (n10 - n00), n01 + sx * (n11 - n01)
        return nx0 + sz * (nx1 - nx0)

    def _NoiseBatch(self, x, z):
        values = np.zeros_like(x)
        weight, weight_sum, frequency = 1.0, 0.0, self.Frequency
        for octave in range(self.Octaves):
            values += weight * self._ValueNoise(
                x * frequency, z * frequency, self.Seed + 1013 * octave
            )
            weight_sum += weight
            weight *= self.Persistence
            frequency *= self.Lacunarity
        normalized = np.clip(0.5 + 0.5 * values / weight_sum, 0.0, 1.0)
        return self.Amplitude * normalized

    def _BuildGeometry(self):
        coordinates = np.linspace(
            -self.Extent / 2.0, self.Extent / 2.0, self._CellCount + 1
        )
        x, z = np.meshgrid(coordinates, coordinates)
        y = self._NoiseBatch(x, z)
        self.RenderVertices = np.stack((x, y, z), axis=-1).astype(np.float32)
        if not np.isfinite(self.RenderVertices).all():
            raise ValueError("Terrain vertices must be finite float32 values.")
        slope_z, slope_x = np.gradient(y, coordinates, coordinates)
        normals = np.stack((-slope_x, np.ones_like(y), -slope_z), axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        self.Normals = normals.astype(np.float32)
        grid = np.arange((self._CellCount + 1) ** 2).reshape(
            self._CellCount + 1, self._CellCount + 1
        )
        a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
        self.Triangles = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
        u, v = np.meshgrid(
            np.linspace(0.0, 1.0, self._CellCount + 1),
            np.linspace(0.0, 1.0, self._CellCount + 1),
        )
        self.Texcoords = np.stack((u, v), axis=-1).astype(np.float32)

    def _CreateModel(self):
        mesh = pr.Mesh()
        mesh.vertexCount = self.RenderVertices.shape[0] * self.RenderVertices.shape[1]
        mesh.triangleCount = self.Triangles.shape[0]
        buffers = (
            ("vertices", "float *", self.RenderVertices),
            ("normals", "float *", self.Normals),
            ("texcoords", "float *", self.Texcoords),
            ("indices", "unsigned short *", self.Triangles.astype(np.uint16)),
        )
        try:
            # The model's native unload owns these buffers; never give it Python memory.
            for name, pointer_type, values in buffers:
                pointer = MemAlloc(values.nbytes)
                if pointer == ffi.NULL:
                    raise MemoryError("Could not allocate terrain mesh memory.")
                setattr(mesh, name, ffi.cast(pointer_type, pointer))
                ffi.memmove(getattr(mesh, name), ffi.from_buffer(values), values.nbytes)
            UploadMesh(ffi.addressof(mesh), False)
            return pr.load_model_from_mesh(mesh)
        except Exception:
            UnloadMesh(mesh)
            raise
