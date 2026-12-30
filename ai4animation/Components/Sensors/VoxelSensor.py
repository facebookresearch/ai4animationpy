# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Cubical voxel occupancy sensor."""

from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Sensor import _PositiveInteger, _PositiveVector, Sensor
from ai4animation.Math import Tensor, Transform, Vector3


class VoxelSensor(Sensor):
    """Cubical occupancy cells with C-order output and local Z varying fastest."""

    def __init__(self, size=(1.0, 1.0, 1.0), resolution=(8, 8, 8)):
        super().__init__()
        self.Size = _PositiveVector(size, "size")
        self.Resolution = tuple(
            _PositiveInteger(value, "resolution") for value in resolution
        )
        if len(self.Resolution) != 3:
            raise ValueError("resolution must contain three positive integers.")
        self.Layout, self.CellSize = self.CreateLayout(self.Size, self.Resolution)
        self.Values = Tensor.Zeros(*self.Resolution) > 0.0

    @staticmethod
    def CreateLayout(size, resolution):
        size = _PositiveVector(size, "size")
        resolution = tuple(
            _PositiveInteger(value, "resolution") for value in resolution
        )
        if len(resolution) != 3:
            raise ValueError("resolution must contain three positive integers.")
        cell_size = size / Tensor.Create(resolution)
        minimum = -0.5 * size + 0.5 * cell_size
        points = []
        for x in range(resolution[0]):
            for y in range(resolution[1]):
                for z in range(resolution[2]):
                    points.append(
                        tuple(
                            float(minimum[axis] + index * cell_size[axis])
                            for axis, index in enumerate((x, y, z))
                        )
                    )
        return Tensor.Create(points), cell_size

    @staticmethod
    def Sample(scene, transform, scale, layout, cell_size, resolution):
        """Return full-cell occupancy without using the global scene."""
        resolution = tuple(
            _PositiveInteger(value, "resolution") for value in resolution
        )
        if len(resolution) != 3:
            raise ValueError("resolution must contain three positive integers.")
        backend = Tensor.GetBackend(transform)
        scale = Tensor.ToBackend(_PositiveVector(scale, "scale"), backend)
        layout = Tensor.ToBackend(layout, backend).reshape(-1, 3)
        expected = resolution[0] * resolution[1] * resolution[2]
        if layout.shape[0] != expected:
            raise ValueError("layout size must match resolution capacity.")
        world_centers = Vector3.PositionFrom(layout * scale, transform)
        world_cell_size = (
            Tensor.ToBackend(_PositiveVector(cell_size, "cell_size"), backend) * scale
        )

        occupancy = []
        for center in world_centers:
            cell_transform = Tensor.Copy(transform)
            Transform.SetPosition(cell_transform, center)
            occupancy.append(
                float(bool(scene.Geometry.OverlapBox(cell_transform, world_cell_size)))
            )
        values = Tensor.ToBackend(Tensor.Create(occupancy), backend) > 0.0
        return values.reshape(resolution)

    def Update(self):
        self.Values = self.Sample(
            AI4Animation.Scene,
            self.Entity.GetTransform(),
            self.Entity.GetScale(),
            self.Layout,
            self.CellSize,
            self.Resolution,
        )
