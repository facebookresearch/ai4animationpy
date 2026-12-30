# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Circular ground-height map sensor."""

import math

from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Sensor import _PositiveInteger, _PositiveVector, Sensor
from ai4animation.Math import Tensor, Vector3


class HeightMapSensor(Sensor):
    """Center-first concentric rings sampled along the sensor's local -Y axis."""

    def __init__(
        self,
        radius=1.0,
        rings=4,
        sectors=8,
        min_height=0.0,
        max_height=1.0,
    ):
        super().__init__()
        self.Radius = float(radius)
        self.Rings = _PositiveInteger(rings, "rings")
        self.Sectors = _PositiveInteger(sectors, "sectors")
        self.MinHeight = float(min_height)
        self.MaxHeight = float(max_height)
        if not math.isfinite(self.Radius) or self.Radius <= 0.0:
            raise ValueError("radius must be finite and positive.")
        if (
            not math.isfinite(self.MinHeight)
            or not math.isfinite(self.MaxHeight)
            or self.MinHeight >= self.MaxHeight
        ):
            raise ValueError("min_height must be less than max_height.")
        self.Layout = self.CreateLayout(self.Radius, self.Rings, self.Sectors)
        self.Values = Tensor.Zeros(self.Layout.shape[0])
        self.Hits = Tensor.Zeros(self.Layout.shape[0]) > 0.0

    @staticmethod
    def CreateLayout(radius, rings, sectors):
        """Center, then inner-to-outer rings starting at local +Z toward +X."""
        radius = float(radius)
        rings = _PositiveInteger(rings, "rings")
        sectors = _PositiveInteger(sectors, "sectors")
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be finite and positive.")
        points = [(0.0, 0.0, 0.0)]
        for ring in range(1, rings + 1):
            distance = radius * ring / rings
            for sector in range(sectors):
                angle = 2.0 * math.pi * sector / sectors
                points.append(
                    (
                        distance * math.sin(angle),
                        0.0,
                        distance * math.cos(angle),
                    )
                )
        return Tensor.Create(points)

    @staticmethod
    def Sample(scene, transform, scale, layout, min_height, max_height):
        """Return local heights and hit mask without using the global scene."""
        min_height, max_height = float(min_height), float(max_height)
        if (
            not math.isfinite(min_height)
            or not math.isfinite(max_height)
            or min_height >= max_height
        ):
            raise ValueError("min_height must be less than max_height.")
        backend = Tensor.GetBackend(transform)
        scale = Tensor.ToBackend(_PositiveVector(scale, "scale"), backend)
        layout = Tensor.ToBackend(layout, backend).reshape(-1, 3)
        origins = Tensor.Copy(layout) * scale
        origins[..., 1] = max_height * scale[1]
        origins = Vector3.PositionFrom(origins, transform)
        direction = Vector3.DirectionFrom(
            Tensor.ToBackend(Vector3.Create(0.0, -1.0, 0.0), backend),
            transform,
        )
        distance = (max_height - min_height) * float(scale[1])

        heights = []
        hits = []
        for origin in origins:
            hit = scene.Geometry.Raycast(origin, direction, distance)
            if hit is None:
                heights.append(0.0)
                hits.append(0.0)
                continue
            local_hit = Vector3.PositionTo(
                Tensor.ToBackend(hit.Point, backend), transform
            )
            heights.append(float(local_hit[1]) / float(scale[1]))
            hits.append(1.0)
        values = Tensor.ToBackend(Tensor.Create(heights), backend)
        mask = Tensor.ToBackend(Tensor.Create(hits), backend) > 0.0
        return values, mask

    def Update(self):
        self.Values, self.Hits = self.Sample(
            AI4Animation.Scene,
            self.Entity.GetTransform(),
            self.Entity.GetScale(),
            self.Layout,
            self.MinHeight,
            self.MaxHeight,
        )

    def Draw(self):
        app = AI4Animation
        if app.Draw is None or self.Entity is None:
            return
        transform = self.Entity.GetTransform()
        backend = Tensor.GetBackend(transform)
        scale = Tensor.ToBackend(
            _PositiveVector(self.Entity.GetScale(), "scale"), backend
        )
        layout = Tensor.ToBackend(self.Layout, backend)

        origins = Tensor.Copy(layout) * scale
        origins[..., 1] = self.MaxHeight * scale[1]
        origins = Vector3.PositionFrom(origins, transform)

        heights = Tensor.Copy(self.Values)
        heights[~self.Hits] = self.MinHeight
        endpoints = Tensor.Copy(layout) * scale
        endpoints[..., 1] = heights * scale[1]
        endpoints = Vector3.PositionFrom(endpoints, transform)

        app.Draw.Line(
            origins,
            endpoints,
            color=Utility.Opacity(app.Color.BLACK, 0.2),
        )
        size = 0.025 * min(float(v) for v in scale)
        app.Draw.Sphere(
            endpoints[self.Hits],
            size=size,
            color=Utility.Opacity(app.Color.GREEN, 0.8),
        )
        app.Draw.Sphere(
            endpoints[~self.Hits],
            size=size,
            color=Utility.Opacity(app.Color.RED, 0.5),
        )
