# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Module for computing bone contact labels based on velocity thresholds."""

from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Animation.TimeSeries import TimeSeries
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Tensor
from ai4animation.Modules.Module import Module


class ContactModule(Module):
    def __init__(
        self, motion: Motion, configs, proportional=False
    ) -> None:  # Each config is (bone_name, velocity_threshold).
        super().__init__(motion)

        for config in configs:
            if len(config) != 2:
                raise ValueError(
                    "ContactModule configs must contain "
                    "(bone_name, velocity_threshold)."
                )

        self.Configs = configs
        self.BoneNames = [config[0] for config in configs]
        self.BoneIndices = self.Motion.Hierarchy.GetBoneIndices(self.BoneNames)
        self.VelocityThresholds = [config[1] for config in configs]
        self.Proportional = proportional

    def Initialize(self):
        pass

    def GetName(self):
        return "Contact"

    def ComputeSeries(
        self,
        timestamp: float,
        timeseries: TimeSeries,
        mirrored: bool = False,
        scale=1.0,
    ):
        timestamps = timeseries.SimulateTimestamps(timestamp)
        instance = self.Series(
            timeseries,
            self.BoneNames,
            self.GetContacts(timestamps, mirrored=mirrored, scale=scale),
        )
        return instance

    def BuildSettings(self, canvas, editor):
        canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                lambda rectangle: self.DrawContacts(editor, rectangle),
                pos=(0.04, 0.042),
                size=(0.92, 0.054),
            )
        )

    def DrawContacts(self, editor, rectangle):
        self.ComputeSeries(
            editor.Timestamp,
            editor.TimeSeries,
            mirrored=editor.Mirror,
            scale=editor.Scale,
        ).GUI(rectangle.x, rectangle.y, rectangle.width, rectangle.height)

    def Draw(self, editor):
        timestamps = editor.TimeSeries.SimulateTimestamps(editor.Timestamp)
        positions = self.Motion.GetPositions(
            timestamps,
            self.BoneIndices,
            editor.Mirror,
            scale=editor.Scale,
        )
        self.ComputeSeries(
            editor.Timestamp,
            editor.TimeSeries,
            mirrored=editor.Mirror,
            scale=editor.Scale,
        ).Draw(positions)

    def GetContacts(
        self,
        timestamps,
        mirrored=False,
        scale=1.0,
    ):
        velocities = self.Motion.GetVelocities(
            timestamps,
            self.BoneIndices,
            mirrored,
            scale=scale,
        )
        velocities = Tensor.Norm(velocities, keepDim=False)
        if self.Proportional:
            lengths = self.Motion.GetBoneLengths(
                timestamps=timestamps,
                scale=scale,
            )
            scales = Tensor.Sum(lengths, axis=-2, keepDim=False)
        else:
            scales = 1
        return velocities < (self.VelocityThresholds * scales)

    class Series(TimeSeries):
        def __init__(self, timeSeries, names, values=None):
            super().__init__(timeSeries.Start, timeSeries.End, timeSeries.SampleCount)
            self.Names = names
            self.Values = (
                Tensor.Zeros((self.SampleCount, len(self.Names)))
                if values is None
                else values
            )

        def GUI(self, x=0.3, y=0.94, width=0.4, height=0.05):
            contacts = Tensor.SwapAxes(self.Values, 0, 1)
            colors = [
                [AI4Animation.Color.WHITE] * contacts.shape[1]
                for _ in range(contacts.shape[0])
            ]
            AI4Animation.GUI.BarPlot(
                x,
                y,
                width,
                height,
                contacts,
                label="Contacts",
                colors=colors,
            )

        def Draw(self, positions):
            if Tensor.GetBackend(positions) == Tensor.Backend.PyTorch:
                positions = Tensor.ToNumPy(positions)
            values = self.Values
            if Tensor.GetBackend(values) == Tensor.Backend.PyTorch:
                values = Tensor.ToNumPy(values)
            positions = positions.reshape(-1, 3)
            values = values.reshape(-1)
            for position, value in zip(positions, values):
                if value:
                    AI4Animation.Draw.Sphere(
                        position,
                        size=0.04,
                        color=Utility.Opacity(
                            AI4Animation.Color.GREEN,
                            Utility.Clamp(float(value), 0.0, 1.0),
                        ),
                    )
                else:
                    AI4Animation.Draw.Sphere(
                        position,
                        size=0.02,
                        color=Utility.Opacity(AI4Animation.Color.BLACK, 0.25),
                    )
