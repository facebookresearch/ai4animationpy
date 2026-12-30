# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from dataclasses import dataclass
from enum import Enum

import numpy as np
from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Animation.TimeSeries import TimeSeries
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Rotation, Tensor, Transform, Vector3
from ai4animation.Modules.Module import Module

MaxSmoothing = 1.0
MAX_NOISE = 0.025
MAX_SHIFT = 0.5


class RootModule(Module):
    class Topology:
        @dataclass(frozen=True)
        class Biped:
            Hip: str | int
            LeftHip: str | int
            RightHip: str | int
            LeftShoulder: str | int
            RightShoulder: str | int

        @dataclass(frozen=True)
        class Quadruped:
            Hip: str | int
            Neck: str | int

    class Reference(Enum):
        GROUND = "ground"
        CENTER = "center"

    def __init__(
        self,
        motion: Motion,
        topology: Topology.Biped | Topology.Quadruped,
        reference=Reference.GROUND,
    ) -> None:
        super().__init__(motion)
        self.RootTopology = topology
        self.Reference = reference

        if isinstance(topology, RootModule.Topology.Biped):
            bones = [
                topology.Hip,
                topology.LeftHip,
                topology.RightHip,
                topology.LeftShoulder,
                topology.RightShoulder,
            ]
        elif isinstance(topology, RootModule.Topology.Quadruped):
            bones = [topology.Hip, topology.Neck]
        else:
            raise TypeError("Expected a Biped or Quadruped root topology")
        self.BoneIndices = motion.Hierarchy.GetBoneIndices(bones)

    def GetName(self):
        return "Root"

    def ComputeSeries(
        self,
        timestamp: float,
        timeseries: TimeSeries,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        timestamps = timeseries.SimulateTimestamps(timestamp)
        transforms, velocities, angular_velocities = (
            self.GetTransformsAndVelocitiesAndAngularVelocities(
                timestamps,
                mirrored=mirrored,
                scale=scale,
                smoothing=smoothing,
                noise=noise,
            )
        )
        instance = self.Series(
            timeseries,
            transforms,
            velocities,
            angular_velocities,
        )
        return instance

    def GetTransforms(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return self.Compute(timestamps, mirrored, smoothing, scale=scale, noise=noise)

    def GetPositions(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        positions = self.Motion.GetPositions(
            timestamps=timestamps,
            bones=self.BoneIndices[0],
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        return self._ProjectPosition(positions)

    def GetRotations(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return Transform.GetRotation(
            self.GetTransforms(
                timestamps,
                mirrored=mirrored,
                scale=scale,
                smoothing=smoothing,
                noise=noise,
            )
        )

    def GetVelocities(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        t_previous = Tensor.Clamp(
            timestamps - self.Motion.DeltaTime,
            0.0,
            self.Motion.TotalTime - self.Motion.DeltaTime,
        )
        t_current = Tensor.Clamp(
            timestamps, self.Motion.DeltaTime, self.Motion.TotalTime
        )
        pos_previous = self.GetPositions(
            t_previous,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        pos_current = self.GetPositions(
            t_current,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        return (pos_current - pos_previous) / self.Motion.DeltaTime

    def GetTransformsAndVelocities(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        t_previous = Tensor.Clamp(
            timestamps - self.Motion.DeltaTime,
            0.0,
            self.Motion.TotalTime - self.Motion.DeltaTime,
        )
        t_current = Tensor.Clamp(
            timestamps, self.Motion.DeltaTime, self.Motion.TotalTime
        )
        sample_times = Tensor.Stack([timestamps, t_previous, t_current], axis=0)
        transforms, previous, current = self.GetTransforms(
            sample_times,
            mirrored=mirrored,
            scale=scale if np.isscalar(scale) else Tensor.Unsqueeze(scale, 0),
            smoothing=smoothing,
            noise=noise,
        )
        velocities = (
            Transform.GetPosition(current) - Transform.GetPosition(previous)
        ) / self.Motion.DeltaTime
        return transforms, velocities

    def GetTransformsAndVelocitiesAndAngularVelocities(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        t_previous = Tensor.Clamp(
            timestamps - self.Motion.DeltaTime,
            0.0,
            self.Motion.TotalTime - self.Motion.DeltaTime,
        )
        t_current = Tensor.Clamp(
            timestamps, self.Motion.DeltaTime, self.Motion.TotalTime
        )
        sample_times = Tensor.Stack([timestamps, t_previous, t_current], axis=0)
        transforms, previous, current = self.GetTransforms(
            sample_times,
            mirrored=mirrored,
            scale=scale if np.isscalar(scale) else Tensor.Unsqueeze(scale, 0),
            smoothing=smoothing,
            noise=noise,
        )
        velocities = (
            Transform.GetPosition(current) - Transform.GetPosition(previous)
        ) / self.Motion.DeltaTime
        angular_velocities = (
            Vector3.SignedAngle(
                Transform.GetAxisZ(previous),
                Transform.GetAxisZ(current),
                Vector3.Y,
            )
            / self.Motion.DeltaTime
        )
        return transforms, velocities, angular_velocities

    def GetAngularVelocities(
        self,
        timestamps,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        t_previous = Tensor.Clamp(
            timestamps - self.Motion.DeltaTime,
            0.0,
            self.Motion.TotalTime - self.Motion.DeltaTime,
        )
        t_current = Tensor.Clamp(
            timestamps, self.Motion.DeltaTime, self.Motion.TotalTime
        )
        direction_previous = Rotation.GetAxisZ(
            self.GetRotations(
                t_previous,
                mirrored=mirrored,
                scale=scale,
                smoothing=smoothing,
                noise=noise,
            )
        )
        direction_current = Rotation.GetAxisZ(
            self.GetRotations(
                t_current,
                mirrored=mirrored,
                scale=scale,
                smoothing=smoothing,
                noise=noise,
            )
        )
        return (
            Vector3.SignedAngle(direction_previous, direction_current, Vector3.Y)
            / self.Motion.DeltaTime
        )

    # Returns (vX, angular velocity, vZ).
    def GetDeltaVectors(
        self,
        timestamps=None,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
    ):
        t_previous = Tensor.Clamp(
            timestamps - self.Motion.DeltaTime,
            0.0,
            self.Motion.TotalTime - self.Motion.DeltaTime,
        )
        t_current = Tensor.Clamp(
            timestamps,
            self.Motion.DeltaTime,
            self.Motion.TotalTime,
        )
        previous = self.GetTransforms(
            t_previous, mirrored=mirrored, scale=scale, smoothing=smoothing
        )
        current = self.GetTransforms(
            t_current, mirrored=mirrored, scale=scale, smoothing=smoothing
        )
        delta = Transform.TransformationTo(current, previous)
        pos = Transform.GetPosition(delta)
        rot = Transform.GetRotation(delta)
        x = pos[..., 0]
        z = pos[..., 2]
        angle = Vector3.SignedAngle(Vector3.Z, Rotation.GetAxisZ(rot), Vector3.Y)
        return Tensor.Stack((x, angle, z), -1) / self.Motion.DeltaTime

    def _ProjectPosition(self, position):
        if self.Reference == RootModule.Reference.GROUND:
            grounded = Tensor.Copy(position)
            grounded[..., 1] = 0.0
            return grounded
        return position

    def Compute(
        self,
        timestamps,
        mirrored=False,
        smoothing=0.0,
        scale=1.0,
        noise=0.0,
    ):
        bone_positions = self.Motion.GetPositions(
            timestamps=timestamps,
            bones=self.BoneIndices,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        hip_pos = bone_positions[..., 0, :]
        root_positions = self._ProjectPosition(hip_pos)

        # root rotations
        up_batch = Tensor.ZerosLike(hip_pos)
        up_batch[..., 1] = 1.0

        if isinstance(self.RootTopology, RootModule.Topology.Quadruped):
            forward_batch = bone_positions[..., 1, :] - hip_pos
        elif isinstance(self.RootTopology, RootModule.Topology.Biped):
            leftHip = bone_positions[..., 1, :]
            rightHip = bone_positions[..., 2, :]
            leftShoulder = bone_positions[..., 3, :]
            rightShoulder = bone_positions[..., 4, :]
            hip_batch = leftHip - rightHip
            shoulder_batch = leftShoulder - rightShoulder

            # Project on horizontal plane: v - (v·up)up
            hip_dot_up = Tensor.Unsqueeze(Tensor.Dot(hip_batch, up_batch), -1)
            hip_batch_projected = hip_batch - hip_dot_up * up_batch
            hip_batch_normalized = Tensor.Normalize(hip_batch_projected)
            shoulder_dot_up = Tensor.Unsqueeze(Tensor.Dot(shoulder_batch, up_batch), -1)
            shoulder_batch_projected = shoulder_batch - shoulder_dot_up * up_batch
            shoulder_batch_normalized = Tensor.Normalize(shoulder_batch_projected)

            averaged_batch = (hip_batch_normalized + shoulder_batch_normalized) * 0.5
            averaged_batch_normalized = Tensor.Normalize(averaged_batch)

            forward_batch = Tensor.Cross(averaged_batch_normalized, up_batch)

        # Project forward on horizontal plane and normalize
        forward_dot_up = Tensor.Unsqueeze(Tensor.Dot(forward_batch, up_batch), -1)
        forward_batch = forward_batch - forward_dot_up * up_batch
        forward_batch = Tensor.Normalize(forward_batch)

        root_rotations = Rotation.Look(forward_batch, up_batch)

        return Transform.TR(root_positions, root_rotations)

    def Callback(self, editor):
        if editor.Actor:
            editor.Actor.Skeleton.Root = self.GetTransforms(
                editor.Timestamp,
                mirrored=editor.Mirror,
                scale=editor.Scale,
            )

    def BuildSettings(self, canvas, editor):
        slider = AI4Animation.GUI.Slider
        button = AI4Animation.GUI.Button
        fill = AI4Animation.Color.GetColor(0.56, 0.88, 0.97)
        self.SmoothingSlider = canvas.AddItem(
            slider(
                pos=(0.04, 0.042),
                size=(0.69, 0.032),
                value=0.0,
                min=0.0,
                max=MaxSmoothing,
                label="Smoothing Blend",
                fill_color=fill,
            )
        )
        self.Button_SmoothRandomize = canvas.AddItem(
            button(pos=(0.75, 0.042), size=(0.21, 0.032), label="Random", state=False)
        )
        self.Slider_ShiftAmount = canvas.AddItem(
            slider(
                pos=(0.04, 0.087),
                size=(0.69, 0.032),
                value=0.0,
                min=0.0,
                max=MAX_SHIFT,
                label="Shift Amount",
                fill_color=fill,
            )
        )
        self.Button_ShiftRandomize = canvas.AddItem(
            button(pos=(0.75, 0.087), size=(0.21, 0.032), label="Random", state=False)
        )
        self.Slider_NoiseAmount = canvas.AddItem(
            slider(
                pos=(0.04, 0.132),
                size=(0.69, 0.032),
                value=0.0,
                min=0.0,
                max=MAX_NOISE,
                label="Noise Amount",
                fill_color=fill,
            )
        )
        self.Button_NoiseRandomize = canvas.AddItem(
            button(pos=(0.75, 0.132), size=(0.21, 0.032), label="Random", state=False)
        )

    def Draw(self, editor):
        if self.Button_SmoothRandomize.Active:
            self.SmoothingSlider.SetValue(
                Tensor.RandomUniform(min=0.0, max=MaxSmoothing)
            )
        if self.Button_ShiftRandomize.Active:
            self.Slider_ShiftAmount.SetValue(
                Tensor.RandomUniform(min=0.0, max=MAX_SHIFT)
            )
        if self.Button_NoiseRandomize.Active:
            self.Slider_NoiseAmount.SetValue(
                Tensor.RandomUniform(min=0.0, max=MAX_NOISE)
            )

        smoothing = self.SmoothingSlider.GetValue()
        shift = self.Slider_ShiftAmount.GetValue()
        noise = self.Slider_NoiseAmount.GetValue()
        self.ComputeSeries(
            editor.Timestamp,
            TimeSeries(shift, MAX_SHIFT, editor.TimeSeries.SampleCount),
            mirrored=editor.Mirror,
            scale=editor.Scale,
            smoothing=smoothing,
            noise=noise,
        ).Draw()

    class Series(TimeSeries):
        def __init__(
            self,
            timeSeries,
            transforms=None,
            velocities=None,
            angular_velocities=None,
        ):
            super().__init__(timeSeries.Start, timeSeries.End, timeSeries.SampleCount)

            self.Transforms = (
                Transform.Identity(self.SampleCount)
                if transforms is None
                else transforms
            )
            self.Velocities = (
                Vector3.Zero(self.SampleCount) if velocities is None else velocities
            )
            self.AngularVelocities = (
                Tensor.Zeros(
                    self.SampleCount, backend=Tensor.GetBackend(self.Transforms)
                )
                if angular_velocities is None
                else angular_velocities
            )

        def Draw(
            self,
            start=None,
            end=None,
            drawPositions=True,
            drawDirections=True,
            drawVelocities=True,
            drawAngularVelocities=True,
            positionColor=None,
            directionColor=None,
            velocityColor=None,
            angularVelocityColor=None,
        ):
            start = 0 if start is None else start
            end = self.SampleCount if end is None else end

            positionColor = (
                AI4Animation.Color.BLACK if positionColor is None else positionColor
            )
            directionColor = Utility.Opacity(
                AI4Animation.Color.ORANGE if directionColor is None else directionColor,
                0.5,
            )
            velocityColor = Utility.Opacity(
                AI4Animation.Color.GREEN if velocityColor is None else velocityColor,
                0.1,
            )
            angularVelocityColor = Utility.Opacity(
                AI4Animation.Color.BLUE
                if angularVelocityColor is None
                else angularVelocityColor,
                0.25,
            )

            positions = Transform.GetPosition(self.Transforms[start:end])
            directions = Transform.GetAxisZ(self.Transforms[start:end])
            velocities = self.Velocities[start:end]
            angular_velocities = self.AngularVelocities[start:end]
            if drawVelocities:
                AI4Animation.Draw.Vector(
                    positions, velocities, 0.05, color=velocityColor
                )
            if drawAngularVelocities:
                angular_vectors = Tensor.Unsqueeze(
                    angular_velocities / 180.0, -1
                ) * Vector3.Cross(Vector3.Y, directions)
                AI4Animation.Draw.Vector(
                    positions, angular_vectors, 0.025, color=angularVelocityColor
                )
            AI4Animation.Draw.LineStrip(positions, color=positionColor)
            if drawPositions:
                AI4Animation.Draw.Sphere(positions, size=0.025, color=positionColor)
            if drawDirections:
                AI4Animation.Draw.Cylinder(
                    positions,
                    positions + 0.25 * directions,
                    0.025,
                    0,
                    1,
                    color=directionColor,
                )

        def SetPosition(self, value, index):
            Transform.SetPosition(self.Transforms, value, index)

        def GetPosition(self, index):
            return Transform.GetPosition(self.Transforms, index)

        def SetDirection(self, value, index):
            Transform.SetRotation(self.Transforms, Rotation.LookPlanar(value), index)

        def GetDirection(self, index):
            return Transform.GetAxisZ(self.Transforms, index)

        def SetVelocity(self, value, index):
            Vector3.SetVector(self.Velocities, value, index)

        def GetVelocity(self, index):
            return Vector3.GetVector(self.Velocities, index)

        def SetAngularVelocity(self, value, index):
            self.AngularVelocities[index] = value

        def GetAngularVelocity(self, index):
            return self.AngularVelocities[index]

        def GetLength(self):
            prev = Transform.GetPosition(self.Transforms)[..., :-1, :]
            next = Transform.GetPosition(self.Transforms)[..., 1:, :]
            length = Tensor.Sum(Tensor.Norm(next - prev, keepDim=False))
            return length

        def ClampDistance(self, pivot, distance):
            for index in range(self.SampleCount):
                offset = self.GetPosition(index) - pivot
                horizontal = Vector3.Create(offset[0], 0, offset[2])
                if Vector3.Length(horizontal) > distance:
                    horizontal = distance * Vector3.Normalize(horizontal)
                    self.SetPosition(
                        pivot + Vector3.Create(horizontal[0], offset[1], horizontal[2]),
                        index,
                    )

        def Control(
            self,
            position,
            direction,
            velocity,
            deltaTime,
            moveSensitivty=10.0,
            turnSensitivity=10.0,
        ):
            pivot = 0
            current_direction = self.GetDirection(pivot)
            direction = Vector3.Normalize(direction)
            if Vector3.Length(direction) == 0.0:
                if Vector3.Length(velocity) != 0.0:
                    direction = Vector3.Normalize(velocity)
                else:
                    direction = current_direction
            self.SetVelocity(
                Vector3.LerpDt(
                    self.GetVelocity(pivot), velocity, deltaTime, moveSensitivty
                ),
                pivot,
            )
            self.SetPosition(position + self.GetVelocity(pivot) * deltaTime, pivot)
            next_direction = Vector3.SlerpDt(
                current_direction, direction, deltaTime, turnSensitivity
            )
            angular_velocity = (
                Vector3.SignedAngle(current_direction, next_direction, Vector3.Y)
                / deltaTime
                if deltaTime > 0.0
                else 0.0
            )
            self.SetAngularVelocity(angular_velocity, pivot)
            self.SetDirection(next_direction, pivot)

            for index in range(pivot + 1, self.SampleCount):
                ratio = Utility.Ratio(index, pivot, self.SampleCount - 1)
                self.SetVelocity(
                    Vector3.LerpDt(
                        self.GetVelocity(index - 1),
                        velocity,
                        self.DeltaTime,
                        ratio * moveSensitivty,
                    ),
                    index,
                )
                self.SetPosition(
                    self.GetPosition(index - 1)
                    + self.GetVelocity(index) * self.DeltaTime,
                    index,
                )
                next_direction = Vector3.Slerp(
                    self.GetDirection(pivot), direction, ratio
                )
                self.SetAngularVelocity(
                    Vector3.SignedAngle(
                        self.GetDirection(index - 1), next_direction, Vector3.Y
                    )
                    / self.DeltaTime,
                    index,
                )
                self.SetDirection(next_direction, index)
