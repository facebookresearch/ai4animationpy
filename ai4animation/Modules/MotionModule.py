# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Module for extracting per-bone motion features (positions, rotations, velocities)."""

from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Animation.TimeSeries import TimeSeries
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Rotation, Tensor, Transform, Vector3
from ai4animation.Modules.Module import Module

MaxSmoothing = 1.0
MinShift = 0.0
MaxShift = 0.5
MaxNoise = 0.025


class MotionModule(Module):
    def __init__(self, motion: Motion) -> None:
        super().__init__(motion)

    def Initialize(self):
        pass

    def GetName(self):
        return "Motion"

    def ComputeSeries(
        self,
        timestamp: float,
        bones: list[str],
        timeseries: TimeSeries,
        mirrored: bool = False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        timestamps = timeseries.SimulateTimestamps(timestamp)
        transforms, velocities = self.GetTransformsAndVelocities(
            timestamps,
            bones,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        instance = self.Series(timeseries, bones, transforms, velocities)
        return instance

    def GetTransforms(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return self.Motion.GetTransforms(
            timestamps,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )

    def GetPositions(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return self.Motion.GetPositions(
            timestamps,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )

    def GetRotations(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return self.Motion.GetRotations(
            timestamps,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )

    def GetVelocities(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        _, velocities = self.GetTransformsAndVelocities(
            timestamps,
            bones,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        return velocities

    def GetTransformsAndVelocities(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
        noise: float = 0.0,
    ):
        return self.Motion.GetTransformsAndVelocities(
            timestamps,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )

    @staticmethod
    def ConnectionWeights(curves, axis, weight, power):
        if power <= 0.0:
            raise ValueError("connection falloff power must be positive")
        falloff = Tensor.LinSpace(1.0, 0.0, curves.shape[axis])
        return weight * Tensor.Pow(falloff, power)

    @staticmethod
    def ConnectTransforms(curves, source, target, axis, weight=1.0, power=1.0):
        T = MotionModule.ConnectPositions(
            Transform.GetPosition(curves),
            Transform.GetPosition(source),
            Transform.GetPosition(target),
            axis + 1,
            weight,
            power,
        )
        R = MotionModule.ConnectRotations(
            Transform.GetRotation(curves),
            Transform.GetRotation(source),
            Transform.GetRotation(target),
            axis,
            weight,
            power,
        )
        return Transform.TR(T, R)

    @staticmethod
    def ConnectPositions(curves, source, target, axis, weight=1.0, power=1.0):
        source = Tensor.Unsqueeze(source, axis)
        target = Tensor.Unsqueeze(target, axis)
        weights = MotionModule.ConnectionWeights(curves, axis, weight, power)
        T = target - source
        shape = [1] * T.ndim
        shape[axis] = -1
        weights = weights.reshape(shape)
        T = Vector3.Lerp(Vector3.Zero(), T, weights)
        T = curves + T
        return T

    @staticmethod
    def ConnectRotations(curves, source, target, axis, weight=1.0, power=1.0):
        source = Tensor.Unsqueeze(source, axis)
        target = Tensor.Unsqueeze(target, axis)
        weights = MotionModule.ConnectionWeights(curves, axis, weight, power)
        R = Rotation.RotationTo(target, source)
        shape = [1] * R.ndim
        shape[axis] = -1
        weights = weights.reshape(shape)
        R = Rotation.Slerp(Rotation.Identity(), R, weights)
        R = Rotation.RotationFrom(R, curves)
        return R

    def BuildSettings(self, canvas, editor):
        slider = AI4Animation.GUI.Slider
        button = AI4Animation.GUI.Button
        fill = AI4Animation.Color.GetColor(0.56, 0.88, 0.97)
        smoothRow, shiftRow, noiseRow, boundsRow = 0.04, 0.073, 0.106, 0.139
        height = 0.025
        self.SmoothingSlider = canvas.AddItem(
            slider(
                pos=(0.04, smoothRow),
                size=(0.69, height),
                value=0.0,
                min=0.0,
                max=MaxSmoothing,
                label="Smoothing Blend",
                fill_color=fill,
            )
        )
        self.SmoothRandomizeButton = canvas.AddItem(
            button(
                pos=(0.75, smoothRow), size=(0.21, height), label="Random", state=False
            )
        )
        self.MinShiftSlider = canvas.AddItem(
            slider(
                pos=(0.04, shiftRow),
                size=(0.335, height),
                value=MinShift,
                min=MinShift,
                max=MaxShift,
                label="Min Shift",
                fill_color=fill,
            )
        )
        self.MaxShiftSlider = canvas.AddItem(
            slider(
                pos=(0.395, shiftRow),
                size=(0.335, height),
                value=MaxShift,
                min=MinShift,
                max=MaxShift,
                label="Max Shift",
                fill_color=fill,
            )
        )
        self.ShiftRandomizeButton = canvas.AddItem(
            button(
                pos=(0.75, shiftRow), size=(0.21, height), label="Random", state=False
            )
        )
        self.NoiseAmountSlider = canvas.AddItem(
            slider(
                pos=(0.04, noiseRow),
                size=(0.69, height),
                value=0.0,
                min=0.0,
                max=MaxNoise,
                label="Noise Amount",
                fill_color=fill,
            )
        )
        self.NoiseRandomizeButton = canvas.AddItem(
            button(
                pos=(0.75, noiseRow), size=(0.21, height), label="Random", state=False
            )
        )
        self.DrawBoundingBoxButton = canvas.AddItem(
            button(
                pos=(0.04, boundsRow),
                size=(0.92, height),
                label="Draw Bounding Box",
                state=False,
            )
        )

    def Draw(self, editor):
        if self.SmoothRandomizeButton.Active:
            self.SmoothingSlider.SetValue(
                Tensor.RandomUniform(min=0.0, max=MaxSmoothing)
            )
        if self.ShiftRandomizeButton.Active:
            min = Tensor.RandomUniform(min=0.0, max=MaxShift)
            max = Tensor.RandomUniform(min=min, max=MaxShift)
            self.MinShiftSlider.SetValue(min)
            self.MaxShiftSlider.SetValue(max)
        if self.NoiseRandomizeButton.Active:
            self.NoiseAmountSlider.SetValue(Tensor.RandomUniform(min=0.0, max=MaxNoise))

        smoothing = self.SmoothingSlider.GetValue()
        minShift = self.MinShiftSlider.GetValue()
        maxShift = self.MaxShiftSlider.GetValue()
        noise = self.NoiseAmountSlider.GetValue()
        series = self.ComputeSeries(
            editor.Timestamp,
            list(editor.Actor.Skeleton.Hierarchy.BoneNames),
            TimeSeries(minShift, maxShift, 16),
            mirrored=editor.Mirror,
            scale=editor.Scale,
            smoothing=smoothing,
            noise=noise,
        )
        series.Draw(fade=True, skeleton=editor.Actor.Skeleton)
        if self.DrawBoundingBoxButton.Active:
            root = editor.Actor.Skeleton.Root
            minimum, maximum = series.GetBoundingBox(root)
            backend = Tensor.GetBackend(minimum)
            frame = (
                Transform.Identity(backend=backend)
                if root is None
                else Tensor.ToBackend(root, backend)
            )
            AI4Animation.Draw.WireCuboid(
                Vector3.PositionFrom(0.5 * (minimum + maximum), frame),
                Transform.GetRotation(frame),
                maximum - minimum,
                color=AI4Animation.Color.YELLOW,
            )

    class Series(TimeSeries):
        def __init__(self, timeSeries, names, transforms=None, velocities=None):
            super().__init__(timeSeries.Start, timeSeries.End, timeSeries.SampleCount)
            self.Names = names
            self.NameToIndexMap = {}
            for i in range(len(names)):
                self.NameToIndexMap[names[i]] = i

            self.Transforms = (
                Transform.Identity((self.SampleCount, self.TrajectoryCount))
                if transforms is None
                else transforms
            )
            self.Velocities = (
                Vector3.Zero((self.SampleCount, self.TrajectoryCount))
                if velocities is None
                else velocities
            )

        @property
        def TrajectoryCount(self) -> int:
            return len(self.Names)

        def GetTransforms(self, boneNames=None, start=None, end=None):
            start = 0 if start is None else start
            end = self.SampleCount if end is None else end

            if boneNames == None:
                return self.Transforms[start:end]
            else:
                boneIndices = [self.NameToIndexMap[name] for name in boneNames]
                return self.Transforms[start:end, boneIndices, :, :]

        def GetPositions(self, boneNames=None, start=None, end=None):
            return Transform.GetPosition(self.GetTransforms(boneNames, start, end))

        def GetBoundingBox(self, root=None):
            """Return min/max XYZ across samples and joints, per batch item.

            Bounds use world axes unless a root defines the coordinate frame.
            """
            positions = Transform.GetPosition(self.Transforms)
            samples, joints, axes = positions.shape[-3:]
            positions = positions.reshape(*positions.shape[:-3], samples * joints, axes)
            backend = Tensor.GetBackend(positions)
            if root is not None:
                root = Tensor.ToBackend(root, backend)
                positions = Vector3.PositionTo(positions, Tensor.Unsqueeze(root, -3))

            minimum = Tensor.Min(positions, axis=-2, keepDim=False)
            maximum = Tensor.Max(positions, axis=-2, keepDim=False)
            if backend == Tensor.Backend.PyTorch:
                return minimum.values, maximum.values
            return minimum, maximum

        def GetRotations(self, boneNames=None, start=None, end=None):
            return Transform.GetRotation(self.GetTransforms(boneNames, start, end))

        def GetVelocities(self, boneNames=None, start=None, end=None):
            start = 0 if start is None else start
            end = self.SampleCount if end is None else end

            if boneNames == None:
                return self.Velocities[start:end]
            else:
                boneIndices = [self.NameToIndexMap[name] for name in boneNames]
                return self.Velocities[start:end, boneIndices, :]

        def ClampDistance(self, pivot, distance):
            for index in range(self.SampleCount):
                for bone in range(self.TrajectoryCount):
                    offset = Transform.GetPosition(self.Transforms[index, bone]) - pivot
                    horizontal = Vector3.Create(offset[0], 0, offset[2])
                    if Vector3.Length(horizontal) > distance:
                        horizontal = distance * Vector3.Normalize(horizontal)
                        self.Transforms[index, bone, :3, 3] = pivot + Vector3.Create(
                            horizontal[0], offset[1], horizontal[2]
                        )

        def GetLengths(self):
            prev = Transform.GetPosition(self.Transforms)[..., :-1, :, :]
            next = Transform.GetPosition(self.Transforms)[..., 1:, :, :]
            values = Tensor.Sum(Tensor.Norm(next - prev, axis=0, keepDim=False))
            return values

        def Draw(
            self,
            start=None,
            end=None,
            thickness=1.0,
            drawPositions=True,
            drawRotations=False,
            drawVelocities=False,
            positionColor=None,
            rotationColor=None,
            velocityColor=None,
            skeleton=None,
            fade=False,
        ):
            start = 0 if start is None else start
            end = self.SampleCount if end is None else end
            samples = self.Samples[start:end]

            if skeleton is not None:
                indices = skeleton.Hierarchy.GetBoneIndices(self.Names)
                selected = set(indices)
                bones = [
                    index
                    for index, parent in zip(
                        indices, skeleton.Hierarchy.GetParentIndices(indices)
                    )
                    if parent in selected and parent != index
                ]
                positions = skeleton.GetPositions().copy()
                baseColor = (
                    AI4Animation.Color.BLACK if positionColor is None else positionColor
                )
                for sample in samples:
                    timestamp = sample.Timestamp
                    duration = -self.Start if timestamp < 0.0 else self.End
                    alpha = (
                        max(0.0, 1.0 - abs(timestamp) / duration)
                        if fade and duration > 0.0
                        else 1.0
                    )
                    positions[indices] = Transform.GetPosition(
                        self.Transforms[sample.Index]
                    )
                    AI4Animation.Draw.Skeleton(
                        None,
                        positions,
                        skeleton,
                        bones=bones,
                        size=thickness,
                        color=Utility.Opacity(baseColor, alpha),
                    )
            else:
                for i in range(len(self.Names)):
                    transforms = self.Transforms[..., start:end, i, :, :]
                    positions = Transform.GetPosition(transforms)
                    rotations = Transform.GetRotation(transforms)
                    velocities = self.Velocities[..., start:end, i, :]
                    pColor = (
                        AI4Animation.Color.BLACK
                        if positionColor is None
                        else positionColor
                    )
                    vColor = Utility.Opacity(
                        (
                            AI4Animation.Color.GREEN
                            if velocityColor is None
                            else velocityColor
                        ),
                        0.5,
                    )
                    count = positions.shape[-2]
                    step = 1 if fade else max(count, 1)
                    for offset in range(0, count, step):
                        stop = min(offset + step, count)
                        timestamp = samples[offset].Timestamp
                        duration = -self.Start if timestamp < 0.0 else self.End
                        alpha = (
                            max(0.0, 1.0 - abs(timestamp) / duration)
                            if fade and duration > 0.0
                            else 1.0
                        )
                        color = Utility.Opacity(pColor, alpha)
                        points = positions[..., offset:stop, :]
                        if drawPositions or drawRotations or drawVelocities:
                            AI4Animation.Draw.LineStrip(
                                positions[..., max(offset - 1, 0) : stop, :],
                                color=color,
                            )
                        if drawPositions:
                            AI4Animation.Draw.Sphere(
                                points, 0.02 * thickness, color=color
                            )
                        if drawRotations:
                            AI4Animation.Draw.Transform(
                                transforms[..., offset:stop, :, :],
                                0.2 * thickness,
                                0.4 * thickness,
                                opacity=alpha,
                            )
                        if drawVelocities:
                            AI4Animation.Draw.Vector(
                                points,
                                velocities[..., offset:stop, :],
                                0.005 * thickness,
                                color=Utility.Opacity(vColor, alpha),
                            )

        def DrawLegacy(
            self,
            start=None,
            end=None,
            thickness=1.0,
            drawConnections=True,
            drawPositions=True,
            drawRotations=False,
            drawVelocities=False,
            drawSkeleton=False,
            fade=False,
            positionColor=None,
            rotationColor=None,
            velocityColor=None,
            skeleton=None,
        ):
            start = 0 if start is None else start
            end = self.SampleCount if end is None else end

            # Draw each sample's bones as spheres, with optional fading and
            # skeleton lines.
            if fade or drawSkeleton:
                count = max(end - start, 1)
                pColor = (
                    AI4Animation.Color.BLACK if positionColor is None else positionColor
                )
                for offset, sample in enumerate(range(start, end)):
                    alpha = (offset + 1) / count if fade else 1.0
                    color = Utility.Opacity(pColor, alpha)
                    positions = Transform.GetPosition(self.Transforms[sample])
                    if drawPositions:
                        AI4Animation.Draw.Sphere(
                            positions, 0.015 * thickness, color=color
                        )
                    if drawSkeleton and skeleton is not None:
                        AI4Animation.Draw.Skeleton(
                            None,
                            positions,
                            skeleton,
                            bones=self.Names,
                            color=color,
                        )
                return

            if skeleton is None:
                for i in range(len(self.Names)):
                    transforms = self.Transforms[..., start:end, i, :, :]
                    positions = Transform.GetPosition(transforms)
                    rotations = Transform.GetRotation(transforms)
                    velocities = self.Velocities[..., start:end, i, :]
                    pColor = (
                        AI4Animation.Color.BLACK
                        if positionColor is None
                        else positionColor
                    )
                    vColor = Utility.Opacity(
                        (
                            AI4Animation.Color.GREEN
                            if velocityColor is None
                            else velocityColor
                        ),
                        0.5,
                    )
                    if drawConnections:
                        AI4Animation.Draw.LineStrip(positions, color=pColor)
                    if drawPositions:
                        AI4Animation.Draw.Sphere(
                            positions, 0.02 * thickness, color=pColor
                        )
                    if drawRotations:
                        AI4Animation.Draw.Transform(
                            transforms, 0.2 * thickness, 0.4 * thickness
                        )
                    if drawVelocities:
                        AI4Animation.Draw.Vector(
                            positions, velocities, 0.005 * thickness, color=vColor
                        )
            else:
                for i in range(start, end, 1):
                    AI4Animation.Draw.Skeleton(
                        None,
                        Transform.GetPosition(self.Transforms[i]),
                        skeleton,
                        bones=self.Names,
                    )
