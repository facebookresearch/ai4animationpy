# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import math

from ai4animation import AI4Animation, MotionModule, Utility
from ai4animation.Math import Rotation, Tensor, Transform, Vector3


class Sequence:
    def __init__(self, timeseries, trajectory, motion, previous=None):
        self.Timestamps = timeseries.Timestamps
        self.Trajectory = trajectory
        self.Motion = motion
        self.Contacts = None
        self.Previous = previous
        if previous is not None:
            # Playback only uses the last prediction; don't retain the whole history.
            previous.Previous = None

    def Connect(self, skeleton, power):
        """Match the live pose at the start and fade the correction out over time."""
        root = skeleton.Root
        transforms = skeleton.GetTransforms()
        self.Trajectory.Transforms = MotionModule.ConnectTransforms(
            curves=self.Trajectory.Transforms,
            source=self.Trajectory.Transforms[0],
            target=root,
            axis=-3,
            power=power,
        )
        self.Motion.Transforms = MotionModule.ConnectTransforms(
            curves=self.Motion.Transforms,
            source=self.Motion.Transforms[0],
            target=transforms,
            axis=-4,
            power=power,
        )
        # Pin sample zero exactly; the legacy decoder can produce skewed bases.
        self.Trajectory.Transforms[0] = root
        self.Motion.Transforms[0] = transforms

    def GetBlend(self):
        if self.Previous is None:
            return 1.0
        age = -self.Timestamps[0]
        interval = self.Timestamps[0] - self.Previous.Timestamps[0]
        return Tensor.Clamp(Utility.Ratio(age, 0.0, interval), 0.0, 1.0)

    def Advance(self, skeleton, dt, eulerIntegration):
        """Apply the next pose and advance both sequence clocks by the same step."""
        root, positions, rotations, velocities, contacts = self.Sample(dt)
        if self.Previous is not None:
            blend = self.GetBlend()
            (
                previousRoot,
                previousPositions,
                previousRotations,
                previousVelocities,
                previousContacts,
            ) = self.Previous.Sample(dt)
            root = Transform.Interpolate(previousRoot, root, blend)
            positions = Vector3.Lerp(previousPositions, positions, blend)
            rotations = Rotation.Slerp(previousRotations, rotations, blend)
            velocities = Vector3.Lerp(previousVelocities, velocities, blend)
            contacts = Tensor.Interpolate(previousContacts, contacts, blend)
            self.Previous.Timestamps -= dt

        # Preserve the demo's root lock during high-contact predictions.
        if Tensor.Mean(Tensor.Flatten(self.Contacts)) <= 0.75:
            skeleton.Root = root
        integratedPositions = skeleton.GetPositions() + velocities * dt
        positions = Vector3.Lerp(positions, integratedPositions, eulerIntegration)
        skeleton.SetTransforms(Transform.TR(positions, rotations))
        skeleton.SetVelocities(velocities)
        self.Timestamps -= dt
        return contacts

    def Sample(self, timestamp):
        a, b, weight = self.GetIndexPair(timestamp)
        first = self.Motion.Transforms[a]
        second = self.Motion.Transforms[b]
        return (
            Transform.Interpolate(
                self.Trajectory.Transforms[a], self.Trajectory.Transforms[b], weight
            ),
            Vector3.Lerp(
                Transform.GetPosition(first), Transform.GetPosition(second), weight
            ),
            Rotation.Slerp(
                Transform.GetRotation(first), Transform.GetRotation(second), weight
            ),
            Vector3.Lerp(self.Motion.Velocities[a], self.Motion.Velocities[b], weight),
            Tensor.Interpolate(self.Contacts[a], self.Contacts[b], weight),
        )

    def GetIndexPair(self, timestamp):
        ratio = Utility.Normalize(
            timestamp,
            self.Timestamps[0],
            self.Timestamps[-1],
            0.0,
            self.Timestamps.size - 1,
        )
        ratio = Tensor.Clamp(ratio, 0.0, self.Timestamps.size - 1).item()
        a = int(math.floor(ratio))
        b = int(math.ceil(ratio))
        return a, b, ratio - a

    def GetLength(self):
        return self.Trajectory.GetLength()

    def Draw(self, skeleton):
        count = self.Timestamps.size
        for i in range(count):
            opacity = 1.0 - 0.9 * i / max(count - 1, 1)
            AI4Animation.Draw.Skeleton(
                None,
                Transform.GetPosition(self.Motion.Transforms[i]),
                skeleton,
                color=Utility.Opacity(AI4Animation.Color.BLACK, opacity),
            )
