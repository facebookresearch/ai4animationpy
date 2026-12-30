# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Module for classifying basic character movement states."""

from ai4animation.AI4Animation import AI4Animation
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Tensor
from ai4animation.Modules.Module import Module


class ClassificationModule(Module):
    def __init__(
        self,
        motion: Motion,
        foot_names: list[str] | None = None,
        root_name: str | None = None,
        ground_threshold: float = 0.1,
        movement_threshold: float = 0.05,
        jump_velocity_threshold: float = 0.75,
        max_jump_duration: float = 2.0,
    ) -> None:
        if ground_threshold < 0.0:
            raise ValueError("Ground threshold must be non-negative.")
        if movement_threshold < 0.0:
            raise ValueError("Movement threshold must be non-negative.")
        if jump_velocity_threshold < 0.0:
            raise ValueError("Jump velocity threshold must be non-negative.")
        if max_jump_duration <= 0.0:
            raise ValueError("Maximum jump duration must be positive.")

        self.FootNames = [] if foot_names is None else list(foot_names)
        self.RootName = root_name
        self.GroundThreshold = ground_threshold
        self.MovementThreshold = movement_threshold
        self.JumpVelocityThreshold = jump_velocity_threshold
        self.MaxJumpDuration = max_jump_duration
        self.Jumping = None
        super().__init__(motion)

    def Initialize(self) -> None:
        self.Jumping = None
        if self.RootName is not None:
            self.IsJumping(0.0)

    def GetName(self) -> str:
        return "Classification"

    def IsGrounded(
        self, timestamp, mirrored: bool = False, ground_height: float = 0.0, scale=1.0
    ):
        """Check ground contact for a scalar or a batch of timestamps."""
        timestamp = Tensor.ToBackend(timestamp, Tensor.GetBackend(self.Motion.Frames))
        positions = self.Motion.GetPositions(
            timestamp,
            bones=None,
            mirrored=mirrored,
            scale=scale,
        )
        minimum_height = Tensor.Min(positions[..., 1], axis=-1, keepDim=False)
        if Tensor.GetBackend(positions) == Tensor.Backend.PyTorch:
            minimum_height = minimum_height.values
        grounded = minimum_height <= ground_height + self.GroundThreshold
        return bool(grounded.item()) if grounded.ndim == 0 else grounded

    def IsJumping(self, timestamp, mirrored: bool = False, scale=1.0):
        """Check cached jumps in the source motion, independent of display scale."""
        if self.Jumping is None:
            if self.RootName is None:
                raise ValueError("IsJumping requires a configured root bone.")
            timestamps = Tensor.ToBackend(
                Tensor.LinSpace(0.0, self.Motion.TotalTime, self.Motion.NumFrames),
                Tensor.GetBackend(self.Motion.Frames),
            )
            # Mirroring does not change the heights used to detect a jump.
            positions = self.Motion.GetPositions(
                timestamps,
                bones=None,
                mirrored=False,
            )
            backend = Tensor.GetBackend(positions)
            minimum_heights = Tensor.Min(positions[..., 1], axis=-1, keepDim=False)
            if backend == Tensor.Backend.PyTorch:
                minimum_heights = minimum_heights.values
            grounded = minimum_heights <= self.GroundThreshold
            root_velocities = self.Motion.GetVelocities(
                timestamps,
                bones=[self.RootName],
                mirrored=False,
            )[..., 0, 1]
            jumping = Tensor.Zeros(self.Motion.NumFrames, backend=backend)
            index = 0
            while index < self.Motion.NumFrames:
                if bool(grounded[index].item()):
                    index += 1
                    continue

                start = index
                while index < self.Motion.NumFrames and not bool(
                    grounded[index].item()
                ):
                    index += 1
                end = index

                if start == 0 or end == self.Motion.NumFrames:
                    continue
                has_takeoff = (
                    float(root_velocities[start].item()) > self.JumpVelocityThreshold
                )
                has_descent = any(
                    float(root_velocities[frame].item()) < -self.JumpVelocityThreshold
                    for frame in range(start, end)
                )
                duration = (end - start) * self.Motion.DeltaTime
                if has_takeoff and has_descent and duration <= self.MaxJumpDuration:
                    jumping[start:end] = 1.0
            self.Jumping = jumping

        timestamp = Tensor.ToBackend(timestamp, Tensor.GetBackend(self.Jumping))
        jumping = self.Jumping[self.Motion.GetFrameIndices(timestamp)] > 0.0
        return bool(jumping.item()) if jumping.ndim == 0 else jumping

    def IsMoving(self, timestamp, mirrored: bool = False, scale=1.0):
        """Check if any configured foot is moving at one or more timestamps."""
        if not self.FootNames:
            raise ValueError("IsMoving requires at least one configured foot bone.")
        timestamp = Tensor.ToBackend(timestamp, Tensor.GetBackend(self.Motion.Frames))
        velocities = self.Motion.GetVelocities(
            timestamp,
            bones=self.FootNames,
            mirrored=mirrored,
            scale=scale,
        )
        speeds = Tensor.Norm(velocities, keepDim=False)
        moving = Tensor.Sum(speeds > self.MovementThreshold, axis=-1, keepDim=False) > 0
        return bool(moving.item()) if timestamp.ndim == 0 else moving

    def BuildSettings(self, canvas, editor):
        canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                lambda rectangle: self.DrawClassification(editor, rectangle),
                pos=(0.04, 0.042),
                size=(0.92, 0.118),
            )
        )

    def DrawClassification(self, editor, rectangle):
        timestamps = editor.TimeSeries.SimulateTimestamps(editor.Timestamp)
        row_height = rectangle.height / 3.0
        rows = (
            (self.IsGrounded, "Grounded", AI4Animation.Color.GREEN),
            (self.IsMoving, "Moving", AI4Animation.Color.ORANGE),
            (self.IsJumping, "Jumping", AI4Animation.Color.RED),
        )
        for row, (classify, label, color) in enumerate(rows):
            values = classify(timestamps, editor.Mirror, scale=editor.Scale)
            AI4Animation.GUI.BarPlot(
                rectangle.x,
                rectangle.y + row * row_height,
                rectangle.width,
                row_height * 0.84,
                values,
                label=label,
                min=0.0,
                max=1.0,
                colors=color,
            )
