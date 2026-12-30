# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Guidance module for loading and applying external motion guidance data."""

import os

import numpy as np
from ai4animation.AI4Animation import AI4Animation, Utility
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Tensor, Transform, Vector3
from ai4animation.Modules.Module import Module
from ai4animation.Modules.RootModule import RootModule


class GuidanceModule(Module):
    def __init__(self, motion: Motion) -> None:
        super().__init__(motion)
        self.RootModule = None
        self.LegacyGuidance = None
        self.AgnosticGuidance = None

    def Initialize(self):
        self.RootModule = self.Motion.GetModule(RootModule)

    def GetName(self):
        return "Guidance"

    def CreateLegacyGuidance(
        self,
        id,
        timestamp,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
    ):
        return self.Guidance(
            id,
            bones,
            self.GetLegacyGuidance(
                timestamp, bones, mirrored=mirrored, scale=scale, smoothing=smoothing
            ),
        )

    def GetLegacyGuidance(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
    ):
        if isinstance(timestamps, float):
            timestamps = np.asarray(timestamps)
        indices = self.Motion.Hierarchy.GetBoneIndices(bones)
        roots = self.RootModule.GetTransforms(timestamps, mirrored, scale, smoothing)
        positions = self.Motion.GetPositions(
            timestamps, indices, mirrored, scale, smoothing
        )
        if not isinstance(indices, int):
            roots = Tensor.Unsqueeze(roots, -3)
        return Vector3.PositionTo(positions, roots)

    def CreateAgnosticGuidance(
        self,
        id,
        timestamp,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
    ):
        return self.Guidance(
            id,
            bones,
            self.GetAgnosticGuidance(
                timestamp,
                bones,
                mirrored=mirrored,
                scale=scale,
                smoothing=smoothing,
            ),
        )

    def GetAgnosticGuidance(
        self,
        timestamps,
        bones,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
    ):
        if isinstance(timestamps, float):
            timestamps = np.asarray(timestamps)
        indices = self.Motion.Hierarchy.GetBoneIndices(bones)
        candidates = indices if isinstance(indices, list) else [indices]
        parentIndices = self.Motion.Hierarchy.GetParentIndices(indices, candidates)
        roots = self.RootModule.GetTransforms(timestamps, mirrored, scale, smoothing)
        if isinstance(indices, int):
            return Tensor.ZerosLike(
                self.Motion.GetPositions(
                    timestamps, indices, mirrored, scale, smoothing
                )
            )
        positions = self.Motion.GetPositions(
            timestamps, indices + parentIndices, mirrored, scale, smoothing
        )
        count = len(indices)
        deltas = positions[..., :count, :] - positions[..., count:, :]
        local = Vector3.DirectionTo(deltas, Tensor.Unsqueeze(roots, -3))
        return Tensor.Normalize(local)

    def GetCenterOfBones(
        self,
        timestamps=None,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
    ):
        roots = self.RootModule.GetTransforms(
            timestamps,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
        )
        roots = Tensor.Unsqueeze(roots, -3)
        positions = self.Motion.GetPositions(
            timestamps,
            bones,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
        )
        positions = Vector3.PositionTo(positions, roots)
        positions = Tensor.Mean(positions, axis=-2, keepDim=False)
        return positions

    def GetGradientOfBones(
        self,
        timestamps=None,
        source_name_or_index=None,
        target_names_or_indices=None,
        mirrored=False,
        scale=1.0,
        smoothing: float = 0.0,
    ):
        roots = self.RootModule.GetTransforms(
            timestamps,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
        )
        roots = Tensor.Unsqueeze(roots, -3)
        source = self.Motion.GetPositions(
            timestamps,
            [source_name_or_index],
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
        )
        target = self.Motion.GetPositions(
            timestamps,
            target_names_or_indices,
            mirrored=mirrored,
            scale=scale,
            smoothing=smoothing,
        )
        gradients = target - source
        gradients = Vector3.DirectionTo(gradients, roots)
        gradients = Tensor.Mean(gradients, axis=-2, keepDim=False)
        gradients = Vector3.Normalize(gradients)
        return gradients

    def BuildSettings(self, canvas, editor):
        button = AI4Animation.GUI.Button
        self.Button_Legacy = canvas.AddItem(
            button(pos=(0.04, 0.042), size=(0.45, 0.032), label="Legacy")
        )
        self.Button_Agnostic = canvas.AddItem(
            button(pos=(0.51, 0.042), size=(0.45, 0.032), label="Agnostic")
        )
        self.Slider_Smooth = canvas.AddItem(
            AI4Animation.GUI.Slider(
                pos=(0.04, 0.087),
                size=(0.69, 0.032),
                value=1.0,
                min=0.0,
                max=1.0,
                label="Smoothing Blend",
                fill_color=AI4Animation.Color.GetColor(0.56, 0.88, 0.97),
            )
        )
        self.Button_Save = canvas.AddItem(
            button(
                pos=(0.75, 0.087),
                size=(0.21, 0.032),
                label="Save",
                state=False,
                toggle=False,
            )
        )

    def GUI(self, editor):
        if self.LegacyGuidance is not None:
            self.LegacyGuidance.DisplayValues(
                "Legacy Guidance Positions", x=0.25, pivot=0.5
            )
        if self.AgnosticGuidance is not None:
            self.AgnosticGuidance.DisplayValues(
                "Agnostic Guidance Positions", x=0.75, pivot=0.5
            )

    def Draw(self, editor):
        self.LegacyGuidance = None
        self.AgnosticGuidance = None
        if self.Button_Legacy.Active:
            guidance = self.CreateLegacyGuidance(
                self.Motion.Name
                + "_Legacy_"
                + str(self.Motion.GetFrameIndices(editor.Timestamp)[0] + 1),
                editor.Timestamp,
                list(editor.Actor.Skeleton.Hierarchy.BoneNames),
                mirrored=editor.Mirror,
                scale=editor.Scale,
                smoothing=self.Slider_Smooth.GetValue(),
            )
            self.LegacyGuidance = guidance
            guidance.DrawLegacy(editor.Actor.Skeleton)
            if self.Button_Save.IsPressed():
                guidance.Save()

        if self.Button_Agnostic.Active:
            guidance = self.CreateAgnosticGuidance(
                self.Motion.Name
                + "_Agnostic_"
                + str(self.Motion.GetFrameIndices(editor.Timestamp)[0] + 1),
                editor.Timestamp,
                self.Motion.Hierarchy.BoneNames,
                mirrored=editor.Mirror,
                scale=editor.Scale,
                smoothing=self.Slider_Smooth.GetValue(),
            )
            self.AgnosticGuidance = guidance
            guidance.DrawAgnostic(editor.Actor.Skeleton.Root)
            if self.Button_Save.IsPressed():
                guidance.Save()

    class Guidance:
        def __init__(self, id, names, positions):
            self.ID = id
            self.Names = names
            self.Positions = positions

        def DrawLegacy(self, skeleton) -> None:
            AI4Animation.Draw.Skeleton(
                None,
                Vector3.PositionFrom(self.Positions, skeleton.Root),
                skeleton,
                size=2.0,
                color=AI4Animation.Color.MAGENTA,
            )

        def DrawAgnostic(self, root=None):
            root = root if root is not None else Transform.Identity()
            AI4Animation.Draw.Vector(
                Vector3.PositionFrom(Vector3.Zero(len(self.Names)), root),
                Vector3.DirectionFrom(self.Positions, root),
                size=0.05,
                color=Utility.Opacity(AI4Animation.Color.MAGENTA, 0.25),
            )

        def Draw(self, root=None):
            self.DrawAgnostic(root)

        def DisplayValues(self, title, x=0.01, pivot=0.0):
            text = f"{title}:\n{np.array2string(self.Positions, precision=3, suppress_small=True, max_line_width=100)}"
            line_count = text.count("\n") + 1
            AI4Animation.Draw.Text(
                text,
                x,
                max(0.0, 0.98 - 0.012 * line_count),
                0.01,
                AI4Animation.Color.BLACK,
                pivot=pivot,
            )

        def Save(self):
            directory = "Guidances/"
            os.makedirs(directory, exist_ok=True)
            filename = f"{self.ID}.npz"
            path = os.path.join(directory, f"{filename}")
            np.savez_compressed(
                path, ID=self.ID, Names=self.Names, Positions=self.Positions
            )
            print(f"Saved {self.ID} to {path}")

        @classmethod
        def Load(self):
            pass

    class Descriptor:
        def __init__(self, centers, gradients):
            self.Centers = centers
            self.Gradients = gradients

        def Draw(self, root=None):
            root = root if root is not None else Transform.Identity()
            AI4Animation.Draw.Vector(
                Vector3.PositionFrom(self.Centers, root),
                Vector3.DirectionFrom(self.Gradients, root),
                size=0.025,
                color=Utility.Opacity(AI4Animation.Color.MAGENTA, 0.25),
            )

        @classmethod
        def Load(self):
            pass
