# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from dataclasses import dataclass
from enum import Enum

import numpy as np
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Data.Motion import Motion
from ai4animation.Math import Rotation, Tensor, Transform, Vector3
from ai4animation.Modules.Module import Module

# Correction


class MirrorModule(Module):
    class Map(Enum):
        Symmetric = "symmetry"
        All = "all"

    @dataclass(frozen=True)
    class Override:
        position: object | None = None
        rotation: object | None = None

    def __init__(
        self,
        motion: Motion,
        axis,  # Vector3
        correction=Vector3.Create(
            0, 0, 0
        ),  # Vector3 for correcting local joint rotation
        map=Map.Symmetric,  # Map for applying the correction across joints
        overrides=None,  # Dictionary {Name -> Override}
    ) -> None:
        super().__init__(motion)

        self.Axis = axis
        self.Symmetry = np.asarray(
            self.DetectSymmetry(self.Motion.Hierarchy.BoneNames), dtype=np.intp
        )

        correctives = Transform.Identity(len(self.Symmetry))
        if map is MirrorModule.Map.Symmetric:
            paired = self.Symmetry != np.arange(len(self.Symmetry))
            if paired.any():
                correctives[paired, :3, :3] = Rotation.Euler(correction)
        elif map is MirrorModule.Map.All and len(self.Symmetry):
            correctives[:, :3, :3] = Rotation.Euler(correction)

        for name, override in (overrides or {}).items():
            index = self.Motion.Hierarchy.GetBoneIndices(name)
            if override.rotation is not None:
                Transform.SetRotation(
                    correctives[index], Rotation.Euler(override.rotation)
                )
            if override.position is not None:
                Transform.SetPosition(correctives[index], override.position)

        self.Delta = correctives[self.Symmetry].reshape(1, -1, 4, 4)

    def Initialize(self):
        pass

    def GetName(self):
        return "Mirror"

    def GetTransforms(self, frame_indices, bone_indices):
        symmetric = self.Symmetry[bone_indices]
        frames = self._GatherFrames(self.Motion.Frames, frame_indices, symmetric)
        return self.ApplyTransforms(frames, symmetric)

    def ApplyTransforms(self, frames, symmetric):
        transforms = Transform.GetMirror(frames, self.Axis)
        return Transform.Multiply(transforms, self.Delta[:, symmetric])

    def GetPositions(self, frameIndices, boneIndices):
        symmetric = self.Symmetry[boneIndices]
        if np.any(self.Delta[:, symmetric, :3, 3]):
            # Local translation overrides need the mirrored orientation.
            return Transform.GetPosition(self.GetTransforms(frameIndices, boneIndices))
        positions = self._GatherFrames(
            Transform.GetPosition(self.Motion.Frames), frameIndices, symmetric
        )
        return self.ReflectPositions(positions)

    def ReflectPositions(self, positions):
        if isinstance(self.Axis, Vector3.Axis):
            positions[..., self.Axis.value] *= -1
        return positions

    def GetRotations(self, frameIndices, boneIndices):
        symmetric = self.Symmetry[boneIndices]
        rotations = self._GatherFrames(
            Transform.GetRotation(self.Motion.Frames), frameIndices, symmetric
        )
        return self.ApplyRotations(rotations, symmetric)

    def ApplyRotations(self, rotations, symmetric):
        if isinstance(self.Axis, Vector3.Axis):
            axis = self.Axis.value
            rotations[..., axis, :] *= -1
            rotations[..., :, axis] *= -1
        return Tensor.MatMul(rotations, self.Delta[:, symmetric, :3, :3])

    @staticmethod
    def _GatherFrames(values, frameIndices, boneIndices):
        if (
            isinstance(frameIndices, np.ndarray)
            and frameIndices.ndim == 1
            and frameIndices.dtype.kind in "iu"
        ):
            if np.isscalar(boneIndices):
                return values[frameIndices, boneIndices]
            return values[frameIndices[:, None], boneIndices]
        return Tensor.Copy(values[frameIndices][:, boneIndices])

    def Draw(self, editor):
        positions = self.Motion.GetPositions(
            editor.Timestamp,
            editor.Actor.Skeleton.Hierarchy.BoneNames,
            True,
            scale=editor.Scale,
        ).reshape(-1, 3)
        AI4Animation.Draw.Skeleton(
            None,
            positions,
            editor.Actor.Skeleton,
            bones=editor.Actor.Skeleton.Hierarchy.BoneNames,
            size=2.0,
        )

    # Substring pairs for detecting left/right symmetry in bone names.
    # Each (left, right) entry is tried as a substring replacement.
    _SYMMETRY_SUBSTRINGS = [
        ("_l_", "_r_"),
        ("_left_", "_right_"),
        ("Left", "Right"),
    ]

    # Prefix pairs for detecting left/right symmetry via bone name prefix.
    # Each (left_prefix, right_prefix) entry is tried against the start of the name.
    _SYMMETRY_PREFIXES = [
        ("l_", "r_"),
    ]

    def DetectSymmetry(self, joint_names):
        name_to_idx = {name: i for i, name in enumerate(joint_names)}
        symmetry = list(range(len(joint_names)))
        for i, boneName in enumerate(joint_names):
            if boneName is None:
                continue
            if self._TryAssignSymmetricName(boneName, i, name_to_idx, symmetry):
                continue
            symmetry[i] = i
        return symmetry

    def _TryAssignSymmetricName(self, boneName, bone_idx, name_to_idx, symmetry):
        for left, right in self._SYMMETRY_SUBSTRINGS:
            for src, dst in [(left, right), (right, left)]:
                if src in boneName:
                    mirror = boneName.replace(src, dst)
                    if mirror in name_to_idx:
                        symmetry[bone_idx] = name_to_idx[mirror]
                        return True

        for left, right in self._SYMMETRY_PREFIXES:
            for src, dst in [(left, right), (right, left)]:
                if boneName.startswith(src):
                    mirror = dst + boneName[len(src) :]
                    if mirror in name_to_idx:
                        symmetry[bone_idx] = name_to_idx[mirror]
                        return True
        # print("Could not find symmetry for bone: " + boneName)
        return False
