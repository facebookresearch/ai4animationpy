# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Motion data container with bone transforms, velocities, and module support."""

import os

import numpy as np
from ai4animation.Animation.Hierarchy import Hierarchy
from ai4animation.Math import Quaternion, Rotation, Tensor, Transform, Vector3


SmoothingWindow = 8.0  # Seconds, centered on each source frame.


class Motion:
    def __init__(self, name, hierarchy, frames, framerate, operation=None):
        self.Name = name
        self.Hierarchy = hierarchy
        self.Frames = frames  # [num_frames, num_joints, 4, 4]
        self.Framerate = framerate

        if operation is not None:
            operation(self)

        if self.NumJoints != len(hierarchy.BoneNames):
            print(
                f"Warning: Number of joints in frames ({self.NumJoints}) doesn't match hierarchy ({len(hierarchy.BoneNames)})"
            )

        self.Modules = []
        self.MirrorModule = None
        self.Metadata = {}

    @property
    def NumFrames(self) -> int:
        return self.Frames.shape[0]

    @property
    def NumJoints(self) -> int:
        return self.Frames.shape[1]

    @property
    def DeltaTime(self) -> float:
        return 1.0 / self.Framerate

    @property
    def TotalTime(self) -> float:
        return (self.NumFrames - 1) / self.Framerate

    def AddModule(self, module):
        if callable(module):
            module = module(self)
        self.Modules.append(module)
        self.Modules[-1].Initialize()

    def AddModules(self, modules):
        for module in modules:
            if callable(module):
                module = module(self)
            self.Modules.append(module)
        for module in self.Modules:
            module.Initialize()

    def GetModule(self, module):
        for instance in self.Modules:
            if type(instance) is module:
                return instance
        print("Module of type", module, "could not be found in asset", self.Name)
        return None

    def GetFrameIndices(self, timestamps=None):
        if timestamps is None:
            timestamps = Tensor.LinSpace(0, self.TotalTime, self.NumFrames)
        timestamps = Tensor.Create(timestamps)
        indices = Tensor.Clamp(
            Tensor.Round(timestamps * self.Framerate), 0, self.NumFrames - 1
        )
        return Tensor.ToInt(indices)

    def GetTimestamps(self, framerate, start_padding=0.0, end_padding=0.0):
        if self.TotalTime - end_padding <= 0:
            print(
                f"Warning: Total time ({self.TotalTime:.2f}s) is less than or equal to end padding ({end_padding:.2f}s). No timestamps will be generated."
            )
            return Tensor.Zeros(0)
        return Tensor.Arange(
            start_padding, self.TotalTime - end_padding, 1.0 / framerate
        )

    def GetTransforms(
        self,
        timestamps=None,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
        noise=0.0,
    ):
        """Sample poses, blending from raw (0) to the fixed smoothed pose (1)."""
        transforms = self._SampleFrames(
            timestamps, bones, mirrored, scale, smoothing=smoothing
        )
        if noise > 0.0:
            # Position
            transforms[..., :3, 3] += noise * np.random.randn(
                *transforms[..., :3, 3].shape
            )
            # Rotation
            angles = 180 * noise * Tensor.RandomUniform((*transforms.shape[:-2], 3))
            delta = Rotation.Euler(angles)
            transforms[..., :3, :3] = Rotation.RotationFrom(
                delta, transforms[..., :3, :3]
            )
        return transforms

    def _SampleFrames(
        self, timestamps, bones, mirrored, scale, component=None, smoothing=0.0
    ):
        if not 0.0 <= smoothing <= 1.0:
            raise ValueError("Motion smoothing must be a blend weight from 0 to 1")
        if mirrored and self.MirrorModule is None:
            from ai4animation.Modules.MirrorModule import MirrorModule

            self.MirrorModule = self.GetModule(MirrorModule)
            if self.MirrorModule is None:
                print("Warning: Mirror module not found. Skipping mirroring.")
                mirrored = False

        indices = self.GetFrameIndices(timestamps)
        frameIndices = indices.flatten()
        boneIndices = self.Hierarchy.GetBoneIndices(bones)
        if smoothing > 0.0:
            samples = self._BlendFrames(
                frameIndices, boneIndices, mirrored, component, smoothing
            )
        elif mirrored:
            if component is Transform.GetPosition:
                samples = self.MirrorModule.GetPositions(frameIndices, boneIndices)
            elif component is Transform.GetRotation:
                samples = self.MirrorModule.GetRotations(frameIndices, boneIndices)
            else:
                samples = self.MirrorModule.GetTransforms(frameIndices, boneIndices)
        else:
            values = self.Frames if component is None else component(self.Frames)
            if isinstance(boneIndices, int):
                samples = values[frameIndices, boneIndices]
            else:
                samples = values[frameIndices[:, None], boneIndices]

        samples = samples.reshape(indices.shape + samples.shape[1:])
        if isinstance(scale, (int, float)):
            if scale == 1.0 or component is Transform.GetRotation:
                return samples
        else:
            scale = Tensor.ToBackend(scale, Tensor.GetBackend(samples))
            if scale.ndim > indices.ndim:
                raise ValueError("scale must be scalar or match leading sample axes")
            if component is Transform.GetRotation:
                axes = indices.shape[: scale.ndim]
                if Tensor.BroadcastShapes(scale.shape, axes) != axes:
                    raise ValueError("scale must match leading sample axes")
                return samples

        positions = (
            samples
            if component is Transform.GetPosition
            else Transform.GetPosition(samples)
        )
        if not isinstance(scale, (int, float)):
            scale = scale.reshape(scale.shape + (1,) * (positions.ndim - scale.ndim))
        positions *= scale
        return samples

    def _BlendFrames(self, frameIndices, boneIndices, mirrored, component, weight):
        if "SmoothingCache" not in self.Metadata:
            self.Metadata["SmoothingCache"] = self._BuildSmoothingCache()
        smoothPositions, rawQuaternions, smoothQuaternions = self.Metadata[
            "SmoothingCache"
        ]
        mirror = self.MirrorModule if mirrored else None
        if mirror is not None:
            boneIndices = mirror.Symmetry[boneIndices]
        indices = (
            (frameIndices, boneIndices)
            if np.isscalar(boneIndices)
            else (frameIndices[:, None], boneIndices)
        )
        if component is not Transform.GetRotation:
            rawPositions = Transform.GetPosition(self.Frames)
            positions = Tensor.Interpolate(
                rawPositions[indices], smoothPositions[indices], weight
            )
            if component is Transform.GetPosition:
                if mirror is None:
                    return positions
                if not np.any(mirror.Delta[:, boneIndices, :3, 3]):
                    return mirror.ReflectPositions(positions)

        rotations = Quaternion.ToMatrix(
            Tensor.Interpolate(
                rawQuaternions[indices], smoothQuaternions[indices], weight
            )
        )
        if component is Transform.GetRotation:
            return (
                rotations
                if mirror is None
                else mirror.ApplyRotations(rotations, boneIndices)
            )
        transforms = Transform.TR(positions, rotations)
        if mirror is not None:
            transforms = mirror.ApplyTransforms(transforms, boneIndices)
        if component is Transform.GetPosition:
            return Transform.GetPosition(transforms)
        return transforms

    def _BuildSmoothingCache(self):
        from scipy.signal import fftconvolve

        frames = self.Frames
        positions = Transform.GetPosition(frames)
        rotations = Transform.GetRotation(frames)
        useTorch = Tensor.GetBackend(frames) == Tensor.Backend.PyTorch
        points = Tensor.ToNumPy(positions) if useTorch else positions
        quaternions = Quaternion.FromMatrix(
            Tensor.ToNumPy(rotations) if useTorch else rotations
        )
        # Make adjacent quaternion signs consistent before filtering over time.
        dots = np.sum(quaternions[:-1] * quaternions[1:], axis=-1, keepdims=True)
        quaternions[1:] *= np.cumprod(np.where(dots < 0.0, -1.0, 1.0), axis=0)

        radius = int(0.5 * SmoothingWindow * self.Framerate)
        if radius > 0 and self.NumFrames > 1:
            offsets = np.arange(-radius, radius + 1, dtype=np.float32)
            weights = np.exp(-SmoothingWindow * (offsets / (0.5 * radius)) ** 2)
            weights /= weights.sum()

            def smooth(values):
                padded = np.pad(values, ((radius, radius), (0, 0), (0, 0)), mode="edge")
                return fftconvolve(padded, weights[:, None, None], mode="valid", axes=0)

            smoothPositions = smooth(points)
            averaged = smooth(quaternions)
            norms = np.linalg.norm(averaged, axis=-1, keepdims=True)
            smoothQuaternions = np.where(
                norms > Tensor.EPS,
                averaged / np.maximum(norms, Tensor.EPS),
                quaternions,
            )
            # Choose the shortest interpolation path from each raw frame.
            dots = np.sum(quaternions * smoothQuaternions, axis=-1, keepdims=True)
            smoothQuaternions = np.where(
                dots < 0.0, -smoothQuaternions, smoothQuaternions
            )
        else:
            smoothPositions, smoothQuaternions = points, quaternions

        if useTorch:
            smoothPositions = frames.new_tensor(smoothPositions)
            quaternions = frames.new_tensor(quaternions)
            smoothQuaternions = frames.new_tensor(smoothQuaternions)
        return smoothPositions, quaternions, smoothQuaternions

    def _GetComponent(
        self, component, timestamps, bones, mirrored, scale, smoothing, noise
    ):
        if noise > 0.0:
            # Keep the shared noise draw order and the noisy transform behavior.
            return component(
                self.GetTransforms(timestamps, bones, mirrored, scale, smoothing, noise)
            )
        return self._SampleFrames(
            timestamps, bones, mirrored, scale, component, smoothing
        )

    def GetPositions(
        self,
        timestamps=None,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
        noise=0.0,
    ):
        return self._GetComponent(
            Transform.GetPosition, timestamps, bones, mirrored, scale, smoothing, noise
        )

    def GetRotations(
        self,
        timestamps=None,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
        noise=0.0,
    ):
        return self._GetComponent(
            Transform.GetRotation, timestamps, bones, mirrored, scale, smoothing, noise
        )

    def GetVelocities(
        self,
        timestamps=None,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
        noise=0.0,
    ):
        """Use the first or last valid frame interval at the clip boundaries."""
        timestamps = (
            Tensor.LinSpace(0, self.TotalTime, self.NumFrames)
            if timestamps is None
            else timestamps
        )
        t_previous = Tensor.Clamp(
            timestamps - self.DeltaTime, 0.0, self.TotalTime - self.DeltaTime
        )
        t_current = Tensor.Clamp(timestamps, self.DeltaTime, self.TotalTime)
        pos_previous = self.GetPositions(
            t_previous,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        pos_current = self.GetPositions(
            t_current,
            bones,
            mirrored,
            scale=scale,
            smoothing=smoothing,
            noise=noise,
        )
        return (pos_current - pos_previous) / self.DeltaTime

    def GetTransformsAndVelocities(
        self,
        timestamps,
        bones=None,
        mirrored=False,
        scale=1.0,
        smoothing=0.0,
        noise=0.0,
    ):
        """Sample the pose and its backward difference at the same timestamps."""
        dt = self.DeltaTime
        if noise > 0.0:
            sampleTimes = Tensor.Stack([timestamps - dt, timestamps], axis=0)
            if not isinstance(scale, (int, float)):
                scale = Tensor.Unsqueeze(scale, 0)
            previous, current = self.GetTransforms(
                sampleTimes, bones, mirrored, scale, smoothing, noise
            )
            previousPositions = Transform.GetPosition(previous)
        else:
            current = self.GetTransforms(timestamps, bones, mirrored, scale, smoothing)
            previousPositions = self.GetPositions(
                timestamps - dt, bones, mirrored, scale, smoothing
            )
        velocities = (Transform.GetPosition(current) - previousPositions) / dt
        return current, velocities

    def GetBoneLengths(
        self,
        timestamps=None,
        bones=None,
        parents=None,
        scale=1.0,
    ):
        """Return clip-constant lengths measured at the center frame."""
        boneIndices = self.Hierarchy.GetBoneIndices(bones)
        if parents is None:
            parentIndices = self.Hierarchy.GetParentIndices(boneIndices)
        else:
            if len(parents) != len(boneIndices):
                raise ValueError("parents must match the number of bones")
            parentIndices = self.Hierarchy.GetBoneIndices(
                [
                    index if parent is None else parent
                    for index, parent in zip(boneIndices, parents)
                ]
            )

        sampleShape = (
            (self.NumFrames,) if timestamps is None else Tensor.Create(timestamps).shape
        )
        if "BoneLengths" not in self.Metadata:
            if self.NumFrames == 0:
                raise ValueError("Cannot measure bone lengths without motion frames")
            centerFrame = self.NumFrames // 2
            positions = Transform.GetPosition(self.Frames[centerFrame])
            self.Metadata["BoneLengths"] = Vector3.Distance(
                positions[:, None, :], positions[None, :, :]
            )
        lengths = self.Metadata["BoneLengths"][boneIndices, parentIndices]
        lengths = Tensor.BroadcastTo(lengths, sampleShape + lengths.shape)
        if isinstance(scale, (int, float)):
            return Tensor.Copy(lengths) if scale == 1.0 else lengths * abs(scale)
        scale = Tensor.ToBackend(scale, Tensor.GetBackend(lengths))
        if scale.ndim > len(sampleShape):
            raise ValueError("scale must be scalar or match leading sample axes")
        scale = scale.reshape(scale.shape + (1,) * (lengths.ndim - scale.ndim))
        return lengths * Tensor.Abs(scale)

    def GetBodyProportion(
        self,
        timestamps=None,
        bones=None,
        parents=None,
        scale=1.0,
    ):
        lengths = self.GetBoneLengths(
            timestamps,
            bones,
            parents,
            scale=scale,
        )
        lengths = Tensor.Squeeze(lengths, -1)
        proportion = Tensor.Sum(lengths, axis=-1, keepDim=True)
        return proportion

    def Debug(self):
        print(f"=== Motion: {self.Name} ===")
        print(f"Frames: {self.NumFrames}")
        print(f"Joints: {self.NumJoints}")
        print(f"Framerate: {self.Framerate:.2f} fps")
        print(f"Duration: {self.TotalTime:.2f}s")
        print(f"Frames shape: {self.Frames.shape}")
        self.Hierarchy.Debug()

    # Asset Serialization
    def SaveToNPZ(self, absolute_path):
        directory = os.path.dirname(absolute_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        if not absolute_path.endswith(".npz"):
            absolute_path = absolute_path + ".npz"

        frames = self.GetTransforms()
        positions = Transform.GetPosition(frames)
        rotations = Transform.GetRotation(frames)
        quaternions = Quaternion.FromMatrix(rotations)

        np.savez_compressed(
            absolute_path,
            name=self.Name,
            framerate=self.Framerate,
            positions=positions,
            quaternions=quaternions,
            bone_names=self.Hierarchy.BoneNames,
            parent_names=self.Hierarchy.ParentNames,
            parent_indices=self.Hierarchy.ParentIndices,
        )

    def SaveToGLB(self, absolute_path):
        from ai4animation.Data.GLBExporter import GLBExporter

        directory = os.path.dirname(absolute_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        frames = self.GetTransforms()
        return GLBExporter.Export(
            positions=Transform.GetPosition(
                frames
            ),  # (F, J, 3) float32, world joint positions
            rotations=Quaternion.FromMatrix(
                Transform.GetRotation(frames)
            ),  # (F, J, 4) float32, world quaternions (x, y, z, w)
            bone_names=self.Hierarchy.BoneNames,  # (J,) str, joint names
            parent_indices=self.Hierarchy.ParentIndices,  # (J,) parent index or None
            out_path=absolute_path,
            fps=self.Framerate,
        )

    @classmethod
    def Load(cls, absolute_path, operation=None):
        if not absolute_path.endswith(".npz"):
            absolute_path = absolute_path + ".npz"
        if not os.path.isfile(absolute_path):
            raise FileNotFoundError(f"NPZ file not found: {absolute_path}")

        with np.load(absolute_path, allow_pickle=True) as data:
            hierarchy = Hierarchy(
                bone_names=data["bone_names"].tolist(),
                parent_names=data["parent_names"].tolist(),
            )

            positions = Tensor.Create(data["positions"])  # [NumFrames, NumJoints, 3]
            quaternions = Tensor.Create(
                data["quaternions"]
            )  # [NumFrames, NumJoints, 4]

            frames = Transform.TR(positions, Quaternion.ToMatrix(quaternions))

            return cls(
                name=str(data["name"]),
                hierarchy=hierarchy,
                frames=frames,
                framerate=float(data["framerate"]),
                operation=operation,
            )

    @classmethod
    def LoadFromGLB(
        cls,
        absolute_path,
        names=None,
        scale=1.0,  # TODO: not yet supported
        operation=None,
    ):
        from ai4animation.Data.GLBImporter import GLB

        if not os.path.isfile(absolute_path):
            raise FileNotFoundError(f"GLB file not found: {absolute_path}")
        return GLB(absolute_path).LoadMotion(names=names, operation=operation)

    @classmethod
    def LoadFromBVH(
        cls,
        absolute_path,
        names=None,
        scale=1.0,
        operation=None,
    ):
        from ai4animation.Data.BVHImporter import BVH

        if not os.path.isfile(absolute_path):
            raise FileNotFoundError(f"BVH file not found: {absolute_path}")
        return BVH(absolute_path, scale=scale).LoadMotion(
            names=names, operation=operation
        )

    @classmethod
    def LoadFromFBX(
        cls,
        absolute_path,
        names=None,
        scale=1.0,  # TODO: not yet supported
        operation=None,
    ):
        from ai4animation.Data.FBXImporter import FBX

        if not os.path.isfile(absolute_path):
            raise FileNotFoundError(f"FBX file not found: {absolute_path}")
        return FBX(absolute_path).LoadMotion(names=names, operation=operation)
