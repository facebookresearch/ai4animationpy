# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""FABRIK (Forward And Backward Reaching Inverse Kinematics) solver."""

from typing import List, Optional

from ai4animation.Animation.Skeleton import Skeleton
from ai4animation.Math import Tensor, Transform, Vector3


class FABRIK:
    def __init__(self, skeleton, source_name, target_name):
        if not isinstance(skeleton, Skeleton):
            raise TypeError("FABRIK requires a Skeleton")
        self.Skeleton = skeleton
        self.BoneIndices: List[int] = self.Skeleton.Hierarchy.GetChainIndices(
            source_name, target_name
        )
        self._cache_descendants()
        self.Root = None
        self.Positions = Tensor.Zeros(len(self.BoneIndices), 3)
        self.Lengths = Tensor.Zeros(len(self.BoneIndices), 1)

    def Solve(
        self,
        position,
        rotation=None,
        max_iterations: int = 10,
        threshold: float = 0.001,
        pole_target=None,
        pole_weight: float = 1.0,
    ):
        self._prepare()
        target = Vector3.PositionTo(position, self.Root)

        pole_local = None
        if pole_target is not None:
            pole_local = Vector3.PositionTo(pole_target, self.Root)

        for _iteration in range(max_iterations):
            self._backward_pass(target)
            self._forward_pass()
            if pole_local is not None and pole_weight > 0.0:
                self._apply_pole_constraint(target, pole_local, pole_weight)

            distance_sq = Vector3.Distance(self.Positions[-1], target) ** 2
            if distance_sq < (threshold * threshold):
                break

        self._assign_optimized(rotation)

    def _prepare(self):
        self.Root = self.Skeleton.GetTransforms(self.BoneIndices[0]).copy()
        self.Positions = Vector3.PositionTo(
            self.Skeleton.GetPositions(self.BoneIndices), self.Root
        )
        self.Lengths = self.Skeleton.GetCurrentBoneLengths(self.BoneIndices).reshape(
            -1, 1
        )

    def _backward_pass(self, target):
        # Set end effector to target
        for i in range(len(self.BoneIndices) - 1, 0, -1):
            if i == len(self.BoneIndices) - 1:
                self.Positions[i] = target
            else:
                self.Positions[i] = self.Positions[i + 1] + self.Lengths[
                    i + 1
                ] * Vector3.Normalize(self.Positions[i] - self.Positions[i + 1])

    def _forward_pass(self):
        # Keep root position fixed
        for i in range(1, len(self.BoneIndices)):
            self.Positions[i] = self.Positions[i - 1] + self.Lengths[
                i
            ] * Vector3.Normalize(self.Positions[i] - self.Positions[i - 1])

    def _apply_pole_constraint(self, target, pole, weight):
        root_pos = self.Positions[0]
        chain_axis = target - root_pos
        chain_len = Vector3.Length(chain_axis)
        if chain_len < 1e-6:
            return
        chain_dir = chain_axis / chain_len

        # Project pole target onto the plane perpendicular to the chain axis
        pole_rel = pole - root_pos
        pole_proj = pole_rel - Vector3.Dot(pole_rel, chain_dir) * chain_dir
        pole_proj_len = Vector3.Length(pole_proj)
        if pole_proj_len < 1e-6:
            return
        pole_proj = pole_proj / pole_proj_len

        for i in range(1, len(self.BoneIndices) - 1):
            joint_rel = self.Positions[i] - root_pos
            # Project joint onto the plane perpendicular to the chain axis
            joint_proj = joint_rel - Vector3.Dot(joint_rel, chain_dir) * chain_dir
            joint_proj_len = Vector3.Length(joint_proj)
            if joint_proj_len < 1e-6:
                continue
            joint_proj_norm = joint_proj / joint_proj_len

            # Compute signed angle from current projection to pole projection
            angle_deg = Vector3.SignedAngle(joint_proj_norm, pole_proj, chain_dir)
            angle_rad = Tensor.Deg2Rad(angle_deg * weight)

            # Rodrigues' rotation of the joint around the chain axis
            cos_a = Tensor.Cos(angle_rad)
            sin_a = Tensor.Sin(angle_rad)
            dot = Vector3.Dot(joint_rel, chain_dir)
            rotated = (
                cos_a * joint_rel
                + sin_a * Vector3.Cross(chain_dir, joint_rel)
                + (1 - cos_a) * dot * chain_dir
            )
            self.Positions[i] = root_pos + rotated

    def _cache_descendants(self):
        chain_slots = {bone: slot for slot, bone in enumerate(self.BoneIndices)}
        self._OffChainIndices = [
            bone
            for bone in self.Skeleton.SuccessorIndices[self.BoneIndices[0]]
            if bone not in chain_slots
        ]
        self._OffChainAnchors = []
        for bone in self._OffChainIndices:
            parent = self.Skeleton.Hierarchy.ParentIndices[bone]
            while parent not in chain_slots:
                parent = self.Skeleton.Hierarchy.ParentIndices[parent]
            self._OffChainAnchors.append(chain_slots[parent])
        self._InverseIndices = list(range(len(self.BoneIndices) - 1))
        last = len(self.BoneIndices) - 1
        if last in self._OffChainAnchors:
            self._InverseIndices.append(last)

    def _assign_optimized(self, target_rotation):
        chain = self.Skeleton.GetTransforms(self.BoneIndices)
        inverse = (
            Transform.Inverse(chain[self._InverseIndices])
            if self._InverseIndices
            else None
        )
        edges = (
            Transform.Multiply(inverse[: len(chain) - 1], chain[1:])
            if len(chain) > 1
            else None
        )
        off_locals = (
            Transform.Multiply(
                inverse[self._OffChainAnchors],
                self.Skeleton.GetTransforms(self._OffChainIndices),
            )
            if self._OffChainIndices
            else None
        )
        positions = Vector3.PositionFrom(self.Positions, self.Root)
        final_chain = self._assign_chain(chain, edges, positions, target_rotation)
        indices = self.BoneIndices + self._OffChainIndices
        if off_locals is not None:
            off_globals = Transform.Multiply(
                final_chain[self._OffChainAnchors], off_locals
            )
            final_chain = Tensor.Concat([final_chain, off_globals], axis=0)
        self.Skeleton.SetTransforms(final_chain, indices, FK=False)

    def _assign_chain(self, chain, edges, positions, target_rotation):
        current = chain[0]
        final = []
        for i, child_index in enumerate(self.BoneIndices[1:]):
            space = Transform.TR(positions[i], Transform.GetRotation(current))
            rotation = Skeleton.ComputeAlignment(
                space,
                Vector3.PositionFrom(
                    Transform.GetPosition(self.Skeleton.ZeroTransforms[child_index]),
                    space,
                ),
                positions[i + 1],
            )
            transform = Transform.TR(positions[i], rotation)
            final.append(transform)
            # Carry only the next chain bone; side branches are restored once below.
            current = Transform.Multiply(transform, edges[i])
        if target_rotation is None:
            target_rotation = Transform.GetRotation(current)
        final.append(Transform.TR(positions[-1], target_rotation))
        return Tensor.Stack(final, axis=0, backend=Tensor.GetBackend(chain))

    def FirstBoneIndex(self) -> Optional[int]:
        return self.BoneIndices[0] if self.BoneIndices else None

    def LastBoneIndex(self) -> Optional[int]:
        return self.BoneIndices[-1] if self.BoneIndices else None
