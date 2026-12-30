# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from ai4animation import Rotation, Skeleton, Tensor, Transform, Vector3


class LegIK:
    def __init__(self, skeleton: Skeleton, root, ankle, site, plant: bool = True):
        self.AnkleIK = skeleton.CreateIK(root, ankle)
        self.AnkleIndex = self.AnkleIK.LastBoneIndex()
        self.SiteIndex = skeleton.Hierarchy.GetBoneIndices(site)
        self.Plant = plant
        self.TargetPosition = skeleton.GetPositions(self.SiteIndex).copy()
        self.Baseline = float(
            Vector3.PositionTo(self.TargetPosition, skeleton.GetRoot())[1]
        )
        self.LocalPawOffset = Transform.GetPosition(
            skeleton.ZeroTransforms[self.SiteIndex]
        ).copy()

    def PlantHeight(self, animatedHeight, previousHeight, contact):
        # Keep the existing contact lock, but fade floor correction out from 2 to 6 cm.
        clearance = float(animatedHeight) - self.Baseline
        proximity = min(max((0.06 - clearance) / 0.04, 0.0), 1.0)
        weight = contact * proximity * proximity * (3.0 - 2.0 * proximity)
        lockedHeight = max(previousHeight, self.Baseline)
        return Tensor.Interpolate(animatedHeight, lockedHeight, contact) + weight * (
            self.Baseline - lockedHeight
        )

    def Solve(self, contact: float, maxIterations: int, maxAccuracy: float):
        skeleton = self.AnkleIK.Skeleton
        ankle, site = skeleton.GetTransforms([self.AnkleIndex, self.SiteIndex])
        animatedAnkle = Transform.GetPosition(ankle)
        animatedSite = Transform.GetPosition(site)
        previous = self.TargetPosition
        self.TargetPosition = Vector3.Lerp(animatedSite, previous, contact)
        if contact <= 0.0:
            return
        if self.Plant:
            self.TargetPosition[1] = self.PlantHeight(
                animatedSite[1], previous[1], contact
            )

        # Reserve the animated ankle-to-paw offset before solving the leg. With the
        # paw out of FABRIK, an unreachable lock can't fold the short link backwards.
        pawOffset = animatedSite - animatedAnkle
        ankleTarget = self.TargetPosition - pawOffset
        ankleRotation = Transform.GetRotation(ankle)
        self.SolveAnkle(ankleTarget, ankleRotation, maxIterations, maxAccuracy)

        # Carry the animated offset from the solved ankle. This preserves the link
        # length and direction even if the ankle cannot reach the requested target.
        anklePosition = skeleton.GetPositions(self.AnkleIndex)
        pawPosition = anklePosition + pawOffset
        pawRotation = skeleton.ComputeAlignment(
            Transform.TR(anklePosition, ankleRotation),
            anklePosition + Rotation.MultiplyVector(ankleRotation, self.LocalPawOffset),
            pawPosition,
        )
        siteRotation = Rotation.Multiply(
            pawRotation, Rotation.RotationTo(Transform.GetRotation(site), ankle)
        )
        skeleton.SetTransforms(
            Transform.TR(
                Tensor.Stack([anklePosition, pawPosition], axis=0),
                Tensor.Stack([pawRotation, siteRotation], axis=0),
            ),
            [self.AnkleIndex, self.SiteIndex],
        )

    def SolveAnkle(self, target, rotation, maxIterations, maxAccuracy):
        skeleton = self.AnkleIK.Skeleton
        bones = self.AnkleIK.BoneIndices
        animated = skeleton.GetTransforms(bones)
        self.AnkleIK.Solve(target, rotation, max(10, maxIterations), maxAccuracy)
        animatedPositions = Transform.GetPosition(animated)
        animatedBend = self.GetBendNormal(animatedPositions)
        solved = skeleton.GetTransforms(bones)
        solvedBend = self.GetBendNormal(Transform.GetPosition(solved))
        if (
            Vector3.Length(animatedBend) <= 0.017
            or Vector3.Length(solvedBend) <= 0.087
            or Vector3.Dot(animatedBend, solvedBend) >= 0.0
        ):
            return

        base = animatedPositions[0]
        direction = Vector3.Cross(Vector3.Normalize(target - base), animatedBend)
        if Vector3.Length(direction) <= 1e-6:
            return
        skeleton.SetTransforms(animated, bones)
        self.AnkleIK.Solve(
            target,
            rotation,
            max(10, maxIterations),
            maxAccuracy,
            pole_target=base + Vector3.Normalize(direction),
        )
        corrected = skeleton.GetPositions(bones)
        lengths = Vector3.Distance(animatedPositions[:-1], animatedPositions[1:])
        correctedLengths = Vector3.Distance(corrected[:-1], corrected[1:])
        if (
            Vector3.Dot(animatedBend, self.GetBendNormal(corrected)) <= 0.0
            or abs(correctedLengths - lengths).max() > 1e-4
        ):
            skeleton.SetTransforms(solved, bones)

    @staticmethod
    def GetBendNormal(positions):
        base, joint, tip = positions
        return Vector3.Cross(
            Vector3.Normalize(joint - base), Vector3.Normalize(tip - joint)
        )
