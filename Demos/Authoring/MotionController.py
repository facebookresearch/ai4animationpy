# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent / "_ASSETS_/Geno")

from ai4animation import (
    Actor,
    AI4Animation,
    FeedTensor,
    GuidanceModule,
    MotionModule,
    NeuralNetwork,
    ReadTensor,
    RootModule,
    Rotation,
    Tensor,
    TimeSeries,
    Transform,
    Utility,
    Vector3,
)

Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)
from LegIK import LegIK
from Sequence import Sequence


class MotionController:
    def __init__(self):
        self.Actor = AI4Animation.Scene.AddEntity("Actor").AddComponent(
            Actor(os.path.join(ASSETS_PATH, "Model.glb"), Definitions.FULL_BODY_NAMES)
        )
        self.Model = NeuralNetwork.LoadModel(
            os.path.join(SCRIPT_DIR, "Models/Network.pt"),
            trusted=True,
            useConfiguredDevice=False,
        ).TorchModel
        self.PostProcessor = NeuralNetwork.LoadModel(
            os.path.join(SCRIPT_DIR, "Models/PostProcessor.pt"),
            trusted=True,
            useConfiguredDevice=False,
        ).TorchModel
        self.SequenceWindow = 0.5
        self.SequenceLength = 16
        self.SequenceFPS = 30
        self.MaxTimescale = 1.5
        self.TimescaleSensitivity = 5.0
        self.Timescale = 1.0
        self.SolveIK = True
        self.SolverIterations = 1
        self.SolverAccuracy = 1e-3
        self.ContactPower = 2.0
        self.NetworkIterations = 3
        self.Synchronization = 0.0
        self.TrajectoryCorrection = 0.1
        self.ConnectionPower = 2.0
        self.EulerIntegration = 0.5

        self.ControlSeries = TimeSeries(0.0, self.SequenceWindow, self.SequenceLength)
        self.SimulationObject = RootModule.Series(self.ControlSeries)
        self.RootControl = RootModule.Series(self.ControlSeries)
        self.GuidanceControl = GuidanceModule.Guidance(
            "Guidance",
            list(self.Actor.Skeleton.Hierarchy.BoneNames),
            self.Actor.Skeleton.GetPositions().copy(),
        )
        self.GuidanceTemplates = {}
        directory = os.path.join(SCRIPT_DIR, "Guidances")
        for path in sorted(os.listdir(directory)):
            with np.load(os.path.join(directory, path), allow_pickle=True) as data:
                id = Path(path).stem
                names = data["Names"]
                positions = data["Positions"]
                self.GuidanceTemplates[id] = GuidanceModule.Guidance(
                    id, names, positions
                )
                print("Added Guidance:", id)

        self.GuidanceNames = sorted(self.GuidanceTemplates.keys())
        self.GuidanceControl.Positions = self.GuidanceTemplates["Idle"].Positions.copy()

        self.ContactBones = [
            Definitions.LeftAnkleName,
            Definitions.LeftBallName,
            Definitions.RightAnkleName,
            Definitions.RightBallName,
        ]
        self.ContactIndices = self.Actor.Skeleton.Hierarchy.GetBoneIndices(
            self.ContactBones
        )

        self.LeftLegIK = LegIK(
            self.Actor.Skeleton.CreateIK(
                Definitions.LeftHipName,
                Definitions.LeftAnkleName,
            ),
            self.Actor.Skeleton.CreateIK(
                Definitions.LeftAnkleName,
                Definitions.LeftBallName,
            ),
        )

        self.RightLegIK: LegIK = LegIK(
            self.Actor.Skeleton.CreateIK(
                Definitions.RightHipName,
                Definitions.RightAnkleName,
            ),
            self.Actor.Skeleton.CreateIK(
                Definitions.RightAnkleName,
                Definitions.RightBallName,
            ),
        )
        self.Sequence = None

    def Update(self, trajectory, guidance_pose, dt, prediction_frequency):
        self.Control(trajectory, guidance_pose)

        # Keep prediction, blend and playback on the same scaled clock.
        if (
            self.Sequence is None
            or self.Sequence.Timestamps[0] <= -1.0 / prediction_frequency
        ):
            self.PredictSequence()
        self.Animate(dt)

    def Control(self, trajectory, guidance_pose):
        self.SimulationObject = trajectory
        speed = Vector3.Length(self.SimulationObject.GetVelocity(0))

        if speed < 0.1:
            self.GuidanceControl.Positions = self.GuidanceTemplates[
                "Idle"
            ].Positions.copy()
        else:
            self.GuidanceControl.Positions = guidance_pose.copy()

        # Seed the first prediction from the navigation trajectory.
        if self.Sequence is None:
            self.RootControl.Transforms = trajectory.Transforms.copy()
            self.RootControl.Velocities = trajectory.Velocities.copy()
        else:
            # Trajectory
            self.RootControl.Transforms = Transform.Interpolate(
                self.SimulationObject.Transforms,
                self.Sequence.Trajectory.Transforms,
                self.TrajectoryCorrection,
            )
            times = self.RootControl.Timestamps
            offsets = (
                Transform.GetPosition(self.RootControl.Transforms)
                - self.Actor.Skeleton.GetRootPosition()
            )
            weightedOffsets = times[:, None] * offsets
            squaredTimes = times * times
            for index in range(self.RootControl.SampleCount):
                self.RootControl.Velocities[index] = Tensor.Sum(
                    weightedOffsets[index:], axis=0, keepDim=False
                ) / Tensor.Sum(squaredTimes[index:], axis=0, keepDim=False)
            self.RootControl.Velocities = Vector3.Lerp(
                self.RootControl.Velocities,
                self.Sequence.Trajectory.Velocities,
                self.TrajectoryCorrection,
            )

    def PredictSequence(self):
        inputs = FeedTensor("X", self.Model.input_dim())

        root = self.Actor.Skeleton.Root

        transforms = Transform.TransformationTo(
            self.Actor.Skeleton.GetTransforms(), root
        )
        velocities = Vector3.DirectionTo(self.Actor.Skeleton.GetVelocities(), root)
        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)

        futureRootTransforms = Transform.TransformationTo(
            self.RootControl.Transforms, root
        )
        futureRootVelocities = Vector3.DirectionTo(self.RootControl.Velocities, root)

        inputs.FeedVector3(
            Transform.GetPosition(futureRootTransforms), x=True, y=False, z=True
        )
        inputs.FeedVector3(
            Transform.GetAxisZ(futureRootTransforms), x=True, y=False, z=True
        )
        inputs.FeedVector3(futureRootVelocities, x=True, y=False, z=True)

        inputs.Feed(self.GuidanceControl.Positions)

        outputs = self.Model(
            inputs.GetTensor().reshape(1, -1), iterations=self.NetworkIterations
        )
        outputs = outputs.reshape(self.SequenceLength, -1)
        outputs = ReadTensor("Y", Tensor.ToNumPy(outputs))

        # Generate Sequence
        futureRootVectors = outputs.ReadVector3()
        futureRootDelta = Tensor.ZerosLike(futureRootVectors)
        for i in range(1, self.SequenceLength):
            futureRootDelta[i] = futureRootDelta[i - 1] + futureRootVectors[i]
        futureRootTransforms = Transform.TransformationFrom(
            Transform.DeltaXZ(futureRootDelta), root
        )
        futureRootVelocities = Tensor.ZerosLike(futureRootVectors)
        futureRootVelocities[..., [0, 2]] = (
            futureRootVectors[..., [0, 2]] * self.SequenceFPS
        )
        futureRootVelocities = Vector3.DirectionFrom(
            futureRootVelocities, futureRootTransforms
        )

        futureMotionTransforms = Transform.TransformationFrom(
            Transform.TR(
                outputs.ReadVector3(self.Actor.Skeleton.Hierarchy.BoneCount),
                outputs.ReadRotation3D(self.Actor.Skeleton.Hierarchy.BoneCount),
            ),
            futureRootTransforms.reshape(self.SequenceLength, 1, 4, 4),
        )
        futureMotionVelocities = Vector3.DirectionFrom(
            outputs.ReadVector3(self.Actor.Skeleton.Hierarchy.BoneCount),
            futureRootTransforms.reshape(self.SequenceLength, 1, 4, 4),
        )

        self.Sequence = Sequence(
            self.ControlSeries,
            RootModule.Series(
                self.ControlSeries, futureRootTransforms, futureRootVelocities
            ),
            MotionModule.Series(
                self.ControlSeries,
                list(self.Actor.Skeleton.Hierarchy.BoneNames),
                futureMotionTransforms,
                futureMotionVelocities,
            ),
            previous=self.Sequence,
        )
        self.Sequence.Connect(self.Actor.Skeleton, self.ConnectionPower)

        # Predict Contacts
        inputs = FeedTensor("X", self.PostProcessor.input_dim())

        currentTransforms = self.Actor.Skeleton.GetTransforms(self.ContactIndices)
        currentVelocities = self.Actor.Skeleton.GetVelocities(self.ContactIndices)
        targetTransforms = self.Sequence.Motion.GetTransforms(self.ContactBones)[
            1:, :, :
        ]
        targetVelocities = self.Sequence.Motion.GetVelocities(self.ContactBones)[
            1:, :, :
        ]
        delta_distances = Vector3.Distance(
            Transform.GetPosition(currentTransforms),
            Transform.GetPosition(targetTransforms),
        )
        delta_angles = Rotation.Angle(
            Transform.GetRotation(currentTransforms),
            Transform.GetRotation(targetTransforms),
        )
        delta_velocities = Vector3.Distance(currentVelocities, targetVelocities)

        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)
        inputs.Feed(delta_distances)
        inputs.Feed(delta_angles)
        inputs.Feed(delta_velocities)

        contacts = Tensor.ToNumPy(
            self.PostProcessor(inputs.GetTensor()).reshape(
                self.SequenceLength, len(self.ContactBones)
            )
        )
        self.Sequence.Contacts = Tensor.Pow(
            Tensor.Clamp(contacts, 0, 1), self.ContactPower
        )

    def Animate(self, dt):
        requiredSpeed = (
            Vector3.Distance(
                self.Actor.Skeleton.GetRootPosition(),
                self.SimulationObject.GetPosition(0),
            )
            + self.SimulationObject.GetLength()
        ) / self.SequenceWindow
        predictedSpeed = self.Sequence.GetLength() / self.SequenceWindow
        if requiredSpeed > 0.1 and predictedSpeed > 0.1:
            ts = requiredSpeed / predictedSpeed
            sync = 1.0
        else:
            ts = 1.0
            sync = 0.0
        self.Timescale = Tensor.InterpolateDt(
            self.Timescale, ts, dt, self.TimescaleSensitivity
        )
        self.Timescale = Tensor.Clamp(self.Timescale, 1.0, self.MaxTimescale)
        self.Synchronization = Tensor.InterpolateDt(
            self.Synchronization, sync, dt, self.TimescaleSensitivity
        )

        skeleton = self.Actor.Skeleton
        contacts = self.Sequence.Advance(
            skeleton, dt * self.Timescale, self.EulerIntegration
        )
        skeleton.RestoreBoneLengths()
        skeleton.RestoreBoneAlignments()
        if self.SolveIK:
            leftPole = Vector3.PositionFrom(
                Vector3.UnitZ(), skeleton.GetTransforms(Definitions.LeftKneeName)
            )
            rightPole = Vector3.PositionFrom(
                Vector3.UnitZ(), skeleton.GetTransforms(Definitions.RightKneeName)
            )
            self.LeftLegIK.Solve(
                contacts[0],
                contacts[1],
                self.SolverIterations,
                self.SolverAccuracy,
                leftPole,
            )
            self.RightLegIK.Solve(
                contacts[2],
                contacts[3],
                self.SolverIterations,
                self.SolverAccuracy,
                rightPole,
            )
        else:
            self.LeftLegIK.ResetTargets()
            self.RightLegIK.ResetTargets()

        self.Actor.SyncToScene()
