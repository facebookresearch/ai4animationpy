# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

import torch
from ai4animation import (
    AI4Animation,
    CosineAnnealingOptimizer,
    DataSampler,
    Dataset,
    FeedTensor,
    MirrorModule,
    MotionEditor,
    MotionModule,
    MultiLayerPerceptron,
    Plotting,
    ReadTensor,
    RootModule,
    Rotation,
    Tensor,
    TimeSeries,
    Transform,
    Utility,
    Vector3,
)

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent.parent / "_ASSETS_/Cranberry")
Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)

EPOCH_COUNT = 150
BATCH_SIZE = 32
FRAMERATE = 30
DRAW_INTERVAL = 500
BONES = Definitions.FULL_BODY_NAMES
FUTURE_SAMPLES = 6
INPUT_DIM = 12 * len(BONES)
OUTPUT_DIM = FUTURE_SAMPLES * 4 + FUTURE_SAMPLES * len(BONES) * 9


class Program:
    def Start(self):
        Utility.SetSeed(23456)

        self.Dataset = Dataset(
            os.path.join(ASSETS_PATH, "Motions"),
            [
                lambda x: RootModule(
                    x,
                    RootModule.Topology.Biped(
                        Hip=Definitions.HipName,
                        LeftHip=Definitions.LeftHipName,
                        RightHip=Definitions.RightHipName,
                        LeftShoulder=Definitions.LeftShoulderName,
                        RightShoulder=Definitions.RightShoulderName,
                    ),
                ),
                lambda x: MotionModule(x),
                lambda x: MirrorModule(
                    x, Vector3.Axis.ZPositive, Vector3.Create(0, 0, 180)
                ),
            ],
        )

        self.DataSampler = DataSampler(
            self.Dataset,
            framerate=FRAMERATE,
            batch_size=BATCH_SIZE,
            function=self.GetTrainingFeatures,
        )

        self.Network = Tensor.ToDevice(
            MultiLayerPerceptron.Model(
                input_dim=INPUT_DIM,
                output_dim=OUTPUT_DIM,
                hidden_dim=1024,
            )
        )

        self.Optimizer = CosineAnnealingOptimizer(
            self.Network.parameters(),
            self.DataSampler.BatchSize,
            self.DataSampler.BatchCount,
        )

        self.LossHistory = Plotting.LossHistory(
            "Loss History",
            self.DataSampler.BatchCount,
            drawInterval=DRAW_INTERVAL,
            yScale="log",
        )

        self.FutureSeries = TimeSeries(start=0.0, end=0.5, samples=FUTURE_SAMPLES)

        self.Paused = False
        self.Trainer = self.Training()

    def Standalone(self):
        self.Editor = AI4Animation.Scene.AddEntity("Editor").AddComponent(
            MotionEditor(
                self.Dataset,
                os.path.join(ASSETS_PATH, "Model.glb"),
                BONES,
            )
        )
        AI4Animation.Standalone.Camera.SetTarget(self.Editor.Actor.Entity)
        gui = AI4Animation.GUI
        color = AI4Animation.Color.GetColor
        self.Panel = gui.Canvas(
            pos=(0.82, 0.25),
            size=(0.17, 0.085),
            label="Sequence Prediction",
            scale_height=False,
            layout="vertical",
            padding=(0.04, 0.01),
            spacing=0.008,
        )
        self.Panel.HeadColor = color(0.09, 0.10, 0.11)
        self.Panel.BodyColor = color(0.13, 0.14, 0.15, 0.94)
        self.Panel.FrameColor = color(0.27, 0.29, 0.31)
        self.PauseButton = self.Panel.AddItem(
            gui.Button(
                size=(0.91, 0.033),
                label="Pause Training",
                state=False,
                color_default=color(0.16, 0.17, 0.18),
                color_hovered=color(0.25, 0.27, 0.29),
                color_active=color(0.20, 0.45, 0.68),
                border_default=self.Panel.FrameColor,
            )
        )

    def Update(self):
        if self.Paused:
            return
        try:
            next(self.Trainer)
        except StopIteration:
            pass

    def Training(self):
        for epoch in range(1, EPOCH_COUNT + 1):
            print("Epoch", epoch)
            for xBatch, yBatch in self.DataSampler.SampleBatchesWithinMotions(
                epoch, EPOCH_COUNT
            ):
                _, loss = self.Network.learn(xBatch, yBatch, epoch == 1)
                self.Optimizer.Update(loss)
                self.LossHistory.Add(loss)
                yield
            self.LossHistory.Print()

    def GetTrainingFeatures(self, batch):
        motion, timestamps = batch
        mirrored = Tensor.RandomBool()

        inputs = FeedTensor("X", (len(timestamps), INPUT_DIM))
        outputs = FeedTensor("Y", (len(timestamps), OUTPUT_DIM))

        smoothing = Tensor.RandomUniform(min=0.0, max=1.0)
        rootInv = Tensor.Inverse(
            motion.GetModule(RootModule).GetTransforms(
                timestamps,
                mirrored=mirrored,
                smoothing=smoothing,
            )
        )

        # Inputs
        # transforms = Transform.TransformationTo(
        transforms = Transform.TransformationFrom(
            motion.GetTransforms(timestamps, BONES, mirrored=mirrored),
            rootInv.reshape(-1, 1, 4, 4),
        )
        # velocities = Vector3.DirectionTo(
        velocities = Vector3.DirectionFrom(
            motion.GetVelocities(timestamps, BONES, mirrored=mirrored),
            rootInv.reshape(-1, 1, 4, 4),
        )
        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)

        # Outputs
        # futureRoot = Transform.TransformationTo(
        futureRoot = Transform.TransformationFrom(
            motion.GetModule(RootModule).GetTransforms(
                self.FutureSeries.SimulateTimestamps(timestamps),
                mirrored=mirrored,
            ),
            rootInv.reshape(-1, 1, 4, 4),
        )
        # futureMotion = Transform.TransformationTo(
        futureMotion = Transform.TransformationFrom(
            motion.GetModule(MotionModule).GetTransforms(
                self.FutureSeries.SimulateTimestamps(timestamps),
                BONES,
                mirrored=mirrored,
            ),
            rootInv.reshape(-1, 1, 1, 4, 4),
        )
        outputs.FeedVector3(Transform.GetPosition(futureRoot), x=True, y=False, z=True)
        outputs.FeedVector3(Transform.GetAxisZ(futureRoot), x=True, y=False, z=True)
        outputs.Feed(Transform.GetPosition(futureMotion))
        outputs.Feed(Rotation.GetAxisZ(futureMotion))
        outputs.Feed(Rotation.GetAxisY(futureMotion))

        return (inputs.GetTensor(), outputs.GetTensor())

    def GetEditorFeatures(self):
        features = FeedTensor("X", INPUT_DIM)
        root = self.Editor.Actor.Skeleton.Root
        transforms = Transform.TransformationTo(
            self.Editor.Actor.Skeleton.GetTransforms(), root
        )
        velocities = Vector3.DirectionTo(
            self.Editor.Actor.Skeleton.GetVelocities(), root
        )
        features.Feed(Transform.GetPosition(transforms))
        features.Feed(Transform.GetAxisZ(transforms))
        features.Feed(Transform.GetAxisY(transforms))
        features.Feed(velocities)
        return features.GetTensor()

    def Draw(self):
        self.Network.eval()
        with torch.no_grad():
            xBatch = self.GetEditorFeatures()
            yPred = Tensor.ToNumPy(self.Network(xBatch))
            output = ReadTensor("Y", yPred)
            root = self.Editor.Actor.Skeleton.Root

            # Trajectory
            futureRoot = Transform.TransformationFrom(
                Transform.TR(
                    output.ReadVector3(FUTURE_SAMPLES, True, False, True),
                    Rotation.Look(
                        output.ReadVector3(FUTURE_SAMPLES, True, False, True),
                        Vector3.UnitY(6),
                    ),
                ),
                root,
            )
            rootSeries = RootModule.Series(self.FutureSeries, futureRoot)
            rootSeries.Draw()

            # Motion
            futureMotion = Transform.TransformationFrom(
                Transform.TR(
                    output.ReadVector3((FUTURE_SAMPLES, len(BONES))),
                    output.ReadRotation3D((FUTURE_SAMPLES, len(BONES))),
                ),
                root,
            )
            motionSeries = MotionModule.Series(self.FutureSeries, BONES, futureMotion)
            motionSeries.Draw()

        self.Network.train()

    def GUI(self):
        self.PauseButton.Label = "Resume Training" if self.Paused else "Pause Training"
        self.Panel.GUI()
        self.Paused = self.PauseButton.Active


def main():
    AI4Animation(Program())


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
