# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

import torch
from ai4animation import (
    Actor,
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
RESOLUTION = 11
INPUT_DIM = RESOLUTION * len(BONES) * 9
OUTPUT_DIM = len(Definitions.FULL_BODY_NAMES) * 9

MAX_FILES = None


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
            max_files=MAX_FILES,
        )

        self.DataSampler = DataSampler(
            self.Dataset,
            framerate=FRAMERATE,
            batch_size=BATCH_SIZE,
            function=self.GetTrainingFeatures,
        )

        self.RootSmoothing = 0.5

        self.ControlSeries = TimeSeries(start=-0.5, end=0.5, samples=RESOLUTION)

        self.Network = Tensor.ToDevice(
            MultiLayerPerceptron.Model(
                input_dim=INPUT_DIM, output_dim=OUTPUT_DIM, hidden_dim=2048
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

        self.Paused = False
        self.Trainer = self.Training()

    def Standalone(self):
        self.Editor = AI4Animation.Scene.AddEntity("Editor").AddComponent(
            MotionEditor(
                self.Dataset,
                os.path.join(ASSETS_PATH, "Model.glb"),
                Definitions.FULL_BODY_NAMES,
            )
        )
        self.Simulated = AI4Animation.Scene.AddEntity("Simulated").AddComponent(
            Actor(
                os.path.join(ASSETS_PATH, "Model.glb"),
                Definitions.FULL_BODY_NAMES,
            )
        )
        AI4Animation.Standalone.Camera.SetTarget(self.Editor.Actor.Entity)
        gui = AI4Animation.GUI
        color = AI4Animation.Color.GetColor
        self.Panel = gui.Canvas(
            pos=(0.82, 0.25),
            size=(0.17, 0.132),
            label="Motion Grounding",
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
        self.OffsetY = self.Panel.AddItem(
            gui.Slider(
                size=(0.91, 0.033), value=0.0, min=-1.0, max=1.0, label="Offset Y"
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

        rand_noise = Tensor.RandomUniform(min=0.0, max=0.1)
        rand_scale = Tensor.RandomUniform(min=0.75, max=1.25)
        rand_height = Tensor.RandomUniform(min=-0.2, max=1.0)
        ###
        ###Inputs
        ###
        inputs = FeedTensor("X", (len(timestamps), INPUT_DIM))

        root = motion.GetModule(RootModule).GetTransforms(
            timestamps,
            mirrored=mirrored,
            smoothing=self.RootSmoothing,
        )

        yOffset = Transform.T(Vector3.Create(0.0, rand_height, 0.0))
        trajectories = motion.GetModule(MotionModule).GetTransforms(
            self.ControlSeries.SimulateTimestamps(timestamps),
            BONES,
            mirrored=mirrored,
        )
        trajectories = Transform.TransformationFrom(trajectories, yOffset)

        transforms = Transform.TransformationTo(
            trajectories,
            root.reshape(-1, 1, 1, 4, 4),
        )
        positions = Transform.GetPosition(transforms)
        inputs.Feed(positions * rand_scale)
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))

        inputs = inputs.GetTensor()
        inputs += rand_noise * torch.randn_like(inputs)

        ###
        # Outputs
        ###
        outputs = FeedTensor("Y", (len(timestamps), OUTPUT_DIM))

        pose_transforms = Transform.TransformationTo(
            motion.GetTransforms(timestamps, Definitions.FULL_BODY_NAMES, mirrored),
            root.reshape(-1, 1, 4, 4),
        )

        outputs.Feed(Transform.GetPosition(pose_transforms) * rand_scale)
        outputs.Feed(Transform.GetAxisZ(pose_transforms))
        outputs.Feed(Transform.GetAxisY(pose_transforms))

        outputs = outputs.GetTensor()

        return (inputs, outputs)

    def GetEditorFeatures(self):
        features = FeedTensor("X", INPUT_DIM)
        motion = self.Editor.Motion
        timestamp = self.Editor.Timestamp
        mirrored = self.Editor.Mirror

        root = motion.GetModule(RootModule).GetTransforms(
            timestamp,
            mirrored=mirrored,
            scale=self.Editor.Scale,
            smoothing=self.RootSmoothing,
        )

        offset = Transform.T(Vector3.Create(0.0, self.OffsetY.GetValue(), 0.0))

        # Trajectories
        trajectories = motion.GetModule(MotionModule).ComputeSeries(
            timestamp,
            BONES,
            self.ControlSeries,
            mirrored=mirrored,
            scale=self.Editor.Scale,
        )

        trajectories.Transforms = Transform.TransformationFrom(
            trajectories.Transforms, offset
        )
        trajectories.Draw()

        trajectories.Transforms = Transform.TransformationTo(
            trajectories.Transforms, root.reshape(-1, 1, 4, 4)
        )

        transforms = trajectories.Transforms
        features.Feed(Transform.GetPosition(transforms))
        features.Feed(Transform.GetAxisZ(transforms))
        features.Feed(Transform.GetAxisY(transforms))

        return features.GetTensor()

    def Draw(self):
        self.Network.eval()
        with torch.no_grad():
            yPred = self.Network(self.GetEditorFeatures())
            output = ReadTensor("Y", Tensor.ToNumPy(yPred))

            motion = self.Editor.Motion
            timestamp = self.Editor.Timestamp
            mirrored = self.Editor.Mirror

            root = motion.GetModule(RootModule).GetTransforms(
                timestamp,
                mirrored=mirrored,
                scale=self.Editor.Scale,
                smoothing=self.RootSmoothing,
            )

            pose = Transform.TransformationFrom(
                Transform.TR(
                    output.ReadVector3((1, len(Definitions.FULL_BODY_NAMES))),
                    output.ReadRotation3D((1, len(Definitions.FULL_BODY_NAMES))),
                ),
                root,
            )

            self.Simulated.Skeleton.Root = root
            self.Simulated.Skeleton.SetTransforms(pose)
            self.Simulated.SyncToScene()

        self.Network.train()

    def GUI(self):
        self.PauseButton.Label = "Resume Training" if self.Paused else "Pause Training"
        self.Panel.GUI()
        self.Paused = self.PauseButton.Active


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    AI4Animation(Program())
