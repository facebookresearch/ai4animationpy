# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

import numpy as np
from ai4animation import Actor, AI4Animation, Rotation, Transform, Utility

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent / "_ASSETS_/Cranberry")

Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)


class Program:
    def Start(self):
        entity = AI4Animation.Scene.AddEntity("Actor")
        self.Actor = entity.AddComponent(
            Actor(os.path.join(ASSETS_PATH, "Model.glb"), Definitions.FULL_BODY_NAMES)
        )

        self.Hierarchy = self.Actor.Skeleton.Hierarchy
        root_index = self.Hierarchy.ParentIndices.index(None)
        self.Root = self.Actor.Skeleton.GetTransforms(root_index).copy()
        self.BindLocalTransforms = self.Actor.Skeleton.ZeroTransforms.copy()
        self.JointAngles = np.zeros((self.Hierarchy.BoneCount, 3), dtype=np.float32)

    def Standalone(self):
        AI4Animation.Standalone.Camera.SetTarget(self.Actor.Entity)

        gui = AI4Animation.GUI
        color = AI4Animation.Color.GetColor
        self.Canvas = gui.Canvas(
            pos=(0.79, 0.065),
            size=(0.20, 0.91),
            label="Forward Kinematics",
            scale_height=False,
            padding=(0.04, 0.01),
        )
        self.Canvas.HeadColor = color(0.09, 0.10, 0.11)
        self.Canvas.BodyColor = color(0.13, 0.14, 0.15, 0.94)
        self.Canvas.FrameColor = color(0.27, 0.29, 0.31)
        self.Sliders = []
        top = 0.083
        rowHeight = 0.0325
        sliderHeight = 0.0275
        column_x = (0.40, 0.57, 0.74)
        slider_width = 0.17
        for joint_index, joint_name in enumerate(self.Hierarchy.BoneNames):
            row = []
            y = top + joint_index * rowHeight
            self.Canvas.AddItem(
                gui.Label(
                    joint_name,
                    pos=(0.02, y),
                    size=(0.38, sliderHeight),
                    font_size=0.013,
                    color=AI4Animation.Color.WHITE,
                )
            )
            for axis_index, axis_name in enumerate(("X", "Y", "Z")):
                row.append(
                    self.Canvas.AddItem(
                        AI4Animation.GUI.Slider(
                            pos=(column_x[axis_index], y),
                            size=(slider_width, sliderHeight),
                            value=0.0,
                            min=-180.0,
                            max=180.0,
                            label=axis_name,
                        )
                    ).Bind(self.JointAngles, (joint_index, axis_index))
                )
            self.Sliders.append(row)

        self.ResetButton = self.Canvas.AddItem(
            AI4Animation.GUI.Button(
                pos=(0.025, 0.04),
                size=(0.885, 0.033),
                label="Reset",
                state=False,
                toggle=False,
            )
        )

    def Update(self):
        local_transforms = self.BindLocalTransforms.copy()
        delta_rotations = Rotation.Euler(self.JointAngles)
        local_rotations = Rotation.RotationFrom(delta_rotations, local_transforms)
        Transform.SetRotation(local_transforms, local_rotations)

        pose = self.Actor.Skeleton.ComputeFK(local_transforms, root=self.Root)
        self.Actor.Skeleton.SetTransforms(pose)
        self.Actor.SyncToScene()

    def Draw(self):
        pass

    def GUI(self):
        self.Canvas.GUI()
        if self.ResetButton.IsPressed():
            self.JointAngles.fill(0.0)


def main():
    AI4Animation(Program())


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
