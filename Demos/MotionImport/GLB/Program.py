# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

from ai4animation import Actor, AI4Animation, Motion, Time, Utility

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent.parent / "_ASSETS_/Cranberry")

Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)


class Program:
    def __init__(self, path):
        self.Path = path

    def Start(self):
        glb_motion = Motion.LoadFromGLB(self.Path, names=Definitions.FULL_BODY_NAMES)
        # glb_motion.SaveToNPZ(glb_motion.Name)
        # npz_motion = Motion.Load(glb_motion.Name)
        self.Motion = glb_motion
        self.Mirror = False

        self.Pose = None

        self.Actor = AI4Animation.Scene.AddEntity("Actor").AddComponent(
            Actor(
                os.path.join(ASSETS_PATH, "Model.glb"),
                Definitions.FULL_BODY_NAMES,
            )
        )

    def Update(self):
        timestamp = Time.TotalTime % self.Motion.TotalTime
        self.Pose = self.Motion.GetTransforms(
            timestamps=timestamp, mirrored=self.Mirror
        )
        self.Actor.Skeleton.SetTransforms(
            self.Motion.GetTransforms(
                timestamps=timestamp,
                bones=list(self.Actor.Skeleton.Hierarchy.BoneNames),
                mirrored=self.Mirror,
            )
        )
        self.Actor.SyncToScene()

    # def GUI(self, standalone):
    #     standalone.Draw.Text3D(self.Motion.Hierarchy.BoneNames, Tensor.GetPosition(self.Pose), size=0.0125, color=standalone.Color.BLACK)

    # def Draw(self, standalone):
    #     standalone.Draw.Matrix(self.Pose, size=0.5, axisSize=0.25)


def main():
    AI4Animation(Program("cranberry.glb"))


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
