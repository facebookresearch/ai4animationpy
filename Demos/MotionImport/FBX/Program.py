# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
import sys
from pathlib import Path

from ai4animation import Actor, AI4Animation, Motion, RootModule, Time, Utility, Vector3

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent.parent / "_ASSETS_/Geno")

Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)

sys.path.append(Path(__file__).parent)


class Program:
    def __init__(self, filename):
        self.Filename = filename

    def Start(self):
        self.Motion = Motion.LoadFromFBX(self.Filename)
        self.RootModule = RootModule(
            self.Motion,
            RootModule.Topology.Biped(
                Hip=Definitions.HipName,
                LeftHip=Definitions.LeftHipName,
                RightHip=Definitions.RightHipName,
                LeftShoulder=Definitions.LeftShoulderName,
                RightShoulder=Definitions.RightShoulderName,
            ),
        )

        self.Mirror = False
        self.Pose = None
        entity = AI4Animation.Scene.AddEntity("Actor")
        model_path = os.path.join(ASSETS_PATH, "Model.glb")
        self.Actor = entity.AddComponent(Actor(model_path))
        self.Actor.Entity.SetPosition(Vector3.Create(0, 0, 0))

    def Standalone(self):
        AI4Animation.Standalone.Camera.SetTarget(self.Actor.Entity)

    def Update(self):
        timestamp = Time.TotalTime % self.Motion.TotalTime  # [0]
        self.Pose = self.Motion.GetTransforms(
            timestamps=timestamp, mirrored=self.Mirror
        )
        self.Actor.Skeleton.SetRoot(
            self.RootModule.GetTransforms(timestamp, mirrored=self.Mirror)
        )
        self.Actor.Skeleton.SetTransforms(
            self.Motion.GetTransforms(
                timestamps=timestamp,
                bones=list(self.Actor.Skeleton.Hierarchy.BoneNames),
                mirrored=self.Mirror,
            )
        )
        self.Actor.SyncToScene()


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    AI4Animation(Program("geno.fbx"))
