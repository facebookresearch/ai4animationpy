# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

from ai4animation import (
    AI4Animation,
    ContactModule,
    Dataset,
    MirrorModule,
    MotionEditor,
    MotionModule,
    RootModule,
    Utility,
    Vector3,
)

SCRIPT_DIR = Path(__file__).parent

DATASET_PATH = os.path.join(SCRIPT_DIR, "bvh/NPZ")

ASSETS_PATH = str(SCRIPT_DIR.parent.parent / "_ASSETS_/Geno")
MODEL_PATH = os.path.join(ASSETS_PATH, "Model.glb")
Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)


class Program:
    def Start(self):
        self.Dataset = Dataset(
            DATASET_PATH,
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
                lambda x: ContactModule(
                    x,
                    [
                        (Definitions.LeftAnkleName, 0.25),
                        (Definitions.LeftBallName, 0.25),
                        (Definitions.RightAnkleName, 0.25),
                        (Definitions.RightBallName, 0.25),
                    ],
                ),
                lambda x: MirrorModule(
                    x,
                    Vector3.Axis.ZPositive,
                    correction=Vector3.Create(180, 0, 180),
                    map=MirrorModule.Map.All,
                ),
            ],
        )
        self.Editor = AI4Animation.Scene.AddEntity("MotionEditor").AddComponent(
            MotionEditor(
                self.Dataset,
                MODEL_PATH,
                Definitions.FULL_BODY_NAMES,
            )
        )
        AI4Animation.Standalone.Camera.SetTarget(self.Editor.Actor.Entity)

    def Update(self):
        pass


def main():
    AI4Animation(Program())


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
