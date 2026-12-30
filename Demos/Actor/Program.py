# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
from pathlib import Path

from ai4animation import Actor, AI4Animation, Rotation, Tensor, Time, Utility, Vector3

SCRIPT_DIR = Path(__file__).parent
ASSETS_PATH = str(SCRIPT_DIR.parent / "_ASSETS_/Cranberry")

Definitions = Utility.LoadModule(
    os.path.join(ASSETS_PATH, "Definitions.py"), "Definitions"
)


class Program:
    def Start(self):
        entity = AI4Animation.Scene.AddEntity("Actor")
        model_path = os.path.join(ASSETS_PATH, "Model.glb")
        self.Actor = entity.AddComponent(Actor(model_path, Definitions.FULL_BODY_NAMES))
        self.Actor.Entity.SetPosition(Vector3.Create(0, 0, 0))

    def Update(self):
        self.Actor.Entity.SetRotation(Rotation.Euler(0, 120 * Time.TotalTime, 0))
        # self.Actor.Entity.SetScale(
        #     Vector3.Create(
        #         1.0 + Tensor.Abs(Tensor.Sin(2 * Time.TotalTime)),
        #         1.0 + Tensor.Abs(Tensor.Sin(2 * Time.TotalTime)),
        #         1.0 + Tensor.Abs(Tensor.Sin(2 * Time.TotalTime)),
        #     )
        # )
        self.Actor.SyncFromScene()


def main():
    AI4Animation(Program())


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    main()
