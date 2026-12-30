# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import raylib as rl
from ai4animation import AI4Animation, MeshRenderer

RESOLUTION = 30


def CreateCube(
    name, width=1.0, height=1.0, length=1.0, position=None, rotation=None, parent=None
):
    entity = AI4Animation.Scene.AddEntity(name, position, rotation, parent)
    model = rl.LoadModelFromMesh(rl.GenMeshCube(width, height, length))
    entity.AddComponent(MeshRenderer(model))
    return entity


def CreateSphere(name, radius=0.5, position=None, rotation=None, parent=None):
    entity = AI4Animation.Scene.AddEntity(name, position, rotation, parent)
    model = rl.LoadModelFromMesh(rl.GenMeshSphere(radius, RESOLUTION, RESOLUTION))
    entity.AddComponent(MeshRenderer(model))
    return entity


def CreatePlane(name, width=1.0, length=1.0, position=None, rotation=None, parent=None):
    """Create a flat plane in the local XZ plane."""
    entity = AI4Animation.Scene.AddEntity(name, position, rotation, parent)
    model = rl.LoadModelFromMesh(rl.GenMeshPlane(width, length, 1, 1))
    entity.AddComponent(MeshRenderer(model))
    return entity


def CreateCylinder(
    name, radius=0.5, height=1.0, position=None, rotation=None, parent=None
):
    entity = AI4Animation.Scene.AddEntity(name, position, rotation, parent)
    model = rl.LoadModelFromMesh(rl.GenMeshCylinder(radius, height, RESOLUTION))
    entity.AddComponent(MeshRenderer(model))
    return entity


def CreateCone(name, radius=0.5, height=1.0, position=None, rotation=None, parent=None):
    entity = AI4Animation.Scene.AddEntity(name, position, rotation, parent)
    model = rl.LoadModelFromMesh(rl.GenMeshCone(radius, height, RESOLUTION))
    entity.AddComponent(MeshRenderer(model))
    return entity
