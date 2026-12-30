# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Mesh renderer component for displaying skinned GLB meshes on actors."""

from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Component import Component
from ai4animation.Math import Quaternion, Vector3


class MeshRenderer(Component):
    def __init__(self, model):
        self.SourceModel = model

    def Start(self):
        self.Model = AI4Animation.Standalone.RenderPipeline.RegisterModel(
            self.Entity.Name, self.SourceModel, None
        )

    def Update(self):
        self.Model.position = Vector3.ToRayLib(self.Entity.GetPosition())
        angle, axis = Quaternion.ToAngleAxis(
            Quaternion.FromMatrix(self.Entity.GetRotation())
        )
        self.Model.rotationAxis = Vector3.ToRayLib(axis)
        self.Model.rotationAngle = angle
        self.Model.scale = Vector3.ToRayLib(self.Entity.GetScale())

    def Destroy(self):
        if AI4Animation.Standalone.RenderPipeline.HasModel(self.SourceModel):
            AI4Animation.Standalone.RenderPipeline.UnregisterModel(self.SourceModel)
