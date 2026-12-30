# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Scene graph managing entities, camera, and transform hierarchy."""

from ai4animation.Entity import Entity
from ai4animation.Math import Tensor, Transform, Vector3
from ai4animation.Physics.Geometry import Geometry


class Scene:
    def __init__(self):
        self.Entities = []
        self.Transforms = Transform.Identity(0)
        self.Scales = Vector3.One(0)
        self.Version = 0
        self.Geometry = Geometry(self)

    def Update(self):
        for entity in self.Entities:
            entity.Update()

    def Draw(self):
        for entity in self.Entities:
            entity.Draw()

    def GUI(self):
        for entity in self.Entities:
            entity.GUI()

    def ContainsEntity(self, entity):
        return (
            entity is not None
            and 0 <= entity.Index < len(self.Entities)
            and self.Entities[entity.Index] is entity
        )

    def SetTransforms(self, entity_indices, values):
        self.Transforms[entity_indices] = values
        try:
            indices = tuple(int(index) for index in entity_indices)
        except TypeError:
            indices = (int(entity_indices),)
        self.MarkDirty(indices)

    def MarkDirty(self, entity_indices):
        entities = (
            self.Entities[int(index)]
            for index in entity_indices
            if 0 <= int(index) < len(self.Entities)
        )
        self.Geometry.MarkDirty(entities)

    def DrawColliders(self):
        for collider in self.Geometry.Colliders:
            if collider.Enabled and self.ContainsEntity(collider.Entity):
                collider.DrawGeometry()

    def AddEntity(self, name, position=None, rotation=None, parent=None):
        self.Transforms = Tensor.Concat((self.Transforms, Transform.Identity(1)), 0)
        self.Scales = Tensor.Concat((self.Scales, Vector3.One(1)), 0)
        instance = Entity(len(self.Entities), name, position, rotation, parent)
        self.Entities.append(instance)
        self.Version += 1
        return instance

    def RemoveEntity(self, entity):
        """Remove an entity and its complete descendant hierarchy."""
        if entity not in self.Entities:
            raise ValueError("Entity does not belong to this scene.")

        subtree = [entity]
        index = 0
        while index < len(subtree):
            subtree.extend(subtree[index].Children)
            index += 1

        subtree_set = set(subtree)
        remaining = [item for item in self.Entities if item not in subtree_set]
        remaining_indices = [item.Index for item in remaining]

        for item in reversed(subtree):
            for component in item.Components.values():
                component.Destroy()

        if entity.Parent is not None:
            entity.Parent.Children.remove(entity)

        self.Entities = remaining
        self.Transforms = self.Transforms[remaining_indices]
        self.Scales = self.Scales[remaining_indices]

        for index, item in enumerate(self.Entities):
            item.Index = index
            item.Successors = []
        for item in self.Entities:
            if item.Parent is not None:
                item.Parent.AddSuccessor(item)

        for item in subtree:
            item.Index, item.Parent = -1, None
            item.Children, item.Successors = [], []

        self.Version += 1

    def PrintHierarchy(self):
        for entity in self.Entities:
            if entity.Parent is None:
                entity.PrintHierarchy()

    def DrawHierarchy(self):
        for entity in self.Entities:
            if entity.Name != "Camera":  # Buggy for now...
                if entity.Parent is None:
                    entity.DrawHierarchy()

    def DrawHandles(self):
        for entity in self.Entities:
            if entity.Name != "Camera":  # Buggy for now...
                entity.DrawHandle()

    def DrawLabels(self):
        for entity in self.Entities:
            if entity.Name != "Camera":  # Buggy for now...
                entity.DrawLabel()
