# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Skeletal actor component with model, scene entities, and visualization."""

import raylib as rl
from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Animation.Hierarchy import Hierarchy
from ai4animation.Animation.Skeleton import Skeleton
from ai4animation.Components.Component import Component
from ai4animation.Math import Tensor, Transform


class ActorVisibilityControl:
    def __init__(self, button):
        self.Button = button

    @property
    def Canvas(self):
        return self.Button.Canvas

    @Canvas.setter
    def Canvas(self, value):
        self.Button.Canvas = value

    @property
    def Rectangle(self):
        return self.Button.Rectangle

    @Rectangle.setter
    def Rectangle(self, value):
        self.Button.Rectangle = value

    def GUI(self):
        if self.Button.IsPressed():
            self.Button.Active = not self.Button.Active
        rectangle = self.Canvas.ToCanvas(self.Rectangle)
        active = self.Button.Active
        background = (
            (0.22, 0.25, 0.27)
            if self.Button.IsHovered()
            else (0.16, 0.22, 0.24)
            if active
            else (0.11, 0.12, 0.13)
        )
        rl.DrawRectangleRec(
            rectangle.Screen().Tuple(), AI4Animation.Color.GetColor(*background)
        )
        rl.DrawRectangleLinesEx(rectangle.Screen().Tuple(), 1.0, self.Canvas.FrameColor)
        AI4Animation.Draw.Text(
            self.Button.Label.removeprefix("Show "),
            rectangle.x + rectangle.width * 0.035,
            rectangle.y + (rectangle.height - 0.012) / 2.0,
            0.012,
            AI4Animation.Color.WHITE if active else AI4Animation.Color.LIGHTGRAY,
        )
        self.DrawState(rectangle, active)

    @staticmethod
    def DrawState(rectangle, active):
        badge = AI4Animation.GUI.Rectangle(
            rectangle.x + rectangle.width * 0.80,
            rectangle.y + rectangle.height * 0.18,
            rectangle.width * 0.16,
            rectangle.height * 0.64,
        )
        color = (
            AI4Animation.Color.GetColor(0.48, 0.80, 0.80)
            if active
            else AI4Animation.Color.GetColor(0.53, 0.56, 0.59)
        )
        rl.DrawRectangleRec(
            badge.Screen().Tuple(),
            AI4Animation.Color.GetColor(0.11, 0.15, 0.16)
            if active
            else AI4Animation.Color.GetColor(0.16, 0.17, 0.18),
        )
        AI4Animation.Draw.Text(
            "ON" if active else "OFF",
            badge.x + badge.width / 2.0,
            badge.y + (badge.height - 0.009) / 2.0,
            0.009,
            color,
            pivot=0.5,
        )


class Actor(Component):
    def __init__(self, model_path=None, bone_names=None, hierarchy=None):
        self.ModelPath = model_path
        self.SelectedBoneNames = bone_names
        self.SourceHierarchy = hierarchy

    def Start(self):
        source_hierarchy = self.SourceHierarchy
        bone_names = self.SelectedBoneNames

        if source_hierarchy is None and self.ModelPath is None:
            print("Error: Actor requires at least a Hierarchy or a model path.")
            return

        self.Model = None
        if self.ModelPath is not None:
            if self.ModelPath.lower().endswith(".fbx"):
                from ai4animation.Data.FBXImporter import FBX

                self.Model = FBX.Create(self.ModelPath)
            else:
                from ai4animation.Data.GLBImporter import GLB

                self.Model = GLB.Create(self.ModelPath)

        if source_hierarchy is not None:
            names, parents, transforms = (
                source_hierarchy.BoneNames,
                source_hierarchy.ParentNames,
                None,
            )
        else:
            names, parents, transforms = (
                self.Model.JointNames,
                self.Model.JointParents,
                self.Model.JointMatrices,
            )

        self.Entities = self.CreateEntities(names, parents, transforms)

        if source_hierarchy is not None and self.Model is not None:
            self.AssignZeroPose(self.Model.JointNames, self.Model.JointMatrices)

        selected = list(bone_names) if bone_names is not None else list(names)

        missing = [n for n in selected if n not in self.NameToEntity]
        if missing:
            raise ValueError(
                f"Actor: selected bones {missing} absent from scene entities "
                f"(full namespace has {len(self.NameToEntity)} entities): "
                f"{self.GetSceneBoneNames()}"
            )

        hierarchy = (
            source_hierarchy
            if source_hierarchy is not None
            else Hierarchy(names, parents)
        )

        self.Skeleton = Skeleton(
            Hierarchy(selected, hierarchy.FindParentNames(selected, selected)),
            root=self.Entity.GetTransform(),
            transforms=self.GetSceneTransforms(selected),
        )
        self.BuildSyncMap()

    def Update(self):
        pass

    def CreateCopy(self, name=None):
        entity = AI4Animation.Scene.AddEntity(
            self.Entity.Name if name is None else name
        )
        if self.ModelPath is not None:
            return entity.AddComponent(
                Actor(self.ModelPath, self.Skeleton.Hierarchy.BoneNames)
            )
        return entity.AddComponent(Actor(hierarchy=self.Skeleton.Hierarchy))

    def GetBoneEntity(self, name):
        entity = self.NameToEntity.get(name)
        if entity is None:
            print(f"Entity with name '{name}' could not be found.")
        return entity

    def GetBoneEntities(self, names=None):
        if names is None:
            names = list(self.Skeleton.Hierarchy.BoneNames)
        return [self.NameToEntity[name] for name in names]

    def GetBoneEntityIndices(self, names=None):
        if names is None:
            names = list(self.Skeleton.Hierarchy.BoneNames)
        return [self.NameToEntity[name].Index for name in names]

    def GetSceneBoneNames(self):
        return [entity.Name for entity in self.Entities]

    def GetSceneParentNames(self):
        return [
            entity.Parent.Name if entity.Parent is not self.Entity else None
            for entity in self.Entities
        ]

    def SetSceneTransforms(self, values, names=None):
        indices = (
            self.GetBoneEntityIndices(names)
            if names is not None
            else [entity.Index for entity in self.Entities]
        )
        AI4Animation.Scene.SetTransforms(indices, values)

    def GetSceneTransforms(self, names=None):
        indices = (
            self.GetBoneEntityIndices(names)
            if names is not None
            else [entity.Index for entity in self.Entities]
        )
        return AI4Animation.Scene.Transforms[indices]

    def BuildSyncMap(self):
        pending = set(self.Entities)
        entities = [self.Entity]
        slots = {self.Entity: 0}
        bones = {
            name: index for index, name in enumerate(self.Skeleton.Hierarchy.BoneNames)
        }
        levels = []
        passive_slots = []
        passive_parents = []

        while pending:
            level = sorted(
                (entity for entity in pending if entity.Parent in slots),
                key=lambda entity: entity.Index,
            )
            if not level:
                raise ValueError("Actor scene hierarchy contains a cycle.")
            for entity in level:
                slots[entity] = len(entities)
                entities.append(entity)

            mapped = [(slots[entity], bones.get(entity.Name)) for entity in level]
            driven = [(slot, bone) for slot, bone in mapped if bone is not None]
            passive = [slot for slot, bone in mapped if bone is None]
            parents = [slots[entities[slot].Parent] for slot in passive]
            levels.append(
                (
                    [slot for slot, _ in driven],
                    [bone for _, bone in driven],
                    passive,
                    parents,
                )
            )
            passive_slots.extend(passive)
            passive_parents.extend(parents)
            pending.difference_update(level)

        self._SyncIndices = [entity.Index for entity in entities]
        self._SyncLevels = levels
        self._SyncPassiveSlots = passive_slots
        self._SyncPassiveParents = passive_parents
        current = AI4Animation.Scene.Transforms[self._SyncIndices]
        self._SyncLocals = Tensor.Copy(current)
        self._CacheSyncLocals(current)

    def _CacheSyncLocals(self, transforms):
        if self._SyncPassiveSlots:
            self._SyncLocals[self._SyncPassiveSlots] = Transform.TransformationTo(
                transforms[self._SyncPassiveSlots],
                transforms[self._SyncPassiveParents],
            )
        self._SyncScale = Tensor.Copy(self.Entity.GetScale())

    def SyncToScene(self):
        current = AI4Animation.Scene.Transforms[self._SyncIndices]
        values = Tensor.Copy(current)
        values[0] = self.Skeleton.Root

        if (
            self._SyncPassiveSlots
            and not Tensor.All(self.Entity.GetScale() == self._SyncScale).item()
        ):
            self._CacheSyncLocals(current)

        skeleton = self.Skeleton.GetTransforms()
        for driven, bones, passive, parents in self._SyncLevels:
            if driven:
                values[driven] = skeleton[bones]
            if passive:
                values[passive] = Transform.TransformationFrom(
                    self._SyncLocals[passive], values[parents]
                )

        AI4Animation.Scene.SetTransforms(self._SyncIndices, values)

        # self.Entity.SetScale(self.Skeleton.GetScaleRatio(), fk=False)

    def SyncFromScene(self):
        self.Skeleton.SetRoot(self.Entity.GetTransform())
        for index, name in enumerate(self.Skeleton.Hierarchy.BoneNames):
            entity = self.NameToEntity.get(name)
            if entity is not None:
                self.Skeleton.SetTransforms(entity.GetTransform(), index)

    def AssignZeroPose(self, names, Transforms, entity=None):
        if entity is None:
            entity = self.Entity

        name_to_index = {n: i for i, n in enumerate(names)}
        stack = [entity]
        while stack:
            ent = stack.pop()
            idx = name_to_index.get(ent.Name)
            if idx is not None:
                AI4Animation.Scene.SetTransforms(ent.Index, Transforms[idx])
            stack.extend(ent.Children)

    def CreateEntities(self, names, parents, transforms=None):
        self.NameToEntity = {
            name: AI4Animation.Scene.AddEntity(
                name, position=None, rotation=None, parent=self.Entity
            )
            for name in names
        }
        entities = list(self.NameToEntity.values())

        for name, parent_name in zip(names, parents):
            parent = self.NameToEntity.get(parent_name)
            if parent is not None:
                self.NameToEntity[name].SetParent(parent)

        if transforms is not None:
            self.AssignZeroPose(names, transforms, self.Entity)

        return entities

    def DrawHandle(self):
        self.Entity.DrawHandle()

    def DrawHandles(self):
        for index in range(self.Skeleton.Hierarchy.BoneCount):
            entity = self.NameToEntity.get(self.Skeleton.Hierarchy.BoneNames[index])
            if entity is not None:
                entity.DrawHandle()

    def ShowMesh(self, value):
        if self.Mesh is None:
            return
        if value:
            self.Mesh.Register()
        else:
            if AI4Animation.Standalone.RenderPipeline.HasModel(self.Mesh.Models):
                self.Mesh.Unregister()

    def ToggleMesh(self):
        if self.Mesh is None:
            return
        if AI4Animation.Standalone.RenderPipeline.HasModel(self.Mesh.Models):
            self.Mesh.Unregister()
        else:
            self.Mesh.Register()

    def Standalone(self):
        self.Mesh = None
        self.Button_Mesh = None

        if self.Model is not None:
            self.Mesh = self.Entity.AddComponent(
                AI4Animation.Standalone.CreateSkinnedMeshRenderer(self, self.Model)
            )

        tuples = [
            ("Button_Root", "Show Root"),
            ("Button_Skeleton", "Show Skeleton"),
            ("Button_Velocities", "Show Velocities"),
        ]
        if self.Model is not None:
            tuples.append(("Button_Mesh", "Show Mesh"))
        tuples.extend(
            [
                ("Button_Labels", "Show Labels"),
                ("Button_Hierarchy", "Show Hierarchy"),
            ]
        )

        for button, text in tuples:
            setattr(
                self,
                button,
                AI4Animation.GUI.Button(label=text, state=False),
            )

        if self.Button_Mesh is not None:
            self.Button_Mesh.Active = True

    def GetInspectorControls(self):
        return [
            ActorVisibilityControl(button)
            for button in (
                self.Button_Root,
                self.Button_Skeleton,
                self.Button_Velocities,
                self.Button_Mesh,
                self.Button_Labels,
                self.Button_Hierarchy,
            )
            if button is not None
        ]

    def Draw(self):
        boneSize = 0.0175
        if self.Button_Root.Active:
            AI4Animation.Draw.Transform(self.Skeleton.Root, 0.5)
        if self.Button_Skeleton.Active:
            AI4Animation.Draw.Transform(self.Skeleton.Transforms, 0.25)
            AI4Animation.Draw.Cylinder(
                self.Skeleton.GetPositions(self.Skeleton.Hierarchy.GetParentIndices()),
                self.Skeleton.GetPositions(self.Skeleton.Hierarchy.GetBoneIndices()),
                boneSize,
                0.0,
                10,
                Utility.Opacity(AI4Animation.Color.BLACK, 0.75),
            )
        if self.Button_Velocities.Active:
            AI4Animation.Draw.Vector(
                self.Skeleton.GetPositions(),
                self.Skeleton.Velocities,
                boneSize,
                Utility.Opacity(AI4Animation.Color.BLUE, 0.5),
            )
        if self.Button_Hierarchy.Active:
            self.Entity.DrawHierarchy()

    def GUI(self):
        if self.Button_Labels.Active:
            AI4Animation.Draw.Text3D(
                list(self.Skeleton.Hierarchy.BoneNames),
                self.Skeleton.GetPositions(),
                0.01,
                AI4Animation.Color.BLACK,
            )

        if (
            self.Button_Mesh is not None
            and self.Button_Mesh.Canvas is not None
            and self.Button_Mesh.IsPressed()
        ):
            self.ToggleMesh()
