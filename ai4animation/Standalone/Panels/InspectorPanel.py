# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from math import isfinite

import raylib as rl
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Math import Rotation, Tensor, Transform

COMPONENTS_START = 0.419


class InspectorPanel:
    def __init__(self):
        self.Canvas = AI4Animation.GUI.Canvas(
            pos=(0.156, 0.065), size=(0.14, 0.87), label="Inspector"
        )
        self.Canvas.HeadColor = AI4Animation.Color.GetColor(0.09, 0.10, 0.11, 1.0)
        self.Canvas.BodyColor = AI4Animation.Color.GetColor(0.13, 0.14, 0.15, 0.94)
        self.Canvas.FrameColor = AI4Animation.Color.GetColor(0.27, 0.29, 0.31)
        color = AI4Animation.Color
        self.SectionColor = color.GetColor(0.18, 0.20, 0.23)
        self.CellColor = color.GetColor(0.09, 0.10, 0.11, 0.92)
        self.AxisColors = (
            color.GetColor(0.91, 0.43, 0.43),
            color.GetColor(0.46, 0.78, 0.53),
            color.GetColor(0.43, 0.66, 0.94),
        )
        bounds = self.Canvas.Rectangle
        self.ButtonClose = AI4Animation.GUI.Button(
            pos=(bounds.x + 0.89 * bounds.width, bounds.y + 0.004 * bounds.height),
            size=(0.07 * bounds.width, 0.027 * bounds.height),
            label="X",
            state=False,
            color_default=self.SectionColor,
            color_hovered=color.GetColor(0.34, 0.22, 0.24),
            border_default=self.Canvas.FrameColor,
            border_hovered=color.GetColor(0.60, 0.36, 0.39),
        )
        self.Entity = None
        self.Sections = []
        self.Controls = []
        self.ComponentRows = []
        self.EntityName = self.Canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                self.DrawEntityName, pos=(0.06, 0.044), size=(0.88, 0.024)
            )
        )
        self.EntityMetadata = self.Canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                self.DrawEntityMetadata, pos=(0.06, 0.071), size=(0.88, 0.019)
            )
        )
        self.WorldTransformReadout = self.Canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                self.DrawWorldTransform, pos=(0.06, 0.101), size=(0.88, 0.128)
            )
        )
        self.LocalTransformReadout = self.Canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                self.DrawLocalTransform, pos=(0.06, 0.241), size=(0.88, 0.128)
            )
        )
        self.ComponentsHeading = self.Canvas.AddItem(
            AI4Animation.GUI.DrawItem(
                self.DrawComponentsHeading, pos=(0.06, 0.385), size=(0.88, 0.025)
            )
        )

    def GetComponentControls(self, component):
        getter = getattr(component, "GetInspectorControls", None)
        return list(getter()) if callable(getter) else []

    def ClearControls(self):
        for control in self.Controls:
            self.Canvas.RemoveItem(control)
        self.Controls = []
        self.Sections = []
        self.ComponentRows = []

    def SetEntity(self, entity):
        if entity is self.Entity:
            return
        self.ClearControls()
        self.Entity = entity
        if entity is None:
            return
        sections = [
            (component, self.GetComponentControls(component))
            for component in entity.Components.values()
        ]
        self.Sections = sorted(
            sections,
            key=lambda section: (
                0 if section[1] else 1,
                type(section[0]).__name__,
            ),
        )
        for component, controls in self.Sections:
            name = type(component).__name__
            row = self.Canvas.AddItem(
                AI4Animation.GUI.DrawItem(
                    lambda rectangle, name=name: self.DrawComponent(name, rectangle),
                    pos=(0.06, COMPONENTS_START),
                    size=(0.88, 0.020),
                )
            )
            self.ComponentRows.append(row)
            self.Controls.append(row)
            for control in controls:
                self.Canvas.AddItem(control)
                self.Controls.append(control)

    def Layout(self):
        y = COMPONENTS_START
        for row, (_, controls) in zip(self.ComponentRows, self.Sections):
            row.Rectangle.y = y
            y += 0.024
            for control in controls:
                control.Rectangle = AI4Animation.GUI.Rectangle(0.06, y, 0.88, 0.023)
                y += 0.027
            y += 0.006

    def DrawWorldTransform(self, rectangle):
        self.DrawTransform(
            rectangle,
            "World space",
            self.Entity.GetPosition(),
            self.Entity.GetRotation(),
            self.Entity.GetScale(),
        )

    def DrawLocalTransform(self, rectangle):
        parent = self.Entity.Parent
        position = self.Entity.GetPosition()
        rotation = self.Entity.GetRotation()
        scale = self.Entity.GetScale()
        if parent is not None:
            local = Transform.TransformationTo(
                self.Entity.GetTransform(), parent.GetTransform()
            )
            parentScale = parent.GetScale()
            valid = parentScale != 0.0
            divisor = Tensor.Where(valid, parentScale, 1.0)
            position = Tensor.Where(
                valid, Transform.GetPosition(local) / divisor, float("nan")
            )
            rotation = Transform.GetRotation(local)
            scale = Tensor.Where(valid, scale / divisor, float("nan"))
        self.DrawTransform(rectangle, "Local space", position, rotation, scale)

    def DrawTransform(self, rectangle, space, position, rotation, scale):
        headerHeight = rectangle.height * 0.20
        heading = AI4Animation.GUI.Rectangle(
            rectangle.x, rectangle.y, rectangle.width, headerHeight
        )
        self.DrawSectionHeading(space, heading)

        labelWidth = rectangle.width * 0.28
        columnWidth = (rectangle.width - labelWidth) / 3.0
        columnsX = rectangle.x + labelWidth
        axisY = rectangle.y + headerHeight + rectangle.height * 0.025
        for index, (axis, color) in enumerate(zip("XYZ", self.AxisColors)):
            AI4Animation.Draw.Text(
                axis,
                columnsX + (index + 0.5) * columnWidth,
                axisY,
                0.0115,
                color,
                pivot=0.5,
            )

        rows = (
            ("Position", position),
            ("Rotation", Rotation.ToEuler(rotation)),
            ("Scale", scale),
        )
        rowHeight = rectangle.height * 0.205
        top = rectangle.y + rectangle.height * 0.36
        for index, (label, values) in enumerate(rows):
            y = top + index * rowHeight
            AI4Animation.Draw.Text(
                label,
                rectangle.x + labelWidth * 0.05,
                y + 0.003,
                0.0105,
                AI4Animation.Color.LIGHTGRAY,
            )
            self.DrawTransformValues(columnsX, y, columnWidth, rowHeight, values)

    def DrawTransformValues(self, x, y, width, height, values):
        fontSize = 0.012
        pixelSize = int(AI4Animation.Standalone.ScreenHeight() * fontSize)
        for index, value in enumerate(values):
            cell = AI4Animation.GUI.Rectangle(
                x + index * width, y, width * 0.95, height * 0.88
            )
            screen = cell.Screen()
            rl.DrawRectangleRec(screen.Tuple(), self.CellColor)
            value = float(value)
            if isfinite(value):
                for text in (f"{value:z.3f}", f"{value:z.2f}", f"{value:.1e}", "..."):
                    if (
                        AI4Animation.Font.Measure(text, pixelSize).x
                        <= screen.width * 0.90
                    ):
                        break
            else:
                text = "n/a"
            AI4Animation.Draw.Text(
                text,
                cell.x + cell.width * 0.5,
                cell.y + (cell.height - fontSize) / 2.0,
                fontSize,
                AI4Animation.Color.WHITE,
                pivot=0.5,
            )

    def DrawSectionHeading(self, title, rectangle):
        rl.DrawRectangleRec(rectangle.Screen().Tuple(), self.SectionColor)
        AI4Animation.Draw.Text(
            title,
            rectangle.x + rectangle.width * 0.025,
            rectangle.y + rectangle.height * 0.18,
            rectangle.height * 0.64,
            AI4Animation.Color.WHITE,
        )

    def DrawComponentsHeading(self, rectangle):
        self.DrawSectionHeading("Components", rectangle)

    def DrawEntityName(self, rectangle):
        AI4Animation.Draw.Text(
            str(self.Entity.Name) if self.Entity.Name not in (None, "") else "Entity",
            rectangle.x,
            rectangle.y,
            rectangle.height * 0.68,
            AI4Animation.Color.WHITE,
        )

    def DrawEntityMetadata(self, rectangle):
        AI4Animation.Draw.Text(
            f"Index {self.Entity.Index} | {len(self.Sections)} components",
            rectangle.x,
            rectangle.y,
            rectangle.height * 0.58,
            AI4Animation.Color.LIGHTGRAY,
        )

    def DrawComponent(self, name, rectangle):
        AI4Animation.Draw.Text(
            name,
            rectangle.x,
            rectangle.y,
            rectangle.height * 0.62,
            AI4Animation.Color.WHITE,
        )
        screen = rectangle.Screen()
        rl.DrawLine(
            int(screen.x),
            int(screen.y + screen.height),
            int(screen.x + screen.width),
            int(screen.y + screen.height),
            AI4Animation.Color.GetColor(0.31, 0.33, 0.35),
        )

    def GUI(self):
        if self.Entity is None:
            return
        if self.ButtonClose.IsPressed():
            AI4Animation.Standalone.SceneHierarchyPanel.Select(None)
            self.SetEntity(None)
            return

        self.Layout()
        self.Canvas.GUI()
        self.ButtonClose.GUI()

    def Destroy(self):
        self.ClearControls()
        self.Canvas.RemoveItem(self.EntityName)
        self.Canvas.RemoveItem(self.EntityMetadata)
        self.Canvas.RemoveItem(self.WorldTransformReadout)
        self.Canvas.RemoveItem(self.LocalTransformReadout)
        self.Canvas.RemoveItem(self.ComponentsHeading)
