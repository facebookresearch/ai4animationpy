# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from pathlib import Path

import pyray as pr
import raylib as rl
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Collider import Collider
from ai4animation.Math import Tensor, Vector3


class SceneHierarchyPanel:
    ROW_HEIGHT = 0.022
    INDENT = 0.009

    def __init__(self):
        self.Scene = AI4Animation.Scene
        self.Canvas = AI4Animation.GUI.Canvas(
            pos=(0.008, 0.065),
            size=(0.14, 0.87),
            label=lambda: f"Scene ({len(self.Scene.Entities)})",
            layout="vertical",
            padding=(0.045, 0.015, 0.045, 0.015),
            spacing=0.008,
        )
        self.Canvas.HeadColor = AI4Animation.Color.GetColor(0.09, 0.10, 0.11, 1.0)
        self.Canvas.BodyColor = AI4Animation.Color.GetColor(0.13, 0.14, 0.15, 0.94)
        self.Canvas.FrameColor = AI4Animation.Color.GetColor(0.27, 0.29, 0.31)
        self.DebugTextures = []
        self.DebugButtons = []
        self.ButtonHierarchy = self.CreateDebugButton(
            "Hierarchy", "hierarchy.png", 0.17
        )
        self.ButtonColliders = self.CreateDebugButton(
            "Colliders", "colliders.png", 0.34
        )
        self.ButtonBounds = self.CreateDebugButton("Bounds", "bounds.png", 0.51)
        self.ButtonFrustums = self.CreateDebugButton("Frustums", "frustums.png", 0.68)
        self.HierarchyRectangle = AI4Animation.GUI.Rectangle(0.045, 0.105, 0.91, 0.865)
        self.Expanded = {}
        self.ScrollOffset = 0
        self.SelectedEntity = None
        self.HoveredEntity = None

    def CreateDebugButton(self, label, icon, x):
        resource_path = Path(__file__).parents[1] / "resources" / icon
        texture = pr.load_texture(str(resource_path))
        button = AI4Animation.GUI.Button(
            pos=(x, 0.045), size=(0.15, 0.045), label=label, state=False, image=texture
        )
        self.DebugTextures.append(texture)
        self.DebugButtons.append(button)
        self.Canvas.AddItem(button)
        return button

    def MarkCovered(self, root, live, covered):
        stack = [root]
        while stack:
            entity = stack.pop()
            if entity in covered or entity not in live:
                continue
            covered.add(entity)
            stack.extend(entity.Children)

    def AddBranch(self, root, live, visible, rows):
        stack = [(root, 0)]
        while stack:
            entity, depth = stack.pop()
            if entity in visible or entity not in live:
                continue
            visible.add(entity)
            rows.append((entity, depth))

            expanded = self.Expanded.setdefault(entity, entity.Parent is None)
            if expanded:
                children = [child for child in entity.Children if child in live]
                stack.extend((child, depth + 1) for child in reversed(children))

    def ComputeRows(self):
        entities = list(self.Scene.Entities)
        live = set(entities)
        if self.SelectedEntity not in live:
            self.SelectedEntity = None
        self.Expanded = {
            entity: expanded
            for entity, expanded in self.Expanded.items()
            if entity in live
        }

        rows = []
        visible = set()
        covered = set()
        for entity in entities:
            if entity.Parent is None:
                self.MarkCovered(entity, live, covered)
                self.AddBranch(entity, live, visible, rows)
        for entity in entities:
            if entity not in covered:
                self.MarkCovered(entity, live, covered)
                self.AddBranch(entity, live, visible, rows)
        return rows

    def DisplayName(self, entity, available_width):
        name = str(entity.Name) if entity.Name not in (None, "") else "Entity"
        label = name
        max_characters = max(1, int(available_width / (self.ROW_HEIGHT * 0.32)))
        if len(label) > max_characters:
            label = label[: max(1, max_characters - 3)] + "..."
        return label

    def Select(self, entity):
        self.SelectedEntity = None if self.SelectedEntity is entity else entity

    def DrawSelection(self):
        if self.SelectedEntity is not None:
            if self.Scene.ContainsEntity(self.SelectedEntity):
                self.DrawEntityHighlight(self.SelectedEntity, selected=True)
            else:
                self.SelectedEntity = None
        if self.HoveredEntity is not None:
            if not self.Scene.ContainsEntity(self.HoveredEntity):
                self.HoveredEntity = None
            elif self.HoveredEntity is not self.SelectedEntity:
                self.DrawEntityHighlight(self.HoveredEntity, selected=False)

    def GetHighlightBounds(self, entity):
        minimum = maximum = None
        stack = [entity]
        visited = set()
        while stack:
            entity = stack.pop()
            if entity in visited or not self.Scene.ContainsEntity(entity):
                continue
            visited.add(entity)
            stack.extend(entity.Children)
            points = []
            for component in entity.Components.values():
                if not isinstance(component, Collider) or not component.Enabled:
                    continue
                bounds = component.GetWorldBounds()
                if bounds is not None:
                    points.extend(bounds)
            if not points:
                points.append(entity.GetPosition())
            for point in points:
                minimum = point if minimum is None else Tensor.Minimum(minimum, point)
                maximum = point if maximum is None else Tensor.Maximum(maximum, point)
        return minimum - 0.04, maximum + 0.04

    def DrawEntityHighlight(self, entity, selected):
        minimum, maximum = self.GetHighlightBounds(entity)
        offsets = Tensor.Create(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ]
        )
        corners = minimum + offsets * (maximum - minimum)
        camera_position = Vector3.FromRayLib(
            AI4Animation.Standalone.Camera.Camera.position
        )
        distance = float(Vector3.Length(0.5 * (minimum + maximum) - camera_position))
        radius = max(0.0015, distance * 0.0012) * (1.4 if selected else 1.0)
        color = (
            AI4Animation.Color.GetColor(1.0, 0.40, 0.08)
            if selected
            else AI4Animation.Color.GetColor(1.0, 0.68, 0.24)
        )
        # Cylinders provide reliable bold edges without backend-specific line widths.
        AI4Animation.Draw.Cylinder(
            corners[[0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6]],
            corners[[1, 2, 4, 3, 5, 3, 6, 7, 5, 6, 7, 7]],
            radius,
            radius,
            resolution=6,
            color=color,
        )
        if selected:
            AI4Animation.Draw.Sphere(corners, size=1.5 * radius, color=color)
            pivotDistance = float(
                Vector3.Length(entity.GetPosition() - camera_position)
            )
            size = max(0.30, pivotDistance * 0.10)
            AI4Animation.Draw.Transform(
                entity.GetTransform(), size=size, thickness=size * 0.024
            )

    def DrawBounds(self):
        for collider in self.Scene.Geometry.Colliders:
            if not collider.Enabled or not self.Scene.ContainsEntity(collider.Entity):
                continue
            bounds = collider.GetWorldBounds()
            if bounds is None:
                continue
            minimum, maximum = bounds
            AI4Animation.Draw.WireCuboid(
                0.5 * (minimum + maximum),
                Tensor.Eye(3, Tensor.Backend.NumPy),
                maximum - minimum,
                AI4Animation.Color.ORANGE,
            )

    def DrawFrustums(self):
        from ai4animation.Components.Camera import Camera

        for entity in self.Scene.Entities:
            for component in entity.Components.values():
                if not isinstance(component, Camera):
                    continue
                position = Vector3.FromRayLib(component.Camera.position)
                target = Vector3.FromRayLib(component.Camera.target)
                forward = target - position
                if float(Vector3.Length(forward)) <= 1e-6:
                    continue
                AI4Animation.Draw.Frustum(
                    position,
                    forward,
                    fov=component.Camera.fovy,
                    aspect=max(rl.GetScreenWidth(), 1) / max(rl.GetScreenHeight(), 1),
                    near=0.1,
                    far=max(1.0, component.Distance),
                    color=AI4Animation.Color.SKYBLUE,
                )

    def DeselectFromBackground(self, hovered, clicked_row):
        if (
            hovered
            and not clicked_row
            and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT)
        ):
            self.Select(None)

    def DrawHierarchy(self):
        self.HoveredEntity = None
        rectangle = self.Canvas.ToCanvas(self.HierarchyRectangle)
        screen = rectangle.Screen()
        rl.DrawRectangleRec(
            screen.Tuple(), AI4Animation.Color.GetColor(0.10, 0.11, 0.12, 0.92)
        )

        rows = self.ComputeRows()
        visible_count = max(1, int(rectangle.height / self.ROW_HEIGHT))
        max_offset = max(0, len(rows) - visible_count)
        self.ScrollOffset = max(0, min(self.ScrollOffset, max_offset))

        hovered = rl.CheckCollisionPointRec(rl.GetMousePosition(), screen.Tuple())
        if hovered:
            wheel = rl.GetMouseWheelMove()
            if wheel > 0.0:
                self.ScrollOffset -= max(1, int(round(wheel)))
            elif wheel < 0.0:
                self.ScrollOffset += max(1, int(round(-wheel)))
            self.ScrollOffset = max(0, min(self.ScrollOffset, max_offset))

        if not rows:
            AI4Animation.Draw.Text(
                "No entities",
                rectangle.x + 0.01,
                rectangle.y + 0.008,
                self.ROW_HEIGHT * 0.6,
                AI4Animation.Color.LIGHTGRAY,
            )
            return

        visible = rows[self.ScrollOffset : self.ScrollOffset + visible_count]
        mouse = rl.GetMousePosition()
        clicked_row = False
        for row_index, (entity, depth) in enumerate(visible):
            row = AI4Animation.GUI.Rectangle(
                rectangle.x,
                rectangle.y + row_index * self.ROW_HEIGHT,
                rectangle.width,
                self.ROW_HEIGHT,
            )
            row_screen = row.Screen()
            row_hovered = hovered and rl.CheckCollisionPointRec(
                mouse, row_screen.Tuple()
            )
            self.HoveredEntity = entity if row_hovered else self.HoveredEntity
            if self.SelectedEntity is entity:
                rl.DrawRectangleRec(
                    row_screen.Tuple(),
                    AI4Animation.Color.GetColor(0.20, 0.45, 0.68, 0.85),
                )
            elif row_hovered:
                rl.DrawRectangleRec(
                    row_screen.Tuple(),
                    AI4Animation.Color.GetColor(0.25, 0.27, 0.29, 0.9),
                )

            marker_x = row.x + 0.005 + depth * self.INDENT
            has_children = any(
                self.Scene.ContainsEntity(child) for child in entity.Children
            )
            marker = "-" if self.Expanded.get(entity, False) else "+"
            if has_children:
                AI4Animation.Draw.Text(
                    marker,
                    marker_x,
                    row.y + self.ROW_HEIGHT * 0.18,
                    self.ROW_HEIGHT * 0.62,
                    AI4Animation.Color.WHITE,
                )

            label_x = marker_x + 0.012
            available_width = row.x + row.width - label_x - 0.005
            AI4Animation.Draw.Text(
                self.DisplayName(entity, available_width),
                label_x,
                row.y + self.ROW_HEIGHT * 0.18,
                self.ROW_HEIGHT * 0.62,
                AI4Animation.Color.WHITE,
            )

            if row_hovered and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT):
                clicked_row = True
                marker_width = 0.012 if has_children else 0.0
                marker_screen_limit = (marker_x + marker_width) * rl.GetScreenWidth()
                if has_children and mouse.x <= marker_screen_limit:
                    self.Expanded[entity] = not self.Expanded.get(entity, False)
                else:
                    self.Select(entity)

        self.DeselectFromBackground(hovered, clicked_row)

        if len(rows) > visible_count:
            track = AI4Animation.GUI.Rectangle(
                rectangle.x + rectangle.width - 0.003,
                rectangle.y,
                0.002,
                rectangle.height,
            )
            thumb_height = max(
                self.ROW_HEIGHT,
                rectangle.height * visible_count / len(rows),
            )
            progress = self.ScrollOffset / max_offset if max_offset > 0 else 0.0
            thumb = AI4Animation.GUI.Rectangle(
                track.x,
                track.y + (track.height - thumb_height) * progress,
                track.width,
                thumb_height,
            )
            rl.DrawRectangleRec(
                track.Screen().Tuple(),
                AI4Animation.Color.GetColor(0.25, 0.27, 0.29, 0.7),
            )
            rl.DrawRectangleRec(
                thumb.Screen().Tuple(),
                AI4Animation.Color.GetColor(0.62, 0.65, 0.68, 0.9),
            )

    def Destroy(self):
        for button in self.DebugButtons:
            self.Canvas.RemoveItem(button)
        for texture in self.DebugTextures:
            pr.unload_texture(texture)
        self.DebugButtons = []
        self.DebugTextures = []

    def GUI(self):
        self.Canvas.GUI()
        self.DrawHierarchy()
