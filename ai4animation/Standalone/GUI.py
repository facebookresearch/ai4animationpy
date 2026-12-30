# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import builtins

import numpy as np
import pyray as pr
import raylib as rl
from ai4animation import Time, Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Math import Rotation, Vector3

PRECISION = 3
MouseBlockers = []


def BeginFrame():
    MouseBlockers.clear()


def BlockMouse(rectangle):
    MouseBlockers.append(rectangle.Copy())


def IsMouseBlocked():
    mouse = rl.GetMousePosition()
    return any(
        rl.CheckCollisionPointRec(mouse, rectangle.Screen().Tuple())
        for rectangle in MouseBlockers
    )


def CreateRectangle(pos=None, size=None):
    if pos is not None and size is None:
        raise ValueError("GUI position requires a size")
    pos = (0.0, 0.0) if pos is None else pos
    size = (1.0, 1.0) if size is None else size
    return Rectangle(pos[0], pos[1], size[0], size[1])


class Canvas:
    LAYOUTS = ("vertical", "horizontal")

    def __init__(
        self,
        pos,
        size,
        label=None,
        scale_width=True,
        scale_height=True,
        layout=None,
        padding=0.0,
        spacing=0.0,
    ):
        if layout is not None and layout not in self.LAYOUTS:
            raise ValueError(f"Unsupported canvas layout: {layout}")
        if spacing < 0.0:
            raise ValueError("Canvas spacing must be non-negative")
        self.Label = label
        self.Rectangle = CreateRectangle(pos, size)
        self.Header = (
            Rectangle(pos[0], pos[1], size[0], 0.03) if label is not None else None
        )
        self.Items = []
        self.ScaleWidth = scale_width
        self.ScaleHeight = scale_height
        self.Layout = layout
        self.Padding = self.NormalizePadding(padding)
        self.Spacing = spacing
        self.Scroll = rl.ffi.new("Vector2 *")
        self.ScrollView = rl.ffi.new("Rectangle *")
        self.Scrolling = False
        self.Clipping = False
        self.HeadColor = Utility.Opacity(AI4Animation.Color.BLACK, 1.0)
        self.BodyColor = Utility.Opacity(AI4Animation.Color.BLACK, 0.3)
        self.TextColor = AI4Animation.Color.WHITE
        self.FrameColor = AI4Animation.Color.WHITE

    @staticmethod
    def NormalizePadding(padding):
        if isinstance(padding, (int, float)):
            values = (padding,) * 4
        elif len(padding) == 2:
            values = (padding[0], padding[1], padding[0], padding[1])
        elif len(padding) == 4:
            values = tuple(padding)
        else:
            raise ValueError("Canvas padding must have one, two, or four values")

        if any(value < 0.0 for value in values):
            raise ValueError("Canvas padding must be non-negative")
        return values

    @staticmethod
    def ValidateSize(size):
        if len(size) != 2 or size[0] <= 0.0 or size[1] <= 0.0:
            raise ValueError("Canvas item sizes must contain two positive values")
        return tuple(size)

    def AddItem(self, item):
        if self.Layout is not None and getattr(item, "Position", None) is None:
            size = getattr(item, "Size", None)
            if size is None:
                raise ValueError("Flow canvas items require an explicit size")
            self.ValidateSize(size)

        owner = getattr(item, "Canvas", None)
        if owner is not None and owner is not self:
            raise ValueError("A GUI item cannot be owned by multiple canvases")
        if item in self.Items:
            raise ValueError("A GUI item can only be added to a canvas once")

        if hasattr(item, "Canvas"):
            item.Canvas = self
        self.Items.append(item)
        return item

    def RemoveItem(self, item):
        if item in self.Items:
            self.Items.remove(item)
            if getattr(item, "Canvas", None) is self:
                item.Canvas = None

    def LayoutItems(self):
        if self.Layout is None:
            return

        left, top, _, _ = self.Padding
        header = 0.0
        if self.Header is not None:
            header = (
                self.Header.height / self.Rectangle.height
                if self.ScaleHeight
                else self.Header.height
            )

        cursor = (top + header) if self.Layout == "vertical" else left
        for item in self.Items:
            if getattr(item, "Position", None) is not None:
                continue
            width, height = self.ValidateSize(item.Size)
            if self.Layout == "vertical":
                item.Rectangle = Rectangle(left, cursor, width, height)
                cursor += height + self.Spacing
            else:
                item.Rectangle = Rectangle(cursor, top + header, width, height)
                cursor += width + self.Spacing

    def _ToCanvas(self, rectangle):
        rectangle = rectangle.Copy()

        if self.ScaleWidth:
            rectangle.x = self.Rectangle.x + self.Rectangle.width * rectangle.x
            rectangle.width *= self.Rectangle.width
        else:
            rectangle.x += self.Rectangle.x

        if self.ScaleHeight:
            rectangle.y = self.Rectangle.y + self.Rectangle.height * rectangle.y
            rectangle.height *= self.Rectangle.height
        else:
            rectangle.y += self.Rectangle.y

        return rectangle

    def ToCanvas(self, rectangle):
        rectangle = self._ToCanvas(rectangle)
        rectangle.y += self.Scroll[0].y / AI4Animation.Standalone.ScreenHeight()
        return rectangle

    def DrawScrollPanel(self):
        bounds = self.Rectangle.Screen()
        if self.Header is not None:
            headerHeight = self.Header.Screen().height
            bounds.y += headerHeight
            bounds.height = max(0.0, bounds.height - headerHeight)
        height = bounds.height
        bottom = self.Padding[3] * AI4Animation.Standalone.ScreenHeight()
        if self.ScaleHeight:
            bottom *= self.Rectangle.height
        overflowX = False
        for item in self.Items:
            rectangle = getattr(item, "Rectangle", None)
            if rectangle is None:
                continue
            rectangle = self._ToCanvas(rectangle).Screen()
            overflowX |= (
                rectangle.x < bounds.x - 1e-6
                or rectangle.x + rectangle.width > bounds.x + bounds.width + 1e-6
            )
            height = max(height, rectangle.y + rectangle.height + bottom - bounds.y)
        self.Scrolling = height > bounds.height + 1e-6
        self.Clipping = self.Scrolling or overflowX
        self.Scroll[0].x = 0.0
        if self.Scrolling:
            self.DrawVerticalScrollBar(bounds, height)
        else:
            self.Scroll[0].y = 0.0
            if self.Clipping:
                self.ScrollView[0] = bounds.Tuple()

    def DrawVerticalScrollBar(self, bounds, height):
        border = rl.GuiGetStyle(rl.DEFAULT, rl.BORDER_WIDTH)
        barWidth = rl.GuiGetStyle(rl.LISTVIEW, rl.SCROLLBAR_WIDTH)
        # Raygui adds a horizontal bar if the content extends into the vertical bar's space.
        width = int(bounds.width) - 2 * border - barWidth
        if width <= 0 or bounds.height <= 2 * border:
            self.Scroll[0].y = 0.0
            self.ScrollView[0] = bounds.Tuple()
            return
        background = rl.GuiGetStyle(rl.DEFAULT, rl.BACKGROUND_COLOR)
        rl.GuiSetStyle(rl.DEFAULT, rl.BACKGROUND_COLOR, 0)
        try:
            rl.GuiScrollPanel(
                bounds.Tuple(),
                rl.ffi.NULL,
                (0.0, 0.0, width, height),
                self.Scroll,
                self.ScrollView,
            )
        finally:
            rl.GuiSetStyle(rl.DEFAULT, rl.BACKGROUND_COLOR, background)

    def IsMouseVisible(self):
        if not self.Clipping:
            return True
        view = self.ScrollView[0]
        return rl.CheckCollisionPointRec(
            rl.GetMousePosition(), (view.x, view.y, view.width, view.height)
        )

    def GUI(self):
        self.LayoutItems()
        BlockMouse(self.Rectangle)
        rl.DrawRectangleRec(self.Rectangle.Screen().Tuple(), self.BodyColor)
        rl.DrawRectangleLinesEx(self.Rectangle.Screen().Tuple(), 2.0, self.FrameColor)

        self.DrawScrollPanel()

        if self.Header is not None:
            label = self.Label() if callable(self.Label) else self.Label
            rl.DrawRectangleRec(self.Header.Screen().Tuple(), self.HeadColor)
            size = self.Header.height * 0.75
            offset_x = (
                self.Header.width / 2
                - AI4Animation.Font.Measure(
                    label, int(AI4Animation.Standalone.ScreenHeight() * size)
                ).x
                / AI4Animation.Standalone.ScreenWidth()
                / 2
            )
            offset_y = self.Header.height / 2 - size / 2
            AI4Animation.Draw.Text(
                label,
                self.Rectangle.x + offset_x,
                self.Rectangle.y + offset_y,
                size,
                color=self.TextColor,
            )

        self.DrawItems()
        rl.DrawRectangleLinesEx(self.Rectangle.Screen().Tuple(), 2.0, self.FrameColor)

    def DrawItems(self):
        view = self.ScrollView[0] if self.Clipping else None
        if view is not None:
            rl.BeginScissorMode(
                int(view.x),
                int(view.y),
                max(0, int(view.width)),
                max(0, int(view.height)),
            )
        try:
            for item in self.Items:
                rectangle = getattr(item, "Rectangle", None)
                if view is not None and rectangle is not None:
                    rectangle = self.ToCanvas(rectangle).Screen()
                    if (
                        rectangle.x + rectangle.width <= view.x
                        or rectangle.x >= view.x + view.width
                        or rectangle.y + rectangle.height <= view.y
                        or rectangle.y >= view.y + view.height
                    ):
                        continue
                if view is None or self.IsMouseVisible():
                    item.GUI()
                else:
                    state = rl.GuiGetState()
                    rl.GuiDisable()
                    try:
                        item.GUI()
                    finally:
                        rl.GuiSetState(state)
        finally:
            if view is not None:
                rl.EndScissorMode()


class DrawItem:
    def __init__(self, draw, pos=None, size=None):
        if not callable(draw):
            raise TypeError("DrawItem requires a callable")
        self.Draw = draw
        self.Position = pos
        self.Size = size
        self.Rectangle = CreateRectangle(pos, size)
        self.Canvas = None

    def GUI(self):
        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        self.Draw(rectangle)


class Label:
    def __init__(
        self,
        text,
        pos=None,
        size=None,
        font_size=0.012,
        color=None,
        background=None,
    ):
        self.Text = text
        self.Position = pos
        self.Size = size
        self.Rectangle = CreateRectangle(pos, size)
        self.Canvas = None
        self.FontSize = font_size
        self.Color = AI4Animation.Color.BLACK if color is None else color
        self.Background = background

    def GUI(self):
        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        if self.Background is not None:
            rl.DrawRectangleRec(rectangle.Screen().Tuple(), self.Background)
        text = str(self.Text() if callable(self.Text) else self.Text)
        font_size = int(AI4Animation.Standalone.ScreenHeight() * self.FontSize)
        width = rectangle.Screen().width * 0.9
        fitted = text
        while fitted and AI4Animation.Font.Measure(fitted, font_size).x > width:
            text = text[:-1]
            fitted = text + "..." if text else ""
        AI4Animation.Draw.Text(
            fitted,
            rectangle.x + rectangle.width / 2.0,
            rectangle.y + (rectangle.height - self.FontSize) / 2.0,
            self.FontSize,
            self.Color,
            pivot=0.5,
        )


class Slider:
    def __init__(
        self,
        pos=None,
        size=None,
        value=0.0,
        min=0.0,
        max=1.0,
        integers=False,
        label=None,
        fill_color=None,
    ):
        self.Position = pos
        self.Size = size
        self.Rectangle = CreateRectangle(pos, size)
        self.Value = rl.ffi.new("float *", value)
        self.Min = min
        self.Max = max
        self.Integers = integers
        self.FillColor = fill_color
        self.Canvas = None
        self.PrevValue = self.GetValue()
        self.Modified = False
        self.Label = label
        self.BindingGetter = None
        self.BindingSetter = None

    def Bind(self, target, member):
        # Supported bindings, each normalized into one accessor pair:
        # (object, "attribute")
        # (container, index)
        # (getter, setter)
        if callable(target) and callable(member):
            self.BindingGetter = target
            self.BindingSetter = member
        elif isinstance(member, str):
            self.BindingGetter = lambda: getattr(target, member)
            self.BindingSetter = lambda value: setattr(target, member, value)
        else:
            self.BindingGetter = lambda: target[member]
            self.BindingSetter = lambda value: target.__setitem__(member, value)
        self.PullBoundValue()
        return self

    def IsBound(self):
        return self.BindingGetter is not None

    def SetBoundValue(self, value):
        self.BindingSetter(value)

    def PullBoundValue(self):
        value = self.BindingGetter()
        value = int(round(value)) if self.Integers else value
        self.Value[0] = value
        self.PrevValue = value

    def GUI(self):
        if self.IsBound():
            self.PullBoundValue()

        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        BlockMouse(rectangle)
        rl.GuiSliderBar(
            rectangle.Screen().Tuple(), b"", b"", self.Value, self.Min, self.Max
        )
        self.Modified = round(self.GetValue(), PRECISION) != round(
            self.PrevValue, PRECISION
        )
        self.PrevValue = self.GetValue()
        if self.Modified and self.IsBound():
            self.SetBoundValue(self.GetValue())
        if self.FillColor is not None:
            self.DrawFill(rectangle)

        if self.Label is not None:
            AI4Animation.Draw.Text(
                self.Label + ": " + str(round(self.GetValue(), PRECISION)),
                rectangle.x + rectangle.width / 2.0,
                rectangle.y + rectangle.height / 4.0,
                size=rectangle.height / 2.0,
                color=AI4Animation.Color.BLACK,
                pivot=0.5,
            )

    def DrawFill(self, rectangle):
        screen = rectangle.Screen()
        fraction = (
            (self.GetValue() - self.Min) / (self.Max - self.Min)
            if self.Max > self.Min
            else 0.0
        )
        fraction = builtins.max(0.0, builtins.min(1.0, fraction))
        rl.DrawRectangleRec(screen.Tuple(), AI4Animation.Color.LIGHTGRAY)
        rl.DrawRectangleRec(
            (screen.x, screen.y, screen.width * fraction, screen.height),
            self.FillColor,
        )
        rl.DrawRectangleLinesEx(screen.Tuple(), 2.0, AI4Animation.Color.GRAY)

    def SetValue(self, value):
        value = int(round(value)) if self.Integers else value
        self.Value[0] = value
        self.PrevValue = value
        if self.IsBound():
            self.SetBoundValue(value)

    def GetValue(self):
        return int(round(self.Value[0])) if self.Integers else self.Value[0]


class Dropdown:
    def __init__(
        self,
        pos=None,
        size=None,
        label=None,
        options=None,
    ):  # Option is tuple of (name, lambda)
        self.Position = pos
        self.Size = size
        self.Rectangle = CreateRectangle(pos, size)
        self.Canvas = None
        self.Button = Button(pos=pos, size=size, label=label, state=False, toggle=True)
        self.Options = [] if options is None else options
        self.Items = None
        self.Colors = None

    def Select(self, index):
        self.Options[index][1](index)
        self.Button.Active = False
        self.Items = None

    def GUI(self, colors=None):
        colors = self.Colors if colors is None else colors
        self.Button.Canvas = self.Canvas
        self.Button.Rectangle = self.Rectangle.Copy()
        self.Button.GUI()
        if self.Button.Active:
            if self.Items is None:
                self.Items = []
                for i in range(len(self.Options)):
                    self.Items.append(
                        Button(
                            pos=(
                                self.Rectangle.x,
                                self.Rectangle.y + (i + 1) * self.Rectangle.height,
                            ),
                            size=(self.Rectangle.width, self.Rectangle.height),
                            label=self.Options[i][0],
                            state=False,
                            toggle=True,
                            color_default=(
                                AI4Animation.Color.ORANGE
                                if colors is not None and colors[i]
                                else None
                            ),
                            color_hovered=(
                                AI4Animation.Color.ORANGE
                                if colors is not None and colors[i]
                                else None
                            ),
                        )
                    )
            for i in range(len(self.Items)):
                self.Items[i].Canvas = self.Canvas
                self.Items[i].GUI()
                if self.Items[i].Active:
                    self.Select(i)
                    break


class TextField:
    def __init__(
        self,
        pos=None,
        size=None,
        default=None,
    ):
        self.Position = pos
        self.Size = size
        self.Text = ""
        self.Rectangle = CreateRectangle(pos, size)
        self.Changed = False
        self.Selected = False
        self.Canvas = None
        self.Default = "" if default is None else default

    def IsHovered(self):
        if self.Canvas is not None and not self.Canvas.IsMouseVisible():
            return False
        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        return rl.CheckCollisionPointRec(
            rl.GetMousePosition(), rectangle.Screen().Tuple()
        )

    def BecomesSelected(self):
        return (
            not self.Selected
            and self.IsHovered()
            and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT)
        )

    def BecomesReleased(self):
        return (
            self.Selected
            and not self.IsHovered()
            and rl.IsMouseButtonReleased(rl.MOUSE_BUTTON_LEFT)
        )

    def GUI(self):
        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        BlockMouse(rectangle)
        screenRectangle = rectangle.Screen()
        rl.DrawRectangleRec(screenRectangle.Tuple(), AI4Animation.Color.WHITE)
        rl.DrawRectangleLinesEx(
            screenRectangle.Tuple(),
            2.0,
            (
                AI4Animation.Color.BLACK
                if self.Selected
                else (
                    AI4Animation.Color.LIGHTGRAY
                    if self.IsHovered()
                    else AI4Animation.Color.WHITE
                )
            ),
        )

        if self.BecomesSelected():
            self.Selected = True

        if self.BecomesReleased():
            self.Selected = False

        self.Changed = False
        if self.Selected:
            key = AI4Animation.Standalone.IO.GetCurrentKey()
            if key is not None:
                self.Text += key
                self.Changed = True
            if AI4Animation.Standalone.IO.GetKey(rl.KEY_BACKSPACE):
                self.Text = self.Text[:-1]
                self.Changed = True

        if self.Text == "" and not self.Selected:
            AI4Animation.Draw.Text(
                self.Default,
                rectangle.x + 0.01 * rectangle.width,
                rectangle.y + 0.2 * rectangle.height,
                size=0.7 * rectangle.height,
                color=AI4Animation.Color.LIGHTGRAY,
            )
        else:
            text = self.Text
            if self.Selected:
                if Time.TotalTime % 1.0 < 0.5:
                    text += "_"
            AI4Animation.Draw.Text(
                text,
                rectangle.x + 0.01 * rectangle.width,
                rectangle.y + 0.2 * rectangle.height,
                size=0.7 * rectangle.height,
                color=AI4Animation.Color.BLACK,
            )


class Button:
    def __init__(
        self,
        pos=None,
        size=None,
        label=None,
        state=True,
        toggle=True,
        color_default=None,
        color_hovered=None,
        color_active=None,
        border_default=None,
        border_hovered=None,
        border_active=None,
        image=None,
    ):
        self.Position = pos
        self.Size = size
        self.Label = label
        self.Rectangle = CreateRectangle(pos, size)
        self.Active = state
        self.Canvas = None
        self.Toggle = toggle
        self.Image = image

        self.ColorDefault = (
            AI4Animation.Color.LIGHTGRAY if not color_default else color_default
        )
        self.ColorHovered = (
            AI4Animation.Color.LIGHTGRAY if not color_hovered else color_hovered
        )
        self.ColorActive = (
            AI4Animation.Color.SKYBLUE if not color_active else color_active
        )
        self.BorderDefault = (
            AI4Animation.Color.LIGHTGRAY if not border_default else border_default
        )
        self.BorderHovered = (
            AI4Animation.Color.BLACK if not border_hovered else border_hovered
        )
        self.BorderActive = (
            AI4Animation.Color.BLACK if not border_active else border_active
        )

    def IsHovered(self):
        if self.Canvas is not None and not self.Canvas.IsMouseVisible():
            return False
        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        return rl.CheckCollisionPointRec(
            rl.GetMousePosition(), rectangle.Screen().Tuple()
        )

    def IsPressed(self):
        return self.IsHovered() and rl.IsMouseButtonReleased(rl.MOUSE_BUTTON_LEFT)

    def GUI(self):
        if self.Toggle:
            if self.IsPressed() and rl.IsMouseButtonReleased(rl.MOUSE_BUTTON_LEFT):
                self.Active = not self.Active

        rectangle = (
            self.Canvas.ToCanvas(self.Rectangle) if self.Canvas else self.Rectangle
        )
        BlockMouse(rectangle)
        screenRectangle = rectangle.Screen()
        rl.DrawRectangleRec(
            screenRectangle.Tuple(),
            (
                self.ColorActive
                if self.Active
                else self.ColorHovered
                if self.IsHovered()
                else self.ColorDefault
            ),
        )
        rl.DrawRectangleLinesEx(
            screenRectangle.Tuple(),
            2.0,
            (
                self.BorderActive
                if self.Active
                else self.BorderHovered
                if self.IsHovered()
                else self.BorderDefault
            ),
        )

        if self.Image is not None:
            padding = 0.15 * min(screenRectangle.width, screenRectangle.height)
            size = min(
                screenRectangle.width - 2.0 * padding,
                screenRectangle.height - 2.0 * padding,
            )
            pr.draw_texture_pro(
                self.Image,
                pr.Rectangle(0.0, 0.0, self.Image.width, self.Image.height),
                pr.Rectangle(
                    screenRectangle.x + (screenRectangle.width - size) / 2.0,
                    screenRectangle.y + (screenRectangle.height - size) / 2.0,
                    size,
                    size,
                ),
                pr.Vector2(0.0, 0.0),
                0.0,
                pr.WHITE,
            )
            return

        size = rectangle.height * 0.75
        offset_x = (
            rectangle.width / 2
            - AI4Animation.Font.Measure(
                self.Label, int(AI4Animation.Standalone.ScreenHeight() * size)
            ).x
            / AI4Animation.Standalone.ScreenWidth()
            / 2
        )
        offset_y = rectangle.height / 2 - size / 2
        AI4Animation.Draw.Text(
            self.Label, rectangle.x + offset_x, rectangle.y + offset_y, size
        )


class Handle:
    def __init__(
        self, entity, defaultColor=None, hoveredColor=None, selectedColor=None
    ):
        self.Entity = entity
        self.Rectangle = Rectangle(0, 0, 0, 0)
        self.Selected = False
        self.SelectedRotate = False
        self.DefaultColor = (
            AI4Animation.Color.GRAY if not defaultColor else defaultColor
        )
        self.HoveredColor = (
            AI4Animation.Color.BLACK if not hoveredColor else hoveredColor
        )
        self.SelectedColor = (
            AI4Animation.Color.RED if not selectedColor else selectedColor
        )

    def GUI(self):
        width = 0.0125
        height = (
            width
            * AI4Animation.Standalone.ScreenWidth()
            / AI4Animation.Standalone.ScreenHeight()
        )
        pos = rl.GetWorldToScreen(
            Vector3.ToRayLib(self.Entity.GetPosition()),
            AI4Animation.Standalone.Camera.Camera,
        )
        self.Rectangle = Rectangle(
            pos.x / AI4Animation.Standalone.ScreenWidth() - width / 2,
            pos.y / AI4Animation.Standalone.ScreenHeight() - height / 2,
            width,
            height,
        )

        persistent_selection = (
            AI4Animation.Standalone.SceneHierarchyPanel.SelectedEntity is self.Entity
        )
        selected = self.Selected or persistent_selection
        color = (
            self.SelectedColor
            if selected
            else self.HoveredColor
            if self.IsHovered()
            else self.DefaultColor
        )
        screen = self.Rectangle.Screen()
        rl.DrawCircle(
            int(screen.x + screen.width / 2),
            int(screen.y + screen.height / 2),
            int(screen.width / 2),
            Utility.Opacity(color, 0.5),
        )

        if self.BecomesSelected():
            self.Selected = True
            AI4Animation.Standalone.SceneHierarchyPanel.SelectedEntity = self.Entity

        if self.BecomesSelectedRotate():
            self.SelectedRotate = True

        if self.BecomesReleased():
            self.Selected = False

        if self.BecomesReleasedRotate():
            self.SelectedRotate = False

        if self.Selected:
            position = AI4Animation.Standalone.IO.GetMousePositionInSpace(
                AI4Animation.Standalone.Camera, self.Entity
            )
            if Vector3.Length(position) != 0.0:
                self.Entity.SetPosition(position)

        if self.SelectedRotate:
            rate = 30.0
            dt = Time.DeltaTime
            dx, dy = AI4Animation.Standalone.IO.GetMouseDeltaOnScreen()
            self.Entity.SetRotation(
                Rotation.Multiply(
                    self.Entity.GetRotation(),
                    Rotation.Euler(dy * rate * dt, dx * rate * dt, 0.0),
                )
            )

    def IsHovered(self):
        return rl.CheckCollisionPointRec(
            rl.GetMousePosition(), self.Rectangle.Screen().Tuple()
        )

    def BecomesSelected(self):
        return (
            not self.Selected
            and self.IsHovered()
            and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT)
        )

    def BecomesReleased(self):
        return self.Selected and rl.IsMouseButtonReleased(rl.MOUSE_BUTTON_LEFT)

    def BecomesSelectedRotate(self):
        return (
            not self.SelectedRotate
            and self.IsHovered()
            and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_RIGHT)
        )

    def BecomesReleasedRotate(self):
        return self.SelectedRotate and rl.IsMouseButtonReleased(rl.MOUSE_BUTTON_RIGHT)


class Rectangle:
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def Screen(self):
        x = AI4Animation.Standalone.ScreenWidth() * self.x
        y = AI4Animation.Standalone.ScreenHeight() * self.y
        w = AI4Animation.Standalone.ScreenWidth() * self.width
        h = AI4Animation.Standalone.ScreenHeight() * self.height
        return Rectangle(x, y, w, h)

    def Tuple(self):
        return (self.x, self.y, self.width, self.height)

    def Copy(self):
        return Rectangle(self.x, self.y, self.width, self.height)


def ClampValue(value, min_val, max_val):
    if min_val is not None and value < min_val:
        return min_val
    if max_val is not None and value > max_val:
        return max_val
    return value


def DrawCurveLegend(
    curveLabels, colors, plot_left, plot_right, label_height, legend_font_size, y, h
):
    legend_row_y = y + 0.015 + label_height
    marker_size = 0.012
    marker_gap = 0.006
    legend_count = len(curveLabels)
    slot_width = (plot_right - plot_left) / legend_count
    for idx, curveLabel in enumerate(curveLabels):
        text_width = (
            AI4Animation.Font.Measure(curveLabel, legend_font_size).x
            / AI4Animation.Standalone.ScreenWidth()
        )
        item_width = marker_size + marker_gap + text_width
        slot_left = plot_left + idx * slot_width
        item_x = slot_left + (slot_width - item_width) / 2.0
        marker = Rectangle(
            item_x, legend_row_y + 0.002, marker_size, marker_size
        ).Screen()
        rl.DrawRectangleRec(marker.Tuple(), colors[idx % len(colors)])
        AI4Animation.Draw.Text(
            curveLabel,
            item_x + marker_size + marker_gap,
            legend_row_y,
            size=h / 9.0,
            color=AI4Animation.Color.BLACK,
        )


def CurvePlot(
    x,
    y,
    w,
    h,
    values,
    label=None,
    min=None,
    max=None,
    colors=None,
    curveLabels=None,
    backgroundColor=None,
    frameColor=None,
):
    if len(values.shape) > 3:
        print(
            "Drawing curve plot for tensors with more than 2 dimensions is not supported."
        )
        return

    if len(values.shape) == 1:
        values = values.reshape(1, -1)

    rectangle = Rectangle(x, y, w, h)
    screenRectangle = rectangle.Screen()
    rows = values.shape[0]
    cols = values.shape[1]

    if cols < 2:
        return

    backgroundColor = (
        Utility.Opacity(AI4Animation.Color.WHITE, 0.5)
        if backgroundColor is None
        else backgroundColor
    )
    frameColor = AI4Animation.Color.BLACK if frameColor is None else frameColor
    colors = (
        [
            AI4Animation.Color.RED,
            AI4Animation.Color.BLUE,
            AI4Animation.Color.GREEN,
            AI4Animation.Color.ORANGE,
            AI4Animation.Color.PURPLE,
            AI4Animation.Color.BLACK,
        ]
        if colors is None
        else colors
    )

    values_min = float(np.min(values)) if min is None else min
    values_max = float(np.max(values)) if max is None else max
    if values_min == values_max:
        values_max = values_min + 1.0

    rl.DrawRectangleRec(screenRectangle.Tuple(), backgroundColor)

    screen_height = AI4Animation.Standalone.ScreenHeight()
    label_font_size = builtins.max(10, int(screen_height * (h / 6.0)))
    legend_font_size = builtins.max(10, int(screen_height * (h / 9.0)))
    label_height = 0.0 if label is None else label_font_size / screen_height + 0.01

    legend_count = 0
    if curveLabels is not None:
        legend_count = len(curveLabels)

    legend_height = (
        0.0 if legend_count == 0 else legend_font_size / screen_height + 0.016
    )
    top_padding = 0.025 * h + label_height + legend_height
    left_padding = 0.03 * w
    right_padding = 0.02 * w
    bottom_padding = 0.05 * h

    plot_left = x + left_padding
    plot_right = x + w - right_padding
    plot_top = y + top_padding
    plot_bottom = y + h - bottom_padding

    grid_color = Utility.Opacity(frameColor, 0.25)
    for step in range(1, 4):
        grid_y = Utility.Normalize(step, 0, 4, plot_bottom, plot_top)
        rl.DrawLine(
            int(AI4Animation.Standalone.ScreenWidth() * plot_left),
            int(screen_height * grid_y),
            int(AI4Animation.Standalone.ScreenWidth() * plot_right),
            int(screen_height * grid_y),
            grid_color,
        )

    for row in range(rows):
        color = colors[row % len(colors)]
        for col in range(1, cols):
            prev_value = ClampValue(values[row, col - 1], min, max)
            next_value = ClampValue(values[row, col], min, max)

            x1 = AI4Animation.Standalone.ScreenWidth() * Utility.Normalize(
                col - 1, 0, cols - 1, plot_left, plot_right
            )
            x2 = AI4Animation.Standalone.ScreenWidth() * Utility.Normalize(
                col, 0, cols - 1, plot_left, plot_right
            )
            y1 = screen_height * Utility.Normalize(
                prev_value, values_min, values_max, plot_bottom, plot_top
            )
            y2 = screen_height * Utility.Normalize(
                next_value, values_min, values_max, plot_bottom, plot_top
            )
            rl.DrawLine(int(x1), int(y1), int(x2), int(y2), color)

        final_value = ClampValue(values[row, -1], min, max)
        final_x = AI4Animation.Standalone.ScreenWidth() * plot_right
        final_y = screen_height * Utility.Normalize(
            final_value, values_min, values_max, plot_bottom, plot_top
        )
        rl.DrawCircle(int(final_x), int(final_y), 3.0, color)

    rl.DrawRectangleLinesEx(screenRectangle.Tuple(), 2.0, frameColor)

    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y + 0.015,
            size=h / 6.0,
            color=AI4Animation.Color.BLACK,
            pivot=0.5,
        )

    if legend_count > 0:
        DrawCurveLegend(
            curveLabels,
            colors,
            plot_left,
            plot_right,
            label_height,
            legend_font_size,
            y,
            h,
        )


def Heatmap(
    x,
    y,
    w,
    h,
    values,
    label=None,
    min=None,
    max=None,
    lowColor=None,
    centerColor=None,
    highColor=None,
    frameColor=None,
    opacity=1.0,
):
    if len(values.shape) > 2:
        print(
            "Drawing heatmaps for tensors with more than 2 dimensions is not supported."
        )
        return

    if len(values.shape) == 1:
        values = values.reshape(1, -1)

    rows, cols = values.shape
    if rows == 0 or cols == 0:
        return

    values_min = float(np.min(values)) if min is None else min
    values_max = float(np.max(values)) if max is None else max
    if values_min == values_max:
        values_max = values_min + 1.0

    lowColor = AI4Animation.Color.BLUE if lowColor is None else lowColor
    centerColor = AI4Animation.Color.WHITE if centerColor is None else centerColor
    highColor = AI4Animation.Color.RED if highColor is None else highColor
    frameColor = AI4Animation.Color.BLACK if frameColor is None else frameColor

    label_height = 0.0 if label is None else 0.025
    plot_rectangle = Rectangle(x, y + label_height, w, h - label_height)
    cell_width = plot_rectangle.width / cols
    cell_height = plot_rectangle.height / rows

    for row in range(rows):
        for col in range(cols):
            ratio = float(
                np.clip(
                    (values[row, col] - values_min) / (values_max - values_min),
                    0.0,
                    1.0,
                )
            )
            color = (
                AI4Animation.Color.Lerp(lowColor, centerColor, 2.0 * ratio)
                if ratio < 0.5
                else AI4Animation.Color.Lerp(centerColor, highColor, 2.0 * ratio - 1.0)
            )
            color = Utility.Opacity(color, opacity)
            cell = Rectangle(
                plot_rectangle.x + col * cell_width,
                plot_rectangle.y + row * cell_height,
                cell_width,
                cell_height,
            ).Screen()
            rl.DrawRectangleRec(cell.Tuple(), color)

    screen_rectangle = plot_rectangle.Screen()
    rl.DrawRectangleLinesEx(screen_rectangle.Tuple(), 2.0, frameColor)

    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y,
            size=0.02,
            color=AI4Animation.Color.BLACK,
            pivot=0.5,
        )


def BarPlot(
    x,
    y,
    w,
    h,
    values,
    label=None,
    min=None,
    max=None,
    colors=None,
    backgroundColor=None,
    frameColor=None,
):
    if len(values.shape) > 2:
        print(
            "Drawing bar plot for tensors with more than 2 dimensions is not supported."
        )
        return

    if len(values.shape) == 1:
        values = values.reshape(1, -1)

    rectangle = Rectangle(x, y, w, h)
    screenRectangle = rectangle.Screen()

    backgroundColor = (
        Utility.Opacity(AI4Animation.Color.GRAY, 0.5)
        if backgroundColor is None
        else backgroundColor
    )
    frameColor = AI4Animation.Color.BLACK if frameColor is None else frameColor
    if colors is None:
        colors = AI4Animation.Color.WHITE

    rl.DrawRectangleRec(screenRectangle.Tuple(), backgroundColor)

    rows = values.shape[0]
    cols = values.shape[1]

    bar_width = w / cols
    bar_height = h / rows
    row_gap = bar_height * 0.15
    bar_inner_height = bar_height - row_gap
    for row in range(rows):
        for col in range(cols):
            color = colors[row][col] if isinstance(colors, list) else colors
            value = values[row, col]
            if min is not None and max is not None:
                value = ClampValue(value, min, max)
                value = Utility.Normalize(value, min, max, 0.0, 1.0)
            ratio = bar_inner_height * value
            bar_x = AI4Animation.Standalone.ScreenWidth() * (
                (x + w - bar_width)
                if cols == 1
                else Utility.Normalize(col, 0, cols - 1, x, x + w - bar_width)
            )
            bar_y = AI4Animation.Standalone.ScreenHeight() * (
                (y + h - ratio)
                if rows == 1
                else Utility.Normalize(
                    row, 0, rows - 1, y + bar_height - ratio, y + h - ratio
                )
            )
            bar_w = AI4Animation.Standalone.ScreenWidth() * bar_width
            bar_h = AI4Animation.Standalone.ScreenHeight() * ratio
            rl.DrawRectangleRec((bar_x, bar_y, bar_w, bar_h), color)

    rl.DrawRectangleLinesEx(screenRectangle.Tuple(), 2.0, frameColor)

    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y + h / 4.0,
            size=h / 2.0,
            color=AI4Animation.Color.BLACK,
            pivot=0.5,
        )


def HorizontalPivot(
    x,
    y,
    w,
    h,
    value,
    label=None,
    limits=None,
    thickness=0.025,
    backgroundColor=None,
    pivotColor=None,
):
    if limits[0] == limits[1]:
        value = limits[0]
    else:
        value = Utility.Normalize(value, limits[0], limits[1], 0.0, 1.0)
    frameRectangle = Rectangle(x, y, w, h).Screen()
    pivotRectangle = Rectangle(
        x + value * (w - thickness / 2.0), y, w * thickness, h
    ).Screen()
    backgroundColor = (
        Utility.Opacity(AI4Animation.Color.WHITE, 0.5)
        if backgroundColor is None
        else backgroundColor
    )
    pivotColor = AI4Animation.Color.WHITE if pivotColor is None else pivotColor
    rl.DrawRectangleRec(frameRectangle.Tuple(), backgroundColor)
    rl.DrawRectangleRec(pivotRectangle.Tuple(), pivotColor)
    rl.DrawRectangleLinesEx(frameRectangle.Tuple(), 2.0, AI4Animation.Color.BLACK)
    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y + h / 4.0,
            size=h / 2.0,
            color=AI4Animation.Color.BLACK,
            pivot=0.5,
        )


def HorizontalBar(
    x,
    y,
    w,
    h,
    value,
    label=None,
    limits=None,
    backgroundColor=None,
    pivotColor=None,
    labelColor=None,
):
    if limits is not None:
        if limits[0] == limits[1]:
            value = limits[0]
        else:
            value = Utility.Normalize(value, limits[0], limits[1], 0.0, 1.0)
    frameRectangle = Rectangle(x, y, w, h).Screen()
    pivotRectangle = Rectangle(x, y, value * w, h).Screen()
    backgroundColor = (
        Utility.Opacity(AI4Animation.Color.BLACK, 0.5)
        if backgroundColor is None
        else backgroundColor
    )
    pivotColor = AI4Animation.Color.WHITE if pivotColor is None else pivotColor
    rl.DrawRectangleRec(frameRectangle.Tuple(), backgroundColor)
    rl.DrawRectangleRec(pivotRectangle.Tuple(), pivotColor)
    rl.DrawRectangleLinesEx(frameRectangle.Tuple(), 2.0, AI4Animation.Color.BLACK)
    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y + h / 4.0,
            size=h / 2.0,
            color=AI4Animation.Color.BLACK if labelColor is None else labelColor,
            pivot=0.5,
        )


def CircularPivot(
    x,
    y,
    w,
    h,
    value,
    label=None,
    limits=None,
    thickness=0.15,
    amplitude=1.0,
    backgroundColor=None,
    pivotColor=None,
):
    # Draws a circle in normalized screen space with a pivot dot placed on its
    # circumference at an angle given by value. value is interpreted as a fraction
    # of a full turn (cycles); pass limits=[min,max] to remap an arbitrary range.
    # amplitude in [0, 1] scales the pivot vector length (1.0 reaches the rim).
    if limits is not None:
        if limits[0] == limits[1]:
            value = limits[0]
        else:
            value = Utility.Normalize(value, limits[0], limits[1], 0.0, 1.0)
    angle = -2.0 * np.pi * value
    frame = Rectangle(x, y, w, h).Screen()
    cx = frame.x + frame.width / 2.0
    cy = frame.y + frame.height / 2.0
    radius = builtins.min(frame.width, frame.height) / 2.0
    length = radius * builtins.max(0.0, builtins.min(1.0, amplitude))
    backgroundColor = (
        Utility.Opacity(AI4Animation.Color.WHITE, 0.5)
        if backgroundColor is None
        else backgroundColor
    )
    pivotColor = AI4Animation.Color.WHITE if pivotColor is None else pivotColor
    # Screen y grows downward, so negate sin to keep a math-standard orientation.
    px = cx + length * np.cos(angle)
    py = cy - length * np.sin(angle)
    rl.DrawCircle(int(cx), int(cy), radius, backgroundColor)
    rl.DrawCircleLines(int(cx), int(cy), radius, AI4Animation.Color.BLACK)
    rl.DrawLine(int(cx), int(cy), int(px), int(py), pivotColor)
    rl.DrawCircle(int(px), int(py), builtins.max(radius * thickness, 2.0), pivotColor)
    if label is not None:
        AI4Animation.Draw.Text(
            label,
            x + w / 2.0,
            y + h + h / 4.0,
            size=h / 3.0,
            color=AI4Animation.Color.BLACK,
            pivot=0.5,
        )
