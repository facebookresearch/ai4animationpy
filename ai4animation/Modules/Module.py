# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Abstract base class for animation modules."""

from abc import ABC

from ai4animation.AI4Animation import AI4Animation


class Module(ABC):
    """Base class for pluggable animation data extraction modules."""

    def __init__(self, motion) -> None:
        self.Motion = motion
        self.SettingsCanvas = None

    def Initialize(self):  # noqa: B027
        pass

    def GetName(self) -> str:
        """Return the name of this module subclass."""
        return type(self).__name__

    def GetSettingsCanvas(self, editor, pos, size):
        if self.SettingsCanvas is None:
            canvas = AI4Animation.GUI.Canvas(
                pos=pos,
                size=size,
                label=f"{self.GetName()} Settings",
                scale_height=False,
            )
            color = AI4Animation.Color.GetColor
            canvas.HeadColor = color(0.15, 0.23, 0.28)
            canvas.BodyColor = color(0.09, 0.13, 0.16, 0.94)
            canvas.FrameColor = color(0.48, 0.68, 0.76)
            self.BuildSettings(canvas, editor)
            self.SettingsCanvas = canvas
        return self.SettingsCanvas

    def BuildSettings(self, canvas, editor) -> None:
        """Add controls or DrawItems to the module's canvas on first use."""
        canvas.AddItem(
            AI4Animation.GUI.Label(
                "No editable settings",
                pos=(0.04, 0.042),
                size=(0.92, 0.032),
                font_size=0.016,
                color=AI4Animation.Color.WHITE,
            )
        )

    def Callback(self, editor) -> None:
        """Called for every module when the editor loads a frame."""

    def GUI(self, editor) -> None:
        """Draw additional overlays while this module is selected."""

    def Draw(self, editor) -> None:
        """Draw the scene visualization while this module is selected."""
