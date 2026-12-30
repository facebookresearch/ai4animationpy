# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from ai4animation.AI4Animation import AI4Animation
from ai4animation.Standalone.Panels.DebugPanel import DebugPanel


class ToolbarPanel:
    def __init__(self):
        self.Canvas = AI4Animation.GUI.Canvas(
            pos=(0.0, 0.0),
            size=(1.0, 0.055),
            layout="horizontal",
            padding=(0.007, 0.14, 0.0, 0.0),
            spacing=0.003,
        )
        self.Canvas.BodyColor = AI4Animation.Color.GetColor(0.12, 0.13, 0.14, 0.96)
        self.Canvas.FrameColor = AI4Animation.Color.GetColor(0.25, 0.27, 0.29)
        self.DebugPanel = DebugPanel(self.Canvas)

    def GUI(self):
        self.Canvas.GUI()
        self.DebugPanel.GUI()
