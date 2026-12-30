# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
import sys

import raylib as rl
from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Components.Camera import Camera
from ai4animation.Components.Grid import Grid
from ai4animation.Components.VideoRecorder import VideoRecorder
from ai4animation.Math import Rotation, Vector3
from ai4animation.Standalone.Panels.InspectorPanel import InspectorPanel
from ai4animation.Standalone.Panels.SceneHierarchyPanel import SceneHierarchyPanel
from ai4animation.Standalone.Panels.ToolbarPanel import ToolbarPanel

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
MAX_DELTA_TIME = 0.1


class Standalone:
    def __init__(self):
        AI4Animation.Standalone = self
        AI4Animation.Draw = Utility.LoadModule(os.path.dirname(__file__) + "/Draw.py")
        AI4Animation.GUI = Utility.LoadModule(os.path.dirname(__file__) + "/GUI.py")
        AI4Animation.Font = Utility.LoadModule(os.path.dirname(__file__) + "/Font.py")
        AI4Animation.Color = Utility.LoadModule(
            os.path.dirname(__file__) + "/Color.py"
        ).Color
        rl.SetConfigFlags(rl.FLAG_MSAA_4X_HINT | rl.FLAG_WINDOW_RESIZABLE)
        rl.InitWindow(1920, 1080, Utility.ToBytes("AI4AnimationPy"))
        AI4Animation.Font.Load()
        monitor = rl.GetCurrentMonitor()
        if (
            rl.GetMonitorWidth(monitor) < DEFAULT_WIDTH
            or rl.GetMonitorHeight(monitor) < DEFAULT_HEIGHT
        ):
            rl.MaximizeWindow()

        self.ToolbarPanel = ToolbarPanel()
        self.InspectorPanel = InspectorPanel()
        self.SceneHierarchyPanel = SceneHierarchyPanel()

        self.Camera = AI4Animation.Scene.AddEntity("Camera").AddComponent(Camera())
        self.VideoRecorder = self.Camera.Entity.AddComponent(VideoRecorder())
        self.RenderPipeline = self.LoadModule("RenderPipeline").RenderPipeline(
            self.Camera.Camera
        )

        self.Primitives = self.LoadModule("Primitive")

        self.Ground = AI4Animation.Scene.AddEntity("Ground").AddComponent(
            Grid(25, 10, self.RenderPipeline)
        )

        self.Wall1 = AI4Animation.Scene.AddEntity(
            "Wall1", Vector3.Create(0.0, 12.5, -12.5), Rotation.Euler(90.0, 0.0, 0.0)
        ).AddComponent(Grid(25, 10, self.RenderPipeline))
        self.Wall2 = AI4Animation.Scene.AddEntity(
            "Wall2", Vector3.Create(-12.5, 12.5, 0.0), Rotation.Euler(90.0, 90.0, 0.0)
        ).AddComponent(Grid(25, 10, self.RenderPipeline))
        self.Wall3 = AI4Animation.Scene.AddEntity(
            "Wall3", Vector3.Create(12.5, 12.5, 0.0), Rotation.Euler(90.0, -90.0, 0.0)
        ).AddComponent(Grid(25, 10, self.RenderPipeline))
        self.Wall4 = AI4Animation.Scene.AddEntity(
            "Wall4", Vector3.Create(0.0, 12.5, 12.5), Rotation.Euler(90.0, 180.0, 0.0)
        ).AddComponent(Grid(25, 10, self.RenderPipeline))

        self.IO = self.LoadModule("InputSystem")

    def WindowPosition(self):
        pos = rl.GetWindowPosition()
        return [int(pos.x), int(pos.y)]

    def ScreenWidth(self):
        return int(rl.GetScreenWidth())

    def ScreenHeight(self):
        return int(rl.GetScreenHeight())

    def ScaleRatio(self):
        ratio_x = self.ScreenWidth() / DEFAULT_WIDTH
        ratio_y = self.ScreenHeight() / DEFAULT_HEIGHT
        ratio = (ratio_x + ratio_y) / 2
        return ratio

    def ToScreen(self, coordinates):
        return (
            int(coordinates[0] * self.ScreenWidth()),
            int(coordinates[1] * self.ScreenHeight()),
        )

    def SetTargetFPS(self, fps):
        rl.SetTargetFPS(fps)

    def Run(self):
        while not rl.WindowShouldClose():
            AI4Animation.Update(Utility.Clamp(rl.GetFrameTime(), 0.0, MAX_DELTA_TIME))
        self.Exit()

    def Exit(self):
        AI4Animation.Running = False
        self.VideoRecorder.Destroy()
        self.Camera.Destroy()
        self.InspectorPanel.Destroy()
        self.SceneHierarchyPanel.Destroy()
        self.RenderPipeline.UnloadAll()
        AI4Animation.Font.Unload()
        rl.CloseWindow()
        sys.exit()

    def DrawDebug(self):
        debug = self.SceneHierarchyPanel
        if (
            debug.HoveredEntity is not None
            or debug.SelectedEntity is not None
            or any(
                button.Active
                for button in (
                    debug.ButtonColliders,
                    debug.ButtonBounds,
                    debug.ButtonFrustums,
                )
            )
        ):
            AI4Animation.Draw.SetDepthRendering(True)
            try:
                if debug.ButtonColliders.Active:
                    AI4Animation.Scene.DrawColliders()
                if debug.ButtonBounds.Active:
                    debug.DrawBounds()
                if debug.ButtonFrustums.Active:
                    debug.DrawFrustums()
                AI4Animation.Draw.SetDepthRendering(False)
                debug.DrawSelection()
            finally:
                AI4Animation.Draw.SetDepthRendering(False)
        if debug.ButtonHierarchy.Active:
            AI4Animation.Draw.SetDepthRendering(False)
            AI4Animation.Scene.DrawHierarchy()

    def Draw(self):
        AI4Animation.__DRAW__()
        self.DrawDebug()

    def GUI(self):
        if self.SceneHierarchyPanel.ButtonHierarchy.Active:
            AI4Animation.Scene.DrawLabels()
        self.SceneHierarchyPanel.GUI()
        self.InspectorPanel.SetEntity(self.SceneHierarchyPanel.SelectedEntity)
        self.InspectorPanel.GUI()
        self.ToolbarPanel.GUI()

    def Update(self):
        AI4Animation.__UPDATE__()
        # Render
        rl.rlDisableColorBlend()
        rl.BeginDrawing()
        self.RenderPipeline.Render(self.Draw)
        # UI
        rl.rlEnableColorBlend()
        AI4Animation.GUI.BeginFrame()
        AI4Animation.Draw.Text(
            "FPS " + str(rl.GetFPS()), 0.02, 0.97, 0.02, AI4Animation.Color.BLACK
        )
        AI4Animation.__GUI__()
        self.GUI()
        rl.EndDrawing()

    def SetFramerate(self, fps):  # 0 is unlimited, fps otherwise
        rl.SetTargetFPS(fps)

    def LoadModule(self, name):
        return Utility.LoadModule(os.path.dirname(__file__) + "/" + name + ".py")

    def CreateSkinnedMeshRenderer(self, actor, glb):
        from ai4animation.Components.SkinnedMeshRenderer import SkinnedMeshRenderer

        return SkinnedMeshRenderer(actor, glb)
