# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from platform import python_version
from time import monotonic

import raylib as rl
import torch
from ai4animation import Time
from ai4animation.AI.NeuralNetwork import NeuralNetwork
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Math import Tensor


class DebugPanel:
    def __init__(self, toolbarCanvas):
        self.Button = toolbarCanvas.AddItem(
            AI4Animation.GUI.Button(
                pos=(0.94, 0.14),
                size=(0.025, 0.72),
                label="?",
                state=False,
                color_default=AI4Animation.Color.GetColor(0.18, 0.19, 0.20),
                color_hovered=AI4Animation.Color.GetColor(0.31, 0.33, 0.35),
                color_active=AI4Animation.Color.RED,
                border_default=AI4Animation.Color.GetColor(0.31, 0.33, 0.35),
                border_hovered=AI4Animation.Color.LIGHTGRAY,
                border_active=AI4Animation.Color.GetColor(0.55, 0.0, 0.0),
            )
        )
        self.Canvas = AI4Animation.GUI.Canvas(
            pos=(0.19, 0.63),
            size=(0.62, 0.34),
            label="Debug Info",
            layout="vertical",
            scale_height=False,
            padding=(0.025, 0.007, 0.025, 0.007),
            spacing=0.002,
        )
        self.Canvas.HeadColor = AI4Animation.Color.GetColor(0.09, 0.10, 0.11, 0.5)
        self.Canvas.BodyColor = AI4Animation.Color.GetColor(0.12, 0.13, 0.14, 0.6)
        self.Canvas.FrameColor = toolbarCanvas.FrameColor
        self.SectionColor = AI4Animation.Color.GetColor(0.65, 0.81, 0.95)
        self.Rows = ()
        self.NextRefresh = 0.0

    @staticmethod
    def FormatSize(size):
        if size >= 1024**3:
            return f"{size / 1024**3:.1f} GiB"
        if size >= 1024**2:
            return f"{size / 1024**2:.1f} MiB"
        if size >= 1024:
            return f"{size / 1024:.1f} KiB"
        return f"{size} B"

    @staticmethod
    def DescribeModel(model):
        info = model.GetDiagnostics()
        parts = [info.Backend, *info.Devices, *info.DataTypes]
        if info.Parameters is not None:
            parts.append(f"{info.Parameters:,} params")
        if info.TensorBytes is not None:
            parts.append(f"{DebugPanel.FormatSize(info.TensorBytes)} tensors")
        if info.Training:
            parts.append("training mode")
        return " | ".join(parts)

    @staticmethod
    def FrameRows():
        standalone = AI4Animation.Standalone
        scene = AI4Animation.Scene
        selected = standalone.SceneHierarchyPanel.SelectedEntity
        width, height = standalone.ScreenWidth(), standalone.ScreenHeight()
        renderWidth, renderHeight = rl.GetRenderWidth(), rl.GetRenderHeight()
        viewport = f"Viewport: {width} x {height}"
        if (renderWidth, renderHeight) != (width, height):
            viewport += f" | Framebuffer: {renderWidth} x {renderHeight}"
        components = sum(len(entity.Components) for entity in scene.Entities)
        sceneInfo = (
            f"{len(scene.Entities):,} entities | {components:,} components"
            f" | {len(scene.Geometry.Colliders):,} colliders"
        )
        if scene.ContainsEntity(selected):
            sceneInfo += f" | Selected: {selected.Name}"
        return [
            ("Frame & Scene", True),
            (
                f"{rl.GetFPS()} FPS | Last frame: {rl.GetFrameTime() * 1000:.1f} ms",
                False,
            ),
            (viewport, False),
            (
                f"Simulation step: {Time.DeltaTime * 1000:.1f} ms"
                f" | Timescale: {Time.Timescale:g}x",
                False,
            ),
            (sceneInfo, False),
        ]

    @staticmethod
    def RuntimeRows():
        program = type(AI4Animation.Program).__name__
        mode = AI4Animation.RunMode.name.title()
        profiler = "on" if AI4Animation.Profiler else "off"
        device = Tensor.TensorDevice.value
        backend = Tensor.TensorBackend.name
        rows = [
            ("Runtime", True),
            (f"{program} | {mode} | Profiler: {profiler}", False),
            (
                f"Python {python_version()} | PyTorch {torch.__version__}"
                f" | Default device: {device} | Tensors: {backend}",
                False,
            ),
        ]
        # The panel should not initialize CUDA just to display its diagnostics.
        if torch.cuda.is_initialized():
            index = torch.cuda.current_device()
            allocated = DebugPanel.FormatSize(torch.cuda.memory_allocated(index))
            reserved = DebugPanel.FormatSize(torch.cuda.memory_reserved(index))
            rows.append(
                (
                    f"cuda:{index} ({torch.cuda.get_device_name(index)})"
                    f" | PyTorch: {allocated} allocated / {reserved} reserved",
                    False,
                )
            )
        elif Tensor.TensorDevice == Tensor.Device.GPU:
            rows.append(("CUDA not initialized", False))
        return rows

    def Refresh(self):
        now = monotonic()
        if now < self.NextRefresh:
            return
        self.NextRefresh = now + 1.0

        models = NeuralNetwork.GetLoadedModels()
        rows = self.FrameRows() + self.RuntimeRows()
        rows.append((f"Loaded Models ({len(models)})", True))
        entries = sorted(
            ((model.Name, self.DescribeModel(model)) for model in models),
            key=lambda entry: (entry[0].casefold(), entry),
        )
        for name, details in entries:
            rows.append((f"{name}  |  {details}", False))
        if not entries:
            rows.append(("No models loaded", False))
        self.SetRows(tuple(rows))

    def SetRows(self, rows):
        if rows == self.Rows:
            return

        self.Rows = rows
        rowHeight = 0.024
        canvas = self.Canvas
        height = (
            canvas.Header.height
            + canvas.Padding[1]
            + len(rows) * rowHeight
            + (len(rows) - 1) * canvas.Spacing
            + canvas.Padding[3]
        )
        canvas.Rectangle.height = min(height, 0.34)
        canvas.Rectangle.y = canvas.Header.y = 0.97 - canvas.Rectangle.height

        for item in tuple(canvas.Items):
            canvas.RemoveItem(item)
        for text, isSection in rows:
            canvas.AddItem(
                AI4Animation.GUI.Label(
                    text,
                    size=(0.94, rowHeight),
                    font_size=0.016 if isSection else 0.014,
                    color=self.SectionColor if isSection else AI4Animation.Color.WHITE,
                )
            )

    def GUI(self):
        if self.Button.Active:
            self.Refresh()
            self.Canvas.GUI()
        else:
            self.NextRefresh = 0.0
