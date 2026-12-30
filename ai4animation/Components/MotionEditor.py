# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Editor component for interactive motion playback, timeline control, and module visualization."""

from ai4animation import Time
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Animation.TimeSeries import TimeSeries
from ai4animation.Components.Actor import Actor
from ai4animation.Components.Component import Component
from ai4animation.Math import Transform, Vector3


class MotionEditor(Component):
    def __init__(self, dataset, model_path=None, bone_names=None, hierarchy=None):
        self.Dataset = dataset
        self.ModelPath = model_path
        self.BoneNames = bone_names
        self.SourceHierarchy = hierarchy
        self.Scale = 1.0
        self.Translation = Vector3.Zero()
        self.ActiveModule = None
        self.Dropdown_Modules = None

    def Start(self):
        self.Actor = self.Entity.AddComponent(
            Actor(self.ModelPath, self.BoneNames, self.SourceHierarchy)
        )

        self.Timestamp = 0.0

        self.TimeSeries = TimeSeries(start=-0.5, end=0.5, samples=31)

        self.Timescale = 1.0
        self.Mirror = False

        self.Motion = None
        self.LoadMotion(0)

        self.Files = self.Dataset.Files

    def LoadMotion(self, index):
        if len(self.Dataset) > 0:
            if 0 <= index < len(self.Dataset):
                active = self.ActiveModule
                self.Motion = self.Dataset.LoadMotion(index)
                self.Timestamp = 0.0
                self.ActiveModule = (
                    next(
                        (
                            module
                            for module in self.Motion.Modules
                            if type(module) is type(active)
                            and module.GetName() == active.GetName()
                        ),
                        None,
                    )
                    if active is not None
                    else None
                )
                if self.Dropdown_Modules is not None:
                    self.RefreshModuleOptions()
        else:
            print("Dataset has no files")

    def RefreshModuleOptions(self):
        modules = self.Motion.Modules if self.IsSetup() else ()
        dropdown = self.Dropdown_Modules
        dropdown.Options = [(module.GetName(), self.SelectModule) for module in modules]
        dropdown.Items = None
        self.SetActiveModule(self.ActiveModule)

    def SelectModule(self, index):
        module = self.Motion.Modules[index]
        self.SetActiveModule(None if module is self.ActiveModule else module)

    def SetActiveModule(self, module):
        self.ActiveModule = module
        if self.Dropdown_Modules is not None:
            modules = self.Motion.Modules if self.IsSetup() else ()
            self.Dropdown_Modules.Colors = [item is module for item in modules]

    def GetModuleCanvas(self, module):
        editor = self.Canvas.Rectangle
        gutter = 0.012
        x = editor.x + editor.width + gutter
        return module.GetSettingsCanvas(
            self, (x, editor.y), (1.0 - gutter - x, editor.height)
        )

    def Update(self):
        self.LoadFrame(self.Timestamp)

    def IsSetup(self):
        return self.Motion is not None

    def IsPlaying(self):
        return self.Button_Play_Motion.Active

    def LoadFrame(self, timestamp):
        if self.IsSetup():
            self.Timestamp = timestamp
            if self.Actor:
                transforms = self.Motion.GetTransforms(
                    timestamp,
                    list(self.Actor.Skeleton.Hierarchy.BoneNames),
                    mirrored=self.Mirror,
                    scale=self.Scale,
                )
                Transform.SetPosition(
                    transforms,
                    Transform.GetPosition(transforms) + self.Translation,
                )
                self.Actor.Skeleton.SetTransforms(transforms)
                self.Actor.Skeleton.SetVelocities(
                    self.Motion.GetVelocities(
                        timestamp,
                        list(self.Actor.Skeleton.Hierarchy.BoneNames),
                        mirrored=self.Mirror,
                        scale=self.Scale,
                    )
                )
                self.Actor.Entity.SetScale(self.Scale)

            for module in self.Motion.Modules:
                module.Callback(self)

            if self.Actor:
                self.Actor.SyncToScene()

    def LoadPreviousMotion(self):
        index = self.Dataset.GetMotionIndex(self.Motion)
        self.LoadMotion(0 if index is None else (index - 1))

    def LoadNextMotion(self):
        index = self.Dataset.GetMotionIndex(self.Motion)
        self.LoadMotion(0 if index is None else (index + 1))

    def GetAssetLabel(self):
        index = self.Dataset.GetMotionIndex(self.Motion)
        return f"Asset {0 if index is None else index + 1}/{len(self.Dataset)}"

    def GetAssetSliderValue(self):
        count = max(len(self.Dataset) - 1, 1)
        index = self.Dataset.GetMotionIndex(self.Motion)
        return 0.0 if index is None else index / count

    def SetAssetSliderValue(self, value):
        count = max(len(self.Dataset) - 1, 1)
        self.LoadMotion(int(round(value * count)))

    def GetTimelineSliderValue(self):
        return self.Timestamp / self.Motion.TotalTime

    def SetTimelineSliderValue(self, value):
        self.Timestamp = value * self.Motion.TotalTime

    def Standalone(self):
        self.Canvas = AI4Animation.GUI.Canvas(
            pos=(0.25, 0.065),
            size=(0.5, 0.172),
            label="Motion Editor",
            scale_width=True,
            scale_height=False,
        )
        background = AI4Animation.Color.GetColor(0.88, 0.90, 0.90)
        for text, y, height, font_size, color in (
            (self.GetAssetLabel, 0.04, 0.028, 0.012, AI4Animation.Color.BLACK),
            (
                lambda: f"{self.Timestamp:.2f}s",
                0.078,
                0.026,
                0.014,
                AI4Animation.Color.BLACK,
            ),
            (
                lambda: f"{self.Motion.Framerate:.1f} Hz",
                0.104,
                0.016,
                0.011,
                AI4Animation.Color.GetColor(0.30, 0.34, 0.36),
            ),
        ):
            self.Canvas.AddItem(
                AI4Animation.GUI.Label(
                    text,
                    pos=(0.8875, y),
                    size=(0.0925, height),
                    font_size=font_size,
                    color=color,
                    background=background,
                )
            )
        self.Slider_Assets = AI4Animation.GUI.Slider(
            pos=(0.165, 0.04),
            size=(0.7125, 0.028),
            value=0.0,
            min=0.0,
            max=1.0,
            fill_color=AI4Animation.Color.GetColor(0.56, 0.88, 0.97),
        ).Bind(self.GetAssetSliderValue, self.SetAssetSliderValue)
        self.Button_Prev_Motion = AI4Animation.GUI.Button(
            pos=(0.02, 0.04), size=(0.06, 0.028), label="<<", state=False, toggle=False
        )
        self.Button_Next_Motion = AI4Animation.GUI.Button(
            pos=(0.09, 0.04), size=(0.06, 0.028), label=">>", state=False, toggle=False
        )
        self.Button_Play_Motion = AI4Animation.GUI.Button(
            pos=(0.02, 0.078),
            size=(0.13, 0.042),
            label="|>",
            state=False,
            toggle=True,
            color_default=AI4Animation.Color.GREEN,
            color_hovered=AI4Animation.Color.GREEN,
            color_active=AI4Animation.Color.RED,
        )
        self.Slider_Timeline = AI4Animation.GUI.Slider(
            pos=(0.165, 0.078),
            size=(0.7125, 0.042),
            value=0.0,
            min=0.0,
            max=1.0,
            fill_color=AI4Animation.Color.GetColor(0.56, 0.88, 0.97),
        ).Bind(self.GetTimelineSliderValue, self.SetTimelineSliderValue)
        self.Slider_Scale = AI4Animation.GUI.Slider(
            pos=(0.8875, 0.145),
            size=(0.0925, 0.015),
            value=1.0,
            min=0.5,
            max=1.5,
            fill_color=AI4Animation.Color.GetColor(0.56, 0.88, 0.97),
        ).Bind(self, "Scale")
        self.Dropdown_Modules = AI4Animation.GUI.Dropdown(
            pos=(0.02, 0.13), size=(0.22, 0.03), label="Modules"
        )
        self.RefreshModuleOptions()
        self.Button_Mirror = AI4Animation.GUI.Button(
            pos=(0.8875, 0.13),
            size=(0.0925, 0.015),
            label="Mirror",
            state=False,
            toggle=False,
        )
        self.Search_Field = AI4Animation.GUI.TextField(
            pos=(0.255, 0.13), size=(0.6225, 0.03), default="Search..."
        )
        for item in (
            self.Slider_Assets,
            self.Button_Prev_Motion,
            self.Button_Next_Motion,
            self.Button_Play_Motion,
            self.Slider_Timeline,
            self.Slider_Scale,
            self.Dropdown_Modules,
            self.Button_Mirror,
            self.Search_Field,
        ):
            self.Canvas.AddItem(item)

    def DrawControlText(self, control, text, size=0.016):
        rectangle = self.Canvas.ToCanvas(control.Rectangle)
        font_size = int(AI4Animation.Standalone.ScreenHeight() * size)
        width = rectangle.Screen().width * 0.96
        fitted = text
        while fitted and AI4Animation.Font.Measure(fitted, font_size).x > width:
            text = text[:-1]
            fitted = text + "..." if text else ""
        AI4Animation.Draw.Text(
            fitted,
            rectangle.x + rectangle.width / 2.0,
            rectangle.y + (rectangle.height - size) / 2.0,
            size,
            AI4Animation.Color.BLACK,
            pivot=0.5,
        )

    def GUI(self):
        self.Button_Play_Motion.Label = "||" if self.Button_Play_Motion.Active else "|>"
        self.Button_Mirror.Active = self.Mirror
        self.Canvas.GUI()

        if self.Search_Field.Changed:
            self.Dataset.Filter(self.Search_Field.Text)
        if self.Button_Prev_Motion.IsPressed():
            self.LoadPreviousMotion()
        if self.Button_Next_Motion.IsPressed():
            self.LoadNextMotion()

        self.DrawControlText(self.Slider_Assets, self.Motion.Name)
        self.DrawControlText(
            self.Slider_Scale, f"Scale: {self.Slider_Scale.GetValue():.2f}", size=0.01
        )

        if self.Button_Play_Motion.Active:
            self.Timestamp = (self.Timestamp + Time.DeltaTime) % self.Motion.TotalTime
        self.DrawControlText(
            self.Slider_Timeline,
            f"{self.Motion.GetFrameIndices(self.Timestamp)[0] + 1}/{self.Motion.NumFrames}",
            size=0.025,
        )

        if self.Button_Mirror.IsPressed():
            self.Mirror = not self.Mirror
        self.Button_Mirror.Active = self.Mirror
        if self.ActiveModule is not None:
            self.GetModuleCanvas(self.ActiveModule).GUI()
            self.ActiveModule.GUI(self)

    def Draw(self):
        if self.ActiveModule is not None:
            # Scene drawing runs before the GUI, including after a clip change.
            self.GetModuleCanvas(self.ActiveModule)
            self.ActiveModule.Draw(self)
