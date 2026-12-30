# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from pathlib import Path

import numpy as np
import raylib as rl
from ai4animation import (
    Actor,
    AI4Animation,
    FeedTensor,
    GuidanceModule,
    MotionModule,
    NeuralNetwork,
    ReadTensor,
    RootModule,
    Rotation,
    Tensor,
    Time,
    TimeSeries,
    Transform,
    Utility,
    Vector3,
)
from LegIK import LegIK
from Sequence import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_PATH = SCRIPT_DIR.parent.parent / "_ASSETS_" / "Geno"

Definitions = Utility.LoadModule(str(ASSETS_PATH / "Definitions.py"), "Definitions")

MIN_TIMESCALE = 1.0
MAX_TIMESCALE = 1.5
SYNCHRONIZATION_SENSITIVITY = 5
TIMESCALE_SENSITIVITY = 5
SEQUENCE_WINDOW = 0.5
SEQUENCE_LENGTH = 16
SEQUENCE_FPS = 30
PREDICTION_FPS = 10


# The locomotion system was trained on the Style100 dataset.
class Program:
    def Start(self):
        self.Actor = AI4Animation.Scene.AddEntity("Actor").AddComponent(
            Actor(
                str(ASSETS_PATH / "Model.glb"),
                Definitions.FULL_BODY_NAMES,
            )
        )
        AI4Animation.Standalone.Camera.SetTarget(self.Actor.Entity)

        self.Model = NeuralNetwork.LoadModel(SCRIPT_DIR / "Network.pt", trusted=True)
        self.PostProcessor = NeuralNetwork.LoadModel(
            SCRIPT_DIR / "PostProcessor.pt", trusted=True
        )

        self.NetworkIterations = 3

        self.Synchronization = 0.0
        self.Timescale = 1.0

        self.TrajectoryCorrection = 0.25
        self.ContactPower = 3.0
        self.ConnectionPower = 2.0
        self.EulerIntegration = 0.5

        self.ControlSeries = TimeSeries(0.0, SEQUENCE_WINDOW, SEQUENCE_LENGTH)
        self.SimulationObject = RootModule.Series(self.ControlSeries)

        self.RootControl = RootModule.Series(self.ControlSeries)
        self.GuidanceControl = GuidanceModule.Guidance(
            "Guidance",
            list(self.Actor.Skeleton.Hierarchy.BoneNames),
            self.Actor.Skeleton.GetPositions().copy(),
        )
        self.GuidanceTemplates = {}
        for path in sorted((SCRIPT_DIR / "Guidances").glob("*.npz")):
            with np.load(path, allow_pickle=True) as data:
                name = path.stem
                self.GuidanceTemplates[name] = GuidanceModule.Guidance(
                    name, data["Names"], data["Positions"]
                )
                print("Added Guidance:", name)

        self.GuidanceNames = sorted(self.GuidanceTemplates.keys())

        self.GuidanceStyleIndex = 0
        self.SelectedGuidance = self.GuidanceNames[self.GuidanceStyleIndex]
        self.GuidanceControl.Positions = self.GuidanceTemplates[
            self.SelectedGuidance
        ].Positions.copy()

        self.DirectionMouseStart = None
        self.Sequence = None

        self.ContactBones = [
            Definitions.LeftAnkleName,
            Definitions.LeftBallName,
            Definitions.RightAnkleName,
            Definitions.RightBallName,
        ]
        missing = [
            name
            for name in self.ContactBones
            if name not in self.Actor.Skeleton.Hierarchy.NameToIndex
        ]
        if missing:
            raise ValueError(f"Actor is missing configured contact bones: {missing}")
        self.SolveIK = True
        self.SolverIterations = 1
        self.SolverAccuracy = 1e-3
        skeleton = self.Actor.Skeleton
        self.LeftLegIK = LegIK(
            skeleton.CreateIK(Definitions.LeftHipName, Definitions.LeftAnkleName),
            skeleton.CreateIK(Definitions.LeftAnkleName, Definitions.LeftBallName),
        )
        self.RightLegIK = LegIK(
            skeleton.CreateIK(Definitions.RightHipName, Definitions.RightAnkleName),
            skeleton.CreateIK(Definitions.RightAnkleName, Definitions.RightBallName),
        )

        AI4Animation.Standalone.IO.LogErrorIfGamepadNotAvailable()

    def SetGuidance(self, index):
        self.GuidanceStyleIndex = index % len(self.GuidanceNames)
        self.SelectedGuidance = self.GuidanceNames[self.GuidanceStyleIndex]
        self.GuidanceControl.Positions = self.GuidanceTemplates[
            self.SelectedGuidance
        ].Positions.copy()

    def Update(self):
        # Update control every frame
        self.Control()

        # Predict on the same clock used to advance the sequence.
        if (
            self.Sequence is None
            or self.Sequence.Timestamps[0] <= -1.0 / PREDICTION_FPS
        ):
            self.Predict()

        # Animate motion every frame
        self.Animate()

    def Control(self):
        # Note: raylib is used for control inputs so headless/manual mode not yet supported
        speed_sprint = 2.0
        speed_normal = 1.0
        if AI4Animation.Standalone.IO.GamepadAvailable():
            left_stick = AI4Animation.Standalone.IO.GetLeftStick()
            right_stick = AI4Animation.Standalone.IO.GetRightStick()
            speed = (
                speed_sprint
                if AI4Animation.Standalone.IO.IsLeftStickPressed()
                else speed_normal
            )

            # Handle guidance selection with L1 and R1 buttons
            if AI4Animation.Standalone.IO.IsL1Pressed():
                self.SetGuidance(self.GuidanceStyleIndex - 1)
            if AI4Animation.Standalone.IO.IsR1Pressed():
                self.SetGuidance(self.GuidanceStyleIndex + 1)

        # Keyboard control when no gamepad is available
        else:
            # WASD for left stick (velocity)
            # Left Shift for speed
            # Right Click and move mouse for right stick (direction)
            # Detail: We use momentum on the mouse direction start point to smooth out control over using GetMouseDeltaOnScreen() which is very noisy
            left_stick_vec3 = AI4Animation.Standalone.IO.GetWASDQE()
            left_stick = [left_stick_vec3[0], left_stick_vec3[2]]
            speed = speed_sprint if rl.IsKeyDown(rl.KEY_LEFT_SHIFT) else speed_normal
            if rl.IsMouseButtonDown(rl.MOUSE_BUTTON_RIGHT):
                pos = np.array(AI4Animation.Standalone.IO.GetMousePositionOnScreen())
                if self.DirectionMouseStart is None:
                    self.DirectionMouseStart = pos
                else:
                    momentum = 0.01
                    self.DirectionMouseStart *= 1 - momentum
                    self.DirectionMouseStart += pos * momentum
                right_stick = [
                    pos[0] - self.DirectionMouseStart[0],
                    self.DirectionMouseStart[1] - pos[1],
                ]
            else:
                self.DirectionMouseStart = None
                right_stick = [0, 0]

            # Handle guidance selection with Q and E keys
            if rl.IsKeyPressed(rl.KEY_Q):
                self.SetGuidance(self.GuidanceStyleIndex - 1)
            if rl.IsKeyPressed(rl.KEY_E):
                self.SetGuidance(self.GuidanceStyleIndex + 1)

        velocity = speed * Vector3.ClampMagnitude(
            Vector3.Create(left_stick[0], 0, -left_stick[1]), 1.0
        )

        direction = Vector3.Create(right_stick[0], 0, -right_stick[1])

        position = Vector3.Lerp(
            self.SimulationObject.GetPosition(0),
            self.Actor.Skeleton.GetRootPosition(),
            self.Synchronization,
        )

        # Simulation
        self.SimulationObject.Control(position, direction, velocity, Time.DeltaTime)

        speed = Vector3.Length(velocity)
        self.GuidanceControl.Positions = self.GuidanceTemplates[
            "Idle" if speed < 0.1 else self.SelectedGuidance
        ].Positions.copy()

        if self.Sequence is None:
            self.RootControl.Transforms = Tensor.Copy(self.SimulationObject.Transforms)
            self.RootControl.Velocities = Tensor.Copy(self.SimulationObject.Velocities)
        else:
            self.ComputeTrajectory()

    def ComputeTrajectory(self):
        self.RootControl.Transforms = Transform.Interpolate(
            self.SimulationObject.Transforms,
            self.Sequence.Trajectory.Transforms,
            self.TrajectoryCorrection,
        )
        times = self.RootControl.Timestamps
        offsets = (
            Transform.GetPosition(self.RootControl.Transforms)
            - self.Actor.Skeleton.GetRootPosition()
        )
        # Fit a velocity from the current pose to each suffix of the trajectory.
        weightedOffsets = times[:, None] * offsets
        squaredTimes = times * times
        for i in range(self.RootControl.SampleCount):
            self.RootControl.Velocities[i] = Tensor.Sum(
                weightedOffsets[i:], axis=0, keepDim=False
            ) / Tensor.Sum(squaredTimes[i:], axis=0, keepDim=False)
        self.RootControl.Velocities = Vector3.Lerp(
            self.RootControl.Velocities,
            self.Sequence.Trajectory.Velocities,
            self.TrajectoryCorrection,
        )

    def Predict(self):
        inputs = FeedTensor("X", self.Model.TorchModel.input_dim())

        root = self.Actor.Skeleton.Root

        transforms = Transform.TransformationTo(
            self.Actor.Skeleton.GetTransforms(), root
        )
        velocities = Vector3.DirectionTo(self.Actor.Skeleton.GetVelocities(), root)
        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)

        futureRootTransforms = Transform.TransformationTo(
            self.RootControl.Transforms, root
        )
        futureRootVelocities = Vector3.DirectionTo(self.RootControl.Velocities, root)

        inputs.FeedVector3(
            Transform.GetPosition(futureRootTransforms), x=True, y=False, z=True
        )
        inputs.FeedVector3(
            Transform.GetAxisZ(futureRootTransforms), x=True, y=False, z=True
        )
        inputs.FeedVector3(futureRootVelocities, x=True, y=False, z=True)

        inputs.Feed(self.GuidanceControl.Positions)

        outputs = self.Model.Run(
            inputs.GetTensor().reshape(1, -1), iterations=self.NetworkIterations
        )
        outputs = ReadTensor("Y", Tensor.ToNumPy(outputs.reshape(SEQUENCE_LENGTH, -1)))

        # The demo checkpoint predicts incremental root motion and joint data
        # relative to each future root, not the project's reference-root format.
        futureRootVectors = outputs.ReadVector3()
        futureRootDelta = Tensor.ZerosLike(futureRootVectors)
        for i in range(1, SEQUENCE_LENGTH):
            futureRootDelta[i] = futureRootDelta[i - 1] + futureRootVectors[i]
        futureRootTransforms = Transform.TransformationFrom(
            Transform.DeltaXZ(futureRootDelta), root
        )
        futureRootVelocities = Tensor.ZerosLike(futureRootVectors)
        futureRootVelocities[..., [0, 2]] = (
            futureRootVectors[..., [0, 2]] * SEQUENCE_FPS
        )
        futureRootVelocities = Vector3.DirectionFrom(
            futureRootVelocities, futureRootTransforms
        )

        futureMotionTransforms = Transform.TransformationFrom(
            Transform.TR(
                outputs.ReadVector3(self.Actor.Skeleton.Hierarchy.BoneCount),
                outputs.ReadRotation3D(self.Actor.Skeleton.Hierarchy.BoneCount),
            ),
            futureRootTransforms.reshape(SEQUENCE_LENGTH, 1, 4, 4),
        )
        futureMotionVelocities = Vector3.DirectionFrom(
            outputs.ReadVector3(self.Actor.Skeleton.Hierarchy.BoneCount),
            futureRootTransforms.reshape(SEQUENCE_LENGTH, 1, 4, 4),
        )

        bones = list(self.Actor.Skeleton.Hierarchy.BoneNames)
        self.Sequence = Sequence(
            self.ControlSeries,
            RootModule.Series(
                self.ControlSeries, futureRootTransforms, futureRootVelocities
            ),
            MotionModule.Series(
                self.ControlSeries,
                bones,
                futureMotionTransforms,
                futureMotionVelocities,
            ),
            previous=self.Sequence,
        )
        self.Sequence.Connect(self.Actor.Skeleton, self.ConnectionPower)

        # Keep the legacy checkpoint's contact features and their order.
        inputs = FeedTensor("Contacts", self.PostProcessor.TorchModel.input_dim())
        currentTransforms = self.Actor.Skeleton.GetTransforms(self.ContactBones)
        targetTransforms = self.Sequence.Motion.GetTransforms(self.ContactBones)[1:]
        currentVelocities = self.Actor.Skeleton.GetVelocities(self.ContactBones)
        targetVelocities = self.Sequence.Motion.GetVelocities(self.ContactBones)[1:]
        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)
        inputs.Feed(
            Vector3.Distance(
                Transform.GetPosition(currentTransforms),
                Transform.GetPosition(targetTransforms),
            )
        )
        inputs.Feed(
            Rotation.Angle(
                Transform.GetRotation(currentTransforms),
                Transform.GetRotation(targetTransforms),
            )
        )
        inputs.Feed(Vector3.Distance(currentVelocities, targetVelocities))
        contacts = Tensor.ToNumPy(
            self.PostProcessor.Run(inputs.GetTensor()).reshape(
                SEQUENCE_LENGTH, len(self.ContactBones)
            )
        )
        self.Sequence.Contacts = Tensor.Pow(
            Tensor.Clamp(contacts, 0.0, 1.0), self.ContactPower
        )

    def Animate(self):
        dt = Time.DeltaTime

        requiredSpeed = (
            Vector3.Distance(
                self.Actor.Skeleton.GetRootPosition(),
                self.SimulationObject.GetPosition(0),
            )
            + self.SimulationObject.GetLength()
        ) / SEQUENCE_WINDOW
        predictedSpeed = self.Sequence.GetLength() / SEQUENCE_WINDOW
        if requiredSpeed > 0.1 and predictedSpeed > 0.1:
            ts = requiredSpeed / predictedSpeed
            sync = 1.0
        else:
            ts = 1.0
            sync = 0.0
        self.Timescale = Tensor.InterpolateDt(
            self.Timescale, ts, dt, TIMESCALE_SENSITIVITY
        )
        self.Timescale = Tensor.Clamp(self.Timescale, MIN_TIMESCALE, MAX_TIMESCALE)
        self.Synchronization = Tensor.InterpolateDt(
            self.Synchronization, sync, dt, SYNCHRONIZATION_SENSITIVITY
        )

        skeleton = self.Actor.Skeleton
        contacts = self.Sequence.Advance(
            skeleton, dt * self.Timescale, self.EulerIntegration
        )
        skeleton.RestoreBoneLengths()
        skeleton.RestoreBoneAlignments()
        if self.SolveIK:
            leftPole = Vector3.PositionFrom(
                Vector3.UnitZ(), skeleton.GetTransforms(Definitions.LeftKneeName)
            )
            rightPole = Vector3.PositionFrom(
                Vector3.UnitZ(), skeleton.GetTransforms(Definitions.RightKneeName)
            )
            self.LeftLegIK.Solve(
                contacts[0],
                contacts[1],
                self.SolverIterations,
                self.SolverAccuracy,
                leftPole,
            )
            self.RightLegIK.Solve(
                contacts[2],
                contacts[3],
                self.SolverIterations,
                self.SolverAccuracy,
                rightPole,
            )
        else:
            self.LeftLegIK.ResetTargets()
            self.RightLegIK.ResetTargets()

        self.Actor.SyncToScene()

    def Standalone(self):
        gui = AI4Animation.GUI
        color = AI4Animation.Color
        self.PanelItemWidth = 0.92
        self.PanelHeadColor = color.GetColor(0.09, 0.10, 0.11, 1.0)
        self.PanelRowColor = color.GetColor(0.16, 0.17, 0.18, 0.96)
        self.PanelHoverColor = color.GetColor(0.25, 0.27, 0.29, 0.96)
        self.PanelActiveColor = color.GetColor(0.20, 0.45, 0.68, 0.92)
        self.PanelFrameColor = color.GetColor(0.27, 0.29, 0.31, 1.0)
        self.ControlPanel = gui.Canvas(
            pos=(0.82, 0.065),
            size=(0.17, 0.63),
            label="Locomotion / Biped",
            scale_height=False,
            layout="vertical",
            padding=(0.04, 0.01),
            spacing=0.004,
        )
        panel = self.ControlPanel
        panel.HeadColor = self.PanelHeadColor
        panel.BodyColor = color.GetColor(0.13, 0.14, 0.15, 0.94)
        panel.FrameColor = self.PanelFrameColor

        self.AddPanelSection("VISUALIZATION")
        self.DrawSimulationObject = self.AddPanelButton("Simulation Object", True)
        self.DrawRootControl = self.AddPanelButton("Root Control")
        self.DrawGuidanceControl = self.AddPanelButton("Guidance Control")
        self.DrawSequence = self.AddPanelButton("Sequence")

        self.AddPanelSection("SYNTHESIS")
        for member, label, minimum, maximum in (
            ("TrajectoryCorrection", "Trajectory Correction", 0.0, 1.0),
            ("ContactPower", "Contact Power", 0.1, 4.0),
            ("ConnectionPower", "Connection Power", 0.1, 4.0),
            ("EulerIntegration", "Euler Integration", 0.0, 1.0),
        ):
            self.AddPanelSlider(self, member, label, minimum, maximum)

        self.AddPanelSection("LIVE DIAGNOSTICS")
        panel.AddItem(
            gui.DrawItem(self.DrawDiagnostics, size=(self.PanelItemWidth, 0.19))
        )
        self.AddPanelSection("INPUT")
        panel.AddItem(
            gui.DrawItem(self.DrawInputHelp, size=(self.PanelItemWidth, 0.055))
        )
        columns = 3
        rows = (len(self.GuidanceNames) + columns - 1) // columns
        self.StylePanel = gui.Canvas(
            pos=(0.28, 0.065),
            size=(0.44, 0.043 + 0.027 * rows),
            label="Locomotion Styles",
            scale_height=False,
        )
        self.StylePanel.HeadColor = panel.HeadColor
        self.StylePanel.BodyColor = panel.BodyColor
        self.StylePanel.FrameColor = panel.FrameColor
        self.StyleButtons = []
        for index, name in enumerate(self.GuidanceNames):
            row, column = divmod(index, columns)
            style = gui.Button(
                pos=(0.02 + 0.323 * column, 0.038 + 0.027 * row),
                size=(0.314, 0.024),
                label=name,
                state=name == self.SelectedGuidance,
                toggle=False,
            )
            self.StyleButton(style)
            self.StyleButtons.append(self.StylePanel.AddItem(style))

    def DrawStylePanel(self):
        self.StylePanel.GUI()
        for index, button in enumerate(self.StyleButtons):
            if button.IsPressed():
                self.SetGuidance(index)
                break
        for index, button in enumerate(self.StyleButtons):
            button.Active = index == self.GuidanceStyleIndex

    def AddPanelSection(self, title):
        self.ControlPanel.AddItem(
            AI4Animation.GUI.Label(
                title,
                size=(self.PanelItemWidth, 0.022),
                font_size=0.011,
                color=AI4Animation.Color.GetColor(0.57, 0.68, 0.70),
                background=self.PanelHeadColor,
            )
        )

    def AddPanelSlider(self, owner, member, label, minimum, maximum):
        return self.ControlPanel.AddItem(
            AI4Animation.GUI.Slider(
                size=(self.PanelItemWidth, 0.024),
                label=label,
                value=getattr(owner, member),
                min=minimum,
                max=maximum,
            ).Bind(owner, member)
        )

    def AddPanelButton(self, label, state=False):
        button = AI4Animation.GUI.Button(
            size=(self.PanelItemWidth, 0.024), label=label, state=state
        )
        self.StyleButton(button)
        return self.ControlPanel.AddItem(button)

    def StyleButton(self, button):
        button.ColorDefault = self.PanelRowColor
        button.ColorHovered = self.PanelHoverColor
        button.ColorActive = self.PanelActiveColor
        button.BorderDefault = self.PanelFrameColor
        button.BorderHovered = AI4Animation.Color.LIGHTGRAY
        button.BorderActive = self.PanelActiveColor

    def Draw(self):
        if self.DrawSimulationObject.Active:
            self.SimulationObject.Draw()

        if self.DrawRootControl.Active:
            self.RootControl.Draw()
        if self.DrawGuidanceControl.Active:
            self.GuidanceControl.DrawLegacy(self.Actor.Skeleton)
        if self.DrawSequence.Active and self.Sequence is not None:
            self.Sequence.Draw(self.Actor.Skeleton)

    def DrawMeter(self, rectangle, row, label, value, text, fillColor=None):
        y = rectangle.y + row * 0.027
        draw = AI4Animation.Draw
        color = AI4Animation.Color
        draw.Text(label, rectangle.x, y, 0.012, color.LIGHTGRAY)
        draw.Text(text, rectangle.x + rectangle.width, y, 0.012, color.WHITE, pivot=1.0)
        AI4Animation.GUI.HorizontalBar(
            rectangle.x,
            y + 0.015,
            rectangle.width,
            0.007,
            max(0.0, min(1.0, value)),
            backgroundColor=self.PanelRowColor,
            pivotColor=self.PanelActiveColor if fillColor is None else fillColor,
        )

    def DrawTimeline(self, rectangle, row, label, sequence, color):
        if sequence is None:
            self.DrawMeter(rectangle, row, label, 0.0, "Waiting", color)
            return
        start = float(sequence.Timestamps[0])
        end = float(sequence.Timestamps[-1])
        self.DrawMeter(
            rectangle,
            row,
            label,
            -start / (end - start),
            f"{max(0.0, end):.2f}s",
            color,
        )

    def DrawDiagnostics(self, rectangle):
        color = AI4Animation.Color
        timescale = float(self.Timescale)
        synchronization = float(self.Synchronization)
        self.DrawMeter(
            rectangle,
            0,
            "Timescale",
            (timescale - MIN_TIMESCALE) / (MAX_TIMESCALE - MIN_TIMESCALE),
            f"{timescale:.2f}x",
        )
        self.DrawMeter(
            rectangle, 1, "Synchronization", synchronization, f"{synchronization:.0%}"
        )
        sequence = self.Sequence
        previous = None if sequence is None else sequence.Previous
        self.DrawTimeline(rectangle, 2, "Previous Sequence", previous, color.RED)
        self.DrawTimeline(rectangle, 3, "Sequence", sequence, color.GREEN)
        if sequence is None:
            return
        blend = float(sequence.GetBlend())
        self.DrawMeter(rectangle, 4, "Blend Ratio", blend, f"{blend:.0%}")
        y = rectangle.y + 0.135
        AI4Animation.Draw.Text("Foot Contacts", rectangle.x, y, 0.012, color.LIGHTGRAY)
        AI4Animation.GUI.BarPlot(
            rectangle.x,
            y + 0.016,
            rectangle.width,
            0.036,
            Tensor.SwapAxes(sequence.Contacts, 0, 1),
            backgroundColor=self.PanelRowColor,
            frameColor=self.PanelFrameColor,
            colors=self.PanelActiveColor,
        )

    def DrawInputHelp(self, rectangle):
        if AI4Animation.Standalone.IO.GamepadAvailable():
            lines = (
                "Left stick: Move   |   Click: Sprint",
                "Right stick: Face",
                "L1 / R1: Change style",
            )
        else:
            lines = (
                "WASD: Move   |   Shift: Sprint",
                "Right mouse drag: Face",
                "Q / E: Change style",
            )
        for i, line in enumerate(lines):
            AI4Animation.Draw.Text(
                line,
                rectangle.x,
                rectangle.y + i * 0.017,
                0.012,
                AI4Animation.Color.LIGHTGRAY,
            )

    def GUI(self):
        self.ControlPanel.GUI()
        self.DrawStylePanel()


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    AI4Animation(Program())
