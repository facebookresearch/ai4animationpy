# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

# This demo is a rework of the MANN Siggraph 2018 paper "Mode adaptive Neural Networks for Quadruped Motion Control" by Starke et al.
# The codebook matching model is trained on the same data as in the paper.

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
    PID,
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
ASSETS_PATH = SCRIPT_DIR.parent.parent / "_ASSETS_" / "Quadruped"

Definitions = Utility.LoadModule(str(ASSETS_PATH / "Definitions.py"), "Definitions")

MIN_TIMESCALE = 1.0
MAX_TIMESCALE = 1.5
SYNCHRONIZATION_SENSITIVITY = 5
TIMESCALE_SENSITIVITY = 5

SEQUENCE_WINDOW = 0.5
SEQUENCE_LENGTH = 16
SEQUENCE_FPS = 30
PREDICTION_FPS = 10
INPUT_DEADZONE = 0.25
ACTION_TRIGGER_SPEED_MAX = 0.5

LOCOMOTION_MODES = {
    "walk": 0.7,
    "pace": 1.2,
    "trot": 2.0,
    "canter": 4.0,
}

CHARACTER_MODEL = "Wolf.glb"


class Program:
    def __init__(self):
        self.PIDHistoryLength = 48

    def CreateActor(self):
        return AI4Animation.Scene.AddEntity("Actor_Wolf").AddComponent(
            Actor(
                str(ASSETS_PATH / CHARACTER_MODEL),
                Definitions.FULL_BODY_NAMES,
            )
        )

    def ConfigureActorBindings(self):
        missing = [
            name
            for name in self.ContactBones
            if name not in self.Actor.Skeleton.Hierarchy.NameToIndex
        ]
        if missing:
            raise ValueError(f"Actor is missing configured contact bones: {missing}")
        self.ContactIndices = self.Actor.Skeleton.Hierarchy.GetBoneIndices(
            self.ContactBones
        )

        skeleton = self.Actor.Skeleton
        self.LeftHandIK = LegIK(
            skeleton,
            Definitions.LeftArmName,
            Definitions.LeftHandName,
            Definitions.LeftHandSiteName,
        )
        self.RightHandIK = LegIK(
            skeleton,
            Definitions.RightArmName,
            Definitions.RightHandName,
            Definitions.RightHandSiteName,
        )
        self.LeftFootIK = LegIK(
            skeleton,
            Definitions.LeftHipName,
            Definitions.LeftFootName,
            Definitions.LeftFootSiteName,
        )
        self.RightFootIK = LegIK(
            skeleton,
            Definitions.RightHipName,
            Definitions.RightFootName,
            Definitions.RightFootSiteName,
        )

    def Start(self):
        self.Actor = self.CreateActor()
        AI4Animation.Standalone.Camera.SetTarget(self.Actor.Entity)

        self.Model = NeuralNetwork.LoadModel(SCRIPT_DIR / "Network.pt", trusted=True)
        self.PostProcessor = NeuralNetwork.LoadModel(
            SCRIPT_DIR / "Postprocessor.pt", trusted=True
        )

        self.SolverIterations = 1
        self.SolverAccuracy = 1e-3

        self.NetworkIterations = 1

        self.Timescale = 1.0
        self.Synchronization = 1.0

        self.TrajectoryCorrection = 0.25
        self.ContactPower = 1.0
        self.ConnectionPower = 4.0
        self.EulerIntegration = 0.5

        self.PID = PID(kp=2.0, ki=0.1, kd=0.0)
        self.PIDSpeedHistory = np.zeros((3, self.PIDHistoryLength), dtype=np.float32)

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

        self.CurrentGuidanceState = "Sit"
        self.GuidanceControl.Positions = self.GuidanceTemplates[
            self.CurrentGuidanceState
        ].Positions.copy()

        self.RotationIntegral = 0.0
        self.Sequence = None

        self.ContactBones = [
            Definitions.LeftHandSiteName,
            Definitions.RightHandSiteName,
            Definitions.LeftFootSiteName,
            Definitions.RightFootSiteName,
        ]
        self.ConfigureActorBindings()

        AI4Animation.Standalone.IO.LogErrorIfGamepadNotAvailable()

    def CameraRelativeInput(self, x, y):
        forward = (
            self.Actor.Skeleton.GetRootPosition()
            - AI4Animation.Standalone.Camera.Entity.GetPosition()
        )
        forward[1] = 0.0
        if Vector3.Length(forward) == 0.0:
            forward = self.Actor.Skeleton.GetRootDirection()
        forward = Vector3.Normalize(forward)

        right = Vector3.Cross(forward, Vector3.Y)
        right[1] = 0.0
        right = Vector3.Normalize(right)

        return x * right + y * forward

    def _apply_deadzone(self, value, threshold):
        return Vector3.Zero() if Vector3.Length(value) < threshold else value

    def _select_locomotion_mode_keyboard(self):
        if rl.IsKeyDown(rl.KEY_LEFT_ALT) or rl.IsKeyDown(rl.KEY_RIGHT_ALT):
            return "walk"
        if rl.IsKeyDown(rl.KEY_LEFT_CONTROL) or rl.IsKeyDown(rl.KEY_RIGHT_CONTROL):
            return "trot"
        if rl.IsKeyDown(rl.KEY_LEFT_SHIFT) or rl.IsKeyDown(rl.KEY_RIGHT_SHIFT):
            return "canter"
        return "pace"

    def GetCurrentSpeed(self):
        if self.Sequence is None:
            return 0.0
        return float((self.Sequence.GetLength() / SEQUENCE_WINDOW).item())

    def _UpdatePIDSpeedHistory(self, current_speed, target_speed, pid_speed):
        self.PIDSpeedHistory = np.roll(self.PIDSpeedHistory, -1, axis=1)
        self.PIDSpeedHistory[0, -1] = float(current_speed)
        self.PIDSpeedHistory[1, -1] = float(target_speed)
        self.PIDSpeedHistory[2, -1] = float(pid_speed)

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
        # Read movement + action inputs and compute desired speed.
        current_speed = self.GetCurrentSpeed()

        if AI4Animation.Standalone.IO.GamepadAvailable():
            move_axes = AI4Animation.Standalone.IO.GetLeftStick()
            move_axes_magnitude = np.clip(np.linalg.norm(move_axes), 0.0, 1.0)

            if move_axes_magnitude > INPUT_DEADZONE:
                gait_max_speed = (
                    LOCOMOTION_MODES["canter"]
                    if AI4Animation.Standalone.IO.IsLeftStickPressed()
                    else LOCOMOTION_MODES["trot"]
                )
                desired_speed = move_axes_magnitude * gait_max_speed
            else:
                desired_speed = 0.0

            sit_requested = AI4Animation.Standalone.IO.IsR1Down()
            stand_requested = AI4Animation.Standalone.IO.IsL1Down()
            lie_requested = AI4Animation.Standalone.IO.IsL2Down()
        else:
            keyboard_move = AI4Animation.Standalone.IO.GetWASDQE()

            move_axes = Vector3.Create(keyboard_move[0], 0, keyboard_move[2])
            if keyboard_move[1] != 0:
                self.RotationIntegral += 120.0 * keyboard_move[1] * Time.DeltaTime
                move_axes = Vector3.DirectionFrom(
                    move_axes, Rotation.Euler(0, self.RotationIntegral, 0)
                )
            else:
                self.RotationIntegral = 0.0
            move_axes = [move_axes[0], move_axes[2]]

            if Vector3.Length(keyboard_move) > INPUT_DEADZONE:
                desired_speed = LOCOMOTION_MODES[
                    self._select_locomotion_mode_keyboard()
                ]
            else:
                desired_speed = 0.0

            sit_requested = rl.IsKeyDown(rl.KEY_R)
            stand_requested = rl.IsKeyDown(rl.KEY_T)
            lie_requested = rl.IsKeyDown(rl.KEY_V)

        can_trigger_action_pose = current_speed < ACTION_TRIGGER_SPEED_MAX
        sit_active = can_trigger_action_pose and sit_requested
        stand_active = can_trigger_action_pose and stand_requested
        lie_active = can_trigger_action_pose and lie_requested

        action_pose_active = sit_active or lie_active or stand_active
        target_speed = 0.0 if action_pose_active else desired_speed

        # Smooth target speed with PID and clamp to valid locomotion range
        speed = current_speed + self.PID(
            current_speed, Time.DeltaTime, setpoint=target_speed
        )
        # speed = Tensor.Clamp(speed, 0.0, LOCOMOTION_MODES["canter"])
        speed = max(speed, 0.0)

        # Build movement direction from camera-relative input
        move_vector = Vector3.ClampMagnitude(
            self._apply_deadzone(
                self.CameraRelativeInput(move_axes[0], move_axes[1]),
                INPUT_DEADZONE,
            ),
            1.0,
        )
        move_vector_length = Vector3.Length(move_vector)
        move_direction = (
            Vector3.Zero()
            if move_vector_length == 0.0
            else move_vector / move_vector_length
        )

        if action_pose_active:
            speed = 0.0
            velocity = Vector3.Zero()
            direction = self.Actor.Skeleton.GetRootDirection()
        else:
            velocity = speed * move_direction
            direction = velocity

        self._UpdatePIDSpeedHistory(current_speed, target_speed, speed)

        position = Vector3.Lerp(
            self.SimulationObject.GetPosition(0),
            self.Actor.Skeleton.GetRootPosition(),
            self.Synchronization,
        )

        # Simulation
        self.SimulationObject.Control(position, direction, velocity, Time.DeltaTime)

        speed = Vector3.Length(velocity)
        guidance_state = self._SelectGuidanceState(
            speed, sit_active, lie_active, stand_active
        )

        self.CurrentGuidanceState = guidance_state
        self.GuidanceControl.Positions = self.GuidanceTemplates[
            guidance_state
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

    def _SelectGuidanceState(self, speed, sit_active, lie_active, stand_active):
        if sit_active:
            return "Sit"
        if lie_active:
            return "Lie"
        if stand_active:
            return "Stand"
        if speed < 0.1:
            return "Sit" if self.Sequence is None else "Idle"
        if speed < LOCOMOTION_MODES["pace"]:
            return "Walk"
        if speed < LOCOMOTION_MODES["trot"]:
            return "Pace"
        if speed < LOCOMOTION_MODES["canter"]:
            return "Trot"
        return "Canter"

    def Predict(self):
        inputs = FeedTensor("X", self.Model.TorchModel.input_dim())

        root = self.Actor.Skeleton.Root

        transforms = Transform.TransformationTo(
            self.Actor.Skeleton.GetTransforms(), root
        )
        velocities = Vector3.DirectionTo(self.Actor.Skeleton.GetVelocities(), root)
        inputs.Feed(Transform.GetPosition(transforms))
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

        currentTransforms = self.Actor.Skeleton.GetTransforms(self.ContactIndices)
        currentVelocities = self.Actor.Skeleton.GetVelocities(self.ContactIndices)
        targetTransforms = self.Sequence.Motion.GetTransforms(self.ContactBones)[
            1:, :, :
        ]
        targetVelocities = self.Sequence.Motion.GetVelocities(self.ContactBones)[
            1:, :, :
        ]
        delta_distances = Vector3.Distance(
            Transform.GetPosition(currentTransforms),
            Transform.GetPosition(targetTransforms),
        )
        delta_angles = Rotation.Angle(
            Transform.GetRotation(currentTransforms),
            Transform.GetRotation(targetTransforms),
        )
        delta_velocities = Vector3.Distance(currentVelocities, targetVelocities)

        inputs.Feed(Transform.GetPosition(transforms))
        inputs.Feed(Transform.GetAxisZ(transforms))
        inputs.Feed(Transform.GetAxisY(transforms))
        inputs.Feed(velocities)
        inputs.Feed(delta_distances)
        inputs.Feed(delta_angles)
        inputs.Feed(delta_velocities)

        contacts = Tensor.ToNumPy(
            self.PostProcessor.Run(inputs.GetTensor()).reshape(
                SEQUENCE_LENGTH, len(self.ContactBones)
            )
        )
        self.Sequence.Contacts = Tensor.Pow(
            Tensor.Clamp(contacts, 0, 1), self.ContactPower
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

        self.LeftHandIK.Solve(
            contact=contacts[0],
            maxIterations=self.SolverIterations,
            maxAccuracy=self.SolverAccuracy,
        )
        self.RightHandIK.Solve(
            contact=contacts[1],
            maxIterations=self.SolverIterations,
            maxAccuracy=self.SolverAccuracy,
        )
        self.LeftFootIK.Solve(
            contact=contacts[2],
            maxIterations=self.SolverIterations,
            maxAccuracy=self.SolverAccuracy,
        )
        self.RightFootIK.Solve(
            contact=contacts[3],
            maxIterations=self.SolverIterations,
            maxAccuracy=self.SolverAccuracy,
        )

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
            size=(0.17, 0.91),
            label="Locomotion / Quadruped",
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
            gui.DrawItem(self.DrawDiagnostics, size=(self.PanelItemWidth, 0.24))
        )
        self.AddPanelSection("SPEED CONTROLLER")
        panel.AddItem(
            gui.DrawItem(self.DrawPIDHistory, size=(self.PanelItemWidth, 0.105))
        )
        for gain in ("Kp", "Ki", "Kd"):
            self.AddPanelSlider(self.PID, gain, gain, 0.0, 5.0)
        self.AddPanelSection("INPUT")
        panel.AddItem(
            gui.DrawItem(self.DrawInputHelp, size=(self.PanelItemWidth, 0.055))
        )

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
        speed = self.GetCurrentSpeed()
        self.DrawMeter(
            rectangle,
            0,
            "Speed",
            speed / LOCOMOTION_MODES["canter"],
            f"{speed:.2f} m/s",
        )
        AI4Animation.Draw.Text(
            f"Guidance: {self.CurrentGuidanceState}",
            rectangle.x,
            rectangle.y + 0.028,
            0.012,
            color.WHITE,
        )
        self.DrawMeter(
            rectangle,
            2,
            "Timescale",
            (timescale - MIN_TIMESCALE) / (MAX_TIMESCALE - MIN_TIMESCALE),
            f"{timescale:.2f}x",
        )
        self.DrawMeter(
            rectangle, 3, "Synchronization", synchronization, f"{synchronization:.0%}"
        )
        sequence = self.Sequence
        previous = None if sequence is None else sequence.Previous
        self.DrawTimeline(rectangle, 4, "Previous Sequence", previous, color.RED)
        self.DrawTimeline(rectangle, 5, "Sequence", sequence, color.GREEN)
        if sequence is None:
            return
        blend = float(sequence.GetBlend())
        self.DrawMeter(rectangle, 6, "Blend Ratio", blend, f"{blend:.0%}")
        y = rectangle.y + 0.189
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

    def DrawPIDHistory(self, rectangle):
        color = AI4Animation.Color
        AI4Animation.GUI.CurvePlot(
            rectangle.x,
            rectangle.y,
            rectangle.width,
            rectangle.height,
            self.PIDSpeedHistory,
            min=0.0,
            max=LOCOMOTION_MODES["canter"],
            colors=[color.RED, color.SKYBLUE, color.GREEN],
            curveLabels=["Current", "Target", "PID"],
            backgroundColor=self.PanelRowColor,
            frameColor=self.PanelFrameColor,
        )

    def DrawInputHelp(self, rectangle):
        if AI4Animation.Standalone.IO.GamepadAvailable():
            lines = (
                "Left stick: Move  |  Click: Canter",
                "L1: Stand   L2: Lie   R1: Sit",
            )
        else:
            lines = (
                "WASD: Move  |  Q / E: Turn",
                "Alt: Walk  |  Ctrl: Trot  |  Shift: Canter",
                "R: Sit   T: Stand   V: Lie",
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


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    AI4Animation(Program())
