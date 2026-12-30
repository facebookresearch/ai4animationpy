# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import numpy as np
import raylib as rl
import Room
from ai4animation import (
    AI4Animation,
    Navigation,
    Rotation,
    Tensor,
    Time,
    Transform,
    Vector3,
)
from MotionController import MotionController

NAVIGATION_CLEARANCE = 0.48
WAYPOINT_TOLERANCE = 0.15
ARRIVAL_RADIUS = 0.18
MIN_DESTINATION_DISTANCE = 2.0
DESTINATION_ATTEMPTS = 24
MAX_WALK_SPEED = 3.0
WALK_SPEED = 1.0


class AuthoringProgram:
    def __init__(self, prediction_fps=10):
        self.PredictionFPS = prediction_fps

    def Start(self):
        self.MotionController = MotionController()
        self.SetGuidance(0)

        self.GoalPoint = AI4Animation.Scene.AddEntity(
            "Goal", position=Vector3.Create(3.6, 0.0, 3.1)
        )
        self.Random = np.random.default_rng()
        self.GoalDragOffset = None
        self.Path = None
        self.RouteBounds = ()
        self.PathSegment = 0
        self.TargetPosition = None
        self.ResolvedTarget = None
        # Leave room for straight chords between consecutive trajectory samples.
        self.RoutePadding = (
            NAVIGATION_CLEARANCE
            + MAX_WALK_SPEED * self.MotionController.ControlSeries.DeltaTime
            + 0.01
        )

        actor = self.MotionController.Actor
        root = Transform.TR(Vector3.Create(-3.6, 0.0, -3.2), actor.Entity.GetRotation())
        actor.Skeleton.SetRoot(root, FK=True)
        actor.SyncToScene()

    def SetGuidance(self, index):
        self.GuidanceStyleIndex = index % len(self.MotionController.GuidanceNames)
        self.SelectedGuidanceName = self.MotionController.GuidanceNames[
            self.GuidanceStyleIndex
        ]
        self.GuidancePose = self.MotionController.GuidanceTemplates[
            self.SelectedGuidanceName
        ].Positions.copy()

    def PlanRoute(self, position):
        target = self.GoalPoint.GetPosition()
        path = Navigation.FindGroundPath(
            position, target, AI4Animation.Scene, self.RoutePadding
        )
        self.SetRoute(position, target, path)

    def SetRoute(self, position, target, path):
        self.TargetPosition = target.copy()
        self.RouteBounds = Navigation.CollectGroundBounds(
            position, AI4Animation.Scene, NAVIGATION_CLEARANCE
        )
        self.Path = path
        self.PathSegment = 0
        self.ResolvedTarget = None if path is None else path.Points[-1]

    def WaypointLimits(self):
        inset = Room.WALL_THICKNESS / 2.0 + self.RoutePadding
        return np.array((Room.HALF_WIDTH - inset, Room.HALF_DEPTH - inset))

    def SampleDestination(self, position):
        limits = self.WaypointLimits()
        scene = AI4Animation.Scene
        bounds = Navigation.CollectGroundBounds(position, scene, self.RoutePadding)
        for _ in range(DESTINATION_ATTEMPTS):
            x, z = self.Random.uniform(-limits, limits)
            target = Vector3.Create(x, 0.0, z)
            if np.linalg.norm(target - position) < MIN_DESTINATION_DISTANCE:
                continue
            horizontal = target[[0, 2]]
            if Navigation.SegmentBlocked(horizontal, horizontal, bounds):
                continue
            path = Navigation.FindGroundPath(position, target, scene, self.RoutePadding)
            if path is None or not np.allclose(path.Points[-1], target, atol=1e-4):
                continue
            self.GoalPoint.SetPosition(target)
            self.SetRoute(position, target, path)
            return

    def RemainingPath(self, position):
        if self.Path is None or self.Path.Length <= ARRIVAL_RADIUS:
            return Navigation.Path([position])
        points = self.Path.Points
        horizontal = position[[0, 2]]
        while self.PathSegment < len(points) - 2:
            start = points[self.PathSegment, [0, 2]]
            end = points[self.PathSegment + 1, [0, 2]]
            direction = end - start
            reached = np.linalg.norm(horizontal - end) <= WAYPOINT_TOLERANCE
            passed = np.dot(horizontal - start, direction) >= np.dot(
                direction, direction
            )
            if not reached and not passed:
                break
            self.PathSegment += 1
        return Navigation.Path([position, *points[self.PathSegment + 1 :]])

    def NavigationTrajectory(self, root, position, speed):
        series = self.MotionController.ControlSeries
        trajectory = self.RemainingPath(position).CreateTrajectory(
            root, series, speed, arrival_radius=ARRIVAL_RADIUS
        )
        # A predicted root can drift off the cached polyline. Replan if
        # reconnecting from that pose would cut through an obstacle margin.
        horizontal = position[[0, 2]]
        if Navigation.SegmentBlocked(horizontal, horizontal, self.RouteBounds):
            return trajectory
        samples = trajectory.Transforms[:, [0, 2], 3]
        if any(
            Navigation.SegmentBlocked(first, second, self.RouteBounds)
            for first, second in zip(samples[:-1], samples[1:])
        ):
            self.PlanRoute(position)
            path = self.Path if self.Path is not None else Navigation.Path([position])
            trajectory = path.CreateTrajectory(
                root, series, speed, arrival_radius=ARRIVAL_RADIUS
            )
        return trajectory

    def Update(self):
        controller = self.MotionController
        root = controller.Actor.Skeleton.Root.copy()
        position = Transform.GetPosition(root).copy()
        position[1] = 0.0
        Transform.SetPosition(root, position)

        if not np.array_equal(self.GoalPoint.GetPosition(), self.TargetPosition):
            self.PlanRoute(position)
        if (
            self.GoalDragOffset is None
            and self.ResolvedTarget is not None
            and np.linalg.norm(position - self.ResolvedTarget) <= ARRIVAL_RADIUS
        ):
            self.SampleDestination(position)

        trajectory = self.NavigationTrajectory(
            root, position, self.WalkSpeed.GetValue()
        )
        controller.Update(
            trajectory, self.GuidancePose, Time.DeltaTime, self.PredictionFPS
        )

    def Standalone(self):
        self.Colliders = Room.Create()
        camera = AI4Animation.Standalone.Camera
        camera.SetTarget(self.MotionController.Actor.Entity)
        camera.Mode = 0
        viewPosition = Vector3.Create(0.0, 13.5, 10.0)
        back = Vector3.Normalize(viewPosition)
        up = Vector3.Cross(back, Vector3.Create(1.0, 0.0, 0.0))
        camera.Entity.SetTransform(Transform.TR(viewPosition, Rotation.Look(back, up)))
        gui = AI4Animation.GUI
        color = AI4Animation.Color.GetColor
        self.Panel = gui.Canvas(
            pos=(0.82, 0.065),
            size=(0.17, 0.65),
            label="Authoring",
            scale_height=False,
            layout="vertical",
            padding=(0.04, 0.01),
            spacing=0.002,
        )
        self.Panel.HeadColor = color(0.09, 0.10, 0.11)
        self.Panel.BodyColor = color(0.13, 0.14, 0.15, 0.94)
        self.Panel.FrameColor = color(0.27, 0.29, 0.31)
        self.PanelRowColor = color(0.16, 0.17, 0.18, 0.96)
        self.PanelHoverColor = color(0.25, 0.27, 0.29, 0.96)
        self.PanelAccentColor = color(0.20, 0.45, 0.68, 0.92)

        def section(title):
            self.Panel.AddItem(
                gui.Label(
                    title,
                    size=(0.92, 0.022),
                    font_size=0.011,
                    color=color(0.57, 0.68, 0.70),
                    background=self.Panel.HeadColor,
                )
            )

        def button(label, state=False):
            item = gui.Button(size=(0.92, 0.022), label=label, state=state)
            self.StyleButton(item)
            return self.Panel.AddItem(item)

        def slider(label, value, minimum, maximum):
            return self.Panel.AddItem(
                gui.Slider(
                    size=(0.92, 0.022),
                    value=value,
                    min=minimum,
                    max=maximum,
                    label=label,
                )
            )

        section("VISUALIZATION")
        self.DrawSimulationObject = button("Simulation Object", True)
        self.DrawGeometry = button("Navigation Bounds")
        self.DrawPath = button("Draw Path", True)
        self.DrawRootControl = button("Root Control")
        self.DrawGuidanceControl = button("Guidance Control")
        self.DrawSequences = button("Sequences")

        section("SYNTHESIS")
        self.WalkSpeed = slider("Walk Speed", WALK_SPEED, 0.1, MAX_WALK_SPEED)
        controller = self.MotionController
        for member, label, minimum, maximum in (
            ("TrajectoryCorrection", "Trajectory Correction", 0.0, 1.0),
            ("ContactPower", "Contact Power", 0.1, 4.0),
            ("ConnectionPower", "Connection Power", 0.1, 4.0),
            ("EulerIntegration", "Euler Integration", 0.0, 1.0),
        ):
            slider(label, getattr(controller, member), minimum, maximum).Bind(
                controller, member
            )
        self.SolveIK = button("Solve IK", controller.SolveIK)

        section("LIVE DIAGNOSTICS")
        self.Panel.AddItem(gui.DrawItem(self.DrawDiagnostics, size=(0.92, 0.19)))

        section("INPUT")
        self.Panel.AddItem(
            gui.Label(
                self.GetPathHelp,
                size=(0.92, 0.018),
                color=AI4Animation.Color.LIGHTGRAY,
            )
        )
        columns = 3
        rows = (len(controller.GuidanceNames) + columns - 1) // columns
        self.StylePanel = gui.Canvas(
            pos=(0.28, 0.065),
            size=(0.44, 0.043 + 0.027 * rows),
            label="Locomotion Styles",
            scale_height=False,
        )
        self.StylePanel.HeadColor = self.Panel.HeadColor
        self.StylePanel.BodyColor = self.Panel.BodyColor
        self.StylePanel.FrameColor = self.Panel.FrameColor
        self.StyleButtons = []
        for index, name in enumerate(controller.GuidanceNames):
            row, column = divmod(index, columns)
            style = gui.Button(
                pos=(0.02 + 0.323 * column, 0.038 + 0.027 * row),
                size=(0.314, 0.024),
                label=name,
                state=name == self.SelectedGuidanceName,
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

    def StyleButton(self, button):
        button.ColorDefault = self.PanelRowColor
        button.ColorHovered = self.PanelHoverColor
        button.ColorActive = self.PanelAccentColor
        button.BorderDefault = self.Panel.FrameColor
        button.BorderHovered = AI4Animation.Color.LIGHTGRAY
        button.BorderActive = self.PanelAccentColor

    def GetPathHelp(self):
        if self.Path is None:
            return "No route. Move Goal."
        if np.linalg.norm(self.ResolvedTarget - self.TargetPosition) > ARRIVAL_RADIUS:
            return "Goal blocked; using safe point."
        return "Click floor or drag Goal."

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
            pivotColor=self.PanelAccentColor if fillColor is None else fillColor,
        )

    def DrawTimeline(self, rectangle, row, label, sequence, color):
        if sequence is None:
            self.DrawMeter(rectangle, row, label, 0.0, "Waiting", color)
            return
        start = float(sequence.Timestamps[0])
        end = float(sequence.Timestamps[-1])
        progress = -start / (end - start) if end > start else 0.0
        self.DrawMeter(rectangle, row, label, progress, f"{max(0.0, end):.2f}s", color)

    def DrawDiagnostics(self, rectangle):
        controller = self.MotionController
        color = AI4Animation.Color
        timescale = Tensor.Create(controller.Timescale).item()
        synchronization = Tensor.Create(controller.Synchronization).item()
        self.DrawMeter(
            rectangle,
            0,
            "Timescale",
            (timescale - 1.0) / (controller.MaxTimescale - 1.0),
            f"{timescale:.2f}x",
        )
        self.DrawMeter(
            rectangle, 1, "Synchronization", synchronization, f"{synchronization:.0%}"
        )
        sequence = controller.Sequence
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
            frameColor=self.Panel.FrameColor,
            colors=self.PanelAccentColor,
        )

    def Draw(self):
        if self.DrawSimulationObject.Active:
            self.MotionController.SimulationObject.Draw()

        if self.DrawRootControl.Active:
            self.MotionController.RootControl.Draw()
        if self.DrawGuidanceControl.Active:
            self.MotionController.GuidanceControl.DrawLegacy(
                self.MotionController.Actor.Skeleton
            )
        sequence = self.MotionController.Sequence
        if self.DrawSequences.Active and sequence is not None:
            skeleton = self.MotionController.Actor.Skeleton
            if sequence.Previous is not None:
                sequence.Previous.Draw(skeleton, AI4Animation.Color.RED)
            sequence.Draw(skeleton, AI4Animation.Color.GREEN)

        if self.DrawGeometry.Active:
            for collider in self.Colliders:
                collider.DrawGeometry()
        if self.DrawPath.Active and self.Path is not None:
            self.DrawNavigationPath()

    def DrawNavigationPath(self):
        lift = Vector3.Create(0.0, 0.045, 0.0)
        points = self.Path.Points + lift
        draw = AI4Animation.Draw
        color = AI4Animation.Color
        if self.Path.Length > 0.0:
            draw.Cylinder(
                points[:-1],
                points[1:],
                startSize=0.025,
                endSize=0.025,
                resolution=6,
                color=color.MAGENTA,
            )
        draw.WireCircle(
            points[-1], size=0.16, axis=(1, 0, 0), angle=90.0, color=color.MAGENTA
        )

    def GUI(self):
        self.Panel.GUI()
        self.DrawStylePanel()
        self.MotionController.SolveIK = self.SolveIK.Active

        self.DrawGoal()

    def IsInsideRoom(self, position):
        halfWall = Room.WALL_THICKNESS / 2.0
        return (
            abs(position[0]) <= Room.HALF_WIDTH - halfWall
            and abs(position[2]) <= Room.HALF_DEPTH - halfWall
        )

    def PlaceGoal(self, position):
        limits = self.WaypointLimits()
        x, z = np.clip(position[[0, 2]], -limits, limits)
        goal = Vector3.Create(x, 0.0, z)
        self.GoalPoint.SetPosition(goal)
        return goal

    def IsGoalInputBlocked(self, mouse):
        if AI4Animation.GUI.IsMouseBlocked():
            return True
        # The built-in panels draw after the demo, so their bounds aren't
        # registered with the mouse blockers yet.
        standalone = AI4Animation.Standalone
        toolbar = standalone.ToolbarPanel
        hierarchy = standalone.SceneHierarchyPanel
        canvases = [toolbar.Canvas, hierarchy.Canvas]
        if hierarchy.SelectedEntity is not None:
            canvases.append(standalone.InspectorPanel.Canvas)
        if toolbar.DebugPanel.Button.Active:
            canvases.append(toolbar.DebugPanel.Canvas)
        return any(
            rl.CheckCollisionPointRec(mouse, canvas.Rectangle.Screen().Tuple())
            for canvas in canvases
        )

    def DrawGoal(self):
        standalone = AI4Animation.Standalone
        camera = standalone.Camera.Camera
        color = AI4Animation.Color
        tint = color.GetColor(1.0, 0.66, 0.24)
        radius = max(12.0, 0.02 * standalone.ScreenHeight())
        position = self.GoalPoint.GetPosition()
        center = rl.GetWorldToScreen(Vector3.ToRayLib(position), camera)
        mouse = rl.GetMousePosition()
        blocked = self.IsGoalInputBlocked(mouse)
        hovered = (
            not blocked
            and np.hypot(mouse.x - center.x, mouse.y - center.y) <= radius + 4.0
        )
        if not rl.IsMouseButtonDown(rl.MOUSE_BUTTON_LEFT):
            self.GoalDragOffset = None
        pressed = not blocked and rl.IsMouseButtonPressed(rl.MOUSE_BUTTON_LEFT)
        if not blocked and (self.GoalDragOffset is not None or pressed):
            ground = standalone.IO.GetMousePositionInWorld(camera)
            if ground is not None:
                if pressed and hovered:
                    self.GoalDragOffset = position - ground
                if self.GoalDragOffset is not None:
                    position = self.PlaceGoal(ground + self.GoalDragOffset)
                elif self.IsInsideRoom(ground):
                    position = self.PlaceGoal(ground)
                center = rl.GetWorldToScreen(Vector3.ToRayLib(position), camera)

        x, y = int(center.x), int(center.y)
        highlighted = hovered or self.GoalDragOffset is not None
        rl.DrawCircle(x, y, radius + 3.0, color.GetColor(0.08, 0.10, 0.11, 0.93))
        rl.DrawCircle(x, y, radius, color.WHITE if highlighted else tint)
        rl.DrawCircle(x, y, radius * 0.57, tint if highlighted else color.BLACK)
        AI4Animation.Draw.Badge(
            "GOAL",
            position + Vector3.Create(0.0, 0.68, 0.0),
            size=0.02,
            accent=tint,
        )


if __name__ == "__main__":
    AI4Animation.ArgumentParser().parse_args()
    AI4Animation(
        AuthoringProgram(prediction_fps=10),
    )
