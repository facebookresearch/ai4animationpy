# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Core application class managing the update loop, rendering, and module loading."""

import argparse
import os
import sys
import time
from enum import Enum

from ai4animation import Time, Utility
from ai4animation.Profiler import Profiler


class AI4Animation:
    global Program
    global RunMode
    global Profiler

    global Standalone
    global Scene
    global Draw
    global GUI
    global Color

    class Mode(Enum):
        STANDALONE = 1
        HEADLESS = 2
        MANUAL = 3

    def IsStandalone():
        return AI4Animation.RunMode == AI4Animation.Mode.STANDALONE

    def IsHeadless():
        return AI4Animation.RunMode == AI4Animation.Mode.HEADLESS

    def IsManual():
        return AI4Animation.RunMode == AI4Animation.Mode.MANUAL

    def __init__(self, program, mode=None, profiler=None):  # noqa: C901
        hasDisplay = AI4Animation.HasDisplay()
        if hasDisplay:
            defaultMode = self.Mode.STANDALONE
        else:
            defaultMode = self.Mode.HEADLESS

        if mode is None:
            if ApplicationArgumentParser.ModeRequested is not None:
                mode = self.Mode[ApplicationArgumentParser.ModeRequested]
            else:
                mode = defaultMode

        if mode == self.Mode.STANDALONE and not hasDisplay:
            raise RuntimeError(
                "Standalone mode requires a display. Use --headless or --manual instead."
            )

        AI4Animation.Program = program
        AI4Animation.RunMode = mode
        if profiler is None:
            profiler = ApplicationArgumentParser.ProfileRequested
        AI4Animation.Profiler = Profiler() if profiler else None

        from ai4animation.Scene import Scene

        AI4Animation.Standalone = None
        AI4Animation.Scene = Scene()
        AI4Animation.Draw = None
        AI4Animation.GUI = None
        AI4Animation.Color = None
        AI4Animation.Font = None

        # Load Standalone
        if AI4Animation.RunMode == self.Mode.STANDALONE:
            Utility.LoadModule(
                os.path.dirname(__file__) + "/Standalone/Standalone.py"
            ).Standalone()

        # Initialize Program
        if hasattr(AI4Animation.Program, "Start"):
            AI4Animation.Program.Start()
        if AI4Animation.RunMode == self.Mode.STANDALONE:
            if hasattr(AI4Animation.Program, "Standalone"):
                AI4Animation.Program.Standalone()

        # Run Update Loop
        if AI4Animation.RunMode == self.Mode.STANDALONE:
            AI4Animation.Standalone.Run()
        if AI4Animation.RunMode == self.Mode.HEADLESS:
            then = time.time()
            while True:
                now = time.time()
                dt = now - then
                then = now
                if dt > 0.0:
                    AI4Animation.Update(dt)
        if AI4Animation.RunMode == self.Mode.MANUAL:
            pass

    @staticmethod
    def Update(deltaTime):
        Time.DeltaTime = deltaTime * Time.Timescale
        Time.TotalTime += Time.DeltaTime
        if AI4Animation.Standalone is not None:
            AI4Animation.Standalone.Update()
        else:
            AI4Animation.__UPDATE__()

    @staticmethod
    def __UPDATE__():
        if hasattr(AI4Animation.Program, "Update"):
            AI4Animation.Program.Update()
        AI4Animation.Scene.Update()

        if AI4Animation.Profiler:
            AI4Animation.Profiler.Check()

    @staticmethod
    def __DRAW__():
        if AI4Animation.Standalone is not None:
            AI4Animation.Draw.SetDepthRendering(False)
            AI4Animation.Scene.Draw()
            if hasattr(AI4Animation.Program, "Draw"):
                AI4Animation.Program.Draw()
            AI4Animation.Draw.SetDepthRendering(True)

    @staticmethod
    def __GUI__():
        if AI4Animation.Standalone is not None:
            if hasattr(AI4Animation.Program, "GUI"):
                AI4Animation.Program.GUI()
            AI4Animation.Scene.GUI()

    def HasDisplay() -> bool:
        if sys.platform.startswith("win"):
            # Windows: use ctypes to query monitor count
            import ctypes

            user32 = ctypes.windll.user32
            # SM_CMONITORS = 80
            return user32.GetSystemMetrics(80) > 0

        if sys.platform == "darwin":
            try:
                import ctypes

                graphics = ctypes.CDLL(
                    "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
                )
                graphics.CGGetActiveDisplayList.argtypes = [
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                graphics.CGGetActiveDisplayList.restype = ctypes.c_int32
                max_displays = 16
                active = (ctypes.c_uint32 * max_displays)()
                count = ctypes.c_uint32(0)
                graphics.CGGetActiveDisplayList(
                    max_displays, active, ctypes.byref(count)
                )
                return count.value > 0
            except OSError:
                return True

        # Linux / *nix: rely on environment variables set by the display server
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class ApplicationArgumentParser(argparse.ArgumentParser):
    """Argument parser with AI4Animation's shared runtime flags."""

    ProfileRequested = False
    ModeRequested = None
    ModeFlags = ("standalone", "headless", "manual")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if "--profile" not in self._option_string_actions:
            self.add_argument(
                "--profile",
                action="store_true",
                dest="_ai4animation_profile",
                default=argparse.SUPPRESS,
                help="Enable periodic AI4Animation cProfile statistics",
            )
        if any(
            f"--{mode}" not in self._option_string_actions for mode in self.ModeFlags
        ):
            modes = self.add_mutually_exclusive_group()
            for mode in self.ModeFlags:
                if f"--{mode}" not in self._option_string_actions:
                    modes.add_argument(
                        f"--{mode}",
                        action="store_true",
                        dest=f"_ai4animation_{mode}",
                        default=argparse.SUPPRESS,
                        help=f"Run AI4Animation in {mode} mode",
                    )

    def parse_known_args(self, args=None, namespace=None):
        parsed, remaining = super().parse_known_args(args, namespace)
        requested_modes = [
            mode.upper()
            for mode in self.ModeFlags
            if getattr(parsed, f"_ai4animation_{mode}", False)
        ]
        if len(requested_modes) > 1:
            self.error(
                "Only one of --standalone, --headless, or --manual may be specified"
            )
        ApplicationArgumentParser.ModeRequested = (
            requested_modes[0] if requested_modes else None
        )
        # Suppressed defaults preserve a parent parser's flags across subcommands.
        ApplicationArgumentParser.ProfileRequested = getattr(
            parsed, "_ai4animation_profile", False
        )
        return parsed, remaining


AI4Animation.ArgumentParser = ApplicationArgumentParser
