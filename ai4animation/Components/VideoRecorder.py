# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from __future__ import annotations

import ctypes
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import pyray as pr
from ai4animation.AI4Animation import AI4Animation
from ai4animation.AssetManager import AssetManager
from ai4animation.Components.Component import Component

logger: logging.Logger = logging.getLogger(__name__)
RECORD_ICON_PATH = (
    Path(__file__).resolve().parents[1] / "Standalone" / "resources" / "record.png"
)


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Size(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("origin", _Point), ("size", _Size)]


def _RunFFmpeg(
    executable: str, arguments: list[str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [executable, "-hide_banner", *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _EncoderArguments(encoder: str) -> list[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", encoder, "-preset", "p1", "-cq", "23", "-b:v", "0"]
    if encoder == "h264_videotoolbox":
        return ["-c:v", encoder, "-b:v", "12M", "-allow_sw", "0"]
    return ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-threads", "2"]


def _SelectEncoder(executable: str) -> list[str] | None:
    hardware = "h264_videotoolbox" if sys.platform == "darwin" else "h264_nvenc"
    for encoder in (hardware, "libx264"):
        options = _EncoderArguments(encoder)
        probe = _RunFFmpeg(
            executable,
            [
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=1280x720:r=30",
                "-frames:v",
                "1",
                *options,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "null",
                "-",
            ],
        )
        if probe.returncode == 0:
            if encoder == "libx264":
                logger.warning(
                    "Hardware encoding unavailable; using two-thread ultrafast H.264"
                )
            return options
        logger.warning(
            "FFmpeg encoder %s unavailable: %s", encoder, probe.stderr[-1000:]
        )
    return None


def _ResolveBackend() -> tuple[str, list[str]]:
    device = {"win32": "gdigrab", "darwin": "avfoundation", "linux": "x11grab"}.get(
        sys.platform
    )
    if device is None:
        raise RuntimeError(f"Unsupported recording platform: {sys.platform}")
    override = os.environ.get("IMAGEIO_FFMPEG_EXE")
    candidates = [override] if override else [shutil.which("ffmpeg")]
    if not override:
        try:
            candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
        except RuntimeError as error:
            logger.debug("Bundled FFmpeg unavailable: %s", error)
    for executable in dict.fromkeys(candidate for candidate in candidates if candidate):
        devices = _RunFFmpeg(executable, ["-devices"])
        entries = [
            line.split() for line in (devices.stdout + devices.stderr).splitlines()
        ]
        if devices.returncode != 0 or not any(
            len(entry) > 1 and "D" in entry[0] and entry[1] == device
            for entry in entries
        ):
            continue
        options = _SelectEncoder(executable)
        if options is not None:
            return executable, options
    raise RuntimeError(
        f"No usable FFmpeg with {device} capture and H.264 encoding. "
        "Set IMAGEIO_FFMPEG_EXE to a compatible system FFmpeg executable."
    )


def _MacDisplays() -> list[tuple[float, float, float, float]]:
    graphics = ctypes.CDLL(
        "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
    )
    graphics.CGGetActiveDisplayList.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    graphics.CGGetActiveDisplayList.restype = ctypes.c_int32
    graphics.CGDisplayBounds.argtypes = [ctypes.c_uint32]
    graphics.CGDisplayBounds.restype = _Rect
    identifiers = (ctypes.c_uint32 * 32)()
    count = ctypes.c_uint32()
    if graphics.CGGetActiveDisplayList(32, identifiers, ctypes.byref(count)) != 0:
        raise RuntimeError("Cannot enumerate macOS displays")
    bounds = [
        graphics.CGDisplayBounds(identifier)
        for identifier in identifiers[: count.value]
    ]
    return [(b.origin.x, b.origin.y, b.size.width, b.size.height) for b in bounds]


def _MacCapture(
    executable: str, region: tuple[int, int, int, int], fps: float
) -> tuple[list[str], str]:
    x, y, width, height = region
    for _ordinal, (left, top, display_width, display_height) in enumerate(
        _MacDisplays()
    ):
        if (
            left <= x
            and top <= y
            and x + width <= left + display_width
            and y + height <= top + display_height
        ):
            break
    else:
        raise RuntimeError("The recording region must fit within one macOS display")
    listing = _RunFFmpeg(
        executable, ["-f", "avfoundation", "-list_devices", "true", "-i", ""]
    )
    screens = {
        int(screen): int(device)
        for device, screen in re.findall(
            r"\[(\d+)\]\s+Capture screen (\d+)\b", listing.stderr
        )
    }
    if _ordinal not in screens:
        raise RuntimeError("FFmpeg did not expose the selected macOS display")
    # CoreGraphics bounds are points; AVFoundation frames may be Retina pixels.
    crop = (
        f"crop={width}*iw/{display_width}:{height}*ih/{display_height}:"
        f"{x - left}*iw/{display_width}:{y - top}*ih/{display_height},scale={width}:{height}"
    )
    return [
        "-f",
        "avfoundation",
        "-framerate",
        str(fps),
        "-capture_cursor",
        "0",
        "-i",
        f"{screens[_ordinal]}:",
    ], crop


def _CaptureArguments(
    executable: str, region: tuple[int, int, int, int], fps: float
) -> tuple[list[str], str]:
    x, y, width, height = region
    if sys.platform == "darwin":
        return _MacCapture(executable, region, fps)
    capture = [
        "-framerate",
        str(fps),
        "-draw_mouse",
        "0",
        "-video_size",
        f"{width}x{height}",
    ]
    if sys.platform == "win32":
        return [
            "-f",
            "gdigrab",
            *capture,
            "-offset_x",
            str(x),
            "-offset_y",
            str(y),
            "-i",
            "desktop",
        ], ""
    if sys.platform == "linux":
        session = os.environ.get("XDG_SESSION_TYPE", "").lower()
        if session == "wayland" or (not session and os.environ.get("WAYLAND_DISPLAY")):
            raise RuntimeError("Screen recording supports Linux X11, not Wayland")
        display = os.environ.get("DISPLAY")
        if not display:
            raise RuntimeError("Linux X11 recording requires DISPLAY")
        return [
            "-f",
            "x11grab",
            *capture,
            "-grab_x",
            str(x),
            "-grab_y",
            str(y),
            "-i",
            display,
        ], ""
    raise RuntimeError(f"Unsupported recording platform: {sys.platform}")


def _OutputPath(filename, directory) -> Path:
    filename = (
        str(filename)
        if filename is not None
        else datetime.now().strftime("recording_%Y%m%d_%H%M%S_%f.mp4")
    )
    if not filename.lower().endswith(".mp4"):
        filename += ".mp4"
    recordingsRoot = AssetManager.GetRoot().resolve() / "Recordings"
    full_path = (recordingsRoot / (directory or "") / filename).resolve()
    if full_path == recordingsRoot or not full_path.is_relative_to(recordingsRoot):
        raise ValueError("Recording output must be inside Assets/Recordings")
    full_path.parent.mkdir(parents=True, exist_ok=True)
    if full_path.exists():
        raise FileExistsError(f"Recording already exists: {full_path}")
    return full_path


def _RecordingCommand(
    executable: str, encoder: list[str], full_path: Path, fps: float
) -> list[str]:
    standalone = AI4Animation.Standalone
    region = (
        *standalone.WindowPosition(),
        standalone.ScreenWidth(),
        standalone.ScreenHeight(),
    )
    if region[2] <= 0 or region[3] <= 0:
        raise ValueError("Recording dimensions must be positive")
    capture, crop = _CaptureArguments(executable, region, fps)
    filters = ",".join(filter(None, [crop, "pad=ceil(iw/2)*2:ceil(ih/2)*2"]))
    return [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostats",
        "-stats_period",
        "0.1",
        "-progress",
        "pipe:2",
        "-n",
        "-filter_threads",
        "1",
        *capture,
        "-an",
        "-vf",
        filters,
        *encoder,
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-movflags",
        "+faststart",
        str(full_path),
    ]


class _FFmpegRecorder:
    def __init__(self, command: list[str]):
        self.Diagnostics: deque[str] = deque(maxlen=80)
        self.Ready = threading.Event()
        self.Process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.Reader = threading.Thread(target=self._ReadProgress, daemon=True)
        self.Reader.start()

    def _ReadProgress(self):
        for line in self.Process.stderr:
            self.Diagnostics.append(line.rstrip())
            if line.startswith("frame=") and int(line.partition("=")[2]) > 0:
                self.Ready.set()

    def WaitUntilReady(self):
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self.Ready.wait(0.05) and self.poll() is None:
                return
            if self.poll() is not None:
                break
        raise RuntimeError(f"FFmpeg did not start capturing frames: {self.Error()}")

    def poll(self):
        return self.Process.poll()

    def Error(self) -> str:
        # The reader may append while the render thread checks process state.
        return "\n".join(self.Diagnostics.copy())[-8000:]

    def stop_recording(self):
        try:
            if self.poll() is None:
                try:
                    self.Process.stdin.write("q\n")
                    self.Process.stdin.flush()
                except OSError as error:
                    logger.warning("Could not send FFmpeg quit request: %s", error)
            try:
                self.Process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.Process.terminate()
                try:
                    self.Process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.Process.kill()
                    self.Process.wait(timeout=2)
        finally:
            self.Reader.join(timeout=1)
            try:
                self.Process.stdin.close()
            except OSError as error:
                logger.debug("FFmpeg input pipe already closed: %s", error)
            if not self.Reader.is_alive():
                self.Process.stderr.close()
        if self.Process.returncode != 0:
            raise RuntimeError(f"FFmpeg recording failed: {self.Error()}")


class VideoRecorder(Component):
    def Start(self):
        self.Instance = None
        self.Duration = 0.0
        self.IsRecording = False
        self._BackendConfig = None
        self._StartedAt = 0.0

    def StartRecording(self, filename=None, directory=None, fps=30):
        """Start an MP4 recording in Assets/Recordings or a subdirectory of it."""
        if self.IsRecording:
            logger.warning("VideoRecorder: Already recording")
            return
        try:
            fps = float(fps)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Recording FPS must be finite and positive")
            full_path = _OutputPath(filename, directory)
            if self._BackendConfig is None:
                self._BackendConfig = _ResolveBackend()
            executable, encoder = self._BackendConfig
            command = _RecordingCommand(executable, encoder, full_path, fps)
            self.Duration = 0.0
            self._StartedAt = time.monotonic()
            self.Instance = _FFmpegRecorder(command)
            self.Instance.WaitUntilReady()
            self.IsRecording = True
            logger.info("Started video recording: %s", full_path)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            logger.error("Failed to start recording: %s", error)
            if sys.platform == "darwin":
                logger.error(
                    "Check Screen Recording permission for your terminal/IDE "
                    "in macOS Privacy & Security settings"
                )
            self.StopRecording()

    def StopRecording(self):
        if self.Instance is None:
            return
        if self.IsRecording:
            self.Duration = time.monotonic() - self._StartedAt
        try:
            self.Instance.stop_recording()
            logger.info("Stopped video recording (duration: %.2fs)", self.Duration)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logger.error("Failed to finalize video recording: %s", error)
        finally:
            self.Instance = None
            self.IsRecording = False

    def Update(self):
        if self.Button_Record.IsPressed():
            if self.IsRecording:
                self.StopRecording()
            else:
                self.StartRecording()
        if self.IsRecording:
            self.Duration = time.monotonic() - self._StartedAt
            if self.Instance.poll() is not None:
                logger.error("FFmpeg exited unexpectedly: %s", self.Instance.Error())
                self.StopRecording()

    def Standalone(self):
        canvas = AI4Animation.Standalone.ToolbarPanel.Canvas
        self.RecordTexture = pr.load_texture(str(RECORD_ICON_PATH))
        self.Button_Record = AI4Animation.GUI.Button(
            pos=(0.968, 0.14),
            size=(0.025, 0.72),
            label="Record",
            state=False,
            toggle=False,
            color_default=AI4Animation.Color.GetColor(0.18, 0.19, 0.20),
            color_hovered=AI4Animation.Color.GetColor(0.31, 0.33, 0.35),
            color_active=AI4Animation.Color.RED,
            border_default=AI4Animation.Color.GetColor(0.31, 0.33, 0.35),
            border_hovered=AI4Animation.Color.LIGHTGRAY,
            border_active=AI4Animation.Color.GetColor(0.55, 0.0, 0.0),
            image=self.RecordTexture,
        )
        canvas.AddItem(self.Button_Record)

    def Destroy(self):
        self.StopRecording()
        button = getattr(self, "Button_Record", None)
        if button is not None:
            if button.Canvas is not None:
                button.Canvas.RemoveItem(button)
            self.Button_Record = None
        texture = getattr(self, "RecordTexture", None)
        if texture is not None:
            pr.unload_texture(texture)
            self.RecordTexture = None

    def GUI(self):
        self.Button_Record.Active = self.IsRecording
