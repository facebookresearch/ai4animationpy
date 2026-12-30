# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import math

import raylib as rl
from ai4animation import Utility
from ai4animation.AI4Animation import AI4Animation
from ai4animation.Math import Rotation, Tensor, Transform as t, Vector3
from raylib.colors import BLACK, BLUE, GREEN, RED, WHITE


def SetDepthRendering(value):
    rl.rlDrawRenderBatchActive()
    if value:
        rl.rlEnableDepthTest()
    else:
        rl.rlDisableDepthTest()


def Cube(position, size=0.1, color=BLACK):
    if position.shape[0] == 0:
        return
    position_list = position.reshape(-1, 3).tolist()
    for pos in position_list:
        rl.DrawCube(pos, size, size, size, color)


def Cuboid(position, rotation, size, color=BLACK):
    """Draw solid cuboids with full extents and 3x3 local-to-world rotations."""
    DrawCuboid(position, rotation, size, color, wire=False)


def WireCuboid(position, rotation, size, color=BLACK):
    """Draw wire cuboids with full extents and 3x3 local-to-world rotations."""
    DrawCuboid(position, rotation, size, color, wire=True)


def DrawCuboid(position, rotation, size, color, wire):
    """Draw one cuboid per position, broadcasting a single size or rotation."""
    backend = Tensor.Backend.NumPy
    positions = Tensor.ToBackend(position, backend).reshape(-1, 3)
    count = positions.shape[0]
    if count == 0:
        return
    sizes = Tensor.ToBackend(size, backend).reshape(-1, 3)
    rotations = Tensor.ToBackend(rotation, backend).reshape(-1, 3, 3)
    if sizes.shape[0] not in (1, count) or rotations.shape[0] not in (1, count):
        raise ValueError("Pass one size and rotation or one of each per cuboid.")

    # Keep the native path for batches of world-aligned boxes.
    if rotations.shape[0] == 1 and (rotations[0] == Tensor.Eye(3, backend)).all():
        if sizes.shape[0] == 1 and count > 1:
            sizes = Tensor.Repeat(sizes, count, 0)
        draw = rl.DrawCubeWires if wire else rl.DrawCube
        for pos, extent in zip(positions.tolist(), sizes.tolist()):
            draw(pos, extent[0], extent[1], extent[2], color)
        return

    signs = Tensor.ToBackend(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ],
        backend,
    )
    offsets = 0.5 * sizes[:, None, :] * signs
    corners = positions[:, None, :] + Tensor.MatMul(
        offsets, Tensor.Transpose(rotations)
    )
    if wire:
        Line(
            corners[:, [0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6], :],
            corners[:, [1, 2, 4, 3, 5, 3, 6, 7, 5, 6, 7, 7], :],
            color=color,
        )
    else:
        # Counterclockwise from outside so face culling works as for DrawCube.
        faces = (
            (0, 1, 3, 2),
            (4, 6, 7, 5),
            (0, 4, 5, 1),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 5, 7, 3),
        )
        for box in corners.tolist():
            for a, b, c, d in faces:
                rl.DrawTriangle3D(box[a], box[b], box[c], color)
                rl.DrawTriangle3D(box[a], box[c], box[d], color)


# Default is 16 rings (first parameter) and 16 slices (second parameter)
def Sphere(position, size=0.1, resolution=6, color=BLACK):
    if position.shape[0] == 0:
        return
    position_list = position.reshape(-1, 3).tolist()
    for pos in position_list:
        rl.DrawSphereEx(pos, size, resolution, resolution, color)


# Draws a circle in 3D world space. Defaults to lying flat on the XZ plane
# (up-facing) by rotating the default XY-plane circle 90 degrees around the X axis.
def WireCircle(position, size=0.1, axis=(1.0, 0.0, 0.0), angle=90.0, color=BLACK):
    if position.shape[0] == 0:
        return
    position_list = position.reshape(-1, 3).tolist()
    for pos in position_list:
        rl.DrawCircle3D(pos, size, axis, angle, color)


def Line(start, end, color=BLACK):
    start, end = start.reshape(-1, 3), end.reshape(-1, 3)
    for start_pos, end_pos in zip(start.tolist(), end.tolist()):
        rl.DrawLine3D(start_pos, end_pos, color)


def LineStrip(position, color=BLACK):
    if position.shape[0] < 2:
        return
    position_list = position.tolist()
    for i in range(1, position.shape[0]):
        rl.DrawLine3D(position_list[i - 1], position_list[i], color)


def Arc(
    transform,
    minAngle,
    maxAngle,
    radius=0.75,
    resolution=64,
    color=BLACK,
    drawRays=True,
):
    minAngle, maxAngle = sorted((float(minAngle), float(maxAngle)))
    resolution = max(int(resolution), 1)
    angles = Tensor.LinSpace(minAngle, maxAngle, resolution + 1)
    directions = Rotation.GetAxisZ(Rotation.RotationY(angles))
    positions = Vector3.PositionFrom(radius * directions, transform)
    LineStrip(positions, color=color)
    if drawRays:
        origin = Tensor.Repeat(t.GetPosition(transform).reshape(1, 3), 2, 0)
        Line(origin, positions[[0, -1]], color=color)


def Plane(position, size, color=BLACK):
    if position.shape[0] == 0:
        return
    position_list = position.reshape(-1, 3).tolist()
    for pos in position_list:
        rl.DrawPlane(pos, (size, size), color)


def Cylinder(start, end, startSize, endSize, resolution=10, color=BLACK):
    if start.shape[0] == 0:
        return
    start = start.reshape(-1, 3)
    end = end.reshape(-1, 3)
    start_list = start.tolist()
    end_list = end.tolist()
    for start_pos, end_pos in zip(start_list, end_list):
        rl.DrawCylinderEx(start_pos, end_pos, startSize, endSize, resolution, color)


def Quad(a, b, c, d, color):
    for a, b, c, d in zip(a, b, c, d):
        rl.DrawTriangle3D(a.tolist(), b.tolist(), c.tolist(), color)
        rl.DrawTriangle3D(a.tolist(), c.tolist(), d.tolist(), color)
        rl.DrawTriangle3D(c.tolist(), b.tolist(), a.tolist(), color)
        rl.DrawTriangle3D(d.tolist(), c.tolist(), a.tolist(), color)


def Model(model, position, scale, color=WHITE):
    rl.DrawModel(model, position, scale, color)


def Transform(matrix, size=0.1, axisSize=0.25, opacity=1.0, thickness=0.0):
    p = t.GetPosition(matrix)
    x = t.GetAxisX(matrix)
    y = t.GetAxisY(matrix)
    z = t.GetAxisZ(matrix)
    red = Utility.Opacity(RED, opacity)
    green = Utility.Opacity(GREEN, opacity)
    blue = Utility.Opacity(BLUE, opacity)
    radius = thickness / 2.0
    for axis, color in ((x, red), (y, green), (z, blue)):
        endpoint = p + size * axisSize * axis
        if thickness > 0.0:
            Cylinder(p, endpoint, radius, radius, color=color)
        else:
            Line(p, endpoint, color)
    Sphere(p, size=0.05 * size, color=Utility.Opacity(BLACK, opacity))
    Sphere(p + size * axisSize * x, size=0.05 * size * axisSize, color=red)
    Sphere(p + size * axisSize * y, size=0.05 * size * axisSize, color=green)
    Sphere(p + size * axisSize * z, size=0.05 * size * axisSize, color=blue)


def Vector(origin, direction, size=0.05, color=BLACK):
    Sphere(origin, size, color=color)
    Cylinder(origin, origin + direction, size, 0, color=color)


def Text(
    text,
    x,
    y,
    size=1.0,
    color=WHITE,
    pivot=0,
    canvas=None,
    background=None,
    padding=0.0,
):  # x and y are between 0 and 1
    if canvas is not None:
        x = canvas.Rectangle.x + (
            canvas.Rectangle.width * x if canvas.ScaleWidth else x
        )
        y = canvas.Rectangle.y + (
            canvas.Rectangle.height * y if canvas.ScaleHeight else y
        )

    size = int(AI4Animation.Standalone.ScreenHeight() * size)

    measurement = AI4Animation.Font.Measure(text, size)
    w = int(measurement.x)
    h = int(measurement.y)

    x = AI4Animation.Standalone.ScreenWidth() * x - w * pivot
    y = AI4Animation.Standalone.ScreenHeight() * y

    if background is not None:
        padding = int(size * padding)
        rl.DrawRectangle(
            int(x) - padding,
            int(y) - padding,
            w + 2 * padding,
            h + 2 * padding,
            background,
        )
    AI4Animation.Font.Draw(text, int(x), int(y), size, color)


def Text3D(text, position, size=1.0, color=WHITE, background=None, padding=0.0):
    camera = AI4Animation.Standalone.Camera.Camera
    if not isinstance(text, list):
        text = [text]
    position_list = position.reshape(-1, 3).tolist()
    for i, pos in enumerate(position_list):
        point = rl.GetWorldToScreen(pos, camera)
        x = point.x / AI4Animation.Standalone.ScreenWidth()
        y = point.y / AI4Animation.Standalone.ScreenHeight()
        Text(
            text[i],
            x,
            y,
            size,
            color,
            background=background,
            padding=padding,
        )


def Badge(text, pos, size=0.016, color=WHITE, background=None, accent=None):
    """Draw one rounded screen-space badge, bottom-centered on a world position."""
    point = rl.GetWorldToScreen(
        Vector3.ToRayLib(pos), AI4Animation.Standalone.Camera.Camera
    )
    font_size = max(12, min(22, int(AI4Animation.Standalone.ScreenHeight() * size)))
    measurement = AI4Animation.Font.Measure(text, font_size)
    padding = max(6, int(font_size * 0.55))
    marker_size = max(4, int(font_size * 0.3)) if accent is not None else 0
    marker_width = padding + marker_size if accent is not None else 0
    width = measurement.x + 2 * padding + marker_width
    height = measurement.y + 2 * padding
    left = int(point.x - width / 2.0)
    top = int(point.y - height)
    background = (
        AI4Animation.Color.GetColor(0.10, 0.12, 0.13, 0.9)
        if background is None
        else background
    )
    rl.DrawRectangleRounded(
        (left, top + 2, width, height),
        0.3,
        8,
        AI4Animation.Color.GetColor(0.0, 0.0, 0.0, 0.18),
    )
    rl.DrawRectangleRounded((left, top, width, height), 0.3, 8, background)
    if accent is not None:
        rl.DrawCircle(
            left + padding + marker_size // 2,
            int(top + height / 2.0),
            marker_size / 2.0,
            accent,
        )
    AI4Animation.Font.Draw(
        text, left + padding + marker_width, top + padding, font_size, color
    )


def Skeleton(root, positions, skeleton, bones=None, size: float = 1.0, color=None):
    parent_positions = positions[skeleton.Hierarchy.GetParentIndices(bones)]
    bone_positions = positions[skeleton.Hierarchy.GetBoneIndices(bones)]
    color = AI4Animation.Color.BLACK if color is None else color
    if root is not None:
        Transform(root, 0.5)
    Cylinder(
        parent_positions,
        bone_positions,
        0.02 * size,
        0.0,
        10,
        Utility.Opacity(color, 0.25),
    )


def Frustum(
    position, forward, fov=60.0, aspect=16.0 / 9.0, near=0.1, far=1.0, color=BLACK
):
    forward = forward / math.sqrt(float((forward * forward).sum()))
    world_up = Vector3.Create(0, 1, 0)
    right = Tensor.Cross(forward, world_up)
    right = right / math.sqrt(float((right * right).sum()))
    up = Tensor.Cross(right, forward)

    half_v = math.tan(math.radians(fov) * 0.5)
    half_h = half_v * aspect

    near_h = half_v * near
    near_w = half_h * near
    far_h = half_v * far
    far_w = half_h * far

    near_center = position + forward * near
    far_center = position + forward * far

    ntl = near_center + up * near_h - right * near_w
    ntr = near_center + up * near_h + right * near_w
    nbl = near_center - up * near_h - right * near_w
    nbr = near_center - up * near_h + right * near_w

    ftl = far_center + up * far_h - right * far_w
    ftr = far_center + up * far_h + right * far_w
    fbl = far_center - up * far_h - right * far_w
    fbr = far_center - up * far_h + right * far_w

    Line(ntl, ntr, color)
    Line(ntr, nbr, color)
    Line(nbr, nbl, color)
    Line(nbl, ntl, color)

    Line(ftl, ftr, color)
    Line(ftr, fbr, color)
    Line(fbr, fbl, color)
    Line(fbl, ftl, color)

    Line(ntl, ftl, color)
    Line(ntr, ftr, color)
    Line(nbl, fbl, color)
    Line(nbr, fbr, color)

    # cap = Utility.Opacity(color, 0.5)
    # Quad(ntl, ntr, nbr, nbl, cap)
    # Quad(ftl, ftr, fbr, fbl, cap)
    # fill = Utility.Opacity(color, 0.15)
    # Quad(ntl, ntr, ftr, ftl, fill)
    # Quad(nbl, nbr, fbr, fbl, fill)
    # Quad(ntl, nbl, fbl, ftl, fill)
    # Quad(ntr, nbr, fbr, ftr, fill)
