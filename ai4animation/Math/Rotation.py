# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Rotation representations and conversions between matrices, quaternions, and angle-axis."""

from ai4animation.Math import Quaternion, Tensor, Transform


def Identity(shape=None):
    tensor = Tensor.Eye(3)
    if shape is not None:
        if isinstance(shape, int):
            tensor = Tensor.Repeat(tensor.reshape(-1, 3, 3), shape, 0)
        else:
            capacity = Tensor.ShapeCapacity(shape)
            if capacity is not None:
                tensor = Tensor.Repeat(
                    tensor.reshape(-1, 3, 3), Tensor.ShapeCapacity(shape), 0
                ).reshape(list(shape) + [3, 3])
    return tensor


# def Euler(*values):  # Euler angles in degrees, convention Y * X * Z (ZXY)
#     if len(values) == 1:
#         angles = Tensor.Create(values[0])
#     if len(values) == 3:
#         angles = Tensor.Transpose(Tensor.Create(values))
#     rad = Tensor.Deg2Rad(angles)
#     cx = Tensor.Cos(rad[..., 0])
#     sx = Tensor.Sin(rad[..., 0])
#     cy = Tensor.Cos(rad[..., 1])
#     sy = Tensor.Sin(rad[..., 1])
#     cz = Tensor.Cos(rad[..., 2])
#     sz = Tensor.Sin(rad[..., 2])
#     shape = list(angles.shape[:-1]) + [3, 3]
#     r = Tensor.Empty(shape, backend=Tensor.GetBackend(angles))
#     r[..., 0, 0] = cy * cz + sx * sy * sz
#     r[..., 0, 1] = -cy * sz + sx * sy * cz
#     r[..., 0, 2] = cx * sy
#     r[..., 1, 0] = cx * sz
#     r[..., 1, 1] = cx * cz
#     r[..., 1, 2] = -sx
#     r[..., 2, 0] = -sy * cz + sx * cy * sz
#     r[..., 2, 1] = sy * sz + sx * cy * cz
#     r[..., 2, 2] = cx * cy
#     return r


def Euler(*values):  # Euler angles in degrees
    if len(values) == 1:
        angles = Tensor.Create(values[0])
    if len(values) == 3:
        angles = Tensor.Transpose(Tensor.Create(values))
    rx = RotationX(angles[..., 0])
    ry = RotationY(angles[..., 1])
    rz = RotationZ(angles[..., 2])
    return Tensor.MatMul(ry, Tensor.MatMul(rx, rz))


def ToEuler(tensor):
    """Convert (..., 3, 3) matrices to (..., 3) XYZ angles in degrees.

    Inverts Euler's Y * X * Z convention. At gimbal lock, Z is set to zero.
    """
    cosine_x = Tensor.Sqrt(tensor[..., 1, 0] ** 2 + tensor[..., 1, 1] ** 2)
    x = Tensor.ArcTan2(-tensor[..., 1, 2], cosine_x)
    regular = cosine_x > 1e-6
    y = Tensor.Where(
        regular,
        Tensor.ArcTan2(tensor[..., 0, 2], tensor[..., 2, 2]),
        Tensor.ArcTan2(-tensor[..., 2, 0], tensor[..., 0, 0]),
    )
    z = Tensor.Where(
        regular,
        Tensor.ArcTan2(tensor[..., 1, 0], tensor[..., 1, 1]),
        Tensor.ZerosLike(x),
    )
    return Tensor.Rad2Deg(Tensor.Stack((x, y, z), axis=-1))


def RotationX(angle):
    c = Tensor.Cos(Tensor.Deg2Rad(angle))
    s = Tensor.Sin(Tensor.Deg2Rad(angle))
    r = Tensor.Repeat(
        Tensor.Eye(3).reshape(-1, 3, 3), Tensor.TensorCapacity(angle), 0
    ).reshape(list(angle.shape) + [3, 3])
    r[..., 1, 1] = c
    r[..., 2, 2] = c
    r[..., 1, 2] = -s
    r[..., 2, 1] = s
    return r


def RotationY(angle):
    c = Tensor.Cos(Tensor.Deg2Rad(angle))
    s = Tensor.Sin(Tensor.Deg2Rad(angle))
    r = Tensor.Repeat(
        Tensor.Eye(3, Tensor.GetBackend(angle)).reshape(-1, 3, 3),
        Tensor.TensorCapacity(angle),
        0,
    ).reshape(list(angle.shape) + [3, 3])
    r[..., 0, 0] = c
    r[..., 2, 2] = c
    r[..., 2, 0] = -s
    r[..., 0, 2] = s
    return r


def RotationZ(angle):
    c = Tensor.Cos(Tensor.Deg2Rad(angle))
    s = Tensor.Sin(Tensor.Deg2Rad(angle))
    r = Tensor.Repeat(
        Tensor.Eye(3).reshape(-1, 3, 3), Tensor.TensorCapacity(angle), 0
    ).reshape(list(angle.shape) + [3, 3])
    r[..., 0, 0] = c
    r[..., 1, 1] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    return r


def GetAxisX(tensor):
    return tensor[..., :3, 0]


def GetAxisY(tensor):
    return tensor[..., :3, 1]


def GetAxisZ(tensor):
    return tensor[..., :3, 2]


def Angle(A, B):
    A = Transform.GetRotation(A)
    B = Transform.GetRotation(B)
    delta = Multiply(Inverse(A), B)
    trace = delta[..., 0, 0] + delta[..., 1, 1] + delta[..., 2, 2]
    angles = Tensor.Rad2Deg(Tensor.ArcCos(Tensor.Clamp((trace - 1.0) / 2.0, -1.0, 1.0)))
    return angles

    # A = Transform.GetRotation(A)
    # B = Transform.GetRotation(B)
    # delta = RotationTo(B, A)
    # quat = Quaternion.FromMatrix(delta)
    # w = quat[..., 3]
    # angle = Tensor.Rad2Deg(2.0 * Tensor.ArcCos(w))
    # return angle


def Inverse(tensor):
    # T = Tensor.Transpose(tensor)
    # T = Normalize(T)
    # return T
    return Tensor.Inverse(tensor)


# Previous matrix-blend implementation; Normalize could leave nonorthogonal axes.
# def Interpolate(a, b, weight):
#     R = Tensor.Interpolate(a, b, weight)
#     R = Normalize(R)
#     return R


def Slerp(a, b, weight):
    """Interpolate rotation matrices along the shortest arc at constant speed."""
    if getattr(weight, "ndim", 0):
        # Matrix callers can broadcast one weight over both matrix axes.
        if weight.shape[-2:] == (1, 1):
            weight = weight[..., 0]
        else:
            weight = Tensor.Unsqueeze(weight, -1)
    first = Quaternion.FromMatrix(a)
    second = Quaternion.FromMatrix(b)
    dot = Tensor.Sum(first * second, axis=-1, keepDim=True)
    second = Tensor.Where(dot < 0.0, -second, second)
    dot = Tensor.Clamp(Tensor.Abs(dot), 0.0, 1.0)
    close = dot > 0.9995
    # Near-identical rotations use the normalized linear limit; avoid acos(1).
    angle = Tensor.ArcCos(Tensor.Where(close, Tensor.ZerosLike(dot), dot))
    spherical = (
        Tensor.Sin((1.0 - weight) * angle) * first + Tensor.Sin(weight * angle) * second
    ) / Tensor.Sin(angle)
    linear = Tensor.Interpolate(first, second, weight)
    return Quaternion.ToMatrix(Tensor.Where(close, linear, spherical))


def Look(z, y):  # Not yet differentiable
    z = Tensor.Normalize(z)
    y = Tensor.Normalize(y)
    x = Tensor.Cross(y, z)
    return Tensor.Stack((x, y, z), axis=-1)


def LookPlanar(z):
    z = Tensor.Normalize(z)
    y = Tensor.ZerosLike(z)
    y[..., 1] = 1.0
    x = Tensor.Cross(y, z)
    return Tensor.Stack((x, y, z), axis=-1)


def RotationFrom(tensor, space):
    return Multiply(Transform.GetRotation(space), tensor)


def RotationTo(tensor, space):
    return Multiply(Inverse(Transform.GetRotation(space)), tensor)


def RotationFromTo(u, v):
    return Quaternion.ToMatrix(Quaternion.FromTo(u, v))


def Multiply(a, b):
    return Tensor.MatMul(a, b)


def MultiplyVector(a, b):
    return Tensor.Squeeze(Tensor.MatMul(a, Tensor.Unsqueeze(b, -1)), -1)


def Normalize(tensor):
    """Orthonormalize a rotation, keeping its Z direction when available."""
    # Option 1 (previous): normalize Y and Z independently.
    # return Look(GetAxisZ(tensor), GetAxisY(tensor))

    # Option 2
    # u, s, vh = np.linalg.svd(tensor)
    # del s
    # return np.matmul(u, vh)

    # Option 3
    # q = Quaternion.FromMatrix(tensor)
    # q = Quaternion.Normalize(q)
    # q = Quaternion.ToMatrix(q)
    # return q

    z = Tensor.Normalize(GetAxisZ(tensor))
    fallbackZ = Tensor.ZerosLike(z)
    fallbackZ[..., 2] = 1.0
    z = Tensor.Where(Tensor.Norm(z) > Tensor.EPS, z, fallbackZ)

    y = Tensor.Normalize(GetAxisY(tensor))
    y = y - Tensor.Sum(y * z, axis=-1) * z
    # If Y is missing or parallel to Z, choose a world axis away from Z.
    fallbackY = Tensor.ZerosLike(z)
    useWorldY = Tensor.Abs(z[..., 1]) < 0.9
    fallbackY[..., 0] = ~useWorldY
    fallbackY[..., 1] = useWorldY
    y = Tensor.Where(Tensor.Norm(y) > Tensor.EPS, y, fallbackY)

    x = Tensor.Normalize(Tensor.Cross(y, z))
    y = Tensor.Cross(z, x)
    return Tensor.Stack((x, y, z), axis=-1)
