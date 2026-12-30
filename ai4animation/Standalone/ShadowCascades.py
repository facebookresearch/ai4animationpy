# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from dataclasses import dataclass

import numpy as np


_EPSILON = 1e-6


@dataclass(frozen=True)
class CascadeSplit:
    logical_near: float
    slice_near: float
    far: float
    blend_start: float


@dataclass(frozen=True)
class ShadowCascadeFit:
    target: np.ndarray
    position: np.ndarray
    up: np.ndarray
    width: float
    height: float
    near: float
    far: float
    texel_size: float


def _normalize(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < _EPSILON:
        raise ValueError("Cannot normalize a zero-length vector.")
    return vector / length


def ComputeCascadeSplits(
    near: float,
    far: float,
    count: int,
    split_lambda: float,
    blend_ratio: float,
) -> list[CascadeSplit]:
    if near <= 0.0 or far <= near:
        raise ValueError("Cascade range must satisfy 0 < near < far.")
    if count < 1:
        raise ValueError("Cascade count must be positive.")
    if not 0.0 <= split_lambda <= 1.0:
        raise ValueError("Split lambda must be between zero and one.")
    if not 0.0 <= blend_ratio < 1.0:
        raise ValueError("Blend ratio must be in [0, 1).")

    far_planes = []
    for index in range(1, count + 1):
        ratio = index / count
        logarithmic = near * (far / near) ** ratio
        uniform = near + (far - near) * ratio
        far_planes.append(split_lambda * logarithmic + (1.0 - split_lambda) * uniform)
    far_planes[-1] = far

    splits = []
    for index, far_plane in enumerate(far_planes):
        logical_near = near if index == 0 else far_planes[index - 1]
        blend_start = far_plane - blend_ratio * (far_plane - logical_near)
        slice_near = near if index == 0 else splits[index - 1].blend_start
        splits.append(
            CascadeSplit(
                logical_near=logical_near,
                slice_near=slice_near,
                far=far_plane,
                blend_start=blend_start,
            )
        )
    return splits


def GetFrustumSliceCorners(
    position: np.ndarray,
    forward: np.ndarray,
    camera_up: np.ndarray,
    fovy_degrees: float,
    aspect: float,
    near: float,
    far: float,
    perspective: bool,
) -> np.ndarray:
    if aspect <= 0.0 or near < 0.0 or far <= near:
        raise ValueError("Frustum dimensions and depth range must be positive.")

    position = np.asarray(position, dtype=np.float64)
    forward = _normalize(np.asarray(forward, dtype=np.float64))
    camera_up = _normalize(np.asarray(camera_up, dtype=np.float64))
    right = np.cross(forward, camera_up)
    if np.linalg.norm(right) < _EPSILON:
        fallback = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, fallback))) > 0.99:
            fallback = np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, fallback)
    right = _normalize(right)
    up = _normalize(np.cross(right, forward))

    if perspective:
        tangent = np.tan(np.deg2rad(fovy_degrees) * 0.5)
        half_heights = (near * tangent, far * tangent)
    else:
        half_heights = (fovy_degrees * 0.5, fovy_degrees * 0.5)

    corners = []
    for distance, half_height in zip((near, far), half_heights):
        center = position + forward * distance
        half_width = half_height * aspect
        corners.extend(
            [
                center - right * half_width - up * half_height,
                center + right * half_width - up * half_height,
                center + right * half_width + up * half_height,
                center - right * half_width + up * half_height,
            ]
        )
    return np.asarray(corners)


def GetLightBasis(
    light_direction: np.ndarray,
    preferred_up: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = _normalize(np.asarray(light_direction, dtype=np.float64))
    if preferred_up is None:
        preferred_up = np.array([0.0, 1.0, 0.0])
    up = _normalize(np.asarray(preferred_up, dtype=np.float64))
    if abs(float(np.dot(forward, up))) > 0.99:
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, up))) > 0.99:
            up = np.array([1.0, 0.0, 0.0])
    right = _normalize(np.cross(forward, up))
    corrected_up = _normalize(np.cross(right, forward))
    return forward, right, corrected_up


def FitShadowCascade(
    corners: np.ndarray,
    light_direction: np.ndarray,
    map_size: int,
    xy_padding: float,
    caster_depth: float,
    receiver_depth_padding: float,
    radius_quantization: float,
    clip_near: float = 0.1,
) -> ShadowCascadeFit:
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (8, 3):
        raise ValueError("A frustum slice must contain eight 3D corners.")
    if map_size <= 0 or xy_padding < 1.0 or radius_quantization <= 0.0:
        raise ValueError("Invalid shadow cascade fitting parameters.")
    if caster_depth < 0.0 or receiver_depth_padding < 0.0 or clip_near <= 0.0:
        raise ValueError("Shadow depth padding and near clip must be nonnegative.")

    forward, right, up = GetLightBasis(light_direction)
    center = np.mean(corners, axis=0)
    radius = float(np.max(np.linalg.norm(corners - center, axis=1)))
    radius = np.ceil(radius / radius_quantization) * radius_quantization
    extent = 2.0 * radius * xy_padding
    texel_size = extent / map_size

    light_x = float(np.dot(center, right))
    light_y = float(np.dot(center, up))
    snapped_x = round(light_x / texel_size) * texel_size
    snapped_y = round(light_y / texel_size) * texel_size
    target = center + (snapped_x - light_x) * right + (snapped_y - light_y) * up

    relative_depths = (corners - target) @ forward
    min_depth = float(np.min(relative_depths))
    max_depth = float(np.max(relative_depths))
    light_distance = clip_near + caster_depth - min_depth
    position = target - forward * light_distance
    far_clip = light_distance + max_depth + receiver_depth_padding

    return ShadowCascadeFit(
        target=target,
        position=position,
        up=up,
        width=extent,
        height=extent,
        near=clip_near,
        far=far_clip,
        texel_size=texel_size,
    )
