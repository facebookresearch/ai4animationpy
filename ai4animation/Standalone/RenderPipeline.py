# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import os
import re
from dataclasses import dataclass
from sys import platform
from typing import Any

import cffi
import numpy as np
from pyray import Color, Rectangle, RenderTexture, Texture, Vector2, Vector3
from raylib import (
    BeginMode3D,
    BeginShaderMode,
    BeginTextureMode,
    BLACK,
    CAMERA_ORTHOGRAPHIC,
    CAMERA_PERSPECTIVE,
    ClearBackground,
    DEG2RAD,
    DrawModelEx,
    DrawTexturePro,
    DrawTextureRec,
    EndMode3D,
    EndShaderMode,
    EndTextureMode,
    GetRenderHeight,
    GetRenderWidth,
    GetScreenHeight,
    GetScreenWidth,
    GetShaderLocation,
    LoadRenderTexture,
    LoadShader as LoadShaderFromFile,
    LoadShaderFromMemory,
    MatrixInvert,
    MatrixLookAt,
    MatrixMultiply,
    MatrixToFloatV,
    PIXELFORMAT_UNCOMPRESSED_R16G16B16A16,
    PIXELFORMAT_UNCOMPRESSED_R8G8B8A8,
    RAYWHITE,
    RL_ATTACHMENT_COLOR_CHANNEL0,
    RL_ATTACHMENT_COLOR_CHANNEL1,
    RL_ATTACHMENT_DEPTH,
    RL_ATTACHMENT_TEXTURE2D,
    RL_MODELVIEW,
    RL_PROJECTION,
    rlActiveDrawBuffers,
    rlActiveTextureSlot,
    rlDisableColorBlend,
    rlDisableDepthTest,
    rlDisableFramebuffer,
    rlDrawRenderBatchActive,
    rlEnableColorBlend,
    rlEnableDepthMask,
    rlEnableDepthTest,
    rlEnableFramebuffer,
    rlEnableShader,
    rlEnableTexture,
    rlFramebufferAttach,
    rlFramebufferComplete,
    rlFrustum,
    rlGetCullDistanceFar,
    rlGetCullDistanceNear,
    rlGetMatrixModelview,
    rlGetMatrixProjection,
    rlLoadFramebuffer,
    rlLoadIdentity,
    rlLoadTexture,
    rlLoadTextureDepth,
    rlMatrixMode,
    rlMultMatrixf,
    rlOrtho,
    rlPopMatrix,
    rlPushMatrix,
    rlSetClipPlanes,
    rlSetFramebufferHeight,
    rlSetFramebufferWidth,
    rlSetUniform,
    rlUnloadFramebuffer,
    rlUnloadTexture,
    rlViewport,
    SetShaderValue,
    SetShaderValueMatrix,
    SetShaderValueTexture,
    SHADER_UNIFORM_FLOAT,
    SHADER_UNIFORM_INT,
    SHADER_UNIFORM_VEC2,
    SHADER_UNIFORM_VEC3,
    UnloadRenderTexture,
    UnloadShader,
    Vector3Normalize,
    Vector3Zero,
    WHITE,
)

ffi = cffi.FFI()
from ai4animation import Utility as utils
from ai4animation.Components.SkinnedMeshRenderer import SkinnedMeshRenderer
from ai4animation.Standalone.ShadowCascades import (
    ComputeCascadeSplits,
    FitShadowCascade,
    GetFrustumSliceCorners,
)

CAMERA_CLIP_FAR = 200.0
SHADOW_CASCADE_COUNT = 3
SHADOW_MAP_SIZE = 1024
# Keep distant geometry visible while fading expensive shadows at a shorter range.
SHADOW_MAX_DISTANCE = 50.0
SHADOW_SPLIT_LAMBDA = 0.5
SHADOW_BLEND_RATIO = 0.1
SHADOW_XY_PADDING = 1.05
SHADOW_CASTER_DEPTH = 20.0
SHADOW_RECEIVER_DEPTH_PADDING = 2.0
SHADOW_RADIUS_QUANTIZATION = 1.0 / 16.0
SHADOW_NORMAL_BIAS_MIN = 0.01
SHADOW_NORMAL_BIAS_TEXELS = 1.5
SHADOW_DEPTH_BIAS = 0.000005
SHADOW_TEXTURE_SLOT = 10


# A wrapper around LoadShader to optionally overwrite the glsl version to support OSX
def LoadShader(vertex_shader_name, fragment_shader_name):
    shader_dir = os.path.join(utils.GetDirectory(__file__), "resources", "shaders")
    vertex_shader_path = os.path.join(shader_dir, vertex_shader_name)
    fragment_shader_path = os.path.join(shader_dir, fragment_shader_name)

    # Mac has deprecated OpenGL support
    # Attempt to patch the opengl version but there are no guarantees
    if platform == "darwin":
        if not os.path.isfile(vertex_shader_path):
            raise FileNotFoundError(f"Vertex shader not found {vertex_shader_path}")
        if not os.path.isfile(fragment_shader_path):
            raise FileNotFoundError(f"Fragment shader not found {fragment_shader_path}")
        with open(vertex_shader_path, "r") as f:
            vs = f.read()
        with open(fragment_shader_path, "r") as f:
            fs = f.read()

        OSX_GLSL_VERSION = "410"
        WarningMsg = f"WARNING: Attempting to patch shader {vertex_shader_name}/{fragment_shader_name} to GLSL {OSX_GLSL_VERSION} for OSX"
        print(WarningMsg)
        vs = re.sub("#version.*", f"#version {OSX_GLSL_VERSION}", vs)
        fs = re.sub("#version.*", f"#version {OSX_GLSL_VERSION}", fs)
        # precision qualifiers are required in GLSL ES but invalid in desktop GLSL 410
        vs = re.sub(r"precision\s+(highp|mediump|lowp)\s+\w+\s*;", "", vs)
        fs = re.sub(r"precision\s+(highp|mediump|lowp)\s+\w+\s*;", "", fs)
        return LoadShaderFromMemory(utils.ToBytes(vs), utils.ToBytes(fs))
    else:
        return LoadShaderFromFile(
            utils.ToBytes(vertex_shader_path), utils.ToBytes(fragment_shader_path)
        )


@dataclass
class ShadowCascade:
    light: Any
    shadow_map: RenderTexture
    split: Any = None
    view_projection: Any = None
    normal_bias: float = SHADOW_NORMAL_BIAS_MIN


@dataclass
class RegisteredModel:
    """Represents a model registered for rendering."""

    name: str
    model: Any
    skinned_mesh: SkinnedMeshRenderer
    position: Vector3
    rotationAxis: Vector3
    rotationAngle: float
    scale: Vector3
    color: Color

    def Draw(self, shader):
        if isinstance(self.model, list):
            for m in self.model:
                for i in range(m.materialCount):
                    m.materials[i].shader = shader
                DrawModelEx(
                    m,
                    self.position,
                    self.rotationAxis,
                    self.rotationAngle,
                    self.scale,
                    self.color,
                )
        else:
            for i in range(self.model.materialCount):
                self.model.materials[i].shader = shader
            DrawModelEx(
                self.model,
                self.position,
                self.rotationAxis,
                self.rotationAngle,
                self.scale,
                self.color,
            )


class RenderPipeline:
    def __init__(self, camera):
        self.Camera = camera
        self.RegisteredModels = []
        self.LoadedShaders = []

        self.ScreenWidth = 0
        self.ScreenHeight = 0

        self.LoadShaders()

        self.LightDir = Vector3Normalize(Vector3(0.35, -1.0, -0.35))
        self.SunColor = Vector3(253.0 / 255.0, 255.0 / 255.0, 232.0 / 255.0)
        self.SunStrength = 0.25
        self.SkyColor = Vector3(174.0 / 255.0, 183.0 / 255.0, 190.0 / 255.0)
        self.ShadowCascades = [
            ShadowCascade(
                ShadowLight(), LoadShadowMap(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
            )
            for _ in range(SHADOW_CASCADE_COUNT)
        ]

        rlSetClipPlanes(0.01, CAMERA_CLIP_FAR)

    def RegisterModel(
        self,
        name,
        model,
        skinned_mesh,
        position=None,
        rotationAxis=None,
        rotationAngle=0.0,
        scale=None,
        color=RAYWHITE,
    ):
        if self.HasModel(model):
            print(f"Model {model} is already registered, skipping")
            return None

        registered = RegisteredModel(
            name=name,
            model=model,
            skinned_mesh=skinned_mesh,
            position=Vector3(0.0, 0.0, 0.0) if position is None else position,
            rotationAxis=(
                Vector3(0.0, 1.0, 0.0) if rotationAxis is None else rotationAxis
            ),
            rotationAngle=0.0 if rotationAngle is None else rotationAngle,
            scale=Vector3(1.0, 1.0, 1.0) if scale is None else scale,
            color=color,
        )

        self.RegisteredModels.append(registered)
        print(f"Registered model: {name} (skinned={skinned_mesh is not None})")
        return registered

    def UnregisterModel(self, model):
        for m in self.RegisteredModels:
            if m.model == model:
                self.RegisteredModels.remove(m)
                print(f"Unregistered model: {m.name}")
                return True
        print(f"Model not found for unregistration: {model.name}")

    def HasModel(self, model):
        return any(m.model == model for m in self.RegisteredModels)

    def SyncWindowSize(self):
        width, height = int(GetRenderWidth()), int(GetRenderHeight())
        if width != self.ScreenWidth or height != self.ScreenHeight:
            print(f"Render pipeline resolution set to {width}x{height}")
            if self.ScreenWidth > 0 and self.ScreenHeight > 0:
                # Unload old textures
                UnloadGBuffer(self.Gbuffer)
                UnloadRenderTexture(self.Lighted)
                UnloadRenderTexture(self.SsaoFront)
                UnloadRenderTexture(self.SsaoBack)
            # Set resolution
            self.ScreenWidth = width
            self.ScreenHeight = height
            # Recreate textures with new dimensions
            self.Gbuffer = LoadGBuffer(self.ScreenWidth, self.ScreenHeight)
            self.Lighted = LoadRenderTexture(self.ScreenWidth, self.ScreenHeight)
            self.SsaoFront = LoadRenderTexture(self.ScreenWidth, self.ScreenHeight)
            self.SsaoBack = LoadRenderTexture(self.ScreenWidth, self.ScreenHeight)

    def Render(self, debug):
        self.SyncWindowSize()

        self.ClipNearPtr = ffi.new("float*")
        self.ClipNearPtr[0] = rlGetCullDistanceNear()
        self.ClipFarPtr = ffi.new("float*")
        self.ClipFarPtr[0] = rlGetCullDistanceFar()

        self.RenderShadowMap()
        self.RenderGBuffer(0.5, 10.0)
        self.RenderSSAOShadows()
        self.RenderBlur()
        self.RenderLight()

        self.RenderBloom()
        self.RenderDebug(debug)
        self.RenderFXAA()

    def SyncShadowCascades(self):
        camera_position = np.array(
            [
                self.Camera.position.x,
                self.Camera.position.y,
                self.Camera.position.z,
            ],
            dtype=np.float64,
        )
        camera_target = np.array(
            [self.Camera.target.x, self.Camera.target.y, self.Camera.target.z],
            dtype=np.float64,
        )
        camera_up = np.array(
            [self.Camera.up.x, self.Camera.up.y, self.Camera.up.z], dtype=np.float64
        )
        light_direction = np.array(
            [self.LightDir.x, self.LightDir.y, self.LightDir.z], dtype=np.float64
        )
        splits = ComputeCascadeSplits(
            float(self.ClipNearPtr[0]),
            min(float(self.ClipFarPtr[0]), SHADOW_MAX_DISTANCE),
            SHADOW_CASCADE_COUNT,
            SHADOW_SPLIT_LAMBDA,
            SHADOW_BLEND_RATIO,
        )
        aspect = max(self.ScreenWidth, 1) / max(self.ScreenHeight, 1)
        perspective = self.Camera.projection == CAMERA_PERSPECTIVE

        for cascade, split in zip(self.ShadowCascades, splits):
            corners = GetFrustumSliceCorners(
                camera_position,
                camera_target - camera_position,
                camera_up,
                self.Camera.fovy,
                aspect,
                split.slice_near,
                split.far,
                perspective,
            )
            fit = FitShadowCascade(
                corners,
                light_direction,
                SHADOW_MAP_SIZE,
                SHADOW_XY_PADDING,
                SHADOW_CASTER_DEPTH,
                SHADOW_RECEIVER_DEPTH_PADDING,
                SHADOW_RADIUS_QUANTIZATION,
            )
            cascade.split = split
            cascade.normal_bias = max(
                SHADOW_NORMAL_BIAS_MIN,
                fit.texel_size * SHADOW_NORMAL_BIAS_TEXELS,
            )
            cascade.light.target = Vector3(*(float(value) for value in fit.target))
            cascade.light.position = Vector3(*(float(value) for value in fit.position))
            cascade.light.up = Vector3(*(float(value) for value in fit.up))
            cascade.light.width = fit.width
            cascade.light.height = fit.height
            cascade.light.near = fit.near
            cascade.light.far = fit.far

    def RenderShadowMap(self):
        self.SyncShadowCascades()
        for cascade in self.ShadowCascades:
            BeginShadowMap(cascade.shadow_map, cascade.light)
            cascade.view_projection = MatrixMultiply(
                rlGetMatrixModelview(), rlGetMatrixProjection()
            )
            for registered in self.RegisteredModels:
                registered.Draw(
                    self.SkinnedShadowShader
                    if registered.skinned_mesh
                    else self.ShadowShader
                )
            EndShadowMap()

    def RenderGBuffer(self, specularity, glossiness):
        # Render GBuffer
        BeginGBuffer(self.Gbuffer, self.Camera)
        self.CamView = rlGetMatrixModelview()
        self.CamProj = rlGetMatrixProjection()
        self.CamInvProj = MatrixInvert(self.CamProj)
        self.CamInvProjView = MatrixInvert(MatrixMultiply(self.CamView, self.CamProj))
        specularityPtr = ffi.new("float*")
        specularityPtr[0] = specularity
        glossinessPtr = ffi.new("float*")
        glossinessPtr[0] = glossiness
        SetShaderValue(
            self.BasicShader,
            self.BasicShaderSpecularity,
            specularityPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.BasicShader,
            self.BasicShaderGlossiness,
            glossinessPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.BasicShader,
            self.BasicShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.BasicShader,
            self.BasicShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.GridShader,
            self.GridShaderSpecularity,
            specularityPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.GridShader,
            self.GridShaderGlossiness,
            glossinessPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.GridShader,
            self.GridShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.GridShader,
            self.GridShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SkinnedBasicShader,
            self.SkinnedBasicShaderSpecularity,
            specularityPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SkinnedBasicShader,
            self.SkinnedBasicShaderGlossiness,
            glossinessPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SkinnedBasicShader,
            self.SkinnedBasicShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SkinnedBasicShader,
            self.SkinnedBasicShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        for registered in self.RegisteredModels:
            registered.Draw(
                self.SkinnedBasicShader if registered.skinned_mesh else self.GridShader
            )
        EndGBuffer(self.ScreenWidth, self.ScreenHeight)

    def RenderSSAOShadows(self):
        # Render SSAO and Shadows
        BeginTextureMode(self.SsaoFront)
        BeginShaderMode(self.SsaoShader)
        SetShaderValueTexture(
            self.SsaoShader, self.SsaoShaderGBufferNormal, self.Gbuffer.normal
        )
        SetShaderValueTexture(
            self.SsaoShader, self.SsaoShaderGBufferDepth, self.Gbuffer.depth
        )
        SetShaderValueMatrix(self.SsaoShader, self.SsaoShaderCamView, self.CamView)
        SetShaderValueMatrix(self.SsaoShader, self.SsaoShaderCamProj, self.CamProj)
        SetShaderValueMatrix(
            self.SsaoShader, self.SsaoShaderCamInvProj, self.CamInvProj
        )
        SetShaderValueMatrix(
            self.SsaoShader, self.SsaoShaderCamInvViewProj, self.CamInvProjView
        )
        for index, cascade in enumerate(self.ShadowCascades):
            SetShaderValueMatrix(
                self.SsaoShader,
                self.SsaoShaderLightViewProjs[index],
                cascade.view_projection,
            )
            SetShaderValueShadowMap(
                self.SsaoShader,
                self.SsaoShaderShadowMaps[index],
                cascade.shadow_map,
                SHADOW_TEXTURE_SLOT + index,
            )
        rlActiveTextureSlot(0)
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderShadowInvResolution,
            ffi.addressof(Vector2(1.0 / SHADOW_MAP_SIZE, 1.0 / SHADOW_MAP_SIZE)),
            SHADER_UNIFORM_VEC2,
        )
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderCascadeSplits,
            ffi.addressof(
                Vector3(*(float(cascade.split.far) for cascade in self.ShadowCascades))
            ),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderCascadeBlendStarts,
            ffi.addressof(
                Vector3(
                    *(
                        float(cascade.split.blend_start)
                        for cascade in self.ShadowCascades
                    )
                )
            ),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderCascadeNormalBiases,
            ffi.addressof(
                Vector3(
                    *(float(cascade.normal_bias) for cascade in self.ShadowCascades)
                )
            ),
            SHADER_UNIFORM_VEC3,
        )
        shadowDepthBiasPtr = ffi.new("float*")
        shadowDepthBiasPtr[0] = SHADOW_DEPTH_BIAS
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderShadowDepthBias,
            shadowDepthBiasPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.SsaoShader,
            self.SsaoShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        ClearBackground(WHITE)
        DrawTextureRec(
            self.SsaoFront.texture,
            Rectangle(
                0, 0, self.SsaoFront.texture.width, -self.SsaoFront.texture.height
            ),
            Vector2(0.0, 0.0),
            WHITE,
        )
        EndShaderMode()
        EndTextureMode()

    def RenderBlur(self):
        # Blur Horizontal
        BeginTextureMode(self.SsaoBack)
        BeginShaderMode(self.BlurShader)
        SetShaderValueTexture(
            self.BlurShader, self.BlurShaderGBufferNormal, self.Gbuffer.normal
        )
        SetShaderValueTexture(
            self.BlurShader, self.BlurShaderGBufferDepth, self.Gbuffer.depth
        )
        SetShaderValueTexture(
            self.BlurShader, self.BlurShaderInputTexture, self.SsaoFront.texture
        )
        SetShaderValueMatrix(
            self.BlurShader, self.BlurShaderCamInvProj, self.CamInvProj
        )
        SetShaderValue(
            self.BlurShader,
            self.BlurShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.BlurShader,
            self.BlurShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.BlurShader,
            self.BlurShaderInvTextureResolution,
            ffi.addressof(
                Vector2(
                    1.0 / self.SsaoFront.texture.width,
                    1.0 / self.SsaoFront.texture.height,
                )
            ),
            SHADER_UNIFORM_VEC2,
        )
        SetShaderValue(
            self.BlurShader,
            self.BlurShaderBlurDirection,
            ffi.addressof(Vector2(1.0, 0.0)),
            SHADER_UNIFORM_VEC2,
        )
        DrawTextureRec(
            self.SsaoBack.texture,
            Rectangle(0, 0, self.SsaoBack.texture.width, -self.SsaoBack.texture.height),
            Vector2(0, 0),
            WHITE,
        )
        EndShaderMode()
        EndTextureMode()

        # Blur Vertical
        BeginTextureMode(self.SsaoFront)
        BeginShaderMode(self.BlurShader)
        SetShaderValueTexture(
            self.BlurShader, self.BlurShaderInputTexture, self.SsaoBack.texture
        )
        SetShaderValue(
            self.BlurShader,
            self.BlurShaderBlurDirection,
            ffi.addressof(Vector2(0.0, 1.0)),
            SHADER_UNIFORM_VEC2,
        )
        DrawTextureRec(
            self.SsaoFront.texture,
            Rectangle(
                0, 0, self.SsaoFront.texture.width, -self.SsaoFront.texture.height
            ),
            Vector2(0, 0),
            WHITE,
        )
        EndShaderMode()
        EndTextureMode()

    def RenderLight(self):
        BeginTextureMode(self.Lighted)
        BeginShaderMode(self.LightingShader)
        sunStrengthPtr = ffi.new("float*")
        sunStrengthPtr[0] = self.SunStrength
        skyStrengthPtr = ffi.new("float*")
        skyStrengthPtr[0] = 0.15
        groundStrengthPtr = ffi.new("float*")
        groundStrengthPtr[0] = 0.1
        ambientStrengthPtr = ffi.new("float*")
        ambientStrengthPtr[0] = 1.0
        exposurePtr = ffi.new("float*")
        exposurePtr[0] = 0.9
        SetShaderValueTexture(
            self.LightingShader, self.LightingShaderGBufferColor, self.Gbuffer.color
        )
        SetShaderValueTexture(
            self.LightingShader, self.LightingShaderGBufferNormal, self.Gbuffer.normal
        )
        SetShaderValueTexture(
            self.LightingShader, self.LightingShaderGBufferDepth, self.Gbuffer.depth
        )
        SetShaderValueTexture(
            self.LightingShader, self.LightingShaderSSAO, self.SsaoFront.texture
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderCamPos,
            ffi.addressof(self.Camera.position),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValueMatrix(
            self.LightingShader, self.LightingShaderCamInvViewProj, self.CamInvProjView
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderLightDir,
            ffi.addressof(self.LightDir),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderSunColor,
            ffi.addressof(self.SunColor),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderSunStrength,
            sunStrengthPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderSkyColor,
            ffi.addressof(self.SkyColor),
            SHADER_UNIFORM_VEC3,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderSkyStrength,
            skyStrengthPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderGroundStrength,
            groundStrengthPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderAmbientStrength,
            ambientStrengthPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderExposure,
            exposurePtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderCamClipNear,
            self.ClipNearPtr,
            SHADER_UNIFORM_FLOAT,
        )
        SetShaderValue(
            self.LightingShader,
            self.LightingShaderCamClipFar,
            self.ClipFarPtr,
            SHADER_UNIFORM_FLOAT,
        )
        ClearBackground(RAYWHITE)
        rlEnableDepthMask()
        rlEnableDepthTest()
        DrawTextureRec(
            self.Gbuffer.color,
            Rectangle(0, 0, self.Gbuffer.color.width, -self.Gbuffer.color.height),
            Vector2(0, 0),
            WHITE,
        )
        EndShaderMode()
        rlDisableDepthTest()

    def RenderBloom(self):
        BeginShaderMode(self.BloomShader)
        DrawTextureRec(
            self.Lighted.texture,
            Rectangle(0, 0, self.Lighted.texture.width, -self.Lighted.texture.height),
            Vector2(0, 0),
            WHITE,
        )
        EndShaderMode()

    def RenderDebug(self, debug):
        rlEnableColorBlend()
        BeginMode3D(self.Camera)
        debug()
        EndMode3D()
        rlDisableColorBlend()
        EndTextureMode()

    def RenderFXAA(self):
        BeginShaderMode(self.FxaaShader)
        SetShaderValueTexture(
            self.FxaaShader, self.FxaaShaderInputTexture, self.Lighted.texture
        )
        SetShaderValue(
            self.FxaaShader,
            self.FxaaShaderInvTextureResolution,
            ffi.addressof(
                Vector2(
                    1.0 / self.Lighted.texture.width, 1.0 / self.Lighted.texture.height
                )
            ),
            SHADER_UNIFORM_VEC2,
        )
        DrawTexturePro(
            self.Lighted.texture,
            Rectangle(0, 0, self.Lighted.texture.width, -self.Lighted.texture.height),
            Rectangle(0, 0, GetScreenWidth(), GetScreenHeight()),
            Vector2(0, 0),
            0.0,
            WHITE,
        )
        EndShaderMode()

    def UnloadAll(self):
        UnloadRenderTexture(self.Lighted)
        UnloadRenderTexture(self.SsaoFront)
        UnloadRenderTexture(self.SsaoBack)
        UnloadGBuffer(self.Gbuffer)
        for cascade in self.ShadowCascades:
            UnloadShadowMap(cascade.shadow_map)
        for shader in self.LoadedShaders:
            UnloadShader(shader)

    def LoadShaders(self):
        self.ShadowShader = LoadShader("shadow.vs", "shadow.fs")
        self.LoadedShaders.append(self.ShadowShader)

        self.SkinnedShadowShader = LoadShader("skinnedShadow.vs", "shadow.fs")
        self.LoadedShaders.append(self.SkinnedShadowShader)

        self.SkinnedBasicShader = LoadShader("skinnedBasic.vs", "basic.fs")
        self.SkinnedBasicShaderSpecularity = GetShaderLocation(
            self.SkinnedBasicShader, b"specularity"
        )
        self.SkinnedBasicShaderGlossiness = GetShaderLocation(
            self.SkinnedBasicShader, b"glossiness"
        )
        self.SkinnedBasicShaderCamClipNear = GetShaderLocation(
            self.SkinnedBasicShader, b"camClipNear"
        )
        self.SkinnedBasicShaderCamClipFar = GetShaderLocation(
            self.SkinnedBasicShader, b"camClipFar"
        )
        self.LoadedShaders.append(self.SkinnedBasicShader)

        self.BasicShader = LoadShader("basic.vs", "basic.fs")
        self.BasicShaderSpecularity = GetShaderLocation(
            self.BasicShader, b"specularity"
        )
        self.BasicShaderGlossiness = GetShaderLocation(self.BasicShader, b"glossiness")
        self.BasicShaderCamClipNear = GetShaderLocation(
            self.BasicShader, b"camClipNear"
        )
        self.BasicShaderCamClipFar = GetShaderLocation(self.BasicShader, b"camClipFar")
        self.LoadedShaders.append(self.BasicShader)

        self.GridShader = LoadShader("grid.vs", "grid.fs")
        self.GridShaderSpecularity = GetShaderLocation(self.GridShader, b"specularity")
        self.GridShaderGlossiness = GetShaderLocation(self.GridShader, b"glossiness")
        self.GridShaderCamClipNear = GetShaderLocation(self.GridShader, b"camClipNear")
        self.GridShaderCamClipFar = GetShaderLocation(self.GridShader, b"camClipFar")
        self.LoadedShaders.append(self.GridShader)

        self.LightingShader = LoadShader("post.vs", "lighting.fs")
        self.LightingShaderGBufferColor = GetShaderLocation(
            self.LightingShader, b"gbufferColor"
        )
        self.LightingShaderGBufferNormal = GetShaderLocation(
            self.LightingShader, b"gbufferNormal"
        )
        self.LightingShaderGBufferDepth = GetShaderLocation(
            self.LightingShader, b"gbufferDepth"
        )
        self.LightingShaderSSAO = GetShaderLocation(self.LightingShader, b"ssao")
        self.LightingShaderCamPos = GetShaderLocation(self.LightingShader, b"camPos")
        self.LightingShaderCamInvViewProj = GetShaderLocation(
            self.LightingShader, b"camInvViewProj"
        )
        self.LightingShaderLightDir = GetShaderLocation(
            self.LightingShader, b"lightDir"
        )
        self.LightingShaderSunColor = GetShaderLocation(
            self.LightingShader, b"sunColor"
        )
        self.LightingShaderSunStrength = GetShaderLocation(
            self.LightingShader, b"sunStrength"
        )
        self.LightingShaderSkyColor = GetShaderLocation(
            self.LightingShader, b"skyColor"
        )
        self.LightingShaderSkyStrength = GetShaderLocation(
            self.LightingShader, b"skyStrength"
        )
        self.LightingShaderGroundStrength = GetShaderLocation(
            self.LightingShader, b"groundStrength"
        )
        self.LightingShaderAmbientStrength = GetShaderLocation(
            self.LightingShader, b"ambientStrength"
        )
        self.LightingShaderExposure = GetShaderLocation(
            self.LightingShader, b"exposure"
        )
        self.LightingShaderCamClipNear = GetShaderLocation(
            self.LightingShader, b"camClipNear"
        )
        self.LightingShaderCamClipFar = GetShaderLocation(
            self.LightingShader, b"camClipFar"
        )
        self.LoadedShaders.append(self.LightingShader)

        self.SsaoShader = LoadShader("post.vs", "ssao.fs")
        self.SsaoShaderGBufferNormal = GetShaderLocation(
            self.SsaoShader, b"gbufferNormal"
        )
        self.SsaoShaderGBufferDepth = GetShaderLocation(
            self.SsaoShader, b"gbufferDepth"
        )
        self.SsaoShaderCamView = GetShaderLocation(self.SsaoShader, b"camView")
        self.SsaoShaderCamProj = GetShaderLocation(self.SsaoShader, b"camProj")
        self.SsaoShaderCamInvProj = GetShaderLocation(self.SsaoShader, b"camInvProj")
        self.SsaoShaderCamInvViewProj = GetShaderLocation(
            self.SsaoShader, b"camInvViewProj"
        )
        self.SsaoShaderLightViewProjs = [
            GetShaderLocation(self.SsaoShader, f"lightViewProj{index}".encode())
            for index in range(SHADOW_CASCADE_COUNT)
        ]
        self.SsaoShaderShadowMaps = [
            GetShaderLocation(self.SsaoShader, f"shadowMap{index}".encode())
            for index in range(SHADOW_CASCADE_COUNT)
        ]
        self.SsaoShaderShadowInvResolution = GetShaderLocation(
            self.SsaoShader, b"shadowInvResolution"
        )
        self.SsaoShaderCascadeSplits = GetShaderLocation(
            self.SsaoShader, b"cascadeSplits"
        )
        self.SsaoShaderCascadeBlendStarts = GetShaderLocation(
            self.SsaoShader, b"cascadeBlendStarts"
        )
        self.SsaoShaderCascadeNormalBiases = GetShaderLocation(
            self.SsaoShader, b"cascadeNormalBiases"
        )
        self.SsaoShaderShadowDepthBias = GetShaderLocation(
            self.SsaoShader, b"shadowDepthBias"
        )
        self.SsaoShaderCamClipNear = GetShaderLocation(self.SsaoShader, b"camClipNear")
        self.SsaoShaderCamClipFar = GetShaderLocation(self.SsaoShader, b"camClipFar")
        self.LoadedShaders.append(self.SsaoShader)

        self.BlurShader = LoadShader("post.vs", "blur.fs")
        self.BlurShaderGBufferNormal = GetShaderLocation(
            self.BlurShader, b"gbufferNormal"
        )
        self.BlurShaderGBufferDepth = GetShaderLocation(
            self.BlurShader, b"gbufferDepth"
        )
        self.BlurShaderInputTexture = GetShaderLocation(
            self.BlurShader, b"inputTexture"
        )
        self.BlurShaderCamInvProj = GetShaderLocation(self.BlurShader, b"camInvProj")
        self.BlurShaderCamClipNear = GetShaderLocation(self.BlurShader, b"camClipNear")
        self.BlurShaderCamClipFar = GetShaderLocation(self.BlurShader, b"camClipFar")
        self.BlurShaderInvTextureResolution = GetShaderLocation(
            self.BlurShader, b"invTextureResolution"
        )
        self.BlurShaderBlurDirection = GetShaderLocation(
            self.BlurShader, b"blurDirection"
        )
        self.LoadedShaders.append(self.BlurShader)

        self.FxaaShader = LoadShader("post.vs", "fxaa.fs")
        self.FxaaShaderInputTexture = GetShaderLocation(
            self.FxaaShader, b"inputTexture"
        )
        self.FxaaShaderInvTextureResolution = GetShaderLocation(
            self.FxaaShader, b"invTextureResolution"
        )
        self.LoadedShaders.append(self.FxaaShader)

        self.BloomShader = LoadShader("post.vs", "bloom.fs")
        self.LoadedShaders.append(self.BloomShader)


# ----------------------------------------------------------------------------------
# Shadow Maps
# ----------------------------------------------------------------------------------
class ShadowLight:
    def __init__(self):
        self.target = Vector3Zero()
        self.position = Vector3Zero()
        self.up = Vector3(0.0, 1.0, 0.0)
        self.target = Vector3Zero()
        self.width = 0
        self.height = 0
        self.near = 0.0
        self.far = 1.0


def LoadShadowMap(width, height):
    target = RenderTexture()
    target.id = rlLoadFramebuffer()
    target.texture.width = width
    target.texture.height = height
    assert target.id != 0

    rlEnableFramebuffer(target.id)

    target.depth.id = rlLoadTextureDepth(width, height, False)
    target.depth.width = width
    target.depth.height = height
    target.depth.format = 19  # DEPTH_COMPONENT_24BIT?
    target.depth.mipmaps = 1
    rlFramebufferAttach(
        target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0
    )
    assert rlFramebufferComplete(target.id)

    rlDisableFramebuffer()

    return target


def UnloadShadowMap(target):
    if target.depth.id > 0:
        rlUnloadTexture(target.depth.id)
        target.depth.id = 0
    if target.id > 0:
        rlUnloadFramebuffer(target.id)
        target.id = 0


def BeginShadowMap(target, shadowLight):
    BeginTextureMode(target)
    ClearBackground(WHITE)

    rlDrawRenderBatchActive()  # Update and draw internal render batch

    rlMatrixMode(RL_PROJECTION)  # Switch to projection matrix
    rlPushMatrix()  # Save previous matrix, which contains the settings for the 2d ortho projection
    rlLoadIdentity()  # Reset current matrix (projection)

    rlOrtho(
        -shadowLight.width / 2,
        shadowLight.width / 2,
        -shadowLight.height / 2,
        shadowLight.height / 2,
        shadowLight.near,
        shadowLight.far,
    )

    rlMatrixMode(RL_MODELVIEW)  # Switch back to modelview matrix
    rlLoadIdentity()  # Reset current matrix (modelview)

    matView = MatrixLookAt(shadowLight.position, shadowLight.target, shadowLight.up)
    rlMultMatrixf(
        MatrixToFloatV(matView).v
    )  # Multiply modelview matrix by view matrix (camera)

    rlEnableDepthTest()  # Enable DEPTH_TEST for 3D


def EndShadowMap():
    rlDrawRenderBatchActive()  # Update and draw internal render batch

    rlMatrixMode(RL_PROJECTION)  # Switch to projection matrix
    rlPopMatrix()  # Restore previous matrix (projection) from matrix stack

    rlMatrixMode(RL_MODELVIEW)  # Switch back to modelview matrix
    rlLoadIdentity()  # Reset current matrix (modelview)

    rlDisableDepthTest()  # Disable DEPTH_TEST for 2D

    EndTextureMode()


def SetShaderValueShadowMap(shader, locIndex, target, textureSlot):
    if locIndex > -1:
        rlEnableShader(shader.id)
        slotPtr = ffi.new("int*")
        slotPtr[0] = textureSlot
        rlActiveTextureSlot(slotPtr[0])
        rlEnableTexture(target.depth.id)
        rlSetUniform(locIndex, slotPtr, SHADER_UNIFORM_INT, 1)


# ----------------------------------------------------------------------------------
# GBuffer
# ----------------------------------------------------------------------------------
class GBuffer:
    def __init__(self):
        self.id = 0  # OpenGL framebuffer object id
        self.color = Texture()  # Color buffer attachment texture
        self.normal = Texture()  # Normal buffer attachment texture
        self.depth = Texture()  # Depth buffer attachment texture


def LoadGBuffer(width, height):
    target = GBuffer()
    target.id = rlLoadFramebuffer()
    assert target.id

    rlEnableFramebuffer(target.id)

    target.color.id = rlLoadTexture(
        ffi.NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8, 1
    )
    target.color.width = width
    target.color.height = height
    target.color.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
    target.color.mipmaps = 1
    rlFramebufferAttach(
        target.id,
        target.color.id,
        RL_ATTACHMENT_COLOR_CHANNEL0,
        RL_ATTACHMENT_TEXTURE2D,
        0,
    )

    target.normal.id = rlLoadTexture(
        ffi.NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1
    )
    target.normal.width = width
    target.normal.height = height
    target.normal.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16
    target.normal.mipmaps = 1
    rlFramebufferAttach(
        target.id,
        target.normal.id,
        RL_ATTACHMENT_COLOR_CHANNEL1,
        RL_ATTACHMENT_TEXTURE2D,
        0,
    )

    target.depth.id = rlLoadTextureDepth(width, height, False)
    target.depth.width = width
    target.depth.height = height
    target.depth.format = 19  # DEPTH_COMPONENT_24BIT?
    target.depth.mipmaps = 1
    rlFramebufferAttach(
        target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0
    )

    assert rlFramebufferComplete(target.id)

    rlDisableFramebuffer()

    return target


def UnloadGBuffer(target):
    if target.id > 0:
        rlUnloadFramebuffer(target.id)


def BeginGBuffer(target, camera):
    rlDrawRenderBatchActive()  # Update and draw internal render batch

    rlEnableFramebuffer(target.id)  # Enable render target
    rlActiveDrawBuffers(2)

    # Set viewport and RLGL internal framebuffer size
    rlViewport(0, 0, target.color.width, target.color.height)
    rlSetFramebufferWidth(target.color.width)
    rlSetFramebufferHeight(target.color.height)

    ClearBackground(BLACK)

    rlMatrixMode(RL_PROJECTION)  # Switch to projection matrix
    rlPushMatrix()  # Save previous matrix, which contains the settings for the 2d ortho projection
    rlLoadIdentity()  # Reset current matrix (projection)

    aspect = float(target.color.width) / float(target.color.height)

    # NOTE: zNear and zFar values are important when computing depth buffer values
    if camera.projection == CAMERA_PERSPECTIVE:
        top = rlGetCullDistanceNear() * np.tan(camera.fovy * 0.5 * DEG2RAD)
        right = top * aspect
        rlFrustum(
            -right, right, -top, top, rlGetCullDistanceNear(), rlGetCullDistanceFar()
        )

    elif camera.projection == CAMERA_ORTHOGRAPHIC:
        top = camera.fovy / 2.0
        right = top * aspect
        rlOrtho(
            -right, right, -top, top, rlGetCullDistanceNear(), rlGetCullDistanceFar()
        )

    rlMatrixMode(RL_MODELVIEW)  # Switch back to modelview matrix
    rlLoadIdentity()  # Reset current matrix (modelview)

    # Setup Camera view
    matView = MatrixLookAt(camera.position, camera.target, camera.up)
    rlMultMatrixf(
        MatrixToFloatV(matView).v
    )  # Multiply modelview matrix by view matrix (camera)

    rlEnableDepthTest()  # Enable DEPTH_TEST for 3D


def EndGBuffer(windowWidth, windowHeight):
    rlDrawRenderBatchActive()  # Update and draw internal render batch

    rlDisableDepthTest()  # Disable DEPTH_TEST for 2D
    rlActiveDrawBuffers(1)
    rlDisableFramebuffer()  # Disable render target (fbo)

    rlMatrixMode(RL_PROJECTION)  # Switch to projection matrix
    rlPopMatrix()  # Restore previous matrix (projection) from matrix stack
    rlLoadIdentity()  # Reset current matrix (projection)
    rlOrtho(0, windowWidth, windowHeight, 0, 0.0, 1.0)

    rlMatrixMode(RL_MODELVIEW)  # Switch back to modelview matrix
    rlLoadIdentity()  # Reset current matrix (modelview)


# ----------------------------------------------------------------------------------
# Forward Render Pipeline (macOS fallback — no MRT/GBuffer/SSAO/Bloom)
# ----------------------------------------------------------------------------------
class ForwardRenderPipeline:
    """Simple forward rendering pipeline for macOS where the deferred pipeline
    (MRT, GBuffer, SSAO) does not work on Apple's deprecated OpenGL 4.1 Metal backend.
    Provides directional + hemisphere ambient lighting — sufficient for visual QA."""

    def __init__(self, camera):
        self.Camera = camera
        self.RegisteredModels = []
        self.LoadedShaders = []
        rlSetClipPlanes(0.01, 50.0)

        self.LightDir = Vector3Normalize(Vector3(0.35, -1.0, -0.35))

        shader_dir = os.path.join(utils.GetDirectory(__file__), "resources", "shaders")

        def _load(name):
            with open(os.path.join(shader_dir, name), "r") as f:
                return f.read()

        # Main forward shaders (GLSL 410)
        self.ForwardShader = LoadShaderFromMemory(
            utils.ToBytes(_load("forward.vs")), utils.ToBytes(_load("forward.fs"))
        )
        self.LoadedShaders.append(self.ForwardShader)

        self.SkinnedForwardShader = LoadShaderFromMemory(
            utils.ToBytes(_load("forwardSkinned.vs")),
            utils.ToBytes(_load("forward.fs")),
        )
        self.LoadedShaders.append(self.SkinnedForwardShader)

        # Shadow shader (planar projection onto Y=0, skinned models only)
        self.SkinnedShadowShader = LoadShaderFromMemory(
            utils.ToBytes(_load("forwardSkinnedShadow.vs")),
            utils.ToBytes(_load("forwardShadow.fs")),
        )
        self.SkinnedShadowLightDirLoc = GetShaderLocation(
            self.SkinnedShadowShader, b"lightDir"
        )
        self.LoadedShaders.append(self.SkinnedShadowShader)

    def RegisterModel(
        self,
        name,
        model,
        skinned_mesh,
        position=None,
        rotationAxis=None,
        rotationAngle=0.0,
        scale=None,
        color=RAYWHITE,
    ):
        if self.HasModel(model):
            print(f"Model {model} is already registered, skipping")
            return None

        registered = RegisteredModel(
            name=name,
            model=model,
            skinned_mesh=skinned_mesh,
            position=Vector3(0.0, 0.0, 0.0) if position is None else position,
            rotationAxis=(
                Vector3(0.0, 1.0, 0.0) if rotationAxis is None else rotationAxis
            ),
            rotationAngle=0.0 if rotationAngle is None else rotationAngle,
            scale=Vector3(1.0, 1.0, 1.0) if scale is None else scale,
            color=color,
        )

        self.RegisteredModels.append(registered)
        print(f"Registered model: {name} (skinned={skinned_mesh is not None})")
        return registered

    def UnregisterModel(self, model):
        target = next((m for m in self.RegisteredModels if m.model == model), None)
        if target is not None:
            self.RegisteredModels.remove(target)
            print(f"Unregistered model: {target.name}")
            return True
        print(f"Model not found for unregistration: {model}")

    def HasModel(self, model):
        return any(m.model == model for m in self.RegisteredModels)

    def Render(self, debug):
        ClearBackground(BLACK)
        BeginMode3D(self.Camera)

        # Main pass — opaque geometry with forward lighting
        for registered in self.RegisteredModels:
            shader = (
                self.SkinnedForwardShader
                if registered.skinned_mesh
                else self.ForwardShader
            )
            registered.Draw(shader)

        # Shadow pass — project skinned models onto Y=0 ground plane
        # lightDir uniform set once; mvp/boneMatrices are set by raylib in DrawModelEx
        SetShaderValue(
            self.SkinnedShadowShader,
            self.SkinnedShadowLightDirLoc,
            ffi.addressof(self.LightDir),
            SHADER_UNIFORM_VEC3,
        )
        rlEnableColorBlend()
        for registered in self.RegisteredModels:
            if registered.skinned_mesh:
                registered.Draw(self.SkinnedShadowShader)

        debug()
        EndMode3D()

    def UnloadAll(self):
        for shader in self.LoadedShaders:
            UnloadShader(shader)
