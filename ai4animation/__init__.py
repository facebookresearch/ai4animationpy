# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""ai4animation: A Python library for neural character animation."""

import sys

__version__ = "1.0.0"

# Subpackages (import modules/packages, not classes yet to avoid circular imports)
# Core utility modules (no dependencies on other package modules)

# Core classes
from . import AI, Animation, Components, Data, Math, Modules, Physics, Time, Utility

# AI modules
from .AI import DataSampler, FeedTensor, Generators, NeuralNetwork, Plotting, ReadTensor
from .AI.Library import Losses
from .AI.Library.Statistics import RunningStatistics
from .AI.Models import (
    AE,
    Autoencoder,
    CategoricalEncoderDecoder,
    CxM,
    MultiLayerPerceptron,
    PeriodicAutoencoder,
    QuantizedAutoencoder,
    SequentialMLP,
)
from .AI.Optimizers.AdamWR import AdamW, CyclicScheduler
from .AI.Optimizers.CosineAnnealingOptimizer import CosineAnnealingOptimizer

# Core classes (imported after subpackages to avoid circular dependencies)
from .AI4Animation import AI4Animation
from .Animation import Navigation

# IK classes
from .Animation.FABRIK import FABRIK
from .Animation.Hierarchy import Hierarchy
from .Animation.PID import PID
from .Animation.Skeleton import Skeleton
from .Animation.TimeSeries import TimeSeries
from .AssetManager import AssetManager

# Component classes
from .Components.Actor import Actor
from .Components.Collider import Collider
from .Components.Colliders import BoxCollider, SphereCollider, TerrainCollider
from .Components.Component import Component
from .Components.MeshRenderer import MeshRenderer
from .Components.MotionEditor import MotionEditor
from .Components.Sensor import Sensor
from .Components.Sensors import HeightMapSensor, VoxelSensor
from .Components.Terrain import Terrain
from .Data.Dataset import Dataset

# Import classes
from .Data.GLBImporter import GLB

# Animation classes
from .Data.Motion import Motion
from .Entity import Entity

# Math classes - re-export for convenience
from .Math import Quaternion, Rotation, Spline, Tensor, Transform, Vector3
from .Modules.ClassificationModule import ClassificationModule
from .Modules.ContactModule import ContactModule
from .Modules.GuidanceModule import GuidanceModule
from .Modules.MirrorModule import MirrorModule
from .Modules.Module import Module
from .Modules.MotionModule import MotionModule
from .Modules.RootModule import RootModule
from .Physics import CollisionLayers
from .Profiler import Profiler
from .Scene import Scene

# Keep historical imports and pickle paths bound to the relocated module objects.
IK = Animation
Import = Data
Export = Data
sys.modules[f"{__name__}.IK"] = IK
sys.modules[f"{__name__}.IK.FABRIK"] = Animation.FABRIK
sys.modules[f"{__name__}.Import"] = Import
sys.modules[f"{__name__}.Export"] = Export
for _name in (
    "BatchConverter",
    "BVHImporter",
    "FBXImporter",
    "GLBImporter",
    "ModelImporter",
):
    sys.modules[f"{__name__}.Import.{_name}"] = getattr(Data, _name)
sys.modules[f"{__name__}.Export.GLBExporter"] = Data.GLBExporter
for _name in Modules.__all__:
    _module = getattr(Modules, _name)
    setattr(Animation, _name, _module)
    sys.modules[f"{__name__}.Animation.{_name}"] = _module
for _name in ("Dataset", "Motion"):
    _module = getattr(Data, _name)
    setattr(Animation, _name, _module)
    sys.modules[f"{__name__}.Animation.{_name}"] = _module
del _name, _module

# Define what gets exported
__all__ = [
    # Version
    "__version__",
    # Core
    "AI4Animation",
    "Scene",
    "Entity",
    "Dataset",
    "FeedTensor",
    "ReadTensor",
    "Time",
    "Utility",
    "Profiler",
    "AssetManager",
    "CollisionLayers",
    # Subpackages
    "Math",
    "Animation",
    "Data",
    "Modules",
    "AI",
    "IK",
    "Import",
    "Components",
    # Core
    "Physics",
    # Animation
    "Motion",
    "Hierarchy",
    "Skeleton",
    "TimeSeries",
    "Module",
    "RootModule",
    "MotionModule",
    "MirrorModule",
    "ContactModule",
    "ClassificationModule",
    "GuidanceModule",
    "PID",
    "Navigation",
    # Components
    "Component",
    "Collider",
    "BoxCollider",
    "SphereCollider",
    "TerrainCollider",
    "Actor",
    "MotionEditor",
    "MeshRenderer",
    "Sensor",
    "HeightMapSensor",
    "VoxelSensor",
    "Terrain",
    # IK
    "FABRIK",
    # Import
    "GLB",
    # AI
    "NeuralNetwork",
    "DataSampler",
    "Generators",
    "Plotting",
    "RunningStatistics",
    "Autoencoder",
    "CategoricalEncoderDecoder",
    "SequentialMLP",
    "CxM",
    "MultiLayerPerceptron",
    "PeriodicAutoencoder",
    "QuantizedAutoencoder",
    "AdamW",
    "CyclicScheduler",
    "CosineAnnealingOptimizer",
    "Losses",
    # Math
    "Tensor",
    "Transform",
    "Vector3",
    "Rotation",
    "Quaternion",
    "Spline",
]
