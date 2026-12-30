<div align="center">

# AI4AnimationPy

**Train, run, and visualize neural character animation in Python.**

Developed by [Paul Starke](https://github.com/paulstarke) and [Sebastian Starke](https://github.com/sebastianstarke).

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](#installation)
[![Documentation](https://img.shields.io/badge/Docs-GitHub%20Pages-blue?logo=github)](https://facebookresearch.github.io/ai4animationpy/)

[Installation](#installation) · [Quick start](#quick-start) · [Demos](#interactive-demos) · [Documentation](#documentation)

<a href="https://youtu.be/LKl7MzFENUs"><img src="Media/Thumbnail.png" width="100%" alt="Watch the AI4AnimationPy demo video"></a>

</div>

AI4AnimationPy brings motion capture processing, neural network training, and interactive character animation into one Python workflow. It builds on [AI4Animation](https://github.com/sebastianstarke/AI4Animation) and runs with NumPy and PyTorch, without requiring Unity.

## Installation

**Prerequisites:** Install Conda and make sure `conda --version` works in your terminal. On Windows, use **Git Bash**, not the `bash.exe` that launches WSL. No WSL distribution is needed.

Open **Git Bash** on Windows (or Bash on Linux/macOS), change to the repository root, and run:

```text
bash ./Install.sh <env-name>
```

Replace `<env-name>` with the Conda environment name you want, without the angle brackets. For example:

```bash
bash ./Install.sh ai4a
conda activate ai4a
```

[Install.sh](Install.sh) creates the environment with **Python 3.12.13** if it doesn’t exist. It reuses an existing environment only if that environment already has that exact Python version. It installs the project in editable mode so local source changes are picked up without reinstalling. The Windows installer defaults to CUDA 12.8 PyTorch wheels; set `AI4A_TORCH_INDEX_URL` before running it to select a different PyTorch wheel index. Linux and macOS use the default PyTorch packages and are not actively supported by the core team.

> [!TIP]
> If Command Prompt says **“Windows Subsystem for Linux has no installed distributions”**, Windows found the WSL launcher, not Git Bash. Open Git Bash directly, or call its `bash.exe` by full path. Use the path on your machine; for example:
>
> ```cmd
> "C:\Program Files\Git\bin\bash.exe" ./Install.sh ai4a
> ```
>
> If Git Bash isn’t set up to run `conda activate`, activate the environment from an Anaconda Prompt after installation.

Verify the install from the activated environment. The printed path should point to this checkout:

```bash
python -c "import ai4animation; print(ai4animation.__file__)"
```

## Quick start

Open an interactive demo from the repository root:

```bash
python Demos/Locomotion/Biped/Program.py
```

To try character navigation, run the Authoring demo and click the floor to set a destination. Use the style buttons at the top to change how the character moves.

```bash
python Demos/Authoring/Program.py
```

## Interactive demos

| Biped locomotion | Quadruped locomotion |
| --- | --- |
| [![Stylized biped locomotion](Media/Biped_Locomotion.gif)](Demos/Locomotion/Biped/Program.py) | [![Interactive quadruped locomotion](Media/Quadruped_Locomotion.gif)](Demos/Locomotion/Quadruped/Program.py) |
| Style100-trained locomotion with selectable movement styles. | Interactive gait transitions and action poses. |

| Motion editor | Inverse kinematics |
| --- | --- |
| [![Motion editor preview](Media/MotionEditor.gif)](Demos/MotionEditor/Program.py) | [![Real-time inverse kinematics](Media/IK.gif)](Demos/InverseKinematics/Program.py) |
| Browse animation clips and inspect motion features. | Explore real-time FABRIK with draggable targets. |

[View all demos](https://facebookresearch.github.io/ai4animationpy/tutorials/demos/) · [Play the web demos](https://paulstarke-ai4animationpy.hf.space/)

## What’s included

- **Animation:** skeletal transforms, forward and inverse kinematics, motion mirroring, foot contacts, root trajectories, and collider-aware ground navigation.
- **Learning:** reusable neural network components and training tools, including autoencoders and codebook matching.
- **Visualization:** skinned mesh rendering, configurable cameras, and interactive animation tools.
- **Execution modes:** Standalone opens an interactive window; Headless updates without rendering; Manual lets your code drive the update loop.

<img src="Media/Architecture.png" width="100%" alt="AI4AnimationPy architecture overview">

## Motion capture import

Import GLB, FBX, or BVH motion and save it as `.npz` for use in the framework:

```python
from ai4animation import Motion

motion = Motion.LoadFromGLB("character.glb")
motion.SaveToNPZ("character.npz")
```

Convert a directory of motion files with the CLI installed by `Install.sh`:

```bash
convert path/to/motions --output_dir path/to/output
```

<details>
<summary>Public motion capture datasets</summary>

| Dataset | Character | Download |
| --- | --- | --- |
| [Cranberry](https://github.com/sebastianstarke/AI4Animation) | Cranberry | [FBX & GLB](https://starke-consult.de/AI4Animation/SIGGRAPH_2024/Cranberry_Dataset.zip) |
| [100Style retargeted](https://github.com/orangeduck/100style-retarget) | Geno | [BVH](https://theorangeduck.com/media/uploads/Geno/100style-retarget/bvh.zip) / [FBX](https://theorangeduck.com/media/uploads/Geno/100style-retarget/fbx.zip) |
| [LaFan](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | Ubisoft LaFan | [BVH](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/lafan1/lafan1.zip) |
| [LaFan resolved](https://github.com/orangeduck/lafan1-resolved) | Geno | [BVH](https://theorangeduck.com/media/uploads/Geno/lafan1-resolved/bvh.zip) / [FBX](https://theorangeduck.com/media/uploads/Geno/lafan1-resolved/fbx.zip) |
| [ZeroEggs retargeted](https://github.com/orangeduck/zeroeggs-retarget) | Geno | [BVH](https://theorangeduck.com/media/uploads/Geno/zeroeggs-retarget/bvh.zip) / [FBX](https://theorangeduck.com/media/uploads/Geno/zeroeggs-retarget/fbx.zip) |
| [Motorica retargeted](https://github.com/orangeduck/motorica-retarget) | Geno | [BVH](https://theorangeduck.com/media/uploads/Geno/motorica-retarget/bvh.zip) / [FBX](https://theorangeduck.com/media/uploads/Geno/motorica-retarget/fbx.zip) |
| [NSM](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_Asia_2019) | Anubis | [Motion capture](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_Asia_2019/MotionCapture.zip) |
| [MANN](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_2018) | Dog | [Motion capture](https://github.com/sebastianstarke/AI4Animation/tree/master/AI4Animation/SIGGRAPH_2018/MotionCapture.zip) |

</details>

## Documentation

[Full documentation](https://facebookresearch.github.io/ai4animationpy/) · [Installation guide](https://facebookresearch.github.io/ai4animationpy/getting-started/installation/) · [Quick start guide](https://facebookresearch.github.io/ai4animationpy/getting-started/quickstart/) · [Architecture](https://facebookresearch.github.io/ai4animationpy/architecture/overview/) · [API reference](https://facebookresearch.github.io/ai4animationpy/api/actor/)

## License

AI4AnimationPy is licensed under [CC BY-NC 4.0](LICENSE).
