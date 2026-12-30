# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import ClassVar

import torch
from ai4animation.Math import Tensor


@dataclass(frozen=True)
class ModelDiagnostics:
    Backend: str
    Devices: tuple[str, ...] = ()
    DataTypes: tuple[str, ...] = ()
    Parameters: int | None = None
    TensorBytes: int | None = None
    Training: bool = False


class NeuralNetwork:
    """Run inference through a model backend without changing its input or output types."""

    loadedModels: ClassVar[set["NeuralNetwork"]] = set()

    def __init__(
        self,
        runner: Callable[..., object],
        torchModel: torch.nn.Module | None = None,
        name: str | None = None,
    ):
        self.Name = name or (
            type(torchModel).__name__ if torchModel is not None else "Neural Network"
        )
        self.runner: Callable[..., object] | None = runner
        self.torchModel = torchModel
        self.loadedModels.add(self)

    @classmethod
    def GetLoadedModels(cls) -> frozenset["NeuralNetwork"]:
        """Return a snapshot of the model wrappers retained by this process."""
        return frozenset(cls.loadedModels)

    def UnloadModel(self) -> None:
        """Release this wrapper's model references and remove it from the registry."""
        self.runner = None
        self.torchModel = None
        self.loadedModels.discard(self)

    @staticmethod
    def FindLatestCheckpoint(folder: str | Path, words: Iterable[str] = ()) -> Path:
        """Find the newest .pt file whose name contains every word, ignoring case."""
        folder = Path(folder)
        keywords = tuple(word.casefold() for word in words)
        checkpoints = []
        for path in folder.glob("*.pt"):
            name = path.stem.casefold()
            if not all(word in name for word in keywords) or not path.is_file():
                continue
            epoch = path.stem.rpartition("_E")[2].partition("_")[0]
            checkpoints.append(
                (path.stat().st_mtime_ns, int(epoch) if epoch.isdecimal() else -1, path)
            )
        if not checkpoints:
            raise FileNotFoundError(
                f"No .pt checkpoint matching {keywords!r} in {folder}"
            )
        return max(checkpoints)[2]

    @classmethod
    def LoadModel(
        cls,
        checkpoint: str | Path,
        trusted: bool = False,
        useConfiguredDevice: bool = True,
        mapLocation=None,
        pickleModule=None,
        evalMode: bool = True,
    ) -> "NeuralNetwork":
        """Load a local PyTorch file saved as a full module, not a state dict.

        By default the checkpoint is read on CPU, moved to the configured
        device, and set to eval mode. Without that move, the checkpoint's
        original device is preserved unless mapLocation is supplied.

        Set trusted=True only for a checkpoint you trust: loading a full module
        unpickles the file and can execute code.
        """
        path = Path(checkpoint)
        if path.suffix.casefold() not in {".pt", ".pth"}:
            raise ValueError(
                f"Unsupported model format for {path}; expected .pt or .pth"
            )
        if not trusted:
            raise ValueError("Loading a full PyTorch module requires trusted=True")
        if mapLocation is None and useConfiguredDevice:
            mapLocation = "cpu"
        model = torch.load(
            path,
            map_location=mapLocation,
            pickle_module=pickleModule,
            weights_only=False,
        )
        if not isinstance(model, torch.nn.Module):
            raise TypeError(f"Expected a saved torch.nn.Module in {path}")
        if useConfiguredDevice:
            model = Tensor.ToDevice(model)
        if evalMode:
            model.eval()

        @torch.no_grad()
        def run(*inputs, **options):
            return model(*inputs, **options)

        return cls(run, torchModel=model, name=path.name)

    def GetDiagnostics(self) -> ModelDiagnostics:
        """Inspect tensor metadata without transferring data or running inference."""
        model = self.torchModel
        if model is None:
            return ModelDiagnostics(Backend="Custom")

        parameters = tuple(
            tensor
            for tensor in model.parameters()
            if not torch.nn.parameter.is_lazy(tensor)
        )
        devices = set()
        dataTypes = set()
        tensorBytes = 0
        for tensor in chain(parameters, model.buffers()):
            if torch.nn.parameter.is_lazy(tensor):
                continue
            devices.add(str(tensor.device))
            dataTypes.add(str(tensor.dtype).removeprefix("torch."))
            tensorBytes += tensor.numel() * tensor.element_size()
        return ModelDiagnostics(
            Backend="PyTorch",
            Devices=tuple(sorted(devices)),
            DataTypes=tuple(sorted(dataTypes)),
            Parameters=sum(tensor.numel() for tensor in parameters),
            TensorBytes=tensorBytes,
            Training=model.training,
        )

    @property
    def TorchModel(self) -> torch.nn.Module:
        """Access PyTorch-only metadata or methods when Run is not enough."""
        model = self.torchModel
        if model is None:
            if self.runner is None:
                raise RuntimeError("This network has been unloaded")
            raise TypeError("This network does not have a PyTorch model")
        return model

    def Run(self, *inputs, **options):
        runner = self.runner
        if runner is None:
            raise RuntimeError("This network has been unloaded")
        return runner(*inputs, **options)
