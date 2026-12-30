# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Tensor writer for incrementally feeding input values to a neural network."""

import torch
from ai4animation.Math import Tensor


class FeedTensor:
    def __init__(self, name, shape, backend=None):
        self.Name = name
        self.Pivot = 0
        self.Shape = [shape] if type(shape) is int else shape
        self.Fixed = list(self.Shape[:-1])
        self.Dims = self.Shape[-1]  # Dim should be last dimension of shape
        self.Flatten = len(self.Shape) - 1
        self.Data = Tensor.Zeros(shape, backend=backend)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def Verify(self, count):
        if self.Pivot + count > self.Dims:
            print(
                f"Attempting to feed more values than inputs available for tensor: {self.Name} ({self.Pivot + count} / {self.Dims})"
            )
            return False
        return True

    def Feed(self, values):
        values = Tensor.Flatten(values, start_dim=self.Flatten)
        count = values.shape[-1]
        if not self.Verify(count):
            return

        try:
            self.Data[..., self.Pivot : self.Pivot + count] = values
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(
                f"FeedTensor {self.Name} could not feed "
                f"{type(values).__name__} into {type(self.Data).__name__}."
            ) from error
        self.Pivot += count

    def FeedVector3(self, values, x=True, y=True, z=True):
        mask = []
        if x:
            mask.append(0)
        if y:
            mask.append(1)
        if z:
            mask.append(2)
        values = values[..., mask]
        self.Feed(values)

    def FeedXZ(self, values):
        self.FeedVector3(values, x=True, y=False, z=True)

    def GetTensor(self):
        if self.Pivot < self.Dims:
            print(
                f"Did not feed all inputs for tensor: {self.Name} ({self.Pivot} / {self.Dims})"
            )
        # return Tensor.ToDevice(torch.tensor(self.Data, dtype=torch.float32))
        return Tensor.ToDevice(torch.as_tensor(self.Data, dtype=torch.float32))
