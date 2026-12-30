# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import torch
import torch.nn as nn
from ai4animation.AI.Library import Defaults, Losses
from ai4animation.AI.Library.Blocks import LinearBlock
from ai4animation.AI.Library.Statistics import RunningStatistics


class Model(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dim,
        dropout=Defaults.Dropout,
        activation=Defaults.Activation,
    ):
        super(Model, self).__init__()

        self.InputStatistics = RunningStatistics(input_dim)
        self.OutputStatistics = RunningStatistics(output_dim)

        self.Layers = LinearBlock(
            input_dim, output_dim, hidden_dim, dropout, activation
        )

    def input_dim(self):
        return self.Layers.L1.InputSize

    def output_dim(self):
        return self.Layers.L3.OutputSize

    def forward(self, x):
        z = self.InputStatistics.Normalize(x)
        z = self.Layers(z)
        y = self.OutputStatistics.Denormalize(z)
        return y

    def add_noise(self, values, amount, std=None):
        if amount == 0.0:
            return values
        sample_scale = values.new_empty(
            (values.shape[0], *([1] * (values.ndim - 1)))
        ).uniform_()
        feature_scale = torch.rand_like(values)
        noise = amount * sample_scale * feature_scale * torch.randn_like(values)
        return values + noise if std is None else values + std * noise

    def learn(
        self,
        input,
        output,
        update_statistics,
        corruption=0.0,
        corruption_mask=None,
    ):
        """Learn from a batch; True entries in corruption_mask allow input noise."""
        if not 0.0 <= corruption <= 1.0:
            raise ValueError("corruption must be between 0 and 1")
        if update_statistics:
            self.InputStatistics.Update(input)
            self.OutputStatistics.Update(output)

        corrupted_input = self.add_noise(
            input,
            corruption,
            self.InputStatistics.GetStd(),
        )
        if corruption_mask is not None and corruption != 0.0:
            corrupted_input = torch.where(corruption_mask, corrupted_input, input)
        input = self.InputStatistics.Normalize(corrupted_input)
        output = self.OutputStatistics.Normalize(output)
        prediction = self.Layers(input)

        loss = Losses.MSE(prediction, output)

        return {"Y": self.OutputStatistics.Denormalize(prediction)}, {"MSE Loss": loss}
