# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import torch.nn as nn
from ai4animation.AI.Library import Defaults, Losses
from ai4animation.AI.Library.Blocks import LinearBlock
from ai4animation.AI.Library.Statistics import RunningStatistics


class Model(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        latent_dim,
        hidden_dim,
        dropout=Defaults.Dropout,
        activation=Defaults.Activation,
    ):
        super(Model, self).__init__()

        self.InputStatistics = RunningStatistics(input_dim)
        self.OutputStatistics = RunningStatistics(output_dim)

        self.Encoder = LinearBlock(
            input_dim, latent_dim, hidden_dim, dropout, activation
        )
        self.Decoder = LinearBlock(
            latent_dim, output_dim, hidden_dim, dropout, activation
        )

    def input_dim(self):
        return self.Encoder.L1.InputSize

    def output_dim(self):
        return self.Encoder.L3.OutputSize

    def embedding_dim(self):
        return self.Decoder.L1.InputSize

    def forward(self, x):
        x = self.InputStatistics.Normalize(x)
        z = self.Encoder(x)
        z = self.Decoder(z)
        y = self.OutputStatistics.Denormalize(z)
        return y

    def learn(self, inputs, outputs, update_statistics):
        if update_statistics:
            self.InputStatistics.Update(inputs)
            self.OutputStatistics.Update(outputs)

        features = self.InputStatistics.Normalize(inputs)
        embedding = self.Encoder(features)
        prediction = self.Decoder(embedding)

        loss = Losses.MSE(prediction, self.OutputStatistics.Normalize(outputs))

        reconstruction = self.OutputStatistics.Denormalize(prediction)
        return {"Y": reconstruction, "Z": embedding}, {"MSE Loss": loss}
