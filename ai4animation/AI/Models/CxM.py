# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import pickle

import numpy as np
import torch
import torch.nn as nn
from ai4animation.AI.Library import Losses
from ai4animation.AI.Library.Blocks import FiLMLinearBlock, LinearBlock, SpaceTimeBlock
from ai4animation.AI.Library.Layers import CodebookLayer
from ai4animation.AI.Library.Statistics import RunningStatistics
from ai4animation.AI.Models import CategoricalEncoderDecoder, MultiLayerPerceptron
from sklearn.decomposition import PCA


def plot_pca(ax, tensor, title, labels=None):
    """tensor: [B, D] torch tensor of probs or codes."""
    ax.clear()
    X = tensor.detach().cpu().numpy()
    if X.shape[1] < 2:
        return
    X2 = PCA(n_components=2).fit_transform(X)
    if labels is None:
        ax.scatter(X2[:, 0], X2[:, 1], s=8, alpha=0.6)
    else:
        labels = np.asarray(labels)
        for c in np.unique(labels):
            m = labels == c
            ax.scatter(X2[m, 0], X2[m, 1], s=8, alpha=0.6, label=f"cls {c}")
        ax.legend(fontsize=7, loc="best")
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")


# Codebook Matching Model
class Model(nn.Module):
    def __init__(
        self,
        prior,
        sampler,
        legacy_sampling=False,
    ):
        super(Model, self).__init__()
        self.Prior = prior
        self.Sampler = sampler
        self.LegacySampling = legacy_sampling

    def input_dim(self):
        return self.Sampler.input_dim()

    def forward(self, x, iterations=1, sample=False):
        if getattr(self, "LegacySampling", False):
            sample = _legacy_noise(x, self.Sampler, sample)
        return self.Prior(self.Sampler(x, iterations, sample))

    def learn(self, input, output, update_statistics):
        prior_result, prior_loss = self.Prior.learn(output, update_statistics)
        sampler_result, sampler_loss = self.Sampler.learn(
            input, prior_result["Z"], update_statistics
        )
        result = prior_result | sampler_result
        loss = prior_loss | sampler_loss
        return result, loss


# Codebook Matching Prior
class Prior(nn.Module):
    def __init__(self, encoder, decoder, codebook):
        super(Prior, self).__init__()
        self.FeatureStatistics = RunningStatistics(decoder.output_dim())
        self.Encoder = encoder
        self.Decoder = decoder
        self.Codebook = codebook

    def forward(self, codes):
        y = self.decode(codes)
        y = self.FeatureStatistics.Denormalize(y)
        return y

    def target(self, y):
        y = self.FeatureStatistics.Normalize(y)
        z = self.encode(y)
        return z

    def encode(self, x):
        return self.Encoder(x)

    def decode(self, x):
        return self.Decoder(x)

    def reconstruct(self, y, sample):
        y = self.FeatureStatistics.Normalize(y)
        z = self.encode(y)
        c = self.Codebook(z, sample=sample)
        y = self.decode(c)
        y = self.FeatureStatistics.Denormalize(y)
        return y

    def learn(self, features, update_statistics):
        if update_statistics:
            self.FeatureStatistics.Update(features)
        features = self.FeatureStatistics.Normalize(features)
        logits = self.encode(features)
        codes = self.Codebook(logits, sample=True)
        probs = self.Codebook(logits, sample=False)

        # # probs: [B, Channels * Classes]  -- per-sample softmax already from Codebook
        # B = probs.shape[0]
        # p = probs.reshape(B, self.Codebook.Channels, self.Codebook.Classes)
        # eps = 1e-8

        # # 1) Coverage: average over batch should be uniform per channel
        # avg_probs = p.mean(dim=0)                                  # [Ch, Cl]
        # uniform   = torch.full_like(avg_probs, 1.0 / self.Codebook.Classes)
        # # KL(avg || uniform) == log(K) - H(avg). Minimizing == maximizing H(avg).
        # coverage_loss = (avg_probs * (avg_probs.add(eps).log() -
        #                             uniform.log())).sum(-1).mean()

        # # 2) Sharpness: each sample should commit to one class per channel
        # sample_entropy = -(p * p.add(eps).log()).sum(-1).mean()  # mean over B, Ch

        pred = self.decode(codes)
        result = {
            "Z": logits,
            "P": probs,
            "C": codes,
            "Y": self.FeatureStatistics.Denormalize(pred),
        }
        loss = {
            "Reconstruction Loss": Losses.MSE(pred, features),
            # "Coverage Loss":  0.1  * coverage_loss,
            # "Sharpness Loss": 0.01 * sample_entropy,
        }
        return result, loss


# Codebook Matching Sampler
class Sampler(nn.Module):
    def __init__(self, estimator, denoiser, codebook):
        super(Sampler, self).__init__()
        self.FeatureStatistics = RunningStatistics(estimator.input_dim())
        self.Estimator = estimator
        self.Denoiser = denoiser
        self.Codebook = codebook

    def input_dim(self):
        return self.Estimator.input_dim()

    def forward(self, x, iterations=1, sample=False):
        x = self.FeatureStatistics.Normalize(x)
        z = self.estimate(x)
        c = self.Codebook(z, sample=sample)
        for _ in range(iterations):
            c = self.Codebook(self.denoise(c, x), sample=False)
        return c

    def estimate(self, x):
        return self.Estimator(x)

    def denoise(self, z, x):
        return self.Denoiser(torch.cat((z, x), -1))

    def learn(self, features, targets, update_statistics, noise=None):
        if update_statistics:
            self.FeatureStatistics.Update(features)
        if noise is not None:
            features += (
                torch.randn_like(features) * noise * self.FeatureStatistics.GetStd()
            )
        features = self.FeatureStatistics.Normalize(features)

        target_codes = self.Codebook(targets, sample=False)
        noised_codes = self.Codebook(targets, sample=True)

        # Estimate
        estimate_codes = self.Codebook(self.estimate(features), sample=False)

        # Denoise
        U = torch.rand(1, device=features.device)
        seed = (1 - U) * target_codes + U * noised_codes
        denoised_codes = self.Codebook(self.denoise(seed, features), sample=False)

        result = {}
        loss = {
            "Matching Loss": Losses.MSE(estimate_codes, target_codes),
            "Denoising Loss": Losses.MSE(denoised_codes, target_codes),
        }

        return result, loss


####################################################################################################
####################################################################################################
####################################################################################################
# Priors
####################################################################################################
####################################################################################################
####################################################################################################
class VanillaPrior(Prior):
    def __init__(
        self,
        feature_dim,
        encoder_dim,
        decoder_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(VanillaPrior, self).__init__(
            encoder=LinearBlock(
                feature_dim,
                codebook_channels * codebook_classes,
                encoder_dim,
                dropout,
            ),
            decoder=LinearBlock(
                codebook_channels * codebook_classes,
                feature_dim,
                decoder_dim,
                dropout,
            ),
            codebook=CodebookLayer(codebook_channels, codebook_classes),
        )


class MotionPrior(Prior):
    def __init__(
        self,
        sequence_length,
        feature_dim,
        encoder_dim,
        decoder_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(MotionPrior, self).__init__(
            encoder=SpaceTimeBlock(
                feature_dim,
                codebook_channels * codebook_classes,
                encoder_dim,
                sequence_length,
                1,
                dropout,
            ),
            decoder=FiLMLinearBlock(
                codebook_channels * codebook_classes,
                feature_dim,
                decoder_dim,
                1,
                dropout,
            ),
            codebook=CodebookLayer(codebook_channels, codebook_classes),
        )

        self.SequenceLength = sequence_length

        self.TimeStatistics = RunningStatistics(1)
        for _ in range(100):
            self.TimeStatistics.Update(self.timing())

    def timing(self, device=None):
        if device is not None:
            t = torch.linspace(0.0, 1.0, self.SequenceLength, device=device)
        else:
            t = torch.linspace(0.0, 1.0, self.SequenceLength)
        return t.reshape(-1, 1)

    def encode(self, x):
        return self.Encoder(x).squeeze(-2)

    def decode(self, x):
        x = x.unsqueeze(1).repeat(1, self.SequenceLength, 1)
        t = self.TimeStatistics.Normalize(self.timing(x.device))
        t = t.reshape(1, -1, 1).repeat(x.shape[0], 1, 1)
        return self.Decoder(x, t)


####################################################################################################
####################################################################################################
####################################################################################################
# Samplers
####################################################################################################
####################################################################################################
####################################################################################################
class VanillaSampler(Sampler):
    def __init__(
        self,
        feature_dim,
        estimator_dim,
        denoiser_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(VanillaSampler, self).__init__(
            estimator=LinearBlock(
                feature_dim,
                codebook_channels * codebook_classes,
                estimator_dim,
                dropout,
            ),
            denoiser=LinearBlock(
                codebook_channels * codebook_classes + feature_dim,
                codebook_channels * codebook_classes,
                denoiser_dim,
                dropout,
            ),
            codebook=CodebookLayer(codebook_channels, codebook_classes),
        )


class MotionSampler(Sampler):
    def __init__(
        self,
        feature_dim,
        estimator_dim,
        denoiser_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(MotionSampler, self).__init__(
            estimator=CategoricalEncoderDecoder.Model(
                feature_dim,
                codebook_channels * codebook_classes,
                estimator_dim,
                estimator_dim,
                codebook_channels,
                codebook_classes,
                dropout,
            ),
            denoiser=LinearBlock(
                codebook_channels * codebook_classes + feature_dim,
                codebook_channels * codebook_classes,
                denoiser_dim,
                dropout,
            ),
            codebook=CodebookLayer(codebook_channels, codebook_classes),
        )


####################################################################################################
####################################################################################################
####################################################################################################
# Models
####################################################################################################
####################################################################################################
####################################################################################################
# Input: [Batch, InputDim]
# Output: [Batch, OutputDim]
class VanillaModel(Model):
    def __init__(
        self,
        input_dim,
        output_dim,
        encoder_dim,
        decoder_dim,
        estimator_dim,
        denoiser_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(VanillaModel, self).__init__(
            prior=VanillaPrior(
                output_dim,
                encoder_dim,
                decoder_dim,
                codebook_channels,
                codebook_classes,
                dropout,
            ),
            sampler=VanillaSampler(
                input_dim,
                estimator_dim,
                denoiser_dim,
                codebook_channels,
                codebook_classes,
                dropout,
            ),
        )


# Input: [Batch, InputDim]
# Output: [Batch, Sequence, OutputDim]
class MotionModel(Model):
    def __init__(
        self,
        sequence_length,
        input_dim,
        output_dim,
        encoder_dim,
        decoder_dim,
        estimator_dim,
        denoiser_dim,
        codebook_channels,
        codebook_classes,
        dropout,
    ):
        super(MotionModel, self).__init__(
            prior=MotionPrior(
                sequence_length,
                output_dim,
                encoder_dim,
                decoder_dim,
                codebook_channels,
                codebook_classes,
                dropout,
            ),
            sampler=MotionSampler(
                input_dim,
                estimator_dim,
                denoiser_dim,
                codebook_channels,
                codebook_classes,
                dropout,
            ),
        )


def _legacy_noise(x, sampler, sample):
    if sample is False:
        return torch.zeros(x.shape[0], sampler.Codebook.Size, device=x.device)
    if sample is True:
        return torch.rand(x.shape[0], sampler.Codebook.Size, device=x.device)
    return sample


class _LegacyModel(Model):
    def forward(self, x, iterations=1, sample=False):
        # Preserve the original whole-model sampling convention for saved models.
        return super().forward(x, iterations, _legacy_noise(x, self.Sampler, sample))


class _LegacySampler(Sampler):
    def __setstate__(self, state):
        super().__setstate__(state)
        if "Projector" in self._modules:
            if "Estimator" in self._modules:
                raise ValueError("Legacy sampler contains both Projector and Estimator")
            self._modules["Estimator"] = self._modules.pop("Projector")
        if "Estimator" not in self._modules:
            raise ValueError("Legacy sampler has no Projector or Estimator")


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "ai4animation.AI.Models.CodebookMatching":
            classes = {
                "Model": _LegacyModel,
                "DenseModel": _LegacyModel,
                "SequentialModel": _LegacyModel,
                "Prior": Prior,
                "DensePrior": VanillaPrior,
                "SequentialPrior": MotionPrior,
                "Sampler": _LegacySampler,
            }
            if name not in classes:
                raise pickle.UnpicklingError(
                    f"Unsupported legacy checkpoint class: {name}"
                )
            return classes[name]
        return super().find_class(module, name)


class _CheckpointPickle:
    Unpickler = _CheckpointUnpickler
    load = staticmethod(pickle.load)


def load_checkpoint(path, *, map_location=None):
    """Load a trusted CxM or legacy checkpoint without the retired model module.

    Like torch.load(weights_only=False), this can execute checkpoint pickle code.
    Only use it with trusted files. Original trained submodules and weights are
    retained; legacy samplers only rename their registered Projector to Estimator.
    """
    from ai4animation.AI.NeuralNetwork import NeuralNetwork

    return NeuralNetwork.LoadModel(
        path,
        trusted=True,
        useConfiguredDevice=False,
        mapLocation=map_location,
        pickleModule=_CheckpointPickle,
        evalMode=False,
    ).TorchModel


####################################################################################################
####################################################################################################
####################################################################################################
# Toy Example Ambiguous Square Functions
####################################################################################################
####################################################################################################
####################################################################################################
def ToyExample1():
    from ai4animation import Generators, Plotting

    # Toy Example Code
    FEATURES = 10
    SEQUENCE_LENGTH = 1
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 32
    ITERATIONS = 10
    TEST_SIZE = 128
    DRAW_INTERVAL = 100

    model = VanillaModel(
        input_dim=1,
        output_dim=FEATURES,
        encoder_dim=64,
        decoder_dim=64,
        estimator_dim=64,
        denoiser_dim=64,
        codebook_channels=16,
        codebook_classes=8,
        dropout=0.0,
    )

    # model = MotionModel(
    #     sequence_length=SEQUENCE_LENGTH,
    #     input_dim=1,
    #     output_dim=FEATURES,
    #     encoder_dim=64,
    #     decoder_dim=64,
    #     estimator_dim=64,
    #     denoiser_dim=64,
    #     codebook_channels=16,
    #     codebook_classes=8,
    #     dropout=0.0,
    # )

    optimizer = torch.optim.Adam(model.parameters())

    loss_history = Plotting.LossHistory(
        "Loss History", BATCH_COUNT, drawInterval=DRAW_INTERVAL, yScale="log"
    )

    def generate_data(batch, min, max):
        X1, Y1 = Generators.AmbiguousSquareFunctions(
            int(batch / 2), FEATURES * SEQUENCE_LENGTH, min, max
        )
        X2, Y2 = Generators.AmbiguousSineFunctions(
            int(batch / 2), FEATURES * SEQUENCE_LENGTH, min, max
        )
        X = torch.cat((X1, X2), dim=0)
        Y = torch.cat((Y1, Y2), dim=0)
        # Y = Y.reshape(-1, SEQUENCE_LENGTH, FEATURES)
        return (X, Y)

    min = 1.0
    max = 4.0
    figure = Plotting.CreateFigure(figsize=(9, 3))
    axes = figure.subplots(1, 3)
    for e in range(1, EPOCH_COUNT + 1, 1):
        print("Epoch", e)
        for i in range(0, BATCH_COUNT):
            print("Progress", round(100 * i / BATCH_COUNT, 2), "%", end="\r")

            X, Y = generate_data(BATCH_SIZE, min, max)

            _, loss = model.learn(X, Y, e == 1)

            optimizer.zero_grad()
            sum(loss.values()).backward()
            optimizer.step()

            loss_history.Add(loss)

            # PLOTTING
            if i % DRAW_INTERVAL == 0:
                model.eval()
                with torch.no_grad():
                    Xtrue, Ytrue = generate_data(TEST_SIZE, min, max)
                    Ypred = model(
                        Xtrue,
                        iterations=ITERATIONS,
                        sample=True,
                    )
                    Yrec = model.Prior.reconstruct(Ytrue, sample=True)

                    Plotting.PlotFunctions(
                        axes[0],
                        Ytrue.detach().flatten(start_dim=1),
                        "Ground Truth",
                        step=1,
                        yLimits=[-5, 5],
                    )

                    Plotting.PlotFunctions(
                        axes[1],
                        Yrec.detach().flatten(start_dim=1),
                        "Reconstruction",
                        step=1,
                        yLimits=[-5, 5],
                    )

                    Plotting.PlotFunctions(
                        axes[2],
                        Ypred.detach().flatten(start_dim=1),
                        "Sampling",
                        step=1,
                        yLimits=[-5, 5],
                    )

                    # fig, axes = plots_steps
                    # for s in range(len(steepness)):
                    #     for i in range(ITERATIONS+1):
                    #         y = model(
                    #             steepness[s] * torch.ones_like(Xtrue),
                    #             iterations=i,
                    #             sample=True,
                    #         )
                    #         Plotting.PlotFunctions(
                    #             axes[s, i],
                    #             y.detach().flatten(start_dim=1),
                    #             "X=" + str(steepness[s]) + " I=" + str(i),
                    #             step=1,
                    #             yLimits=[-5, 5],
                    #         )

                model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)


####################################################################################################
####################################################################################################
####################################################################################################
# Toy Example Two Moons
####################################################################################################
####################################################################################################
####################################################################################################
def ToyExample2():
    from ai4animation import Generators, Plotting

    # Toy Example Code
    INPUT_DIM = 1
    OUTPUT_DIM = 2
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 256
    ITERATIONS = 10
    TEST_SIZE = 1024
    DRAW_INTERVAL = 100

    model = VanillaModel(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        encoder_dim=64,
        decoder_dim=64,
        estimator_dim=64,
        denoiser_dim=64,
        codebook_channels=16,
        codebook_classes=8,
        dropout=0.0,
    )

    optimizer = torch.optim.Adam(model.parameters())

    loss_history = Plotting.LossHistory(
        "Loss History", BATCH_COUNT, drawInterval=DRAW_INTERVAL, yScale="log"
    )

    def generate_data(batch, noise):
        Y, X = Generators.FourMoons(batch, noise)
        X = X.reshape(-1, 1)
        return (X, Y)

    min = -1.25
    max = 2.5
    noise = 0.05
    figure = Plotting.CreateFigure(figsize=(9, 3))
    axes = figure.subplots(1, 3)
    for e in range(1, EPOCH_COUNT + 1, 1):
        print("Epoch", e)
        for i in range(0, BATCH_COUNT):
            print("Progress", round(100 * i / BATCH_COUNT, 2), "%", end="\r")

            X, Y = generate_data(BATCH_SIZE, noise)

            _, loss = model.learn(X, Y, e == 1)

            optimizer.zero_grad()
            sum(loss.values()).backward()
            optimizer.step()

            loss_history.Add(loss)

            # PLOTTING
            if i % DRAW_INTERVAL == 0:
                model.eval()
                with torch.no_grad():
                    Xtrue, Ytrue = generate_data(TEST_SIZE, noise)
                    Ypred = model(
                        Xtrue,
                        iterations=ITERATIONS,
                        sample=True,
                        # sample=(
                        #     torch.randn(Xtrue.shape[0], model.Sampler.Codebook.Size, device=Xtrue.device),
                        #     torch.zeros(Xtrue.shape[0], model.Sampler.Codebook.Size, device=Xtrue.device)
                        # )
                    )
                    Yrec = model.Prior.reconstruct(Ytrue, sample=True)

                    Plotting.PlotScatter(
                        axes[0],
                        Ytrue.detach().reshape(-1, 2),
                        "Ground Truth",
                        step=1,
                        yLimits=[min, max],
                        labels=Xtrue.detach().reshape(-1, 1),
                    )

                    Plotting.PlotScatter(
                        axes[1],
                        Yrec.detach().reshape(-1, 2),
                        "Reconstruction",
                        step=1,
                        yLimits=[min, max],
                        labels=Xtrue.detach().reshape(-1, 1),
                    )

                    Plotting.PlotScatter(
                        axes[2],
                        Ypred.detach().reshape(-1, 2),
                        "Sampling",
                        step=1,
                        yLimits=[min, max],
                        labels=Xtrue.detach().reshape(-1, 1),
                    )

                model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)


if __name__ == "__main__":
    # ToyExample1()
    ToyExample2()
