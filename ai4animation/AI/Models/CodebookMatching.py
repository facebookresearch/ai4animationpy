# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import ai4animation.AI.Library.Manifolds as Manifolds
import torch
import torch.nn as nn
from ai4animation.AI.Library import Defaults, Losses
from ai4animation.AI.Library.Blocks import LinearBlock, SequentialBlock, SpaceTimeBlock
from ai4animation.AI.Library.Statistics import RunningStatistics


class Model(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        encoder_dim,
        decoder_dim,
        estimator_dim,
        channels,
        classes,
        dropout=Defaults.Dropout,
        activation=Defaults.Activation,
        sequence_length=None,
        manifold="gaussian",
    ):
        super().__init__()
        manifold = manifold.lower()
        if manifold not in ("gaussian", "categorical", "phasic"):
            raise ValueError("manifold must be 'gaussian', 'categorical' or 'phasic'")
        self.Manifold = manifold
        self.Channels = channels
        self.Classes = 2 if manifold == "phasic" else classes
        self.LatentDim = channels * self.Classes
        self.InputDim = input_dim
        self.OutputDim = output_dim
        self.SequenceLength = sequence_length
        flat_output_dim = output_dim * (sequence_length or 1)
        self.InputStatistics = RunningStatistics(input_dim)
        self.OutputStatistics = RunningStatistics(flat_output_dim)

        self.Encoder = LinearBlock(
            flat_output_dim + input_dim,
            self.LatentDim,
            encoder_dim,
            dropout,
            activation,
        )
        if sequence_length is None:
            self.Decoder = LinearBlock(
                self.LatentDim,
                output_dim,
                decoder_dim,
                dropout,
                activation,
            )
        else:
            self.Decoder = SequentialBlock(
                sequence_length,
                self.LatentDim,
                output_dim,
                decoder_dim,
                dropout,
                activation,
            )
        self.Estimator = LinearBlock(
            input_dim,
            self.LatentDim,
            estimator_dim,
            dropout,
            activation,
        )

    def __setstate__(self, state):
        state.setdefault("Manifold", "gaussian")
        super().__setstate__(state)

    def manifold_latents(self, logits):
        if self.Manifold == "gaussian":
            return Manifolds.Standardize(logits, self.Classes)
        if self.Manifold == "categorical":
            return Manifolds.Softmax(logits, self.Classes)
        if self.Manifold == "phasic":
            return Manifolds.UnitSphere(logits, 2)
        raise RuntimeError(f"Unsupported manifold: {self.Manifold}")

    def regularize_latents(self, logits, noise=None):
        if self.Manifold == "gaussian":
            return Manifolds.Gaussian(logits, self.Classes, noise=noise)
        if self.Manifold == "categorical":
            return Manifolds.Gumbel(logits, self.Classes, noise=noise)
        if self.Manifold == "phasic":
            return Manifolds.Phasic(logits, noise=noise)
        raise RuntimeError(f"Unsupported manifold: {self.Manifold}")

    def flatten_outputs(self, outputs):
        if self.SequenceLength is None:
            return outputs
        return outputs.reshape(*outputs.shape[:-2], -1)

    def normalize_outputs(self, outputs):
        shape = outputs.shape
        outputs = self.OutputStatistics.Normalize(self.flatten_outputs(outputs))
        return outputs.reshape(shape)

    def denormalize_outputs(self, outputs):
        shape = outputs.shape
        outputs = self.OutputStatistics.Denormalize(self.flatten_outputs(outputs))
        return outputs.reshape(shape)

    def add_noise(self, values, amount, std=None, mask=None):
        if amount == 0.0:
            return values
        sample_scale = values.new_empty(
            (values.shape[0], *([1] * (values.ndim - 1)))
        ).uniform_()
        feature_scale = torch.rand_like(values)
        noise = amount * sample_scale * feature_scale * torch.randn_like(values)
        if mask is not None:
            mask = torch.as_tensor(mask, device=values.device)
            if mask.ndim != 1:
                raise ValueError("noise mask must be one-dimensional")
            if (
                mask.dtype == torch.bool
                or mask.is_floating_point()
                or mask.is_complex()
            ):
                raise TypeError("noise mask must contain integer indices")
            if torch.any((mask < 0) | (mask >= values.shape[-1])).item():
                raise ValueError("noise mask must be within the feature dimension")
            feature_mask = values.new_zeros(values.shape[-1])
            feature_mask[mask.long()] = 1.0
            noise = noise * feature_mask
        return values + noise if std is None else values + std * noise

    def sample_noise(self):
        parameter = next(self.parameters())
        shape = (self.LatentDim,)
        if self.Manifold == "gaussian":
            scale = torch.rand((), device=parameter.device, dtype=parameter.dtype)
            return scale * torch.randn(
                shape,
                device=parameter.device,
                dtype=parameter.dtype,
            )
        if self.Manifold == "categorical":
            return torch.rand(
                shape,
                device=parameter.device,
                dtype=parameter.dtype,
            )
        if self.Manifold == "phasic":
            # Phasic noise controls the angular range, not a fixed rotation.
            return torch.rand((), device=parameter.device, dtype=parameter.dtype)
        raise RuntimeError(f"Unsupported manifold: {self.Manifold}")

    def sample_latents(self, logits, noise=None):
        if noise is None:
            return self.manifold_latents(logits)
        noise = torch.as_tensor(noise, device=logits.device, dtype=logits.dtype)
        return self.regularize_latents(logits, noise=noise)

    def estimate(self, inputs, noise=None):
        inputs = self.InputStatistics.Normalize(inputs)
        logits = self.Estimator(inputs)
        return self.sample_latents(logits, noise=noise)

    def encode(self, outputs, inputs):
        outputs = self.normalize_outputs(outputs)
        inputs = self.InputStatistics.Normalize(inputs)
        if self.SequenceLength is None:
            encoder_inputs = torch.cat((outputs, inputs), dim=-1)
        elif isinstance(self.Encoder, LinearBlock):
            encoder_inputs = torch.cat(
                (self.flatten_outputs(outputs), inputs),
                dim=-1,
            )
        elif isinstance(self.Encoder, SpaceTimeBlock):
            # Older serialized models may still have a SpaceTimeBlock encoder.
            inputs = inputs.unsqueeze(-2).expand(
                *outputs.shape[:-1],
                self.InputDim,
            )
            encoder_inputs = torch.cat((outputs, inputs), dim=-1)
        else:
            raise TypeError(f"Unsupported encoder type: {type(self.Encoder).__name__}")

        logits = self.Encoder(encoder_inputs)
        if isinstance(self.Encoder, SpaceTimeBlock):
            return logits.squeeze(-2)
        return logits

    def decode(self, latents):
        outputs = self.Decoder(latents)
        return self.denormalize_outputs(outputs)

    def reconstruct(self, outputs, inputs):
        logits = self.encode(outputs, inputs)
        latents = self.manifold_latents(logits)
        return self.decode(latents)

    def refine(
        self,
        outputs,
        inputs,
        iterations=1,
        return_path=False,
        noise=None,
    ):
        if iterations < 0:
            raise ValueError("iterations must not be negative")
        path = [outputs]
        for step in range(iterations):
            logits = self.encode(outputs, inputs)
            latents = self.sample_latents(logits, noise=noise)
            reconstruction = self.decode(latents)
            weight = (step + 1) / iterations
            outputs = torch.lerp(outputs, reconstruction, weight)
            path.append(outputs)
        return (outputs, torch.stack(path, dim=-2)) if return_path else outputs

    def forward(
        self,
        inputs,
        iterations=1,
        return_path=False,
        seed=None,
        noise=None,
    ):
        outputs = (
            self.decode(self.estimate(inputs, noise=noise)) if seed is None else seed
        )
        return self.refine(
            outputs,
            inputs,
            iterations,
            return_path,
            noise=noise,
        )

    def learn(
        self,
        inputs,
        outputs,
        update_statistics,
        corruption=0.0,
        corruption_mask=None,
    ):
        if not 0.0 <= corruption <= 1.0:
            raise ValueError("corruption must be between 0 and 1")
        if update_statistics:
            self.InputStatistics.Update(inputs)
            self.OutputStatistics.Update(self.flatten_outputs(outputs))

        conditions = self.add_noise(
            inputs,
            corruption,
            self.InputStatistics.GetStd(),
            mask=corruption_mask,
        )
        estimate = self.estimate(conditions)
        logits = self.encode(outputs, conditions)
        target = self.manifold_latents(logits)
        codes = self.regularize_latents(logits)
        prediction = self.decode(codes)
        result = {
            "Y": prediction,
            "C": codes,
        }
        loss = {
            "Reconstruction Loss": Losses.MSE(
                self.normalize_outputs(prediction),
                self.normalize_outputs(outputs),
            ),
            "Matching Loss": Losses.MSE(
                estimate,
                target,
            ),
        }
        return result, loss


####################################################################################################
# Toy Example Two Moons
####################################################################################################
def ToyExample():  # noqa: C901
    from ai4animation import Generators, Plotting
    from matplotlib import colormaps
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    CONDITIONAL = True
    INPUT_DIM = 1
    OUTPUT_DIM = 2
    ENCODER_DIM = 128
    DECODER_DIM = 128
    ESTIMATOR_DIM = 128
    SEED = False  # True: initialize from the estimator; False: start from noise.
    SEED_NOISE = 1.0
    CORRUPTION = 0.0
    ITERATIONS = 8
    CHANNELS = 16
    CLASSES = 8
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 256
    TEST_SIZE = 1024
    DRAW_INTERVAL = 100
    MANIFOLDS = ("gaussian", "categorical", "phasic")

    models = {
        manifold: Model(
            input_dim=INPUT_DIM,
            output_dim=OUTPUT_DIM,
            encoder_dim=ENCODER_DIM,
            decoder_dim=DECODER_DIM,
            channels=CHANNELS,
            classes=CLASSES,
            dropout=0.0,
            estimator_dim=ESTIMATOR_DIM,
            manifold=manifold,
        )
        for manifold in MANIFOLDS
    }
    optimizers = {
        manifold: torch.optim.Adam(model.parameters())
        for manifold, model in models.items()
    }
    loss_histories = {
        manifold: Plotting.LossHistory(
            f"{'Conditional' if CONDITIONAL else 'Unconditional'} "
            f"{manifold.title()} Autoencoder Loss History",
            BATCH_COUNT,
            drawInterval=DRAW_INTERVAL,
            yScale="log",
        )
        for manifold in MANIFOLDS
    }

    def generate_data(batch):
        outputs, labels = Generators.TwoMoons(batch, 0.0)
        if CONDITIONAL:
            inputs = labels.reshape(-1, INPUT_DIM).to(outputs.dtype).clone()
        else:
            inputs = outputs.new_zeros((outputs.shape[0], INPUT_DIM))
        return outputs.reshape(-1, OUTPUT_DIM), labels, inputs

    def draw_references(axis, values, labels):
        values = Plotting.ToNumpy(values)
        labels = Plotting.ToNumpy(labels)
        colors = colormaps["viridis"](Normalize()(labels))
        colors[:, :3] = 0.25 * colors[:, :3] + 0.75 * 0.5
        axis.scatter(
            values[:, 0],
            values[:, 1],
            color=colors,
            edgecolors="none",
            alpha=0.1,
            zorder=0,
        )

    def draw_refinement_path(axis, refinement_path):
        path_segments = torch.stack(
            (refinement_path[:, :-1], refinement_path[:, 1:]),
            dim=-2,
        )
        path_progress = torch.linspace(
            0.0,
            1.0,
            path_segments.shape[1],
            device=path_segments.device,
        )
        path_colors = torch.zeros(
            (*path_segments.shape[:2], 4),
            device=path_segments.device,
        )
        path_colors[..., 3] = 0.5 + 0.5 * path_progress
        path_widths = (0.25 + 0.75 * path_progress).expand(*path_segments.shape[:2])
        axis.add_collection(
            LineCollection(
                Plotting.ToNumpy(path_segments.flatten(0, 1)),
                colors=Plotting.ToNumpy(path_colors.flatten(0, 1)),
                linewidths=Plotting.ToNumpy(path_widths.flatten()),
                capstyle="round",
                joinstyle="round",
                zorder=0,
            )
        )
        initial_points = Plotting.ToNumpy(refinement_path[:, 0])
        axis.scatter(
            initial_points[:, 0],
            initial_points[:, 1],
            s=8,
            facecolors="none",
            edgecolors="black",
            linewidths=0.5,
            alpha=0.25,
            zorder=1,
        )

    axis_min = -1.25
    axis_max = 2.5
    figure = Plotting.CreateFigure(
        f"{'Conditional' if CONDITIONAL else 'Unconditional'} Autoencoder",
        figsize=(20 if SEED else 12, 4 * len(MANIFOLDS)),
    )
    axes = figure.subplots(len(MANIFOLDS), 5 if SEED else 3, squeeze=False)

    for epoch in range(1, EPOCH_COUNT + 1):
        print("Epoch", epoch)
        for batch in range(BATCH_COUNT):
            print("Progress", round(100 * batch / BATCH_COUNT, 2), "%", end="\r")
            outputs, _, inputs = generate_data(BATCH_SIZE)
            for manifold in MANIFOLDS:
                model = models[manifold]
                optimizer = optimizers[manifold]
                _, loss = model.learn(
                    inputs,
                    outputs,
                    update_statistics=epoch == 1,
                    corruption=CORRUPTION,
                )

                optimizer.zero_grad()
                sum(loss.values()).backward()
                optimizer.step()
                loss_histories[manifold].Add(loss)

            if batch % DRAW_INTERVAL == 0:
                test_outputs, labels, inputs = generate_data(TEST_SIZE)
                for model in models.values():
                    model.eval()
                with torch.no_grad():
                    for row, manifold in enumerate(MANIFOLDS):
                        model = models[manifold]
                        reconstruction = model.reconstruct(test_outputs, inputs)
                        if SEED:
                            estimated_refined, estimated_path = model(
                                inputs,
                                iterations=ITERATIONS,
                                return_path=True,
                            )
                            estimate = estimated_path[:, 0]
                            seed = estimate + SEED_NOISE * torch.randn_like(estimate)
                        else:
                            seed = SEED_NOISE * torch.randn_like(test_outputs)
                        seeded_refined, seeded_path = model(
                            inputs,
                            iterations=ITERATIONS,
                            return_path=True,
                            seed=seed,
                        )
                        Plotting.PlotScatter(
                            axes[row, 0],
                            reconstruction,
                            f"{manifold.title()} Reconstruction",
                            xLimits=[axis_min, axis_max],
                            yLimits=[axis_min, axis_max],
                            labels=labels,
                        )
                        if SEED:
                            Plotting.PlotScatter(
                                axes[row, 1],
                                estimate,
                                f"{manifold.title()} Estimate",
                                xLimits=[axis_min, axis_max],
                                yLimits=[axis_min, axis_max],
                                labels=labels,
                            )
                            Plotting.PlotScatter(
                                axes[row, 2],
                                estimated_refined,
                                f"{manifold.title()} Refined from Estimate "
                                f"({ITERATIONS} Passes)",
                                xLimits=[axis_min, axis_max],
                                yLimits=[axis_min, axis_max],
                                labels=labels,
                            )
                        seed_column = 3 if SEED else 1
                        seed_title = "Output Seed" if SEED else "Noise Initialization"
                        refinement_title = "Seed" if SEED else "Noise Initialization"
                        Plotting.PlotScatter(
                            axes[row, seed_column],
                            seed,
                            f"{manifold.title()} {seed_title} (Noise {SEED_NOISE})",
                            xLimits=[axis_min, axis_max],
                            yLimits=[axis_min, axis_max],
                            labels=labels,
                        )
                        Plotting.PlotScatter(
                            axes[row, seed_column + 1],
                            seeded_refined,
                            f"{manifold.title()} Refined from {refinement_title} "
                            f"({ITERATIONS} Passes)",
                            xLimits=[axis_min, axis_max],
                            yLimits=[axis_min, axis_max],
                            labels=labels,
                        )
                        for axis in axes[row]:
                            draw_references(axis, test_outputs, labels)
                        if SEED:
                            draw_refinement_path(axes[row, 2], estimated_path)
                        draw_refinement_path(axes[row, seed_column + 1], seeded_path)
                for model in models.values():
                    model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)
        for loss_history in loss_histories.values():
            loss_history.Print()


####################################################################################################
# Toy Example Temporal Ambiguity Fork Trajectories
####################################################################################################
def _fork_candidates(outputs, labels):
    signs = 1.0 - 2.0 * labels.to(outputs.dtype)
    positive = outputs.clone()
    positive[..., 1] *= signs[:, None]
    negative = positive.clone()
    negative[..., 1].neg_()
    return positive, negative


def _temporal_ambiguity_metrics(predictions, positive, negative, post_fork):
    positive_error = (predictions - positive).square().mean(dim=(1, 2))
    negative_error = (predictions - negative).square().mean(dim=(1, 2))
    selected_positive = positive_error <= negative_error
    selected = torch.where(selected_positive[:, None, None], positive, negative)

    velocity_error = (
        (torch.diff(predictions, dim=1) - torch.diff(selected, dim=1)).square().mean()
    )
    post_fork = post_fork.to(device=predictions.device)
    post_fork_positive = predictions[:, post_fork, 1] >= 0.0
    switch_rate = predictions.new_zeros(())
    if post_fork_positive.shape[1] > 1:
        switch_rate = (
            (post_fork_positive[:, 1:] != post_fork_positive[:, :-1])
            .to(predictions.dtype)
            .mean()
        )
    positive_fraction = selected_positive.to(predictions.dtype).mean()
    return {
        "Trajectory MSE": torch.minimum(positive_error, negative_error).mean(),
        "Velocity MSE": velocity_error,
        "Switch Rate": switch_rate,
        "Positive Fraction": positive_fraction,
        "Balance Error": (positive_fraction - 0.5).abs(),
    }, selected_positive


def TemporalAmbiguityToyExample():  # noqa: C901
    from ai4animation import Generators, Plotting

    INPUT_DIM = 1
    OUTPUT_DIM = 2
    SEQUENCE_LENGTH = 31
    ENCODER_DIM = 128
    DECODER_DIM = 128
    ESTIMATOR_DIM = 128
    SEED = True  # True: initialize from the estimator; False: start from noise.
    SEED_NOISE = 0.75
    CORRUPTION = 0.0
    ITERATIONS = 8
    CHANNELS = 16
    CLASSES = 8
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 256
    TEST_SIZE = 256
    PLOT_SIZE = 48
    DRAW_INTERVAL = 100
    MANIFOLDS = ("gaussian", "categorical", "phasic")
    BRANCH_COLORS = ("#31b7ae", "#e3a23b")

    models = {
        manifold: Model(
            input_dim=INPUT_DIM,
            output_dim=OUTPUT_DIM,
            encoder_dim=ENCODER_DIM,
            decoder_dim=DECODER_DIM,
            estimator_dim=ESTIMATOR_DIM,
            channels=CHANNELS,
            classes=CLASSES,
            dropout=0.0,
            sequence_length=SEQUENCE_LENGTH,
            manifold=manifold,
        )
        for manifold in MANIFOLDS
    }
    optimizers = {
        manifold: torch.optim.Adam(model.parameters())
        for manifold, model in models.items()
    }
    loss_histories = {
        manifold: Plotting.LossHistory(
            f"Temporal Ambiguity {manifold.title()} Loss History",
            BATCH_COUNT,
            drawInterval=DRAW_INTERVAL,
            yScale="log",
        )
        for manifold in MANIFOLDS
    }

    def generate_data(batch):
        return Generators.AmbiguousForkTrajectories(
            batch,
            SEQUENCE_LENGTH,
        )

    def draw_trajectories(axis, trajectories, branches, positive, negative, title):
        trajectories = Plotting.ToNumpy(trajectories[:PLOT_SIZE])
        branches = Plotting.ToNumpy(branches[:PLOT_SIZE])
        positive = Plotting.ToNumpy(positive[:8])
        negative = Plotting.ToNumpy(negative[:8])
        axis.cla()
        for references in (positive, negative):
            for path in references:
                axis.plot(
                    path[:, 0],
                    path[:, 1],
                    color="#737b80",
                    alpha=0.12,
                    linewidth=0.75,
                    linestyle="--",
                )
        for path, branch in zip(trajectories, branches):
            color = BRANCH_COLORS[int(branch)]
            axis.plot(
                path[:, 0],
                path[:, 1],
                color=color,
                alpha=0.35,
                linewidth=1.0,
            )
            axis.scatter(
                path[-1, 0],
                path[-1, 1],
                s=5,
                color=color,
                alpha=0.55,
            )
        axis.axvline(0.0, color="#858b8f", alpha=0.2, linewidth=0.75)
        axis.set_xlim(-1.1, 1.1)
        axis.set_ylim(-1.65, 1.65)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.08)
        axis.set_title(title)

    figure = Plotting.CreateFigure(
        "Temporal Coherence under Ambiguity",
        figsize=(16, 4 * len(MANIFOLDS)),
    )
    axes = figure.subplots(len(MANIFOLDS), 4, squeeze=False)
    times = torch.linspace(-1.0, 1.0, steps=SEQUENCE_LENGTH)
    post_fork = times > 0.15

    for epoch in range(1, EPOCH_COUNT + 1):
        print("Epoch", epoch)
        for batch in range(BATCH_COUNT):
            print("Progress", round(100 * batch / BATCH_COUNT, 2), "%", end="\r")
            inputs, outputs, _ = generate_data(BATCH_SIZE)
            for manifold in MANIFOLDS:
                model = models[manifold]
                optimizer = optimizers[manifold]
                _, loss = model.learn(
                    inputs,
                    outputs,
                    update_statistics=epoch == 1,
                    corruption=CORRUPTION,
                )
                optimizer.zero_grad()
                sum(loss.values()).backward()
                optimizer.step()
                loss_histories[manifold].Add(loss)

            if batch % DRAW_INTERVAL == 0:
                test_inputs, test_outputs, labels = generate_data(TEST_SIZE)
                positive, negative = _fork_candidates(test_outputs, labels)
                for model in models.values():
                    model.eval()
                with torch.no_grad():
                    for row, manifold in enumerate(MANIFOLDS):
                        model = models[manifold]
                        reconstruction = model.reconstruct(test_outputs, test_inputs)
                        if SEED:
                            estimate = model(test_inputs, iterations=0)
                            seed = estimate.clone()
                            seed[..., 1:2] += (
                                SEED_NOISE
                                * test_inputs[:, None, :]
                                * torch.randn_like(seed[..., 1:2])
                            )
                        else:
                            seed = SEED_NOISE * torch.randn_like(test_outputs)
                        seed_title = (
                            "Incoherent Estimator Seed" if SEED else "Noise Seed"
                        )
                        refinement_title = "Estimator Seed" if SEED else "Noise Seed"
                        refined = model(
                            test_inputs,
                            iterations=ITERATIONS,
                            seed=seed,
                        )
                        seed_metrics, seed_positive = _temporal_ambiguity_metrics(
                            seed,
                            positive,
                            negative,
                            post_fork,
                        )
                        metrics, refined_positive = _temporal_ambiguity_metrics(
                            refined,
                            positive,
                            negative,
                            post_fork,
                        )
                        print(
                            f"{manifold.title():>11} | "
                            f"MSE {metrics['Trajectory MSE'].item():.5f} | "
                            f"dMSE {metrics['Velocity MSE'].item():.5f} | "
                            f"switch {100.0 * metrics['Switch Rate'].item():.2f}% | "
                            f"positive {100.0 * metrics['Positive Fraction'].item():.1f}% | "
                            f"balance {100.0 * metrics['Balance Error'].item():.1f}%"
                        )
                        draw_trajectories(
                            axes[row, 0],
                            test_outputs,
                            labels,
                            positive,
                            negative,
                            f"{manifold.title()} Ground Truth",
                        )
                        draw_trajectories(
                            axes[row, 1],
                            reconstruction,
                            labels,
                            positive,
                            negative,
                            f"{manifold.title()} Reconstruction",
                        )
                        draw_trajectories(
                            axes[row, 2],
                            seed,
                            ~seed_positive,
                            positive,
                            negative,
                            f"{seed_title}\n"
                            f"switch {100.0 * seed_metrics['Switch Rate'].item():.1f}%",
                        )
                        draw_trajectories(
                            axes[row, 3],
                            refined,
                            ~refined_positive,
                            positive,
                            negative,
                            f"Refined from {refinement_title} ({ITERATIONS} Passes)\n"
                            f"MSE {metrics['Trajectory MSE'].item():.4f} | "
                            f"dMSE {metrics['Velocity MSE'].item():.4f} | "
                            f"switch {100.0 * metrics['Switch Rate'].item():.1f}%",
                        )
                for model in models.values():
                    model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)
        for loss_history in loss_histories.values():
            loss_history.Print()


def RunToyExample(example):
    if example == "moons":
        ToyExample()
    elif example == "temporal":
        TemporalAmbiguityToyExample()
    else:
        raise ValueError(f"Unknown toy example: {example}")


def ParseToyExampleArgs():
    import argparse

    parser = argparse.ArgumentParser(description="Codebook matching toy examples")
    parser.add_argument(
        "--example",
        choices=("moons", "temporal"),
        default="moons",
        help="Toy example to train (default: moons)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    RunToyExample(ParseToyExampleArgs().example)
