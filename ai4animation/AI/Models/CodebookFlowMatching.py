# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import ai4animation.AI.Library.Manifolds as Manifolds
import torch
import torch.nn as nn
from ai4animation.AI.Library import Defaults, Losses
from ai4animation.AI.Library.Blocks import LinearBlock, SequentialBlock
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
    ):
        super().__init__()
        self.Channels = channels
        self.Classes = classes
        self.LatentDim = channels * self.Classes
        self.InputDim = input_dim
        self.OutputDim = output_dim
        self.SequenceLength = sequence_length
        flat_output_dim = output_dim * (sequence_length or 1)
        self.InputStatistics = RunningStatistics(input_dim)
        self.OutputStatistics = RunningStatistics(flat_output_dim)

        self.Encoder = LinearBlock(
            flat_output_dim,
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
            input_dim + self.LatentDim + 1,
            self.LatentDim,
            estimator_dim,
            dropout,
            activation,
        )

    def standardize_latents(self, latents):
        return Manifolds.Standardize(latents, self.Classes)

    def regularize_latents(self, logits, noise=None):
        return Manifolds.Gaussian(logits, self.Classes, noise=noise)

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

    def sample_noise(self, inputs):
        return inputs.new_empty((*inputs.shape[:-1], self.LatentDim)).normal_()

    def flow_velocity(self, conditions, latents, time):
        return self.Estimator(torch.cat((conditions, latents, time), dim=-1))

    def estimate(self, inputs, iterations=8, return_path=False, noise=None):
        """Integrate the conditional flow from Gaussian noise to a codebook vector."""
        if iterations < 0:
            raise ValueError("iterations must not be negative")
        conditions = self.InputStatistics.Normalize(inputs)
        if noise is None:
            latents = self.sample_noise(conditions)
        else:
            latents = torch.broadcast_to(
                torch.as_tensor(
                    noise, device=conditions.device, dtype=conditions.dtype
                ),
                (*conditions.shape[:-1], self.LatentDim),
            )

        # Integrate in ambient latent space; only project the codes used for decoding.
        path = [latents] if return_path else None
        dt = 1.0 / max(iterations, 1)
        for step in range(iterations):
            time = conditions.new_full((*conditions.shape[:-1], 1), step * dt)
            latents = latents + dt * self.flow_velocity(conditions, latents, time)
            if path is not None:
                path.append(latents)

        if path is not None:
            path = self.standardize_latents(torch.stack(path, dim=-2))
            return path[..., -1, :], path
        return self.standardize_latents(latents)

    def encode(self, outputs):
        outputs = self.normalize_outputs(outputs)
        return self.Encoder(self.flatten_outputs(outputs))

    def decode(self, latents):
        if self.SequenceLength is None:
            outputs = self.Decoder(latents)
        else:
            outputs = self.Decoder(latents.reshape(-1, self.LatentDim)).reshape(
                *latents.shape[:-1], self.SequenceLength, self.OutputDim
            )
        return self.denormalize_outputs(outputs)

    def reconstruct(self, outputs):
        logits = self.encode(outputs)
        latents = self.standardize_latents(logits)
        return self.decode(latents)

    def forward(self, inputs, iterations=8, return_path=False, noise=None):
        estimate = self.estimate(inputs, iterations, return_path, noise)
        if not return_path:
            return self.decode(estimate)

        _, latent_path = estimate
        path = self.decode(latent_path)
        if self.SequenceLength is not None:
            path = path.transpose(-3, -2)  # Keep the flow step axis next to features.
        return path.select(-2, -1), path

    def learn(
        self,
        inputs,
        outputs,
        update_statistics,
        corruption=0.0,
        denoising=0.0,
        corruption_mask=None,
        denoising_mask=None,
    ):
        if not 0.0 <= corruption <= 1.0:
            raise ValueError("corruption must be between 0 and 1")
        if not 0.0 <= denoising <= 1.0:
            raise ValueError("denoising must be between 0 and 1")
        if update_statistics:
            self.InputStatistics.Update(inputs)
            self.OutputStatistics.Update(self.flatten_outputs(outputs))

        conditions = self.add_noise(
            inputs,
            corruption,
            self.InputStatistics.GetStd(),
            mask=corruption_mask,
        )
        seed = self.add_noise(
            outputs,
            denoising,
            self.OutputStatistics.GetStd().reshape(
                *(
                    outputs.shape[-2:]
                    if self.SequenceLength is not None
                    else outputs.shape[-1:]
                )
            ),
            mask=denoising_mask,
        )

        conditions = self.InputStatistics.Normalize(conditions)
        # Train the velocity along a straight path from noise to a fixed codebook target.
        with torch.no_grad():
            target = self.standardize_latents(self.encode(outputs))
        noise = torch.randn_like(target)
        time = torch.rand_like(target[..., :1])
        latents = torch.lerp(noise, target, time)
        velocity = self.flow_velocity(conditions, latents, time)

        codes = self.regularize_latents(self.encode(seed))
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
            "Flow Matching Loss": Losses.MSE(velocity, target - noise),
        }
        return result, loss


def CreateDenoisingAxes(figure, summary_count, iterations):
    layout = figure.add_gridspec(2, 1, height_ratios=(2, 1))
    summary_row = layout[0].subgridspec(1, summary_count)
    step_row = layout[1].subgridspec(1, iterations + 1)
    return (
        [figure.add_subplot(cell) for cell in summary_row],
        [figure.add_subplot(cell) for cell in step_row],
    )


def PlotDenoisingPath(axis, path, plot_size=48):
    from ai4animation import Plotting
    from matplotlib.collections import LineCollection

    # Overlay decoded paths without clearing the final prediction scatter.
    paths = Plotting.ToNumpy(path[:plot_size])
    axis.add_collection(LineCollection(paths, colors="#4065a3", alpha=0.4))
    axis.scatter(
        paths[:, 0, 0],
        paths[:, 0, 1],
        s=15,
        facecolors="none",
        edgecolors="#4065a3",
        label="Step 0",
    )
    axis.legend(loc="best")


####################################################################################################
# Toy Example Two Moons
####################################################################################################
def ToyExample():  # noqa: C901
    from ai4animation import Generators, Plotting
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    CONDITIONAL = True
    INPUT_DIM = 1
    OUTPUT_DIM = 2
    ENCODER_DIM = 128
    DECODER_DIM = 128
    ESTIMATOR_DIM = 128
    CORRUPTION = 0.0
    DENOISING = 0.0
    ITERATIONS = 8
    CHANNELS = 32
    CLASSES = 8
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 256
    TEST_SIZE = 1024
    DRAW_INTERVAL = 100

    model = Model(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM,
        channels=CHANNELS,
        classes=CLASSES,
        dropout=0.0,
        estimator_dim=ESTIMATOR_DIM,
    )
    optimizer = torch.optim.Adam(model.parameters())
    loss_history = Plotting.LossHistory(
        f"{'Conditional' if CONDITIONAL else 'Unconditional'} Flow Estimator Loss History",
        BATCH_COUNT,
        drawInterval=DRAW_INTERVAL,
        yScale="log",
    )

    def generate_data(batch):
        outputs, labels = Generators.FourMoons(batch, 0.0)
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

    axis_min = -1.25
    axis_max = 2.5
    figure = Plotting.CreateFigure(
        "Unconditional Autoencoder with "
        f"{'Conditional' if CONDITIONAL else 'Unconditional'} Estimator",
        figsize=(max(12, 1.6 * (ITERATIONS + 1)), 7),
    )
    axes, step_axes = CreateDenoisingAxes(figure, 2, ITERATIONS)

    for epoch in range(1, EPOCH_COUNT + 1):
        print("Epoch", epoch)
        for batch in range(BATCH_COUNT):
            print("Progress", round(100 * batch / BATCH_COUNT, 2), "%", end="\r")
            outputs, _, inputs = generate_data(BATCH_SIZE)
            _, loss = model.learn(
                inputs,
                outputs,
                update_statistics=epoch == 1,
                corruption=CORRUPTION,
                denoising=DENOISING,
            )

            optimizer.zero_grad()
            sum(loss.values()).backward()
            optimizer.step()
            loss_history.Add(loss)

            if batch % DRAW_INTERVAL == 0:
                test_outputs, labels, inputs = generate_data(TEST_SIZE)
                model.eval()
                with torch.no_grad():
                    reconstruction = model.reconstruct(test_outputs)
                    prediction, path = model(
                        inputs, iterations=ITERATIONS, return_path=True
                    )
                    plots = [
                        (axes[0], reconstruction, "Reconstruction"),
                        (axes[1], prediction, f"Latent Flow ({ITERATIONS} Steps)"),
                    ]
                    plots.extend(
                        (
                            axis,
                            path[:, step],
                            "Step 0 (Noise)" if step == 0 else f"Step {step}",
                        )
                        for step, axis in enumerate(step_axes)
                    )
                    for axis, values, title in plots:
                        Plotting.PlotScatter(
                            axis,
                            values,
                            title,
                            xLimits=[axis_min, axis_max],
                            yLimits=[axis_min, axis_max],
                            labels=labels,
                        )
                        draw_references(axis, test_outputs, labels)
                    PlotDenoisingPath(axes[1], path)
                model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)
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
    CORRUPTION = 0.0
    DENOISING = 1.0
    ITERATIONS = 8
    CHANNELS = 16
    CLASSES = 8
    EPOCH_COUNT = 150
    BATCH_COUNT = 1000
    BATCH_SIZE = 256
    TEST_SIZE = 256
    PLOT_SIZE = 48
    DRAW_INTERVAL = 100
    BRANCH_COLORS = ("#31b7ae", "#e3a23b")

    model = Model(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM,
        estimator_dim=ESTIMATOR_DIM,
        channels=CHANNELS,
        classes=CLASSES,
        dropout=0.0,
        sequence_length=SEQUENCE_LENGTH,
    )
    optimizer = torch.optim.Adam(model.parameters())
    loss_history = Plotting.LossHistory(
        "Temporal Ambiguity Gaussian Flow Loss History",
        BATCH_COUNT,
        drawInterval=DRAW_INTERVAL,
        yScale="log",
    )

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
        figsize=(max(16, 1.6 * (ITERATIONS + 1)), 7),
    )
    axes, step_axes = CreateDenoisingAxes(figure, 3, ITERATIONS)
    times = torch.linspace(-1.0, 1.0, steps=SEQUENCE_LENGTH)
    post_fork = times > 0.15

    for epoch in range(1, EPOCH_COUNT + 1):
        print("Epoch", epoch)
        for batch in range(BATCH_COUNT):
            print("Progress", round(100 * batch / BATCH_COUNT, 2), "%", end="\r")
            inputs, outputs, _ = generate_data(BATCH_SIZE)
            _, loss = model.learn(
                inputs,
                outputs,
                update_statistics=epoch == 1,
                corruption=CORRUPTION,
                denoising=DENOISING,
            )
            optimizer.zero_grad()
            sum(loss.values()).backward()
            optimizer.step()
            loss_history.Add(loss)

            if batch % DRAW_INTERVAL == 0:
                test_inputs, test_outputs, labels = generate_data(TEST_SIZE)
                positive, negative = _fork_candidates(test_outputs, labels)
                model.eval()
                with torch.no_grad():
                    reconstruction = model.reconstruct(test_outputs)
                    refined, path = model(
                        test_inputs, iterations=ITERATIONS, return_path=True
                    )
                    metrics, refined_positive = _temporal_ambiguity_metrics(
                        refined,
                        positive,
                        negative,
                        post_fork,
                    )
                    print(
                        "Gaussian | "
                        f"MSE {metrics['Trajectory MSE'].item():.5f} | "
                        f"dMSE {metrics['Velocity MSE'].item():.5f} | "
                        f"switch {100.0 * metrics['Switch Rate'].item():.2f}% | "
                        f"positive {100.0 * metrics['Positive Fraction'].item():.1f}% | "
                        f"balance {100.0 * metrics['Balance Error'].item():.1f}%"
                    )
                    draw_trajectories(
                        axes[0],
                        test_outputs,
                        labels,
                        positive,
                        negative,
                        "Ground Truth",
                    )
                    draw_trajectories(
                        axes[1],
                        reconstruction,
                        labels,
                        positive,
                        negative,
                        "Reconstruction",
                    )
                    for step, axis in enumerate(step_axes):
                        draw_trajectories(
                            axis,
                            path.select(-2, step),
                            ~refined_positive,
                            positive,
                            negative,
                            "Step 0 (Noise)" if step == 0 else f"Step {step}",
                        )
                    draw_trajectories(
                        axes[2],
                        refined,
                        ~refined_positive,
                        positive,
                        negative,
                        f"Latent Flow ({ITERATIONS} Steps)\n"
                        f"MSE {metrics['Trajectory MSE'].item():.4f} | "
                        f"dMSE {metrics['Velocity MSE'].item():.4f} | "
                        f"switch {100.0 * metrics['Switch Rate'].item():.1f}%",
                    )
                model.train()
                Plotting.RefreshFigure(figure, tight_layout=True)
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
        required=True,
        help="Toy example to train",
    )
    return parser.parse_args()


if __name__ == "__main__":
    RunToyExample(ParseToyExampleArgs().example)
