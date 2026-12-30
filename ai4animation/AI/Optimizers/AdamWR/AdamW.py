# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

import math

import torch
from torch.optim.optimizer import Optimizer


class AdamW(Optimizer):
    """Implements Adam algorithm.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_

    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
    ):
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad
        )
        # super(AdamW, self).__init__(params, defaults)
        super().__init__(params, defaults)

    def step(self, closure=None):
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            self._StepGroup(group)
        return loss

    def _StepGroup(self, group):
        beta1, beta2 = group["betas"]
        amsgrad = group["amsgrad"]
        batches = {}
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            weights = parameter.data
            grad = parameter.grad.data
            if grad.is_sparse:
                raise RuntimeError(
                    "Adam does not support sparse gradients, please consider SparseAdam instead"
                )

            state = self.state[parameter]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(weights)
                state["exp_avg_sq"] = torch.zeros_like(weights)
                if amsgrad:
                    state["max_exp_avg_sq"] = torch.zeros_like(weights)

            state["step"] += 1
            step = state["step"]
            avg, avgSq = state["exp_avg"], state["exp_avg_sq"]
            if (
                not amsgrad
                and weights.is_cuda
                and weights.dtype == torch.float32
                and isinstance(step, int)
            ):
                # Missing gradients can leave parameters at different step counts.
                key = (weights.device, step)
                if key not in batches:
                    batches[key] = ([], [], [], [])
                parameters, gradients, averages, squares = batches[key]
                parameters.append(weights)
                gradients.append(grad)
                averages.append(avg)
                squares.append(avgSq)
                continue

            avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            avgSq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            variance = avgSq
            if amsgrad:
                variance = state["max_exp_avg_sq"]
                torch.max(variance, avgSq, out=variance)
            denom = variance.sqrt().add_(group["eps"])
            stepSize = group["lr"] * math.sqrt(1 - beta2**step) / (1 - beta1**step)
            weights.mul_(1 - group["weight_decay"]).addcdiv_(
                avg, denom, value=-stepSize
            )

        for (_, step), (parameters, gradients, averages, squares) in batches.items():
            # Keep AdamWR's decay and epsilon placement rather than using stock AdamW.
            torch._foreach_mul_(averages, beta1)
            torch._foreach_add_(averages, gradients, alpha=1 - beta1)
            torch._foreach_mul_(squares, beta2)
            torch._foreach_addcmul_(squares, gradients, gradients, value=1 - beta2)
            denom = torch._foreach_sqrt(squares)
            torch._foreach_add_(denom, group["eps"])
            stepSize = group["lr"] * math.sqrt(1 - beta2**step) / (1 - beta1**step)
            torch._foreach_mul_(parameters, 1 - group["weight_decay"])
            torch._foreach_addcdiv_(parameters, averages, denom, value=-stepSize)
