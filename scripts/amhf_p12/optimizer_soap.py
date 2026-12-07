"""Bounded two-sided SOAP for dense FP32 master parameters.

Vyas et al., Algorithms 3 and 4, https://arxiv.org/abs/2409.11321.
Keep the first moment in physical parameter coordinates and the diagonal
second moment in the tracked basis. Other parameter classes use AdamW.
"""

import torch


class MatrixSOAP(torch.optim.Optimizer):
    def __init__(self, groups, *, refresh=16, max_dim=64, covariance_beta=.98, eps=1e-8):
        if refresh < 1 or max_dim < 2 or not 0. <= covariance_beta < 1. or not eps > 0.:
            raise ValueError("Invalid bounded SOAP configuration")
        defaults = dict(refresh=refresh, max_dim=max_dim, covariance_beta=covariance_beta, eps=eps)
        super().__init__(groups, defaults)
        for group in self.param_groups:
            if any(p.dtype != torch.float32 or p.ndim != 2 or min(p.shape) < 2 or max(p.shape) > max_dim
                   for p in group["params"]):
                raise ValueError("SOAP matrix blocks require bounded FP32 master weights")

    @staticmethod
    def _basis(matrix):
        return torch.linalg.eigh(matrix)[1].flip(1).contiguous()

    @staticmethod
    def _rotate(matrix, basis):
        image = matrix @ basis
        order = (image * basis).sum(0).argsort(descending=True, stable=True)
        # A scale-relative diagonal shift leaves the eigenvectors unchanged
        # and keeps the orthogonal iteration defined on rank-deficient factors.
        shift = torch.finfo(matrix.dtype).eps * matrix.diagonal().abs().amax().clamp_min(1e-20)
        projected = (image + shift * basis).index_select(1, order)
        return torch.linalg.qr(projected, mode="reduced").Q, order

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        else:
            loss = None
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            covariance_beta = group["covariance_beta"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise ValueError("SOAP requires dense matrix gradients")
                grad = grad.float()
                state = self.state[parameter]
                left = grad @ grad.T
                right = grad.T @ grad
                if not state:
                    # Observe the first gradient to initialize the basis. A
                    # weight update always uses a basis fixed before its gradient.
                    covariance_left = left.mul_(1. - covariance_beta)
                    covariance_right = right.mul_(1. - covariance_beta)
                    state.update(step=0, mean=torch.zeros_like(grad), variance=torch.zeros_like(grad),
                                 left=covariance_left, right=covariance_right,
                                 q_left=self._basis(covariance_left), q_right=self._basis(covariance_right))
                    continue
                q_left, q_right = state["q_left"], state["q_right"]
                mean, variance = state["mean"], state["variance"]
                state["step"] += 1
                count = state["step"]
                mean.lerp_(grad, 1. - beta1)
                rotated = q_left.T @ grad @ q_right
                variance.mul_(beta2).addcmul_(rotated, rotated, value=1. - beta2)
                rotated_mean = (q_left.T @ mean @ q_right) / (1. - beta1 ** count)
                scale = (variance / (1. - beta2 ** count)).sqrt().add_(group["eps"])
                direction = q_left @ (rotated_mean / scale) @ q_right.T
                lr = group["lr"]
                parameter.mul_(1. - lr * group["weight_decay"]).add_(direction, alpha=-lr)
                state["left"].lerp_(left, 1. - covariance_beta)
                state["right"].lerp_(right, 1. - covariance_beta)
                if count % group["refresh"] == 0:
                    q_left, rows = self._rotate(state["left"], q_left)
                    q_right, columns = self._rotate(state["right"], q_right)
                    state.update(q_left=q_left, q_right=q_right,
                                 variance=variance.index_select(0, rows).index_select(1, columns))
        return loss
