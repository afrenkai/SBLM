from collections.abc import Callable, Iterable, Sequence
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Literal

import torch
from torch import Tensor, nn

try:
    from gram_newton_schulz_ampere import GramNewtonSchulz
    from gram_newton_schulz_ampere.coefficients import polar_express_coefficients
    from gram_newton_schulz_ampere.kernels.cutlass_ns import cutlass_is_installed
except ImportError:
    GramNewtonSchulz = polar_express_coefficients = cutlass_is_installed = None

from stiefel_cutlass import stiefel_retraction_fast


@dataclass(frozen=True)
class MuonConfig:
    min_elements: int = 16_384
    lr_scale: float = 1.0
    weight_decay: float = 0.01
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    adjust_lr_fn: Literal["match_rms_adamw", "original"] = "match_rms_adamw"
    geometry: Literal["euclidean", "stiefel"] = "stiefel"
    dual_steps: int = 2
    dual_lr: float = 0.1
    retraction: Literal["auto", "qr", "torch", "cutlass", "cutlass_tc"] = "auto"


def matrix_sign_svd(matrices: Tensor) -> Tensor:
    left, singular_values, right = torch.linalg.svd(matrices, full_matrices=False)
    tolerance = torch.finfo(matrices.dtype).eps * max(matrices.shape[-2:])
    nonzero = singular_values > tolerance * singular_values[..., :1]
    return (left * nonzero.unsqueeze(-2)) @ right


def stiefel_retraction(matrices: Tensor) -> Tensor:
    basis, upper = torch.linalg.qr(matrices, mode="reduced")
    signs = torch.where(upper.diagonal(dim1=-2, dim2=-1) < 0, -1, 1)
    return basis * signs.unsqueeze(-2)


class StiefelMuon(torch.optim.Optimizer):
    """Stiefel manifold Muon optimizer (ported from better-delphi)."""

    def __init__(
        self,
        parameters: list[nn.Parameter],
        learning_rate: float,
        config: MuonConfig,
        sign_fn: Callable[[Tensor], Tensor],
        initialize: bool = True,
    ) -> None:
        if config.dual_steps < 1 or config.dual_lr <= 0:
            raise ValueError("StiefelMuon requires dual_steps >= 1 and dual_lr > 0.")
        super().__init__(
            parameters,
            {"lr": learning_rate * config.lr_scale, "lr_scale": config.lr_scale},
        )
        self.config = config
        self.sign_fn = sign_fn
        if initialize:
            self.initialize_manifold()

    def _matrix_batches(self, parameters: Iterable[nn.Parameter]) -> Iterable[list[nn.Parameter]]:
        groups: dict[tuple[torch.Size, torch.device, torch.dtype], list[nn.Parameter]] = {}
        for p in parameters:
            groups.setdefault((p.shape, p.device, p.dtype), []).append(p)
        return groups.values()

    @staticmethod
    def _stack_tall(matrices: Sequence[Tensor]) -> Tensor:
        stacked = torch.stack(list(matrices))
        stacked = stacked.to(torch.promote_types(stacked.dtype, torch.float32))
        return stacked.mT if stacked.size(-2) < stacked.size(-1) else stacked

    @staticmethod
    def _copy_matrices(parameters: list[nn.Parameter], matrices: Tensor) -> None:
        for i, p in enumerate(parameters):
            m = matrices[i]
            p.copy_(m.mT if p.size(0) < p.size(1) else m)

    @torch.no_grad()
    def initialize_manifold(self) -> None:
        for group in self.param_groups:
            for params in self._matrix_batches(group["params"]):
                matrices = self._stack_tall(params)
                scale = matrices.norm(dim=(-2, -1)) / math.sqrt(matrices.size(-1))
                scale = scale.clamp_min(torch.finfo(matrices.dtype).eps)
                for i, p in enumerate(params):
                    self.state[p]["stiefel_scale"] = scale[i].clone()
                self._copy_matrices(params, stiefel_retraction(matrices) * scale[:, None, None])

    def _direction(self, weight: Tensor, gradient: Tensor) -> Tensor:
        mag = gradient.norm(dim=(-2, -1), keepdim=True)
        gradient = gradient * (
            math.sqrt(weight.size(-1)) / mag.clamp_min(torch.finfo(gradient.dtype).eps)
        )
        overlap = weight.mT @ gradient
        dual = -0.25 * (overlap + overlap.mT)
        for dual_step in range(self.config.dual_steps - 1):
            candidate = self.sign_fn(gradient + 2.0 * (weight @ dual))
            overlap = weight.mT @ candidate
            step_size = self.config.dual_lr * (1.0 - dual_step / self.config.dual_steps)
            dual = dual - step_size * (overlap + overlap.mT)
        candidate = self.sign_fn(gradient + 2.0 * (weight @ dual))
        overlap = weight.mT @ candidate
        return candidate - weight @ (0.5 * (overlap + overlap.mT))

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            for params in self._matrix_batches(active):
                scales = torch.stack(
                    [self.state[p]["stiefel_scale"] for p in params]
                )[:, None, None]
                grads = []
                for p in params:
                    g = p.grad
                    assert g is not None
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(self.config.momentum).add_(g)
                    grads.append(g.add(buf, alpha=self.config.momentum) if self.config.nesterov else buf)
                weight = self._stack_tall(params) / scales
                direction = self._direction(weight, self._stack_tall(grads))
                rows, cols = params[0].shape
                mult = (
                    0.2 * math.sqrt(max(rows, cols))
                    if self.config.adjust_lr_fn == "match_rms_adamw"
                    else math.sqrt(max(1.0, rows / cols))
                )
                lr = group["lr"] * mult
                candidate = weight - lr * (direction / scales)
                retracted = stiefel_retraction_fast(
                    candidate, backend=self.config.retraction
                )
                self._copy_matrices(params, retracted * scales)
        return loss


def _ensure_jit_runtime() -> None:
    """Ensure ninja and CUDA runtime libs are visible to FlashInfer JIT."""
    py_bin = str(Path(sys.executable).parent)
    if py_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{py_bin}:{os.environ.get('PATH', '')}"
    nvcc = shutil.which("nvcc")
    if nvcc:
        lib64 = Path(nvcc).resolve().parent.parent / "lib64"
        for cudart in sorted(lib64.glob("libcudart.so.*")):
            ctypes.CDLL(str(cudart), mode=ctypes.RTLD_GLOBAL)
            break


def _make_sign_fn(device: torch.device, config: MuonConfig) -> Callable[[Tensor], Tensor]:
    if device.type == "cuda":
        if GramNewtonSchulz is None or polar_express_coefficients is None:
            raise RuntimeError(
                "gram-newton-schulz-ampere is required for StiefelMuon on CUDA. "
                "Install it from https://github.com/afrenkai/Gram-Newton-Schulz-Ampere.git"
            )
        _ensure_jit_runtime()
        is_sm8x = torch.cuda.get_device_capability(device)[0] == 8
        use_cutlass = bool(is_sm8x and cutlass_is_installed is not None and cutlass_is_installed())
        backend = "cutlass" if use_cutlass else "triton"
        coeffs = polar_express_coefficients()[: config.ns_steps]
        restarts = (2,) if config.ns_steps > 2 else ()
        return GramNewtonSchulz(
            ns_backend=backend,
            ns_coefficients=coeffs,
            gram_newton_schulz_reset_iterations=restarts,
        )
    return matrix_sign_svd


def configure_optimizers(
    model: nn.Module,
    emb_weight: nn.Parameter,
    lr: float,
    weight_decay: float = 1e-2,
    muon_cfg: MuonConfig | None = None,
) -> list[torch.optim.Optimizer]:
    """Split hidden 2D matrices onto StiefelMuon / Muon and 1D/embeddings onto AdamW."""
    if muon_cfg is None:
        return [torch.optim.AdamW(list(model.parameters()) + [emb_weight], lr=lr, weight_decay=weight_decay)]

    decay, no_decay, matrix_weights = [], [emb_weight], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_hidden_matrix = (
            p.ndim == 2
            and p.numel() >= muon_cfg.min_elements
            and not name.startswith(("in_proj", "out_proj", "time_mlp"))
            and "adaLN" not in name
        )
        if is_hidden_matrix:
            matrix_weights.append(p)
        elif p.ndim < 2 or name.endswith("bias") or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    adamw = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    if not matrix_weights:
        return [adamw]

    if muon_cfg.geometry == "stiefel":
        sign_fn = _make_sign_fn(matrix_weights[0].device, muon_cfg)
        mat_opt: torch.optim.Optimizer = StiefelMuon(matrix_weights, lr, muon_cfg, sign_fn, True)
    else:
        mat_opt = torch.optim.Muon(
            matrix_weights,
            lr=lr * muon_cfg.lr_scale,
            weight_decay=muon_cfg.weight_decay,
            momentum=muon_cfg.momentum,
            nesterov=muon_cfg.nesterov,
            ns_steps=muon_cfg.ns_steps,
            adjust_lr_fn=muon_cfg.adjust_lr_fn,
        )
    return [adamw, mat_opt]
