import torch
import torch.nn as nn
from torch import Tensor

from bridge_loss import loss_fn
from ema import update_ema
from embeddings import l2_normalize
from spherical_dit import SphericalDiT


def train_step(
    model: SphericalDiT,
    ema_model: SphericalDiT,
    emb_weight: nn.Parameter,
    optimizers: list[torch.optim.Optimizer] | torch.optim.Optimizer,
    schedulers: list[torch.optim.lr_scheduler.LRScheduler] | torch.optim.lr_scheduler.LRScheduler | None,
    token_ids: Tensor,
    ema_decay: float = 0.995,
    grad_clip: float = 1.0,
    generator: torch.Generator | None = None,
    core_fn=None,
    bf16: bool = False,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    opt_list = optimizers if isinstance(optimizers, list) else [optimizers]
    sched_list = (
        [] if schedulers is None else (schedulers if isinstance(schedulers, list) else [schedulers])
    )
    for opt in opt_list:
        opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and token_ids.is_cuda):
        loss, aux = loss_fn(
            model, ema_model, emb_weight, token_ids, generator=generator, core_fn=core_fn
        )
    loss.backward()
    nn.utils.clip_grad_norm_(list(model.parameters()) + [emb_weight], grad_clip)
    for opt in opt_list:
        opt.step()
    for sched in sched_list:
        sched.step()
    with torch.no_grad():
        emb_weight.copy_(l2_normalize(emb_weight))
    update_ema(ema_model, model, ema_decay)
    return loss.detach(), aux


def train_chunk(
    model: SphericalDiT,
    ema_model: SphericalDiT,
    emb_weight: nn.Parameter,
    optimizers: list[torch.optim.Optimizer] | torch.optim.Optimizer,
    schedulers: list[torch.optim.lr_scheduler.LRScheduler] | torch.optim.lr_scheduler.LRScheduler | None,
    all_ids: Tensor,
    batch_size: int,
    n_steps: int,
    ema_decay: float = 0.995,
    grad_clip: float = 1.0,
    generator: torch.Generator | None = None,
    core_fn=None,
    bf16: bool = False,
) -> tuple[float, tuple[float, float, float, float]]:
    model.train()
    ema_model.eval()
    n_data = all_ids.shape[0]
    device = all_ids.device

    total_loss = torch.zeros((), device=device)
    total_diag = torch.zeros((), device=device)
    total_slim = torch.zeros((), device=device)
    total_ce = torch.zeros((), device=device)
    total_unif = torch.zeros((), device=device)

    for step in range(n_steps):
        batch_idx = torch.randint(0, n_data, (batch_size,), device=device, generator=generator)
        batch_ids = all_ids[batch_idx]
        loss, (l_diag, l_slim, l_ce, l_unif) = train_step(
            model,
            ema_model,
            emb_weight,
            optimizers,
            schedulers,
            batch_ids,
            ema_decay=ema_decay,
            grad_clip=grad_clip,
            generator=generator,
            core_fn=core_fn,
            bf16=bf16,
        )
        total_loss += loss
        total_diag += l_diag
        total_slim += l_slim
        total_ce += l_ce
        total_unif += l_unif

    inv_n = 1.0 / n_steps
    return total_loss.item() * inv_n, (
        total_diag.item() * inv_n,
        total_slim.item() * inv_n,
        total_ce.item() * inv_n,
        total_unif.item() * inv_n,
    )
