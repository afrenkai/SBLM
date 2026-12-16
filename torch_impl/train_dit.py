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
    sigma: float = 0.05,
    diag_frac: float = 0.875,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    ce_time_pow: float = 2.0,
    eps_t: float = 1e-2,
    unif_weight: float = 0.3,
    vfm: bool = False,
    endpoint_mode: str = "none",
    time_schedule: str = "logit-normal",
    ctx_mix_prob: float = 0.65,
    ctx_low: float = 0.10,
    ctx_high: float = 0.27,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.05,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    opt_list = optimizers if isinstance(optimizers, list) else [optimizers]
    sched_list = (
        [] if schedulers is None else (schedulers if isinstance(schedulers, list) else [schedulers])
    )
    for opt in opt_list:
        opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and token_ids.is_cuda):
        loss, aux = loss_fn(
            model,
            ema_model,
            emb_weight,
            token_ids,
            sigma=sigma,
            diag_frac=diag_frac,
            logit_mean=logit_mean,
            logit_std=logit_std,
            ce_time_pow=ce_time_pow,
            eps_t=eps_t,
            unif_weight=unif_weight,
            generator=generator,
            core_fn=core_fn,
            vfm=vfm,
            endpoint_mode=endpoint_mode,
            time_schedule=time_schedule,
            ctx_mix_prob=ctx_mix_prob,
            ctx_low=ctx_low,
            ctx_high=ctx_high,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
        )
    loss.backward()
    clip_params = [p for p in list(model.parameters()) + [emb_weight] if p.requires_grad]
    nn.utils.clip_grad_norm_(clip_params, grad_clip)
    for opt in opt_list:
        opt.step()
    for sched in sched_list:
        sched.step()
    if emb_weight.requires_grad:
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
    sigma: float = 0.05,
    diag_frac: float = 0.875,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    ce_time_pow: float = 2.0,
    eps_t: float = 1e-2,
    unif_weight: float = 0.3,
    vfm: bool = False,
    endpoint_mode: str = "none",
    time_schedule: str = "logit-normal",
    ctx_mix_prob: float = 0.65,
    ctx_low: float = 0.10,
    ctx_high: float = 0.27,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.05,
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
            sigma=sigma,
            diag_frac=diag_frac,
            logit_mean=logit_mean,
            logit_std=logit_std,
            ce_time_pow=ce_time_pow,
            eps_t=eps_t,
            unif_weight=unif_weight,
            vfm=vfm,
            endpoint_mode=endpoint_mode,
            time_schedule=time_schedule,
            ctx_mix_prob=ctx_mix_prob,
            ctx_low=ctx_low,
            ctx_high=ctx_high,
            low_t_prob=low_t_prob,
            low_t_max=low_t_max,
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
