import math
import torch
from torch import Tensor

from cutlass_attn import CutlassAttentionJVP, cutlass_attn_available


def ref_attn(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    scores = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhij,bhjd->bhid", probs, v)


def run_case(B: int, H: int, L: int, D: int, dtype: torch.dtype) -> None:
    scale = 1.0 / math.sqrt(D)
    g = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g, requires_grad=True)
    k = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g, requires_grad=True)
    v = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g, requires_grad=True)
    dq = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g)
    dk = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g)
    dv = torch.randn(B, H, L, D, device="cuda", dtype=dtype, generator=g)

    def cutlass_fn(q_, k_, v_):
        return CutlassAttentionJVP.apply(q_.contiguous(), k_.contiguous(), v_.contiguous(), scale)[0]

    # 1. Forward + JVP parity against float64-reference cast back, or float32 exact
    with torch.no_grad():
        o_c, do_c = torch.func.jvp(cutlass_fn, (q, k, v), (dq, dk, dv))
        o_r, do_r = torch.func.jvp(
            lambda q_, k_, v_: ref_attn(q_.float(), k_.float(), v_.float(), scale),
            (q, k, v),
            (dq, dk, dv),
        )

    tol = 2e-5 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
    fwd_err = (o_c.float() - o_r).abs().max().item()
    jvp_err = (do_c.float() - do_r).abs().max().item()
    assert fwd_err < tol, f"fwd err {fwd_err} >= {tol}"
    assert jvp_err < tol, f"jvp err {jvp_err} >= {tol}"

    # 2. Backward parity
    grad_out = torch.randn_like(q)
    out_c = cutlass_fn(q, k, v)
    dq_c, dk_c, dv_c = torch.autograd.grad(out_c, (q, k, v), grad_out)

    out_r = ref_attn(q.float(), k.float(), v.float(), scale)
    dq_r, dk_r, dv_r = torch.autograd.grad(out_r, (q, k, v), grad_out.float())

    bwd_errs = [
        (dq_c.float() - dq_r).abs().max().item(),
        (dk_c.float() - dk_r).abs().max().item(),
        (dv_c.float() - dv_r).abs().max().item(),
    ]
    for err in bwd_errs:
        assert err < tol, f"bwd err {err} >= {tol}"

    print(
        f"PASS ({B},{H},{L},{D}) {str(dtype).split('.')[-1]:8s} | "
        f"fwd={fwd_err:.2e} jvp={jvp_err:.2e} bwd={[round(e, 7) for e in bwd_errs]}"
    )


def main() -> None:
    print("GPU:", torch.cuda.get_device_name(0), "| cutlass_attn_available:", cutlass_attn_available())
    assert cutlass_attn_available(), "CUTLASS attention kernel not available on this host"
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for L, D in [(32, 64), (37, 48), (64, 64), (128, 128)]:
            run_case(2, 4, L, D, dtype)


if __name__ == "__main__":
    main()
