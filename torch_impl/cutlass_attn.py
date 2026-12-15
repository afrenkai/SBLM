import ctypes
import functools
import os
from pathlib import Path
import shutil
import sys
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd import forward_ad as fwAD
from torch.utils.cpp_extension import load


def _find_cutlass_include() -> str | None:
    env_path = os.environ.get("CUTLASS_PATH")
    if env_path:
        inc = Path(env_path) / "include"
        if (inc / "cutlass" / "cutlass.h").exists():
            return str(inc)

    try:
        import flashinfer  # type: ignore[import-not-found]

        inc = Path(flashinfer.__file__).resolve().parent / "data" / "cutlass" / "include"
        if (inc / "cutlass" / "cutlass.h").exists():
            return str(inc)
    except ImportError:
        pass

    return None


_CUTLASS_AVAILABLE = bool(
    torch.cuda.is_available()
    and shutil.which("nvcc") is not None
    and _find_cutlass_include() is not None
)


def cutlass_attn_available() -> bool:
    return _CUTLASS_AVAILABLE


@functools.lru_cache(maxsize=1)
def _load_cutlass_ext():
    py_bin = str(Path(sys.executable).parent)
    if py_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{py_bin}:{os.environ.get('PATH', '')}"
    nvcc = shutil.which("nvcc")
    if nvcc:
        lib64 = Path(nvcc).resolve().parent.parent / "lib64"
        for cudart in sorted(lib64.glob("libcudart.so.*")):
            ctypes.CDLL(str(cudart), mode=ctypes.RTLD_GLOBAL)
            break
    cutlass_inc = _find_cutlass_include()
    if cutlass_inc is None:
        raise RuntimeError(
            "CUTLASS headers not found. Install flashinfer-python or set CUTLASS_PATH."
        )
    src = Path(__file__).with_name("cutlass_attn_jvp.cu")
    major, minor = torch.cuda.get_device_capability()
    return load(
        name=f"sblm_cutlass_attn_jvp_sm{major}{minor}",
        sources=[str(src)],
        extra_include_paths=[cutlass_inc],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )


@torch.library.custom_op("sblm::cutlass_attn_fwd", mutates_args=())
def _op_fwd(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    return _load_cutlass_ext().fwd(q, k, v, scale)


@_op_fwd.register_fake
def _(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
    del k, v, scale
    b, h, l, _ = q.shape
    return torch.empty_like(q), q.new_empty((b, h, l), dtype=torch.float32)


@torch.library.custom_op("sblm::cutlass_attn_jvp", mutates_args=())
def _op_jvp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    o: Tensor,
    lse: Tensor,
    scale: float,
) -> Tensor:
    return _load_cutlass_ext().jvp(q, k, v, dq, dk, dv, o, lse, scale)


@_op_jvp.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    o: Tensor,
    lse: Tensor,
    scale: float,
) -> Tensor:
    del k, v, dq, dk, dv, o, lse, scale
    return torch.empty_like(q)


@torch.library.custom_op("sblm::cutlass_attn_bwd", mutates_args=())
def _op_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
    grad_o: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    return _load_cutlass_ext().bwd(q, k, v, o, lse, grad_o, scale)


@_op_bwd.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    lse: Tensor,
    grad_o: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    del o, lse, grad_o, scale
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_fwd_ctx(ctx, inputs, output) -> None:
    q, k, v, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.scale = scale


def _bwd_fwd(ctx, grad_out: Tensor | None, _grad_lse):
    if grad_out is None:
        return None, None, None, None
    q, k, v, out, lse = ctx.saved_tensors
    dq, dk, dv = _op_bwd(q, k, v, out, lse, grad_out.contiguous(), ctx.scale)
    return dq, dk, dv, None


_op_fwd.register_autograd(_bwd_fwd, setup_context=_setup_fwd_ctx)


def cutlass_attention(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Attention dispatching non-dual calls to Flash/SDPA and dual calls to CUTLASS/CuTe fwAD."""
    if q.is_cuda and cutlass_attn_available():
        qp, qt = fwAD.unpack_dual(q)
        kp, kt = fwAD.unpack_dual(k)
        vp, vt = fwAD.unpack_dual(v)
        if qt is None and kt is None and vt is None:
            return F.scaled_dot_product_attention(qp, kp, vp, scale=scale)
        qc, kc, vc = qp.contiguous(), kp.contiguous(), vp.contiguous()
        out, lse = _op_fwd(qc, kc, vc, float(scale))
        with torch.no_grad():
            dq = torch.zeros_like(qc) if qt is None else qt.contiguous()
            dk = torch.zeros_like(kc) if kt is None else kt.contiguous()
            dv = torch.zeros_like(vc) if vt is None else vt.contiguous()
            dout = _op_jvp(qc, kc, vc, dq, dk, dv, out, lse, float(scale))
        return fwAD.make_dual(out, dout)
    attn_logits = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    attn_weights = torch.softmax(attn_logits, dim=-1)
    return torch.einsum("bhij,bhjd->bhid", attn_weights, v)


def cutlass_attention_jvp(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dq: Tensor,
    dk: Tensor,
    dv: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Explicit plain-tensor `(out, dout)` attention JVP compatible with full-graph torch.compile."""
    if q.is_cuda and cutlass_attn_available():
        qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
        out, lse = _op_fwd(qc, kc, vc, float(scale))
        with torch.no_grad():
            dout = _op_jvp(
                qc,
                kc,
                vc,
                dq.contiguous(),
                dk.contiguous(),
                dv.contiguous(),
                out,
                lse,
                float(scale),
            )
        return out, dout
    attn_logits = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    probs = torch.softmax(attn_logits, dim=-1)
    out = torch.einsum("bhij,bhjd->bhid", probs, v)
    d_logits = (
        torch.einsum("bhid,bhjd->bhij", dq, k) + torch.einsum("bhid,bhjd->bhij", q, dk)
    ) * scale
    weighted = probs * d_logits
    d_probs = weighted - probs * weighted.sum(dim=-1, keepdim=True)
    dout = torch.einsum("bhij,bhjd->bhid", probs, dv) + torch.einsum("bhij,bhjd->bhid", d_probs, v)
    return out, dout
