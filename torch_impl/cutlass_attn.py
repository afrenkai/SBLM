import ctypes
import functools
import os
from pathlib import Path
import shutil
import sys
import torch
from torch import Tensor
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
    return load(
        name="sblm_cutlass_attn_jvp",
        sources=[str(src)],
        extra_include_paths=[cutlass_inc],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_80,code=compute_80",
        ],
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


class CutlassAttentionJVP(torch.autograd.Function):
    @staticmethod
    def forward(q: Tensor, k: Tensor, v: Tensor, scale: float) -> tuple[Tensor, Tensor]:
        return _op_fwd(q, k, v, scale)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        q, k, v, scale = inputs
        out, lse = output
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(lse)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.save_for_forward(q, k, v, out, lse)
        ctx.scale = scale

    @staticmethod
    def jvp(ctx, dq: Tensor | None, dk: Tensor | None, dv: Tensor | None, _dscale):
        q, k, v, out, lse = ctx.saved_for_forward
        dq = torch.zeros_like(q) if dq is None else dq.contiguous()
        dk = torch.zeros_like(k) if dk is None else dk.contiguous()
        dv = torch.zeros_like(v) if dv is None else dv.contiguous()
        dout = _op_jvp(q, k, v, dq, dk, dv, out, lse, ctx.scale)
        return dout, None

    @staticmethod
    def backward(ctx, grad_out: Tensor | None, _grad_lse):
        if grad_out is None:
            return None, None, None, None
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = _op_bwd(q, k, v, out, lse, grad_out.contiguous(), ctx.scale)
        return dq, dk, dv, None


def cutlass_attention(q: Tensor, k: Tensor, v: Tensor, scale: float) -> Tensor:
    """Fused SM80 CUTLASS/CuTe attention with native forward-mode JVP and backward."""
    if q.is_cuda and cutlass_attn_available():
        return CutlassAttentionJVP.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), float(scale)
        )[0]
    attn_logits = torch.einsum("bhid,bhjd->bhij", q, k) * scale
    attn_weights = torch.softmax(attn_logits, dim=-1)
    return torch.einsum("bhij,bhjd->bhid", attn_weights, v)
