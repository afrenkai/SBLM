"""Jacobi-Cholesky-QR Stiefel retraction with JIT CUDA C++ / Tensor Core kernels.

Supports Turing (SM75 / T4), Ampere (SM80), Hopper (SM90), and Blackwell (SM100)
via PyTorch's ``load_inline`` CUDA C++ extension + cuBLAS Tensor Cores, with an
automatic PyTorch fallback if ``nvcc`` is unavailable.

For StiefelMuon steps ``M = W - lr * D`` where ``W^T W = I_n`` and ``D`` is
tangent with ``||D||_2 <= 1``, the Gram matrix satisfies:

    G = M^T M = I_n + lr^2 D^T D,   kappa(G) <= 1 + lr^2.

Because ``G`` is already O(lr^2)-close to ``I_n``:
1. ``L1 = tril(G, -1) + diag(sqrt(diag(G)))`` is O(lr^4)-accurate with 0 GEMMs.
2. Each Jacobi-Cholesky pass ``G - L L^T`` + diagonal/lower update squares
   away higher-order error (O(lr^6) after 1 pass, O(lr^10) after 2).
3. Newton-Schulz inverse ``X <- X (2I - L X)`` starting from ``2I - L``
   yields ``L^{-1}`` with pure GEMMs, and ``Q = M @ X^T`` matches the positive-
   diagonal QR factor without calling cuSOLVER ``geqrf``/``orgqr`` or ``trsm``.

The ``cutlass_tc`` backend additionally decomposes ``M = M_hi + M_lo`` into two
low-precision halves (``float16`` on SM75 Turing / ``bfloat16`` on SM80+) and
factors ``L = I_n + Delta`` / ``X = I_n + Phi`` in perturbation form so all
batched GEMMs execute on Tensor Cores with FP32 accumulation.
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Literal
import warnings

import torch
from torch import Tensor

_EPS = 1e-30
_CUDA_EXT: object | None = None
_CUDA_EXT_TRIED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

constexpr float kEps = 1e-30f;
constexpr int kBlockThreads = 256;

__global__ void jacobi_init_lower_kernel(
    const float* __restrict__ gram,
    float* __restrict__ lower,
    int n
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int row = idx / n;
    int col = idx - row * n;
    int off = b * nn + idx;
    float out_val = 0.0f;
    if (row > col) {
        out_val = gram[off];
    } else if (row == col) {
        float g = gram[off];
        out_val = sqrtf(g > kEps ? g : kEps);
    }
    lower[off] = out_val;
}

__global__ void jacobi_update_kernel(
    const float* __restrict__ gram,
    const float* __restrict__ lower_in,
    const float* __restrict__ prod,
    float* __restrict__ lower_out,
    float* __restrict__ inv0,
    int n,
    bool emit_inv0
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int row = idx / n;
    int col = idx - row * n;
    int base = b * nn;
    int off = base + idx;
    float l_new = 0.0f;
    if (row > col) {
        float res = gram[off] - prod[off];
        l_new = lower_in[off] + res / lower_in[base + col * n + col];
    } else if (row == col) {
        float res = gram[off] - prod[off];
        float l_val = lower_in[off];
        float sq = l_val * l_val + res;
        l_new = sqrtf(sq > kEps ? sq : kEps);
    }
    lower_out[off] = l_new;
    if (emit_inv0) {
        inv0[off] = (row == col) ? (2.0f - l_new) : (-l_new);
    }
}

__global__ void eye2_minus_kernel(
    const float* __restrict__ prod,
    float* __restrict__ out,
    int n
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int row = idx / n;
    int col = idx - row * n;
    int off = b * nn + idx;
    float p = prod[off];
    out[off] = (row == col) ? (2.0f - p) : (-p);
}

template <typename low_t>
__global__ void split_low_kernel(
    const float* __restrict__ src,
    low_t* __restrict__ hi,
    low_t* __restrict__ lo,
    int rc
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rc) return;
    int off = b * rc + idx;
    float v = src[off];
    low_t h = static_cast<low_t>(v);
    hi[off] = h;
    lo[off] = static_cast<low_t>(v - static_cast<float>(h));
}

template <typename low_t>
__global__ void gram3_init_delta_kernel(
    const float* __restrict__ a,
    const float* __restrict__ bmat,
    const float* __restrict__ cmat,
    float* __restrict__ gmi,
    float* __restrict__ delta,
    low_t* __restrict__ delta_low,
    int n
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int row = idx / n;
    int col = idx - row * n;
    int base = b * nn;
    int off = base + idx;
    int off_t = base + col * n + row;
    float g = a[off] + bmat[off] + bmat[off_t] + cmat[off];
    gmi[off] = (row == col) ? (g - 1.0f) : g;
    float d = 0.0f;
    if (row > col) {
        d = g;
    } else if (row == col) {
        d = sqrtf(g > kEps ? g : kEps) - 1.0f;
    }
    delta[off] = d;
    delta_low[off] = static_cast<low_t>(d);
}

template <typename low_t>
__global__ void jacobi_delta_update_kernel(
    const float* __restrict__ gmi,
    const float* __restrict__ d_in,
    const float* __restrict__ ddt,
    float* __restrict__ d_out,
    low_t* __restrict__ delta_low,
    int n
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int row = idx / n;
    int col = idx - row * n;
    int base = b * nn;
    int off = base + idx;
    float d_new = 0.0f;
    if (row > col) {
        float din = d_in[off];
        float res = gmi[off] - din - ddt[off];
        d_new = din + res / (1.0f + d_in[base + col * n + col]);
    } else if (row == col) {
        float din = d_in[off];
        float res = gmi[off] - 2.0f * din - ddt[off];
        float d_old = 1.0f + din;
        float sq = d_old * d_old + res;
        d_new = sqrtf(sq > kEps ? sq : kEps) - 1.0f;
    }
    d_out[off] = d_new;
    delta_low[off] = static_cast<low_t>(d_new);
}

template <typename low_t>
__global__ void phi_low_kernel(
    const float* __restrict__ delta,
    const float* __restrict__ d2,
    const float* __restrict__ d3,
    low_t* __restrict__ phi_low,
    int n
) {
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (idx >= nn) return;
    int off = b * nn + idx;
    phi_low[off] = static_cast<low_t>(-delta[off] + d2[off] - d3[off]);
}

void jacobi_init_lower_cuda(torch::Tensor gram, torch::Tensor lower) {
    int b = gram.size(0), n = gram.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    jacobi_init_lower_kernel<<<grid, kBlockThreads>>>(
        gram.data_ptr<float>(), lower.data_ptr<float>(), n
    );
}

void jacobi_update_cuda(
    torch::Tensor gram,
    torch::Tensor lower_in,
    torch::Tensor prod,
    torch::Tensor lower_out,
    torch::Tensor inv0,
    bool emit_inv0
) {
    int b = gram.size(0), n = gram.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    jacobi_update_kernel<<<grid, kBlockThreads>>>(
        gram.data_ptr<float>(),
        lower_in.data_ptr<float>(),
        prod.data_ptr<float>(),
        lower_out.data_ptr<float>(),
        inv0.data_ptr<float>(),
        n,
        emit_inv0
    );
}

void eye2_minus_cuda(torch::Tensor prod, torch::Tensor out) {
    int b = prod.size(0), n = prod.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    eye2_minus_kernel<<<grid, kBlockThreads>>>(
        prod.data_ptr<float>(), out.data_ptr<float>(), n
    );
}

void split_low_cuda(torch::Tensor src, torch::Tensor hi, torch::Tensor lo) {
    int b = src.size(0), rc = src.size(1) * src.size(2);
    dim3 grid((rc + kBlockThreads - 1) / kBlockThreads, b);
    if (hi.scalar_type() == torch::kHalf) {
        split_low_kernel<at::Half><<<grid, kBlockThreads>>>(
            src.data_ptr<float>(), hi.data_ptr<at::Half>(), lo.data_ptr<at::Half>(), rc
        );
    } else {
        split_low_kernel<at::BFloat16><<<grid, kBlockThreads>>>(
            src.data_ptr<float>(), hi.data_ptr<at::BFloat16>(), lo.data_ptr<at::BFloat16>(), rc
        );
    }
}

void gram3_init_delta_cuda(
    torch::Tensor a,
    torch::Tensor bmat,
    torch::Tensor cmat,
    torch::Tensor gmi,
    torch::Tensor delta,
    torch::Tensor delta_low
) {
    int b = a.size(0), n = a.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    if (delta_low.scalar_type() == torch::kHalf) {
        gram3_init_delta_kernel<at::Half><<<grid, kBlockThreads>>>(
            a.data_ptr<float>(), bmat.data_ptr<float>(), cmat.data_ptr<float>(),
            gmi.data_ptr<float>(), delta.data_ptr<float>(), delta_low.data_ptr<at::Half>(), n
        );
    } else {
        gram3_init_delta_kernel<at::BFloat16><<<grid, kBlockThreads>>>(
            a.data_ptr<float>(), bmat.data_ptr<float>(), cmat.data_ptr<float>(),
            gmi.data_ptr<float>(), delta.data_ptr<float>(), delta_low.data_ptr<at::BFloat16>(), n
        );
    }
}

void jacobi_delta_update_cuda(
    torch::Tensor gmi,
    torch::Tensor d_in,
    torch::Tensor ddt,
    torch::Tensor d_out,
    torch::Tensor delta_low
) {
    int b = gmi.size(0), n = gmi.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    if (delta_low.scalar_type() == torch::kHalf) {
        jacobi_delta_update_kernel<at::Half><<<grid, kBlockThreads>>>(
            gmi.data_ptr<float>(), d_in.data_ptr<float>(), ddt.data_ptr<float>(),
            d_out.data_ptr<float>(), delta_low.data_ptr<at::Half>(), n
        );
    } else {
        jacobi_delta_update_kernel<at::BFloat16><<<grid, kBlockThreads>>>(
            gmi.data_ptr<float>(), d_in.data_ptr<float>(), ddt.data_ptr<float>(),
            d_out.data_ptr<float>(), delta_low.data_ptr<at::BFloat16>(), n
        );
    }
}

void phi_low_cuda(
    torch::Tensor delta,
    torch::Tensor d2,
    torch::Tensor d3,
    torch::Tensor phi_low
) {
    int b = delta.size(0), n = delta.size(1);
    dim3 grid((n * n + kBlockThreads - 1) / kBlockThreads, b);
    if (phi_low.scalar_type() == torch::kHalf) {
        phi_low_kernel<at::Half><<<grid, kBlockThreads>>>(
            delta.data_ptr<float>(), d2.data_ptr<float>(), d3.data_ptr<float>(),
            phi_low.data_ptr<at::Half>(), n
        );
    } else {
        phi_low_kernel<at::BFloat16><<<grid, kBlockThreads>>>(
            delta.data_ptr<float>(), d2.data_ptr<float>(), d3.data_ptr<float>(),
            phi_low.data_ptr<at::BFloat16>(), n
        );
    }
}
"""

_CPP_SRC = """
void jacobi_init_lower_cuda(torch::Tensor gram, torch::Tensor lower);
void jacobi_update_cuda(torch::Tensor gram, torch::Tensor lower_in, torch::Tensor prod, torch::Tensor lower_out, torch::Tensor inv0, bool emit_inv0);
void eye2_minus_cuda(torch::Tensor prod, torch::Tensor out);
void split_low_cuda(torch::Tensor src, torch::Tensor hi, torch::Tensor lo);
void gram3_init_delta_cuda(torch::Tensor a, torch::Tensor bmat, torch::Tensor cmat, torch::Tensor gmi, torch::Tensor delta, torch::Tensor delta_low);
void jacobi_delta_update_cuda(torch::Tensor gmi, torch::Tensor d_in, torch::Tensor ddt, torch::Tensor d_out, torch::Tensor delta_low);
void phi_low_cuda(torch::Tensor delta, torch::Tensor d2, torch::Tensor d3, torch::Tensor phi_low);
"""


def _load_cuda_ext():
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available():
        return None
    try:
        py_bin = str(Path(sys.executable).parent)
        if py_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{py_bin}:{os.environ.get('PATH', '')}"
        nvcc = shutil.which("nvcc")
        if nvcc:
            lib64 = Path(nvcc).resolve().parent.parent / "lib64"
            for cudart in sorted(lib64.glob("libcudart.so.*")):
                ctypes.CDLL(str(cudart), mode=ctypes.RTLD_GLOBAL)
                break
        from torch.utils.cpp_extension import load_inline

        _CUDA_EXT = load_inline(
            name="stiefel_jacobi_cuda_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "jacobi_init_lower_cuda",
                "jacobi_update_cuda",
                "eye2_minus_cuda",
                "split_low_cuda",
                "gram3_init_delta_cuda",
                "jacobi_delta_update_cuda",
                "phi_low_cuda",
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
            verbose=False,
        )
    except Exception as exc:
        warnings.warn(
            f"stiefel_cutlass CUDA extension unavailable ({exc}); falling back to PyTorch Jacobi-Cholesky-QR.",
            stacklevel=2,
        )
        _CUDA_EXT = None
    return _CUDA_EXT


HAS_CUTLASS_DSL = torch.cuda.is_available() and (
    os.environ.get("DELPHI_DISABLE_CUDA_EXT", "0") != "1"
)


def jacobi_cholesky_qr_torch(
    matrices: Tensor,
    *,
    cholesky_steps: int = 1,
    inv_steps: int = 1,
) -> Tensor:
    """Compute positive-diagonal Stiefel retraction via Jacobi-Cholesky-QR."""
    if matrices.ndim != 3 or matrices.size(-2) < matrices.size(-1):
        raise ValueError(
            f"Expected (B, m, n) with m >= n, got {tuple(matrices.shape)}"
        )
    if cholesky_steps < 1 or inv_steps < 1:
        raise ValueError("cholesky_steps and inv_steps must be >= 1.")

    work = matrices.to(torch.promote_types(matrices.dtype, torch.float32))
    n = work.size(-1)
    gram = torch.bmm(work.mT, work)

    lower = torch.tril(gram, diagonal=-1)
    lower.diagonal(dim1=-2, dim2=-1).copy_(
        gram.diagonal(dim1=-2, dim2=-1).clamp_min(_EPS).sqrt()
    )

    for _ in range(cholesky_steps):
        residual = torch.tril(gram - torch.bmm(lower, lower.mT))
        diag = lower.diagonal(dim1=-2, dim2=-1)
        lower = lower + torch.tril(residual / diag.unsqueeze(-2), diagonal=-1)
        diag_sq = (diag * diag + residual.diagonal(dim1=-2, dim2=-1)).clamp_min(_EPS)
        lower.diagonal(dim1=-2, dim2=-1).copy_(diag_sq.sqrt())

    eye2 = torch.eye(n, device=work.device, dtype=work.dtype).mul_(2.0)
    inv_lower = eye2 - lower
    for _ in range(inv_steps):
        inv_lower = torch.bmm(inv_lower, eye2 - torch.bmm(lower, inv_lower))

    return torch.bmm(work, inv_lower.mT).to(matrices.dtype)


def jacobi_cholesky_qr_cutlass(
    matrices: Tensor,
    *,
    cholesky_steps: int = 1,
    inv_steps: int = 1,
) -> Tensor:
    """CUDA C++ fused triangular/diagonal passes + cuBLAS FP32 batched GEMMs."""
    if not matrices.is_cuda:
        return jacobi_cholesky_qr_torch(
            matrices, cholesky_steps=cholesky_steps, inv_steps=inv_steps
        )
    ext = _load_cuda_ext()
    if ext is None:
        return jacobi_cholesky_qr_torch(
            matrices, cholesky_steps=cholesky_steps, inv_steps=inv_steps
        )
    if matrices.ndim != 3 or matrices.size(-2) < matrices.size(-1):
        raise ValueError(
            f"Expected (B, m, n) with m >= n, got {tuple(matrices.shape)}"
        )
    if cholesky_steps < 1 or inv_steps < 1:
        raise ValueError("cholesky_steps and inv_steps must be >= 1.")

    work = matrices.to(torch.promote_types(matrices.dtype, torch.float32)).contiguous()
    gram = torch.bmm(work.mT, work)
    lower = torch.empty_like(gram)
    lower_next = torch.empty_like(gram)
    prod = torch.empty_like(gram)
    inv_lower = torch.empty_like(gram)

    ext.jacobi_init_lower_cuda(gram, lower)
    for step_idx in range(cholesky_steps):
        torch.bmm(lower, lower.mT, out=prod)
        emit_inv0 = step_idx == cholesky_steps - 1
        ext.jacobi_update_cuda(gram, lower, prod, lower_next, inv_lower, emit_inv0)
        lower, lower_next = lower_next, lower

    for _ in range(inv_steps):
        torch.bmm(lower, inv_lower, out=prod)
        ext.eye2_minus_cuda(prod, lower_next)
        inv_lower = torch.bmm(inv_lower, lower_next)

    return torch.bmm(work, inv_lower.mT).to(matrices.dtype)


def jacobi_cholesky_qr_cutlass_tc(
    matrices: Tensor,
    *,
    cholesky_steps: int = 1,
) -> Tensor:
    """Delta-split FP16 (SM75+) or BF16 (SM80+) Tensor Core retraction via CUDA C++."""
    if not matrices.is_cuda:
        return jacobi_cholesky_qr_torch(matrices, cholesky_steps=cholesky_steps)
    ext = _load_cuda_ext()
    if ext is None:
        return jacobi_cholesky_qr_torch(matrices, cholesky_steps=cholesky_steps)
    if matrices.ndim != 3 or matrices.size(-2) < matrices.size(-1):
        raise ValueError(
            f"Expected (B, m, n) with m >= n, got {tuple(matrices.shape)}"
        )
    if cholesky_steps < 1:
        raise ValueError("cholesky_steps must be >= 1.")

    # Use float16 on SM75 Turing (T4) for hardware Tensor Cores and bfloat16 on SM80+
    tc_dtype = (
        torch.bfloat16
        if torch.cuda.get_device_capability(matrices.device)[0] >= 8
        else torch.float16
    )

    work = matrices.to(torch.promote_types(matrices.dtype, torch.float32)).contiguous()
    batch, rows, n = work.shape
    m_hi = torch.empty((batch, rows, n), device=work.device, dtype=tc_dtype)
    m_lo = torch.empty_like(m_hi)
    ext.split_low_cuda(work, m_hi, m_lo)

    term_a = torch.bmm(m_hi.mT, m_hi, out_dtype=torch.float32)
    term_b = torch.bmm(m_hi.mT, m_lo, out_dtype=torch.float32)
    term_c = torch.bmm(m_lo.mT, m_lo, out_dtype=torch.float32)

    gram_minus_i = torch.empty_like(term_a)
    delta = torch.empty_like(term_a)
    delta_next = torch.empty_like(term_a)
    delta_low = torch.empty((batch, n, n), device=work.device, dtype=tc_dtype)
    ext.gram3_init_delta_cuda(term_a, term_b, term_c, gram_minus_i, delta, delta_low)

    for _ in range(cholesky_steps):
        ddt = torch.bmm(delta_low, delta_low.mT, out_dtype=torch.float32)
        ext.jacobi_delta_update_cuda(gram_minus_i, delta, ddt, delta_next, delta_low)
        delta, delta_next = delta_next, delta

    d2 = torch.bmm(delta_low, delta_low, out_dtype=torch.float32)
    d3 = torch.bmm(delta_low, d2.to(tc_dtype), out_dtype=torch.float32)
    ext.phi_low_cuda(delta, d2, d3, delta_low)

    update = torch.bmm(m_hi, delta_low.mT, out_dtype=torch.float32)
    work.add_(update)
    return work.to(matrices.dtype)


def stiefel_retraction_fast(
    matrices: Tensor,
    *,
    cholesky_steps: int = 1,
    inv_steps: int = 1,
    backend: Literal["auto", "cutlass", "cutlass_tc", "torch", "qr"] = "auto",
) -> Tensor:
    """Fast Stiefel retraction dispatching across CUDA C++ TC, CUDA C++, PyTorch, or QR."""
    if backend == "qr":
        basis, upper = torch.linalg.qr(matrices, mode="reduced")
        signs = torch.where(upper.diagonal(dim1=-2, dim2=-1) < 0, -1, 1)
        return basis * signs.unsqueeze(-2)
    if backend == "torch" or not matrices.is_cuda:
        return jacobi_cholesky_qr_torch(
            matrices, cholesky_steps=cholesky_steps, inv_steps=inv_steps
        )
    if backend == "cutlass_tc" or (backend == "auto" and matrices.size(-1) >= 256):
        return jacobi_cholesky_qr_cutlass_tc(matrices, cholesky_steps=cholesky_steps)
    if backend in ("cutlass", "auto"):
        return jacobi_cholesky_qr_cutlass(
            matrices, cholesky_steps=cholesky_steps, inv_steps=inv_steps
        )
    return jacobi_cholesky_qr_torch(
        matrices, cholesky_steps=cholesky_steps, inv_steps=inv_steps
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    b, m, n = 4, 256, 96
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w0 = stiefel_retraction_fast(torch.randn(b, m, n, device=dev), backend="qr")
    g = torch.randn(b, m, n, device=dev)
    d = g - w0 @ (0.5 * (w0.mT @ g + g.mT @ w0))
    u, _, vh = torch.linalg.svd(d, full_matrices=False)
    m_step = w0 - 0.02 * (u @ vh)
    q_ref = stiefel_retraction_fast(m_step, backend="qr")
    q_jac = stiefel_retraction_fast(m_step, backend="auto")
    ortho = (q_jac.mT @ q_jac - torch.eye(n, device=dev)).abs().max().item()
    diff = (q_jac - q_ref).abs().max().item()
    max_angle_step = math.sqrt((m_step.mT @ m_step - torch.eye(n, device=dev)).abs().max().item())
    print(
        f"{dev.upper()} smoke test: step~{max_angle_step:.4f}, "
        f"ortho_err={ortho:.3e}, max_diff_vs_qr={diff:.3e}"
    )
