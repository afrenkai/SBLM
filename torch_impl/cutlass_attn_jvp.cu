#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cute/tensor.hpp"

#include <cmath>
#include <limits>

namespace sblm_cutlass {

constexpr int kBM = 16;
constexpr int kBN = 16;
constexpr int kLanes = 8;
constexpr int kThreads = kBM * kLanes;  // 128 threads (4 warps)
constexpr int kMaxAllowedD = 128;

__device__ __forceinline__ float warp_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xffffffff, val, 4);
  val += __shfl_xor_sync(0xffffffff, val, 2);
  val += __shfl_xor_sync(0xffffffff, val, 1);
  return val;
}

template <typename scalar_t, int kMaxD>
__device__ __forceinline__ void load_kv_tile(
    const scalar_t* __restrict__ src_bh,
    float smem_tile[kBN][kMaxD],
    int tile_start,
    int L,
    int D) {
  auto gSrc = cute::make_tensor(
      cute::make_gmem_ptr(src_bh),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  auto sTile = cute::make_tensor(
      cute::make_smem_ptr(&smem_tile[0][0]),
      cute::make_layout(cute::make_shape(cute::Int<kBN>{}, cute::Int<kMaxD>{}),
                        cute::make_stride(cute::Int<kMaxD>{}, cute::Int<1>{})));
  const int total = kBN * D;
  for (int idx = threadIdx.x; idx < total; idx += kThreads) {
    const int n = idx / D;
    const int d = idx - n * D;
    const int g_n = tile_start + n;
    sTile(n, d) = (g_n < L) ? static_cast<float>(gSrc(g_n, d)) : 0.0f;
  }
}

template <typename scalar_t, int kMaxD>
__global__ void attn_fwd_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    scalar_t* __restrict__ O,
    float* __restrict__ LSE,
    int L,
    int D,
    float scale) {
  constexpr int kMaxK = kMaxD / kLanes;
  const int bh = blockIdx.y;
  const int row_base = blockIdx.x * kBM;
  const int row_local = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int row = row_base + row_local;
  const int bh_off = bh * L * D;

  const scalar_t* q_bh = Q + bh_off;
  const scalar_t* k_bh = K + bh_off;
  const scalar_t* v_bh = V + bh_off;
  scalar_t* o_bh = O + bh_off;
  float* lse_bh = LSE + bh * L;

  auto gQ = cute::make_tensor(
      cute::make_gmem_ptr(q_bh),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  auto gO = cute::make_tensor(
      cute::make_gmem_ptr(o_bh),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));

  __shared__ float sK[kBN][kMaxD];
  __shared__ float sV[kBN][kMaxD];

  float q_reg[kMaxK];
  float o_reg[kMaxK];
#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    const int d = lane + kLanes * k;
    q_reg[k] = (row < L && d < D) ? static_cast<float>(gQ(row, d)) : 0.0f;
    o_reg[k] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int tile_start = 0; tile_start < L; tile_start += kBN) {
    load_kv_tile<scalar_t, kMaxD>(k_bh, sK, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(v_bh, sV, tile_start, L, D);
    __syncthreads();

    const int tile_len = min(kBN, L - tile_start);
    float scores[kBN];
    float m_tile = -INFINITY;

    for (int j = 0; j < tile_len; ++j) {
      float partial = 0.0f;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        const int d = lane + kLanes * k;
        if (d < D) {
          partial += q_reg[k] * sK[j][d];
        }
      }
      const float s_ij = warp_reduce_sum_8(partial) * scale;
      scores[j] = s_ij;
      m_tile = fmaxf(m_tile, s_ij);
    }

    if (row < L) {
      const float m_new = fmaxf(m_i, m_tile);
      const float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
      l_i *= alpha;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        o_reg[k] *= alpha;
      }

      for (int j = 0; j < tile_len; ++j) {
        const float w = expf(scores[j] - m_new);
        l_i += w;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
          const int d = lane + kLanes * k;
          if (d < D) {
            o_reg[k] += w * sV[j][d];
          }
        }
      }
      m_i = m_new;
    }
    __syncthreads();
  }

  if (row < L) {
    const float inv_l = 1.0f / l_i;
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      const int d = lane + kLanes * k;
      if (d < D) {
        gO(row, d) = static_cast<scalar_t>(o_reg[k] * inv_l);
      }
    }
    if (lane == 0) {
      lse_bh[row] = m_i + logf(l_i);
    }
  }
}

template <typename scalar_t, int kMaxD>
__global__ void attn_jvp_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ dQ,
    const scalar_t* __restrict__ dK,
    const scalar_t* __restrict__ dV,
    const scalar_t* __restrict__ O,
    const float* __restrict__ LSE,
    scalar_t* __restrict__ dO,
    int L,
    int D,
    float scale) {
  constexpr int kMaxK = kMaxD / kLanes;
  const int bh = blockIdx.y;
  const int row_base = blockIdx.x * kBM;
  const int row_local = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int row = row_base + row_local;
  const int bh_off = bh * L * D;

  auto make_mat = [&](const scalar_t* ptr) {
    return cute::make_tensor(
        cute::make_gmem_ptr(ptr + bh_off),
        cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  };
  auto gQ = make_mat(Q);
  auto gdQ = make_mat(dQ);
  auto gO = make_mat(O);
  auto gdO = cute::make_tensor(
      cute::make_gmem_ptr(dO + bh_off),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));

  __shared__ float sK[kBN][kMaxD];
  __shared__ float sV[kBN][kMaxD];
  __shared__ float sdK[kBN][kMaxD];
  __shared__ float sdV[kBN][kMaxD];

  float q_reg[kMaxK];
  float dq_reg[kMaxK];
  float o_reg[kMaxK];
  float do_reg[kMaxK];
#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    const int d = lane + kLanes * k;
    const bool valid = (row < L && d < D);
    q_reg[k] = valid ? static_cast<float>(gQ(row, d)) : 0.0f;
    dq_reg[k] = valid ? static_cast<float>(gdQ(row, d)) : 0.0f;
    o_reg[k] = valid ? static_cast<float>(gO(row, d)) : 0.0f;
    do_reg[k] = 0.0f;
  }
  const float lse_i = (row < L) ? LSE[bh * L + row] : 0.0f;

  for (int tile_start = 0; tile_start < L; tile_start += kBN) {
    load_kv_tile<scalar_t, kMaxD>(K + bh_off, sK, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(V + bh_off, sV, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(dK + bh_off, sdK, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(dV + bh_off, sdV, tile_start, L, D);
    __syncthreads();

    const int tile_len = min(kBN, L - tile_start);
    for (int j = 0; j < tile_len; ++j) {
      float p_qk = 0.0f;
      float p_dqk = 0.0f;
      float p_qdk = 0.0f;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        const int d = lane + kLanes * k;
        if (d < D) {
          p_qk += q_reg[k] * sK[j][d];
          p_dqk += dq_reg[k] * sK[j][d];
          p_qdk += q_reg[k] * sdK[j][d];
        }
      }
      const float s_ij = warp_reduce_sum_8(p_qk) * scale;
      const float ds_ij = (warp_reduce_sum_8(p_dqk) + warp_reduce_sum_8(p_qdk)) * scale;
      if (row < L) {
        const float p_ij = expf(s_ij - lse_i);
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
          const int d = lane + kLanes * k;
          if (d < D) {
            do_reg[k] += p_ij * (ds_ij * (sV[j][d] - o_reg[k]) + sdV[j][d]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (row < L) {
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      const int d = lane + kLanes * k;
      if (d < D) {
        gdO(row, d) = static_cast<scalar_t>(do_reg[k]);
      }
    }
  }
}

template <typename scalar_t, int kMaxD>
__global__ void attn_bwd_dq_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ O,
    const scalar_t* __restrict__ gO,
    const float* __restrict__ LSE,
    scalar_t* __restrict__ gradQ,
    float* __restrict__ D_vec,
    int L,
    int D,
    float scale) {
  constexpr int kMaxK = kMaxD / kLanes;
  const int bh = blockIdx.y;
  const int row_base = blockIdx.x * kBM;
  const int row_local = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int row = row_base + row_local;
  const int bh_off = bh * L * D;

  auto make_mat = [&](const scalar_t* ptr) {
    return cute::make_tensor(
        cute::make_gmem_ptr(ptr + bh_off),
        cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  };
  auto gQ = make_mat(Q);
  auto gOut = make_mat(O);
  auto gGradOut = make_mat(gO);
  auto gGradQ = cute::make_tensor(
      cute::make_gmem_ptr(gradQ + bh_off),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));

  __shared__ float sK[kBN][kMaxD];
  __shared__ float sV[kBN][kMaxD];

  float q_reg[kMaxK];
  float go_reg[kMaxK];
  float dq_reg[kMaxK];
  float d_partial = 0.0f;

#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    const int d = lane + kLanes * k;
    const bool valid = (row < L && d < D);
    q_reg[k] = valid ? static_cast<float>(gQ(row, d)) : 0.0f;
    go_reg[k] = valid ? static_cast<float>(gGradOut(row, d)) : 0.0f;
    const float o_val = valid ? static_cast<float>(gOut(row, d)) : 0.0f;
    d_partial += go_reg[k] * o_val;
    dq_reg[k] = 0.0f;
  }
  const float D_i = warp_reduce_sum_8(d_partial);
  const float lse_i = (row < L) ? LSE[bh * L + row] : 0.0f;
  if (row < L && lane == 0) {
    D_vec[bh * L + row] = D_i;
  }

  for (int tile_start = 0; tile_start < L; tile_start += kBN) {
    load_kv_tile<scalar_t, kMaxD>(K + bh_off, sK, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(V + bh_off, sV, tile_start, L, D);
    __syncthreads();

    const int tile_len = min(kBN, L - tile_start);
    for (int j = 0; j < tile_len; ++j) {
      float p_qk = 0.0f;
      float p_dov = 0.0f;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        const int d = lane + kLanes * k;
        if (d < D) {
          p_qk += q_reg[k] * sK[j][d];
          p_dov += go_reg[k] * sV[j][d];
        }
      }
      const float s_ij = warp_reduce_sum_8(p_qk) * scale;
      const float dp_ij = warp_reduce_sum_8(p_dov);
      if (row < L) {
        const float p_ij = expf(s_ij - lse_i);
        const float ds_scaled = p_ij * (dp_ij - D_i) * scale;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
          const int d = lane + kLanes * k;
          if (d < D) {
            dq_reg[k] += ds_scaled * sK[j][d];
          }
        }
      }
    }
    __syncthreads();
  }

  if (row < L) {
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      const int d = lane + kLanes * k;
      if (d < D) {
        gGradQ(row, d) = static_cast<scalar_t>(dq_reg[k]);
      }
    }
  }
}

template <typename scalar_t, int kMaxD>
__global__ void attn_bwd_dkv_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ gO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_vec,
    scalar_t* __restrict__ gradK,
    scalar_t* __restrict__ gradV,
    int L,
    int D,
    float scale) {
  constexpr int kMaxK = kMaxD / kLanes;
  const int bh = blockIdx.y;
  const int col_base = blockIdx.x * kBN;
  const int col_local = threadIdx.x / kLanes;
  const int lane = threadIdx.x % kLanes;
  const int col = col_base + col_local;
  const int bh_off = bh * L * D;

  auto make_mat = [&](const scalar_t* ptr) {
    return cute::make_tensor(
        cute::make_gmem_ptr(ptr + bh_off),
        cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  };
  auto gK = make_mat(K);
  auto gV = make_mat(V);
  auto gGradK = cute::make_tensor(
      cute::make_gmem_ptr(gradK + bh_off),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));
  auto gGradV = cute::make_tensor(
      cute::make_gmem_ptr(gradV + bh_off),
      cute::make_layout(cute::make_shape(L, D), cute::make_stride(D, cute::Int<1>{})));

  __shared__ float sQ[kBM][kMaxD];
  __shared__ float sgO[kBM][kMaxD];
  __shared__ float sLSE[kBM];
  __shared__ float sDi[kBM];

  float k_reg[kMaxK];
  float v_reg[kMaxK];
  float dk_reg[kMaxK];
  float dv_reg[kMaxK];
#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    const int d = lane + kLanes * k;
    const bool valid = (col < L && d < D);
    k_reg[k] = valid ? static_cast<float>(gK(col, d)) : 0.0f;
    v_reg[k] = valid ? static_cast<float>(gV(col, d)) : 0.0f;
    dk_reg[k] = 0.0f;
    dv_reg[k] = 0.0f;
  }

  for (int tile_start = 0; tile_start < L; tile_start += kBM) {
    load_kv_tile<scalar_t, kMaxD>(Q + bh_off, sQ, tile_start, L, D);
    load_kv_tile<scalar_t, kMaxD>(gO + bh_off, sgO, tile_start, L, D);
    if (threadIdx.x < kBM) {
      const int g_m = tile_start + threadIdx.x;
      sLSE[threadIdx.x] = (g_m < L) ? LSE[bh * L + g_m] : 0.0f;
      sDi[threadIdx.x] = (g_m < L) ? D_vec[bh * L + g_m] : 0.0f;
    }
    __syncthreads();

    const int tile_len = min(kBM, L - tile_start);
    for (int i = 0; i < tile_len; ++i) {
      float p_qk = 0.0f;
      float p_dov = 0.0f;
#pragma unroll
      for (int k = 0; k < kMaxK; ++k) {
        const int d = lane + kLanes * k;
        if (d < D) {
          p_qk += sQ[i][d] * k_reg[k];
          p_dov += sgO[i][d] * v_reg[k];
        }
      }
      const float s_ij = warp_reduce_sum_8(p_qk) * scale;
      const float dp_ij = warp_reduce_sum_8(p_dov);
      if (col < L) {
        const float p_ij = expf(s_ij - sLSE[i]);
        const float ds_scaled = p_ij * (dp_ij - sDi[i]) * scale;
#pragma unroll
        for (int k = 0; k < kMaxK; ++k) {
          const int d = lane + kLanes * k;
          if (d < D) {
            dk_reg[k] += ds_scaled * sQ[i][d];
            dv_reg[k] += p_ij * sgO[i][d];
          }
        }
      }
    }
    __syncthreads();
  }

  if (col < L) {
#pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
      const int d = lane + kLanes * k;
      if (d < D) {
        gGradK(col, d) = static_cast<scalar_t>(dk_reg[k]);
        gGradV(col, d) = static_cast<scalar_t>(dv_reg[k]);
      }
    }
  }
}

}  // namespace sblm_cutlass

#define DISPATCH_ATTN_TYPES(TYPE, NAME, ...)                                \
  AT_DISPATCH_SWITCH(                                                       \
      TYPE, NAME,                                                           \
      AT_DISPATCH_CASE(at::ScalarType::Float, __VA_ARGS__)                  \
      AT_DISPATCH_CASE(at::ScalarType::Half, __VA_ARGS__)                   \
      AT_DISPATCH_CASE(at::ScalarType::BFloat16, __VA_ARGS__))

#define DISPATCH_HEAD_DIM(D, ...)                                            \
  do {                                                                       \
    if ((D) <= 64) {                                                         \
      constexpr int kMaxD = 64;                                              \
      __VA_ARGS__();                                                         \
    } else {                                                                 \
      constexpr int kMaxD = 128;                                             \
      __VA_ARGS__();                                                         \
    }                                                                        \
  } while (0)

static void check_attn_tensor(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 4, name, " must have shape [B, H, L, D]");
  TORCH_CHECK(t.size(-1) <= sblm_cutlass::kMaxAllowedD, name, " head_dim must be <= 128");
}

std::tuple<torch::Tensor, torch::Tensor> cutlass_attn_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    double scale) {
  check_attn_tensor(q, "q");
  check_attn_tensor(k, "k");
  check_attn_tensor(v, "v");
  const at::cuda::CUDAGuard device_guard(q.device());

  const int B = q.size(0);
  const int H = q.size(1);
  const int L = q.size(2);
  const int D = q.size(3);

  auto out = torch::empty_like(q);
  auto lse = torch::empty({B, H, L}, q.options().dtype(torch::kFloat32));
  const dim3 grid((L + sblm_cutlass::kBM - 1) / sblm_cutlass::kBM, B * H);
  const dim3 block(sblm_cutlass::kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_ATTN_TYPES(q.scalar_type(), "cutlass_attn_fwd", [&] {
    DISPATCH_HEAD_DIM(D, [&] {
      sblm_cutlass::attn_fwd_kernel<scalar_t, kMaxD><<<grid, block, 0, stream>>>(
          q.data_ptr<scalar_t>(),
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          out.data_ptr<scalar_t>(),
          lse.data_ptr<float>(),
          L,
          D,
          static_cast<float>(scale));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}

torch::Tensor cutlass_attn_jvp(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor dq,
    torch::Tensor dk,
    torch::Tensor dv,
    torch::Tensor o,
    torch::Tensor lse,
    double scale) {
  check_attn_tensor(q, "q");
  check_attn_tensor(k, "k");
  check_attn_tensor(v, "v");
  check_attn_tensor(dq, "dq");
  check_attn_tensor(dk, "dk");
  check_attn_tensor(dv, "dv");
  check_attn_tensor(o, "o");
  const at::cuda::CUDAGuard device_guard(q.device());

  const int B = q.size(0);
  const int H = q.size(1);
  const int L = q.size(2);
  const int D = q.size(3);

  auto dout = torch::empty_like(q);
  const dim3 grid((L + sblm_cutlass::kBM - 1) / sblm_cutlass::kBM, B * H);
  const dim3 block(sblm_cutlass::kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_ATTN_TYPES(q.scalar_type(), "cutlass_attn_jvp", [&] {
    DISPATCH_HEAD_DIM(D, [&] {
      sblm_cutlass::attn_jvp_kernel<scalar_t, kMaxD><<<grid, block, 0, stream>>>(
          q.data_ptr<scalar_t>(),
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          dq.data_ptr<scalar_t>(),
          dk.data_ptr<scalar_t>(),
          dv.data_ptr<scalar_t>(),
          o.data_ptr<scalar_t>(),
          lse.data_ptr<float>(),
          dout.data_ptr<scalar_t>(),
          L,
          D,
          static_cast<float>(scale));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dout;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> cutlass_attn_bwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o,
    torch::Tensor lse,
    torch::Tensor grad_o,
    double scale) {
  check_attn_tensor(q, "q");
  check_attn_tensor(k, "k");
  check_attn_tensor(v, "v");
  check_attn_tensor(o, "o");
  check_attn_tensor(grad_o, "grad_o");
  const at::cuda::CUDAGuard device_guard(q.device());

  const int B = q.size(0);
  const int H = q.size(1);
  const int L = q.size(2);
  const int D = q.size(3);

  auto grad_q = torch::empty_like(q);
  auto grad_k = torch::empty_like(k);
  auto grad_v = torch::empty_like(v);
  auto d_vec = torch::empty({B, H, L}, q.options().dtype(torch::kFloat32));

  const dim3 grid_q((L + sblm_cutlass::kBM - 1) / sblm_cutlass::kBM, B * H);
  const dim3 grid_kv((L + sblm_cutlass::kBN - 1) / sblm_cutlass::kBN, B * H);
  const dim3 block(sblm_cutlass::kThreads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_ATTN_TYPES(q.scalar_type(), "cutlass_attn_bwd", [&] {
    DISPATCH_HEAD_DIM(D, [&] {
      sblm_cutlass::attn_bwd_dq_kernel<scalar_t, kMaxD><<<grid_q, block, 0, stream>>>(
          q.data_ptr<scalar_t>(),
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          o.data_ptr<scalar_t>(),
          grad_o.data_ptr<scalar_t>(),
          lse.data_ptr<float>(),
          grad_q.data_ptr<scalar_t>(),
          d_vec.data_ptr<float>(),
          L,
          D,
          static_cast<float>(scale));
      sblm_cutlass::attn_bwd_dkv_kernel<scalar_t, kMaxD><<<grid_kv, block, 0, stream>>>(
          q.data_ptr<scalar_t>(),
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          grad_o.data_ptr<scalar_t>(),
          lse.data_ptr<float>(),
          d_vec.data_ptr<float>(),
          grad_k.data_ptr<scalar_t>(),
          grad_v.data_ptr<scalar_t>(),
          L,
          D,
          static_cast<float>(scale));
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {grad_q, grad_k, grad_v};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &cutlass_attn_fwd, "CUTLASS/CuTe SM80 attention forward");
  m.def("jvp", &cutlass_attn_jvp, "CUTLASS/CuTe SM80 attention forward-mode JVP");
  m.def("bwd", &cutlass_attn_bwd, "CUTLASS/CuTe SM80 attention backward");
}
