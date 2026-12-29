#include "cuda_backend.hpp"
#include "batch_assembler.hpp"
#include "common.hpp"
#include "gdn.hpp"
#include "../archive/legacy/src/laerc.hpp"
#include "../archive/legacy/src/laerc_v2.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ngrc {
namespace cuda {

namespace {

inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
            << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

inline void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::ostringstream oss;
        oss << "cuBLAS error at " << file << ":" << line << " (" << expr << "): status="
            << static_cast<int>(status);
        throw std::runtime_error(oss.str());
    }
}

#define CUDA_CHECK(expr)   check_cuda((expr), #expr, __FILE__, __LINE__)
#define CUBLAS_CHECK(expr) check_cublas((expr), #expr, __FILE__, __LINE__)

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { allocate(n); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void allocate(size_t n) {
        release();
        if (n == 0) return;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        count = n;
    }

    void zero_async(cudaStream_t stream) {
        if (ptr && count > 0) {
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, count * sizeof(T), stream));
        }
    }

    void upload(const T* host_src, size_t n) {
        if (n == 0) return;
        if (count < n) allocate(n);
        CUDA_CHECK(cudaMemcpy(ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload_async(const T* host_src, size_t n, cudaStream_t stream) {
        if (n == 0) return;
        if (count < n) allocate(n);
        CUDA_CHECK(cudaMemcpyAsync(ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }

    void download(T* host_dst, size_t n) const {
        if (n == 0) return;
        CUDA_CHECK(cudaMemcpy(host_dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

// Page-locked host memory: asynchronous copies from it do not stall the GPU stream.
template <typename T>
struct PinnedBuffer {
    T*     ptr = nullptr;
    size_t count = 0;

    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() { if (ptr) cudaFreeHost(ptr); }

    void allocate(size_t n) {
        if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
        ptr = nullptr;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), n * sizeof(T), cudaHostAllocDefault));
        count = n;
    }
};

// -------------------- CUDA Kernels --------------------

__global__ void build_features_kernel(
    const float* __restrict__ embed,
    const int32_t* __restrict__ ids,
    const int* __restrict__ positions,
    int d_model, int k, int p, int D_phi, int batch_size,
    float* __restrict__ out_phi)
{
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int pos = positions[b];
    float* out = out_phi + static_cast<size_t>(b) * D_phi;

    int stride = (p >= 2) ? (2 * d_model) : d_model;
    int linear_total = k * d_model;
    for (int idx = threadIdx.x; idx < linear_total; idx += blockDim.x) {
        int delay = idx / d_model;
        int dim   = idx - delay * d_model;
        int tok   = ids[pos - delay];
        float val = embed[static_cast<size_t>(tok) * d_model + dim];
        out[delay * stride + dim] = val;
        if (p >= 2) {
            out[delay * stride + d_model + dim] = val * val;
        }
    }

    if (k > 1) {
        int base = k * stride;
        int dd = d_model * d_model;
        int outer_total = (k - 1) * dd;
        for (int idx = threadIdx.x; idx < outer_total; idx += blockDim.x) {
            int delay = idx / dd;
            int rem   = idx - delay * dd;
            int row   = rem / d_model;
            int col   = rem - row * d_model;
            int tok_a = ids[pos - delay];
            int tok_b = ids[pos - delay - 1];
            float va  = embed[static_cast<size_t>(tok_a) * d_model + row];
            float vb  = embed[static_cast<size_t>(tok_b) * d_model + col];
            out[base + idx] = va * vb;
        }
    }
}

__global__ void build_features_range_kernel(
    const float* __restrict__ embed,
    const int32_t* __restrict__ ids,
    int block_pos,
    int d_model, int k, int p, int D_phi, int blk_size,
    float* __restrict__ out_phi)
{
    int b = blockIdx.x;
    if (b >= blk_size) return;

    int pos = block_pos + b;
    float* out = out_phi + static_cast<size_t>(b) * D_phi;

    int stride = (p >= 2) ? (2 * d_model) : d_model;
    int linear_total = k * d_model;
    for (int idx = threadIdx.x; idx < linear_total; idx += blockDim.x) {
        int delay = idx / d_model;
        int dim   = idx - delay * d_model;
        int tok   = ids[pos - delay];
        float val = embed[static_cast<size_t>(tok) * d_model + dim];
        out[delay * stride + dim] = val;
        if (p >= 2) {
            out[delay * stride + d_model + dim] = val * val;
        }
    }

    if (k > 1) {
        int base = k * stride;
        int dd = d_model * d_model;
        int outer_total = (k - 1) * dd;
        for (int idx = threadIdx.x; idx < outer_total; idx += blockDim.x) {
            int delay = idx / dd;
            int rem   = idx - delay * dd;
            int row   = rem / d_model;
            int col   = rem - row * d_model;
            int tok_a = ids[pos - delay];
            int tok_b = ids[pos - delay - 1];
            float va  = embed[static_cast<size_t>(tok_a) * d_model + row];
            float vb  = embed[static_cast<size_t>(tok_b) * d_model + col];
            out[base + idx] = va * vb;
        }
    }
}

__global__ void accumulate_B_range_kernel(
    const float* __restrict__ phi,
    const int32_t* __restrict__ ids,
    int block_pos, int blk_size, int D_phi,
    float* __restrict__ B)
{
    int dim = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (b >= blk_size || dim >= D_phi) return;

    int target = ids[block_pos + b + 1];
    float val  = phi[static_cast<size_t>(b) * D_phi + dim];
    atomicAdd(&B[static_cast<size_t>(target) * D_phi + dim], val);
}

__global__ void bias_silu_kernel(
    float* __restrict__ h1_pre,
    float* __restrict__ h1_act,
    const float* __restrict__ b1,
    int H, int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float x = h1_pre[idx] + b1[idx % H];
    h1_pre[idx] = x;
    h1_act[idx] = x / (1.0f + expf(-x));
}

__global__ void bias_add_kernel(
    float* __restrict__ logits,
    const float* __restrict__ b2,
    int V, int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    logits[idx] += b2[idx % V];
}

__global__ void softmax_ce_backward_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ ids,
    const int* __restrict__ positions,
    int V, int batch_size,
    float* __restrict__ dlogits,
    float* __restrict__ d_loss_accum)
{
    __shared__ float smem[256];
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int tid = threadIdx.x;
    const float* row_lg = logits + static_cast<size_t>(b) * V;
    float* row_dlg      = dlogits + static_cast<size_t>(b) * V;

    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_lg[v];
        if (val > local_max) local_max = val;
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float max_val = smem[0];

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float ex = expf(row_lg[v] - max_val);
        row_dlg[v] = ex;
        local_sum += ex;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float sum_exp = smem[0];
    float inv_b = 1.0f / static_cast<float>(batch_size);
    float scale = inv_b / sum_exp;

    for (int v = tid; v < V; v += blockDim.x) {
        row_dlg[v] *= scale;
    }
    __syncthreads();

    if (tid == 0) {
        int target = ids[positions[b] + 1];
        row_dlg[target] -= inv_b;
        float loss = (max_val + logf(sum_exp)) - row_lg[target];
        atomicAdd(d_loss_accum, loss * inv_b);
    }
}

__global__ void silu_backward_kernel(
    const float* __restrict__ h1_pre,
    const float* __restrict__ dh1_act,
    float* __restrict__ dh1_pre,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float x = h1_pre[idx];
    float sig = 1.0f / (1.0f + expf(-x));
    dh1_pre[idx] = dh1_act[idx] * sig * (1.0f + x * (1.0f - sig));
}

__global__ void sum_rows_kernel(
    const float* __restrict__ mat,
    int rows, int cols,
    float* __restrict__ out)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += mat[static_cast<size_t>(r) * cols + col];
    }
    out[col] = acc;
}

__global__ void l2_norm_sq_kernel(
    const float* __restrict__ data,
    size_t count,
    float* __restrict__ out_sq)
{
    __shared__ float smem[256];
    int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;

    float local_sq = 0.0f;
    for (size_t i = idx; i < count; i += step) {
        float val = data[i];
        local_sq += val * val;
    }
    smem[tid] = local_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0 && smem[0] != 0.0f) {
        atomicAdd(out_sq, smem[0]);
    }
}

__global__ void adamw_update_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    size_t count,
    const float* __restrict__ d_grad_sq,
    float clip_norm, float lr, float wd,
    float beta1, float beta2, float eps,
    float inv_bc1, float inv_bc2)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float grad_norm = sqrtf(*d_grad_sq);
    float clip_scale = (clip_norm > 0.0f && grad_norm > clip_norm)
                           ? (clip_norm / (grad_norm + 1e-8f))
                           : 1.0f;

    float g = grad[idx] * clip_scale;
    float m_val = beta1 * m[idx] + (1.0f - beta1) * g;
    float v_val = beta2 * v[idx] + (1.0f - beta2) * g * g;
    m[idx] = m_val;
    v[idx] = v_val;

    float m_hat = m_val * inv_bc1;
    float v_hat = v_val * inv_bc2;
    param[idx] -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * param[idx]);
}


// -------------------- LAERC v2 (LAE3) Kernels --------------------

__global__ void v2_reservoir_step_kernel(
    const int32_t* __restrict__ ids,
    const float* __restrict__ embed,
    const float* __restrict__ P_k,
    const float* __restrict__ P_v,
    const float* __restrict__ alphas,
    int d_embed, int local_k, int num_scales, int delta_dim, int D_res,
    float delta_gamma, float delta_eta,
    int start_limit, int end_limit, int num_streams,
    int* __restrict__ cursors,
    int32_t* __restrict__ local_toks,
    float* __restrict__ local_emb,
    float* __restrict__ scales,
    float* __restrict__ prev_ctx,
    float* __restrict__ delta_S,
    float* __restrict__ out_r_all,
    int32_t* __restrict__ out_targets,
    float* __restrict__ out_q_hat,
    float* __restrict__ out_q_norm)
{
    extern __shared__ float dyn_smem[];
    float* smem_red = dyn_smem;
    float* tmp_k    = smem_red + 256;
    float* tmp_v    = tmp_k + delta_dim;
    float* tmp_ctx  = tmp_v + delta_dim;

    int b = blockIdx.x;
    if (b >= num_streams) return;
    int tid = threadIdx.x;

    int d  = d_embed;
    int k  = local_k;
    int M  = num_scales;
    int ds = delta_dim;

    int32_t* s_local_toks = local_toks + static_cast<size_t>(b) * k;
    float*   s_local_emb  = local_emb  + static_cast<size_t>(b) * k * d;
    float*   s_scales     = scales     + static_cast<size_t>(b) * M * d;
    float*   s_prev_ctx   = prev_ctx   + static_cast<size_t>(b) * d;
    float*   s_delta_S    = delta_S    + static_cast<size_t>(b) * ds * ds;

    int pos = cursors[b];
    if (pos >= end_limit) {
        for (int idx = tid; idx < k; idx += blockDim.x) s_local_toks[idx] = -1;
        for (int idx = tid; idx < k * d; idx += blockDim.x) s_local_emb[idx] = 0.0f;
        for (int idx = tid; idx < M * d; idx += blockDim.x) s_scales[idx] = 0.0f;
        for (int idx = tid; idx < d; idx += blockDim.x) s_prev_ctx[idx] = 0.0f;
        for (int idx = tid; idx < ds * ds; idx += blockDim.x) s_delta_S[idx] = 0.0f;
        pos = start_limit;
        __syncthreads();
    }

    int32_t tok = ids[pos];
    if (tid == 0) {
        if (out_targets) out_targets[b] = ids[pos + 1];
        cursors[b] = pos + 1;
    }

    const float* emb = embed + static_cast<size_t>(tok) * d;

    // 1. Online associative Delta-rule write (bind previous context -> current token)
    bool do_write = (ds > 0 && k > 0 && s_local_toks[0] >= 0);
    if (do_write) {
        float local_norm_sq = 0.0f;
        for (int row = tid; row < ds; row += blockDim.x) {
            const float* pk_row = P_k + static_cast<size_t>(row) * d;
            const float* pv_row = P_v + static_cast<size_t>(row) * d;
            float kv = 0.0f;
            float vv = 0.0f;
            for (int dim = 0; dim < d; ++dim) {
                kv += pk_row[dim] * s_prev_ctx[dim];
                vv += pv_row[dim] * emb[dim];
            }
            tmp_k[row] = kv;
            tmp_v[row] = vv;
            local_norm_sq += kv * kv;
        }
        smem_red[tid] = local_norm_sq;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_red[tid] += smem_red[tid + stride];
            __syncthreads();
        }
        float norm_k = sqrtf(smem_red[0]);
        float inv_nk = (norm_k > 1e-6f) ? (1.0f / norm_k) : 0.0f;
        for (int row = tid; row < ds; row += blockDim.x) {
            tmp_k[row] *= inv_nk;
        }
        __syncthreads();

        for (int row = tid; row < ds; row += blockDim.x) {
            float* s_row = s_delta_S + static_cast<size_t>(row) * ds;
            float pred = 0.0f;
            for (int col = 0; col < ds; ++col) pred += s_row[col] * tmp_k[col];
            float err = tmp_v[row] - pred;
            float coeff = delta_eta * err;
            for (int col = 0; col < ds; ++col) {
                s_row[col] = delta_gamma * s_row[col] + coeff * tmp_k[col];
            }
        }
        __syncthreads();
    }

    // 2. Shift local NGRC window
    for (int delay = k - 1; delay >= 1; --delay) {
        float* dst_e = s_local_emb + static_cast<size_t>(delay) * d;
        const float* src_e = s_local_emb + static_cast<size_t>(delay - 1) * d;
        for (int dim = tid; dim < d; dim += blockDim.x) {
            dst_e[dim] = src_e[dim];
        }
        if (tid == 0) {
            s_local_toks[delay] = s_local_toks[delay - 1];
        }
        __syncthreads();
    }
    if (k > 0) {
        for (int dim = tid; dim < d; dim += blockDim.x) {
            s_local_emb[dim] = emb[dim];
        }
        if (tid == 0) {
            s_local_toks[0] = tok;
        }
        __syncthreads();
    }

    // 3. Update multi-scale exponential reservoir
    int total_sc = M * d;
    for (int idx = tid; idx < total_sc; idx += blockDim.x) {
        int sc  = idx / d;
        int dim = idx - sc * d;
        float alpha = alphas[sc];
        s_scales[idx] = alpha * s_scales[idx] + (1.0f - alpha) * emb[dim];
    }
    __syncthreads();

    // 4. Update context summary
    for (int dim = tid; dim < d; dim += blockDim.x) {
        float c_val = (M > 0) ? (0.5f * s_scales[dim] + 0.5f * emb[dim]) : emb[dim];
        tmp_ctx[dim] = c_val;
        s_prev_ctx[dim] = c_val;
    }
    __syncthreads();

    // 5. Assemble feature vector out_r = [local_emb, scales, delta_readout]
    if (!out_r_all) return;

    float* out_r = out_r_all + static_cast<size_t>(b) * D_res;
    int offset = 0;
    if (k > 0) {
        int cnt = k * d;
        for (int idx = tid; idx < cnt; idx += blockDim.x) out_r[offset + idx] = s_local_emb[idx];
        offset += cnt;
    }
    if (M > 0) {
        int cnt = M * d;
        for (int idx = tid; idx < cnt; idx += blockDim.x) out_r[offset + idx] = s_scales[idx];
        offset += cnt;
    }
    if (ds > 0) {
        float local_norm_sq = 0.0f;
        for (int row = tid; row < ds; row += blockDim.x) {
            const float* pk_row = P_k + static_cast<size_t>(row) * d;
            float qv = 0.0f;
            for (int dim = 0; dim < d; ++dim) qv += pk_row[dim] * tmp_ctx[dim];
            tmp_k[row] = qv;
            local_norm_sq += qv * qv;
        }
        smem_red[tid] = local_norm_sq;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) smem_red[tid] += smem_red[tid + stride];
            __syncthreads();
        }
        float norm_q = sqrtf(smem_red[0]);
        if (tid == 0 && out_q_norm) out_q_norm[b] = norm_q;
        float inv_nq = (norm_q > 1e-6f) ? (1.0f / norm_q) : 0.0f;
        for (int row = tid; row < ds; row += blockDim.x) {
            float qh = tmp_k[row] * inv_nq;
            tmp_k[row] = qh;
            if (out_q_hat) out_q_hat[static_cast<size_t>(b) * ds + row] = qh;
        }
        __syncthreads();

        for (int row = tid; row < ds; row += blockDim.x) {
            const float* s_row = s_delta_S + static_cast<size_t>(row) * ds;
            float val = 0.0f;
            for (int col = 0; col < ds; ++col) val += s_row[col] * tmp_k[col];
            out_r[offset + row] = val;
        }
    }
}

__global__ void rmsnorm_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int dim, int batch_size, float eps)
{
    __shared__ float smem[256];
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int tid = threadIdx.x;

    const float* x_row = x + static_cast<size_t>(b) * dim;
    float* y_row       = y + static_cast<size_t>(b) * dim;

    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float val = x_row[i];
        local_sq += val * val;
    }
    smem[tid] = local_sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / static_cast<float>(dim) + eps);
    if (tid == 0) inv_rms_out[b] = inv_rms;

    for (int i = tid; i < dim; i += blockDim.x) {
        y_row[i] = x_row[i] * inv_rms * g[i];
    }
}

__global__ void rmsnorm_backward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms_arr,
    const float* __restrict__ g,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ gg,
    int dim, int batch_size)
{
    __shared__ float smem[256];
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int tid = threadIdx.x;

    const float* x_row  = x  + static_cast<size_t>(b) * dim;
    const float* dy_row = dy + static_cast<size_t>(b) * dim;
    float* dx_row       = dx + static_cast<size_t>(b) * dim;
    float inv_rms       = inv_rms_arr[b];

    float local_dot = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float xhat = x_row[i] * inv_rms;
        float dy_i = dy_row[i];
        atomicAdd(&gg[i], dy_i * xhat);
        local_dot += (dy_i * g[i]) * xhat;
    }
    smem[tid] = local_dot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float mean_c = smem[0] / static_cast<float>(dim);

    for (int i = tid; i < dim; i += blockDim.x) {
        float xhat = x_row[i] * inv_rms;
        dx_row[i] = inv_rms * (dy_row[i] * g[i] - xhat * mean_c);
    }
}

__global__ void swiglu_forward_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ mid,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float a = gate[idx];
    float b = up[idx];
    mid[idx] = (a / (1.0f + expf(-a))) * b;
}

__global__ void swiglu_backward_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ dmid,
    float* __restrict__ dgate,
    float* __restrict__ dup,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float a = gate[idx];
    float b = up[idx];
    float dm = dmid[idx];
    float sig = 1.0f / (1.0f + expf(-a));
    float silu_a = a * sig;
    dup[idx] = dm * silu_a;
    dgate[idx] = dm * b * sig * (1.0f + a * (1.0f - sig));
}

__global__ void residual_add_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    dst[idx] += src[idx];
}

__global__ void scatter_embed_grad_kernel(
    const float* __restrict__ dr,
    const int32_t* __restrict__ local_toks,
    int D_res, int local_k, int d_embed, int vocab_size, int batch_size,
    float* __restrict__ g_embed)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t per_sample = static_cast<size_t>(local_k) * d_embed;
    size_t total = static_cast<size_t>(batch_size) * per_sample;
    if (idx >= total) return;

    int b = static_cast<int>(idx / per_sample);
    size_t rem = idx - static_cast<size_t>(b) * per_sample;
    int delay = static_cast<int>(rem / d_embed);
    int dim   = static_cast<int>(rem - static_cast<size_t>(delay) * d_embed);

    int32_t tok = local_toks[static_cast<size_t>(b) * local_k + delay];
    if (tok < 0 || tok >= vocab_size) return;

    float grad_val = dr[static_cast<size_t>(b) * D_res + rem];
    atomicAdd(&g_embed[static_cast<size_t>(tok) * d_embed + dim], grad_val);
}

__global__ void v2_softmax_ce_backward_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    int V, int batch_size, float grad_scale,
    float* __restrict__ dlogits,
    float* __restrict__ d_loss_accum)
{
    __shared__ float smem[256];
    int b = blockIdx.x;
    if (b >= batch_size) return;

    int tid = threadIdx.x;
    const float* row_lg = logits + static_cast<size_t>(b) * V;
    float* row_dlg      = dlogits + static_cast<size_t>(b) * V;

    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_lg[v];
        if (val > local_max) local_max = val;
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) {
            smem[tid] = smem[tid + stride];
        }
        __syncthreads();
    }
    float max_val = smem[0];

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float ex = expf(row_lg[v] - max_val);
        row_dlg[v] = ex;
        local_sum += ex;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float sum_exp = smem[0];
    float scale = grad_scale / sum_exp;

    for (int v = tid; v < V; v += blockDim.x) {
        row_dlg[v] *= scale;
    }
    __syncthreads();

    if (tid == 0) {
        int target = targets[b];
        row_dlg[target] -= grad_scale;
        float loss = (max_val + logf(sum_exp)) - row_lg[target];
        atomicAdd(d_loss_accum, loss * grad_scale);
    }
}

__global__ void sum_rows_add_kernel(
    const float* __restrict__ mat,
    int rows, int cols,
    float* __restrict__ out)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += mat[static_cast<size_t>(r) * cols + col];
    }
    out[col] += acc;
}

__global__ void v2_delta_query_backward_kernel(
    const float* __restrict__ dr,
    const float* __restrict__ delta_S,
    const float* __restrict__ q_hat,
    const float* __restrict__ q_norm,
    const float* __restrict__ prev_ctx,
    int D_res, int delta_off, int delta_dim, int d_embed, int batch_size,
    float* __restrict__ gP_k)
{
    extern __shared__ float dyn_smem[];
    float* smem_red = dyn_smem;
    float* dq_hat   = smem_red + 256;

    int b = blockIdx.x;
    if (b >= batch_size) return;
    float norm_q = q_norm[b];
    if (norm_q <= 1e-6f) return;

    int tid = threadIdx.x;
    int ds  = delta_dim;
    int d   = d_embed;

    const float* dr_delta = dr + static_cast<size_t>(b) * D_res + delta_off;
    const float* s_mat    = delta_S + static_cast<size_t>(b) * ds * ds;
    const float* qh       = q_hat + static_cast<size_t>(b) * ds;
    const float* ctx      = prev_ctx + static_cast<size_t>(b) * d;

    float local_dot = 0.0f;
    for (int col = tid; col < ds; col += blockDim.x) {
        float acc = 0.0f;
        for (int row = 0; row < ds; ++row) {
            acc += s_mat[static_cast<size_t>(row) * ds + col] * dr_delta[row];
        }
        dq_hat[col] = acc;
        local_dot += acc * qh[col];
    }
    smem_red[tid] = local_dot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem_red[tid] += smem_red[tid + stride];
        __syncthreads();
    }
    float dot_val = smem_red[0];
    float inv_nq  = 1.0f / norm_q;

    int total = ds * d;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int row = idx / d;
        int dim = idx - row * d;
        float dq_val = (dq_hat[row] - qh[row] * dot_val) * inv_nq;
        atomicAdd(&gP_k[idx], dq_val * ctx[dim]);
    }
}

__global__ void add_vec_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t count)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] += src[idx];
}

inline int grid_1d(size_t count, int block = 256) {
    return static_cast<int>((count + static_cast<size_t>(block) - 1) / static_cast<size_t>(block));
}

// -------------------- LAERC v3 (GDN1) Kernels --------------------

static constexpr int GDN_CKPT_STEP = 16;
static constexpr float GDN_L2_EPS  = 1e-6f;

__global__ void gdn_embed_forward_kernel(
    const int32_t* __restrict__ seq_in,
    const float* __restrict__ embed,
    float* __restrict__ out_x,
    int BT, int D, int V)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(BT) * D;
    if (idx >= total) return;
    int bt = static_cast<int>(idx / D);
    int c  = static_cast<int>(idx - static_cast<size_t>(bt) * D);
    int tok = seq_in[bt];
    if (tok < 0 || tok >= V) tok = 0;
    out_x[idx] = embed[static_cast<size_t>(tok) * D + c];
}

__global__ void gdn_embed_backward_kernel(
    const int32_t* __restrict__ seq_in,
    const float* __restrict__ dx,
    float* __restrict__ g_embed,
    int BT, int D, int V)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(BT) * D;
    if (idx >= total) return;
    int bt = static_cast<int>(idx / D);
    int c  = static_cast<int>(idx - static_cast<size_t>(bt) * D);
    int tok = seq_in[bt];
    if (tok < 0 || tok >= V) tok = 0;
    atomicAdd(&g_embed[static_cast<size_t>(tok) * D + c], dx[idx]);
}

__global__ void gdn_causal_conv_silu_fwd_kernel(
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    const uint8_t* __restrict__ seq_rst,
    float* __restrict__ conv_buf,
    float* __restrict__ conv_buf_init,
    float* __restrict__ conv_out,
    float* __restrict__ qkv_act,
    int B, int T, int C, int K)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * C;
    if (idx >= total) return;
    int b = static_cast<int>(idx / C);
    int c = static_cast<int>(idx - static_cast<size_t>(b) * C);

    int km1 = K - 1;
    const float* cw = conv_w + static_cast<size_t>(c) * K;
    float cb = conv_b[c];
    float* cbuf = (km1 > 0) ? (conv_buf + idx * km1) : nullptr;
    float* cinit = (km1 > 0 && conv_buf_init != nullptr) ? (conv_buf_init + idx * km1) : nullptr;

    float buf_reg[8];
    bool use_reg = (km1 <= 8);
    if (km1 > 0) {
        for (int tap = 0; tap < km1; ++tap) {
            float v = cbuf[tap];
            if (cinit != nullptr) cinit[tap] = v;
            if (use_reg) buf_reg[tap] = v;
        }
    }

    for (int t = 0; t < T; ++t) {
        int bt = b * T + t;
        if (seq_rst[bt] && km1 > 0) {
            if (use_reg) {
                for (int tap = 0; tap < km1; ++tap) buf_reg[tap] = 0.0f;
            } else {
                for (int tap = 0; tap < km1; ++tap) cbuf[tap] = 0.0f;
            }
        }
        size_t off = static_cast<size_t>(bt) * C + c;
        float cur = qkv_raw[off];
        float val = cb;
        if (km1 > 0) {
            if (use_reg) {
                for (int tap = 0; tap < km1; ++tap) val += cw[tap] * buf_reg[tap];
                val += cw[km1] * cur;
                for (int tap = 0; tap < km1 - 1; ++tap) buf_reg[tap] = buf_reg[tap + 1];
                buf_reg[km1 - 1] = cur;
            } else {
                for (int tap = 0; tap < km1; ++tap) val += cw[tap] * cbuf[tap];
                val += cw[km1] * cur;
                for (int tap = 0; tap < km1 - 1; ++tap) cbuf[tap] = cbuf[tap + 1];
                cbuf[km1 - 1] = cur;
            }
        } else {
            val += cw[0] * cur;
        }
        if (conv_out != nullptr) conv_out[off] = val;
        qkv_act[off] = val / (1.0f + expf(-val));
    }

    if (km1 > 0 && use_reg) {
        for (int tap = 0; tap < km1; ++tap) cbuf[tap] = buf_reg[tap];
    }
}

__global__ void gdn_causal_conv_bwd_kernel(
    const float* __restrict__ dconv_out,
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_buf_init,
    const float* __restrict__ conv_w,
    const uint8_t* __restrict__ seq_rst,
    float* __restrict__ dqkv_raw,
    float* __restrict__ g_conv_w,
    float* __restrict__ g_conv_b,
    int B, int T, int C, int K)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(B) * C;
    if (idx >= total) return;
    int b = static_cast<int>(idx / C);
    int c = static_cast<int>(idx - static_cast<size_t>(b) * C);

    int km1 = K - 1;
    const float* cw = conv_w + static_cast<size_t>(c) * K;
    const float* cinit = (km1 > 0) ? (conv_buf_init + idx * km1) : nullptr;

    float g_cb = 0.0f;
    float g_cw_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool use_reg = (K <= 8);
    int last_reset = -1;

    for (int t = 0; t < T; ++t) {
        int bt = b * T + t;
        if (seq_rst[bt]) last_reset = t;
        float dc = dconv_out[static_cast<size_t>(bt) * C + c];
        g_cb += dc;
        for (int tap = 0; tap < K; ++tap) {
            int src_t = t - (km1 - tap);
            float in_val = 0.0f;
            if (src_t >= 0) {
                if (last_reset <= src_t) {
                    in_val = qkv_raw[static_cast<size_t>(b * T + src_t) * C + c];
                }
            } else if (last_reset < 0 && km1 > 0) {
                int buf_idx = km1 + src_t;
                if (buf_idx >= 0 && buf_idx < km1) in_val = cinit[buf_idx];
            }
            if (use_reg) g_cw_reg[tap] += dc * in_val;
            else atomicAdd(&g_conv_w[static_cast<size_t>(c) * K + tap], dc * in_val);
        }

        float acc = dc * cw[km1];
        for (int delta = 1; delta < K && (t + delta) < T; ++delta) {
            if (seq_rst[b * T + t + delta]) break;
            acc += dconv_out[static_cast<size_t>(b * T + t + delta) * C + c] * cw[km1 - delta];
        }
        dqkv_raw[static_cast<size_t>(bt) * C + c] = acc;
    }

    atomicAdd(&g_conv_b[c], g_cb);
    if (use_reg) {
        for (int tap = 0; tap < K; ++tap) {
            atomicAdd(&g_conv_w[static_cast<size_t>(c) * K + tap], g_cw_reg[tap]);
        }
    }
}

__global__ void gdn_ab_sigmoid_fwd_kernel(
    const float* __restrict__ ab_pre,
    float* __restrict__ alpha,
    float* __restrict__ beta,
    int BT, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H;
    if (idx >= total) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    float a = ab_pre[static_cast<size_t>(bt) * (2 * H) + h];
    float b = ab_pre[static_cast<size_t>(bt) * (2 * H) + H + h];
    alpha[idx] = 1.0f / (1.0f + expf(-a));
    beta[idx]  = 1.0f / (1.0f + expf(-b));
}

__global__ void gdn_ab_sigmoid_bwd_kernel(
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ dalpha,
    const float* __restrict__ dbeta,
    float* __restrict__ dab_pre,
    int BT, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H;
    if (idx >= total) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    float a = alpha[idx];
    float b = beta[idx];
    dab_pre[static_cast<size_t>(bt) * (2 * H) + h]     = dalpha[idx] * a * (1.0f - a);
    dab_pre[static_cast<size_t>(bt) * (2 * H) + H + h] = dbeta[idx]  * b * (1.0f - b);
}

__global__ void gdn_l2_norm_qk_fwd_kernel(
    const float* __restrict__ qkv_act,
    float* __restrict__ q_unit,
    float* __restrict__ k_unit,
    float* __restrict__ q_norm,
    float* __restrict__ k_norm,
    int BT, int H, int dh)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H;
    if (idx >= total) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    int D  = H * dh;

    const float* q_in = qkv_act + static_cast<size_t>(bt) * (3 * D) + h * dh;
    const float* k_in = qkv_act + static_cast<size_t>(bt) * (3 * D) + D + h * dh;
    float* qu = q_unit + static_cast<size_t>(bt) * D + h * dh;
    float* ku = k_unit + static_cast<size_t>(bt) * D + h * dh;

    float q_sq = GDN_L2_EPS;
    float k_sq = GDN_L2_EPS;
    for (int i = 0; i < dh; ++i) {
        float qv = q_in[i];
        float kv = k_in[i];
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    float rq = sqrtf(q_sq);
    float rk = sqrtf(k_sq);
    if (q_norm != nullptr) q_norm[idx] = rq;
    if (k_norm != nullptr) k_norm[idx] = rk;
    float inv_q = 1.0f / rq;
    float inv_k = 1.0f / rk;
    for (int i = 0; i < dh; ++i) {
        qu[i] = q_in[i] * inv_q;
        ku[i] = k_in[i] * inv_k;
    }
}

__global__ void gdn_l2_norm_qk_silu_bwd_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ q_unit,
    const float* __restrict__ k_unit,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ dq_unit,
    const float* __restrict__ dk_unit,
    const float* __restrict__ dv,
    float* __restrict__ dconv_out,
    int BT, int H, int dh)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H;
    if (idx >= total) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    int D  = H * dh;

    const float* qu  = q_unit  + static_cast<size_t>(bt) * D + h * dh;
    const float* ku  = k_unit  + static_cast<size_t>(bt) * D + h * dh;
    const float* dqu = dq_unit + static_cast<size_t>(bt) * D + h * dh;
    const float* dku = dk_unit + static_cast<size_t>(bt) * D + h * dh;
    const float* dvh = dv      + static_cast<size_t>(bt) * D + h * dh;

    float dot_q = 0.0f;
    float dot_k = 0.0f;
    for (int i = 0; i < dh; ++i) {
        dot_q += dqu[i] * qu[i];
        dot_k += dku[i] * ku[i];
    }
    float inv_q = 1.0f / q_norm[idx];
    float inv_k = 1.0f / k_norm[idx];

    const float* cout_base = conv_out + static_cast<size_t>(bt) * (3 * D);
    float* dcout_base      = dconv_out + static_cast<size_t>(bt) * (3 * D);
    int h_off = h * dh;

    for (int i = 0; i < dh; ++i) {
        float dq_act = (dqu[i] - qu[i] * dot_q) * inv_q;
        float dk_act = (dku[i] - ku[i] * dot_k) * inv_k;
        float dv_act = dvh[i];

        int iq = h_off + i;
        int ik = D + h_off + i;
        int iv = 2 * D + h_off + i;

        float cq = cout_base[iq];
        float sq = 1.0f / (1.0f + expf(-cq));
        dcout_base[iq] = dq_act * sq * (1.0f + cq * (1.0f - sq));

        float ck = cout_base[ik];
        float sk = 1.0f / (1.0f + expf(-ck));
        dcout_base[ik] = dk_act * sk * (1.0f + ck * (1.0f - sk));

        float cv = cout_base[iv];
        float sv = 1.0f / (1.0f + expf(-cv));
        dcout_base[iv] = dv_act * sv * (1.0f + cv * (1.0f - sv));
    }
}

__global__ void gdn_recurrence_fwd_kernel(
    const float* __restrict__ q_unit,
    const float* __restrict__ k_unit,
    const float* __restrict__ qkv_act,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const uint8_t* __restrict__ seq_rst,
    float* __restrict__ S_cur,
    float* __restrict__ S_ckpt,
    float* __restrict__ o_raw,
    int B, int T, int H, int dh, int ckpt_step, int n_chunks, bool use_smem_S)
{
    extern __shared__ float smem[];
    int bh  = blockIdx.x;
    if (bh >= B * H) return;
    int b   = bh / H;
    int h   = bh - b * H;
    int tid = threadIdx.x;
    int D   = H * dh;
    int dd  = dh * dh;

    float* q_s = smem;
    float* k_s = q_s + dh;
    float* v_s = k_s + dh;
    float* S_g = S_cur + static_cast<size_t>(bh) * dd;
    float* S_buf = use_smem_S ? (v_s + dh) : S_g;

    if (use_smem_S) {
        for (int idx = tid; idx < dd; idx += blockDim.x) S_buf[idx] = S_g[idx];
        __syncthreads();
    }

    for (int t = 0; t < T; ++t) {
        if (S_ckpt != nullptr && (t % ckpt_step) == 0) {
            int c = t / ckpt_step;
            float* dst = S_ckpt + (static_cast<size_t>(bh) * n_chunks + c) * dd;
            for (int idx = tid; idx < dd; idx += blockDim.x) dst[idx] = S_buf[idx];
        }
        int bt = b * T + t;
        if (seq_rst[bt]) {
            for (int idx = tid; idx < dd; idx += blockDim.x) S_buf[idx] = 0.0f;
        }

        const float* q_in = q_unit  + static_cast<size_t>(bt) * D + h * dh;
        const float* k_in = k_unit  + static_cast<size_t>(bt) * D + h * dh;
        const float* v_in = qkv_act + static_cast<size_t>(bt) * (3 * D) + 2 * D + h * dh;
        for (int i = tid; i < dh; i += blockDim.x) {
            q_s[i] = q_in[i];
            k_s[i] = k_in[i];
            v_s[i] = v_in[i];
        }
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float* o_out = o_raw + static_cast<size_t>(bt) * D + h * dh;

        for (int row = tid; row < dh; row += blockDim.x) {
            float* s_row = S_buf + row * dh;
            float pred = 0.0f;
            for (int col = 0; col < dh; ++col) {
                float sd = alpha * s_row[col];
                s_row[col] = sd;
                pred += sd * k_s[col];
            }
            float coeff = beta * (v_s[row] - pred);
            float out_v = 0.0f;
            for (int col = 0; col < dh; ++col) {
                float sn = s_row[col] + coeff * k_s[col];
                s_row[col] = sn;
                out_v += sn * q_s[col];
            }
            o_out[row] = out_v;
        }
        __syncthreads();
    }

    if (use_smem_S) {
        for (int idx = tid; idx < dd; idx += blockDim.x) S_g[idx] = S_buf[idx];
    }
}

__global__ void gdn_recurrence_bwd_chunk_kernel(
    const float* __restrict__ q_unit,
    const float* __restrict__ k_unit,
    const float* __restrict__ qkv_act,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const uint8_t* __restrict__ seq_rst,
    const float* __restrict__ dor_all,
    const float* __restrict__ S_ckpt,
    float* __restrict__ S_chunk_hist,
    float* __restrict__ err_chunk_hist,
    float* __restrict__ S_work_global,
    float* __restrict__ dS_cur,
    float* __restrict__ dq_unit_all,
    float* __restrict__ dk_unit_all,
    float* __restrict__ dv_all,
    float* __restrict__ dalpha_all,
    float* __restrict__ dbeta_all,
    int B, int T, int H, int dh,
    int ckpt_step, int n_chunks, int chunk_idx, int t0, int t1, bool use_smem_S)
{
    extern __shared__ float smem[];
    int bh  = blockIdx.x;
    if (bh >= B * H) return;
    int b   = bh / H;
    int h   = bh - b * H;
    int tid = threadIdx.x;
    int D   = H * dh;
    int dd  = dh * dh;
    int len = t1 - t0;

    float* q_s    = smem;
    float* k_s    = q_s + dh;
    float* v_s    = k_s + dh;
    float* do_s   = v_s + dh;
    float* uk_s   = do_s + dh;
    float* red_da = uk_s + dh;
    float* red_db = red_da + blockDim.x;

    float* S_g  = S_work_global + static_cast<size_t>(bh) * dd;
    float* dS_g = dS_cur        + static_cast<size_t>(bh) * dd;
    float* S_buf  = use_smem_S ? (red_db + blockDim.x) : S_g;
    float* dS_buf = use_smem_S ? (S_buf + dd) : dS_g;

    // Phase A: Forward replay from S_ckpt[chunk_idx], recording S_prev & err for [t0 .. t1)
    const float* ckpt_ptr = S_ckpt + (static_cast<size_t>(bh) * n_chunks + chunk_idx) * dd;
    for (int idx = tid; idx < dd; idx += blockDim.x) S_buf[idx] = ckpt_ptr[idx];
    __syncthreads();

    for (int lt = 0; lt < len; ++lt) {
        int t  = t0 + lt;
        int bt = b * T + t;
        if (seq_rst[bt]) {
            for (int idx = tid; idx < dd; idx += blockDim.x) S_buf[idx] = 0.0f;
            __syncthreads();
        }
        float* hist_S = S_chunk_hist + (static_cast<size_t>(bh) * ckpt_step + lt) * dd;
        for (int idx = tid; idx < dd; idx += blockDim.x) hist_S[idx] = S_buf[idx];

        const float* k_in = k_unit  + static_cast<size_t>(bt) * D + h * dh;
        const float* v_in = qkv_act + static_cast<size_t>(bt) * (3 * D) + 2 * D + h * dh;
        for (int i = tid; i < dh; i += blockDim.x) {
            k_s[i] = k_in[i];
            v_s[i] = v_in[i];
        }
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float* hist_err = err_chunk_hist + (static_cast<size_t>(bh) * ckpt_step + lt) * dh;

        for (int row = tid; row < dh; row += blockDim.x) {
            float* s_row = S_buf + row * dh;
            float pred = 0.0f;
            for (int col = 0; col < dh; ++col) {
                float sd = alpha * s_row[col];
                s_row[col] = sd;
                pred += sd * k_s[col];
            }
            float err = v_s[row] - pred;
            hist_err[row] = err;
            float coeff = beta * err;
            for (int col = 0; col < dh; ++col) {
                s_row[col] += coeff * k_s[col];
            }
        }
        __syncthreads();
    }

    // Phase B: Backward walk from lt = len - 1 down to 0
    if (use_smem_S) {
        for (int idx = tid; idx < dd; idx += blockDim.x) dS_buf[idx] = dS_g[idx];
        __syncthreads();
    }

    for (int lt = len - 1; lt >= 0; --lt) {
        int t  = t0 + lt;
        int bt = b * T + t;

        const float* hist_S   = S_chunk_hist   + (static_cast<size_t>(bh) * ckpt_step + lt) * dd;
        const float* hist_err = err_chunk_hist + (static_cast<size_t>(bh) * ckpt_step + lt) * dh;
        for (int idx = tid; idx < dd; idx += blockDim.x) S_buf[idx] = hist_S[idx];

        const float* q_in  = q_unit  + static_cast<size_t>(bt) * D + h * dh;
        const float* k_in  = k_unit  + static_cast<size_t>(bt) * D + h * dh;
        const float* do_in = dor_all + static_cast<size_t>(bt) * D + h * dh;
        for (int i = tid; i < dh; i += blockDim.x) {
            q_s[i]  = q_in[i];
            k_s[i]  = k_in[i];
            v_s[i]  = hist_err[i]; // reuse v_s for err_s
            do_s[i] = do_in[i];
        }
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float* dv_out = dv_all + static_cast<size_t>(bt) * D + h * dh;

        // B1: dS += outer(do, q), u_k = dS @ k, dv = beta * u_k
        for (int row = tid; row < dh; row += blockDim.x) {
            float* ds_row = dS_buf + row * dh;
            float do_i = do_s[row];
            float uk = 0.0f;
            for (int col = 0; col < dh; ++col) {
                float dsv = ds_row[col] + do_i * q_s[col];
                ds_row[col] = dsv;
                uk += dsv * k_s[col];
            }
            uk_s[row] = uk;
            dv_out[row] = beta * uk;
        }
        __syncthreads();

        // B2: dq_unit & dk_unit column-wise
        float* dq_out = dq_unit_all + static_cast<size_t>(bt) * D + h * dh;
        float* dk_out = dk_unit_all + static_cast<size_t>(bt) * D + h * dh;
        for (int col = tid; col < dh; col += blockDim.x) {
            float dq_v = 0.0f;
            float dk_v = 0.0f;
            float k_col = k_s[col];
            for (int row = 0; row < dh; ++row) {
                float sp    = S_buf[row * dh + col];
                float dsv   = dS_buf[row * dh + col];
                float be_i  = beta * v_s[row];
                float s_dec = alpha * sp;
                float s_t   = s_dec + be_i * k_col;
                dq_v += s_t * do_s[row];
                dk_v += dsv * be_i - s_dec * (beta * uk_s[row]);
            }
            dq_out[col] = dq_v;
            dk_out[col] = dk_v;
        }
        __syncthreads();

        // B3: dalpha, dbeta and propagate dS_prev (zeroed if seq_rst[bt])
        bool do_reset = (seq_rst[bt] != 0);
        float local_da = 0.0f;
        float local_db = 0.0f;
        for (int row = tid; row < dh; row += blockDim.x) {
            local_db += uk_s[row] * v_s[row];
            float derr_i = beta * uk_s[row];
            const float* sp_row = S_buf + row * dh;
            float* ds_row       = dS_buf + row * dh;
            for (int col = 0; col < dh; ++col) {
                float ds_dec = ds_row[col] - derr_i * k_s[col];
                local_da += ds_dec * sp_row[col];
                ds_row[col] = do_reset ? 0.0f : (alpha * ds_dec);
            }
        }
        red_da[tid] = local_da;
        red_db[tid] = local_db;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                red_da[tid] += red_da[tid + stride];
                red_db[tid] += red_db[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            dalpha_all[static_cast<size_t>(bt) * H + h] = red_da[0];
            dbeta_all[static_cast<size_t>(bt) * H + h]  = red_db[0];
        }
        __syncthreads();
    }

    if (use_smem_S) {
        for (int idx = tid; idx < dd; idx += blockDim.x) dS_g[idx] = dS_buf[idx];
    }
}

__global__ void gdn_head_rmsnorm_fwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int BT, int H, int dh, float eps)
{
    __shared__ float smem[64];
    int idx = blockIdx.x;
    if (idx >= BT * H) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    int tid = threadIdx.x;
    int D = H * dh;

    const float* x_row = x + static_cast<size_t>(bt) * D + h * dh;
    const float* g_row = g + h * dh;
    float* y_row       = y + static_cast<size_t>(bt) * D + h * dh;

    float local_sq = 0.0f;
    for (int i = tid; i < dh; i += blockDim.x) {
        float val = x_row[i];
        local_sq += val * val;
    }
    smem[tid] = local_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / static_cast<float>(dh) + eps);
    if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[idx] = inv_rms;
    for (int i = tid; i < dh; i += blockDim.x) {
        y_row[i] = x_row[i] * inv_rms * g_row[i];
    }
}

__global__ void gdn_head_rmsnorm_bwd_kernel(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms_arr,
    const float* __restrict__ g,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ gg,
    int BT, int H, int dh)
{
    __shared__ float smem[64];
    int idx = blockIdx.x;
    if (idx >= BT * H) return;
    int bt = idx / H;
    int h  = idx - bt * H;
    int tid = threadIdx.x;
    int D = H * dh;

    const float* x_row  = x  + static_cast<size_t>(bt) * D + h * dh;
    const float* dy_row = dy + static_cast<size_t>(bt) * D + h * dh;
    const float* g_row  = g  + h * dh;
    float* dx_row       = dx + static_cast<size_t>(bt) * D + h * dh;
    float* gg_row       = gg + h * dh;
    float inv_rms       = inv_rms_arr[idx];

    float local_dot = 0.0f;
    for (int i = tid; i < dh; i += blockDim.x) {
        float xhat = x_row[i] * inv_rms;
        float dy_i = dy_row[i];
        atomicAdd(&gg_row[i], dy_i * xhat);
        local_dot += (dy_i * g_row[i]) * xhat;
    }
    smem[tid] = local_dot;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float mean_c = smem[0] / static_cast<float>(dh);
    for (int i = tid; i < dh; i += blockDim.x) {
        float xhat = x_row[i] * inv_rms;
        dx_row[i] = inv_rms * (dy_row[i] * g_row[i] - xhat * mean_c);
    }
}

__global__ void gdn_masked_softmax_ce_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    const uint8_t* __restrict__ mask,
    const float* __restrict__ active_count,
    int V, int BT,
    float weight_factor,
    float* __restrict__ dlogits,
    float* __restrict__ loss_accum)
{
    __shared__ float smem[256];
    int bt = blockIdx.x;
    if (bt >= BT) return;
    int tid = threadIdx.x;

    if (mask != nullptr && mask[bt] == 0) {
        if (dlogits != nullptr) {
            float* row_dlg = dlogits + static_cast<size_t>(bt) * V;
            for (int v = tid; v < V; v += blockDim.x) row_dlg[v] = 0.0f;
        }
        return;
    }

    float denom = (active_count != nullptr) ? (*active_count) : static_cast<float>(BT);
    if (denom <= 0.0f) {
        if (dlogits != nullptr) {
            float* row_dlg = dlogits + static_cast<size_t>(bt) * V;
            for (int v = tid; v < V; v += blockDim.x) row_dlg[v] = 0.0f;
        }
        return;
    }
    float token_scale = weight_factor / denom;

    const float* row_lg = logits + static_cast<size_t>(bt) * V;
    float local_max = -1e38f;
    for (int v = tid; v < V; v += blockDim.x) {
        float val = row_lg[v];
        if (val > local_max) local_max = val;
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && smem[tid + stride] > smem[tid]) smem[tid] = smem[tid + stride];
        __syncthreads();
    }
    float max_val = smem[0];

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        float ex = expf(row_lg[v] - max_val);
        if (dlogits != nullptr) dlogits[static_cast<size_t>(bt) * V + v] = ex;
        local_sum += ex;
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float sum_exp = smem[0];

    if (dlogits != nullptr) {
        float* row_dlg = dlogits + static_cast<size_t>(bt) * V;
        float scale = token_scale / sum_exp;
        for (int v = tid; v < V; v += blockDim.x) row_dlg[v] *= scale;
        __syncthreads();
    }

    if (tid == 0) {
        int tgt = targets[bt];
        if (tgt < 0 || tgt >= V) tgt = 0;
        if (dlogits != nullptr) dlogits[static_cast<size_t>(bt) * V + tgt] -= token_scale;
        float loss = (max_val + logf(sum_exp)) - row_lg[tgt];
        if (loss_accum != nullptr) atomicAdd(loss_accum, loss * token_scale);
    }
}

__global__ void fp32_to_fp16_scale_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count,
    float scale)
{
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float v = src[idx] * scale;
    if (v > 65504.0f) v = 65504.0f;
    else if (v < -65504.0f) v = -65504.0f;
    dst[idx] = __float2half_rn(v);
}

__global__ void sum_rows_add_fast_kernel(
    const float* __restrict__ mat,
    int rows, int cols,
    float* __restrict__ out)
{
    __shared__ float smem[256];
    int col = blockIdx.x;
    if (col >= cols) return;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int r = tid; r < rows; r += blockDim.x) {
        acc += mat[static_cast<size_t>(r) * cols + col];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[col] += smem[0];
}

__global__ void rmsnorm_backward_fast_kernel(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms_arr,
    const float* __restrict__ g,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ gg,
    int dim, int batch_size)
{
    __shared__ float smem[256];
    int tid = threadIdx.x;
    float acc_gg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = blockIdx.x; b < batch_size; b += gridDim.x) {
        const float* x_row  = x  + static_cast<size_t>(b) * dim;
        const float* dy_row = dy + static_cast<size_t>(b) * dim;
        float* dx_row       = dx + static_cast<size_t>(b) * dim;
        float inv_rms       = inv_rms_arr[b];

        float local_dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * 256;
            if (i < dim) {
                float xhat = x_row[i] * inv_rms;
                float dy_i = dy_row[i];
                acc_gg[k] += dy_i * xhat;
                local_dot += (dy_i * g[i]) * xhat;
            }
        }
        for (int i = tid + 1024; i < dim; i += 256) {
            float xhat = x_row[i] * inv_rms;
            float dy_i = dy_row[i];
            atomicAdd(&gg[i], dy_i * xhat);
            local_dot += (dy_i * g[i]) * xhat;
        }
        smem[tid] = local_dot;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            __syncthreads();
        }
        float mean_c = smem[0] / static_cast<float>(dim);
        for (int i = tid; i < dim; i += 256) {
            float xhat = x_row[i] * inv_rms;
            dx_row[i] = inv_rms * (dy_row[i] * g[i] - xhat * mean_c);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 256;
        if (i < dim) atomicAdd(&gg[i], acc_gg[k]);
    }
}

__global__ void gdn_head_rmsnorm_bwd_fast_kernel(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms_arr,
    const float* __restrict__ g,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ gg,
    int BT, int H, int dh)
{
    __shared__ float smem[64];
    int h   = blockIdx.x;
    if (h >= H) return;
    int tid = threadIdx.x;
    int D   = H * dh;
    const float* g_row = g + h * dh;
    float* gg_row      = gg + h * dh;

    float acc_gg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int bt = blockIdx.y; bt < BT; bt += gridDim.y) {
        const float* x_row  = x  + static_cast<size_t>(bt) * D + h * dh;
        const float* dy_row = dy + static_cast<size_t>(bt) * D + h * dh;
        float* dx_row       = dx + static_cast<size_t>(bt) * D + h * dh;
        float inv_rms       = inv_rms_arr[static_cast<size_t>(bt) * H + h];

        float local_dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * 64;
            if (i < dh) {
                float xhat = x_row[i] * inv_rms;
                float dy_i = dy_row[i];
                acc_gg[k] += dy_i * xhat;
                local_dot += (dy_i * g_row[i]) * xhat;
            }
        }
        for (int i = tid + 256; i < dh; i += 64) {
            float xhat = x_row[i] * inv_rms;
            float dy_i = dy_row[i];
            atomicAdd(&gg_row[i], dy_i * xhat);
            local_dot += (dy_i * g_row[i]) * xhat;
        }
        smem[tid] = local_dot;
        __syncthreads();
        for (int stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            __syncthreads();
        }
        float mean_c = smem[0] / static_cast<float>(dh);
        for (int i = tid; i < dh; i += 64) {
            float xhat = x_row[i] * inv_rms;
            dx_row[i] = inv_rms * (dy_row[i] * g_row[i] - xhat * mean_c);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 64;
        if (i < dh) atomicAdd(&gg_row[i], acc_gg[k]);
    }
}

// Register-resident dh==64 Gated DeltaNet forward (0 bank conflicts, 100% coalesced S layout [col*64 + row]).
__global__ void __launch_bounds__(64, 4)
gdn_recurrence_fwd_dh64_kernel(
    const float* __restrict__ q_unit,
    const float* __restrict__ k_unit,
    const float* __restrict__ qkv_act,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const uint8_t* __restrict__ seq_rst,
    float* __restrict__ S_cur,
    float* __restrict__ S_ckpt,
    float* __restrict__ o_raw,
    int B, int T, int H, int ckpt_step, int n_chunks)
{
    __shared__ float q_s[64];
    __shared__ float k_s[64];

    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b   = bh / H;
    int h   = bh - b * H;
    int row = threadIdx.x; // 0..63
    int D   = H * 64;

    float s_row[64];
    float* S_g = S_cur + static_cast<size_t>(bh) * 4096;
    #pragma unroll
    for (int col = 0; col < 64; ++col) {
        s_row[col] = S_g[col * 64 + row];
    }

    for (int t = 0; t < T; ++t) {
        if (S_ckpt != nullptr && (t % ckpt_step) == 0) {
            int c = t / ckpt_step;
            float* dst = S_ckpt + (static_cast<size_t>(bh) * n_chunks + c) * 4096;
            #pragma unroll
            for (int col = 0; col < 64; ++col) dst[col * 64 + row] = s_row[col];
        }
        int bt = b * T + t;
        if (seq_rst[bt]) {
            #pragma unroll
            for (int col = 0; col < 64; ++col) s_row[col] = 0.0f;
        }

        q_s[row] = q_unit[static_cast<size_t>(bt) * D + h * 64 + row];
        k_s[row] = k_unit[static_cast<size_t>(bt) * D + h * 64 + row];
        float v_i = qkv_act[static_cast<size_t>(bt) * (3 * D) + 2 * D + h * 64 + row];
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float pred  = 0.0f;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            float sd = alpha * s_row[col];
            s_row[col] = sd;
            pred = fmaf(sd, k_s[col], pred);
        }
        float coeff = beta * (v_i - pred);
        float out_v = 0.0f;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            float sn = fmaf(coeff, k_s[col], s_row[col]);
            s_row[col] = sn;
            out_v = fmaf(sn, q_s[col], out_v);
        }
        o_raw[static_cast<size_t>(bt) * D + h * 64 + row] = out_v;
        __syncthreads();
    }

    #pragma unroll
    for (int col = 0; col < 64; ++col) {
        S_g[col * 64 + row] = s_row[col];
    }
}

// Register-resident dh==64 Gated DeltaNet chunk backward (warp-shuffle reductions, 2 KB smem, 0 bank conflicts).
__global__ void __launch_bounds__(64, 4)
gdn_recurrence_bwd_chunk_dh64_kernel(
    const float* __restrict__ q_unit,
    const float* __restrict__ k_unit,
    const float* __restrict__ qkv_act,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const uint8_t* __restrict__ seq_rst,
    const float* __restrict__ dor_all,
    const float* __restrict__ S_ckpt,
    float* __restrict__ S_chunk_hist,
    float* __restrict__ err_chunk_hist,
    float* __restrict__ dS_cur,
    float* __restrict__ dq_unit_all,
    float* __restrict__ dk_unit_all,
    float* __restrict__ dv_all,
    float* __restrict__ dalpha_all,
    float* __restrict__ dbeta_all,
    int B, int T, int H,
    int ckpt_step, int n_chunks, int chunk_idx, int t0, int t1)
{
    __shared__ float q_s[64];
    __shared__ float k_s[64];
    __shared__ float red_dq[128];
    __shared__ float red_dk[128];
    __shared__ float red_ab[4];

    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b    = bh / H;
    int h    = bh - b * H;
    int row  = threadIdx.x; // 0..63
    int lane = row & 31;
    int warp = row >> 5;
    int D    = H * 64;
    int len  = t1 - t0;

    // Phase A: Replay chunk forward from S_ckpt[chunk_idx] in registers, saving S_prev [col*64 + row] & err
    float s_row[64];
    const float* ckpt_ptr = S_ckpt + (static_cast<size_t>(bh) * n_chunks + chunk_idx) * 4096;
    #pragma unroll
    for (int col = 0; col < 64; ++col) {
        s_row[col] = ckpt_ptr[col * 64 + row];
    }

    for (int lt = 0; lt < len; ++lt) {
        int t  = t0 + lt;
        int bt = b * T + t;
        if (seq_rst[bt]) {
            #pragma unroll
            for (int col = 0; col < 64; ++col) s_row[col] = 0.0f;
        }
        float* hist_S = S_chunk_hist + (static_cast<size_t>(bh) * ckpt_step + lt) * 4096;
        #pragma unroll
        for (int col = 0; col < 64; ++col) hist_S[col * 64 + row] = s_row[col];

        k_s[row]  = k_unit[static_cast<size_t>(bt) * D + h * 64 + row];
        float v_i = qkv_act[static_cast<size_t>(bt) * (3 * D) + 2 * D + h * 64 + row];
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float pred  = 0.0f;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            float sd = alpha * s_row[col];
            s_row[col] = sd;
            pred = fmaf(sd, k_s[col], pred);
        }
        float err = v_i - pred;
        err_chunk_hist[(static_cast<size_t>(bh) * ckpt_step + lt) * 64 + row] = err;
        float coeff = beta * err;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            s_row[col] = fmaf(coeff, k_s[col], s_row[col]);
        }
        __syncthreads();
    }

    // Phase B: Reuse s_row[64] as dS_row[64] walking backward from lt = len - 1 down to 0
    float* dS_g = dS_cur + static_cast<size_t>(bh) * 4096;
    #pragma unroll
    for (int col = 0; col < 64; ++col) {
        s_row[col] = dS_g[col * 64 + row];
    }

    for (int lt = len - 1; lt >= 0; --lt) {
        int t  = t0 + lt;
        int bt = b * T + t;

        q_s[row]    = q_unit[static_cast<size_t>(bt) * D + h * 64 + row];
        k_s[row]    = k_unit[static_cast<size_t>(bt) * D + h * 64 + row];
        float err_i = err_chunk_hist[(static_cast<size_t>(bh) * ckpt_step + lt) * 64 + row];
        float do_i  = dor_all[static_cast<size_t>(bt) * D + h * 64 + row];
        __syncthreads();

        float alpha = alpha_all[static_cast<size_t>(bt) * H + h];
        float beta  = beta_all[static_cast<size_t>(bt) * H + h];
        float be_i  = beta * err_i;

        // B1: dS += outer(do, q), uk = dS @ k, dv = beta * uk
        float uk = 0.0f;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            float dsv = fmaf(do_i, q_s[col], s_row[col]);
            s_row[col] = dsv;
            uk = fmaf(dsv, k_s[col], uk);
        }
        float derr_i = beta * uk;
        dv_all[static_cast<size_t>(bt) * D + h * 64 + row] = derr_i;

        // B2 + B3 fused: dq, dk via warp shuffle + dalpha, dbeta + dS_prev update
        const float* hist_S = S_chunk_hist + (static_cast<size_t>(bh) * ckpt_step + lt) * 4096;
        bool do_reset = (seq_rst[bt] != 0);
        float local_da = 0.0f;
        #pragma unroll
        for (int col = 0; col < 64; ++col) {
            float sp    = hist_S[col * 64 + row];
            float dsv   = s_row[col];
            float k_c   = k_s[col];
            float s_dec = alpha * sp;
            float s_t   = fmaf(be_i, k_c, s_dec);
            float dq_p  = s_t * do_i;
            float dk_p  = fmaf(dsv, be_i, -s_dec * derr_i);
            dq_p += __shfl_down_sync(0xffffffffu, dq_p, 16);
            dk_p += __shfl_down_sync(0xffffffffu, dk_p, 16);
            dq_p += __shfl_down_sync(0xffffffffu, dq_p, 8);
            dk_p += __shfl_down_sync(0xffffffffu, dk_p, 8);
            dq_p += __shfl_down_sync(0xffffffffu, dq_p, 4);
            dk_p += __shfl_down_sync(0xffffffffu, dk_p, 4);
            dq_p += __shfl_down_sync(0xffffffffu, dq_p, 2);
            dk_p += __shfl_down_sync(0xffffffffu, dk_p, 2);
            dq_p += __shfl_down_sync(0xffffffffu, dq_p, 1);
            dk_p += __shfl_down_sync(0xffffffffu, dk_p, 1);
            if (lane == 0) {
                red_dq[warp * 64 + col] = dq_p;
                red_dk[warp * 64 + col] = dk_p;
            }
            float ds_dec = fmaf(-derr_i, k_c, dsv);
            local_da = fmaf(ds_dec, sp, local_da);
            s_row[col] = do_reset ? 0.0f : (alpha * ds_dec);
        }

        float local_db = uk * err_i;
        local_da += __shfl_down_sync(0xffffffffu, local_da, 16);
        local_db += __shfl_down_sync(0xffffffffu, local_db, 16);
        local_da += __shfl_down_sync(0xffffffffu, local_da, 8);
        local_db += __shfl_down_sync(0xffffffffu, local_db, 8);
        local_da += __shfl_down_sync(0xffffffffu, local_da, 4);
        local_db += __shfl_down_sync(0xffffffffu, local_db, 4);
        local_da += __shfl_down_sync(0xffffffffu, local_da, 2);
        local_db += __shfl_down_sync(0xffffffffu, local_db, 2);
        local_da += __shfl_down_sync(0xffffffffu, local_da, 1);
        local_db += __shfl_down_sync(0xffffffffu, local_db, 1);
        if (lane == 0) {
            red_ab[warp * 2 + 0] = local_da;
            red_ab[warp * 2 + 1] = local_db;
        }
        __syncthreads();

        dq_unit_all[static_cast<size_t>(bt) * D + h * 64 + row] = red_dq[row] + red_dq[64 + row];
        dk_unit_all[static_cast<size_t>(bt) * D + h * 64 + row] = red_dk[row] + red_dk[64 + row];
        if (row == 0) {
            dalpha_all[static_cast<size_t>(bt) * H + h] = red_ab[0] + red_ab[2];
            dbeta_all[static_cast<size_t>(bt) * H + h]  = red_ab[1] + red_ab[3];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int col = 0; col < 64; ++col) {
        dS_g[col * 64 + row] = s_row[col];
    }
}

} // namespace

// -------------------- Public API Implementation --------------------

int device_count() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0) ? count : 0;
}

bool is_available() {
    return device_count() > 0;
}

std::string device_summary() {
    int count = device_count();
    if (count <= 0) return "no CUDA device found";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "CUDA device";
    std::ostringstream oss;
    double gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    if (count > 1) oss << count << "x ";
    oss << prop.name << " (CC " << prop.major << "." << prop.minor << ", "
        << static_cast<int>(gb * 10.0 + 0.5) / 10.0 << " GB VRAM"
        << (count > 1 ? " each)" : ")");
    return oss.str();
}

void truncated_svd_power_gpu(
    const std::vector<float>& matrix, int rows, int cols,
    int rank, int max_iter, float tol,
    std::vector<float>& U, std::vector<float>& S, std::vector<float>& V)
{
    U.assign(static_cast<size_t>(rows) * rank, 0.0f);
    V.assign(static_cast<size_t>(cols) * rank, 0.0f);
    S.assign(static_cast<size_t>(rank), 0.0f);
    if (rows <= 0 || cols <= 0 || rank <= 0) return;

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));

    try {
        DeviceBuffer<float> d_A(static_cast<size_t>(rows) * cols);
        DeviceBuffer<float> d_u(static_cast<size_t>(rows));
        DeviceBuffer<float> d_v(static_cast<size_t>(cols));
        d_A.upload(matrix.data(), matrix.size());

        std::vector<float> u(static_cast<size_t>(rows));
        std::vector<float> v(static_cast<size_t>(cols));
        std::vector<float> u_prev(static_cast<size_t>(rows));
        std::vector<std::vector<float>> u_basis;
        std::vector<std::vector<float>> v_basis;
        u_basis.reserve(static_cast<size_t>(rank));
        v_basis.reserve(static_cast<size_t>(rank));

        auto normalize_and_ortho = [](std::vector<float>& vec,
                                      const std::vector<std::vector<float>>& basis) -> float {
            size_t len = vec.size();
            for (const auto& prev : basis) {
                double dot = 0.0;
                for (size_t idx = 0; idx < len; ++idx) dot += static_cast<double>(vec[idx]) * prev[idx];
                float coeff = static_cast<float>(dot);
                for (size_t idx = 0; idx < len; ++idx) vec[idx] -= coeff * prev[idx];
            }
            double norm_sq = 0.0;
            for (size_t idx = 0; idx < len; ++idx) norm_sq += static_cast<double>(vec[idx]) * vec[idx];
            float norm = static_cast<float>(std::sqrt(norm_sq));
            if (norm < 1e-12f) return 0.0f;
            float inv = 1.0f / norm;
            for (size_t idx = 0; idx < len; ++idx) vec[idx] *= inv;
            return norm;
        };

        const float alpha_1 = 1.0f;
        const float beta_0  = 0.0f;

        for (int comp = 0; comp < rank; ++comp) {
            RNG rng(12345ULL + static_cast<uint64_t>(comp) * 7919ULL);
            for (int r = 0; r < rows; ++r) u[static_cast<size_t>(r)] = rng.f32() - 0.5f;
            if (normalize_and_ortho(u, u_basis) < 1e-12f) break;
            d_u.upload(u.data(), u.size());

            bool degenerate = false;
            for (int iter = 0; iter < max_iter; ++iter) {
                u_prev = u;
                CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_N, cols, rows,
                                         &alpha_1, d_A.ptr, cols, d_u.ptr, 1,
                                         &beta_0, d_v.ptr, 1));
                d_v.download(v.data(), v.size());
                if (normalize_and_ortho(v, v_basis) < 1e-12f) { degenerate = true; break; }
                d_v.upload(v.data(), v.size());

                CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_T, cols, rows,
                                         &alpha_1, d_A.ptr, cols, d_v.ptr, 1,
                                         &beta_0, d_u.ptr, 1));
                d_u.download(u.data(), u.size());
                if (normalize_and_ortho(u, u_basis) < 1e-12f) { degenerate = true; break; }
                d_u.upload(u.data(), u.size());

                double diff_pos = 0.0, diff_neg = 0.0;
                for (int r = 0; r < rows; ++r) {
                    double dp = static_cast<double>(u[static_cast<size_t>(r)]) - u_prev[static_cast<size_t>(r)];
                    double dn = static_cast<double>(u[static_cast<size_t>(r)]) + u_prev[static_cast<size_t>(r)];
                    diff_pos += dp * dp;
                    diff_neg += dn * dn;
                }
                if (std::sqrt(std::min(diff_pos, diff_neg)) < tol) break;
            }
            if (degenerate) break;

            CUBLAS_CHECK(cublasSgemv(handle, CUBLAS_OP_T, cols, rows,
                                     &alpha_1, d_A.ptr, cols, d_v.ptr, 1,
                                     &beta_0, d_u.ptr, 1));
            d_u.download(u.data(), u.size());
            float sigma = normalize_and_ortho(u, u_basis);
            if (sigma < 1e-12f) break;

            S[static_cast<size_t>(comp)] = sigma;
            for (int r = 0; r < rows; ++r) U[static_cast<size_t>(r) * rank + comp] = u[static_cast<size_t>(r)];
            for (int c = 0; c < cols; ++c) V[static_cast<size_t>(c) * rank + comp] = v[static_cast<size_t>(c)];
            u_basis.push_back(u);
            v_basis.push_back(v);

            d_u.upload(u.data(), u.size());
            float neg_sigma = -sigma;
            CUBLAS_CHECK(cublasSger(handle, cols, rows, &neg_sigma,
                                    d_v.ptr, 1, d_u.ptr, 1, d_A.ptr, cols));
        }
    } catch (...) {
        cublasDestroy(handle);
        throw;
    }

    cublasDestroy(handle);
}

void ngrc_accumulate_gram_gpu(
    const std::vector<float>& embed, int d_model, int k, int p,
    int vocab_size, int D_phi,
    const std::vector<int32_t>& ids, int start_pos, int end_pos,
    std::vector<float>& G, std::vector<float>& B)
{
    int usable = end_pos - start_pos;
    if (usable <= 0) throw std::runtime_error("corpus too short for given k");

    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    try {
        constexpr int BLOCK_SIZE = 1024;
        DeviceBuffer<float> d_embed(embed.size());
        DeviceBuffer<int32_t> d_ids(ids.size());
        DeviceBuffer<float> d_phi(static_cast<size_t>(BLOCK_SIZE) * D_phi);
        DeviceBuffer<float> d_G(static_cast<size_t>(D_phi) * D_phi);
        DeviceBuffer<float> d_B(static_cast<size_t>(vocab_size) * D_phi);

        d_embed.upload_async(embed.data(), embed.size(), stream);
        d_ids.upload_async(ids.data(), ids.size(), stream);
        d_G.zero_async(stream);
        d_B.zero_async(stream);

        const float alpha_1 = 1.0f;
        const float beta_1  = 1.0f;

        int processed = 0;
        int next_log  = 50000;

        for (int block_pos = start_pos; block_pos < end_pos; block_pos += BLOCK_SIZE) {
            int blk = std::min(BLOCK_SIZE, end_pos - block_pos);

            build_features_range_kernel<<<blk, 256, 0, stream>>>(
                d_embed.ptr, d_ids.ptr, block_pos,
                d_model, k, p, D_phi, blk, d_phi.ptr);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSsyrk(
                handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                D_phi, blk,
                &alpha_1, d_phi.ptr, D_phi,
                &beta_1, d_G.ptr, D_phi));

            dim3 grid_b(static_cast<unsigned int>(grid_1d(static_cast<size_t>(D_phi), 256)),
                        static_cast<unsigned int>(blk));
            accumulate_B_range_kernel<<<grid_b, 256, 0, stream>>>(
                d_phi.ptr, d_ids.ptr, block_pos, blk, D_phi, d_B.ptr);
            CUDA_CHECK(cudaGetLastError());

            processed += blk;
            if (processed >= next_log || processed == usable) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                printf("[ngrc-gpu] %d/%d positions\n", processed, usable);
                fflush(stdout);
                next_log = ((processed / 50000) + 1) * 50000;
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));
        G.resize(static_cast<size_t>(D_phi) * D_phi);
        B.resize(static_cast<size_t>(vocab_size) * D_phi);
        d_G.download(G.data(), G.size());
        d_B.download(B.data(), B.size());
    } catch (...) {
        cudaStreamDestroy(stream);
        cublasDestroy(handle);
        throw;
    }

    cudaStreamDestroy(stream);
    cublasDestroy(handle);
}

// -------------------- LaercGpuTrainer --------------------

struct LaercGpuTrainer::Impl {
    LAERCConfig cfg;
    int D_phi = 0;
    int max_batch = 0;
    int64_t step = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    DeviceBuffer<int32_t> d_ids;
    DeviceBuffer<int> d_positions;
    DeviceBuffer<float> d_embed;

    DeviceBuffer<float> d_W1, d_b1, d_W2, d_b2;
    DeviceBuffer<float> d_mW1, d_vW1, d_mb1, d_vb1;
    DeviceBuffer<float> d_mW2, d_vW2, d_mb2, d_vb2;

    DeviceBuffer<float> d_phi, d_h1p, d_h1a, d_logits;
    DeviceBuffer<float> d_dlogits, d_dh1a, d_dh1p;
    DeviceBuffer<float> d_gW1, d_gb1, d_gW2, d_gb2;

    DeviceBuffer<float> d_grad_sq;
    DeviceBuffer<float> d_loss_accum;
    DeviceBuffer<float> d_eval_loss;

    ~Impl() {
        if (stream) cudaStreamDestroy(stream);
        if (cublas) cublasDestroy(cublas);
    }

    void forward_and_ce(const int* host_positions, int B, float* loss_accum_ptr) {
        int D = D_phi;
        int H = cfg.mlp_hidden;
        int V = cfg.vocab_size;
        const float alpha_1 = 1.0f;
        const float beta_0  = 0.0f;

        d_positions.upload_async(host_positions, static_cast<size_t>(B), stream);

        build_features_kernel<<<B, 256, 0, stream>>>(
            d_embed.ptr, d_ids.ptr, d_positions.ptr,
            cfg.d_model, cfg.k, cfg.p, D, B, d_phi.ptr);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            H, B, D,
            &alpha_1, d_W1.ptr, D,
            d_phi.ptr, D,
            &beta_0, d_h1p.ptr, H));

        int bh = B * H;
        bias_silu_kernel<<<grid_1d(static_cast<size_t>(bh)), 256, 0, stream>>>(
            d_h1p.ptr, d_h1a.ptr, d_b1.ptr, H, bh);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(cublasSgemm(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            V, B, H,
            &alpha_1, d_W2.ptr, H,
            d_h1a.ptr, H,
            &beta_0, d_logits.ptr, V));

        int bv = B * V;
        bias_add_kernel<<<grid_1d(static_cast<size_t>(bv)), 256, 0, stream>>>(
            d_logits.ptr, d_b2.ptr, V, bv);
        CUDA_CHECK(cudaGetLastError());

        softmax_ce_backward_kernel<<<B, 256, 0, stream>>>(
            d_logits.ptr, d_ids.ptr, d_positions.ptr,
            V, B, d_dlogits.ptr, loss_accum_ptr);
        CUDA_CHECK(cudaGetLastError());
    }
};

LaercGpuTrainer::LaercGpuTrainer(
    const LAERCModel& model, const std::vector<int32_t>& ids, int max_batch)
    : impl_(std::make_unique<Impl>())
{
    if (max_batch <= 0) throw std::runtime_error("max_batch must be > 0");
    auto& st = *impl_;
    st.cfg = model.cfg;
    st.D_phi = model.D_phi;
    st.max_batch = max_batch;
    st.step = model.t_adam;

    CUBLAS_CHECK(cublasCreate(&st.cublas));
    CUDA_CHECK(cudaStreamCreate(&st.stream));
    CUBLAS_CHECK(cublasSetStream(st.cublas, st.stream));

    int D = st.D_phi;
    int H = st.cfg.mlp_hidden;
    int V = st.cfg.vocab_size;

    st.d_ids.allocate(ids.size());
    st.d_positions.allocate(static_cast<size_t>(max_batch));
    st.d_embed.allocate(model.embed.size());

    st.d_W1.allocate(model.W1.size());
    st.d_b1.allocate(model.b1.size());
    st.d_W2.allocate(model.W2.size());
    st.d_b2.allocate(model.b2.size());

    st.d_mW1.allocate(model.W1.size()); st.d_vW1.allocate(model.W1.size());
    st.d_mb1.allocate(model.b1.size()); st.d_vb1.allocate(model.b1.size());
    st.d_mW2.allocate(model.W2.size()); st.d_vW2.allocate(model.W2.size());
    st.d_mb2.allocate(model.b2.size()); st.d_vb2.allocate(model.b2.size());

    st.d_phi.allocate(static_cast<size_t>(max_batch) * D);
    st.d_h1p.allocate(static_cast<size_t>(max_batch) * H);
    st.d_h1a.allocate(static_cast<size_t>(max_batch) * H);
    st.d_logits.allocate(static_cast<size_t>(max_batch) * V);
    st.d_dlogits.allocate(static_cast<size_t>(max_batch) * V);
    st.d_dh1a.allocate(static_cast<size_t>(max_batch) * H);
    st.d_dh1p.allocate(static_cast<size_t>(max_batch) * H);

    st.d_gW1.allocate(model.W1.size());
    st.d_gb1.allocate(model.b1.size());
    st.d_gW2.allocate(model.W2.size());
    st.d_gb2.allocate(model.b2.size());

    st.d_grad_sq.allocate(1);
    st.d_loss_accum.allocate(1);
    st.d_eval_loss.allocate(1);

    st.d_ids.upload_async(ids.data(), ids.size(), st.stream);
    st.d_embed.upload_async(model.embed.data(), model.embed.size(), st.stream);
    st.d_W1.upload_async(model.W1.data(), model.W1.size(), st.stream);
    st.d_b1.upload_async(model.b1.data(), model.b1.size(), st.stream);
    st.d_W2.upload_async(model.W2.data(), model.W2.size(), st.stream);
    st.d_b2.upload_async(model.b2.data(), model.b2.size(), st.stream);

    st.d_mW1.zero_async(st.stream); st.d_vW1.zero_async(st.stream);
    st.d_mb1.zero_async(st.stream); st.d_vb1.zero_async(st.stream);
    st.d_mW2.zero_async(st.stream); st.d_vW2.zero_async(st.stream);
    st.d_mb2.zero_async(st.stream); st.d_vb2.zero_async(st.stream);
    st.d_loss_accum.zero_async(st.stream);
    st.d_eval_loss.zero_async(st.stream);

    CUDA_CHECK(cudaStreamSynchronize(st.stream));
}

LaercGpuTrainer::~LaercGpuTrainer() = default;

void LaercGpuTrainer::train_step(const int* host_positions, int batch_size, float lr) {
    auto& st = *impl_;
    if (batch_size <= 0 || batch_size > st.max_batch) {
        throw std::runtime_error("invalid batch_size for LaercGpuTrainer");
    }

    int B = batch_size;
    int D = st.D_phi;
    int H = st.cfg.mlp_hidden;
    int V = st.cfg.vocab_size;
    int bh = B * H;

    const float alpha_1 = 1.0f;
    const float beta_0  = 0.0f;

    st.forward_and_ce(host_positions, B, st.d_loss_accum.ptr);

    CUBLAS_CHECK(cublasSgemm(
        st.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        H, V, B,
        &alpha_1, st.d_h1a.ptr, H,
        st.d_dlogits.ptr, V,
        &beta_0, st.d_gW2.ptr, H));

    sum_rows_kernel<<<grid_1d(static_cast<size_t>(V)), 256, 0, st.stream>>>(
        st.d_dlogits.ptr, B, V, st.d_gb2.ptr);
    CUDA_CHECK(cudaGetLastError());

    CUBLAS_CHECK(cublasSgemm(
        st.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        H, B, V,
        &alpha_1, st.d_W2.ptr, H,
        st.d_dlogits.ptr, V,
        &beta_0, st.d_dh1a.ptr, H));

    silu_backward_kernel<<<grid_1d(static_cast<size_t>(bh)), 256, 0, st.stream>>>(
        st.d_h1p.ptr, st.d_dh1a.ptr, st.d_dh1p.ptr, bh);
    CUDA_CHECK(cudaGetLastError());

    CUBLAS_CHECK(cublasSgemm(
        st.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
        D, H, B,
        &alpha_1, st.d_phi.ptr, D,
        st.d_dh1p.ptr, H,
        &beta_0, st.d_gW1.ptr, D));

    sum_rows_kernel<<<grid_1d(static_cast<size_t>(H)), 256, 0, st.stream>>>(
        st.d_dh1p.ptr, B, H, st.d_gb1.ptr);
    CUDA_CHECK(cudaGetLastError());

    st.d_grad_sq.zero_async(st.stream);
    auto accum_sq = [&](const DeviceBuffer<float>& buf) {
        int blocks = std::min(grid_1d(buf.count, 256), 256);
        if (blocks > 0) {
            l2_norm_sq_kernel<<<blocks, 256, 0, st.stream>>>(buf.ptr, buf.count, st.d_grad_sq.ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    accum_sq(st.d_gW1);
    accum_sq(st.d_gb1);
    accum_sq(st.d_gW2);
    accum_sq(st.d_gb2);

    st.step++;
    float inv_bc1 = 1.0f / (1.0f - std::pow(st.cfg.beta1, static_cast<float>(st.step)));
    float inv_bc2 = 1.0f / (1.0f - std::pow(st.cfg.beta2, static_cast<float>(st.step)));

    auto run_adamw = [&](DeviceBuffer<float>& p_buf, const DeviceBuffer<float>& g_buf,
                         DeviceBuffer<float>& m_buf, DeviceBuffer<float>& v_buf, float wd) {
        if (p_buf.count == 0) return;
        adamw_update_kernel<<<grid_1d(p_buf.count, 256), 256, 0, st.stream>>>(
            p_buf.ptr, g_buf.ptr, m_buf.ptr, v_buf.ptr, p_buf.count,
            st.d_grad_sq.ptr, st.cfg.clip_norm, lr, wd,
            st.cfg.beta1, st.cfg.beta2, st.cfg.eps, inv_bc1, inv_bc2);
        CUDA_CHECK(cudaGetLastError());
    };
    run_adamw(st.d_W1, st.d_gW1, st.d_mW1, st.d_vW1, st.cfg.wd);
    run_adamw(st.d_b1, st.d_gb1, st.d_mb1, st.d_vb1, 0.0f);
    run_adamw(st.d_W2, st.d_gW2, st.d_mW2, st.d_vW2, st.cfg.wd);
    run_adamw(st.d_b2, st.d_gb2, st.d_mb2, st.d_vb2, 0.0f);
}

float LaercGpuTrainer::eval_loss(const std::vector<int>& val_positions) {
    auto& st = *impl_;
    if (val_positions.empty()) return 0.0f;

    double total_loss = 0.0;
    size_t total = val_positions.size();
    for (size_t offset = 0; offset < total; offset += static_cast<size_t>(st.max_batch)) {
        int chunk = static_cast<int>(std::min(static_cast<size_t>(st.max_batch), total - offset));
        st.d_eval_loss.zero_async(st.stream);
        st.forward_and_ce(val_positions.data() + offset, chunk, st.d_eval_loss.ptr);
        float chunk_mean = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&chunk_mean, st.d_eval_loss.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, st.stream));
        CUDA_CHECK(cudaStreamSynchronize(st.stream));
        total_loss += static_cast<double>(chunk_mean) * static_cast<double>(chunk);
    }
    return static_cast<float>(total_loss / static_cast<double>(total));
}

float LaercGpuTrainer::fetch_and_reset_loss(int steps_accumulated) {
    auto& st = *impl_;
    float loss_sum = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&loss_sum, st.d_loss_accum.ptr, sizeof(float),
                               cudaMemcpyDeviceToHost, st.stream));
    st.d_loss_accum.zero_async(st.stream);
    CUDA_CHECK(cudaStreamSynchronize(st.stream));
    return (steps_accumulated > 0) ? (loss_sum / static_cast<float>(steps_accumulated)) : 0.0f;
}

void LaercGpuTrainer::download_weights(LAERCModel& model) const {
    const auto& st = *impl_;
    CUDA_CHECK(cudaStreamSynchronize(st.stream));
    st.d_W1.download(model.W1.data(), model.W1.size());
    st.d_b1.download(model.b1.data(), model.b1.size());
    st.d_W2.download(model.W2.data(), model.W2.size());
    st.d_b2.download(model.b2.data(), model.b2.size());
    model.t_adam = st.step;
}

// -------------------- LAERC v2 Multi-GPU Trainer --------------------

struct GpuSwiGLUBlock {
    DeviceBuffer<float> g_norm, W_gate, W_up, W_down;
    DeviceBuffer<float> mg_norm, vg_norm;
    DeviceBuffer<float> mW_gate, vW_gate;
    DeviceBuffer<float> mW_up,   vW_up;
    DeviceBuffer<float> mW_down, vW_down;
    DeviceBuffer<float> gg_norm, gW_gate, gW_up, gW_down;

    // Layer activations
    DeviceBuffer<float> x_in, u_norm, inv_rms_blk, gate, up, mid;
};

struct GpuV2Replica {
    int device_id = 0;
    int B = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // Corpus & reservoir constants
    DeviceBuffer<int32_t> d_ids;
    DeviceBuffer<float> d_alphas, d_P_k, d_P_v;

    // Trainable parameters
    DeviceBuffer<float> d_embed;
    DeviceBuffer<float> d_g_in, d_W_in, d_b_in;
    std::vector<GpuSwiGLUBlock> layers;
    DeviceBuffer<float> d_g_final, d_W_head, d_b_head;

    // Optimizer moments (allocated only on master GPU 0)
    DeviceBuffer<float> d_m_embed, d_v_embed;
    DeviceBuffer<float> d_mP_k, d_vP_k;
    DeviceBuffer<float> d_mg_in, d_vg_in, d_mW_in, d_vW_in, d_mb_in, d_vb_in;
    DeviceBuffer<float> d_mg_final, d_vg_final, d_mW_head, d_vW_head, d_mb_head, d_vb_head;

    // Parameter gradients
    DeviceBuffer<float> d_g_embed;
    DeviceBuffer<float> d_gP_k;
    DeviceBuffer<float> d_gg_in, d_gW_in, d_gb_in;
    DeviceBuffer<float> d_gg_final, d_gW_head, d_gb_head;

    // Training streaming reservoir state
    DeviceBuffer<int>     d_cursors;
    DeviceBuffer<int32_t> d_local_toks;
    DeviceBuffer<float>   d_local_emb;
    DeviceBuffer<float>   d_scales;
    DeviceBuffer<float>   d_prev_ctx;
    DeviceBuffer<float>   d_delta_S;

    // Validation streaming reservoir state (allocated only on GPU 0)
    DeviceBuffer<int>     d_ev_cursors;
    DeviceBuffer<int32_t> d_ev_local_toks;
    DeviceBuffer<float>   d_ev_local_emb;
    DeviceBuffer<float>   d_ev_scales;
    DeviceBuffer<float>   d_ev_prev_ctx;
    DeviceBuffer<float>   d_ev_delta_S;

    // Forward/backward activation scratch
    DeviceBuffer<int32_t> d_targets;
    DeviceBuffer<float>   d_q_hat, d_q_norm;
    DeviceBuffer<float>   d_r_feat, d_r_norm, d_inv_rms_in;
    DeviceBuffer<float>   d_x_final, d_y_norm, d_inv_rms_final;
    DeviceBuffer<float>   d_logits, d_dlogits;
    DeviceBuffer<float>   d_dy, d_dx, d_dx_branch, d_du;
    DeviceBuffer<float>   d_dmid, d_dgate, d_dup;
    DeviceBuffer<float>   d_dr_norm, d_dr;

    // Scalars
    DeviceBuffer<float>   d_grad_sq;
    DeviceBuffer<float>   d_loss_accum;
    DeviceBuffer<float>   d_eval_loss;

    void release() {
        cudaSetDevice(device_id);
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        layers.clear();
        d_ids.release(); d_alphas.release(); d_P_k.release(); d_P_v.release();
        d_embed.release(); d_g_in.release(); d_W_in.release(); d_b_in.release();
        d_g_final.release(); d_W_head.release(); d_b_head.release();
        d_m_embed.release(); d_v_embed.release(); d_mP_k.release(); d_vP_k.release();
        d_mg_in.release(); d_vg_in.release(); d_mW_in.release(); d_vW_in.release();
        d_mb_in.release(); d_vb_in.release(); d_mg_final.release(); d_vg_final.release();
        d_mW_head.release(); d_vW_head.release(); d_mb_head.release(); d_vb_head.release();
        d_g_embed.release(); d_gP_k.release(); d_gg_in.release(); d_gW_in.release();
        d_gb_in.release(); d_gg_final.release(); d_gW_head.release(); d_gb_head.release();
        d_cursors.release(); d_local_toks.release(); d_local_emb.release();
        d_scales.release(); d_prev_ctx.release(); d_delta_S.release();
        d_ev_cursors.release(); d_ev_local_toks.release(); d_ev_local_emb.release();
        d_ev_scales.release(); d_ev_prev_ctx.release(); d_ev_delta_S.release();
        d_targets.release(); d_q_hat.release(); d_q_norm.release();
        d_r_feat.release(); d_r_norm.release(); d_inv_rms_in.release();
        d_x_final.release(); d_y_norm.release(); d_inv_rms_final.release();
        d_logits.release(); d_dlogits.release();
        d_dy.release(); d_dx.release(); d_dx_branch.release(); d_du.release();
        d_dmid.release(); d_dgate.release(); d_dup.release();
        d_dr_norm.release(); d_dr.release();
        d_grad_sq.release(); d_loss_accum.release(); d_eval_loss.release();
    }

    ~GpuV2Replica() { release(); }
};

struct LaercV2GpuTrainer::Impl {
    LAERCv2Config cfg;
    int D_res = 0;
    int total_batch = 0;
    int grad_accum = 1;
    int start_limit = 0;
    int end_limit = 0;
    int64_t step = 0;
    int ngpus = 1;

    std::vector<std::unique_ptr<GpuV2Replica>> reps;
    std::vector<bool> can_p2p;
    DeviceBuffer<float> d_peer_buf; // lives on GPU 0
    float* h_stage = nullptr;       // pinned host fallback if !can_p2p
    size_t max_tensor_elems = 0;

    ~Impl() {
        cudaSetDevice(0);
        d_peer_buf.release();
        if (h_stage) {
            cudaFreeHost(h_stage);
            h_stage = nullptr;
        }
        reps.clear();
        cudaSetDevice(0);
    }

    size_t reservoir_smem_bytes() const {
        return static_cast<size_t>(256 + 2 * cfg.delta_dim + cfg.d_embed) * sizeof(float);
    }

    size_t delta_bwd_smem_bytes() const {
        return static_cast<size_t>(256 + cfg.delta_dim) * sizeof(float);
    }

    void forward_from_features_and_ce(GpuV2Replica& rep, int B, float grad_scale, float* loss_dst) {
        int D = D_res;
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        const float alpha_1 = 1.0f;
        const float beta_0  = 0.0f;

        rmsnorm_forward_kernel<<<B, 256, 0, rep.stream>>>(
            rep.d_r_feat.ptr, rep.d_g_in.ptr, rep.d_r_norm.ptr, rep.d_inv_rms_in.ptr,
            D, B, cfg.norm_eps);
        CUDA_CHECK(cudaGetLastError());

        float* x0_ptr = (L > 0) ? rep.layers[0].x_in.ptr : rep.d_x_final.ptr;
        CUBLAS_CHECK(cublasSgemm(
            rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            H, B, D,
            &alpha_1, rep.d_W_in.ptr, D,
            rep.d_r_norm.ptr, D,
            &beta_0, x0_ptr, H));

        int bh = B * H;
        if (bh > 0) {
            bias_add_kernel<<<grid_1d(static_cast<size_t>(bh)), 256, 0, rep.stream>>>(
                x0_ptr, rep.d_b_in.ptr, H, bh);
            CUDA_CHECK(cudaGetLastError());
        }

        int bf = B * F;
        for (int l = 0; l < L; ++l) {
            auto& blk = rep.layers[static_cast<size_t>(l)];
            float* next_ptr = (l + 1 < L) ? rep.layers[static_cast<size_t>(l + 1)].x_in.ptr : rep.d_x_final.ptr;

            rmsnorm_forward_kernel<<<B, 256, 0, rep.stream>>>(
                blk.x_in.ptr, blk.g_norm.ptr, blk.u_norm.ptr, blk.inv_rms_blk.ptr,
                H, B, cfg.norm_eps);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                F, B, H,
                &alpha_1, blk.W_gate.ptr, H,
                blk.u_norm.ptr, H,
                &beta_0, blk.gate.ptr, F));

            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                F, B, H,
                &alpha_1, blk.W_up.ptr, H,
                blk.u_norm.ptr, H,
                &beta_0, blk.up.ptr, F));

            if (bf > 0) {
                swiglu_forward_kernel<<<grid_1d(static_cast<size_t>(bf)), 256, 0, rep.stream>>>(
                    blk.gate.ptr, blk.up.ptr, blk.mid.ptr, bf);
                CUDA_CHECK(cudaGetLastError());
            }

            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                H, B, F,
                &alpha_1, blk.W_down.ptr, F,
                blk.mid.ptr, F,
                &beta_0, next_ptr, H));

            if (bh > 0) {
                residual_add_kernel<<<grid_1d(static_cast<size_t>(bh)), 256, 0, rep.stream>>>(
                    next_ptr, blk.x_in.ptr, bh);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        rmsnorm_forward_kernel<<<B, 256, 0, rep.stream>>>(
            rep.d_x_final.ptr, rep.d_g_final.ptr, rep.d_y_norm.ptr, rep.d_inv_rms_final.ptr,
            H, B, cfg.norm_eps);
        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(cublasSgemm(
            rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            V, B, H,
            &alpha_1, rep.d_W_head.ptr, H,
            rep.d_y_norm.ptr, H,
            &beta_0, rep.d_logits.ptr, V));

        int bv = B * V;
        if (bv > 0) {
            bias_add_kernel<<<grid_1d(static_cast<size_t>(bv)), 256, 0, rep.stream>>>(
                rep.d_logits.ptr, rep.d_b_head.ptr, V, bv);
            CUDA_CHECK(cudaGetLastError());
        }

        v2_softmax_ce_backward_kernel<<<B, 256, 0, rep.stream>>>(
            rep.d_logits.ptr, rep.d_targets.ptr, V, B, grad_scale,
            rep.d_dlogits.ptr, loss_dst);
        CUDA_CHECK(cudaGetLastError());
    }

    void enqueue_replica_microsteps(GpuV2Replica& rep, float grad_scale) {
        CUDA_CHECK(cudaSetDevice(rep.device_id));

        int B  = rep.B;
        int D  = D_res;
        int H  = cfg.d_hidden;
        int F  = cfg.d_ff;
        int L  = cfg.num_layers;
        int V  = cfg.vocab_size;

        const float alpha_1 = 1.0f;
        const float beta_0  = 0.0f;
        const float beta_1  = 1.0f;

        // Zero accumulation targets once before micro-steps
        if (cfg.train_embed) rep.d_g_embed.zero_async(rep.stream);
        if (cfg.delta_dim > 0) rep.d_gP_k.zero_async(rep.stream);
        rep.d_gg_in.zero_async(rep.stream);
        rep.d_gb_in.zero_async(rep.stream);
        for (int l = 0; l < L; ++l) rep.layers[static_cast<size_t>(l)].gg_norm.zero_async(rep.stream);
        rep.d_gg_final.zero_async(rep.stream);
        rep.d_gb_head.zero_async(rep.stream);

        int bh = B * H;
        int bf = B * F;
        int delta_off = (cfg.local_k + cfg.num_scales) * cfg.d_embed;

        for (int acc = 0; acc < grad_accum; ++acc) {
            const float beta_acc = (acc == 0) ? 0.0f : 1.0f;

            v2_reservoir_step_kernel<<<B, 256, reservoir_smem_bytes(), rep.stream>>>(
                rep.d_ids.ptr, rep.d_embed.ptr, rep.d_P_k.ptr, rep.d_P_v.ptr, rep.d_alphas.ptr,
                cfg.d_embed, cfg.local_k, cfg.num_scales, cfg.delta_dim, D,
                cfg.delta_gamma, cfg.delta_eta,
                start_limit, end_limit, B,
                rep.d_cursors.ptr, rep.d_local_toks.ptr, rep.d_local_emb.ptr,
                rep.d_scales.ptr, rep.d_prev_ctx.ptr, rep.d_delta_S.ptr,
                rep.d_r_feat.ptr, rep.d_targets.ptr,
                (cfg.delta_dim > 0) ? rep.d_q_hat.ptr : nullptr,
                (cfg.delta_dim > 0) ? rep.d_q_norm.ptr : nullptr);
            CUDA_CHECK(cudaGetLastError());

            forward_from_features_and_ce(rep, B, grad_scale, rep.d_loss_accum.ptr);

            // Head backward
            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                H, V, B,
                &alpha_1, rep.d_y_norm.ptr, H,
                rep.d_dlogits.ptr, V,
                &beta_acc, rep.d_gW_head.ptr, H));

            sum_rows_add_kernel<<<grid_1d(static_cast<size_t>(V)), 256, 0, rep.stream>>>(
                rep.d_dlogits.ptr, B, V, rep.d_gb_head.ptr);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                H, B, V,
                &alpha_1, rep.d_W_head.ptr, H,
                rep.d_dlogits.ptr, V,
                &beta_0, rep.d_dy.ptr, H));

            rmsnorm_backward_kernel<<<B, 256, 0, rep.stream>>>(
                rep.d_x_final.ptr, rep.d_inv_rms_final.ptr, rep.d_g_final.ptr,
                rep.d_dy.ptr, rep.d_dx.ptr, rep.d_gg_final.ptr, H, B);
            CUDA_CHECK(cudaGetLastError());

            // SwiGLU blocks backward
            for (int l = L - 1; l >= 0; --l) {
                auto& blk = rep.layers[static_cast<size_t>(l)];

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    F, H, B,
                    &alpha_1, blk.mid.ptr, F,
                    rep.d_dx.ptr, H,
                    &beta_acc, blk.gW_down.ptr, F));

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    F, B, H,
                    &alpha_1, blk.W_down.ptr, F,
                    rep.d_dx.ptr, H,
                    &beta_0, rep.d_dmid.ptr, F));

                if (bf > 0) {
                    swiglu_backward_kernel<<<grid_1d(static_cast<size_t>(bf)), 256, 0, rep.stream>>>(
                        blk.gate.ptr, blk.up.ptr, rep.d_dmid.ptr, rep.d_dgate.ptr, rep.d_dup.ptr, bf);
                    CUDA_CHECK(cudaGetLastError());
                }

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    H, F, B,
                    &alpha_1, blk.u_norm.ptr, H,
                    rep.d_dgate.ptr, F,
                    &beta_acc, blk.gW_gate.ptr, H));

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    H, F, B,
                    &alpha_1, blk.u_norm.ptr, H,
                    rep.d_dup.ptr, F,
                    &beta_acc, blk.gW_up.ptr, H));

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    H, B, F,
                    &alpha_1, blk.W_gate.ptr, H,
                    rep.d_dgate.ptr, F,
                    &beta_0, rep.d_du.ptr, H));

                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    H, B, F,
                    &alpha_1, blk.W_up.ptr, H,
                    rep.d_dup.ptr, F,
                    &beta_1, rep.d_du.ptr, H));

                rmsnorm_backward_kernel<<<B, 256, 0, rep.stream>>>(
                    blk.x_in.ptr, blk.inv_rms_blk.ptr, blk.g_norm.ptr,
                    rep.d_du.ptr, rep.d_dx_branch.ptr, blk.gg_norm.ptr, H, B);
                CUDA_CHECK(cudaGetLastError());

                if (bh > 0) {
                    residual_add_kernel<<<grid_1d(static_cast<size_t>(bh)), 256, 0, rep.stream>>>(
                        rep.d_dx.ptr, rep.d_dx_branch.ptr, bh);
                    CUDA_CHECK(cudaGetLastError());
                }
            }

            // Input projection & RMSNorm backward
            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                D, H, B,
                &alpha_1, rep.d_r_norm.ptr, D,
                rep.d_dx.ptr, H,
                &beta_acc, rep.d_gW_in.ptr, D));

            sum_rows_add_kernel<<<grid_1d(static_cast<size_t>(H)), 256, 0, rep.stream>>>(
                rep.d_dx.ptr, B, H, rep.d_gb_in.ptr);
            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(cublasSgemm(
                rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D, B, H,
                &alpha_1, rep.d_W_in.ptr, D,
                rep.d_dx.ptr, H,
                &beta_0, rep.d_dr_norm.ptr, D));

            rmsnorm_backward_kernel<<<B, 256, 0, rep.stream>>>(
                rep.d_r_feat.ptr, rep.d_inv_rms_in.ptr, rep.d_g_in.ptr,
                rep.d_dr_norm.ptr, rep.d_dr.ptr, rep.d_gg_in.ptr, D, B);
            CUDA_CHECK(cudaGetLastError());

            // Local BPTT-free embedding grad scatter
            if (cfg.train_embed) {
                size_t scatter_total = static_cast<size_t>(B) * cfg.local_k * cfg.d_embed;
                if (scatter_total > 0) {
                    scatter_embed_grad_kernel<<<grid_1d(scatter_total), 256, 0, rep.stream>>>(
                        rep.d_dr.ptr, rep.d_local_toks.ptr,
                        D, cfg.local_k, cfg.d_embed, V, B, rep.d_g_embed.ptr);
                    CUDA_CHECK(cudaGetLastError());
                }
            }

            // Instantaneous BPTT-free P_k query projection grad
            if (cfg.delta_dim > 0) {
                v2_delta_query_backward_kernel<<<B, 256, delta_bwd_smem_bytes(), rep.stream>>>(
                    rep.d_dr.ptr, rep.d_delta_S.ptr, rep.d_q_hat.ptr, rep.d_q_norm.ptr,
                    rep.d_prev_ctx.ptr, D, delta_off, cfg.delta_dim, cfg.d_embed, B, rep.d_gP_k.ptr);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    void reduce_grad_from_peer(DeviceBuffer<float>& dst0, const DeviceBuffer<float>& src_g, int g) {
        if (dst0.count == 0) return;
        size_t bytes = dst0.count * sizeof(float);
        auto& rep0 = *reps[0];
        auto& repg = *reps[static_cast<size_t>(g)];

        if (can_p2p[static_cast<size_t>(g)]) {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyPeerAsync(d_peer_buf.ptr, 0, src_g.ptr, repg.device_id, bytes, rep0.stream));
            add_vec_kernel<<<grid_1d(dst0.count), 256, 0, rep0.stream>>>(dst0.ptr, d_peer_buf.ptr, dst0.count);
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaMemcpyAsync(h_stage, src_g.ptr, bytes, cudaMemcpyDeviceToHost, repg.stream));
            CUDA_CHECK(cudaStreamSynchronize(repg.stream));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(d_peer_buf.ptr, h_stage, bytes, cudaMemcpyHostToDevice, rep0.stream));
            add_vec_kernel<<<grid_1d(dst0.count), 256, 0, rep0.stream>>>(dst0.ptr, d_peer_buf.ptr, dst0.count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
        }
    }

    void broadcast_param_to_peer(const DeviceBuffer<float>& src0, DeviceBuffer<float>& dst_g, int g) {
        if (src0.count == 0) return;
        size_t bytes = src0.count * sizeof(float);
        auto& rep0 = *reps[0];
        auto& repg = *reps[static_cast<size_t>(g)];

        if (can_p2p[static_cast<size_t>(g)]) {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst_g.ptr, repg.device_id, src0.ptr, 0, bytes, rep0.stream));
        } else {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(h_stage, src0.ptr, bytes, cudaMemcpyDeviceToHost, rep0.stream));
            CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaMemcpyAsync(dst_g.ptr, h_stage, bytes, cudaMemcpyHostToDevice, repg.stream));
            CUDA_CHECK(cudaStreamSynchronize(repg.stream));
        }
    }
};

LaercV2GpuTrainer::LaercV2GpuTrainer(
    const LAERCv2Model& model,
    const std::vector<int32_t>& ids,
    int train_start, int train_end,
    int batch_size, uint64_t seed,
    int requested_gpus,
    int grad_accum)
    : impl_(new Impl())
{
    auto& st = *impl_;
    if (batch_size <= 0) throw std::runtime_error("invalid batch_size for LaercV2GpuTrainer");

    int avail = device_count();
    if (avail <= 0) throw std::runtime_error("no CUDA devices found");
    st.ngpus = (requested_gpus > 0) ? std::min(requested_gpus, avail) : avail;
    if (batch_size < st.ngpus) st.ngpus = std::max(1, batch_size);

    st.cfg = model.cfg;
    st.D_res = model.res_dim();
    st.total_batch = batch_size;
    st.grad_accum = std::max(1, grad_accum);
    st.start_limit = train_start;
    st.end_limit = train_end;
    st.step = model.t_adam;

    int D  = st.D_res;
    int H  = st.cfg.d_hidden;
    int F  = st.cfg.d_ff;
    int L  = st.cfg.num_layers;
    int V  = st.cfg.vocab_size;
    int d  = st.cfg.d_embed;
    int k  = st.cfg.local_k;
    int M  = st.cfg.num_scales;
    int ds = st.cfg.delta_dim;

    // Precompute global initial cursors spaced across [train_start, train_end)
    int span = std::max(1, st.end_limit - st.start_limit);
    RNG rng(seed + 1337);
    std::vector<int> all_cursors(static_cast<size_t>(batch_size));
    for (int b = 0; b < batch_size; ++b) {
        int base = st.start_limit + static_cast<int>((static_cast<int64_t>(b) * span) / batch_size);
        int jitter = (span > batch_size * 4) ? rng.below(span / batch_size) : 0;
        int pos = base + jitter;
        if (pos >= st.end_limit) pos = st.start_limit;
        all_cursors[static_cast<size_t>(b)] = pos;
    }

    st.reps.resize(static_cast<size_t>(st.ngpus));
    st.can_p2p.assign(static_cast<size_t>(st.ngpus), false);

    int base_b = batch_size / st.ngpus;
    int rem_b  = batch_size % st.ngpus;
    int cursor_offset = 0;

    for (int g = 0; g < st.ngpus; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        auto rep_ptr = std::unique_ptr<GpuV2Replica>(new GpuV2Replica());
        auto& rep = *rep_ptr;
        rep.device_id = g;
        rep.B = base_b + (g < rem_b ? 1 : 0);
        int B = rep.B;

        CUDA_CHECK(cudaStreamCreate(&rep.stream));
        CUBLAS_CHECK(cublasCreate(&rep.cublas));
        CUBLAS_CHECK(cublasSetStream(rep.cublas, rep.stream));

        rep.d_ids.allocate(ids.size());
        rep.d_alphas.allocate(model.alphas.size());
        rep.d_P_k.allocate(model.P_k.size());
        rep.d_P_v.allocate(model.P_v.size());

        rep.d_embed.allocate(model.embed.size());
        rep.d_g_in.allocate(model.g_in.size());
        rep.d_W_in.allocate(model.W_in.size());
        rep.d_b_in.allocate(model.b_in.size());
        rep.d_g_final.allocate(model.g_final.size());
        rep.d_W_head.allocate(model.W_head.size());
        rep.d_b_head.allocate(model.b_head.size());

        if (st.cfg.train_embed) rep.d_g_embed.allocate(model.embed.size());
        if (ds > 0) rep.d_gP_k.allocate(model.P_k.size());
        rep.d_gg_in.allocate(model.g_in.size());
        rep.d_gW_in.allocate(model.W_in.size());
        rep.d_gb_in.allocate(model.b_in.size());
        rep.d_gg_final.allocate(model.g_final.size());
        rep.d_gW_head.allocate(model.W_head.size());
        rep.d_gb_head.allocate(model.b_head.size());

        if (g == 0) {
            if (st.cfg.train_embed) {
                rep.d_m_embed.allocate(model.embed.size());
                rep.d_v_embed.allocate(model.embed.size());
            }
            if (ds > 0) {
                rep.d_mP_k.allocate(model.P_k.size());
                rep.d_vP_k.allocate(model.P_k.size());
            }
            rep.d_mg_in.allocate(model.g_in.size());     rep.d_vg_in.allocate(model.g_in.size());
            rep.d_mW_in.allocate(model.W_in.size());     rep.d_vW_in.allocate(model.W_in.size());
            rep.d_mb_in.allocate(model.b_in.size());     rep.d_vb_in.allocate(model.b_in.size());
            rep.d_mg_final.allocate(model.g_final.size()); rep.d_vg_final.allocate(model.g_final.size());
            rep.d_mW_head.allocate(model.W_head.size()); rep.d_vW_head.allocate(model.W_head.size());
            rep.d_mb_head.allocate(model.b_head.size()); rep.d_vb_head.allocate(model.b_head.size());

            rep.d_ev_cursors.allocate(static_cast<size_t>(B));
            rep.d_ev_local_toks.allocate(static_cast<size_t>(B) * k);
            rep.d_ev_local_emb.allocate(static_cast<size_t>(B) * k * d);
            rep.d_ev_scales.allocate(static_cast<size_t>(B) * M * d);
            rep.d_ev_prev_ctx.allocate(static_cast<size_t>(B) * d);
            rep.d_ev_delta_S.allocate(static_cast<size_t>(B) * ds * ds);
            rep.d_grad_sq.allocate(1);
            rep.d_eval_loss.allocate(1);
        }

        rep.layers.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            const auto& h_blk = model.layers[static_cast<size_t>(l)];
            auto& g_blk = rep.layers[static_cast<size_t>(l)];
            g_blk.g_norm.allocate(h_blk.g_norm.size());
            g_blk.W_gate.allocate(h_blk.W_gate.size());
            g_blk.W_up.allocate(h_blk.W_up.size());
            g_blk.W_down.allocate(h_blk.W_down.size());

            g_blk.gg_norm.allocate(h_blk.g_norm.size());
            g_blk.gW_gate.allocate(h_blk.W_gate.size());
            g_blk.gW_up.allocate(h_blk.W_up.size());
            g_blk.gW_down.allocate(h_blk.W_down.size());

            if (g == 0) {
                g_blk.mg_norm.allocate(h_blk.g_norm.size()); g_blk.vg_norm.allocate(h_blk.g_norm.size());
                g_blk.mW_gate.allocate(h_blk.W_gate.size()); g_blk.vW_gate.allocate(h_blk.W_gate.size());
                g_blk.mW_up.allocate(h_blk.W_up.size());     g_blk.vW_up.allocate(h_blk.W_up.size());
                g_blk.mW_down.allocate(h_blk.W_down.size()); g_blk.vW_down.allocate(h_blk.W_down.size());
            }

            g_blk.x_in.allocate(static_cast<size_t>(B) * H);
            g_blk.u_norm.allocate(static_cast<size_t>(B) * H);
            g_blk.inv_rms_blk.allocate(static_cast<size_t>(B));
            g_blk.gate.allocate(static_cast<size_t>(B) * F);
            g_blk.up.allocate(static_cast<size_t>(B) * F);
            g_blk.mid.allocate(static_cast<size_t>(B) * F);
        }

        rep.d_cursors.allocate(static_cast<size_t>(B));
        rep.d_local_toks.allocate(static_cast<size_t>(B) * k);
        rep.d_local_emb.allocate(static_cast<size_t>(B) * k * d);
        rep.d_scales.allocate(static_cast<size_t>(B) * M * d);
        rep.d_prev_ctx.allocate(static_cast<size_t>(B) * d);
        rep.d_delta_S.allocate(static_cast<size_t>(B) * ds * ds);

        rep.d_targets.allocate(static_cast<size_t>(B));
        if (ds > 0) {
            rep.d_q_hat.allocate(static_cast<size_t>(B) * ds);
            rep.d_q_norm.allocate(static_cast<size_t>(B));
        }
        rep.d_r_feat.allocate(static_cast<size_t>(B) * D);
        rep.d_r_norm.allocate(static_cast<size_t>(B) * D);
        rep.d_inv_rms_in.allocate(static_cast<size_t>(B));
        rep.d_x_final.allocate(static_cast<size_t>(B) * H);
        rep.d_y_norm.allocate(static_cast<size_t>(B) * H);
        rep.d_inv_rms_final.allocate(static_cast<size_t>(B));
        rep.d_logits.allocate(static_cast<size_t>(B) * V);
        rep.d_dlogits.allocate(static_cast<size_t>(B) * V);
        rep.d_dy.allocate(static_cast<size_t>(B) * H);
        rep.d_dx.allocate(static_cast<size_t>(B) * H);
        rep.d_dx_branch.allocate(static_cast<size_t>(B) * H);
        rep.d_du.allocate(static_cast<size_t>(B) * H);
        rep.d_dmid.allocate(static_cast<size_t>(B) * F);
        rep.d_dgate.allocate(static_cast<size_t>(B) * F);
        rep.d_dup.allocate(static_cast<size_t>(B) * F);
        rep.d_dr_norm.allocate(static_cast<size_t>(B) * D);
        rep.d_dr.allocate(static_cast<size_t>(B) * D);
        rep.d_loss_accum.allocate(1);

        // Upload initial state
        rep.d_ids.upload_async(ids.data(), ids.size(), rep.stream);
        rep.d_alphas.upload_async(model.alphas.data(), model.alphas.size(), rep.stream);
        rep.d_P_k.upload_async(model.P_k.data(), model.P_k.size(), rep.stream);
        rep.d_P_v.upload_async(model.P_v.data(), model.P_v.size(), rep.stream);

        rep.d_embed.upload_async(model.embed.data(), model.embed.size(), rep.stream);
        rep.d_g_in.upload_async(model.g_in.data(), model.g_in.size(), rep.stream);
        rep.d_W_in.upload_async(model.W_in.data(), model.W_in.size(), rep.stream);
        rep.d_b_in.upload_async(model.b_in.data(), model.b_in.size(), rep.stream);
        rep.d_g_final.upload_async(model.g_final.data(), model.g_final.size(), rep.stream);
        rep.d_W_head.upload_async(model.W_head.data(), model.W_head.size(), rep.stream);
        rep.d_b_head.upload_async(model.b_head.data(), model.b_head.size(), rep.stream);

        if (g == 0) {
            if (st.cfg.train_embed) {
                rep.d_m_embed.zero_async(rep.stream);
                rep.d_v_embed.zero_async(rep.stream);
            }
            if (ds > 0) {
                rep.d_mP_k.zero_async(rep.stream);
                rep.d_vP_k.zero_async(rep.stream);
            }
            rep.d_mg_in.zero_async(rep.stream);     rep.d_vg_in.zero_async(rep.stream);
            rep.d_mW_in.zero_async(rep.stream);     rep.d_vW_in.zero_async(rep.stream);
            rep.d_mb_in.zero_async(rep.stream);     rep.d_vb_in.zero_async(rep.stream);
            rep.d_mg_final.zero_async(rep.stream);  rep.d_vg_final.zero_async(rep.stream);
            rep.d_mW_head.zero_async(rep.stream);   rep.d_vW_head.zero_async(rep.stream);
            rep.d_mb_head.zero_async(rep.stream);   rep.d_vb_head.zero_async(rep.stream);
            rep.d_eval_loss.zero_async(rep.stream);
        }

        for (int l = 0; l < L; ++l) {
            const auto& h_blk = model.layers[static_cast<size_t>(l)];
            auto& g_blk = rep.layers[static_cast<size_t>(l)];
            g_blk.g_norm.upload_async(h_blk.g_norm.data(), h_blk.g_norm.size(), rep.stream);
            g_blk.W_gate.upload_async(h_blk.W_gate.data(), h_blk.W_gate.size(), rep.stream);
            g_blk.W_up.upload_async(h_blk.W_up.data(), h_blk.W_up.size(), rep.stream);
            g_blk.W_down.upload_async(h_blk.W_down.data(), h_blk.W_down.size(), rep.stream);
            if (g == 0) {
                g_blk.mg_norm.zero_async(rep.stream); g_blk.vg_norm.zero_async(rep.stream);
                g_blk.mW_gate.zero_async(rep.stream); g_blk.vW_gate.zero_async(rep.stream);
                g_blk.mW_up.zero_async(rep.stream);   g_blk.vW_up.zero_async(rep.stream);
                g_blk.mW_down.zero_async(rep.stream); g_blk.vW_down.zero_async(rep.stream);
            }
        }

        rep.d_cursors.upload_async(all_cursors.data() + cursor_offset, static_cast<size_t>(B), rep.stream);
        cursor_offset += B;

        std::vector<int32_t> h_neg1(static_cast<size_t>(B) * k, -1);
        if (!h_neg1.empty()) rep.d_local_toks.upload_async(h_neg1.data(), h_neg1.size(), rep.stream);
        rep.d_local_emb.zero_async(rep.stream);
        rep.d_scales.zero_async(rep.stream);
        rep.d_prev_ctx.zero_async(rep.stream);
        rep.d_delta_S.zero_async(rep.stream);
        rep.d_loss_accum.zero_async(rep.stream);

        CUDA_CHECK(cudaStreamSynchronize(rep.stream));
        st.reps[static_cast<size_t>(g)] = std::move(rep_ptr);
    }

    // Configure multi-GPU peer access / staging buffer if ngpus > 1
    if (st.ngpus > 1) {
        size_t mx = 0;
        mx = std::max(mx, model.embed.size());
        mx = std::max(mx, model.P_k.size());
        mx = std::max(mx, model.W_in.size());
        mx = std::max(mx, model.W_head.size());
        for (const auto& blk : model.layers) {
            mx = std::max(mx, blk.W_gate.size());
            mx = std::max(mx, blk.W_up.size());
            mx = std::max(mx, blk.W_down.size());
        }
        st.max_tensor_elems = mx;

        bool need_host_stage = false;
        for (int g = 1; g < st.ngpus; ++g) {
            int p2p_0g = 0, p2p_g0 = 0;
            cudaDeviceCanAccessPeer(&p2p_0g, 0, g);
            cudaDeviceCanAccessPeer(&p2p_g0, g, 0);
            if (p2p_0g && p2p_g0) {
                cudaSetDevice(0);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(g, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(g);
                cudaError_t e2 = cudaDeviceEnablePeerAccess(0, 0);
                if (e2 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                if ((e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) &&
                    (e2 == cudaSuccess || e2 == cudaErrorPeerAccessAlreadyEnabled)) {
                    st.can_p2p[static_cast<size_t>(g)] = true;
                } else {
                    need_host_stage = true;
                }
            } else {
                need_host_stage = true;
            }
        }

        CUDA_CHECK(cudaSetDevice(0));
        st.d_peer_buf.allocate(st.max_tensor_elems);
        if (need_host_stage && st.max_tensor_elems > 0) {
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&st.h_stage),
                                     st.max_tensor_elems * sizeof(float),
                                     cudaHostAllocDefault));
        }
    }

    CUDA_CHECK(cudaSetDevice(0));
}

LaercV2GpuTrainer::~LaercV2GpuTrainer() = default;

int LaercV2GpuTrainer::num_gpus() const {
    return impl_->ngpus;
}

void LaercV2GpuTrainer::prime_reservoirs(int prime_steps) {
    auto& st = *impl_;
    size_t smem = st.reservoir_smem_bytes();
    for (int g = 0; g < st.ngpus; ++g) {
        auto& rep = *st.reps[static_cast<size_t>(g)];
        CUDA_CHECK(cudaSetDevice(rep.device_id));
        for (int p = 0; p < prime_steps; ++p) {
            v2_reservoir_step_kernel<<<rep.B, 256, smem, rep.stream>>>(
                rep.d_ids.ptr, rep.d_embed.ptr, rep.d_P_k.ptr, rep.d_P_v.ptr, rep.d_alphas.ptr,
                st.cfg.d_embed, st.cfg.local_k, st.cfg.num_scales, st.cfg.delta_dim, st.D_res,
                st.cfg.delta_gamma, st.cfg.delta_eta,
                st.start_limit, st.end_limit, rep.B,
                rep.d_cursors.ptr, rep.d_local_toks.ptr, rep.d_local_emb.ptr,
                rep.d_scales.ptr, rep.d_prev_ctx.ptr, rep.d_delta_S.ptr,
                nullptr, nullptr, nullptr, nullptr);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    for (int g = 0; g < st.ngpus; ++g) {
        auto& rep = *st.reps[static_cast<size_t>(g)];
        CUDA_CHECK(cudaSetDevice(rep.device_id));
        CUDA_CHECK(cudaStreamSynchronize(rep.stream));
    }
    CUDA_CHECK(cudaSetDevice(0));
}

void LaercV2GpuTrainer::train_step(float lr) {
    auto& st = *impl_;
    float grad_scale = 1.0f / static_cast<float>(static_cast<int64_t>(st.total_batch) * st.grad_accum);

    // 1. Launch forward + backward micro-steps concurrently on all GPUs
    for (int g = 0; g < st.ngpus; ++g) {
        st.enqueue_replica_microsteps(*st.reps[static_cast<size_t>(g)], grad_scale);
    }

    auto& rep0 = *st.reps[0];
    int L = st.cfg.num_layers;

    // 2. If multi-GPU, synchronize peers and sum gradients into GPU 0
    if (st.ngpus > 1) {
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaStreamSynchronize(repg.stream));
        }
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            if (st.cfg.train_embed) st.reduce_grad_from_peer(rep0.d_g_embed, repg.d_g_embed, g);
            if (st.cfg.delta_dim > 0) st.reduce_grad_from_peer(rep0.d_gP_k, repg.d_gP_k, g);
            st.reduce_grad_from_peer(rep0.d_gg_in, repg.d_gg_in, g);
            st.reduce_grad_from_peer(rep0.d_gW_in, repg.d_gW_in, g);
            st.reduce_grad_from_peer(rep0.d_gb_in, repg.d_gb_in, g);
            for (int l = 0; l < L; ++l) {
                auto& b0 = rep0.layers[static_cast<size_t>(l)];
                auto& bg = repg.layers[static_cast<size_t>(l)];
                st.reduce_grad_from_peer(b0.gg_norm, bg.gg_norm, g);
                st.reduce_grad_from_peer(b0.gW_gate, bg.gW_gate, g);
                st.reduce_grad_from_peer(b0.gW_up,   bg.gW_up,   g);
                st.reduce_grad_from_peer(b0.gW_down, bg.gW_down, g);
            }
            st.reduce_grad_from_peer(rep0.d_gg_final, repg.d_gg_final, g);
            st.reduce_grad_from_peer(rep0.d_gW_head,  repg.d_gW_head,  g);
            st.reduce_grad_from_peer(rep0.d_gb_head,  repg.d_gb_head,  g);
        }
    }

    // 3. Global L2 norm squared + AdamW on master GPU 0
    CUDA_CHECK(cudaSetDevice(0));
    rep0.d_grad_sq.zero_async(rep0.stream);
    auto accum_sq = [&](const DeviceBuffer<float>& buf) {
        if (buf.count == 0) return;
        int blocks = std::min(grid_1d(buf.count, 256), 256);
        if (blocks > 0) {
            l2_norm_sq_kernel<<<blocks, 256, 0, rep0.stream>>>(buf.ptr, buf.count, rep0.d_grad_sq.ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (st.cfg.train_embed) accum_sq(rep0.d_g_embed);
    if (st.cfg.delta_dim > 0) accum_sq(rep0.d_gP_k);
    accum_sq(rep0.d_gg_in);
    accum_sq(rep0.d_gW_in);
    accum_sq(rep0.d_gb_in);
    for (int l = 0; l < L; ++l) {
        const auto& blk = rep0.layers[static_cast<size_t>(l)];
        accum_sq(blk.gg_norm);
        accum_sq(blk.gW_gate);
        accum_sq(blk.gW_up);
        accum_sq(blk.gW_down);
    }
    accum_sq(rep0.d_gg_final);
    accum_sq(rep0.d_gW_head);
    accum_sq(rep0.d_gb_head);

    st.step++;
    float inv_bc1 = 1.0f / (1.0f - std::pow(st.cfg.beta1, static_cast<float>(st.step)));
    float inv_bc2 = 1.0f / (1.0f - std::pow(st.cfg.beta2, static_cast<float>(st.step)));

    auto run_adamw = [&](DeviceBuffer<float>& p_buf, const DeviceBuffer<float>& g_buf,
                         DeviceBuffer<float>& m_buf, DeviceBuffer<float>& v_buf, float wd) {
        if (p_buf.count == 0) return;
        adamw_update_kernel<<<grid_1d(p_buf.count, 256), 256, 0, rep0.stream>>>(
            p_buf.ptr, g_buf.ptr, m_buf.ptr, v_buf.ptr, p_buf.count,
            rep0.d_grad_sq.ptr, st.cfg.clip_norm, lr, wd,
            st.cfg.beta1, st.cfg.beta2, st.cfg.eps, inv_bc1, inv_bc2);
        CUDA_CHECK(cudaGetLastError());
    };

    if (st.cfg.train_embed) {
        run_adamw(rep0.d_embed, rep0.d_g_embed, rep0.d_m_embed, rep0.d_v_embed, st.cfg.wd);
    }
    if (st.cfg.delta_dim > 0) {
        run_adamw(rep0.d_P_k, rep0.d_gP_k, rep0.d_mP_k, rep0.d_vP_k, st.cfg.wd);
    }
    run_adamw(rep0.d_g_in, rep0.d_gg_in, rep0.d_mg_in, rep0.d_vg_in, 0.0f);
    run_adamw(rep0.d_W_in, rep0.d_gW_in, rep0.d_mW_in, rep0.d_vW_in, st.cfg.wd);
    run_adamw(rep0.d_b_in, rep0.d_gb_in, rep0.d_mb_in, rep0.d_vb_in, 0.0f);
    for (int l = 0; l < L; ++l) {
        auto& blk = rep0.layers[static_cast<size_t>(l)];
        run_adamw(blk.g_norm, blk.gg_norm, blk.mg_norm, blk.vg_norm, 0.0f);
        run_adamw(blk.W_gate, blk.gW_gate, blk.mW_gate, blk.vW_gate, st.cfg.wd);
        run_adamw(blk.W_up,   blk.gW_up,   blk.mW_up,   blk.vW_up,   st.cfg.wd);
        run_adamw(blk.W_down, blk.gW_down, blk.mW_down, blk.vW_down, st.cfg.wd);
    }
    run_adamw(rep0.d_g_final, rep0.d_gg_final, rep0.d_mg_final, rep0.d_vg_final, 0.0f);
    run_adamw(rep0.d_W_head,  rep0.d_gW_head,  rep0.d_mW_head,  rep0.d_vW_head,  st.cfg.wd);
    run_adamw(rep0.d_b_head,  rep0.d_gb_head,  rep0.d_mb_head,  rep0.d_vb_head,  0.0f);

    // 4. Broadcast updated weights from GPU 0 to peer GPUs
    if (st.ngpus > 1) {
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            if (st.cfg.train_embed) st.broadcast_param_to_peer(rep0.d_embed, repg.d_embed, g);
            if (st.cfg.delta_dim > 0) st.broadcast_param_to_peer(rep0.d_P_k, repg.d_P_k, g);
            st.broadcast_param_to_peer(rep0.d_g_in, repg.d_g_in, g);
            st.broadcast_param_to_peer(rep0.d_W_in, repg.d_W_in, g);
            st.broadcast_param_to_peer(rep0.d_b_in, repg.d_b_in, g);
            for (int l = 0; l < L; ++l) {
                auto& b0 = rep0.layers[static_cast<size_t>(l)];
                auto& bg = repg.layers[static_cast<size_t>(l)];
                st.broadcast_param_to_peer(b0.g_norm, bg.g_norm, g);
                st.broadcast_param_to_peer(b0.W_gate, bg.W_gate, g);
                st.broadcast_param_to_peer(b0.W_up,   bg.W_up,   g);
                st.broadcast_param_to_peer(b0.W_down, bg.W_down, g);
            }
            st.broadcast_param_to_peer(rep0.d_g_final, repg.d_g_final, g);
            st.broadcast_param_to_peer(rep0.d_W_head,  repg.d_W_head,  g);
            st.broadcast_param_to_peer(rep0.d_b_head,  repg.d_b_head,  g);
        }
        // Ensure P2P broadcasts finish before peers begin next step
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
    }
}

float LaercV2GpuTrainer::eval_streaming_loss(
    int val_start, int val_end, int num_streams, int prime_steps, int eval_steps)
{
    auto& st = *impl_;
    auto& rep0 = *st.reps[0];
    CUDA_CHECK(cudaSetDevice(0));

    int span = (val_end - 1) - val_start;
    if (span <= 2) return 0.0f;

    int total_streams = std::max(1, std::min(num_streams, span / 8));
    int per_stream    = span / total_streams;
    int actual_prime  = std::min(prime_steps, std::max(0, per_stream - 2));
    int actual_eval   = std::min(eval_steps, std::max(1, per_stream - actual_prime));

    size_t smem = st.reservoir_smem_bytes();
    double weighted_loss = 0.0;
    int done_streams = 0;

    while (done_streams < total_streams) {
        int chunk = std::min(rep0.B, total_streams - done_streams);
        std::vector<int> h_cursors(static_cast<size_t>(chunk));
        for (int i = 0; i < chunk; ++i) {
            h_cursors[static_cast<size_t>(i)] = val_start + (done_streams + i) * per_stream;
        }
        rep0.d_ev_cursors.upload_async(h_cursors.data(), h_cursors.size(), rep0.stream);

        std::vector<int32_t> h_neg1(static_cast<size_t>(chunk) * st.cfg.local_k, -1);
        if (!h_neg1.empty()) {
            rep0.d_ev_local_toks.upload_async(h_neg1.data(), h_neg1.size(), rep0.stream);
        }
        rep0.d_ev_local_emb.zero_async(rep0.stream);
        rep0.d_ev_scales.zero_async(rep0.stream);
        rep0.d_ev_prev_ctx.zero_async(rep0.stream);
        rep0.d_ev_delta_S.zero_async(rep0.stream);

        for (int p = 0; p < actual_prime; ++p) {
            v2_reservoir_step_kernel<<<chunk, 256, smem, rep0.stream>>>(
                rep0.d_ids.ptr, rep0.d_embed.ptr, rep0.d_P_k.ptr, rep0.d_P_v.ptr, rep0.d_alphas.ptr,
                st.cfg.d_embed, st.cfg.local_k, st.cfg.num_scales, st.cfg.delta_dim, st.D_res,
                st.cfg.delta_gamma, st.cfg.delta_eta,
                val_start, val_end - 1, chunk,
                rep0.d_ev_cursors.ptr, rep0.d_ev_local_toks.ptr, rep0.d_ev_local_emb.ptr,
                rep0.d_ev_scales.ptr, rep0.d_ev_prev_ctx.ptr, rep0.d_ev_delta_S.ptr,
                nullptr, nullptr, nullptr, nullptr);
            CUDA_CHECK(cudaGetLastError());
        }

        rep0.d_eval_loss.zero_async(rep0.stream);
        float eval_scale = 1.0f / static_cast<float>(chunk);
        for (int e = 0; e < actual_eval; ++e) {
            v2_reservoir_step_kernel<<<chunk, 256, smem, rep0.stream>>>(
                rep0.d_ids.ptr, rep0.d_embed.ptr, rep0.d_P_k.ptr, rep0.d_P_v.ptr, rep0.d_alphas.ptr,
                st.cfg.d_embed, st.cfg.local_k, st.cfg.num_scales, st.cfg.delta_dim, st.D_res,
                st.cfg.delta_gamma, st.cfg.delta_eta,
                val_start, val_end - 1, chunk,
                rep0.d_ev_cursors.ptr, rep0.d_ev_local_toks.ptr, rep0.d_ev_local_emb.ptr,
                rep0.d_ev_scales.ptr, rep0.d_ev_prev_ctx.ptr, rep0.d_ev_delta_S.ptr,
                rep0.d_r_feat.ptr, rep0.d_targets.ptr, nullptr, nullptr);
            CUDA_CHECK(cudaGetLastError());

            st.forward_from_features_and_ce(rep0, chunk, eval_scale, rep0.d_eval_loss.ptr);
        }

        float chunk_sum = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&chunk_sum, rep0.d_eval_loss.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, rep0.stream));
        CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
        weighted_loss += static_cast<double>(chunk_sum) * static_cast<double>(chunk);
        done_streams += chunk;
    }

    return static_cast<float>(weighted_loss / static_cast<double>(total_streams * actual_eval));
}

float LaercV2GpuTrainer::fetch_and_reset_loss(int steps_accumulated) {
    auto& st = *impl_;
    double loss_sum = 0.0;
    for (int g = 0; g < st.ngpus; ++g) {
        auto& rep = *st.reps[static_cast<size_t>(g)];
        CUDA_CHECK(cudaSetDevice(rep.device_id));
        float local_sum = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&local_sum, rep.d_loss_accum.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, rep.stream));
        rep.d_loss_accum.zero_async(rep.stream);
        CUDA_CHECK(cudaStreamSynchronize(rep.stream));
        loss_sum += static_cast<double>(local_sum);
    }
    CUDA_CHECK(cudaSetDevice(0));
    return (steps_accumulated > 0) ? static_cast<float>(loss_sum / static_cast<double>(steps_accumulated)) : 0.0f;
}

void LaercV2GpuTrainer::download_weights(LAERCv2Model& model) const {
    const auto& st = *impl_;
    const auto& rep0 = *st.reps[0];
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
    if (st.cfg.train_embed) {
        rep0.d_embed.download(model.embed.data(), model.embed.size());
    }
    if (st.cfg.delta_dim > 0) {
        rep0.d_P_k.download(model.P_k.data(), model.P_k.size());
    }
    rep0.d_g_in.download(model.g_in.data(), model.g_in.size());
    rep0.d_W_in.download(model.W_in.data(), model.W_in.size());
    rep0.d_b_in.download(model.b_in.data(), model.b_in.size());
    for (int l = 0; l < st.cfg.num_layers; ++l) {
        const auto& g_blk = rep0.layers[static_cast<size_t>(l)];
        auto& h_blk = model.layers[static_cast<size_t>(l)];
        g_blk.g_norm.download(h_blk.g_norm.data(), h_blk.g_norm.size());
        g_blk.W_gate.download(h_blk.W_gate.data(), h_blk.W_gate.size());
        g_blk.W_up.download(h_blk.W_up.data(), h_blk.W_up.size());
        g_blk.W_down.download(h_blk.W_down.data(), h_blk.W_down.size());
    }
    rep0.d_g_final.download(model.g_final.data(), model.g_final.size());
    rep0.d_W_head.download(model.W_head.data(), model.W_head.size());
    rep0.d_b_head.download(model.b_head.data(), model.b_head.size());
    model.t_adam = st.step;
}

// -------------------- LAERC v3 (GDN1) Multi-GPU BPTT Trainer --------------------

struct GpuGdnLayer {
    // Parameters
    DeviceBuffer<float> g_norm1, W_qkv, conv_w, conv_b, W_ab, b_ab, g_onorm, W_g, W_o;
    DeviceBuffer<float> g_norm2, W_gate, W_up, W_down;

    // Gradients
    DeviceBuffer<float> gg_norm1, gW_qkv, gconv_w, gconv_b, gW_ab, gb_ab, gg_onorm, gW_g, gW_o;
    DeviceBuffer<float> gg_norm2, gW_gate, gW_up, gW_down;

    // AdamW moments (allocated on master GPU 0 only)
    DeviceBuffer<float> mg_norm1, vg_norm1, mW_qkv, vW_qkv, mconv_w, vconv_w, mconv_b, vconv_b;
    DeviceBuffer<float> mW_ab, vW_ab, mb_ab, vb_ab, mg_onorm, vg_onorm, mW_g, vW_g, mW_o, vW_o;
    DeviceBuffer<float> mg_norm2, vg_norm2, mW_gate, vW_gate, mW_up, vW_up, mW_down, vW_down;

    // Persistent streaming state for training streams
    DeviceBuffer<float> conv_buf; // [B * 3*D * (K-1)]
    DeviceBuffer<float> S_cur;    // [B * H * dh * dh]

    // Saved forward activations for BPTT
    DeviceBuffer<float> x_in;          // [BT * D]
    DeviceBuffer<float> u1;            // [BT * D]
    DeviceBuffer<float> inv_rms1;      // [BT]
    DeviceBuffer<float> conv_buf_init; // [B * 3*D * (K-1)]
    DeviceBuffer<float> qkv_raw;       // [BT * 3*D]
    DeviceBuffer<float> conv_out;      // [BT * 3*D]
    DeviceBuffer<float> qkv_act;       // [BT * 3*D]
    DeviceBuffer<float> q_unit;        // [BT * D]
    DeviceBuffer<float> k_unit;        // [BT * D]
    DeviceBuffer<float> q_norm;        // [BT * H]
    DeviceBuffer<float> k_norm;        // [BT * H]
    DeviceBuffer<float> alpha;         // [BT * H]
    DeviceBuffer<float> beta;          // [BT * H]
    DeviceBuffer<float> S_ckpt;        // [B * H * n_chunks * dh * dh]
    DeviceBuffer<float> o_raw;         // [BT * D]
    DeviceBuffer<float> inv_rms_o;     // [BT * H]
    DeviceBuffer<float> o_norm;        // [BT * D]
    DeviceBuffer<float> z_pre;         // [BT * D]
    DeviceBuffer<float> o_gated;       // [BT * D]
    DeviceBuffer<float> x_mid;         // [BT * D]
    DeviceBuffer<float> u2;            // [BT * D]
    DeviceBuffer<float> inv_rms2;      // [BT]
    DeviceBuffer<float> gate;          // [BT * F]
    DeviceBuffer<float> up;            // [BT * F]
    DeviceBuffer<float> mid;           // [BT * F]
};

struct GpuGdnReplica {
    int device_id = 0;
    int B         = 0;
    int T         = 0;
    int n_chunks  = 0;
    cudaStream_t   stream = nullptr;
    cublasHandle_t cublas = nullptr;

    // Training stream cursors & gathered batch (the corpus itself stays in host memory)
    std::vector<int>       cursors;    // read position of every stream of this replica
    PinnedBuffer<int32_t>  h_seq_in;   // host staging for all micro steps of one step
    PinnedBuffer<int32_t>  h_seq_tgt;
    PinnedBuffer<uint8_t>  h_seq_rst;
    PinnedBuffer<uint8_t>  h_seq_msk;
    PinnedBuffer<float>    h_active;   // loss target count of every staged micro step
    DeviceBuffer<int32_t> d_seq_in;
    DeviceBuffer<int32_t> d_seq_tgt;
    DeviceBuffer<uint8_t> d_seq_rst;
    DeviceBuffer<uint8_t> d_seq_msk;
    DeviceBuffer<float>   d_active_count;

    // Top/bottom model params & grads
    DeviceBuffer<float> d_embed, d_g_final, d_W_head;
    DeviceBuffer<float> d_g_embed, d_gg_final, d_gW_head;
    DeviceBuffer<float> d_m_embed, d_v_embed, d_mg_final, d_vg_final, d_mW_head, d_vW_head;

    std::vector<GpuGdnLayer> layers;

    // Shared forward/backward scratch
    DeviceBuffer<float> d_x_final, d_inv_rms_final, d_y_norm, d_logits, d_dlogits;
    DeviceBuffer<float> d_ab_pre, d_dab_pre;
    DeviceBuffer<float> d_dx, d_dy, d_du, d_dx_branch;
    DeviceBuffer<float> d_dmid, d_dgate, d_dup;
    DeviceBuffer<float> d_dog, d_don, d_dzp, d_dor;
    DeviceBuffer<float> d_dq_unit, d_dk_unit, d_dv, d_dalpha, d_dbeta;
    DeviceBuffer<float> d_dconv_out, d_dqkv_raw;
    DeviceBuffer<float> d_S_chunk_hist;   // [B * H * GDN_CKPT_STEP * dh * dh]
    DeviceBuffer<float> d_err_chunk_hist; // [B * H * GDN_CKPT_STEP * dh]
    DeviceBuffer<float> d_S_work;         // [B * H * dh * dh] (fallback if dh > 64)
    DeviceBuffer<float> d_dS_cur;         // [B * H * dh * dh]

    DeviceBuffer<float> d_loss_accum;
    DeviceBuffer<float> d_grad_sq;
    DeviceBuffer<float> d_peer_buf;
    DeviceBuffer<__half> d_half_a;
    DeviceBuffer<__half> d_half_b;

    // Eval buffers (GPU 0 only)
    DeviceBuffer<float> d_ev_conv_buf;
    DeviceBuffer<float> d_ev_S;
    DeviceBuffer<float> d_eval_loss;

    ~GpuGdnReplica() {
        cudaSetDevice(device_id);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct GdnGpuTrainer::Impl {
    GDNConfig cfg;
    int ngpus       = 1;
    int total_batch = 0;
    int seq_len     = 0;
    int grad_accum  = 1;
    int start_limit = 0;
    int end_limit   = 0;
    int64_t step    = 0;
    std::unique_ptr<BatchAssembler> assembler;
    bool use_fp16_tc     = false;

    std::vector<std::unique_ptr<GpuGdnReplica>> reps;
    std::vector<bool> can_p2p;
    float* host_staging = nullptr;
    size_t host_staging_cap = 0;

    ~Impl() {
        if (host_staging) {
            cudaFreeHost(host_staging);
            host_staging = nullptr;
            host_staging_cap = 0;
        }
    }

    void ensure_host_staging(size_t count) {
        if (host_staging_cap >= count) return;
        if (host_staging) {
            cudaFreeHost(host_staging);
            host_staging = nullptr;
            host_staging_cap = 0;
        }
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_staging),
                                 count * sizeof(float), cudaHostAllocDefault));
        host_staging_cap = count;
    }

    void gemm(
        GpuGdnReplica& rep,
        cublasOperation_t transA, cublasOperation_t transB,
        int m, int n, int k,
        const float* A_ptr, int lda, float scaleA,
        const float* B_ptr, int ldb, float scaleB,
        float* C_ptr, int ldc, float beta_c) const
    {
        if (use_fp16_tc && (m % 8 == 0) && (n % 8 == 0) && (k % 8 == 0)) {
            size_t a_elems = static_cast<size_t>(lda) * ((transA == CUBLAS_OP_N) ? k : m);
            size_t b_elems = static_cast<size_t>(ldb) * ((transB == CUBLAS_OP_N) ? n : k);
            if (a_elems <= rep.d_half_a.count && b_elems <= rep.d_half_b.count) {
                fp32_to_fp16_scale_kernel<<<grid_1d(a_elems, 256), 256, 0, rep.stream>>>(
                    A_ptr, rep.d_half_a.ptr, a_elems, scaleA);
                fp32_to_fp16_scale_kernel<<<grid_1d(b_elems, 256), 256, 0, rep.stream>>>(
                    B_ptr, rep.d_half_b.ptr, b_elems, scaleB);
                CUDA_CHECK(cudaGetLastError());
                float alpha_eff = 1.0f / (scaleA * scaleB);
                CUBLAS_CHECK(cublasGemmEx(
                    rep.cublas, transA, transB,
                    m, n, k,
                    &alpha_eff,
                    rep.d_half_a.ptr, CUDA_R_16F, lda,
                    rep.d_half_b.ptr, CUDA_R_16F, ldb,
                    &beta_c,
                    C_ptr, CUDA_R_32F, ldc,
#if defined(CUBLAS_VER_MAJOR) && CUBLAS_VER_MAJOR >= 11
                    CUBLAS_COMPUTE_32F,
#else
                    CUDA_R_32F,
#endif
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                return;
            }
        }
        const float alpha_1 = 1.0f;
        CUBLAS_CHECK(cublasSgemm(
            rep.cublas, transA, transB,
            m, n, k,
            &alpha_1, A_ptr, lda,
            B_ptr, ldb,
            &beta_c, C_ptr, ldc));
    }

    size_t fwd_smem_bytes() const {
        int dh = cfg.head_dim();
        bool use_smem = (dh <= 64);
        size_t floats = static_cast<size_t>(3 * dh) + (use_smem ? static_cast<size_t>(dh * dh) : 0);
        return floats * sizeof(float);
    }

    size_t bwd_smem_bytes() const {
        int dh = cfg.head_dim();
        bool use_smem = (dh <= 64);
        size_t floats = static_cast<size_t>(5 * dh + 2 * 64)
                      + (use_smem ? static_cast<size_t>(2 * dh * dh) : 0);
        return floats * sizeof(float);
    }

    void reduce_grad_from_peer(DeviceBuffer<float>& dst0, const DeviceBuffer<float>& src_g, int g) {
        if (dst0.count == 0) return;
        auto& rep0 = *reps[0];
        auto& repg = *reps[static_cast<size_t>(g)];
        CUDA_CHECK(cudaSetDevice(0));
        if (can_p2p[static_cast<size_t>(g)]) {
            CUDA_CHECK(cudaMemcpyPeerAsync(
                rep0.d_peer_buf.ptr, 0, src_g.ptr, repg.device_id,
                dst0.count * sizeof(float), rep0.stream));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
            ensure_host_staging(dst0.count);
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaMemcpy(host_staging, src_g.ptr, dst0.count * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(rep0.d_peer_buf.ptr, host_staging,
                                       dst0.count * sizeof(float), cudaMemcpyHostToDevice, rep0.stream));
        }
        add_vec_kernel<<<grid_1d(dst0.count, 256), 256, 0, rep0.stream>>>(
            dst0.ptr, rep0.d_peer_buf.ptr, dst0.count);
        CUDA_CHECK(cudaGetLastError());
    }

    void broadcast_param_to_peer(const DeviceBuffer<float>& src0, DeviceBuffer<float>& dst_g, int g) {
        if (src0.count == 0) return;
        auto& rep0 = *reps[0];
        auto& repg = *reps[static_cast<size_t>(g)];
        if (can_p2p[static_cast<size_t>(g)]) {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyPeerAsync(
                dst_g.ptr, repg.device_id, src0.ptr, 0,
                src0.count * sizeof(float), rep0.stream));
        } else {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
            ensure_host_staging(src0.count);
            CUDA_CHECK(cudaMemcpy(host_staging, src0.ptr, src0.count * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaMemcpy(dst_g.ptr, host_staging, src0.count * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(0));
        }
    }

    // Assembles `streams` windows into the pinned buffers; returns the number of loss targets.
    int stage_batch(GpuGdnReplica& rep, std::vector<int>& positions, int start, int end,
                    int streams, int length, size_t offset) const
    {
        int active = 0;
        for (int b = 0; b < streams; ++b) {
            const size_t at = offset + static_cast<size_t>(b) * static_cast<size_t>(length);
            active += assembler->fill(start, end, positions[static_cast<size_t>(b)], length,
                                      rep.h_seq_in.ptr + at, rep.h_seq_tgt.ptr + at,
                                      rep.h_seq_rst.ptr + at, rep.h_seq_msk.ptr + at);
        }
        return active;
    }

    static void upload_batch(GpuGdnReplica& rep, int micro, size_t offset, size_t tokens, int active) {
        rep.d_seq_in.upload_async(rep.h_seq_in.ptr + offset, tokens, rep.stream);
        rep.d_seq_tgt.upload_async(rep.h_seq_tgt.ptr + offset, tokens, rep.stream);
        rep.d_seq_rst.upload_async(rep.h_seq_rst.ptr + offset, tokens, rep.stream);
        rep.d_seq_msk.upload_async(rep.h_seq_msk.ptr + offset, tokens, rep.stream);
        rep.h_active.ptr[micro] = static_cast<float>(active);
        rep.d_active_count.upload_async(rep.h_active.ptr + micro, 1, rep.stream);
    }

    // Every replica is enqueued from its own host thread. One replica's micro-steps issue more
    // launches than the driver queue holds, so a single thread would block on GPU 0 and start
    // the next GPU only when the previous one is nearly done.
    void enqueue_all_replicas() {
        std::vector<std::future<void>> peers;
        peers.reserve(static_cast<size_t>(ngpus - 1));
        for (int g = 1; g < ngpus; ++g) {
            GpuGdnReplica& peer = *reps[static_cast<size_t>(g)];
            peers.push_back(std::async(std::launch::async, [this, &peer] { enqueue_replica_microsteps(peer); }));
        }
        enqueue_replica_microsteps(*reps[0]);
        for (auto& peer : peers) peer.get();  // rethrows a failure of the peer's thread
    }

    void enqueue_replica_microsteps(GpuGdnReplica& rep) {
        CUDA_CHECK(cudaSetDevice(rep.device_id));

        int B   = rep.B;
        int T   = rep.T;
        int BT  = B * T;
        int V   = cfg.vocab_size;
        int D   = cfg.d_model;
        int H   = cfg.num_heads;
        int dh  = cfg.head_dim();
        int L   = cfg.num_layers;
        int F   = cfg.d_ff;
        int K   = cfg.conv_kernel;
        int C3  = 3 * D;
        bool use_smem = (dh <= 64);
        size_t smem_fwd = fwd_smem_bytes();
        size_t smem_bwd = bwd_smem_bytes();

        const float alpha_1 = 1.0f;
        const float beta_0  = 0.0f;
        const float beta_1  = 1.0f;
        const float g_scale_logits = 4096.0f;
        const float g_scale        = 1024.0f;
        const int rms_bwd_blocks  = std::min(BT, 128);
        const dim3 hrms_bwd_grid(static_cast<unsigned int>(H), static_cast<unsigned int>(std::min(BT, 32)));
        float weight_factor = static_cast<float>(B) / static_cast<float>(static_cast<int64_t>(total_batch) * grad_accum);

        // Zero atomicAdd gradient accumulators once per optimizer step
        if (!cfg.tie_weights) rep.d_g_embed.zero_async(rep.stream);
        rep.d_gg_final.zero_async(rep.stream);
        for (int l = 0; l < L; ++l) {
            auto& blk = rep.layers[static_cast<size_t>(l)];
            blk.gg_norm1.zero_async(rep.stream);
            blk.gconv_w.zero_async(rep.stream);
            blk.gconv_b.zero_async(rep.stream);
            blk.gb_ab.zero_async(rep.stream);
            blk.gg_onorm.zero_async(rep.stream);
            blk.gg_norm2.zero_async(rep.stream);
        }

        // The previous step has finished reading the staging buffers once the stream is idle.
        CUDA_CHECK(cudaStreamSynchronize(rep.stream));
        std::vector<int> active_per_micro(static_cast<size_t>(grad_accum));
        for (int acc = 0; acc < grad_accum; ++acc) {
            active_per_micro[static_cast<size_t>(acc)] = stage_batch(
                rep, rep.cursors, start_limit, end_limit, B, T, static_cast<size_t>(acc) * static_cast<size_t>(BT));
        }

        for (int acc = 0; acc < grad_accum; ++acc) {
            const float beta_acc = (acc == 0) ? 0.0f : 1.0f;

            // 1. Gather next (B, T) token chunks and active mask count
            upload_batch(rep, acc, static_cast<size_t>(acc) * static_cast<size_t>(BT),
                         static_cast<size_t>(BT), active_per_micro[static_cast<size_t>(acc)]);

            // 2. Embed forward -> layer 0 x_in
            gdn_embed_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                rep.d_seq_in.ptr, rep.d_embed.ptr, rep.layers[0].x_in.ptr, BT, D, V);
            CUDA_CHECK(cudaGetLastError());

            // 3. Forward through all L Gated DeltaNet + SwiGLU layers
            for (int l = 0; l < L; ++l) {
                auto& blk = rep.layers[static_cast<size_t>(l)];
                float* next_x = (l + 1 < L) ? rep.layers[static_cast<size_t>(l + 1)].x_in.ptr : rep.d_x_final.ptr;

                rmsnorm_forward_kernel<<<BT, 256, 0, rep.stream>>>(
                    blk.x_in.ptr, blk.g_norm1.ptr, blk.u1.ptr, blk.inv_rms1.ptr,
                    D, BT, cfg.norm_eps);
                CUDA_CHECK(cudaGetLastError());

                // qkv_raw = u1 @ W_qkv^T
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, C3, BT, D,
                     blk.W_qkv.ptr, D, 1.0f, blk.u1.ptr, D, 1.0f, blk.qkv_raw.ptr, C3, beta_0);

                // Causal Conv1d + SiLU
                gdn_causal_conv_silu_fwd_kernel<<<grid_1d(static_cast<size_t>(B) * C3, 256), 256, 0, rep.stream>>>(
                    blk.qkv_raw.ptr, blk.conv_w.ptr, blk.conv_b.ptr, rep.d_seq_rst.ptr,
                    blk.conv_buf.ptr, blk.conv_buf_init.ptr, blk.conv_out.ptr, blk.qkv_act.ptr,
                    B, T, C3, K);
                CUDA_CHECK(cudaGetLastError());

                // ab_pre = u1 @ W_ab^T + b_ab -> sigmoid -> alpha, beta
                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    2 * H, BT, D,
                    &alpha_1, blk.W_ab.ptr, D,
                    blk.u1.ptr, D,
                    &beta_0, rep.d_ab_pre.ptr, 2 * H));
                bias_add_kernel<<<grid_1d(static_cast<size_t>(BT) * 2 * H, 256), 256, 0, rep.stream>>>(
                    rep.d_ab_pre.ptr, blk.b_ab.ptr, 2 * H, BT * 2 * H);
                CUDA_CHECK(cudaGetLastError());
                gdn_ab_sigmoid_fwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep.stream>>>(
                    rep.d_ab_pre.ptr, blk.alpha.ptr, blk.beta.ptr, BT, H);
                CUDA_CHECK(cudaGetLastError());

                // L2-norm Q and K per head
                gdn_l2_norm_qk_fwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep.stream>>>(
                    blk.qkv_act.ptr, blk.q_unit.ptr, blk.k_unit.ptr, blk.q_norm.ptr, blk.k_norm.ptr,
                    BT, H, dh);
                CUDA_CHECK(cudaGetLastError());

                // Gated DeltaNet recurrence (with chunk checkpoints)
                if (dh == 64) {
                    gdn_recurrence_fwd_dh64_kernel<<<B * H, 64, 0, rep.stream>>>(
                        blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                        blk.alpha.ptr, blk.beta.ptr, rep.d_seq_rst.ptr,
                        blk.S_cur.ptr, blk.S_ckpt.ptr, blk.o_raw.ptr,
                        B, T, H, GDN_CKPT_STEP, rep.n_chunks);
                } else {
                    gdn_recurrence_fwd_kernel<<<B * H, 64, smem_fwd, rep.stream>>>(
                        blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                        blk.alpha.ptr, blk.beta.ptr, rep.d_seq_rst.ptr,
                        blk.S_cur.ptr, blk.S_ckpt.ptr, blk.o_raw.ptr,
                        B, T, H, dh, GDN_CKPT_STEP, rep.n_chunks, use_smem);
                }
                CUDA_CHECK(cudaGetLastError());

                // Per-head RMSNorm on o_raw
                gdn_head_rmsnorm_fwd_kernel<<<BT * H, 64, 0, rep.stream>>>(
                    blk.o_raw.ptr, blk.g_onorm.ptr, blk.o_norm.ptr, blk.inv_rms_o.ptr,
                    BT, H, dh, cfg.norm_eps);
                CUDA_CHECK(cudaGetLastError());

                // z_pre = u1 @ W_g^T, o_gated = SiLU(z_pre) * o_norm
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, D, BT, D,
                     blk.W_g.ptr, D, 1.0f, blk.u1.ptr, D, 1.0f, blk.z_pre.ptr, D, beta_0);
                swiglu_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    blk.z_pre.ptr, blk.o_norm.ptr, blk.o_gated.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());

                // x_mid = x_in + o_gated @ W_o^T
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, D, BT, D,
                     blk.W_o.ptr, D, 1.0f, blk.o_gated.ptr, D, 1.0f, blk.x_mid.ptr, D, beta_0);
                residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    blk.x_mid.ptr, blk.x_in.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());

                // SwiGLU FFN
                rmsnorm_forward_kernel<<<BT, 256, 0, rep.stream>>>(
                    blk.x_mid.ptr, blk.g_norm2.ptr, blk.u2.ptr, blk.inv_rms2.ptr,
                    D, BT, cfg.norm_eps);
                CUDA_CHECK(cudaGetLastError());
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, F, BT, D,
                     blk.W_gate.ptr, D, 1.0f, blk.u2.ptr, D, 1.0f, blk.gate.ptr, F, beta_0);
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, F, BT, D,
                     blk.W_up.ptr, D, 1.0f, blk.u2.ptr, D, 1.0f, blk.up.ptr, F, beta_0);
                swiglu_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * F, 256), 256, 0, rep.stream>>>(
                    blk.gate.ptr, blk.up.ptr, blk.mid.ptr, BT * F);
                CUDA_CHECK(cudaGetLastError());
                gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, D, BT, F,
                     blk.W_down.ptr, F, 1.0f, blk.mid.ptr, F, 1.0f, next_x, D, beta_0);
                residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    next_x, blk.x_mid.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());
            }

            // 4. Final RMSNorm + Logits + Masked Softmax CE Backward
            rmsnorm_forward_kernel<<<BT, 256, 0, rep.stream>>>(
                rep.d_x_final.ptr, rep.d_g_final.ptr, rep.d_y_norm.ptr, rep.d_inv_rms_final.ptr,
                D, BT, cfg.norm_eps);
            CUDA_CHECK(cudaGetLastError());

            const float* head_w = cfg.tie_weights ? rep.d_embed.ptr : rep.d_W_head.ptr;
            float* g_head_w     = cfg.tie_weights ? rep.d_g_embed.ptr : rep.d_gW_head.ptr;

            gemm(rep, CUBLAS_OP_T, CUBLAS_OP_N, V, BT, D,
                 head_w, D, 1.0f, rep.d_y_norm.ptr, D, 1.0f, rep.d_logits.ptr, V, beta_0);

            gdn_masked_softmax_ce_kernel<<<BT, 256, 0, rep.stream>>>(
                rep.d_logits.ptr, rep.d_seq_tgt.ptr, rep.d_seq_msk.ptr,
                rep.d_active_count.ptr, V, BT, weight_factor,
                rep.d_dlogits.ptr, rep.d_loss_accum.ptr);
            CUDA_CHECK(cudaGetLastError());

            // 5. Head & Final RMSNorm Backward
            gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, V, BT,
                 rep.d_y_norm.ptr, D, 1.0f, rep.d_dlogits.ptr, V, g_scale_logits, g_head_w, D, beta_acc);
            gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, V,
                 head_w, D, 1.0f, rep.d_dlogits.ptr, V, g_scale_logits, rep.d_dy.ptr, D, beta_0);
            rmsnorm_backward_fast_kernel<<<rms_bwd_blocks, 256, 0, rep.stream>>>(
                rep.d_x_final.ptr, rep.d_inv_rms_final.ptr, rep.d_g_final.ptr,
                rep.d_dy.ptr, rep.d_dx.ptr, rep.d_gg_final.ptr, D, BT);
            CUDA_CHECK(cudaGetLastError());

            // 6. Backward through all L layers
            for (int l = L - 1; l >= 0; --l) {
                auto& blk = rep.layers[static_cast<size_t>(l)];

                // 6a. SwiGLU FFN backward
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, F, D, BT,
                     blk.mid.ptr, F, 1.0f, rep.d_dx.ptr, D, g_scale, blk.gW_down.ptr, F, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, F, BT, D,
                     blk.W_down.ptr, F, 1.0f, rep.d_dx.ptr, D, g_scale, rep.d_dmid.ptr, F, beta_0);
                swiglu_backward_kernel<<<grid_1d(static_cast<size_t>(BT) * F, 256), 256, 0, rep.stream>>>(
                    blk.gate.ptr, blk.up.ptr, rep.d_dmid.ptr, rep.d_dgate.ptr, rep.d_dup.ptr, BT * F);
                CUDA_CHECK(cudaGetLastError());
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, F, BT,
                     blk.u2.ptr, D, 1.0f, rep.d_dgate.ptr, F, g_scale, blk.gW_gate.ptr, D, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, F, BT,
                     blk.u2.ptr, D, 1.0f, rep.d_dup.ptr, F, g_scale, blk.gW_up.ptr, D, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, F,
                     blk.W_gate.ptr, D, 1.0f, rep.d_dgate.ptr, F, g_scale, rep.d_du.ptr, D, beta_0);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, F,
                     blk.W_up.ptr, D, 1.0f, rep.d_dup.ptr, F, g_scale, rep.d_du.ptr, D, beta_1);
                rmsnorm_backward_fast_kernel<<<rms_bwd_blocks, 256, 0, rep.stream>>>(
                    blk.x_mid.ptr, blk.inv_rms2.ptr, blk.g_norm2.ptr,
                    rep.d_du.ptr, rep.d_dx_branch.ptr, blk.gg_norm2.ptr, D, BT);
                CUDA_CHECK(cudaGetLastError());
                residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    rep.d_dx.ptr, rep.d_dx_branch.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());

                // 6b. Output projection, SiLU gate, per-head RMSNorm backward
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, D, BT,
                     blk.o_gated.ptr, D, 1.0f, rep.d_dx.ptr, D, g_scale, blk.gW_o.ptr, D, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, D,
                     blk.W_o.ptr, D, 1.0f, rep.d_dx.ptr, D, g_scale, rep.d_dog.ptr, D, beta_0);
                swiglu_backward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    blk.z_pre.ptr, blk.o_norm.ptr, rep.d_dog.ptr, rep.d_dzp.ptr, rep.d_don.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());
                gdn_head_rmsnorm_bwd_fast_kernel<<<hrms_bwd_grid, 64, 0, rep.stream>>>(
                    blk.o_raw.ptr, blk.inv_rms_o.ptr, blk.g_onorm.ptr,
                    rep.d_don.ptr, rep.d_dor.ptr, blk.gg_onorm.ptr, BT, H, dh);
                CUDA_CHECK(cudaGetLastError());

                // 6c. Chunked BPTT Gated DeltaNet recurrence backward
                rep.d_dS_cur.zero_async(rep.stream);
                for (int c = rep.n_chunks - 1; c >= 0; --c) {
                    int t0 = c * GDN_CKPT_STEP;
                    int t1 = std::min(T, t0 + GDN_CKPT_STEP);
                    if (dh == 64) {
                        gdn_recurrence_bwd_chunk_dh64_kernel<<<B * H, 64, 0, rep.stream>>>(
                            blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                            blk.alpha.ptr, blk.beta.ptr, rep.d_seq_rst.ptr,
                            rep.d_dor.ptr, blk.S_ckpt.ptr,
                            rep.d_S_chunk_hist.ptr, rep.d_err_chunk_hist.ptr,
                            rep.d_dS_cur.ptr,
                            rep.d_dq_unit.ptr, rep.d_dk_unit.ptr, rep.d_dv.ptr,
                            rep.d_dalpha.ptr, rep.d_dbeta.ptr,
                            B, T, H, GDN_CKPT_STEP, rep.n_chunks, c, t0, t1);
                    } else {
                        gdn_recurrence_bwd_chunk_kernel<<<B * H, 64, smem_bwd, rep.stream>>>(
                            blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                            blk.alpha.ptr, blk.beta.ptr, rep.d_seq_rst.ptr,
                            rep.d_dor.ptr, blk.S_ckpt.ptr,
                            rep.d_S_chunk_hist.ptr, rep.d_err_chunk_hist.ptr,
                            rep.d_S_work.ptr, rep.d_dS_cur.ptr,
                            rep.d_dq_unit.ptr, rep.d_dk_unit.ptr, rep.d_dv.ptr,
                            rep.d_dalpha.ptr, rep.d_dbeta.ptr,
                            B, T, H, dh, GDN_CKPT_STEP, rep.n_chunks, c, t0, t1, use_smem);
                    }
                    CUDA_CHECK(cudaGetLastError());
                }

                // 6d. L2-norm + SiLU backward -> dconv_out
                gdn_l2_norm_qk_silu_bwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep.stream>>>(
                    blk.conv_out.ptr, blk.q_unit.ptr, blk.k_unit.ptr, blk.q_norm.ptr, blk.k_norm.ptr,
                    rep.d_dq_unit.ptr, rep.d_dk_unit.ptr, rep.d_dv.ptr,
                    rep.d_dconv_out.ptr, BT, H, dh);
                CUDA_CHECK(cudaGetLastError());

                // 6e. Causal Conv1d backward
                gdn_causal_conv_bwd_kernel<<<grid_1d(static_cast<size_t>(B) * C3, 256), 256, 0, rep.stream>>>(
                    rep.d_dconv_out.ptr, blk.qkv_raw.ptr, blk.conv_buf_init.ptr,
                    blk.conv_w.ptr, rep.d_seq_rst.ptr,
                    rep.d_dqkv_raw.ptr, blk.gconv_w.ptr, blk.gconv_b.ptr,
                    B, T, C3, K);
                CUDA_CHECK(cudaGetLastError());

                // 6f. W_qkv, W_g, W_ab, b_ab backward -> accumulate into d_du -> RMSNorm1 backward
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, C3, BT,
                     blk.u1.ptr, D, 1.0f, rep.d_dqkv_raw.ptr, C3, g_scale, blk.gW_qkv.ptr, D, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, C3,
                     blk.W_qkv.ptr, D, 1.0f, rep.d_dqkv_raw.ptr, C3, g_scale, rep.d_du.ptr, D, beta_0);

                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_T, D, D, BT,
                     blk.u1.ptr, D, 1.0f, rep.d_dzp.ptr, D, g_scale, blk.gW_g.ptr, D, beta_acc);
                gemm(rep, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, D,
                     blk.W_g.ptr, D, 1.0f, rep.d_dzp.ptr, D, g_scale, rep.d_du.ptr, D, beta_1);

                gdn_ab_sigmoid_bwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep.stream>>>(
                    blk.alpha.ptr, blk.beta.ptr, rep.d_dalpha.ptr, rep.d_dbeta.ptr,
                    rep.d_dab_pre.ptr, BT, H);
                CUDA_CHECK(cudaGetLastError());
                sum_rows_add_fast_kernel<<<2 * H, 256, 0, rep.stream>>>(
                    rep.d_dab_pre.ptr, BT, 2 * H, blk.gb_ab.ptr);
                CUDA_CHECK(cudaGetLastError());
                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                    D, 2 * H, BT,
                    &alpha_1, blk.u1.ptr, D,
                    rep.d_dab_pre.ptr, 2 * H,
                    &beta_acc, blk.gW_ab.ptr, D));
                CUBLAS_CHECK(cublasSgemm(
                    rep.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, BT, 2 * H,
                    &alpha_1, blk.W_ab.ptr, D,
                    rep.d_dab_pre.ptr, 2 * H,
                    &beta_1, rep.d_du.ptr, D));

                rmsnorm_backward_fast_kernel<<<rms_bwd_blocks, 256, 0, rep.stream>>>(
                    blk.x_in.ptr, blk.inv_rms1.ptr, blk.g_norm1.ptr,
                    rep.d_du.ptr, rep.d_dx_branch.ptr, blk.gg_norm1.ptr, D, BT);
                CUDA_CHECK(cudaGetLastError());
                residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                    rep.d_dx.ptr, rep.d_dx_branch.ptr, BT * D);
                CUDA_CHECK(cudaGetLastError());
            }

            // 7. Embed backward (scatter d_dx into d_g_embed)
            gdn_embed_backward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep.stream>>>(
                rep.d_seq_in.ptr, rep.d_dx.ptr, rep.d_g_embed.ptr, BT, D, V);
            CUDA_CHECK(cudaGetLastError());
        }
    }
};

GdnGpuTrainer::GdnGpuTrainer(
    const GDNModel& model,
    const std::vector<int32_t>& ids,
    const std::vector<uint8_t>* reset_flags,
    const std::vector<uint8_t>* loss_mask,
    int train_start, int train_end,
    int batch_size, int seq_len, uint64_t seed,
    int requested_gpus,
    int grad_accum)
    : impl_(new Impl())
{
    auto& st = *impl_;
    if (batch_size <= 0 || seq_len <= 0) {
        throw std::runtime_error("invalid batch_size or seq_len for GdnGpuTrainer");
    }
    int avail = device_count();
    if (avail <= 0) throw std::runtime_error("no CUDA devices found");
    st.ngpus = (requested_gpus > 0) ? std::min(requested_gpus, avail) : avail;
    if (batch_size < st.ngpus) st.ngpus = std::max(1, batch_size);

    st.cfg             = model.cfg;
    st.total_batch     = batch_size;
    st.seq_len         = seq_len;
    st.grad_accum      = std::max(1, grad_accum);
    st.start_limit     = train_start;
    st.end_limit       = train_end;
    st.step            = model.t_adam;
    st.assembler = std::make_unique<BatchAssembler>(ids, reset_flags, loss_mask);
    {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        st.use_fp16_tc = (prop.major >= 7);
    }

    int V  = st.cfg.vocab_size;
    int D  = st.cfg.d_model;
    int H  = st.cfg.num_heads;
    int dh = st.cfg.head_dim();
    int L  = st.cfg.num_layers;
    int F  = st.cfg.d_ff;
    int K  = st.cfg.conv_kernel;
    int km1 = std::max(0, K - 1);
    int C3 = 3 * D;

    const std::vector<int> all_cursors = stream_positions(
        st.start_limit, st.end_limit, batch_size, seed,
        static_cast<int64_t>(model.t_adam) * st.grad_accum * seq_len);

    st.reps.resize(static_cast<size_t>(st.ngpus));
    st.can_p2p.assign(static_cast<size_t>(st.ngpus), false);

    int base_b = batch_size / st.ngpus;
    int rem_b  = batch_size % st.ngpus;
    int cursor_offset = 0;

    for (int g = 0; g < st.ngpus; ++g) {
        CUDA_CHECK(cudaSetDevice(g));
        auto rep = std::make_unique<GpuGdnReplica>();
        rep->device_id = g;
        rep->B         = base_b + (g < rem_b ? 1 : 0);
        rep->T         = seq_len;
        rep->n_chunks  = (seq_len + GDN_CKPT_STEP - 1) / GDN_CKPT_STEP;
        int B  = rep->B;
        int BT = B * seq_len;

        CUDA_CHECK(cudaStreamCreate(&rep->stream));
        CUBLAS_CHECK(cublasCreate(&rep->cublas));
        CUBLAS_CHECK(cublasSetStream(rep->cublas, rep->stream));

        rep->cursors.assign(all_cursors.begin() + cursor_offset, all_cursors.begin() + cursor_offset + B);
        cursor_offset += B;
        const size_t staged = static_cast<size_t>(BT) * static_cast<size_t>(st.grad_accum);
        rep->h_seq_in.allocate(staged);
        rep->h_seq_tgt.allocate(staged);
        rep->h_seq_rst.allocate(staged);
        rep->h_seq_msk.allocate(staged);
        rep->h_active.allocate(static_cast<size_t>(st.grad_accum));
        rep->d_seq_in.allocate(static_cast<size_t>(BT));
        rep->d_seq_tgt.allocate(static_cast<size_t>(BT));
        rep->d_seq_rst.allocate(static_cast<size_t>(BT));
        rep->d_seq_msk.allocate(static_cast<size_t>(BT));
        rep->d_active_count.allocate(1);

        rep->d_embed.upload(model.embed.data(), model.embed.size());
        rep->d_g_final.upload(model.g_final.data(), model.g_final.size());
        if (!st.cfg.tie_weights) rep->d_W_head.upload(model.W_head.data(), model.W_head.size());

        rep->d_g_embed.allocate(model.embed.size());
        rep->d_gg_final.allocate(model.g_final.size());
        if (!st.cfg.tie_weights) rep->d_gW_head.allocate(model.W_head.size());

        if (g == 0) {
            auto alloc_mv = [&](DeviceBuffer<float>& m, DeviceBuffer<float>& v,
                                const std::vector<float>& hm, const std::vector<float>& hv,
                                size_t n) {
                m.allocate(n); v.allocate(n);
                if (hm.size() == n && hv.size() == n) {
                    m.upload(hm.data(), n); v.upload(hv.data(), n);
                } else {
                    m.zero_async(rep->stream); v.zero_async(rep->stream);
                }
            };
            alloc_mv(rep->d_m_embed, rep->d_v_embed, model.m_embed, model.v_embed, model.embed.size());
            alloc_mv(rep->d_mg_final, rep->d_vg_final, model.mg_final, model.vg_final, model.g_final.size());
            if (!st.cfg.tie_weights) {
                alloc_mv(rep->d_mW_head, rep->d_vW_head, model.mW_head, model.vW_head, model.W_head.size());
            }
        }

        rep->layers.resize(static_cast<size_t>(L));
        size_t conv_buf_sz = static_cast<size_t>(B) * C3 * km1;
        size_t s_cur_sz    = static_cast<size_t>(B) * H * dh * dh;
        size_t s_ckpt_sz   = static_cast<size_t>(B) * H * rep->n_chunks * dh * dh;

        for (int l = 0; l < L; ++l) {
            const auto& h_blk = model.layers[static_cast<size_t>(l)];
            auto& g_blk = rep->layers[static_cast<size_t>(l)];

            g_blk.g_norm1.upload(h_blk.g_norm1.data(), h_blk.g_norm1.size());
            g_blk.W_qkv.upload(h_blk.W_qkv.data(),     h_blk.W_qkv.size());
            g_blk.conv_w.upload(h_blk.conv_w.data(),   h_blk.conv_w.size());
            g_blk.conv_b.upload(h_blk.conv_b.data(),   h_blk.conv_b.size());
            g_blk.W_ab.upload(h_blk.W_ab.data(),       h_blk.W_ab.size());
            g_blk.b_ab.upload(h_blk.b_ab.data(),       h_blk.b_ab.size());
            g_blk.g_onorm.upload(h_blk.g_onorm.data(), h_blk.g_onorm.size());
            g_blk.W_g.upload(h_blk.W_g.data(),         h_blk.W_g.size());
            g_blk.W_o.upload(h_blk.W_o.data(),         h_blk.W_o.size());
            g_blk.g_norm2.upload(h_blk.g_norm2.data(), h_blk.g_norm2.size());
            g_blk.W_gate.upload(h_blk.W_gate.data(),   h_blk.W_gate.size());
            g_blk.W_up.upload(h_blk.W_up.data(),       h_blk.W_up.size());
            g_blk.W_down.upload(h_blk.W_down.data(),   h_blk.W_down.size());

            g_blk.gg_norm1.allocate(h_blk.g_norm1.size());
            g_blk.gW_qkv.allocate(h_blk.W_qkv.size());
            g_blk.gconv_w.allocate(h_blk.conv_w.size());
            g_blk.gconv_b.allocate(h_blk.conv_b.size());
            g_blk.gW_ab.allocate(h_blk.W_ab.size());
            g_blk.gb_ab.allocate(h_blk.b_ab.size());
            g_blk.gg_onorm.allocate(h_blk.g_onorm.size());
            g_blk.gW_g.allocate(h_blk.W_g.size());
            g_blk.gW_o.allocate(h_blk.W_o.size());
            g_blk.gg_norm2.allocate(h_blk.g_norm2.size());
            g_blk.gW_gate.allocate(h_blk.W_gate.size());
            g_blk.gW_up.allocate(h_blk.W_up.size());
            g_blk.gW_down.allocate(h_blk.W_down.size());

            if (g == 0) {
                auto alloc_mv = [&](DeviceBuffer<float>& m, DeviceBuffer<float>& v,
                                    const std::vector<float>& hm, const std::vector<float>& hv,
                                    size_t n) {
                    m.allocate(n); v.allocate(n);
                    if (hm.size() == n && hv.size() == n) {
                        m.upload(hm.data(), n); v.upload(hv.data(), n);
                    } else {
                        m.zero_async(rep->stream); v.zero_async(rep->stream);
                    }
                };
                alloc_mv(g_blk.mg_norm1, g_blk.vg_norm1, h_blk.mg_norm1, h_blk.vg_norm1, h_blk.g_norm1.size());
                alloc_mv(g_blk.mW_qkv,   g_blk.vW_qkv,   h_blk.mW_qkv,   h_blk.vW_qkv,   h_blk.W_qkv.size());
                alloc_mv(g_blk.mconv_w,  g_blk.vconv_w,  h_blk.mconv_w,  h_blk.vconv_w,  h_blk.conv_w.size());
                alloc_mv(g_blk.mconv_b,  g_blk.vconv_b,  h_blk.mconv_b,  h_blk.vconv_b,  h_blk.conv_b.size());
                alloc_mv(g_blk.mW_ab,    g_blk.vW_ab,    h_blk.mW_ab,    h_blk.vW_ab,    h_blk.W_ab.size());
                alloc_mv(g_blk.mb_ab,    g_blk.vb_ab,    h_blk.mb_ab,    h_blk.vb_ab,    h_blk.b_ab.size());
                alloc_mv(g_blk.mg_onorm, g_blk.vg_onorm, h_blk.mg_onorm, h_blk.vg_onorm, h_blk.g_onorm.size());
                alloc_mv(g_blk.mW_g,     g_blk.vW_g,     h_blk.mW_g,     h_blk.vW_g,     h_blk.W_g.size());
                alloc_mv(g_blk.mW_o,     g_blk.vW_o,     h_blk.mW_o,     h_blk.vW_o,     h_blk.W_o.size());
                alloc_mv(g_blk.mg_norm2, g_blk.vg_norm2, h_blk.mg_norm2, h_blk.vg_norm2, h_blk.g_norm2.size());
                alloc_mv(g_blk.mW_gate,  g_blk.vW_gate,  h_blk.mW_gate,  h_blk.vW_gate,  h_blk.W_gate.size());
                alloc_mv(g_blk.mW_up,    g_blk.vW_up,    h_blk.mW_up,    h_blk.vW_up,    h_blk.W_up.size());
                alloc_mv(g_blk.mW_down,  g_blk.vW_down,  h_blk.mW_down,  h_blk.vW_down,  h_blk.W_down.size());
            }

            if (conv_buf_sz > 0) {
                g_blk.conv_buf.allocate(conv_buf_sz);
                g_blk.conv_buf.zero_async(rep->stream);
                g_blk.conv_buf_init.allocate(conv_buf_sz);
            }
            g_blk.S_cur.allocate(s_cur_sz);
            g_blk.S_cur.zero_async(rep->stream);
            g_blk.S_ckpt.allocate(s_ckpt_sz);

            g_blk.x_in.allocate(static_cast<size_t>(BT) * D);
            g_blk.u1.allocate(static_cast<size_t>(BT) * D);
            g_blk.inv_rms1.allocate(static_cast<size_t>(BT));
            g_blk.qkv_raw.allocate(static_cast<size_t>(BT) * C3);
            g_blk.conv_out.allocate(static_cast<size_t>(BT) * C3);
            g_blk.qkv_act.allocate(static_cast<size_t>(BT) * C3);
            g_blk.q_unit.allocate(static_cast<size_t>(BT) * D);
            g_blk.k_unit.allocate(static_cast<size_t>(BT) * D);
            g_blk.q_norm.allocate(static_cast<size_t>(BT) * H);
            g_blk.k_norm.allocate(static_cast<size_t>(BT) * H);
            g_blk.alpha.allocate(static_cast<size_t>(BT) * H);
            g_blk.beta.allocate(static_cast<size_t>(BT) * H);
            g_blk.o_raw.allocate(static_cast<size_t>(BT) * D);
            g_blk.inv_rms_o.allocate(static_cast<size_t>(BT) * H);
            g_blk.o_norm.allocate(static_cast<size_t>(BT) * D);
            g_blk.z_pre.allocate(static_cast<size_t>(BT) * D);
            g_blk.o_gated.allocate(static_cast<size_t>(BT) * D);
            g_blk.x_mid.allocate(static_cast<size_t>(BT) * D);
            g_blk.u2.allocate(static_cast<size_t>(BT) * D);
            g_blk.inv_rms2.allocate(static_cast<size_t>(BT));
            g_blk.gate.allocate(static_cast<size_t>(BT) * F);
            g_blk.up.allocate(static_cast<size_t>(BT) * F);
            g_blk.mid.allocate(static_cast<size_t>(BT) * F);
        }

        rep->d_x_final.allocate(static_cast<size_t>(BT) * D);
        rep->d_inv_rms_final.allocate(static_cast<size_t>(BT));
        rep->d_y_norm.allocate(static_cast<size_t>(BT) * D);
        rep->d_logits.allocate(static_cast<size_t>(BT) * V);
        rep->d_dlogits.allocate(static_cast<size_t>(BT) * V);
        rep->d_ab_pre.allocate(static_cast<size_t>(BT) * 2 * H);
        rep->d_dab_pre.allocate(static_cast<size_t>(BT) * 2 * H);
        rep->d_dx.allocate(static_cast<size_t>(BT) * D);
        rep->d_dy.allocate(static_cast<size_t>(BT) * D);
        rep->d_du.allocate(static_cast<size_t>(BT) * D);
        rep->d_dx_branch.allocate(static_cast<size_t>(BT) * D);
        rep->d_dmid.allocate(static_cast<size_t>(BT) * F);
        rep->d_dgate.allocate(static_cast<size_t>(BT) * F);
        rep->d_dup.allocate(static_cast<size_t>(BT) * F);
        rep->d_dog.allocate(static_cast<size_t>(BT) * D);
        rep->d_don.allocate(static_cast<size_t>(BT) * D);
        rep->d_dzp.allocate(static_cast<size_t>(BT) * D);
        rep->d_dor.allocate(static_cast<size_t>(BT) * D);
        rep->d_dq_unit.allocate(static_cast<size_t>(BT) * D);
        rep->d_dk_unit.allocate(static_cast<size_t>(BT) * D);
        rep->d_dv.allocate(static_cast<size_t>(BT) * D);
        rep->d_dalpha.allocate(static_cast<size_t>(BT) * H);
        rep->d_dbeta.allocate(static_cast<size_t>(BT) * H);
        rep->d_dconv_out.allocate(static_cast<size_t>(BT) * C3);
        rep->d_dqkv_raw.allocate(static_cast<size_t>(BT) * C3);
        rep->d_S_chunk_hist.allocate(static_cast<size_t>(B) * H * GDN_CKPT_STEP * dh * dh);
        rep->d_err_chunk_hist.allocate(static_cast<size_t>(B) * H * GDN_CKPT_STEP * dh);
        rep->d_S_work.allocate(s_cur_sz);
        rep->d_dS_cur.allocate(s_cur_sz);

        rep->d_loss_accum.allocate(1);
        rep->d_loss_accum.zero_async(rep->stream);
        rep->d_grad_sq.allocate(1);
        if (st.use_fp16_tc) {
            size_t half_a_sz = std::max(model.embed.size(),
                                        std::max(static_cast<size_t>(C3) * D,
                                                 std::max(static_cast<size_t>(F) * D,
                                                          std::max(static_cast<size_t>(BT) * C3,
                                                                   static_cast<size_t>(BT) * F))));
            size_t half_b_sz = std::max(static_cast<size_t>(BT) * V,
                                        std::max(static_cast<size_t>(BT) * C3,
                                                 static_cast<size_t>(BT) * F));
            rep->d_half_a.allocate(half_a_sz);
            rep->d_half_b.allocate(half_b_sz);
        }

        if (g == 0) {
            if (st.ngpus > 1) {
                size_t max_p = model.embed.size();
                max_p = std::max(max_p, static_cast<size_t>(C3) * D);
                max_p = std::max(max_p, static_cast<size_t>(F) * D);
                rep->d_peer_buf.allocate(max_p);
            }
            if (conv_buf_sz > 0) rep->d_ev_conv_buf.allocate(conv_buf_sz);
            rep->d_ev_S.allocate(s_cur_sz);
            rep->d_eval_loss.allocate(1);
        }

        CUDA_CHECK(cudaStreamSynchronize(rep->stream));
        st.reps[static_cast<size_t>(g)] = std::move(rep);
    }

    if (st.ngpus > 1) {
        for (int g = 1; g < st.ngpus; ++g) {
            int access0g = 0, accessg0 = 0;
            cudaDeviceCanAccessPeer(&access0g, 0, g);
            cudaDeviceCanAccessPeer(&accessg0, g, 0);
            if (access0g && accessg0) {
                CUDA_CHECK(cudaSetDevice(0));
                cudaError_t e1 = cudaDeviceEnablePeerAccess(g, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                CUDA_CHECK(cudaSetDevice(g));
                cudaError_t e2 = cudaDeviceEnablePeerAccess(0, 0);
                if (e2 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                st.can_p2p[static_cast<size_t>(g)] = true;
            }
        }
    }
    CUDA_CHECK(cudaSetDevice(0));
    bool any_p2p = false;
    for (int g = 1; g < st.ngpus; ++g) if (st.can_p2p[static_cast<size_t>(g)]) any_p2p = true;
    printf("[gdn-v3-gpu] fast-path: recurrence=%s, gemm=%s, multi-gpu=%s\n",
           (dh == 64) ? "dh64-reg" : "generic",
           st.use_fp16_tc ? "FP16-TensorCore(FP32-acc)" : "FP32",
           (st.ngpus <= 1) ? "single-gpu" : (any_p2p ? "P2P" : "pinned-host"));
    for (int g = 0; g < st.ngpus; ++g) {
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        printf("[gdn-v3-gpu] GPU %d memory in use: %.1f of %.1f GB\n", g,
               static_cast<double>(total_bytes - free_bytes) / 1e9, static_cast<double>(total_bytes) / 1e9);
    }
    CUDA_CHECK(cudaSetDevice(0));
    fflush(stdout);
}

GdnGpuTrainer::~GdnGpuTrainer() = default;

int GdnGpuTrainer::num_gpus() const {
    return impl_->ngpus;
}

void GdnGpuTrainer::train_step(float lr) {
    auto& st = *impl_;
    int L = st.cfg.num_layers;

    st.enqueue_all_replicas();

    auto& rep0 = *st.reps[0];

    if (st.ngpus > 1) {
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            CUDA_CHECK(cudaSetDevice(repg.device_id));
            CUDA_CHECK(cudaStreamSynchronize(repg.stream));
        }
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            st.reduce_grad_from_peer(rep0.d_g_embed,  repg.d_g_embed,  g);
            st.reduce_grad_from_peer(rep0.d_gg_final, repg.d_gg_final, g);
            if (!st.cfg.tie_weights) st.reduce_grad_from_peer(rep0.d_gW_head, repg.d_gW_head, g);
            for (int l = 0; l < L; ++l) {
                auto& b0 = rep0.layers[static_cast<size_t>(l)];
                auto& bg = repg.layers[static_cast<size_t>(l)];
                st.reduce_grad_from_peer(b0.gg_norm1, bg.gg_norm1, g);
                st.reduce_grad_from_peer(b0.gW_qkv,   bg.gW_qkv,   g);
                st.reduce_grad_from_peer(b0.gconv_w,  bg.gconv_w,  g);
                st.reduce_grad_from_peer(b0.gconv_b,  bg.gconv_b,  g);
                st.reduce_grad_from_peer(b0.gW_ab,    bg.gW_ab,    g);
                st.reduce_grad_from_peer(b0.gb_ab,    bg.gb_ab,    g);
                st.reduce_grad_from_peer(b0.gg_onorm, bg.gg_onorm, g);
                st.reduce_grad_from_peer(b0.gW_g,     bg.gW_g,     g);
                st.reduce_grad_from_peer(b0.gW_o,     bg.gW_o,     g);
                st.reduce_grad_from_peer(b0.gg_norm2, bg.gg_norm2, g);
                st.reduce_grad_from_peer(b0.gW_gate,  bg.gW_gate,  g);
                st.reduce_grad_from_peer(b0.gW_up,    bg.gW_up,    g);
                st.reduce_grad_from_peer(b0.gW_down,  bg.gW_down,  g);
            }
        }
    }

    CUDA_CHECK(cudaSetDevice(0));
    rep0.d_grad_sq.zero_async(rep0.stream);
    auto accum_sq = [&](const DeviceBuffer<float>& buf) {
        if (buf.count == 0) return;
        int blocks = std::min(grid_1d(buf.count, 256), 256);
        if (blocks > 0) {
            l2_norm_sq_kernel<<<blocks, 256, 0, rep0.stream>>>(buf.ptr, buf.count, rep0.d_grad_sq.ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    accum_sq(rep0.d_g_embed);
    accum_sq(rep0.d_gg_final);
    if (!st.cfg.tie_weights) accum_sq(rep0.d_gW_head);
    for (int l = 0; l < L; ++l) {
        const auto& blk = rep0.layers[static_cast<size_t>(l)];
        accum_sq(blk.gg_norm1); accum_sq(blk.gW_qkv); accum_sq(blk.gconv_w); accum_sq(blk.gconv_b);
        accum_sq(blk.gW_ab);    accum_sq(blk.gb_ab);  accum_sq(blk.gg_onorm);
        accum_sq(blk.gW_g);     accum_sq(blk.gW_o);   accum_sq(blk.gg_norm2);
        accum_sq(blk.gW_gate);  accum_sq(blk.gW_up);  accum_sq(blk.gW_down);
    }

    st.step++;
    float inv_bc1 = 1.0f / (1.0f - std::pow(st.cfg.beta1, static_cast<float>(st.step)));
    float inv_bc2 = 1.0f / (1.0f - std::pow(st.cfg.beta2, static_cast<float>(st.step)));

    auto run_adamw = [&](DeviceBuffer<float>& p_buf, const DeviceBuffer<float>& g_buf,
                         DeviceBuffer<float>& m_buf, DeviceBuffer<float>& v_buf, float wd) {
        if (p_buf.count == 0) return;
        adamw_update_kernel<<<grid_1d(p_buf.count, 256), 256, 0, rep0.stream>>>(
            p_buf.ptr, g_buf.ptr, m_buf.ptr, v_buf.ptr, p_buf.count,
            rep0.d_grad_sq.ptr, st.cfg.clip_norm, lr, wd,
            st.cfg.beta1, st.cfg.beta2, st.cfg.eps, inv_bc1, inv_bc2);
        CUDA_CHECK(cudaGetLastError());
    };

    run_adamw(rep0.d_embed,   rep0.d_g_embed,  rep0.d_m_embed,  rep0.d_v_embed,  st.cfg.wd);
    run_adamw(rep0.d_g_final, rep0.d_gg_final, rep0.d_mg_final, rep0.d_vg_final, 0.0f);
    if (!st.cfg.tie_weights) run_adamw(rep0.d_W_head, rep0.d_gW_head, rep0.d_mW_head, rep0.d_vW_head, st.cfg.wd);
    for (int l = 0; l < L; ++l) {
        auto& blk = rep0.layers[static_cast<size_t>(l)];
        run_adamw(blk.g_norm1, blk.gg_norm1, blk.mg_norm1, blk.vg_norm1, 0.0f);
        run_adamw(blk.W_qkv,   blk.gW_qkv,   blk.mW_qkv,   blk.vW_qkv,   st.cfg.wd);
        run_adamw(blk.conv_w,  blk.gconv_w,  blk.mconv_w,  blk.vconv_w,  0.0f);
        run_adamw(blk.conv_b,  blk.gconv_b,  blk.mconv_b,  blk.vconv_b,  0.0f);
        run_adamw(blk.W_ab,    blk.gW_ab,    blk.mW_ab,    blk.vW_ab,    st.cfg.wd);
        run_adamw(blk.b_ab,    blk.gb_ab,    blk.mb_ab,    blk.vb_ab,    0.0f);
        run_adamw(blk.g_onorm, blk.gg_onorm, blk.mg_onorm, blk.vg_onorm, 0.0f);
        run_adamw(blk.W_g,     blk.gW_g,     blk.mW_g,     blk.vW_g,     st.cfg.wd);
        run_adamw(blk.W_o,     blk.gW_o,     blk.mW_o,     blk.vW_o,     st.cfg.wd);
        run_adamw(blk.g_norm2, blk.gg_norm2, blk.mg_norm2, blk.vg_norm2, 0.0f);
        run_adamw(blk.W_gate,  blk.gW_gate,  blk.mW_gate,  blk.vW_gate,  st.cfg.wd);
        run_adamw(blk.W_up,    blk.gW_up,    blk.mW_up,    blk.vW_up,    st.cfg.wd);
        run_adamw(blk.W_down,  blk.gW_down,  blk.mW_down,  blk.vW_down,  st.cfg.wd);
    }

    if (st.ngpus > 1) {
        for (int g = 1; g < st.ngpus; ++g) {
            auto& repg = *st.reps[static_cast<size_t>(g)];
            st.broadcast_param_to_peer(rep0.d_embed,   repg.d_embed,   g);
            st.broadcast_param_to_peer(rep0.d_g_final, repg.d_g_final, g);
            if (!st.cfg.tie_weights) st.broadcast_param_to_peer(rep0.d_W_head, repg.d_W_head, g);
            for (int l = 0; l < L; ++l) {
                auto& b0 = rep0.layers[static_cast<size_t>(l)];
                auto& bg = repg.layers[static_cast<size_t>(l)];
                st.broadcast_param_to_peer(b0.g_norm1, bg.g_norm1, g);
                st.broadcast_param_to_peer(b0.W_qkv,   bg.W_qkv,   g);
                st.broadcast_param_to_peer(b0.conv_w,  bg.conv_w,  g);
                st.broadcast_param_to_peer(b0.conv_b,  bg.conv_b,  g);
                st.broadcast_param_to_peer(b0.W_ab,    bg.W_ab,    g);
                st.broadcast_param_to_peer(b0.b_ab,    bg.b_ab,    g);
                st.broadcast_param_to_peer(b0.g_onorm, bg.g_onorm, g);
                st.broadcast_param_to_peer(b0.W_g,     bg.W_g,     g);
                st.broadcast_param_to_peer(b0.W_o,     bg.W_o,     g);
                st.broadcast_param_to_peer(b0.g_norm2, bg.g_norm2, g);
                st.broadcast_param_to_peer(b0.W_gate,  bg.W_gate,  g);
                st.broadcast_param_to_peer(b0.W_up,    bg.W_up,    g);
                st.broadcast_param_to_peer(b0.W_down,  bg.W_down,  g);
            }
        }
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
    }
}

float GdnGpuTrainer::eval_bptt_loss(int val_start, int val_end, int num_streams, int eval_seq_len) {
    auto& st = *impl_;
    auto& rep0 = *st.reps[0];
    CUDA_CHECK(cudaSetDevice(0));

    int T = std::max(1, std::min(eval_seq_len, rep0.T));
    int span = (val_end - 1) - val_start;
    if (span <= T) return 0.0f;

    int total_streams = std::max(1, std::min(num_streams, span / T));
    int V  = st.cfg.vocab_size;
    int D  = st.cfg.d_model;
    int H  = st.cfg.num_heads;
    int dh = st.cfg.head_dim();
    int L  = st.cfg.num_layers;
    int F  = st.cfg.d_ff;
    int K  = st.cfg.conv_kernel;
    int C3 = 3 * D;
    bool use_smem = (dh <= 64);
    size_t smem_fwd = st.fwd_smem_bytes();

    const float alpha_1 = 1.0f;
    const float beta_0  = 0.0f;

    double weighted_loss = 0.0;
    double total_active  = 0.0;
    int done_streams = 0;

    while (done_streams < total_streams) {
        int chunk = std::min(rep0.B, total_streams - done_streams);
        int BT = chunk * T;

        std::vector<int> ev_cur(static_cast<size_t>(chunk));
        for (int s = 0; s < chunk; ++s) {
            int gs = done_streams + s;
            ev_cur[static_cast<size_t>(s)] =
                val_start + static_cast<int>((static_cast<int64_t>(gs) * (span - T)) /
                                             std::max(1, total_streams));
        }
        rep0.d_eval_loss.zero_async(rep0.stream);
        CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
        const int active = st.stage_batch(rep0, ev_cur, val_start, val_end - 1, chunk, T, 0);
        st.upload_batch(rep0, 0, 0, static_cast<size_t>(BT), active);

        gdn_embed_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep0.stream>>>(
            rep0.d_seq_in.ptr, rep0.d_embed.ptr, rep0.layers[0].x_in.ptr, BT, D, V);
        CUDA_CHECK(cudaGetLastError());

        for (int l = 0; l < L; ++l) {
            auto& blk = rep0.layers[static_cast<size_t>(l)];
            float* next_x = (l + 1 < L) ? rep0.layers[static_cast<size_t>(l + 1)].x_in.ptr : rep0.d_x_final.ptr;

            if (rep0.d_ev_conv_buf.count > 0) rep0.d_ev_conv_buf.zero_async(rep0.stream);
            rep0.d_ev_S.zero_async(rep0.stream);

            rmsnorm_forward_kernel<<<BT, 256, 0, rep0.stream>>>(
                blk.x_in.ptr, blk.g_norm1.ptr, blk.u1.ptr, blk.inv_rms1.ptr, D, BT, st.cfg.norm_eps);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                C3, BT, D, &alpha_1, blk.W_qkv.ptr, D, blk.u1.ptr, D, &beta_0, blk.qkv_raw.ptr, C3));
            gdn_causal_conv_silu_fwd_kernel<<<grid_1d(static_cast<size_t>(chunk) * C3, 256), 256, 0, rep0.stream>>>(
                blk.qkv_raw.ptr, blk.conv_w.ptr, blk.conv_b.ptr, rep0.d_seq_rst.ptr,
                rep0.d_ev_conv_buf.ptr, nullptr, nullptr, blk.qkv_act.ptr, chunk, T, C3, K);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                2 * H, BT, D, &alpha_1, blk.W_ab.ptr, D, blk.u1.ptr, D, &beta_0, rep0.d_ab_pre.ptr, 2 * H));
            bias_add_kernel<<<grid_1d(static_cast<size_t>(BT) * 2 * H, 256), 256, 0, rep0.stream>>>(
                rep0.d_ab_pre.ptr, blk.b_ab.ptr, 2 * H, BT * 2 * H);
            CUDA_CHECK(cudaGetLastError());
            gdn_ab_sigmoid_fwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep0.stream>>>(
                rep0.d_ab_pre.ptr, blk.alpha.ptr, blk.beta.ptr, BT, H);
            CUDA_CHECK(cudaGetLastError());
            gdn_l2_norm_qk_fwd_kernel<<<grid_1d(static_cast<size_t>(BT) * H, 256), 256, 0, rep0.stream>>>(
                blk.qkv_act.ptr, blk.q_unit.ptr, blk.k_unit.ptr, nullptr, nullptr, BT, H, dh);
            CUDA_CHECK(cudaGetLastError());
            if (dh == 64) {
                gdn_recurrence_fwd_dh64_kernel<<<chunk * H, 64, 0, rep0.stream>>>(
                    blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                    blk.alpha.ptr, blk.beta.ptr, rep0.d_seq_rst.ptr,
                    rep0.d_ev_S.ptr, nullptr, blk.o_raw.ptr,
                    chunk, T, H, GDN_CKPT_STEP, 1);
            } else {
                gdn_recurrence_fwd_kernel<<<chunk * H, 64, smem_fwd, rep0.stream>>>(
                    blk.q_unit.ptr, blk.k_unit.ptr, blk.qkv_act.ptr,
                    blk.alpha.ptr, blk.beta.ptr, rep0.d_seq_rst.ptr,
                    rep0.d_ev_S.ptr, nullptr, blk.o_raw.ptr,
                    chunk, T, H, dh, GDN_CKPT_STEP, 1, use_smem);
            }
            CUDA_CHECK(cudaGetLastError());
            gdn_head_rmsnorm_fwd_kernel<<<BT * H, 64, 0, rep0.stream>>>(
                blk.o_raw.ptr, blk.g_onorm.ptr, blk.o_norm.ptr, nullptr, BT, H, dh, st.cfg.norm_eps);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                D, BT, D, &alpha_1, blk.W_g.ptr, D, blk.u1.ptr, D, &beta_0, blk.z_pre.ptr, D));
            swiglu_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep0.stream>>>(
                blk.z_pre.ptr, blk.o_norm.ptr, blk.o_gated.ptr, BT * D);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                D, BT, D, &alpha_1, blk.W_o.ptr, D, blk.o_gated.ptr, D, &beta_0, blk.x_mid.ptr, D));
            residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep0.stream>>>(
                blk.x_mid.ptr, blk.x_in.ptr, BT * D);
            CUDA_CHECK(cudaGetLastError());
            rmsnorm_forward_kernel<<<BT, 256, 0, rep0.stream>>>(
                blk.x_mid.ptr, blk.g_norm2.ptr, blk.u2.ptr, blk.inv_rms2.ptr, D, BT, st.cfg.norm_eps);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                F, BT, D, &alpha_1, blk.W_gate.ptr, D, blk.u2.ptr, D, &beta_0, blk.gate.ptr, F));
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                F, BT, D, &alpha_1, blk.W_up.ptr, D, blk.u2.ptr, D, &beta_0, blk.up.ptr, F));
            swiglu_forward_kernel<<<grid_1d(static_cast<size_t>(BT) * F, 256), 256, 0, rep0.stream>>>(
                blk.gate.ptr, blk.up.ptr, blk.mid.ptr, BT * F);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(
                rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                D, BT, F, &alpha_1, blk.W_down.ptr, F, blk.mid.ptr, F, &beta_0, next_x, D));
            residual_add_kernel<<<grid_1d(static_cast<size_t>(BT) * D, 256), 256, 0, rep0.stream>>>(
                next_x, blk.x_mid.ptr, BT * D);
            CUDA_CHECK(cudaGetLastError());
        }

        rmsnorm_forward_kernel<<<BT, 256, 0, rep0.stream>>>(
            rep0.d_x_final.ptr, rep0.d_g_final.ptr, rep0.d_y_norm.ptr, rep0.d_inv_rms_final.ptr,
            D, BT, st.cfg.norm_eps);
        CUDA_CHECK(cudaGetLastError());
        const float* head_w = st.cfg.tie_weights ? rep0.d_embed.ptr : rep0.d_W_head.ptr;
        CUBLAS_CHECK(cublasSgemm(
            rep0.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            V, BT, D, &alpha_1, head_w, D, rep0.d_y_norm.ptr, D, &beta_0, rep0.d_logits.ptr, V));

        gdn_masked_softmax_ce_kernel<<<BT, 256, 0, rep0.stream>>>(
            rep0.d_logits.ptr, rep0.d_seq_tgt.ptr, rep0.d_seq_msk.ptr,
            rep0.d_active_count.ptr, V, BT, 1.0f,
            nullptr, rep0.d_eval_loss.ptr);
        CUDA_CHECK(cudaGetLastError());

        float chunk_mean = 0.0f;
        float chunk_act  = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&chunk_mean, rep0.d_eval_loss.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, rep0.stream));
        CUDA_CHECK(cudaMemcpyAsync(&chunk_act, rep0.d_active_count.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, rep0.stream));
        CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
        if (chunk_act > 0.0f) {
            weighted_loss += static_cast<double>(chunk_mean) * static_cast<double>(chunk_act);
            total_active  += static_cast<double>(chunk_act);
        }
        done_streams += chunk;
    }

    return (total_active > 0.0) ? static_cast<float>(weighted_loss / total_active) : 0.0f;
}

float GdnGpuTrainer::fetch_and_reset_loss(int steps_accumulated) {
    auto& st = *impl_;
    double loss_sum = 0.0;
    for (int g = 0; g < st.ngpus; ++g) {
        auto& rep = *st.reps[static_cast<size_t>(g)];
        CUDA_CHECK(cudaSetDevice(rep.device_id));
        float local_sum = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&local_sum, rep.d_loss_accum.ptr, sizeof(float),
                                   cudaMemcpyDeviceToHost, rep.stream));
        rep.d_loss_accum.zero_async(rep.stream);
        CUDA_CHECK(cudaStreamSynchronize(rep.stream));
        loss_sum += static_cast<double>(local_sum);
    }
    CUDA_CHECK(cudaSetDevice(0));
    return (steps_accumulated > 0) ? static_cast<float>(loss_sum / static_cast<double>(steps_accumulated)) : 0.0f;
}

void GdnGpuTrainer::download_weights(GDNModel& model) const {
    const auto& st = *impl_;
    const auto& rep0 = *st.reps[0];
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
    rep0.d_embed.download(model.embed.data(), model.embed.size());
    rep0.d_g_final.download(model.g_final.data(), model.g_final.size());
    if (!st.cfg.tie_weights) rep0.d_W_head.download(model.W_head.data(), model.W_head.size());
    for (int l = 0; l < st.cfg.num_layers; ++l) {
        const auto& g_blk = rep0.layers[static_cast<size_t>(l)];
        auto& h_blk = model.layers[static_cast<size_t>(l)];
        g_blk.g_norm1.download(h_blk.g_norm1.data(), h_blk.g_norm1.size());
        g_blk.W_qkv.download(h_blk.W_qkv.data(),     h_blk.W_qkv.size());
        g_blk.conv_w.download(h_blk.conv_w.data(),   h_blk.conv_w.size());
        g_blk.conv_b.download(h_blk.conv_b.data(),   h_blk.conv_b.size());
        g_blk.W_ab.download(h_blk.W_ab.data(),       h_blk.W_ab.size());
        g_blk.b_ab.download(h_blk.b_ab.data(),       h_blk.b_ab.size());
        g_blk.g_onorm.download(h_blk.g_onorm.data(), h_blk.g_onorm.size());
        g_blk.W_g.download(h_blk.W_g.data(),         h_blk.W_g.size());
        g_blk.W_o.download(h_blk.W_o.data(),         h_blk.W_o.size());
        g_blk.g_norm2.download(h_blk.g_norm2.data(), h_blk.g_norm2.size());
        g_blk.W_gate.download(h_blk.W_gate.data(),   h_blk.W_gate.size());
        g_blk.W_up.download(h_blk.W_up.data(),       h_blk.W_up.size());
        g_blk.W_down.download(h_blk.W_down.data(),   h_blk.W_down.size());
    }
    model.t_adam = st.step;
}

void GdnGpuTrainer::download_optimizer_state(GDNModel& model) const {
    const auto& st = *impl_;
    const auto& rep0 = *st.reps[0];
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaStreamSynchronize(rep0.stream));
    model.m_embed.resize(model.embed.size()); model.v_embed.resize(model.embed.size());
    model.mg_final.resize(model.g_final.size()); model.vg_final.resize(model.g_final.size());
    rep0.d_m_embed.download(model.m_embed.data(), model.m_embed.size());
    rep0.d_v_embed.download(model.v_embed.data(), model.v_embed.size());
    rep0.d_mg_final.download(model.mg_final.data(), model.mg_final.size());
    rep0.d_vg_final.download(model.vg_final.data(), model.vg_final.size());
    if (!st.cfg.tie_weights) {
        model.mW_head.resize(model.W_head.size()); model.vW_head.resize(model.W_head.size());
        rep0.d_mW_head.download(model.mW_head.data(), model.mW_head.size());
        rep0.d_vW_head.download(model.vW_head.data(), model.vW_head.size());
    }
    for (int l = 0; l < st.cfg.num_layers; ++l) {
        const auto& src = rep0.layers[static_cast<size_t>(l)];
        auto& dst = model.layers[static_cast<size_t>(l)];
        dst.mg_norm1.resize(dst.g_norm1.size()); dst.vg_norm1.resize(dst.g_norm1.size());
        dst.mW_qkv.resize(dst.W_qkv.size()); dst.vW_qkv.resize(dst.W_qkv.size());
        dst.mconv_w.resize(dst.conv_w.size()); dst.vconv_w.resize(dst.conv_w.size());
        dst.mconv_b.resize(dst.conv_b.size()); dst.vconv_b.resize(dst.conv_b.size());
        dst.mW_ab.resize(dst.W_ab.size()); dst.vW_ab.resize(dst.W_ab.size());
        dst.mb_ab.resize(dst.b_ab.size()); dst.vb_ab.resize(dst.b_ab.size());
        dst.mg_onorm.resize(dst.g_onorm.size()); dst.vg_onorm.resize(dst.g_onorm.size());
        dst.mW_g.resize(dst.W_g.size()); dst.vW_g.resize(dst.W_g.size());
        dst.mW_o.resize(dst.W_o.size()); dst.vW_o.resize(dst.W_o.size());
        dst.mg_norm2.resize(dst.g_norm2.size()); dst.vg_norm2.resize(dst.g_norm2.size());
        dst.mW_gate.resize(dst.W_gate.size()); dst.vW_gate.resize(dst.W_gate.size());
        dst.mW_up.resize(dst.W_up.size()); dst.vW_up.resize(dst.W_up.size());
        dst.mW_down.resize(dst.W_down.size()); dst.vW_down.resize(dst.W_down.size());
        src.mg_norm1.download(dst.mg_norm1.data(), dst.mg_norm1.size());
        src.vg_norm1.download(dst.vg_norm1.data(), dst.vg_norm1.size());
        src.mW_qkv.download(dst.mW_qkv.data(), dst.mW_qkv.size());
        src.vW_qkv.download(dst.vW_qkv.data(), dst.vW_qkv.size());
        src.mconv_w.download(dst.mconv_w.data(), dst.mconv_w.size());
        src.vconv_w.download(dst.vconv_w.data(), dst.vconv_w.size());
        src.mconv_b.download(dst.mconv_b.data(), dst.mconv_b.size());
        src.vconv_b.download(dst.vconv_b.data(), dst.vconv_b.size());
        src.mW_ab.download(dst.mW_ab.data(), dst.mW_ab.size());
        src.vW_ab.download(dst.vW_ab.data(), dst.vW_ab.size());
        src.mb_ab.download(dst.mb_ab.data(), dst.mb_ab.size());
        src.vb_ab.download(dst.vb_ab.data(), dst.vb_ab.size());
        src.mg_onorm.download(dst.mg_onorm.data(), dst.mg_onorm.size());
        src.vg_onorm.download(dst.vg_onorm.data(), dst.vg_onorm.size());
        src.mW_g.download(dst.mW_g.data(), dst.mW_g.size());
        src.vW_g.download(dst.vW_g.data(), dst.vW_g.size());
        src.mW_o.download(dst.mW_o.data(), dst.mW_o.size());
        src.vW_o.download(dst.vW_o.data(), dst.vW_o.size());
        src.mg_norm2.download(dst.mg_norm2.data(), dst.mg_norm2.size());
        src.vg_norm2.download(dst.vg_norm2.data(), dst.vg_norm2.size());
        src.mW_gate.download(dst.mW_gate.data(), dst.mW_gate.size());
        src.vW_gate.download(dst.vW_gate.data(), dst.vW_gate.size());
        src.mW_up.download(dst.mW_up.data(), dst.mW_up.size());
        src.vW_up.download(dst.vW_up.data(), dst.vW_up.size());
        src.mW_down.download(dst.mW_down.data(), dst.mW_down.size());
        src.vW_down.download(dst.vW_down.data(), dst.vW_down.size());
    }
    model.t_adam = st.step;
    model.optimizer_state_loaded = true;
}

} // namespace cuda
} // namespace ngrc
