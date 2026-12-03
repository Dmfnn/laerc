#include "cuda_backend.hpp"
#include "common.hpp"
#include "laerc.hpp"
#include "laerc_v2.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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
        CUDA_CHECK(cudaMemcpy(ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void upload_async(const T* host_src, size_t n, cudaStream_t stream) {
        if (n == 0) return;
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

} // namespace cuda
} // namespace ngrc
