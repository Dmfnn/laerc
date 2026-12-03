#include "cuda_backend.hpp"
#include "common.hpp"
#include "laerc.hpp"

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

inline int grid_1d(size_t count, int block = 256) {
    return static_cast<int>((count + static_cast<size_t>(block) - 1) / static_cast<size_t>(block));
}

} // namespace

// -------------------- Public API Implementation --------------------

bool is_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

std::string device_summary() {
    if (!is_available()) return "no CUDA device found";
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "CUDA device";
    std::ostringstream oss;
    double gb = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    oss << prop.name << " (CC " << prop.major << "." << prop.minor << ", "
        << static_cast<int>(gb * 10.0 + 0.5) / 10.0 << " GB VRAM)";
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

} // namespace cuda
} // namespace ngrc
