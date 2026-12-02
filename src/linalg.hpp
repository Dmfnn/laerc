#pragma once
#include "common.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace ngrc {

// Right-looking in-place Cholesky factorization: G = L * L^T.
// Input/output L is row-major [dim x dim]; only lower triangle is read/updated.
// Returns false if matrix is not positive definite.
inline bool cholesky_factorize(std::vector<float>& L, int dim, ThreadPool& pool) {
    if (dim <= 0) return false;
    std::vector<float> col_buf(static_cast<size_t>(dim));

    for (int col = 0; col < dim; ++col) {
        double diag = static_cast<double>(L[static_cast<size_t>(col) * dim + col]);
        if (!(diag > 0.0) || !std::isfinite(diag)) return false;

        float lkk = static_cast<float>(std::sqrt(diag));
        float inv_lkk = 1.0f / lkk;
        L[static_cast<size_t>(col) * dim + col] = lkk;

        int rem = dim - 1 - col;
        if (rem <= 0) break;

        for (int off = 0; off < rem; ++off) {
            int row = col + 1 + off;
            float scaled = L[static_cast<size_t>(row) * dim + col] * inv_lkk;
            L[static_cast<size_t>(row) * dim + col] = scaled;
            col_buf[static_cast<size_t>(off)] = scaled;
        }

        auto update_row = [&](int row) {
            float factor = col_buf[static_cast<size_t>(row - (col + 1))];
            if (factor == 0.0f) return;
            float* row_ptr = &L[static_cast<size_t>(row) * dim + (col + 1)];
            int len = row - col;
            for (int off = 0; off < len; ++off) {
                row_ptr[off] -= factor * col_buf[static_cast<size_t>(off)];
            }
        };

        int pairs = (rem + 1) / 2;
        if (rem >= 64 && pool.num_threads() > 1) {
            pool.parallel_for(0, pairs, [&](int64_t pair_idx) {
                int row_lo = col + 1 + static_cast<int>(pair_idx);
                int row_hi = dim - 1 - static_cast<int>(pair_idx);
                update_row(row_lo);
                if (row_hi != row_lo) update_row(row_hi);
            }, 8);
        } else {
            for (int row = col + 1; row < dim; ++row) update_row(row);
        }
    }
    return true;
}

// Solves (L * L^T) * W^T = B^T for all num_rhs rows in parallel.
// L is lower-triangular row-major [dim x dim].
// B is row-major [num_rhs x dim], returns W row-major [num_rhs x dim].
inline std::vector<float> cholesky_solve_multi_rhs(
    const std::vector<float>& L, int dim,
    const std::vector<float>& B, int num_rhs,
    ThreadPool& pool)
{
    std::vector<float> Lt(static_cast<size_t>(dim) * dim, 0.0f);
    pool.parallel_for(0, dim, [&](int64_t row) {
        float* lt_row = &Lt[static_cast<size_t>(row) * dim];
        for (int col = static_cast<int>(row); col < dim; ++col) {
            lt_row[col] = L[static_cast<size_t>(col) * dim + row];
        }
    }, 16);

    std::vector<float> W(static_cast<size_t>(num_rhs) * dim, 0.0f);
    pool.parallel_chunks(0, num_rhs, [&](int, int64_t rhs_begin, int64_t rhs_end) {
        std::vector<double> y(static_cast<size_t>(dim));
        for (int64_t rhs = rhs_begin; rhs < rhs_end; ++rhs) {
            const float* b_row = &B[static_cast<size_t>(rhs) * dim];
            for (int row = 0; row < dim; ++row) {
                const float* l_row = &L[static_cast<size_t>(row) * dim];
                double sum = static_cast<double>(b_row[row]);
                for (int col = 0; col < row; ++col) {
                    sum -= static_cast<double>(l_row[col]) * y[static_cast<size_t>(col)];
                }
                y[static_cast<size_t>(row)] = sum / static_cast<double>(l_row[row]);
            }

            float* w_row = &W[static_cast<size_t>(rhs) * dim];
            for (int row = dim - 1; row >= 0; --row) {
                const float* lt_row = &Lt[static_cast<size_t>(row) * dim];
                double sum = y[static_cast<size_t>(row)];
                for (int col = row + 1; col < dim; ++col) {
                    sum -= static_cast<double>(lt_row[col]) * y[static_cast<size_t>(col)];
                }
                double val = sum / static_cast<double>(lt_row[row]);
                y[static_cast<size_t>(row)] = val;
                w_row[row] = static_cast<float>(val);
            }
        }
    }, 1);

    return W;
}

// Truncated SVD via deflated power iteration with modified Gram-Schmidt re-orthogonalization.
// matrix is row-major [rows x cols] and is deflated in-place.
// Outputs: U row-major [rows x rank], S [rank], V row-major [cols x rank].
inline void truncated_svd_power(
    std::vector<float>& matrix, int rows, int cols,
    int rank, int max_iter, float tol,
    std::vector<float>& U, std::vector<float>& S, std::vector<float>& V,
    ThreadPool& pool)
{
    U.assign(static_cast<size_t>(rows) * rank, 0.0f);
    V.assign(static_cast<size_t>(cols) * rank, 0.0f);
    S.assign(static_cast<size_t>(rank), 0.0f);
    if (rows <= 0 || cols <= 0 || rank <= 0) return;

    int num_threads = pool.num_threads();
    std::vector<float> u(static_cast<size_t>(rows));
    std::vector<float> v(static_cast<size_t>(cols));
    std::vector<float> u_prev(static_cast<size_t>(rows));
    std::vector<std::vector<float>> v_tls(
        static_cast<size_t>(num_threads), std::vector<float>(static_cast<size_t>(cols), 0.0f));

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
        float inv_norm = 1.0f / norm;
        for (size_t idx = 0; idx < len; ++idx) vec[idx] *= inv_norm;
        return norm;
    };

    auto matvec_AT_u = [&]() {
        std::fill(v.begin(), v.end(), 0.0f);
        if (num_threads <= 1 || rows < 64) {
            for (int row = 0; row < rows; ++row) {
                float u_val = u[static_cast<size_t>(row)];
                if (u_val == 0.0f) continue;
                const float* m_row = &matrix[static_cast<size_t>(row) * cols];
                for (int col = 0; col < cols; ++col) v[static_cast<size_t>(col)] += u_val * m_row[col];
            }
            return;
        }
        for (auto& buf : v_tls) std::fill(buf.begin(), buf.end(), 0.0f);
        pool.parallel_chunks(0, rows, [&](int tid, int64_t r_begin, int64_t r_end) {
            float* local_v = v_tls[static_cast<size_t>(tid)].data();
            for (int64_t row = r_begin; row < r_end; ++row) {
                float u_val = u[static_cast<size_t>(row)];
                if (u_val == 0.0f) continue;
                const float* m_row = &matrix[static_cast<size_t>(row) * cols];
                for (int col = 0; col < cols; ++col) local_v[col] += u_val * m_row[col];
            }
        }, 32);
        for (int tid = 0; tid < num_threads; ++tid) {
            const float* local_v = v_tls[static_cast<size_t>(tid)].data();
            for (int col = 0; col < cols; ++col) v[static_cast<size_t>(col)] += local_v[col];
        }
    };

    auto matvec_A_v = [&]() {
        pool.parallel_for(0, rows, [&](int64_t row) {
            const float* m_row = &matrix[static_cast<size_t>(row) * cols];
            double sum = 0.0;
            for (int col = 0; col < cols; ++col) {
                sum += static_cast<double>(m_row[col]) * v[static_cast<size_t>(col)];
            }
            u[static_cast<size_t>(row)] = static_cast<float>(sum);
        }, 32);
    };

    for (int comp = 0; comp < rank; ++comp) {
        RNG rng(12345ULL + static_cast<uint64_t>(comp) * 7919ULL);
        for (int row = 0; row < rows; ++row) u[static_cast<size_t>(row)] = rng.f32() - 0.5f;
        if (normalize_and_ortho(u, u_basis) < 1e-12f) break;

        bool degenerate = false;
        for (int iter = 0; iter < max_iter; ++iter) {
            u_prev = u;
            matvec_AT_u();
            if (normalize_and_ortho(v, v_basis) < 1e-12f) {
                degenerate = true;
                break;
            }
            matvec_A_v();
            if (normalize_and_ortho(u, u_basis) < 1e-12f) {
                degenerate = true;
                break;
            }

            double diff_pos = 0.0;
            double diff_neg = 0.0;
            for (int row = 0; row < rows; ++row) {
                double dp = static_cast<double>(u[static_cast<size_t>(row)]) - u_prev[static_cast<size_t>(row)];
                double dn = static_cast<double>(u[static_cast<size_t>(row)]) + u_prev[static_cast<size_t>(row)];
                diff_pos += dp * dp;
                diff_neg += dn * dn;
            }
            if (std::sqrt(std::min(diff_pos, diff_neg)) < tol) break;
        }
        if (degenerate) break;

        matvec_A_v();
        float sigma = normalize_and_ortho(u, u_basis);
        if (sigma < 1e-12f) break;

        S[static_cast<size_t>(comp)] = sigma;
        for (int row = 0; row < rows; ++row) {
            U[static_cast<size_t>(row) * rank + comp] = u[static_cast<size_t>(row)];
        }
        for (int col = 0; col < cols; ++col) {
            V[static_cast<size_t>(col) * rank + comp] = v[static_cast<size_t>(col)];
        }
        u_basis.push_back(u);
        v_basis.push_back(v);

        pool.parallel_for(0, rows, [&](int64_t row) {
            float coeff = sigma * u[static_cast<size_t>(row)];
            if (coeff == 0.0f) return;
            float* m_row = &matrix[static_cast<size_t>(row) * cols];
            for (int col = 0; col < cols; ++col) {
                m_row[col] -= coeff * v[static_cast<size_t>(col)];
            }
        }, 32);
    }
}

} // namespace ngrc
