#pragma once
#include "common.hpp"
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace ngrc {

// ---------- Решение линейной системы (Cholesky) ----------
inline std::vector<float> solve_multi_rhs(
    std::vector<float>& G, int D,
    const std::vector<float>& B, int V)
{
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = G[(size_t)i * D + j];
            for (int k = 0; k < j; ++k)
                sum -= G[(size_t)i * D + k] * G[(size_t)j * D + k];
            if (i == j) {
                if (sum <= 0.f) return {};
                G[(size_t)i * D + j] = std::sqrt(sum);
            } else {
                G[(size_t)i * D + j] = sum / G[(size_t)j * D + j];
            }
        }
    }
    std::vector<float> W((size_t)V * D, 0.f);
    std::vector<float> y(D);
    for (int v = 0; v < V; ++v) {
        const float* b = &B[(size_t)v * D];
        for (int i = 0; i < D; ++i) {
            float sum = b[i];
            for (int k = 0; k < i; ++k)
                sum -= G[(size_t)i * D + k] * y[k];
            y[i] = sum / G[(size_t)i * D + i];
        }
        float* wv = &W[(size_t)v * D];
        for (int i = D - 1; i >= 0; --i) {
            float sum = y[i];
            for (int k = i + 1; k < D; ++k)
                sum -= G[(size_t)k * D + i] * wv[k];
            wv[i] = sum / G[(size_t)i * D + i];
        }
    }
    return W;
}

// ---------- Усечённый SVD через степенной метод с дефляцией ----------
// Находит top-k сингулярных триплетов (u, s, v) для матрицы A (M x N).
// A хранится column-major: A[i + j*M].
// Возвращает матрицу U (M x k), сингулярные числа s (k), матрицу V (N x k).
// Сложность: O(k * nnz(A)) на итерацию, что быстро для разреженных PMI-матриц.
inline void truncated_svd_power(
    const std::vector<float>& A, int M, int N,
    int k, int max_iter, float tol,
    std::vector<float>& U, std::vector<float>& S, std::vector<float>& V)
{
    U.assign((size_t)M * k, 0.f);
    V.assign((size_t)N * k, 0.f);
    S.assign(k, 0.f);

    std::vector<float> u(M), v(N), u_prev(M), v_prev(N);

    for (int comp = 0; comp < k; ++comp) {
        // Инициализация случайным единичным вектором
        RNG rng(12345 + comp);
        float nrm = 0.f;
        for (int i = 0; i < M; ++i) { u[i] = rng.f32() - 0.5f; nrm += u[i]*u[i]; }
        nrm = std::sqrt(nrm);
        for (int i = 0; i < M; ++i) u[i] /= nrm;

        for (int iter = 0; iter < max_iter; ++iter) {
            u_prev = u;
            // v = A^T u
            std::fill(v.begin(), v.end(), 0.f);
            for (int j = 0; j < N; ++j) {
                float s = 0.f;
                for (int i = 0; i < M; ++i) s += A[(size_t)i + (size_t)j * M] * u[i];
                v[j] = s;
            }
            // u = A v
            std::fill(u.begin(), u.end(), 0.f);
            for (int j = 0; j < N; ++j) {
                float vj = v[j];
                if (vj == 0.f) continue;
                for (int i = 0; i < M; ++i) u[i] += A[(size_t)i + (size_t)j * M] * vj;
            }
            // Нормализация
            float nrm_u = 0.f, nrm_v = 0.f;
            for (int i = 0; i < M; ++i) nrm_u += u[i]*u[i];
            for (int j = 0; j < N; ++j) nrm_v += v[j]*v[j];
            nrm_u = std::sqrt(nrm_u);
            nrm_v = std::sqrt(nrm_v);
            if (nrm_u < 1e-12f || nrm_v < 1e-12f) break;
            for (int i = 0; i < M; ++i) u[i] /= nrm_u;
            for (int j = 0; j < N; ++j) v[j] /= nrm_v;

            // Проверка сходимости
            float diff = 0.f;
            for (int i = 0; i < M; ++i) diff += (u[i] - u_prev[i]) * (u[i] - u_prev[i]);
            if (std::sqrt(diff) < tol) break;
        }

        // Сингулярное число = ||A v||
        std::fill(u.begin(), u.end(), 0.f);
        for (int j = 0; j < N; ++j) {
            float vj = v[j];
            if (vj == 0.f) continue;
            for (int i = 0; i < M; ++i) u[i] += A[(size_t)i + (size_t)j * M] * vj;
        }
        float sigma = 0.f;
        for (int i = 0; i < M; ++i) sigma += u[i]*u[i];
        sigma = std::sqrt(sigma);
        if (sigma < 1e-12f) { S[comp] = 0.f; continue; }
        for (int i = 0; i < M; ++i) u[i] /= sigma;
        for (int j = 0; j < N; ++j) v[j] /= sigma;

        S[comp] = sigma;
        for (int i = 0; i < M; ++i) U[(size_t)i + (size_t)comp * M] = u[i];
        for (int j = 0; j < N; ++j) V[(size_t)j + (size_t)comp * N] = v[j];

        // Дефляция: A -= sigma * u v^T
        for (int j = 0; j < N; ++j) {
            float vj = v[j] * sigma;
            if (vj == 0.f) continue;
            for (int i = 0; i < M; ++i)
                const_cast<float&>(A[(size_t)i + (size_t)j * M]) -= u[i] * vj;
        }
    }
}

} // namespace ngrc