#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ngrc {

struct LAERCModel;
struct LAERCv2Model;
struct GDNModel;

namespace cuda {

bool is_available();
int device_count();
std::string device_summary();

void truncated_svd_power_gpu(
    const std::vector<float>& matrix, int rows, int cols,
    int rank, int max_iter, float tol,
    std::vector<float>& U, std::vector<float>& S, std::vector<float>& V);

void ngrc_accumulate_gram_gpu(
    const std::vector<float>& embed, int d_model, int k, int p,
    int vocab_size, int D_phi,
    const std::vector<int32_t>& ids, int start_pos, int end_pos,
    std::vector<float>& G, std::vector<float>& B);

class LaercGpuTrainer {
public:
    LaercGpuTrainer(const LAERCModel& model, const std::vector<int32_t>& ids, int max_batch);
    ~LaercGpuTrainer();

    LaercGpuTrainer(const LaercGpuTrainer&) = delete;
    LaercGpuTrainer& operator=(const LaercGpuTrainer&) = delete;

    void train_step(const int* host_positions, int batch_size, float lr);
    float eval_loss(const std::vector<int>& val_positions);
    float fetch_and_reset_loss(int steps_accumulated);
    void download_weights(LAERCModel& model) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class LaercV2GpuTrainer {
public:
    LaercV2GpuTrainer(
        const LAERCv2Model& model,
        const std::vector<int32_t>& ids,
        int train_start, int train_end,
        int batch_size, uint64_t seed,
        int requested_gpus = 0,
        int grad_accum = 1);
    ~LaercV2GpuTrainer();

    LaercV2GpuTrainer(const LaercV2GpuTrainer&) = delete;
    LaercV2GpuTrainer& operator=(const LaercV2GpuTrainer&) = delete;

    int num_gpus() const;
    void prime_reservoirs(int prime_steps);
    void train_step(float lr);
    float eval_streaming_loss(int val_start, int val_end, int num_streams, int prime_steps, int eval_steps);
    float fetch_and_reset_loss(int steps_accumulated);
    void download_weights(LAERCv2Model& model) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class GdnGpuTrainer {
public:
    GdnGpuTrainer(
        const GDNModel& model,
        const std::vector<int32_t>& ids,
        const std::vector<uint8_t>* reset_flags,
        const std::vector<uint8_t>* loss_mask,
        int train_start, int train_end,
        int batch_size, int seq_len, uint64_t seed,
        int requested_gpus = 0,
        int grad_accum = 1);
    ~GdnGpuTrainer();

    GdnGpuTrainer(const GdnGpuTrainer&) = delete;
    GdnGpuTrainer& operator=(const GdnGpuTrainer&) = delete;

    int num_gpus() const;
    void train_step(float lr);
    float eval_bptt_loss(int val_start, int val_end, int num_streams, int seq_len);
    float fetch_and_reset_loss(int steps_accumulated);
    void download_weights(GDNModel& model) const;
    void download_optimizer_state(GDNModel& model) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#ifndef NGRC_USE_CUDA

inline bool is_available() { return false; }

inline int device_count() { return 0; }

inline std::string device_summary() { return "CUDA disabled (CPU build)"; }

inline void truncated_svd_power_gpu(
    const std::vector<float>&, int, int, int, int, float,
    std::vector<float>&, std::vector<float>&, std::vector<float>&)
{
    throw std::runtime_error("CUDA support is not compiled in (rebuild with make USE_CUDA=1)");
}

inline void ngrc_accumulate_gram_gpu(
    const std::vector<float>&, int, int, int, int, int,
    const std::vector<int32_t>&, int, int,
    std::vector<float>&, std::vector<float>&)
{
    throw std::runtime_error("CUDA support is not compiled in (rebuild with make USE_CUDA=1)");
}

struct LaercGpuTrainer::Impl {};

inline LaercGpuTrainer::LaercGpuTrainer(const LAERCModel&, const std::vector<int32_t>&, int) {
    throw std::runtime_error("CUDA support is not compiled in (rebuild with make USE_CUDA=1)");
}

inline LaercGpuTrainer::~LaercGpuTrainer() = default;

inline void LaercGpuTrainer::train_step(const int*, int, float) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float LaercGpuTrainer::eval_loss(const std::vector<int>&) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float LaercGpuTrainer::fetch_and_reset_loss(int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline void LaercGpuTrainer::download_weights(LAERCModel&) const {
    throw std::runtime_error("CUDA support is not compiled in");
}

struct LaercV2GpuTrainer::Impl {};

inline LaercV2GpuTrainer::LaercV2GpuTrainer(
    const LAERCv2Model&, const std::vector<int32_t>&, int, int, int, uint64_t, int, int)
{
    throw std::runtime_error("CUDA support is not compiled in (rebuild with make USE_CUDA=1)");
}

inline LaercV2GpuTrainer::~LaercV2GpuTrainer() = default;

inline int LaercV2GpuTrainer::num_gpus() const { return 0; }

inline void LaercV2GpuTrainer::prime_reservoirs(int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline void LaercV2GpuTrainer::train_step(float) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float LaercV2GpuTrainer::eval_streaming_loss(int, int, int, int, int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float LaercV2GpuTrainer::fetch_and_reset_loss(int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline void LaercV2GpuTrainer::download_weights(LAERCv2Model&) const {
    throw std::runtime_error("CUDA support is not compiled in");
}

struct GdnGpuTrainer::Impl {};

inline GdnGpuTrainer::GdnGpuTrainer(
    const GDNModel&, const std::vector<int32_t>&,
    const std::vector<uint8_t>*, const std::vector<uint8_t>*,
    int, int, int, int, uint64_t, int, int)
{
    throw std::runtime_error("CUDA support is not compiled in");
}

inline GdnGpuTrainer::~GdnGpuTrainer() = default;

inline int GdnGpuTrainer::num_gpus() const { return 0; }

inline void GdnGpuTrainer::train_step(float) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float GdnGpuTrainer::eval_bptt_loss(int, int, int, int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline float GdnGpuTrainer::fetch_and_reset_loss(int) {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline void GdnGpuTrainer::download_weights(GDNModel&) const {
    throw std::runtime_error("CUDA support is not compiled in");
}

inline void GdnGpuTrainer::download_optimizer_state(GDNModel&) const {
    throw std::runtime_error("CUDA support is not compiled in");
}

#endif // !NGRC_USE_CUDA

} // namespace cuda
} // namespace ngrc
