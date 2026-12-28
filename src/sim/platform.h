// Small portability layer: every kernel is a functor that runs either as a CUDA kernel
// (when compiled by nvcc) or as an OpenMP loop (CPU fallback build, used for testing).
// Only include this from the solver; application code should use solver.h.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "vecmath.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#define NEDO_GPU 1
#define DEV __device__ inline
#else
#include <atomic>
#define NEDO_GPU 0
#define DEV inline
#endif

namespace nedo {

// ---------------------------------------------------------------- atomics
#if NEDO_GPU
DEV void atomicAddF(float* p, float v) { atomicAdd(p, v); }
DEV int atomicAddI(int* p, int v) { return atomicAdd(p, v); }
// Valid for non-negative floats: their bit patterns sort like integers.
DEV void atomicMaxPosF(float* p, float v) { atomicMax(reinterpret_cast<int*>(p), __float_as_int(v)); }
DEV void atomicMinPosF(float* p, float v) { atomicMin(reinterpret_cast<int*>(p), __float_as_int(v)); }
DEV void atomicOrI(int* p, int v) { atomicOr(p, v); }
#else
DEV void atomicAddF(float* p, float v) {
    std::atomic_ref<float> a(*p);
    float old = a.load(std::memory_order_relaxed);
    while (!a.compare_exchange_weak(old, old + v, std::memory_order_relaxed)) {}
}
DEV int atomicAddI(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v, std::memory_order_relaxed); }
DEV void atomicMaxPosF(float* p, float v) {
    std::atomic_ref<float> a(*p);
    float old = a.load(std::memory_order_relaxed);
    while (old < v && !a.compare_exchange_weak(old, v, std::memory_order_relaxed)) {}
}
DEV void atomicMinPosF(float* p, float v) {
    std::atomic_ref<float> a(*p);
    float old = a.load(std::memory_order_relaxed);
    while (old > v && !a.compare_exchange_weak(old, v, std::memory_order_relaxed)) {}
}
DEV void atomicOrI(int* p, int v) { std::atomic_ref<int>(*p).fetch_or(v, std::memory_order_relaxed); }
#endif
DEV void atomicAdd3(vec3* p, vec3 v) {
    atomicAddF(&p->x, v.x);
    atomicAddF(&p->y, v.y);
    atomicAddF(&p->z, v.z);
}

// ---------------------------------------------------------------- error handling
#if NEDO_GPU
inline void cudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(expr) ::nedo::cudaCheck((expr), #expr)
#endif

// ---------------------------------------------------------------- device buffer
template <class T>
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { release(); }

    // Contents are undefined after resize().
    void resize(size_t n) {
        count_ = n;
        if (n <= capacity_) return;
        release();
        count_ = n;
        capacity_ = n;
#if NEDO_GPU
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T)));
#else
        data_ = new T[n];
#endif
    }
    void zero() {
        if (!count_) return;
#if NEDO_GPU
        CUDA_CHECK(cudaMemsetAsync(data_, 0, count_ * sizeof(T)));
#else
        std::memset(static_cast<void*>(data_), 0, count_ * sizeof(T));
#endif
    }
    void upload(const std::vector<T>& v) { resize(v.size()); write(v.data(), v.size()); }
    void write(const T* src, size_t n) {
        if (!n) return;
#if NEDO_GPU
        CUDA_CHECK(cudaMemcpy(data_, src, n * sizeof(T), cudaMemcpyHostToDevice));
#else
        std::memcpy(static_cast<void*>(data_), src, n * sizeof(T));
#endif
    }
    // Waits for all queued GPU work.
    void read(T* dst, size_t n) const {
        if (!n) return;
#if NEDO_GPU
        CUDA_CHECK(cudaMemcpy(dst, data_, n * sizeof(T), cudaMemcpyDeviceToHost));
#else
        std::memcpy(static_cast<void*>(dst), data_, n * sizeof(T));
#endif
    }
    std::vector<T> download() const { std::vector<T> v(count_); read(v.data(), count_); return v; }
    void copyFrom(const Buffer& o) {
        resize(o.count_);
        if (!count_) return;
#if NEDO_GPU
        CUDA_CHECK(cudaMemcpyAsync(data_, o.data_, count_ * sizeof(T), cudaMemcpyDeviceToDevice));
#else
        std::memcpy(static_cast<void*>(data_), o.data_, count_ * sizeof(T));
#endif
    }
    void swap(Buffer& o) {
        std::swap(data_, o.data_); std::swap(count_, o.count_); std::swap(capacity_, o.capacity_);
    }
    T* ptr() const { return data_; }
    int size() const { return static_cast<int>(count_); }

private:
    void release() {
        if (data_) {
#if NEDO_GPU
            cudaFree(data_);
#else
            delete[] data_;
#endif
        }
        data_ = nullptr;
        capacity_ = count_ = 0;
    }
    T* data_ = nullptr;
    size_t count_ = 0, capacity_ = 0;
};

// ---------------------------------------------------------------- launching kernels
#if NEDO_GPU
template <class F>
__global__ void forKernel(F f, int n) {
    int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) f(i);
}
#endif

// Runs f(0) ... f(n-1) in parallel.
template <class F>
void parallelFor(int n, const F& f) {
    if (n <= 0) return;
#if NEDO_GPU
    forKernel<F><<<(n + 255) / 256, 256>>>(f, n);
    CUDA_CHECK(cudaGetLastError());
#else
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) f(i);
#endif
}

// Runs a "block" kernel. F::LANES threads share one F::Shared, and F::PHASES phases run in
// order with a barrier after each. F::Lane holds per-thread variables that outlive a phase.
#if NEDO_GPU
template <int P, class F>
DEV void runPhases(const F& f, int block, int lane, typename F::Shared& s, typename F::Lane& r) {
    if constexpr (P < F::PHASES) {
        f.template phase<P>(block, lane, s, r);
        __syncthreads();
        runPhases<P + 1>(f, block, lane, s, r);
    }
}
template <class F>
__global__ void blockKernel(F f) {
    __shared__ typename F::Shared s;
    typename F::Lane r;
    runPhases<0>(f, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), s, r);
}
#else
template <int P, class F>
void runPhases(const F& f, int block, typename F::Shared& s, typename F::Lane* r) {
    if constexpr (P < F::PHASES) {
        for (int lane = 0; lane < F::LANES; lane++) f.template phase<P>(block, lane, s, r[lane]);
        runPhases<P + 1>(f, block, s, r);
    }
}
#endif

template <class F>
void parallelBlocks(int blocks, const F& f) {
    if (blocks <= 0) return;
#if NEDO_GPU
    blockKernel<F><<<blocks, F::LANES>>>(f);
    CUDA_CHECK(cudaGetLastError());
#else
#pragma omp parallel for schedule(static)
    for (int b = 0; b < blocks; b++) {
        typename F::Shared s;
        typename F::Lane r[F::LANES];
        runPhases<0>(f, b, s, r);
    }
#endif
}

// `scratch` is kept by the caller so that the GPU version does not allocate on every call.
inline void exclusiveScan(const Buffer<int>& in, Buffer<int>& out, Buffer<char>& scratch) {
    out.resize(in.size());
#if NEDO_GPU
    size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in.ptr(), out.ptr(), in.size()));
    scratch.resize(bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch.ptr(), bytes, in.ptr(), out.ptr(), in.size()));
#else
    (void)scratch;
    int sum = 0;
    for (int i = 0; i < in.size(); i++) { int c = in.ptr()[i]; out.ptr()[i] = sum; sum += c; }
#endif
}

}  // namespace nedo
