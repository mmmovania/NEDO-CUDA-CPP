// NeDO's LearnedOptimizer(width=96, depth=1): pretrained graph network, inference only.
// Mirrors nedo/nn/network.py from https://github.com/zhojyu/nedo (Apache-2.0).
#pragma once
#include "platform.h"

namespace nedo {

constexpr int W = 96;                 // network width
constexpr int NUM_WEIGHTS = 113574;
constexpr float LN_EPS = 1e-5f;
constexpr float F32_TINY = 1.1754943508222875e-38f;
constexpr float MIN_LOG_SCALE = -20.0f;

// Offsets into the flat weight array, in PyTorch state_dict order.
namespace off {
enum : int {
    ENC0_W = 0, ENC0_B = 864, ENC2_W = 960, ENC2_B = 10176, NORM1_W = 10272, NORM1_B = 10368,
    PROJ_W = 10464, PROJ_B = 19680, NORM2_W = 19776, NORM2_B = 19872,
    MLP0_W = 19968, MLP0_B = 56832, MLP2_W = 57216, MLP2_B = 94080,
    OUTN_W = 94176, OUTN_B = 94272, DIR0_W = 94368, DIR0_B = 103584, DIR2_W = 103680, DIR2_B = 103968,
    SCALE0_W = 103971, SCALE0_B = 113187, SCALE2_W = 113283, SCALE2_B = 113571
};
}

// PyTorch stores Linear weights as [out][in]. The GPU build stores them as [in][out] so that
// the 96 threads of a block read consecutive floats; the CPU build keeps the original order.
inline std::vector<float> arrangeWeights(const std::vector<float>& src) {
    std::vector<float> dst = src;
    if (!NEDO_GPU) return dst;
    struct L { int w, in, out; };
    const L layers[] = {{off::ENC0_W, 9, W},      {off::ENC2_W, W, W},     {off::PROJ_W, W, W}, {off::MLP0_W, W, 4 * W},
                        {off::MLP2_W, 4 * W, W},  {off::DIR0_W, W, W},     {off::DIR2_W, W, 3}, {off::SCALE0_W, W, W},
                        {off::SCALE2_W, W, 3}};
    for (const L& l : layers)
        for (int o = 0; o < l.out; o++)
            for (int i = 0; i < l.in; i++) dst[l.w + i * l.out + o] = src[l.w + o * l.in + i];
    return dst;
}

HD float softClip(float x) { return 10.0f * tanhf(x * 0.1f); }
HD float silu(float x) { return x / (1.0f + expf(-x)); }
HD float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

// ---- 1. Per-group RMS of the free-vertex gradients (scaled by the peak to avoid overflow)
struct GroupStats { float peak, sumSq, rms; int freeCount, vertCount; };

struct NetPeak {
    const vec3* grad; const uint8_t* pinned; const int* group; vec3* raw; GroupStats* stats;
    DEV void operator()(int i) const {
        GroupStats& s = stats[group[i]];
        atomicAddI(&s.vertCount, 1);
        vec3 g = grad[i];
        bool finite = maxAbs(g) < 1e30f;   // false for NaN too
        if (pinned[i] || !finite) { raw[i] = v3(0.0f); return; }
        raw[i] = g;
        atomicAddI(&s.freeCount, 1);
        atomicMaxPosF(&s.peak, maxAbs(g));
    }
};
struct NetSquares {
    const vec3* raw; const uint8_t* pinned; const int* group; GroupStats* stats;
    DEV void operator()(int i) const {
        if (pinned[i]) return;
        GroupStats& s = stats[group[i]];
        vec3 g = raw[i] / (s.peak > 0.0f ? s.peak : 1.0f);
        atomicAddF(&s.sumSq, dot(g, g));
    }
};
struct NetRms {
    GroupStats* stats;
    DEV void operator()(int g) const {
        GroupStats& s = stats[g];
        float mean = fmax2(s.sumSq / fmax2(3.0f * s.freeCount, 1.0f), F32_TINY);
        s.rms = fmax2(s.peak * sqrtf(mean), F32_TINY);
    }
};

// ---- 2. Dense layers. One block = 96 threads handling TILE vertices.
constexpr int TILE = 4;
struct NetShared { float x[TILE][4 * W]; };
struct NetLane { float r[TILE]; float t[TILE]; float m[TILE][4]; };

// Each thread computes output channel `out` for all TILE vertices.
DEV void dense(const float* w, int weight, int bias, int in, int outDim, int out, const NetShared& s, float y[TILE]) {
#if NEDO_GPU
    for (int t = 0; t < TILE; t++) y[t] = w[bias + out];
    const float* row = w + weight + out;
    for (int j = 0; j < in; j++) {
        float c = row[j * outDim];
        for (int t = 0; t < TILE; t++) y[t] += c * s.x[t][j];
    }
#else
    const float* row = w + weight + out * in;
    for (int t = 0; t < TILE; t++) {
        float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
        for (int j = 0; j < in; j++) sum += row[j] * s.x[t][j];
        y[t] = sum + w[bias + out];
    }
    (void)outDim;
#endif
}
// Position of the weight from input `i` to output `o`.
HD int weightAt(int base, int i, int o, int in, int out) { return NEDO_GPU ? base + i * out + o : base + o * in + i; }
DEV void layerNorm(const float* w, int gamma, int beta, int k, const NetShared& s, float y[TILE]) {
    for (int t = 0; t < TILE; t++) {
        float mean = 0.0f, var = 0.0f;
#if !NEDO_GPU
#pragma omp simd reduction(+ : mean)
#endif
        for (int j = 0; j < W; j++) mean += s.x[t][j];
        mean *= 1.0f / W;
#if !NEDO_GPU
#pragma omp simd reduction(+ : var)
#endif
        for (int j = 0; j < W; j++) { float d = s.x[t][j] - mean; var += d * d; }
        y[t] = (s.x[t][k] - mean) / sqrtf(var * (1.0f / W) + LN_EPS) * w[gamma + k] + w[beta + k];
    }
}

struct NetEncode {
    static constexpr int LANES = W, PHASES = 5;
    using Shared = NetShared; using Lane = NetLane;
    const float* w; int n;
    const vec3 *raw, *lastGrad, *lastUpdate; const uint8_t* pinned; const int* group;
    const GroupStats* stats; const vec3* logScale;
    float* h0;   // [n][96] encoder output

    template <int P>
    DEV void phase(int block, int k, Shared& s, Lane& l) const {
        const int base = block * TILE;
        if constexpr (P == 0) {                       // 9 normalized input features per vertex
            if (k < TILE) {
                float* f = s.x[k];
                int i = base + k;
                if (i >= n) { for (int c = 0; c < 9; c++) f[c] = 0.0f; return; }
                float rms = stats[group[i]].rms;
                vec3 ls = logScale[group[i]];
                vec3 g = raw[i];
                vec3 lg = pinned[i] ? v3(0.0f) : lastGrad[i];
                vec3 lu = pinned[i] ? v3(0.0f) : lastUpdate[i];
                f[0] = softClip(g.x / rms);  f[1] = softClip(g.y / rms);  f[2] = softClip(g.z / rms);
                f[3] = softClip(lg.x / rms); f[4] = softClip(lg.y / rms); f[5] = softClip(lg.z / rms);
                f[6] = softClip(lu.x / fmax2(expf(ls.x), F32_TINY));
                f[7] = softClip(lu.y / fmax2(expf(ls.y), F32_TINY));
                f[8] = softClip(lu.z / fmax2(expf(ls.z), F32_TINY));
            }
        } else if constexpr (P == 1) {
            dense(w, off::ENC0_W, off::ENC0_B, 9, W, k, s, l.r);
        } else if constexpr (P == 2) {
            for (int t = 0; t < TILE; t++) s.x[t][k] = silu(l.r[t]);
        } else if constexpr (P == 3) {
            dense(w, off::ENC2_W, off::ENC2_B, W, W, k, s, l.r);
        } else {

            for (int t = 0; t < TILE; t++) if (base + t < n) h0[(base + t) * W + k] = l.r[t];
        }
    }
};

struct NetNorm {
    static constexpr int LANES = W, PHASES = 2;
    using Shared = NetShared; using Lane = NetLane;
    const float* w; int n; const float* h0; float* h1;
    template <int P>
    DEV void phase(int block, int k, Shared& s, Lane& l) const {
        const int base = block * TILE;
        if constexpr (P == 0) {
            for (int t = 0; t < TILE; t++) s.x[t][k] = base + t < n ? h0[(base + t) * W + k] : 0.0f;
        } else {
            layerNorm(w, off::NORM1_W, off::NORM1_B, k, s, l.t);
            for (int t = 0; t < TILE; t++) if (base + t < n) h1[(base + t) * W + k] = l.t[t];
        }
    }
};

struct NetMessage {
    static constexpr int LANES = W, PHASES = 14;
    using Shared = NetShared; using Lane = NetLane;
    const float* w; int n; const float *h0, *h1; const int *row, *col; const int* group;
    float* pool; vec3* direction;

    DEV void store(Shared& s, int k, const float y[TILE]) const { for (int t = 0; t < TILE; t++) s.x[t][k] = y[t]; }

    template <int P>
    DEV void phase(int block, int k, Shared& s, Lane& l) const {
        const int base = block * TILE;
        if constexpr (P == 0) {                       // mean over mesh neighbours (and itself)
            for (int t = 0; t < TILE; t++) {
                int i = base + t;
                float sum = 0.0f;
                if (i < n) {
                    for (int e = row[i]; e < row[i + 1]; e++) sum += h1[col[e] * W + k];
                    sum /= static_cast<float>(row[i + 1] - row[i]);
                }
                s.x[t][k] = sum;
            }
        } else if constexpr (P == 1) {
            dense(w, off::PROJ_W, off::PROJ_B, W, W, k, s, l.r);
            for (int t = 0; t < TILE; t++) if (base + t < n) l.r[t] += h0[(base + t) * W + k];
        } else if constexpr (P == 2) { store(s, k, l.r);
        } else if constexpr (P == 3) { layerNorm(w, off::NORM2_W, off::NORM2_B, k, s, l.t);
        } else if constexpr (P == 4) { store(s, k, l.t);
        } else if constexpr (P == 5) {
            for (int q = 0; q < 4; q++) {
                dense(w, off::MLP0_W, off::MLP0_B, W, 4 * W, k + q * W, s, l.t);
                for (int t = 0; t < TILE; t++) l.m[t][q] = gelu(l.t[t]);
            }
        } else if constexpr (P == 6) {
            for (int q = 0; q < 4; q++) for (int t = 0; t < TILE; t++) s.x[t][k + q * W] = l.m[t][q];
        } else if constexpr (P == 7) {
            dense(w, off::MLP2_W, off::MLP2_B, 4 * W, W, k, s, l.t);
            for (int t = 0; t < TILE; t++) l.r[t] += l.t[t];
        } else if constexpr (P == 8) { store(s, k, l.r);
        } else if constexpr (P == 9) { layerNorm(w, off::OUTN_W, off::OUTN_B, k, s, l.t);
        } else if constexpr (P == 10) {               // also accumulate the per-group mean
            store(s, k, l.t);
            int t = 0;
            while (t < TILE && base + t < n) {
                int g = group[base + t];
                float sum = 0.0f;
                for (; t < TILE && base + t < n && group[base + t] == g; t++) sum += l.t[t];
                atomicAddF(&pool[g * W + k], sum);
            }
        } else if constexpr (P == 11) { dense(w, off::DIR0_W, off::DIR0_B, W, W, k, s, l.r);
        } else if constexpr (P == 12) { for (int t = 0; t < TILE; t++) s.x[t][k] = silu(l.r[t]);
        } else {
            if (k < 3) {
                dense(w, off::DIR2_W, off::DIR2_B, W, 3, k, s, l.r);
                for (int t = 0; t < TILE; t++) if (base + t < n) (&direction[base + t].x)[k] = tanhf(l.r[t]);
            }
        }
    }
};

// ---- 3. One block per group: update the learned step size
struct NetScale {
    static constexpr int LANES = W, PHASES = 4;
    struct Shared { float x[W]; };
    struct Lane { float r; };
    const float* w; const float* pool; const GroupStats* stats; vec3* logScale;
    template <int P>
    DEV void phase(int g, int k, Shared& s, Lane& l) const {
        if constexpr (P == 0) {
            s.x[k] = pool[g * W + k] / static_cast<float>(imax2(stats[g].vertCount, 1));
        } else if constexpr (P == 1) {
            l.r = w[off::SCALE0_B + k];
            for (int j = 0; j < W; j++) l.r += w[weightAt(off::SCALE0_W, j, k, W, W)] * s.x[j];
        } else if constexpr (P == 2) {
            s.x[k] = silu(l.r);
        } else if (k < 3) {
            float z = w[off::SCALE2_B + k];
            for (int j = 0; j < W; j++) z += w[weightAt(off::SCALE2_W, j, k, W, 3)] * s.x[j];
            float& ls = (&logScale[g].x)[k];
            ls = fmax2(ls + 2.0f * tanhf(0.5f * z) - 1.0f, MIN_LOG_SCALE);
        }
    }
};

}  // namespace nedo
