/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkLatticeDCT.h"

#include "include/core/SkTypes.h"
#include "include/private/base/SkTemplates.h"
#include "src/base/SkVx.h"
#include "src/core/SkRadix2FFT.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

// ---------------- direct (matrix) DCT — fallback for non-pow2 N ------------

void build_dct_matrix(double* C, int N) {
    SkASSERT(C != nullptr);
    SkASSERT(N > 0);
    const double piOverN = kPi / N;
    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    for (int k = 0; k < N; ++k) {
        const double alpha = (k == 0) ? a0 : ak;
        for (int n = 0; n < N; ++n) {
            C[k * N + n] = alpha * std::cos(piOverN * (n + 0.5) * k);
        }
    }
}

void apply_matrix(const double* C, const double* x, double* y, int N) {
    for (int k = 0; k < N; ++k) {
        double s = 0.0;
        for (int n = 0; n < N; ++n) s += C[k * N + n] * x[n];
        y[k] = s;
    }
}

void apply_matrix_T(const double* C, const double* x, double* y, int N) {
    for (int n = 0; n < N; ++n) {
        double s = 0.0;
        for (int k = 0; k < N; ++k) s += C[k * N + n] * x[k];
        y[n] = s;
    }
}

// ---------------- FFT-based DCT (Makhoul, length-N) ------------------------
//
// DCT-II via length-N complex FFT:
//   z[n]      = x[2n]            for n in [0, N/2)
//   z[N-1-n]  = x[2n+1]          for n in [0, N/2)
//   Z         = FFT_N(z)         (z treated as complex with imag = 0)
//   X[k]      = α_k · Re(p_k · Z[k])     where p_k = exp(-iπk/(2N))
//
// DCT-III (inverse):
//   U[k]      = X[k] / α_k                                 (k in [0, N))
//   W[k].re   = U[k]
//   W[k].im   = -U[N - k]                                  (with U[N] = 0)
//   Z[k]      = conj(p_k) · W[k]         = exp(+iπk/(2N)) · W[k]
//   z         = IFFT_N(Z)                                  (real-valued)
//   x[2n]     = z[n]                                       (n in [0, N/2))
//   x[2n+1]   = z[N-1-n]
//
// The FFT twiddles (length N/2) and Makhoul phases p_k (length N) are
// precomputed at the 2D-transform level and shared across all H row +
// W column 1D transforms.

// p_k = exp(-iπk/(2N)) for k = 0..N-1.
void compute_makhoul_phase(int N, SkComplex* p) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(N >= 2);
    SkASSERT(p != nullptr);
    const double base = -kPi / (2.0 * N);
    for (int k = 0; k < N; ++k) {
        const double ang = base * k;
        p[k].re = std::cos(ang);
        p[k].im = std::sin(ang);
    }
}

void fft_dct2_1d(const double* in, double* out, int N,
                 const SkComplex* twiddles,
                 const SkComplex* phase,
                 SkComplex* work /* length N */) {
    SkASSERT(SkIsPow2(N));
    SkASSERT((N & 1) == 0);  // even, follows from pow-2 ≥ 2

    const int half = N >> 1;
    for (int n = 0; n < half; ++n) {
        work[n].re         = in[2 * n];     work[n].im         = 0.0;
        work[N - 1 - n].re = in[2 * n + 1]; work[N - 1 - n].im = 0.0;
    }

    SkRadix2FFTWithTwiddles(work, N, twiddles, kForwardSkFFTDir);

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    for (int k = 0; k < N; ++k) {
        const double pRe = phase[k].re;
        const double pIm = phase[k].im;
        const double re  = pRe * work[k].re - pIm * work[k].im;
        out[k] = ((k == 0) ? a0 : ak) * re;
    }
}

void fft_dct3_1d(const double* in, double* out, int N,
                 const SkComplex* twiddles,
                 const SkComplex* phase,
                 SkComplex* work /* length N */) {
    SkASSERT(SkIsPow2(N));
    SkASSERT((N & 1) == 0);

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    auto U = [&](int k) -> double {
        if (k == 0)        return in[0] / a0;
        if (k >= N)        return 0.0;
        return in[k] / ak;
    };

    // W[k] = U[k] - i · U[N-k];  Z[k] = conj(p_k) · W[k] = (cos+i·sin) · W[k].
    for (int k = 0; k < N; ++k) {
        const double Ure = U(k);
        const double Uim = -U(N - k);
        const double cRe =  phase[k].re;        //  cos(πk/(2N))
        const double cIm = -phase[k].im;        //  sin(πk/(2N))   (negate because phase = e^{-i·...})
        work[k].re = cRe * Ure - cIm * Uim;
        work[k].im = cRe * Uim + cIm * Ure;
    }

    SkRadix2FFTWithTwiddles(work, N, twiddles, kInverseSkFFTDir);

    const int half = N >> 1;
    for (int n = 0; n < half; ++n) {
        out[2 * n]     = work[n].re;
        out[2 * n + 1] = work[N - 1 - n].re;
    }
}

// ---------------- direct path wrappers (own matrix per call) ---------------

void direct_dct2_1d(const double* in, double* out, int N) {
    skia_private::AutoTMalloc<double> C(SkToSizeT(N) * SkToSizeT(N));
    build_dct_matrix(C.get(), N);
    apply_matrix(C.get(), in, out, N);
}

void direct_dct3_1d(const double* in, double* out, int N) {
    skia_private::AutoTMalloc<double> C(SkToSizeT(N) * SkToSizeT(N));
    build_dct_matrix(C.get(), N);
    apply_matrix_T(C.get(), in, out, N);
}

// ---------------- 1D entry points (single-shot, allocates tables) ----------

void dct2_1d(const double* in, double* out, int N) {
    if (!SkIsPow2(N) || N < 2) {
        if (N == 1) { out[0] = in[0]; return; }
        direct_dct2_1d(in, out, N);
        return;
    }
    skia_private::AutoTMalloc<SkComplex> tw(N / 2);
    skia_private::AutoTMalloc<SkComplex> ph(N);
    skia_private::AutoTMalloc<SkComplex> wk(N);
    SkRadix2FFTComputeTwiddles(N, tw.get());
    compute_makhoul_phase(N, ph.get());
    fft_dct2_1d(in, out, N, tw.get(), ph.get(), wk.get());
}

void dct3_1d(const double* in, double* out, int N) {
    if (!SkIsPow2(N) || N < 2) {
        if (N == 1) { out[0] = in[0]; return; }
        direct_dct3_1d(in, out, N);
        return;
    }
    skia_private::AutoTMalloc<SkComplex> tw(N / 2);
    skia_private::AutoTMalloc<SkComplex> ph(N);
    skia_private::AutoTMalloc<SkComplex> wk(N);
    SkRadix2FFTComputeTwiddles(N, tw.get());
    compute_makhoul_phase(N, ph.get());
    fft_dct3_1d(in, out, N, tw.get(), ph.get(), wk.get());
}

// ---------------- 2D dispatch with single-arena scratch + transpose-skip ----
//
// One AutoTMalloc per 2D transform; everything below is sub-allocated from
// it. Two row passes back-to-back (no strided column pass) — the second pass
// operates on a cache-blocked transpose of the first pass's output, then
// another transpose lays the result back into row-major order. Both
// transposes are O(W·H) but cache-friendly (B×B blocks fit in L1).

struct AxisPlan {
    int N;
    SkComplex* tw;          // length N/2 (FFT path)
    SkComplex* ph;          // length N    (FFT path)
    bool       useFFT;
    double*    matrix;      // (N x N)     (direct path)
};

// Round up to alignof(T).
template <typename T>
T* arena_alloc(uint8_t** cursor, size_t n) {
    constexpr size_t kAlign = alignof(T);
    uintptr_t ip = reinterpret_cast<uintptr_t>(*cursor);
    ip = (ip + kAlign - 1) & ~static_cast<uintptr_t>(kAlign - 1);
    T* result = reinterpret_cast<T*>(ip);
    *cursor = reinterpret_cast<uint8_t*>(result + n);
    return result;
}

// Bytes for an axis plan's scratch (twiddles+phase OR matrix).
size_t axis_plan_bytes(int N) {
    if (SkIsPow2(N) && N >= 2) {
        return SkToSizeT(N) / 2 * sizeof(SkComplex)        // tw
             + SkToSizeT(N)     * sizeof(SkComplex)        // ph
             + alignof(SkComplex) * 2;
    }
    return SkToSizeT(N) * SkToSizeT(N) * sizeof(double)
         + alignof(double);
}

size_t total_arena_bytes(int W, int H) {
    return axis_plan_bytes(W)
         + axis_plan_bytes(H)
         + std::max(W, H) * sizeof(SkComplex) + alignof(SkComplex)  // FFT work
         + 2 * SkToSizeT(W) * SkToSizeT(H) * sizeof(double)         // tmp + tmpT
         + alignof(double) * 4;
}

void make_axis_plan(int N, uint8_t** cursor, AxisPlan* plan) {
    plan->N      = N;
    plan->useFFT = SkIsPow2(N) && N >= 2;
    if (plan->useFFT) {
        plan->tw     = arena_alloc<SkComplex>(cursor, N / 2);
        plan->ph     = arena_alloc<SkComplex>(cursor, N);
        plan->matrix = nullptr;
        SkRadix2FFTComputeTwiddles(N, plan->tw);
        compute_makhoul_phase(N, plan->ph);
    } else {
        plan->matrix = arena_alloc<double>(cursor, SkToSizeT(N) * SkToSizeT(N));
        plan->tw = nullptr;
        plan->ph = nullptr;
        build_dct_matrix(plan->matrix, N);
    }
}

void apply_dct2_with_plan(const double* in, double* out, const AxisPlan& plan,
                          SkComplex* work) {
    if (plan.N == 1) { out[0] = in[0]; return; }
    if (plan.useFFT) fft_dct2_1d(in, out, plan.N, plan.tw, plan.ph, work);
    else             apply_matrix(plan.matrix, in, out, plan.N);
}

void apply_dct3_with_plan(const double* in, double* out, const AxisPlan& plan,
                          SkComplex* work) {
    if (plan.N == 1) { out[0] = in[0]; return; }
    if (plan.useFFT) fft_dct3_1d(in, out, plan.N, plan.tw, plan.ph, work);
    else             apply_matrix_T(plan.matrix, in, out, plan.N);
}

// Cache-blocked transpose: dst[x*srcH + y] = src[y*srcW + x].
// B=8 → 8×8 doubles = 512 B = 8 cache lines, fits in L1 with room.
constexpr int kTransposeBlock = 8;

void transpose_blocked(const double* src, double* dst, int srcW, int srcH) {
    SkASSERT(src != dst);
    for (int yo = 0; yo < srcH; yo += kTransposeBlock) {
        const int yE = std::min(yo + kTransposeBlock, srcH);
        for (int xo = 0; xo < srcW; xo += kTransposeBlock) {
            const int xE = std::min(xo + kTransposeBlock, srcW);
            for (int y = yo; y < yE; ++y) {
                const double* sRow = src + y * srcW;
                for (int x = xo; x < xE; ++x) {
                    dst[x * srcH + y] = sRow[x];
                }
            }
        }
    }
}

void transform_2d(const double* in, double* out, int W, int H,
                  bool forward) {
    SkASSERT(in != nullptr && out != nullptr);
    SkASSERT(W > 0 && H > 0);

    // One allocation; sub-allocate everything from it.
    skia_private::AutoTMalloc<uint8_t> arena(total_arena_bytes(W, H));
    uint8_t* cursor = arena.get();

    AxisPlan planW{}, planH{};
    make_axis_plan(W, &cursor, &planW);
    make_axis_plan(H, &cursor, &planH);
    SkComplex* fftWork = arena_alloc<SkComplex>(&cursor, std::max(W, H));
    double*    tmp     = arena_alloc<double>(&cursor, SkToSizeT(W) * SkToSizeT(H));
    double*    tmpT    = arena_alloc<double>(&cursor, SkToSizeT(W) * SkToSizeT(H));

    auto rowOp = forward ? apply_dct2_with_plan : apply_dct3_with_plan;

    // Pass 1: in (W rows) → tmp. Both stride-1.
    for (int y = 0; y < H; ++y) {
        rowOp(in + y * W, tmp + y * W, planW, fftWork);
    }
    // Cache-blocked transpose so pass 2 is also stride-1 on the H axis.
    transpose_blocked(tmp, tmpT, W, H);

    // Pass 2: tmpT (H rows of length-H each, originally columns) → tmp.
    for (int x = 0; x < W; ++x) {
        rowOp(tmpT + x * H, tmp + x * H, planH, fftWork);
    }
    transpose_blocked(tmp, out, H, W);
}

}  // namespace

void SkDCT2_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    dct2_1d(in, out, N);
}

void SkDCT3_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    dct3_1d(in, out, N);
}

void SkDCT2_2d(const double* in, double* out, int W, int H) {
    transform_2d(in, out, W, H, /*forward=*/true);
}

void SkDCT3_2d(const double* in, double* out, int W, int H) {
    transform_2d(in, out, W, H, /*forward=*/false);
}

void SkApplyLatticeHeatKernel(double* dctCoeffs,
                              int W, int H,
                              double sigmaX, double sigmaY) {
    SkASSERT(dctCoeffs != nullptr);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaX >= 0 && sigmaY >= 0);

    // Precompute the per-axis decay tables. Previously the inner k-loop
    // re-evaluated exp(-tx · λ_k^x) on every (l, k) — that's W·H exp calls
    // for an answer that depends only on k. Now we evaluate W + H exp calls
    // total, then the inner loop is just multiplies.
    const double tx = 0.5 * sigmaX * sigmaX;
    const double ty = 0.5 * sigmaY * sigmaY;
    skia_private::AutoTMalloc<double> rowDecay(W);
    skia_private::AutoTMalloc<double> colDecay(H);
    for (int k = 0; k < W; ++k) {
        rowDecay[k] = std::exp(-tx * 2.0 * (1.0 - std::cos(kPi * k / W)));
    }
    for (int l = 0; l < H; ++l) {
        colDecay[l] = std::exp(-ty * 2.0 * (1.0 - std::cos(kPi * l / H)));
    }

    // SIMD inner loop: row[k] *= rowDecay[k] · colDecay[l] for all k.
    using Vec = skvx::Vec<4, double>;
    for (int l = 0; l < H; ++l) {
        const Vec    colV(colDecay[l]);
        double*      row = dctCoeffs + l * W;
        const double cd  = colDecay[l];
        int k = 0;
        for (; k + 4 <= W; k += 4) {
            const Vec v = Vec::Load(row + k);
            const Vec d = Vec::Load(rowDecay.get() + k);
            (v * d * colV).store(row + k);
        }
        for (; k < W; ++k) row[k] *= rowDecay[k] * cd;
    }
}
