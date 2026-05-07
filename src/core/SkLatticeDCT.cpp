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

// ---------------- FFT-based DCT (Makhoul + real-input FFT) -----------------
//
// Design: real-input length-N FFT via length-(N/2) complex FFT. Halves the
// FFT length once again on top of the prior length-N Makhoul reduction.
//
// For DCT-II of length N:
//   z[n]      = x[2n]            for n in [0, N/2)
//   z[N-1-n]  = x[2n+1]          for n in [0, N/2)
//   y[m]      = z[2m] + i z[2m+1]                               (length N/2)
//   Y         = FFT_{N/2}(y)
//   X_e[k]    = (Y[k] + conj(Y[(N/2-k) mod (N/2)])) / 2          (length N/2)
//   X_o[k]    = -i (Y[k] - conj(Y[(N/2-k) mod (N/2)])) / 2       (length N/2)
//   Z[k]      = X_e[k] + W_N^k · X_o[k]                          for k in [0, N/2)
//   Z[N/2]    = X_e[0] - X_o[0]                                  (real)
//   Z[N - k]  = conj(Z[k])                                       (Hermitian)
//   X_dct[k]  = α_k · Re(p_k · Z[k])    where p_k = exp(-iπk/(2N))
//
// We compute Z only at k = 0..N/2 (the upper half follows by symmetry); for
// the DCT phase correction at k > N/2 we use the Hermitian identity to
// derive the value from Z[N - k]:
//   Re(p_k · Z[k]) = -Im(p_{N-k} · Z[N-k])    for k in (N/2, N).
//
// DCT-III (inverse) reverses the chain.

// Precompute split factors W_N^k = exp(-i 2π k/N) for k = 0..N/2-1.
void compute_split_twiddles(int N, double* splitRe, double* splitIm) {
    SkASSERT(SkIsPow2(N) && N >= 4);
    const double base = -2.0 * kPi / N;
    for (int k = 0; k < N / 2; ++k) {
        const double ang = base * k;
        splitRe[k] = std::cos(ang);
        splitIm[k] = std::sin(ang);
    }
}

// Precompute Makhoul phase p_k = exp(-iπk/(2N)) for k = 0..N/2.
// (Only the first half-plus-one is used; the rest follow by Hermitian symmetry.)
void compute_makhoul_phase(int N, double* phRe, double* phIm) {
    SkASSERT(N >= 2);
    SkASSERT(phRe != nullptr && phIm != nullptr);
    const double base = -kPi / (2.0 * N);
    for (int k = 0; k <= N / 2; ++k) {
        const double ang = base * k;
        phRe[k] = std::cos(ang);
        phIm[k] = std::sin(ang);
    }
}

struct AxisPlan {
    int       N;
    bool      useFFT;
    // FFT path tables.
    double*   halfTwRe;     // length N/4 — twiddles for length-N/2 FFT
    double*   halfTwIm;
    double*   splitTwRe;    // length N/2 — W_N^k for k = 0..N/2-1
    double*   splitTwIm;
    double*   phRe;         // length N/2 + 1 — Makhoul phase
    double*   phIm;
    // Direct path matrix (fallback for non-pow-2 N).
    double*   matrix;
};

// Length-N real-input FFT via length-(N/2) complex FFT (forward direction).
//   in:      length-N real input
//   workRe, workIm:    length-(N/2) scratch (also holds the half-length FFT result mid-call)
//   outRe, outIm:      length-(N/2)+1 — the conjugate-symmetric DFT
void fft_real_forward(const double* in, int N,
                      double* outRe, double* outIm,
                      double* workRe, double* workIm,
                      const AxisPlan& plan) {
    SkASSERT(SkIsPow2(N) && N >= 4);
    const int half = N / 2;
    for (int m = 0; m < half; ++m) {
        workRe[m] = in[2 * m];
        workIm[m] = in[2 * m + 1];
    }
    SkRadix2FFTWithTwiddles(workRe, workIm, half,
                            plan.halfTwRe, plan.halfTwIm,
                            kForwardSkFFTDir);

    const int mask = half - 1;  // half is a power of 2
    for (int k = 0; k < half; ++k) {
        const int km = (half - k) & mask;
        const double yRe  = workRe[k];
        const double yIm  = workIm[k];
        const double ymRe = workRe[km];
        const double ymIm = workIm[km];
        const double eRe  = 0.5 * (yRe + ymRe);
        const double eIm  = 0.5 * (yIm - ymIm);
        const double oRe  = 0.5 * (yIm + ymIm);
        const double oIm  = -0.5 * (yRe - ymRe);
        const double wRe  = plan.splitTwRe[k];
        const double wIm  = plan.splitTwIm[k];
        const double woRe = wRe * oRe - wIm * oIm;
        const double woIm = wRe * oIm + wIm * oRe;
        outRe[k] = eRe + woRe;
        outIm[k] = eIm + woIm;
    }
    // Nyquist (k = N/2): real-valued.
    outRe[half] = workRe[0] - workIm[0];
    outIm[half] = 0.0;
}

// Length-N real-output IFFT given length-(N/2)+1 conjugate-symmetric input.
void fft_real_inverse(const double* inRe, const double* inIm, int N,
                      double* out,
                      double* workRe, double* workIm,
                      const AxisPlan& plan) {
    SkASSERT(SkIsPow2(N) && N >= 4);
    const int half = N / 2;
    const int mask = half - 1;

    for (int k = 0; k < half; ++k) {
        const int km = (half - k) & mask;
        double xmRe, xmIm;
        if (k == 0) {
            xmRe = inRe[half];   // Nyquist
            xmIm = inIm[half];
        } else {
            xmRe =  inRe[km];
            xmIm = -inIm[km];    // conj(X[N/2 - k])
        }
        const double eRe = 0.5 * (inRe[k] + xmRe);
        const double eIm = 0.5 * (inIm[k] + xmIm);
        const double dRe = 0.5 * (inRe[k] - xmRe);
        const double dIm = 0.5 * (inIm[k] - xmIm);
        // X_o[k] = (X[k] - conj(X[N/2-k])) / (2 W_N^k) = (dRe + i dIm) · conj(W_N^k)
        // conj(W_N^k) = (splitTwRe[k], -splitTwIm[k])
        const double oRe = dRe *  plan.splitTwRe[k] + dIm *  plan.splitTwIm[k];
        const double oIm = dIm *  plan.splitTwRe[k] - dRe *  plan.splitTwIm[k];
        // Y[k] = X_e[k] + i X_o[k]
        workRe[k] = eRe - oIm;
        workIm[k] = eIm + oRe;
    }

    SkRadix2FFTWithTwiddles(workRe, workIm, half,
                            plan.halfTwRe, plan.halfTwIm,
                            kInverseSkFFTDir);

    for (int m = 0; m < half; ++m) {
        out[2 * m]     = workRe[m];
        out[2 * m + 1] = workIm[m];
    }
}

// DCT-II (forward) using the real-input FFT.
void fft_dct2_1d(const double* in, double* out, int N,
                 const AxisPlan& plan,
                 double* zRe, double* zIm,        // length N/2 + 1: real DFT of permuted z
                 double* workRe, double* workIm,  // length N/2: FFT scratch
                 double* permuted                 // length N: Makhoul-permuted real input
                 ) {
    SkASSERT(SkIsPow2(N) && N >= 4);
    const int half = N >> 1;
    for (int n = 0; n < half; ++n) {
        permuted[n]         = in[2 * n];
        permuted[N - 1 - n] = in[2 * n + 1];
    }

    fft_real_forward(permuted, N, zRe, zIm, workRe, workIm, plan);

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    // k = 0..half: direct.
    for (int k = 0; k <= half; ++k) {
        const double pRe = plan.phRe[k];
        const double pIm = plan.phIm[k];
        const double re  = pRe * zRe[k] - pIm * zIm[k];
        out[k] = ((k == 0) ? a0 : ak) * re;
    }
    // k > half: use Hermitian identity. Re(p_k · Z[k]) = -Im(p_{N-k} · Z[N-k]).
    for (int k = half + 1; k < N; ++k) {
        const int j = N - k;  // 0 < j < half
        const double pRe = plan.phRe[j];
        const double pIm = plan.phIm[j];
        // p_{N-k} = p_j; Z[N-k] = Z[j]; we want -Im(p_j · Z[j]).
        const double im = pRe * zIm[j] + pIm * zRe[j];
        out[k] = ak * (-im);
    }
}

// DCT-III (inverse).
void fft_dct3_1d(const double* in, double* out, int N,
                 const AxisPlan& plan,
                 double* zRe, double* zIm,
                 double* workRe, double* workIm,
                 double* permuted
                 ) {
    SkASSERT(SkIsPow2(N) && N >= 4);
    const int half = N >> 1;

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    auto U = [&](int k) -> double {
        if (k == 0) return in[0] / a0;
        if (k >= N) return 0.0;
        return in[k] / ak;
    };

    // Build Z[k] for k = 0..half using the inverse Makhoul:
    //   W[k] = U[k] - i U[N - k]
    //   Z[k] = exp(+iπk/(2N)) · W[k] = conj(p_k) · W[k]
    // Let α = πk/(2N), so p_k = cos α − i sin α and conj(p_k) = cos α + i sin α.
    //   (cos α + i sin α)(U[k] − i U[N-k])
    //     = cos α · U[k] + sin α · U[N-k]
    //       + i (sin α · U[k] − cos α · U[N-k])
    // With phRe[k] = cos α and phIm[k] = -sin α (the table stores p_k, not conj),
    //   zRe[k] =  phRe · U[k] − phIm · U[N-k]
    //   zIm[k] = -phIm · U[k] − phRe · U[N-k]
    for (int k = 0; k <= half; ++k) {
        const double Uk  = U(k);
        const double UnK = U(N - k);
        const double pRe = plan.phRe[k];
        const double pIm = plan.phIm[k];
        zRe[k] =  pRe * Uk  - pIm * UnK;
        zIm[k] = -pIm * Uk  - pRe * UnK;
    }
    // Nyquist must be real for inverse-real-FFT.
    zIm[half] = 0.0;

    fft_real_inverse(zRe, zIm, N, permuted, workRe, workIm, plan);

    // Unpermute: x[2n] = permuted[n], x[2n+1] = permuted[N-1-n].
    for (int n = 0; n < half; ++n) {
        out[2 * n]     = permuted[n];
        out[2 * n + 1] = permuted[N - 1 - n];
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

// ---------------- 1D entry points (single-shot, allocates everything) ------

void dct2_1d_singleshot(const double* in, double* out, int N) {
    if (!SkIsPow2(N) || N < 4) {
        if (N == 1) { out[0] = in[0]; return; }
        if (N == 2) {
            // Length-2 DCT-II by hand.
            const double a0 = std::sqrt(0.5);
            const double a1 = 1.0;
            out[0] = a0 * (in[0] + in[1]);
            out[1] = a1 * std::cos(kPi * 0.25) * (in[0] - in[1]);
            return;
        }
        direct_dct2_1d(in, out, N);
        return;
    }
    AxisPlan plan{};
    plan.N = N; plan.useFFT = true;
    skia_private::AutoTMalloc<double> halfTwRe(N / 4), halfTwIm(N / 4);
    skia_private::AutoTMalloc<double> splitRe(N / 2), splitIm(N / 2);
    skia_private::AutoTMalloc<double> phRe(N / 2 + 1), phIm(N / 2 + 1);
    skia_private::AutoTMalloc<double> zRe(N / 2 + 1), zIm(N / 2 + 1);
    skia_private::AutoTMalloc<double> workRe(N / 2), workIm(N / 2);
    skia_private::AutoTMalloc<double> permuted(N);
    SkRadix2FFTComputeTwiddles(N / 2, halfTwRe.get(), halfTwIm.get());
    compute_split_twiddles(N, splitRe.get(), splitIm.get());
    compute_makhoul_phase(N, phRe.get(), phIm.get());
    plan.halfTwRe = halfTwRe.get();   plan.halfTwIm = halfTwIm.get();
    plan.splitTwRe = splitRe.get();   plan.splitTwIm = splitIm.get();
    plan.phRe = phRe.get();           plan.phIm = phIm.get();
    fft_dct2_1d(in, out, N, plan,
                zRe.get(), zIm.get(), workRe.get(), workIm.get(), permuted.get());
}

void dct3_1d_singleshot(const double* in, double* out, int N) {
    if (!SkIsPow2(N) || N < 4) {
        if (N == 1) { out[0] = in[0]; return; }
        if (N == 2) {
            // Inverse of length-2 DCT-II.
            const double a0 = std::sqrt(0.5);
            const double a1 = 1.0;
            const double s = in[0] / a0;
            const double d = in[1] / (a1 * std::cos(kPi * 0.25));
            out[0] = 0.5 * (s + d);
            out[1] = 0.5 * (s - d);
            return;
        }
        direct_dct3_1d(in, out, N);
        return;
    }
    AxisPlan plan{};
    plan.N = N; plan.useFFT = true;
    skia_private::AutoTMalloc<double> halfTwRe(N / 4), halfTwIm(N / 4);
    skia_private::AutoTMalloc<double> splitRe(N / 2), splitIm(N / 2);
    skia_private::AutoTMalloc<double> phRe(N / 2 + 1), phIm(N / 2 + 1);
    skia_private::AutoTMalloc<double> zRe(N / 2 + 1), zIm(N / 2 + 1);
    skia_private::AutoTMalloc<double> workRe(N / 2), workIm(N / 2);
    skia_private::AutoTMalloc<double> permuted(N);
    SkRadix2FFTComputeTwiddles(N / 2, halfTwRe.get(), halfTwIm.get());
    compute_split_twiddles(N, splitRe.get(), splitIm.get());
    compute_makhoul_phase(N, phRe.get(), phIm.get());
    plan.halfTwRe = halfTwRe.get();   plan.halfTwIm = halfTwIm.get();
    plan.splitTwRe = splitRe.get();   plan.splitTwIm = splitIm.get();
    plan.phRe = phRe.get();           plan.phIm = phIm.get();
    fft_dct3_1d(in, out, N, plan,
                zRe.get(), zIm.get(), workRe.get(), workIm.get(), permuted.get());
}

// ---------------- 2D dispatch with single-arena scratch + transpose-skip ---

template <typename T>
T* arena_alloc(uint8_t** cursor, size_t n) {
    constexpr size_t kAlign = alignof(T);
    uintptr_t ip = reinterpret_cast<uintptr_t>(*cursor);
    ip = (ip + kAlign - 1) & ~static_cast<uintptr_t>(kAlign - 1);
    T* result = reinterpret_cast<T*>(ip);
    *cursor = reinterpret_cast<uint8_t*>(result + n);
    return result;
}

size_t axis_plan_bytes(int N) {
    if (SkIsPow2(N) && N >= 4) {
        return SkToSizeT(N) / 4 * sizeof(double) * 2          // halfTw re+im
             + SkToSizeT(N) / 2 * sizeof(double) * 2          // splitTw re+im
             + (SkToSizeT(N) / 2 + 1) * sizeof(double) * 2    // phase re+im
             + alignof(double) * 6;
    }
    return SkToSizeT(N) * SkToSizeT(N) * sizeof(double)       // matrix
         + alignof(double);
}

size_t total_arena_bytes(int W, int H) {
    const int maxN = std::max(W, H);
    return axis_plan_bytes(W)
         + axis_plan_bytes(H)
         // Per-1D-call working buffers (max-N sized, reused across all 1D ops).
         + (SkToSizeT(maxN) / 2 + 1) * sizeof(double) * 2     // zRe, zIm
         + SkToSizeT(maxN) / 2       * sizeof(double) * 2     // workRe, workIm
         + SkToSizeT(maxN)           * sizeof(double)         // permuted
         + 2 * SkToSizeT(W) * SkToSizeT(H) * sizeof(double)   // tmp + tmpT
         + alignof(double) * 8;
}

void make_axis_plan(int N, uint8_t** cursor, AxisPlan* plan) {
    plan->N      = N;
    plan->useFFT = SkIsPow2(N) && N >= 4;
    if (plan->useFFT) {
        plan->halfTwRe  = arena_alloc<double>(cursor, N / 4);
        plan->halfTwIm  = arena_alloc<double>(cursor, N / 4);
        plan->splitTwRe = arena_alloc<double>(cursor, N / 2);
        plan->splitTwIm = arena_alloc<double>(cursor, N / 2);
        plan->phRe      = arena_alloc<double>(cursor, N / 2 + 1);
        plan->phIm      = arena_alloc<double>(cursor, N / 2 + 1);
        plan->matrix    = nullptr;
        SkRadix2FFTComputeTwiddles(N / 2, plan->halfTwRe, plan->halfTwIm);
        compute_split_twiddles(N, plan->splitTwRe, plan->splitTwIm);
        compute_makhoul_phase(N, plan->phRe, plan->phIm);
    } else {
        plan->matrix = arena_alloc<double>(cursor, SkToSizeT(N) * SkToSizeT(N));
        plan->halfTwRe = plan->halfTwIm = nullptr;
        plan->splitTwRe = plan->splitTwIm = nullptr;
        plan->phRe = plan->phIm = nullptr;
        build_dct_matrix(plan->matrix, N);
    }
}

void apply_dct2_with_plan(const double* in, double* out, const AxisPlan& plan,
                          double* zRe, double* zIm,
                          double* workRe, double* workIm,
                          double* permuted) {
    if (plan.N == 1) { out[0] = in[0]; return; }
    if (plan.N == 2) {
        const double a0 = std::sqrt(0.5);
        out[0] = a0 * (in[0] + in[1]);
        out[1] = std::cos(kPi * 0.25) * (in[0] - in[1]);
        return;
    }
    if (plan.useFFT) {
        fft_dct2_1d(in, out, plan.N, plan, zRe, zIm, workRe, workIm, permuted);
    } else {
        apply_matrix(plan.matrix, in, out, plan.N);
    }
}

void apply_dct3_with_plan(const double* in, double* out, const AxisPlan& plan,
                          double* zRe, double* zIm,
                          double* workRe, double* workIm,
                          double* permuted) {
    if (plan.N == 1) { out[0] = in[0]; return; }
    if (plan.N == 2) {
        const double a0 = std::sqrt(0.5);
        const double s = in[0] / a0;
        const double d = in[1] / std::cos(kPi * 0.25);
        out[0] = 0.5 * (s + d);
        out[1] = 0.5 * (s - d);
        return;
    }
    if (plan.useFFT) {
        fft_dct3_1d(in, out, plan.N, plan, zRe, zIm, workRe, workIm, permuted);
    } else {
        apply_matrix_T(plan.matrix, in, out, plan.N);
    }
}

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

void transform_2d(const double* in, double* out, int W, int H, bool forward) {
    SkASSERT(in != nullptr && out != nullptr);
    SkASSERT(W > 0 && H > 0);

    skia_private::AutoTMalloc<uint8_t> arena(total_arena_bytes(W, H));
    uint8_t* cursor = arena.get();

    AxisPlan planW{}, planH{};
    make_axis_plan(W, &cursor, &planW);
    make_axis_plan(H, &cursor, &planH);

    const int maxN = std::max(W, H);
    double* zRe      = arena_alloc<double>(&cursor, maxN / 2 + 1);
    double* zIm      = arena_alloc<double>(&cursor, maxN / 2 + 1);
    double* workRe   = arena_alloc<double>(&cursor, maxN / 2);
    double* workIm   = arena_alloc<double>(&cursor, maxN / 2);
    double* permuted = arena_alloc<double>(&cursor, maxN);
    double* tmp      = arena_alloc<double>(&cursor, SkToSizeT(W) * SkToSizeT(H));
    double* tmpT     = arena_alloc<double>(&cursor, SkToSizeT(W) * SkToSizeT(H));

    auto rowOp = forward ? apply_dct2_with_plan : apply_dct3_with_plan;

    for (int y = 0; y < H; ++y) {
        rowOp(in + y * W, tmp + y * W, planW, zRe, zIm, workRe, workIm, permuted);
    }
    transpose_blocked(tmp, tmpT, W, H);
    for (int x = 0; x < W; ++x) {
        rowOp(tmpT + x * H, tmp + x * H, planH, zRe, zIm, workRe, workIm, permuted);
    }
    transpose_blocked(tmp, out, H, W);
}

}  // namespace

void SkDCT2_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    dct2_1d_singleshot(in, out, N);
}

void SkDCT3_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    dct3_1d_singleshot(in, out, N);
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
