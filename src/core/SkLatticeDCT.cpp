/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkLatticeDCT.h"

#include "include/core/SkTypes.h"
#include "include/private/base/SkTemplates.h"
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

// ---------------- 2D dispatch with hoisted tables --------------------------
//
// Precompute the FFT twiddles and Makhoul phase tables for W and H once
// per 2D transform, then reuse across the H row + W column 1D operations.

struct AxisPlan {
    int N;
    SkComplex* tw;          // length N/2 (or null when direct path)
    SkComplex* ph;          // length N
    bool       useFFT;
    double*    matrix;      // (N x N) when direct path
};

void make_axis_plan(int N,
                    skia_private::AutoTMalloc<SkComplex>& twHolder,
                    skia_private::AutoTMalloc<SkComplex>& phHolder,
                    skia_private::AutoTMalloc<double>&    mxHolder,
                    AxisPlan* plan) {
    plan->N      = N;
    plan->useFFT = SkIsPow2(N) && N >= 2;
    if (plan->useFFT) {
        twHolder.reset(N / 2);
        phHolder.reset(N);
        SkRadix2FFTComputeTwiddles(N, twHolder.get());
        compute_makhoul_phase(N, phHolder.get());
        plan->tw = twHolder.get();
        plan->ph = phHolder.get();
        plan->matrix = nullptr;
    } else {
        mxHolder.reset(SkToSizeT(N) * SkToSizeT(N));
        build_dct_matrix(mxHolder.get(), N);
        plan->matrix = mxHolder.get();
        plan->tw = nullptr;
        plan->ph = nullptr;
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

void transform_2d(const double* in, double* out, int W, int H,
                  bool forward) {
    SkASSERT(in != nullptr && out != nullptr);
    SkASSERT(W > 0 && H > 0);

    skia_private::AutoTMalloc<SkComplex> twW, twH, phW, phH;
    skia_private::AutoTMalloc<double>    mxW, mxH;
    AxisPlan planW{}, planH{};
    make_axis_plan(W, twW, phW, mxW, &planW);
    make_axis_plan(H, twH, phH, mxH, &planH);

    skia_private::AutoTMalloc<double>    tmp(SkToSizeT(W) * SkToSizeT(H));
    skia_private::AutoTMalloc<double>    col(2 * std::max(W, H));
    skia_private::AutoTMalloc<SkComplex> work(std::max(W, H));
    double* colIn  = col.get();
    double* colOut = col.get() + std::max(W, H);

    auto rowOp = forward ? apply_dct2_with_plan : apply_dct3_with_plan;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) colIn[x] = in[y * W + x];
        rowOp(colIn, colOut, planW, work.get());
        for (int x = 0; x < W; ++x) tmp[y * W + x] = colOut[x];
    }
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) colIn[y] = tmp[y * W + x];
        rowOp(colIn, colOut, planH, work.get());
        for (int y = 0; y < H; ++y) out[y * W + x] = colOut[y];
    }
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

    skia_private::AutoTMalloc<double> lambdaX(W);
    skia_private::AutoTMalloc<double> lambdaY(H);
    for (int k = 0; k < W; ++k) lambdaX[k] = 2.0 * (1.0 - std::cos(kPi * k / W));
    for (int l = 0; l < H; ++l) lambdaY[l] = 2.0 * (1.0 - std::cos(kPi * l / H));

    const double tx = 0.5 * sigmaX * sigmaX;
    const double ty = 0.5 * sigmaY * sigmaY;
    for (int l = 0; l < H; ++l) {
        const double colDecay = std::exp(-ty * lambdaY[l]);
        for (int k = 0; k < W; ++k) {
            const double rowDecay = std::exp(-tx * lambdaX[k]);
            dctCoeffs[l * W + k] *= rowDecay * colDecay;
        }
    }
}
