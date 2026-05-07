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

// ---------------- FFT-based DCT — fast path when N is a power of 2 ---------
//
// Length-2N mirror + complex FFT (Makhoul / Narasimha pattern). Forward:
//   y[m] = x[m]            for m in [0, N)
//   y[m] = x[2N-1-m]       for m in [N, 2N)
//   Y[k] = FFT_{2N}(y)
//   X_orth[k] = α_k · (1/2) · Re(e^{-iπk/(2N)} · Y[k])
// Inverse (DCT-III):
//   U[k]  = X[k] / α_k                       for k in [0, N)
//   Y[0]  = 2 U[0]
//   Y[k]  = 2 U[k] · e^{iπk/(2N)}            for k in [1, N)
//   Y[N]  = 0
//   Y[2N-k] = conj(Y[k])                     for k in [1, N)
//   y     = IFFT_{2N}(Y)
//   x[n]  = y[n]                             for n in [0, N)

void fft_dct2_1d(const double* in, double* out, int N) {
    SkASSERT(SkIsPow2(N));
    const int M = 2 * N;
    skia_private::AutoTMalloc<SkComplex> y(M);
    for (int n = 0; n < N; ++n) { y[n].re = in[n];         y[n].im = 0.0; }
    for (int n = N; n < M; ++n) { y[n].re = in[2*N-1 - n]; y[n].im = 0.0; }

    SkRadix2FFT(y.get(), M, kForwardSkFFTDir);

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    const double piOver2N = kPi / (2.0 * N);
    for (int k = 0; k < N; ++k) {
        const double phase = -piOver2N * k;
        const double cR = std::cos(phase);
        const double cI = std::sin(phase);
        const double re = cR * y[k].re - cI * y[k].im;
        const double alpha = (k == 0) ? a0 : ak;
        out[k] = alpha * 0.5 * re;
    }
}

void fft_dct3_1d(const double* in, double* out, int N) {
    SkASSERT(SkIsPow2(N));
    const int M = 2 * N;
    skia_private::AutoTMalloc<SkComplex> y(M);

    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    const double piOver2N = kPi / (2.0 * N);

    // k = 0
    y[0].re = 2.0 * in[0] / a0;
    y[0].im = 0.0;
    // k = N (DC of the antisymmetric extension)
    y[N].re = 0.0;
    y[N].im = 0.0;
    for (int k = 1; k < N; ++k) {
        const double U = in[k] / ak;
        const double phase = piOver2N * k;
        const double cR = std::cos(phase);
        const double cI = std::sin(phase);
        // Y[k] = 2·U·(cos+i·sin)
        y[k].re = 2.0 * U * cR;
        y[k].im = 2.0 * U * cI;
        // Y[2N-k] = conj(Y[k])
        y[M - k].re =  y[k].re;
        y[M - k].im = -y[k].im;
    }

    SkRadix2FFT(y.get(), M, kInverseSkFFTDir);
    for (int n = 0; n < N; ++n) out[n] = y[n].re;
}

// Dispatch wrappers — fast path if N is a power of 2.
void dct2_1d(const double* in, double* out, int N) {
    if (SkIsPow2(N)) fft_dct2_1d(in, out, N);
    else             direct_dct2_1d(in, out, N);
}

void dct3_1d(const double* in, double* out, int N) {
    if (SkIsPow2(N)) fft_dct3_1d(in, out, N);
    else             direct_dct3_1d(in, out, N);
}

// 2D separable transform with the dispatched 1D op.
void transform_2d(const double* in, double* out, int W, int H,
                  void (*op)(const double*, double*, int)) {
    SkASSERT(in != nullptr && out != nullptr);
    SkASSERT(W > 0 && H > 0);
    skia_private::AutoTMalloc<double> tmp(SkToSizeT(W) * SkToSizeT(H));
    skia_private::AutoTMalloc<double> col(2 * std::max(W, H));
    double* colIn  = col.get();
    double* colOut = col.get() + std::max(W, H);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) colIn[x] = in[y * W + x];
        op(colIn, colOut, W);
        for (int x = 0; x < W; ++x) tmp[y * W + x] = colOut[x];
    }
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) colIn[y] = tmp[y * W + x];
        op(colIn, colOut, H);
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
    SkASSERT(W > 0 && H > 0);
    transform_2d(in, out, W, H, dct2_1d);
}

void SkDCT3_2d(const double* in, double* out, int W, int H) {
    SkASSERT(W > 0 && H > 0);
    transform_2d(in, out, W, H, dct3_1d);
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
