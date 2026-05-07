/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkLatticeDCT.h"

#include "include/core/SkTypes.h"
#include "include/private/base/SkTemplates.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Build the (N x N) DCT-II projection matrix C[k][n] = α_k · cos(π·(n+1/2)·k/N)
// into a caller-supplied buffer of size N*N. Reused for both forward and
// inverse since DCT-III is C transposed.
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

// y = C · x, where C is (N x N).
void apply_matrix(const double* C, const double* x, double* y, int N) {
    SkASSERT(C != nullptr && x != nullptr && y != nullptr);
    SkASSERT(N > 0);
    for (int k = 0; k < N; ++k) {
        double s = 0.0;
        for (int n = 0; n < N; ++n) {
            s += C[k * N + n] * x[n];
        }
        y[k] = s;
    }
}

// y = C^T · x (transpose). For our orthonormal C, this is the inverse.
void apply_matrix_T(const double* C, const double* x, double* y, int N) {
    SkASSERT(C != nullptr && x != nullptr && y != nullptr);
    SkASSERT(N > 0);
    for (int n = 0; n < N; ++n) {
        double s = 0.0;
        for (int k = 0; k < N; ++k) {
            s += C[k * N + n] * x[k];
        }
        y[n] = s;
    }
}

// 2D separable transform: row pass with op(rowMtx, ·), column pass with
// op(colMtx, ·). out may alias in.
void transform_2d(const double* in, double* out, int W, int H,
                  const double* rowMtx, const double* colMtx,
                  void (*op)(const double*, const double*, double*, int)) {
    SkASSERT(in != nullptr && out != nullptr);
    SkASSERT(W > 0 && H > 0);
    skia_private::AutoTMalloc<double> tmp(SkToSizeT(W) * SkToSizeT(H));
    skia_private::AutoTMalloc<double> col(2 * std::max(W, H));
    double* colIn  = col.get();
    double* colOut = col.get() + std::max(W, H);

    // Row pass: for each y, transform in[y, :] into tmp[y, :].
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) colIn[x] = in[y * W + x];
        op(rowMtx, colIn, colOut, W);
        for (int x = 0; x < W; ++x) tmp[y * W + x] = colOut[x];
    }

    // Column pass: for each x, transform tmp[:, x] into out[:, x].
    for (int x = 0; x < W; ++x) {
        for (int y = 0; y < H; ++y) colIn[y] = tmp[y * W + x];
        op(colMtx, colIn, colOut, H);
        for (int y = 0; y < H; ++y) out[y * W + x] = colOut[y];
    }
}

}  // namespace

void SkDCT2_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    skia_private::AutoTMalloc<double> C(SkToSizeT(N) * SkToSizeT(N));
    build_dct_matrix(C.get(), N);
    apply_matrix(C.get(), in, out, N);
}

void SkDCT3_1d(const double* in, double* out, int N) {
    SkASSERT(in != out);
    SkASSERT(N > 0);
    skia_private::AutoTMalloc<double> C(SkToSizeT(N) * SkToSizeT(N));
    build_dct_matrix(C.get(), N);
    apply_matrix_T(C.get(), in, out, N);
}

void SkDCT2_2d(const double* in, double* out, int W, int H) {
    SkASSERT(W > 0 && H > 0);
    skia_private::AutoTMalloc<double> Cw(SkToSizeT(W) * SkToSizeT(W));
    skia_private::AutoTMalloc<double> Ch(SkToSizeT(H) * SkToSizeT(H));
    build_dct_matrix(Cw.get(), W);
    build_dct_matrix(Ch.get(), H);
    transform_2d(in, out, W, H, Cw.get(), Ch.get(), apply_matrix);
}

void SkDCT3_2d(const double* in, double* out, int W, int H) {
    SkASSERT(W > 0 && H > 0);
    skia_private::AutoTMalloc<double> Cw(SkToSizeT(W) * SkToSizeT(W));
    skia_private::AutoTMalloc<double> Ch(SkToSizeT(H) * SkToSizeT(H));
    build_dct_matrix(Cw.get(), W);
    build_dct_matrix(Ch.get(), H);
    transform_2d(in, out, W, H, Cw.get(), Ch.get(), apply_matrix_T);
}

void SkApplyLatticeHeatKernel(double* dctCoeffs,
                              int W, int H,
                              double sigmaX, double sigmaY) {
    SkASSERT(dctCoeffs != nullptr);
    SkASSERT(W > 0 && H > 0);
    SkASSERT(sigmaX >= 0 && sigmaY >= 0);

    // Per-axis 1D eigenvalues: λ_k^x = 2(1 − cos(πk/W)).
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
