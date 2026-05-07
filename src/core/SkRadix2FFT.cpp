/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkRadix2FFT.h"

#include "include/private/base/SkTemplates.h"
#include "src/base/SkVx.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

void bit_reverse(double* re, double* im, int N) {
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
}

// Scalar butterfly stage. Used for stages where SIMD doesn't apply
// (stride > 1 → twiddle access is non-contiguous in the table).
void butterfly_scalar(double* re, double* im, int N, int len,
                      const double* twRe, const double* twIm,
                      double imSign) {
    const int half   = len >> 1;
    const int stride = N / len;
    for (int i = 0; i < N; i += len) {
        for (int k = 0; k < half; ++k) {
            const int idx = k * stride;
            const double wRe = twRe[idx];
            const double wIm = imSign * twIm[idx];
            const double aRe = re[i + k];
            const double aIm = im[i + k];
            const double bRe = re[i + k + half];
            const double bIm = im[i + k + half];
            const double tRe = wRe * bRe - wIm * bIm;
            const double tIm = wRe * bIm + wIm * bRe;
            re[i + k + half] = aRe - tRe;
            im[i + k + half] = aIm - tIm;
            re[i + k]        = aRe + tRe;
            im[i + k]        = aIm + tIm;
        }
    }
}

// SIMD-vectorized butterfly for the final stage of an FFT (len == N,
// stride == 1). At this stage there is one group, twiddles are at
// twRe[k], twIm[k] for k = 0..N/2-1 — contiguous, SIMD-friendly.
// Processes 4 butterflies per iteration in skvx::Vec<4, double>.
void butterfly_final_stage_simd(double* re, double* im, int N,
                                const double* twRe, const double* twIm,
                                double imSign) {
    using Vec = skvx::Vec<4, double>;
    const int half = N >> 1;
    SkASSERT(half >= 4);
    const Vec imSignV(imSign);

    int k = 0;
    for (; k + 4 <= half; k += 4) {
        const Vec wRe = Vec::Load(twRe + k);
        const Vec wIm = imSignV * Vec::Load(twIm + k);
        const Vec aRe = Vec::Load(re + k);
        const Vec aIm = Vec::Load(im + k);
        const Vec bRe = Vec::Load(re + k + half);
        const Vec bIm = Vec::Load(im + k + half);
        const Vec tRe = wRe * bRe - wIm * bIm;
        const Vec tIm = wRe * bIm + wIm * bRe;
        (aRe - tRe).store(re + k + half);
        (aIm - tIm).store(im + k + half);
        (aRe + tRe).store(re + k);
        (aIm + tIm).store(im + k);
    }
    // Scalar tail (if half is not a multiple of 4).
    for (; k < half; ++k) {
        const double wRe = twRe[k];
        const double wIm = imSign * twIm[k];
        const double aRe = re[k];
        const double aIm = im[k];
        const double bRe = re[k + half];
        const double bIm = im[k + half];
        const double tRe = wRe * bRe - wIm * bIm;
        const double tIm = wRe * bIm + wIm * bRe;
        re[k + half] = aRe - tRe;
        im[k + half] = aIm - tIm;
        re[k]        = aRe + tRe;
        im[k]        = aIm + tIm;
    }
}

}  // namespace

void SkRadix2FFTComputeTwiddles(int N, double* twRe, double* twIm) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(N >= 2);
    SkASSERT(twRe != nullptr && twIm != nullptr);
    const double base = -2.0 * kPi / N;
    for (int k = 0; k < N / 2; ++k) {
        const double ang = base * k;
        twRe[k] = std::cos(ang);
        twIm[k] = std::sin(ang);
    }
}

void SkRadix2FFTWithTwiddles(double* re, double* im, int N,
                             const double* twRe, const double* twIm,
                             SkFFTDir dir) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(dir == kForwardSkFFTDir || dir == kInverseSkFFTDir);
    SkASSERT(re != nullptr && im != nullptr);
    SkASSERT(N == 1 || (twRe != nullptr && twIm != nullptr));

    if (N <= 1) return;
    bit_reverse(re, im, N);

    const double imSign = (dir == kForwardSkFFTDir) ? 1.0 : -1.0;
    for (int len = 2; len < N; len <<= 1) {
        butterfly_scalar(re, im, N, len, twRe, twIm, imSign);
    }
    if (N >= 8) {
        // Final stage: stride == 1, twiddles contiguous. SIMD-friendly.
        butterfly_final_stage_simd(re, im, N, twRe, twIm, imSign);
    } else {
        // N=2 or N=4: fall back to scalar for the final stage too.
        butterfly_scalar(re, im, N, N, twRe, twIm, imSign);
    }

    if (dir == kInverseSkFFTDir) {
        const double inv = 1.0 / N;
        for (int i = 0; i < N; ++i) {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

void SkRadix2FFT(double* re, double* im, int N, SkFFTDir dir) {
    SkASSERT(SkIsPow2(N));
    if (N <= 1) return;
    skia_private::AutoTMalloc<double> twRe(N / 2);
    skia_private::AutoTMalloc<double> twIm(N / 2);
    SkRadix2FFTComputeTwiddles(N, twRe.get(), twIm.get());
    SkRadix2FFTWithTwiddles(re, im, N, twRe.get(), twIm.get(), dir);
}
