/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkRadix2FFT.h"

#include "include/private/base/SkTemplates.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

void bit_reverse(SkComplex* x, int N) {
    int j = 0;
    for (int i = 1; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
}

}  // namespace

void SkRadix2FFTComputeTwiddles(int N, SkComplex* tw) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(N >= 2);
    SkASSERT(tw != nullptr);
    const double base = -2.0 * kPi / N;
    for (int k = 0; k < N / 2; ++k) {
        const double ang = base * k;
        tw[k].re = std::cos(ang);
        tw[k].im = std::sin(ang);
    }
}

void SkRadix2FFTWithTwiddles(SkComplex* x, int N,
                             const SkComplex* tw, SkFFTDir dir) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(dir == kForwardSkFFTDir || dir == kInverseSkFFTDir);
    SkASSERT(tw != nullptr || N == 1);

    if (N <= 1) return;
    bit_reverse(x, N);

    // Cooley-Tukey butterflies. For each stage of length len, we walk the
    // twiddle table at stride N/len so that twiddle index `k * stride` is
    // exp(-i · 2π · k / len). Inverse direction reuses the same table
    // with a per-butterfly sign flip on the imaginary part.
    const double imSign = (dir == kForwardSkFFTDir) ? 1.0 : -1.0;
    for (int len = 2; len <= N; len <<= 1) {
        const int half   = len >> 1;
        const int stride = N / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; ++k) {
                const SkComplex& w = tw[k * stride];
                const double wRe =          w.re;
                const double wIm = imSign * w.im;
                SkComplex& a = x[i + k];
                SkComplex& b = x[i + k + half];
                const double tRe = wRe * b.re - wIm * b.im;
                const double tIm = wRe * b.im + wIm * b.re;
                b.re = a.re - tRe;
                b.im = a.im - tIm;
                a.re += tRe;
                a.im += tIm;
            }
        }
    }

    if (dir == kInverseSkFFTDir) {
        const double inv = 1.0 / N;
        for (int i = 0; i < N; ++i) {
            x[i].re *= inv;
            x[i].im *= inv;
        }
    }
}

void SkRadix2FFT(SkComplex* x, int N, SkFFTDir dir) {
    SkASSERT(SkIsPow2(N));
    if (N <= 1) return;
    skia_private::AutoTMalloc<SkComplex> tw(N / 2);
    SkRadix2FFTComputeTwiddles(N, tw.get());
    SkRadix2FFTWithTwiddles(x, N, tw.get(), dir);
}
