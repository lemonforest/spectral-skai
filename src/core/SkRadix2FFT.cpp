/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 */

#include "src/core/SkRadix2FFT.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;

// Bit-reversal permutation in place (length N must be a power of 2).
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

void SkRadix2FFT(SkComplex* x, int N, SkFFTDir dir) {
    SkASSERT(SkIsPow2(N));
    SkASSERT(dir == kForwardSkFFTDir || dir == kInverseSkFFTDir);

    bit_reverse(x, N);

    // Cooley-Tukey butterflies. At each stage of length L the unit-magnitude
    // twiddle factor is w = exp(±i·2π/L); we walk it iteratively as
    // wn ← wn · w to avoid recomputing trig per butterfly.
    for (int len = 2; len <= N; len <<= 1) {
        const double ang = static_cast<int>(dir) * 2.0 * kPi / len;
        const double wRe = std::cos(ang);
        const double wIm = std::sin(ang);
        for (int i = 0; i < N; i += len) {
            double wnRe = 1.0;
            double wnIm = 0.0;
            const int half = len >> 1;
            for (int k = 0; k < half; ++k) {
                SkComplex& a = x[i + k];
                SkComplex& b = x[i + k + half];
                const double tRe = wnRe * b.re - wnIm * b.im;
                const double tIm = wnRe * b.im + wnIm * b.re;
                b.re = a.re - tRe;
                b.im = a.im - tIm;
                a.re += tRe;
                a.im += tIm;
                const double newRe = wnRe * wRe - wnIm * wIm;
                const double newIm = wnRe * wIm + wnIm * wRe;
                wnRe = newRe;
                wnIm = newIm;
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
