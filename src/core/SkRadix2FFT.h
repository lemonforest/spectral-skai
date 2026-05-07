/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Minimal in-place radix-2 complex FFT (Cooley-Tukey). Length must be a
 * positive power of 2. SOA layout: separate `re` and `im` double arrays.
 *
 * Two entry points:
 *   - SkRadix2FFT computes its own twiddles per call (convenient).
 *   - SkRadix2FFTWithTwiddles takes precomputed twiddle tables (for hot
 *     loops that run many transforms at the same length).
 *
 * Forward direction (kForwardSkFFTDir) is the unnormalized DFT:
 *   X[k] = sum_{n=0}^{N-1} x[n] · exp(-i · 2π · k · n / N)
 * Inverse (kInverseSkFFTDir) divides by N so ifft(fft(x)) == x.
 */

#ifndef SkRadix2FFT_DEFINED
#define SkRadix2FFT_DEFINED

#include "include/core/SkTypes.h"
#include "include/private/base/SkMath.h"  // SkIsPow2

enum SkFFTDir {
    kForwardSkFFTDir = -1,
    kInverseSkFFTDir = +1,
};

// Convenience: in-place radix-2 FFT, computes twiddles internally.
void SkRadix2FFT(double* re, double* im, int N, SkFFTDir dir);

// Hot-path: in-place FFT. twiddleRe/twiddleIm must be at least N/2 entries
// each, with twiddleRe[k] = cos(-2π k/N), twiddleIm[k] = sin(-2π k/N) for
// k = 0..N/2-1. Inverse direction reuses the same tables (sign flip on the
// imaginary lane is handled inside the butterfly).
void SkRadix2FFTWithTwiddles(double* re, double* im, int N,
                             const double* twiddleRe,
                             const double* twiddleIm,
                             SkFFTDir dir);

// Populate twiddle tables for length N.
void SkRadix2FFTComputeTwiddles(int N, double* twiddleRe, double* twiddleIm);

inline int SkNextPow2(int x) {
    if (x <= 1) return 1;
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

#endif
