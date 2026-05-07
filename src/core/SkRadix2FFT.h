/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Minimal in-place radix-2 complex FFT (Cooley-Tukey). Length must be a
 * positive power of 2. No external dependencies.
 *
 * Two entry points:
 *   - SkRadix2FFT computes its own twiddles per call (convenient).
 *   - SkRadix2FFTWithTwiddles takes a precomputed twiddle table
 *     (eliminates per-call cos/sin and AutoTMalloc; meant for hot loops
 *     that run many transforms at the same length, e.g. 2D DCT row+col).
 *
 * Forward direction (kForwardSkFFTDir) computes the unnormalized DFT:
 *   X[k] = sum_{n=0}^{N-1} x[n] · exp(-i · 2π · k · n / N)
 * Inverse (kInverseSkFFTDir) divides by N so that ifft(fft(x)) == x.
 */

#ifndef SkRadix2FFT_DEFINED
#define SkRadix2FFT_DEFINED

#include "include/core/SkTypes.h"
#include "include/private/base/SkMath.h"  // SkIsPow2

struct SkComplex {
    double re, im;
};

enum SkFFTDir {
    kForwardSkFFTDir = -1,
    kInverseSkFFTDir = +1,
};

// Convenience: in-place radix-2 FFT, computes twiddles internally.
void SkRadix2FFT(SkComplex* x, int N, SkFFTDir dir);

// Hot-path: in-place radix-2 FFT, twiddles precomputed.
//   twiddles must be at least N/2 entries with twiddles[k] = exp(-i·2π·k/N).
//   Call SkRadix2FFTComputeTwiddles to populate.
//   Inverse direction reuses the same table (sign flip is in the butterflies).
void SkRadix2FFTWithTwiddles(SkComplex* x, int N,
                             const SkComplex* twiddles,
                             SkFFTDir dir);

// Populate twiddle table: twiddles[k] = exp(-i·2π·k/N) for k = 0..N/2-1.
void SkRadix2FFTComputeTwiddles(int N, SkComplex* twiddles);

inline int SkNextPow2(int x) {
    if (x <= 1) return 1;
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

#endif
