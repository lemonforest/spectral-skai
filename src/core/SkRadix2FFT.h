/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Minimal in-place radix-2 complex FFT (Cooley-Tukey). Length must be a
 * positive power of 2. No external dependencies.
 *
 * SkRadix2FFT performs a forward DFT (kForward) or an inverse DFT (kInverse).
 * The forward direction is unnormalized:
 *   X[k] = sum_{n=0}^{N-1} x[n] · exp(-i · 2π · k · n / N)
 * The inverse is divided by N so that ifft(fft(x)) == x exactly.
 *
 * This is the substrate for FFT-based DCT-II / DCT-III in SkLatticeDCT.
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

// In-place radix-2 FFT. Asserts that N is a positive power of 2.
void SkRadix2FFT(SkComplex* x, int N, SkFFTDir dir);

inline int SkNextPow2(int x) {
    if (x <= 1) return 1;
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

#endif
