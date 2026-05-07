/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Direct unit tests for SkRadix2FFT. Existing coverage in
 * `LatticeDCTTest.cpp` exercises the convenience entry point through a
 * round-trip; this file adds:
 *
 *   - SkRadix2FFTComputeTwiddles correctness (the hot-path FFT relies
 *     on these tables, and a sign or stride bug here would silently
 *     yield correct round-trips by symmetry).
 *   - SkRadix2FFTWithTwiddles == SkRadix2FFT (production hot path
 *     equivalent to the convenience entry point).
 *   - Parseval's theorem (energy preservation under the unitary
 *     transform — diagnoses normalization bugs that round-trip tests
 *     can hide).
 *   - Linearity of the FFT (sum of two transforms == transform of
 *     sum) — a fundamental algebraic property.
 *   - Closed-form check on a single complex sinusoid → single bin
 *     activation, every other bin zero.
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkRadix2FFT.h"
#include "tests/Test.h"

#include <cmath>
#include <cstdio>

namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

DEF_TEST(SkRadix2FFTComputeTwiddles_Correctness, reporter) {
    for (int N : {2, 4, 8, 16, 32, 64, 256}) {
        skia_private::AutoTMalloc<double> re(N / 2), im(N / 2);
        SkRadix2FFTComputeTwiddles(N, re.get(), im.get());
        for (int k = 0; k < N / 2; ++k) {
            const double theta = -2.0 * kPi * k / N;
            REPORTER_ASSERT(reporter,
                std::abs(re[k] - std::cos(theta)) < 1e-14);
            REPORTER_ASSERT(reporter,
                std::abs(im[k] - std::sin(theta)) < 1e-14);
        }
    }
}

DEF_TEST(SkRadix2FFTWithTwiddles_MatchesConvenience, reporter) {
    // Production hot path takes precomputed tables; the convenience
    // entry point computes them per call. Both must agree.
    for (int N : {8, 32, 128}) {
        skia_private::AutoTMalloc<double> reA(N), imA(N), reB(N), imB(N);
        for (int i = 0; i < N; ++i) {
            reA[i] = std::sin(0.17 * i + 0.4);
            imA[i] = std::cos(0.29 * i + 0.6);
            reB[i] = reA[i];
            imB[i] = imA[i];
        }
        skia_private::AutoTMalloc<double> tRe(N / 2), tIm(N / 2);
        SkRadix2FFTComputeTwiddles(N, tRe.get(), tIm.get());

        SkRadix2FFT(reA.get(), imA.get(), N, kForwardSkFFTDir);
        SkRadix2FFTWithTwiddles(reB.get(), imB.get(), N,
                                 tRe.get(), tIm.get(),
                                 kForwardSkFFTDir);
        for (int i = 0; i < N; ++i) {
            REPORTER_ASSERT(reporter, std::abs(reA[i] - reB[i]) < 1e-12);
            REPORTER_ASSERT(reporter, std::abs(imA[i] - imB[i]) < 1e-12);
        }
    }
}

DEF_TEST(SkRadix2FFT_Parseval, reporter) {
    // For the unnormalized forward DFT,
    //   sum_n |x[n]|² == (1/N) · sum_k |X[k]|²
    // The kInverseSkFFTDir multiplies by 1/N internally, but the
    // *forward* transform is unnormalized — Parseval here uses the
    // 1/N factor explicitly.
    for (int N : {16, 64, 256}) {
        skia_private::AutoTMalloc<double> re(N), im(N);
        double timeEnergy = 0.0;
        for (int i = 0; i < N; ++i) {
            re[i] = std::sin(0.21 * i + 0.7);
            im[i] = 0.0;
            timeEnergy += re[i] * re[i] + im[i] * im[i];
        }
        SkRadix2FFT(re.get(), im.get(), N, kForwardSkFFTDir);
        double freqEnergy = 0.0;
        for (int i = 0; i < N; ++i) {
            freqEnergy += re[i] * re[i] + im[i] * im[i];
        }
        const double ratio = freqEnergy / (N * timeEnergy);
        std::fprintf(stderr,
            "[fft-parseval] N=%4d  sum|x|²=%g  sum|X|²/N=%g  ratio=%.9f\n",
            N, timeEnergy, freqEnergy / N, ratio);
        REPORTER_ASSERT(reporter, std::abs(ratio - 1.0) < 1e-12,
            "Parseval ratio off by %.3e at N=%d", ratio - 1.0, N);
    }
}

DEF_TEST(SkRadix2FFT_Linearity, reporter) {
    // FFT(α·x + β·y) == α·FFT(x) + β·FFT(y).
    constexpr int N = 64;
    constexpr double alpha = 1.7;
    constexpr double beta  = -0.4;
    skia_private::AutoTMalloc<double> xRe(N), xIm(N), yRe(N), yIm(N);
    skia_private::AutoTMalloc<double> sumRe(N), sumIm(N);
    for (int i = 0; i < N; ++i) {
        xRe[i] = std::sin(0.13 * i);
        xIm[i] = std::cos(0.13 * i);
        yRe[i] = std::sin(0.31 * i + 1.2);
        yIm[i] = std::cos(0.27 * i - 0.5);
        sumRe[i] = alpha * xRe[i] + beta * yRe[i];
        sumIm[i] = alpha * xIm[i] + beta * yIm[i];
    }

    SkRadix2FFT(xRe.get(), xIm.get(), N, kForwardSkFFTDir);
    SkRadix2FFT(yRe.get(), yIm.get(), N, kForwardSkFFTDir);
    SkRadix2FFT(sumRe.get(), sumIm.get(), N, kForwardSkFFTDir);

    double maxErr = 0.0;
    for (int i = 0; i < N; ++i) {
        const double expectedRe = alpha * xRe[i] + beta * yRe[i];
        const double expectedIm = alpha * xIm[i] + beta * yIm[i];
        maxErr = std::max(maxErr, std::abs(sumRe[i] - expectedRe));
        maxErr = std::max(maxErr, std::abs(sumIm[i] - expectedIm));
    }
    REPORTER_ASSERT(reporter, maxErr < 1e-11,
        "FFT linearity violated by %.3e at N=%d", maxErr, N);
}

DEF_TEST(SkRadix2FFT_SinusoidImpulse, reporter) {
    // A pure complex sinusoid x[n] = exp(i · 2π · k₀ · n / N) maps to a
    // single nonzero bin at index k₀ with magnitude N. All other bins
    // must be zero (within FP noise).
    constexpr int N  = 64;
    constexpr int k0 = 7;
    skia_private::AutoTMalloc<double> re(N), im(N);
    for (int n = 0; n < N; ++n) {
        const double theta = 2.0 * kPi * k0 * n / N;
        re[n] = std::cos(theta);
        im[n] = std::sin(theta);
    }
    SkRadix2FFT(re.get(), im.get(), N, kForwardSkFFTDir);

    // Bin k₀ should have magnitude ≈ N, every other bin ≈ 0.
    double mainMag = 0.0, leakMax = 0.0;
    for (int k = 0; k < N; ++k) {
        const double mag = std::sqrt(re[k] * re[k] + im[k] * im[k]);
        if (k == k0) mainMag = mag;
        else         leakMax = std::max(leakMax, mag);
    }
    REPORTER_ASSERT(reporter, std::abs(mainMag - N) < 1e-10,
        "main bin magnitude should equal N=%d, got %.6f", N, mainMag);
    REPORTER_ASSERT(reporter, leakMax < 1e-10,
        "leakage to other bins should be negligible (max=%.3e)", leakMax);
}
