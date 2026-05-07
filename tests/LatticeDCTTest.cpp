/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Sanity tests for the lattice DCT and the radix-2 FFT. Verifies:
 *   1. Forward FFT followed by inverse FFT recovers the input.
 *   2. DCT-II followed by DCT-III recovers the input (round trip).
 *   3. DCT-II at power-of-2 N (FFT path) matches DCT-II at the same N
 *      computed by reference direct convolution (matrix form).
 *   4. Parseval's theorem holds (orthonormal transform preserves energy).
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkLatticeDCT.h"
#include "src/core/SkRadix2FFT.h"
#include "tests/Test.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

double max_abs_diff(const double* a, const double* b, int n) {
    double m = 0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

double l2_norm(const double* a, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * a[i];
    return std::sqrt(s);
}

// Direct DCT-II (matrix form) used as the FFT-path's reference.
void direct_dct2_reference(const double* in, double* out, int N) {
    constexpr double kPi = 3.14159265358979323846;
    const double a0 = std::sqrt(1.0 / N);
    const double ak = std::sqrt(2.0 / N);
    for (int k = 0; k < N; ++k) {
        double s = 0;
        for (int n = 0; n < N; ++n) {
            s += in[n] * std::cos(kPi * (n + 0.5) * k / N);
        }
        out[k] = ((k == 0) ? a0 : ak) * s;
    }
}

}  // namespace

DEF_TEST(SkRadix2FFT_RoundTrip, reporter) {
    for (int N : {2, 4, 8, 16, 32, 64, 128}) {
        skia_private::AutoTMalloc<double> origRe(N), origIm(N);
        skia_private::AutoTMalloc<double> workRe(N), workIm(N);

        for (int i = 0; i < N; ++i) {
            origRe[i] = std::sin(0.13 * i + 0.7);
            origIm[i] = std::cos(0.21 * i + 0.3);
            workRe[i] = origRe[i];
            workIm[i] = origIm[i];
        }

        SkRadix2FFT(workRe.get(), workIm.get(), N, kForwardSkFFTDir);
        SkRadix2FFT(workRe.get(), workIm.get(), N, kInverseSkFFTDir);

        double maxErr = 0;
        for (int i = 0; i < N; ++i) {
            maxErr = std::max(maxErr, std::abs(workRe[i] - origRe[i]));
            maxErr = std::max(maxErr, std::abs(workIm[i] - origIm[i]));
        }
        std::fprintf(stderr,
            "[fft-roundtrip] N=%4d  max-abs-err=%.3e\n", N, maxErr);
        REPORTER_ASSERT(reporter, maxErr < 1e-12,
                        "FFT N=%d round-trip error %.3e", N, maxErr);
    }
}

DEF_TEST(SkLatticeDCT_RoundTrip, reporter) {
    // Power-of-2 sizes hit the FFT path; non-power-of-2 hit the direct path.
    for (int N : {2, 3, 5, 8, 16, 17, 32, 64, 100, 128}) {
        skia_private::AutoTMalloc<double> orig(N);
        skia_private::AutoTMalloc<double> spec(N);
        skia_private::AutoTMalloc<double> back(N);

        for (int i = 0; i < N; ++i) orig[i] = std::sin(0.31 * i + 1.1) + 0.3 * i;

        SkDCT2_1d(orig.get(), spec.get(), N);
        SkDCT3_1d(spec.get(), back.get(), N);

        const double err   = max_abs_diff(orig.get(), back.get(), N);
        const double normO = l2_norm(orig.get(), N);
        const double normS = l2_norm(spec.get(), N);
        const double parsevalErr = std::abs(normO - normS);

        std::fprintf(stderr,
            "[dct-roundtrip] N=%4d  %s  max-abs=%.3e  Parseval-err=%.3e\n",
            N, SkIsPow2(N) ? "FFT " : "DIR ", err, parsevalErr);
        REPORTER_ASSERT(reporter, err < 1e-10,
                        "DCT N=%d round-trip error %.3e", N, err);
        REPORTER_ASSERT(reporter, parsevalErr < 1e-10,
                        "DCT N=%d Parseval error %.3e", N, parsevalErr);
    }
}

DEF_TEST(SkLatticeDCT_FFTMatchesDirect, reporter) {
    // For power-of-2 sizes, SkDCT2_1d uses the FFT path. Verify that this
    // path produces the same output as the direct matrix-form DCT-II (which
    // is the textbook definition).
    for (int N : {2, 4, 8, 16, 32, 64, 128, 256}) {
        skia_private::AutoTMalloc<double> in(N);
        skia_private::AutoTMalloc<double> outFFT(N);
        skia_private::AutoTMalloc<double> outDirect(N);

        for (int i = 0; i < N; ++i) in[i] = std::cos(0.07 * i) + 0.5 * std::sin(0.19 * i);

        SkDCT2_1d(in.get(), outFFT.get(), N);
        direct_dct2_reference(in.get(), outDirect.get(), N);

        const double err = max_abs_diff(outFFT.get(), outDirect.get(), N);
        std::fprintf(stderr,
            "[dct-fft-vs-dir] N=%4d  max-abs=%.3e  rel=%.3e\n",
            N, err, err / std::max(1e-30, l2_norm(outDirect.get(), N)));
        REPORTER_ASSERT(reporter, err < 1e-10,
                        "FFT-DCT vs direct N=%d delta %.3e", N, err);
    }
}
