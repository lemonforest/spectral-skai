/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Validation tests for SkSpectralNoiseGenerateA8.
 *
 *   1. Reproducibility — same (W, H, profile, seed) produces byte-identical
 *      output. Necessary for cache-friendly use as a tile.
 *   2. Spectrum sanity — generate noise, run forward DCT on it, bin energy
 *      by lattice eigenvalue λ, verify the per-band energy tracks the
 *      prescribed P(λ). (Inverse operation of the synthesis: we put energy
 *      in per profile, we read it back out per profile.)
 *   3. Visible-roughness ordering — mean absolute neighbour-difference
 *      should rank `blue > white > pink > brown`. This is the
 *      eyeball-equivalent: pink and brown look smoother because their
 *      spectra suppress high frequencies.
 */

#include "include/private/base/SkTemplates.h"
#include "src/core/SkLatticeDCT.h"
#include "src/core/SkSpectralNoise.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr double kPi = 3.14159265358979323846;

void generate(int W, int H, SkSpectralNoiseProfile profile, uint32_t seed,
              uint8_t* out) {
    SkSpectralNoiseGenerateA8(W, H, profile, seed, out);
}

double mean_abs_neighbour_diff(const uint8_t* m, int W, int H) {
    double sum = 0;
    int count = 0;
    for (int y = 0; y < H; ++y) {
        const uint8_t* row = m + y * W;
        for (int x = 0; x + 1 < W; ++x) {
            sum += std::abs(static_cast<int>(row[x + 1])
                          - static_cast<int>(row[x]));
            ++count;
        }
    }
    for (int y = 0; y + 1 < H; ++y) {
        for (int x = 0; x < W; ++x) {
            sum += std::abs(static_cast<int>(m[(y + 1) * W + x])
                          - static_cast<int>(m[y * W + x]));
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0;
}

}  // namespace

DEF_TEST(SpectralNoiseReproducibility, reporter) {
    constexpr int W = 64, H = 64;
    skia_private::AutoTMalloc<uint8_t> a(W * H), b(W * H);
    generate(W, H, SkSpectralNoiseProfile::kPink, 0xDEADBEEFu, a.get());
    generate(W, H, SkSpectralNoiseProfile::kPink, 0xDEADBEEFu, b.get());
    REPORTER_ASSERT(reporter, std::memcmp(a.get(), b.get(), W * H) == 0,
                    "same (W,H,profile,seed) must produce identical bytes");

    // Different seed should produce different output.
    skia_private::AutoTMalloc<uint8_t> c(W * H);
    generate(W, H, SkSpectralNoiseProfile::kPink, 0xDEADBEEFu ^ 1u, c.get());
    REPORTER_ASSERT(reporter, std::memcmp(a.get(), c.get(), W * H) != 0,
                    "different seed must produce different output");
}

DEF_TEST(SpectralNoiseSpectrumSanity, reporter) {
    // Generate noise with a known profile, forward-DCT it, bin energy by
    // lattice eigenvalue λ, and compare the average energy ratio between
    // a low-λ band and a high-λ band against the prescribed P(λ) ratio.
    //
    // For pink (P = 1/√λ): low-λ has more energy than high-λ.
    // For blue (P = √λ):   high-λ has more energy than low-λ.
    // For white:           low-λ ≈ high-λ.
    //
    // We compare the *ratio* (low-band energy / high-band energy) across
    // profiles. Pink and white differ; blue inverts the ranking.
    constexpr int W = 64, H = 64;
    constexpr uint32_t kSeed = 0x12345678u;
    skia_private::AutoTMalloc<uint8_t> img(W * H);
    skia_private::AutoTMalloc<double>  asD(W * H);
    skia_private::AutoTMalloc<double>  spec(W * H);

    auto run_profile = [&](SkSpectralNoiseProfile profile) {
        generate(W, H, profile, kSeed, img.get());
        for (int i = 0; i < W * H; ++i) {
            asD[i] = static_cast<double>(img[i]) - 128.0;
        }
        SkDCT2_2d(asD.get(), spec.get(), W, H);

        // Bin the |ĉ|² energy by the lattice λ. Two bins:
        //   low  : λ < λ_max / 4
        //   high : λ ≥ 3 · λ_max / 4
        const double lambdaMax = 2.0 * (2.0 - std::cos(kPi * (W - 1) / W)
                                            - std::cos(kPi * (H - 1) / H));
        double lowE = 0, highE = 0;
        for (int l = 0; l < H; ++l) {
            for (int k = 0; k < W; ++k) {
                if (k == 0 && l == 0) continue;  // skip DC
                const double lambda = 2.0 * (2.0 - std::cos(kPi * k / W)
                                                  - std::cos(kPi * l / H));
                const double e2 = spec[l * W + k] * spec[l * W + k];
                if (lambda < lambdaMax * 0.25) {
                    lowE  += e2;
                } else if (lambda >= lambdaMax * 0.75) {
                    highE += e2;
                }
            }
        }
        return lowE / std::max(highE, 1e-12);
    };

    const double rW = run_profile(SkSpectralNoiseProfile::kWhite);
    const double rP = run_profile(SkSpectralNoiseProfile::kPink);
    const double rB = run_profile(SkSpectralNoiseProfile::kBrown);
    const double rL = run_profile(SkSpectralNoiseProfile::kBlue);

    std::fprintf(stderr,
        "[spectral-noise-spectrum] low/high energy ratio:\n"
        "    white=%.3f  pink=%.3f  brown=%.3f  blue=%.3f\n",
        rW, rP, rB, rL);

    // Pink should put more energy at low λ than white; brown more still.
    REPORTER_ASSERT(reporter, rP > rW * 1.5,
        "pink should be lower-frequency than white: pink=%.3f white=%.3f",
        rP, rW);
    REPORTER_ASSERT(reporter, rB > rP,
        "brown should be lower-frequency than pink: brown=%.3f pink=%.3f",
        rB, rP);
    // Blue should INVERT the ranking — more energy at high λ than low.
    REPORTER_ASSERT(reporter, rL < rW,
        "blue should be higher-frequency than white: blue=%.3f white=%.3f",
        rL, rW);
}

DEF_TEST(SpectralNoiseRoughnessOrdering, reporter) {
    // The visual-roughness analogue. After [0, 255] normalize, mean
    // absolute neighbour difference correlates with how "spiky" the
    // noise looks. Spectra with more high-frequency content have
    // bigger neighbour-to-neighbour swings.
    constexpr int W = 64, H = 64;
    constexpr uint32_t kSeed = 0xC0FFEE12u;
    skia_private::AutoTMalloc<uint8_t> w(W * H), p(W * H), b(W * H), bl(W * H);
    generate(W, H, SkSpectralNoiseProfile::kWhite, kSeed, w.get());
    generate(W, H, SkSpectralNoiseProfile::kPink,  kSeed, p.get());
    generate(W, H, SkSpectralNoiseProfile::kBrown, kSeed, b.get());
    generate(W, H, SkSpectralNoiseProfile::kBlue,  kSeed, bl.get());

    const double mW = mean_abs_neighbour_diff(w.get(),  W, H);
    const double mP = mean_abs_neighbour_diff(p.get(),  W, H);
    const double mB = mean_abs_neighbour_diff(b.get(),  W, H);
    const double mL = mean_abs_neighbour_diff(bl.get(), W, H);

    std::fprintf(stderr,
        "[spectral-noise-roughness] mean abs neighbour diff:\n"
        "    blue=%.2f  white=%.2f  pink=%.2f  brown=%.2f\n",
        mL, mW, mP, mB);

    REPORTER_ASSERT(reporter, mL > mW, "blue should be rougher than white");
    REPORTER_ASSERT(reporter, mW > mP, "white should be rougher than pink");
    REPORTER_ASSERT(reporter, mP > mB, "pink should be rougher than brown");
}
