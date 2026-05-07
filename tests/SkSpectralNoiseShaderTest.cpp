/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Public-API integration tests for SkShaders::SpectralNoise.
 *
 *   1. Factory rejects invalid parameters.
 *   2. Drawing through the shader yields non-trivial output (not a single
 *      flat colour) and respects the profile (more variation for blue
 *      than for brown). Confirms the wiring from
 *      SkShaders::SpectralNoise → SkImage → SkShader → SkCanvas works
 *      end-to-end.
 *   3. Reproducibility through the public API: same parameters produce
 *      pixel-identical drawn output.
 */

#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkColor.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkPaint.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkShader.h"
#include "include/core/SkTileMode.h"
#include "include/effects/SkSpectralNoiseShader.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// Mean absolute neighbour difference along scanlines — same metric the
// primitive-level test uses, restricted to the green channel of an
// N32 bitmap.
double mean_neighbour_diff_g(const SkBitmap& bm) {
    const int W = bm.width(), H = bm.height();
    double sum = 0;
    int    count = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x + 1 < W; ++x) {
            const SkColor cL = bm.getColor(x,     y);
            const SkColor cR = bm.getColor(x + 1, y);
            sum += std::abs(static_cast<int>(SkColorGetG(cL))
                          - static_cast<int>(SkColorGetG(cR)));
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0;
}

void render_shader(sk_sp<SkShader> shader, SkBitmap* bm, int W, int H) {
    bm->allocN32Pixels(W, H);
    bm->eraseColor(SK_ColorMAGENTA);  // sentinel
    SkCanvas canvas(*bm);
    SkPaint  paint;
    paint.setShader(std::move(shader));
    canvas.drawRect(SkRect::MakeWH(W, H), paint);
}

}  // namespace

DEF_TEST(SkSpectralNoiseShader_PublicAPI, reporter) {
    REPORTER_ASSERT(reporter,
        SkShaders::SpectralNoise(64, 64, SkSpectralNoiseProfile::kPink, 0u) != nullptr);
    REPORTER_ASSERT(reporter,
        SkShaders::SpectralNoise(0, 64, SkSpectralNoiseProfile::kPink, 0u) == nullptr);
    REPORTER_ASSERT(reporter,
        SkShaders::SpectralNoise(64, -1, SkSpectralNoiseProfile::kPink, 0u) == nullptr);
    REPORTER_ASSERT(reporter,
        SkShaders::SpectralNoise(64, 64, SkSpectralNoiseProfile::kBlue, 0u,
                                  SkTileMode::kClamp) != nullptr);
}

DEF_TEST(SkSpectralNoiseShader_DrawProducesVariation, reporter) {
    constexpr int W = 64, H = 64;

    // Two profiles with very different roughness predictions:
    //   blue  → high-frequency emphasis, big neighbour swings.
    //   brown → 1/λ, very smooth, small neighbour swings.
    auto blueShader  = SkShaders::SpectralNoise(W, H,
                                                  SkSpectralNoiseProfile::kBlue,
                                                  0xC0FFEE12u);
    auto brownShader = SkShaders::SpectralNoise(W, H,
                                                  SkSpectralNoiseProfile::kBrown,
                                                  0xC0FFEE12u);
    REPORTER_ASSERT(reporter, blueShader);
    REPORTER_ASSERT(reporter, brownShader);

    SkBitmap blueBm, brownBm;
    render_shader(blueShader,  &blueBm,  W, H);
    render_shader(brownShader, &brownBm, W, H);

    // No flat magenta pixels — drawing actually happened.
    REPORTER_ASSERT(reporter, blueBm.getColor(0, 0) != SK_ColorMAGENTA);
    REPORTER_ASSERT(reporter, brownBm.getColor(0, 0) != SK_ColorMAGENTA);

    const double mBlue  = mean_neighbour_diff_g(blueBm);
    const double mBrown = mean_neighbour_diff_g(brownBm);
    std::fprintf(stderr,
        "[noise-shader] mean abs neighbour diff: blue=%.2f  brown=%.2f\n",
        mBlue, mBrown);

    // Both should produce real variation, and blue noticeably rougher
    // than brown. The factor matches the primitive-level measurement
    // (blue/brown ≈ 1.7× on these test sizes).
    REPORTER_ASSERT(reporter, mBlue  > 5.0,  "blue too flat: %.2f",  mBlue);
    REPORTER_ASSERT(reporter, mBlue  > 1.5 * mBrown,
                    "blue should be rougher than brown: blue=%.2f brown=%.2f",
                    mBlue, mBrown);
}

DEF_TEST(SkSpectralNoiseShader_Reproducibility, reporter) {
    constexpr int W = 48, H = 48;
    constexpr uint32_t kSeed = 0x5A5A5A5Au;

    auto sa = SkShaders::SpectralNoise(W, H, SkSpectralNoiseProfile::kPink, kSeed);
    auto sb = SkShaders::SpectralNoise(W, H, SkSpectralNoiseProfile::kPink, kSeed);
    auto sc = SkShaders::SpectralNoise(W, H, SkSpectralNoiseProfile::kPink, kSeed ^ 1u);
    REPORTER_ASSERT(reporter, sa && sb && sc);

    SkBitmap ba, bb, bc;
    render_shader(sa, &ba, W, H);
    render_shader(sb, &bb, W, H);
    render_shader(sc, &bc, W, H);

    REPORTER_ASSERT(reporter,
        std::memcmp(ba.getAddr(0, 0), bb.getAddr(0, 0),
                    static_cast<size_t>(W) * H * 4) == 0,
        "same parameters must produce pixel-identical output");

    REPORTER_ASSERT(reporter,
        std::memcmp(ba.getAddr(0, 0), bc.getAddr(0, 0),
                    static_cast<size_t>(W) * H * 4) != 0,
        "different seed must produce different output");
}
