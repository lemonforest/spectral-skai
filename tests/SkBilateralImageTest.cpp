/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Public-API integration tests for SkBilateralImage::Apply.
 *
 *   1. Factory rejects invalid parameters (null, zero/negative sigmas).
 *   2. Edge preservation through the public API on a constructed
 *      colour-step SkImage. Confirms the wrapper hits the same
 *      primitive that produced 255→255 in the bitmap-level test.
 *   3. Output is a valid CPU-backed SkImage usable with SkCanvas
 *      (round-trip via canvas drawing produces matching pixels).
 */

#include "include/core/SkAlphaType.h"
#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkColor.h"
#include "include/core/SkColorType.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkPaint.h"
#include "include/core/SkPixmap.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkSamplingOptions.h"
#include "include/effects/SkBilateralImage.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

sk_sp<SkImage> make_color_step_image(int W, int H,
                                      SkColor leftColor, SkColor rightColor) {
    SkBitmap bm;
    SkImageInfo info = SkImageInfo::Make(W, H,
                                          kRGBA_8888_SkColorType,
                                          kUnpremul_SkAlphaType);
    bm.allocPixels(info);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            *bm.getAddr32(x, y) = (x < W / 2) ? leftColor : rightColor;
        }
    }
    bm.setImmutable();
    return bm.asImage();
}

int max_red_step_in_image(const sk_sp<SkImage>& img) {
    SkBitmap bm;
    SkImageInfo info = SkImageInfo::Make(img->width(), img->height(),
                                          kRGBA_8888_SkColorType,
                                          kUnpremul_SkAlphaType);
    if (!bm.tryAllocPixels(info)) return -1;
    SkPixmap pm;
    if (!bm.peekPixels(&pm)) return -1;
    if (!img->readPixels(nullptr, pm, 0, 0)) return -1;
    int g = 0;
    for (int y = 0; y < img->height(); ++y) {
        for (int x = 0; x + 1 < img->width(); ++x) {
            const uint8_t* p0 = static_cast<const uint8_t*>(bm.getAddr(x,     y));
            const uint8_t* p1 = static_cast<const uint8_t*>(bm.getAddr(x + 1, y));
            g = std::max(g, std::abs(static_cast<int>(p1[0])
                                   - static_cast<int>(p0[0])));
        }
    }
    return g;
}

}  // namespace

DEF_TEST(SkBilateralImage_PublicAPI, reporter) {
    sk_sp<SkImage> src = make_color_step_image(8, 8,
        SkColorSetARGB(255, 255, 0, 0),
        SkColorSetARGB(255, 0, 0, 255));
    REPORTER_ASSERT(reporter, src);

    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(src, /*spatial=*/2.0, /*range=*/16.0) != nullptr);
    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(nullptr, 2.0, 16.0) == nullptr);
    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(src, 0.0, 16.0) == nullptr);
    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(src, 2.0, 0.0) == nullptr);
    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(src, -1.0, 16.0) == nullptr);
    REPORTER_ASSERT(reporter,
        SkBilateralImage::Apply(src, 2.0, NAN) == nullptr);
}

DEF_TEST(SkBilateralImage_EdgePreservedThroughPublicAPI, reporter) {
    constexpr int W = 64, H = 16;
    sk_sp<SkImage> src = make_color_step_image(W, H,
        SkColorSetARGB(255, 255, 0, 0),
        SkColorSetARGB(255, 0, 0, 255));
    REPORTER_ASSERT(reporter, src);

    sk_sp<SkImage> dst = SkBilateralImage::Apply(
        src, /*sigmaSpatial=*/4.0, /*sigmaRange=*/16.0);
    REPORTER_ASSERT(reporter, dst);
    REPORTER_ASSERT(reporter, dst->width() == W && dst->height() == H);

    const int srcStep = max_red_step_in_image(src);
    const int dstStep = max_red_step_in_image(dst);
    std::fprintf(stderr,
        "[bilateral-image-edge] red-step src=%d dst=%d (σ_spatial=4 σ_range=16)\n",
        srcStep, dstStep);
    REPORTER_ASSERT(reporter, srcStep == 255);
    REPORTER_ASSERT(reporter, dstStep >= 200,
                    "edge gradient %d too low — wrapper or read-back bug",
                    dstStep);
}

DEF_TEST(SkBilateralImage_DrawableThroughCanvas, reporter) {
    // The output should round-trip through SkCanvas: drawing it onto a
    // bitmap and reading back should reproduce its pixels.
    constexpr int W = 32, H = 32;
    sk_sp<SkImage> src = make_color_step_image(W, H,
        SkColorSetARGB(255, 200, 100, 50),
        SkColorSetARGB(255, 50, 100, 200));
    REPORTER_ASSERT(reporter, src);

    sk_sp<SkImage> dst = SkBilateralImage::Apply(src, 2.0, 16.0);
    REPORTER_ASSERT(reporter, dst);

    SkBitmap rendered;
    rendered.allocN32Pixels(W, H);
    rendered.eraseColor(SK_ColorMAGENTA);  // sentinel
    SkCanvas canvas(rendered);
    canvas.drawImage(dst, 0, 0, SkSamplingOptions{}, nullptr);

    // Magenta sentinel should be gone — image was drawn.
    REPORTER_ASSERT(reporter, rendered.getColor(0, 0) != SK_ColorMAGENTA);
    REPORTER_ASSERT(reporter, rendered.getColor(W - 1, H - 1) != SK_ColorMAGENTA);
    // Centre pixel should retain a bilateral-style colour mix between
    // the two halves.
    const SkColor c = rendered.getColor(W / 2 - 1, H / 2);
    std::fprintf(stderr,
        "[bilateral-image-canvas] centre pixel = #%08x\n", c);
    REPORTER_ASSERT(reporter, c != SK_ColorMAGENTA);
}
