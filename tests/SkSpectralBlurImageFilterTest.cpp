/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Public-API integration tests for SkImageFilters::SpectralBlur — the
 * image-filter form of the lattice-Laplacian heat-kernel blur.
 *
 *   1. Factory rejects invalid parameters (non-finite, negative).
 *   2. computeFastBounds outsets by 3σ in each direction.
 *   3. Drawing through the filter via SkCanvas::setImageFilter blurs
 *      a step-edge bitmap (max-gradient drops from 255 toward 0).
 *   4. Serialization round-trips: flatten + deserialize produces a
 *      filter that draws the same pixels.
 */

#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkColor.h"
#include "include/core/SkData.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageFilter.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkPaint.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkSamplingOptions.h"
#include "include/core/SkSurface.h"
#include "include/effects/SkImageFilters.h"
#include "tests/SkSpectralParity.h"
#include "tests/Test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

// Render a step-edge image to an N32 bitmap via canvas + paint with the
// given image filter applied. Returns the bitmap and the max
// horizontal-gradient on its red channel. (For an N32 bitmap, channel
// offset 0 is the platform-dependent first byte; on the build we test
// here with kBGRA, that's blue. The metric is symmetric across
// channels for our greyscale-ish step input, so we check the same byte
// position for src and dst.)
struct RenderResult {
    SkBitmap bm;
    int      gradient;
};

RenderResult render_step_with_filter(int W, int H,
                                      sk_sp<SkImageFilter> filter) {
    SkBitmap src;
    src.allocN32Pixels(W, H);
    {
        SkCanvas srcCanvas(src);
        SkPaint p;
        p.setColor(SK_ColorBLACK);
        srcCanvas.drawRect(SkRect::MakeWH(W / 2, H), p);
        p.setColor(SK_ColorWHITE);
        srcCanvas.drawRect(SkRect::MakeXYWH(W / 2, 0, W / 2, H), p);
    }
    src.setImmutable();

    auto surf = SkSurfaces::Raster(SkImageInfo::MakeN32Premul(W, H));
    SkASSERT(surf);
    surf->getCanvas()->clear(SK_ColorMAGENTA);
    SkPaint paint;
    paint.setImageFilter(std::move(filter));
    surf->getCanvas()->drawImage(src.asImage(), 0, 0,
                                  SkSamplingOptions{}, &paint);

    SkBitmap dst;
    dst.allocN32Pixels(W, H);
    surf->readPixels(dst, 0, 0);

    // Compute the gradient *before* the move — initializer-list elements
    // evaluate left-to-right, and `std::move(dst)` running first would
    // leave `dst.getPixels()` in an unspecified state for the second arg.
    const int g = SkSpectralParity::MaxHorizontalGradientChannel(
        static_cast<const uint8_t*>(dst.getPixels()), W, H,
        /*channelOffset=*/0);
    return {std::move(dst), g};
}

}  // namespace

DEF_TEST(SkSpectralBlurImageFilter_PublicAPI, reporter) {
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralBlur(2.0f, 2.0f, nullptr) != nullptr);
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralBlur(0.0f, 0.0f, nullptr) != nullptr);  // identity-blur OK
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralBlur(-1.0f, 2.0f, nullptr) == nullptr);
    REPORTER_ASSERT(reporter,
        SkImageFilters::SpectralBlur(2.0f, NAN, nullptr) == nullptr);
}

DEF_TEST(SkSpectralBlurImageFilter_FastBoundsOutsetsBySigmaTimes3, reporter) {
    auto f = SkImageFilters::SpectralBlur(4.0f, 6.0f, nullptr);
    REPORTER_ASSERT(reporter, f != nullptr);
    SkRect src = SkRect::MakeXYWH(0, 0, 100, 100);
    SkRect bounds = f->computeFastBounds(src);
    REPORTER_ASSERT(reporter, bounds.fLeft   == src.fLeft   - 12);
    REPORTER_ASSERT(reporter, bounds.fTop    == src.fTop    - 18);
    REPORTER_ASSERT(reporter, bounds.fRight  == src.fRight  + 12);
    REPORTER_ASSERT(reporter, bounds.fBottom == src.fBottom + 18);
}

DEF_TEST(SkSpectralBlurImageFilter_DrawSmearsEdge, reporter) {
    constexpr int W = 64, H = 16;

    // Reference: identity (no filter) should keep the step at 255.
    const RenderResult ref = render_step_with_filter(W, H, nullptr);
    REPORTER_ASSERT(reporter, ref.bm.getColor(0, 0) != SK_ColorMAGENTA);
    REPORTER_ASSERT(reporter, ref.gradient >= 200,
                    "identity reference gradient should preserve the edge: %d",
                    ref.gradient);

    // With the spectral blur applied, the edge should smear.
    auto f = SkImageFilters::SpectralBlur(/*sigmaX=*/4.0f, /*sigmaY=*/4.0f,
                                           nullptr);
    REPORTER_ASSERT(reporter, f != nullptr);
    const RenderResult blurred = render_step_with_filter(W, H, std::move(f));
    REPORTER_ASSERT(reporter, blurred.bm.getColor(0, 0) != SK_ColorMAGENTA);

    std::fprintf(stderr,
        "[spectral-blur-imagefilter] ref-edge=%d blurred-edge=%d (σ=4)\n",
        ref.gradient, blurred.gradient);
    REPORTER_ASSERT(reporter, blurred.gradient < ref.gradient / 2,
                    "spectral blur should smear the edge: ref=%d blurred=%d",
                    ref.gradient, blurred.gradient);
}

DEF_TEST(SkSpectralBlurImageFilter_SerializationRoundTrip, reporter) {
    auto f = SkImageFilters::SpectralBlur(3.5f, 2.5f, nullptr);
    REPORTER_ASSERT(reporter, f != nullptr);

    sk_sp<SkData> data = f->serialize();
    REPORTER_ASSERT(reporter, data && data->size() > 0);

    auto f2 = SkImageFilter::Deserialize(data->data(), data->size());
    REPORTER_ASSERT(reporter, f2 != nullptr);

    // Both should produce identical output.
    constexpr int W = 32, H = 32;
    const RenderResult r1 = render_step_with_filter(W, H, f);
    const RenderResult r2 = render_step_with_filter(W, H, f2);
    REPORTER_ASSERT(reporter,
        std::memcmp(r1.bm.getAddr(0, 0), r2.bm.getAddr(0, 0),
                    static_cast<size_t>(W) * H * 4) == 0,
        "deserialized spectral-blur image filter should match original");
}
