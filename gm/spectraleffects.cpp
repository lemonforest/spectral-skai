/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * GM coverage for the spectral effects family. Each GM here is the
 * canonical visual demo of one primitive — what a reviewer should look
 * at to decide whether the effect "looks right." The Skia gold infra
 * runs every GM through every backend (CPU, Ganesh-GL, Vulkan,
 * Graphite-Metal, etc.) and diffs against goldens; new GMs auto-mint
 * goldens on first run.
 *
 *   spectralblur          — vanilla Blur next to SpectralBlur on
 *                            matched (σ, σ_y) tuples.
 *   spectraldropshadow    — vanilla DropShadow next to SpectralDropShadow.
 *   spectralbilateral     — bilateral smoothing on a colour-edge image
 *                            via SkBilateralImage::Apply.
 *   spectralnoise         — four power-spectrum profiles
 *                            (white, pink, brown, blue) tiled.
 *   spectralsdf           — heat-kernel SDF visualised as a luminance
 *                            ramp with explicit isolines.
 *
 * Visual targets (what a reviewer should check by eye):
 *
 *   - blur and shadow GMs: the spectral output looks visually
 *     indistinguishable from the vanilla Gaussian at the chosen σ
 *     (parity tests already nail the numbers; the GM is for the
 *     "looks like a Gaussian blur" gut check).
 *   - bilateral GM: the colour edge stays *crisp* (no smearing) while
 *     the interior of each colour region smooths.
 *   - noise GM: each profile has the distinct spatial roughness its
 *     spectrum predicts (white=salt-and-pepper, pink=natural,
 *     brown=blob, blue=high-frequency dither texture).
 *   - SDF GM: the isolines are concentric circles around the disk,
 *     spaced by σ (the asymptotic regime). Departure from that
 *     spacing near the boundary is the documented Varadhan bias
 *     (SPECTRAL_PROGRESS §16.4).
 */

#include "gm/gm.h"
#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkColor.h"
#include "include/core/SkImage.h"
#include "include/core/SkImageInfo.h"
#include "include/core/SkMaskFilter.h"
#include "include/core/SkPaint.h"
#include "include/core/SkRect.h"
#include "include/core/SkRefCnt.h"
#include "include/core/SkScalar.h"
#include "include/core/SkShader.h"
#include "include/core/SkSurface.h"
#include "include/effects/SkBilateralImage.h"
#include "include/effects/SkImageFilters.h"
#include "include/effects/SkSpectralNoiseShader.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkSpectralDistanceField.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kSwatchW = 96;
constexpr int kSwatchH = 96;

// Build a small RGBA colour-edge bitmap suitable for visual bilateral
// inspection: two solid-colour regions separated by a vertical seam,
// with a small bit of intra-region noise so the smoothing is visible
// in flat regions but the seam should remain crisp.
sk_sp<SkImage> make_color_edge_image() {
    SkBitmap bm;
    bm.allocPixels(SkImageInfo::Make(kSwatchW, kSwatchH,
                                      kRGBA_8888_SkColorType,
                                      kUnpremul_SkAlphaType));
    uint8_t* p = static_cast<uint8_t*>(bm.getPixels());
    // Pseudo-random low-amplitude jitter per pixel; same seed each call.
    uint32_t s = 0xC04F4F11u;
    auto next = [&]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<int>((s >> 24) & 0x1F);  // 0..31
    };
    for (int y = 0; y < kSwatchH; ++y) {
        for (int x = 0; x < kSwatchW; ++x) {
            const int j = next();
            uint8_t* px = p + (y * kSwatchW + x) * 4;
            if (x < kSwatchW / 2) {
                px[0] = static_cast<uint8_t>(220 + j); // R
                px[1] = static_cast<uint8_t>(60 + j);  // G
                px[2] = static_cast<uint8_t>(60 + j);  // B
            } else {
                px[0] = static_cast<uint8_t>(60 + j);
                px[1] = static_cast<uint8_t>(60 + j);
                px[2] = static_cast<uint8_t>(220 + j);
            }
            px[3] = 255;
        }
    }
    return bm.asImage();
}

// A simple shape-with-text test pattern; same input is used for blur
// and drop-shadow GMs so reviewers can compare directly.
void draw_test_shape(SkCanvas* canvas, SkScalar w, SkScalar h) {
    SkPaint paint;
    paint.setAntiAlias(true);
    paint.setColor(SK_ColorBLACK);
    canvas->drawCircle(w * 0.5f, h * 0.5f, std::min(w, h) * 0.35f, paint);
}

}  // namespace

// ---- Blur: vanilla vs spectral ----------------------------------------------

DEF_SIMPLE_GM(spectralblur, canvas, 4 * kSwatchW + 40, 2 * kSwatchH + 30) {
    canvas->clear(0xFFCCCCCC);
    canvas->translate(8, 8);
    const SkScalar sigmas[] = { 2.0f, 4.0f, 8.0f, 16.0f };

    // Row 0 — vanilla Gaussian.
    for (size_t i = 0; i < std::size(sigmas); ++i) {
        canvas->save();
        canvas->translate(SkIntToScalar(i * (kSwatchW + 4)), 0);
        SkPaint paint;
        paint.setImageFilter(SkImageFilters::Blur(sigmas[i], sigmas[i], nullptr));
        canvas->saveLayer(SkRect::MakeWH(kSwatchW, kSwatchH), &paint);
        draw_test_shape(canvas, kSwatchW, kSwatchH);
        canvas->restore();
        canvas->restore();
    }
    // Row 1 — spectral.
    canvas->translate(0, kSwatchH + 8);
    for (size_t i = 0; i < std::size(sigmas); ++i) {
        canvas->save();
        canvas->translate(SkIntToScalar(i * (kSwatchW + 4)), 0);
        SkPaint paint;
        paint.setImageFilter(
            SkImageFilters::SpectralBlur(sigmas[i], sigmas[i], nullptr));
        canvas->saveLayer(SkRect::MakeWH(kSwatchW, kSwatchH), &paint);
        draw_test_shape(canvas, kSwatchW, kSwatchH);
        canvas->restore();
        canvas->restore();
    }
}

// ---- Drop shadow: vanilla vs spectral ---------------------------------------

DEF_SIMPLE_GM(spectraldropshadow, canvas,
              4 * kSwatchW + 40, 2 * kSwatchH + 30) {
    canvas->clear(0xFFEEEEEE);
    canvas->translate(8, 8);
    struct Args { SkScalar dx, dy, sx, sy; };
    const Args a[] = {
        { 4, 4, 2, 2 }, { 6, 6, 4, 4 }, { 8, 8, 6, 6 }, { 10, 10, 10, 10 },
    };

    // Row 0 — vanilla.
    for (size_t i = 0; i < std::size(a); ++i) {
        canvas->save();
        canvas->translate(SkIntToScalar(i * (kSwatchW + 4)), 0);
        SkPaint paint;
        paint.setImageFilter(SkImageFilters::DropShadow(
            a[i].dx, a[i].dy, a[i].sx, a[i].sy, SK_ColorBLACK, nullptr));
        canvas->saveLayer(SkRect::MakeWH(kSwatchW, kSwatchH), &paint);
        draw_test_shape(canvas, kSwatchW, kSwatchH);
        canvas->restore();
        canvas->restore();
    }
    // Row 1 — spectral.
    canvas->translate(0, kSwatchH + 8);
    for (size_t i = 0; i < std::size(a); ++i) {
        canvas->save();
        canvas->translate(SkIntToScalar(i * (kSwatchW + 4)), 0);
        SkPaint paint;
        paint.setImageFilter(SkImageFilters::SpectralDropShadow(
            a[i].dx, a[i].dy, a[i].sx, a[i].sy, SK_ColorBLACK, nullptr));
        canvas->saveLayer(SkRect::MakeWH(kSwatchW, kSwatchH), &paint);
        draw_test_shape(canvas, kSwatchW, kSwatchH);
        canvas->restore();
        canvas->restore();
    }
}

// ---- Bilateral: edge-preserving smoothing on a colour edge ------------------

DEF_SIMPLE_GM(spectralbilateral, canvas, 3 * kSwatchW + 30, kSwatchH + 20) {
    canvas->clear(0xFFCCCCCC);
    canvas->translate(8, 8);

    sk_sp<SkImage> src = make_color_edge_image();
    SkSamplingOptions sampling;

    // Cell 0 — source.
    canvas->drawImage(src, 0, 0, sampling, nullptr);

    // Cell 1 — bilateral with σ_range = 16: the seam should stay crisp,
    // while the per-pixel jitter inside each region smooths out.
    canvas->save();
    canvas->translate(kSwatchW + 8, 0);
    sk_sp<SkImage> bilat = SkBilateralImage::Apply(
        src, /*sigmaSpatial=*/3.0, /*sigmaRange=*/16.0);
    if (bilat) canvas->drawImage(bilat, 0, 0, sampling, nullptr);
    canvas->restore();

    // Cell 2 — bilateral with σ_range = 1e6: range gate effectively
    // disabled; this is what a pure colour-channel Gaussian looks like.
    canvas->save();
    canvas->translate(2 * (kSwatchW + 8), 0);
    sk_sp<SkImage> gaussLike = SkBilateralImage::Apply(
        src, /*sigmaSpatial=*/3.0, /*sigmaRange=*/1.0e6);
    if (gaussLike) canvas->drawImage(gaussLike, 0, 0, sampling, nullptr);
    canvas->restore();
}

// ---- Noise: four power-spectrum profiles tiled side by side -----------------

DEF_SIMPLE_GM(spectralnoise, canvas, 4 * kSwatchW + 40, kSwatchH + 20) {
    canvas->clear(0xFF888888);
    canvas->translate(8, 8);

    const struct {
        SkSpectralNoiseProfile profile;
        const char*            label;
    } rows[] = {
        { SkSpectralNoiseProfile::kWhite, "white" },
        { SkSpectralNoiseProfile::kPink,  "pink"  },
        { SkSpectralNoiseProfile::kBrown, "brown" },
        { SkSpectralNoiseProfile::kBlue,  "blue"  },
    };
    for (size_t i = 0; i < std::size(rows); ++i) {
        canvas->save();
        canvas->translate(SkIntToScalar(i * (kSwatchW + 8)), 0);
        SkPaint paint;
        paint.setShader(SkShaders::SpectralNoise(
            kSwatchW, kSwatchH, rows[i].profile, /*seed=*/0xDEADBEEFu));
        canvas->drawRect(SkRect::MakeWH(kSwatchW, kSwatchH), paint);
        canvas->restore();
    }
}

// ---- SDF: heat-kernel distance field rendered as luminance + isolines -------
//
// Renders the unsigned heat-kernel distance field of a centred disk
// as a luminance bitmap (clipped at 4σ), then overlays explicit
// black isolines at d = σ, 2σ, 3σ. With σ=4 and a 12-pixel disk
// these should appear as concentric circles.

DEF_SIMPLE_GM(spectralsdf, canvas, kSwatchW * 2 + 30, kSwatchH + 20) {
    canvas->clear(0xFFCCCCCC);
    canvas->translate(8, 8);

    const int W = kSwatchW, H = kSwatchH;
    skia_private::AutoTMalloc<uint8_t> mask(W * H);
    const int   cx = W / 2, cy = H / 2;
    const float r  = std::min(W, H) * 0.25f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
            mask[y * W + x] =
                (dx * dx + dy * dy <= r * r) ? 255 : 0;
        }
    }

    skia_private::AutoTMalloc<float> dist(W * H);
    const double sigma = 4.0;
    SkSpectralDistanceFieldA8(W, H, mask.get(), dist.get(), sigma);

    // Bake to two bitmaps: cell 0 source mask, cell 1 SDF luminance.
    SkBitmap left, right;
    left.allocN32Pixels(W, H);
    right.allocN32Pixels(W, H);
    uint8_t*  ml = static_cast<uint8_t*>(left.getPixels());
    uint8_t*  mr = static_cast<uint8_t*>(right.getPixels());
    const float maxD = static_cast<float>(4.0 * sigma);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int i = y * W + x;
            const uint8_t v = mask[i];
            ml[i * 4 + 0] = v; ml[i * 4 + 1] = v;
            ml[i * 4 + 2] = v; ml[i * 4 + 3] = 255;

            // Luminance ramp: clamp d to [0, 4σ], invert (close=bright).
            float d = dist[i];
            if (d > maxD) d = maxD;
            uint8_t lum = static_cast<uint8_t>(
                255.0f * (1.0f - d / maxD) + 0.5f);
            // Black isolines at σ, 2σ, 3σ (within ±0.5 px tolerance).
            for (float k : {1.0f, 2.0f, 3.0f}) {
                if (std::fabs(d - k * sigma) < 0.5f) lum = 0;
            }
            mr[i * 4 + 0] = lum; mr[i * 4 + 1] = lum;
            mr[i * 4 + 2] = lum; mr[i * 4 + 3] = 255;
        }
    }
    SkSamplingOptions sampling;
    canvas->drawImage(left.asImage(), 0, 0, sampling, nullptr);
    canvas->drawImage(right.asImage(), kSwatchW + 8, 0, sampling, nullptr);
}
