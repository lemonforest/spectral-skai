/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Spectral image-filter benchmarks paired with their vanilla-Skia
 * counterparts. The perf bots will run both rows of every pairing,
 * letting reviewers see the cost of the spectral path against the
 * production Gaussian / drop shadow at identical (W, H, σ) tuples
 * without leaving the dashboard.
 *
 * Method: same checkerboard input, same output canvas, same draw call
 * shape — only the SkImageFilter under test changes. Each pairing is a
 * matched (vanilla, spectral) pair so the side-by-side rows on the
 * dashboard are directly comparable.
 *
 * What the numbers tell you: the spectral DCT path's complexity is
 * O(W·H·log(W+H)) and is *flat in σ* (the σ enters through
 * pointwise multiplication on the DCT coefficients, not through a
 * widening kernel). The vanilla Gaussian's cost grows roughly as
 * 6σ-radius separable convolution. Crossover regime is around σ ≈
 * 30-50 on the CPU; below that the vanilla path is decisively faster,
 * above that the spectral path catches up. The bench numbers should
 * make that tradeoff visible per-CL.
 */

#include "bench/Benchmark.h"
#include "include/core/SkBitmap.h"
#include "include/core/SkCanvas.h"
#include "include/core/SkPaint.h"
#include "include/core/SkString.h"
#include "include/effects/SkImageFilters.h"

namespace {

constexpr int kSmallW = 64;
constexpr int kSmallH = 64;
constexpr int kLargeW = 256;
constexpr int kLargeH = 256;

sk_sp<SkImage> make_checkerboard(int width, int height) {
    SkBitmap bm;
    bm.allocN32Pixels(width, height);
    SkCanvas canvas(bm);
    canvas.clear(0x00000000);
    SkPaint dark; dark.setColor(0xFF804020);
    SkPaint light; light.setColor(0xFF244484);
    for (int y = 0; y < height; y += 16) {
        for (int x = 0; x < width; x += 16) {
            canvas.save();
            canvas.translate(SkIntToScalar(x), SkIntToScalar(y));
            canvas.drawRect(SkRect::MakeXYWH(0, 0, 8, 8), dark);
            canvas.drawRect(SkRect::MakeXYWH(8, 0, 8, 8), light);
            canvas.drawRect(SkRect::MakeXYWH(0, 8, 8, 8), light);
            canvas.drawRect(SkRect::MakeXYWH(8, 8, 8, 8), dark);
            canvas.restore();
        }
    }
    return bm.asImage();
}

enum class BlurFlavour { kVanilla, kSpectral };

class SpectralBlurPairBench : public Benchmark {
public:
    SpectralBlurPairBench(BlurFlavour flavour, SkScalar sigma, bool small)
        : fFlavour(flavour), fSigma(sigma), fSmall(small) {
        fName.printf("spectralpair_blur_%s_%s_s%.0f",
                     flavour == BlurFlavour::kVanilla ? "vanilla" : "spectral",
                     small ? "small" : "large",
                     sigma);
    }

protected:
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        if (fImage) return;
        fImage = make_checkerboard(fSmall ? kSmallW : kLargeW,
                                    fSmall ? kSmallH : kLargeH);
    }

    void onDraw(int loops, SkCanvas* canvas) override {
        SkPaint paint;
        paint.setImageFilter(fFlavour == BlurFlavour::kVanilla
            ? SkImageFilters::Blur(fSigma, fSigma, nullptr)
            : SkImageFilters::SpectralBlur(fSigma, fSigma, nullptr));
        SkSamplingOptions sampling;
        for (int i = 0; i < loops; ++i) {
            canvas->drawImage(fImage, 0, 0, sampling, &paint);
        }
    }

private:
    SkString       fName;
    BlurFlavour    fFlavour;
    SkScalar       fSigma;
    bool           fSmall;
    sk_sp<SkImage> fImage;
};

class SpectralDropShadowPairBench : public Benchmark {
public:
    SpectralDropShadowPairBench(BlurFlavour flavour, SkScalar sigma, bool small)
        : fFlavour(flavour), fSigma(sigma), fSmall(small) {
        fName.printf("spectralpair_dropshadow_%s_%s_s%.0f",
                     flavour == BlurFlavour::kVanilla ? "vanilla" : "spectral",
                     small ? "small" : "large",
                     sigma);
    }

protected:
    const char* onGetName() override { return fName.c_str(); }

    void onDelayedSetup() override {
        if (fImage) return;
        fImage = make_checkerboard(fSmall ? kSmallW : kLargeW,
                                    fSmall ? kSmallH : kLargeH);
    }

    void onDraw(int loops, SkCanvas* canvas) override {
        SkPaint paint;
        const SkScalar dx = 4, dy = 4;
        const SkColor  c  = SK_ColorBLACK;
        paint.setImageFilter(fFlavour == BlurFlavour::kVanilla
            ? SkImageFilters::DropShadow(dx, dy, fSigma, fSigma, c, nullptr)
            : SkImageFilters::SpectralDropShadow(dx, dy, fSigma, fSigma, c,
                                                  nullptr));
        SkSamplingOptions sampling;
        for (int i = 0; i < loops; ++i) {
            canvas->drawImage(fImage, 0, 0, sampling, &paint);
        }
    }

private:
    SkString       fName;
    BlurFlavour    fFlavour;
    SkScalar       fSigma;
    bool           fSmall;
    sk_sp<SkImage> fImage;
};

}  // namespace

// Blur pairings — small canvas (64×64) and large (256×256), sigma 2/4/8.
// The 64×64 / σ=2 row is the cheapest — vanilla wins by orders of
// magnitude. The 256×256 / σ=8 row is where the spectral path's
// flat-in-σ cost starts to look interesting.
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla,  2, true);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral, 2, true);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla,  4, true);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral, 4, true);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla,  8, true);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral, 8, true);)

DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla,  4, false);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral, 4, false);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla, 16, false);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral,16, false);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kVanilla, 32, false);)
DEF_BENCH(return new SpectralBlurPairBench(BlurFlavour::kSpectral,32, false);)

// Drop-shadow pairings — same matched-row structure, different filter.
// Comparable to the blur rows because the shadow chain is just blur +
// flood + composite, so the cost differential traces the blur primitive.
DEF_BENCH(return new SpectralDropShadowPairBench(BlurFlavour::kVanilla,  4, true);)
DEF_BENCH(return new SpectralDropShadowPairBench(BlurFlavour::kSpectral, 4, true);)
DEF_BENCH(return new SpectralDropShadowPairBench(BlurFlavour::kVanilla,  8, false);)
DEF_BENCH(return new SpectralDropShadowPairBench(BlurFlavour::kSpectral, 8, false);)
