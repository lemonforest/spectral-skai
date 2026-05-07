/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Helper: copy the alpha (coverage) channel out of any SkMask::Format
 * into a contiguous A8 buffer. Used by spectral blur, spectral bilateral,
 * and any other primitive that operates on coverage and wants a single
 * code path regardless of source format.
 *
 * The conventions match Skia's existing AlphaIter:
 *   kBW     — 1 bit per pixel, expand 0 → 0x00, 1 → 0xFF.
 *   kA8     — pass-through.
 *   kARGB32 — extract the alpha byte (SkGetPackedA32).
 *   kLCD16  — RGB565 averaged to luminance (r + g + b) / 3.
 */

#ifndef SkExtractAlpha_DEFINED
#define SkExtractAlpha_DEFINED

#include "include/core/SkTypes.h"
#include "include/private/base/SkTemplates.h"
#include "src/core/SkMask.h"

#include <cstdint>
#include <cstring>

// Allocate `*outBuf` to W·H bytes and fill it with the alpha plane of
// `src`. Returns an SkMask wrapping `outBuf` as kA8_Format with
// row-stride = W. Caller must keep `*outBuf` alive while the returned
// mask is in use.
inline SkMask SkExtractAlphaToA8(const SkMask& src,
                                  skia_private::AutoTMalloc<uint8_t>* outBuf) {
    SkASSERT(outBuf != nullptr);
    SkASSERT(src.fImage != nullptr);
    const int W = src.fBounds.width();
    const int H = src.fBounds.height();
    outBuf->reset(SkToSizeT(W) * SkToSizeT(H));
    uint8_t* dst = outBuf->get();

    switch (src.fFormat) {
        case SkMask::kA8_Format:
            for (int y = 0; y < H; ++y) {
                std::memcpy(dst + y * W, src.fImage + y * src.fRowBytes,
                            SkToSizeT(W));
            }
            break;
        case SkMask::kBW_Format: {
            for (int y = 0; y < H; ++y) {
                auto it = SkMask::AlphaIter<SkMask::kBW_Format>(
                    src.fImage + y * src.fRowBytes, 0);
                for (int x = 0; x < W; ++x, ++it) {
                    dst[y * W + x] = *it;
                }
            }
        } break;
        case SkMask::kARGB32_Format: {
            for (int y = 0; y < H; ++y) {
                auto it = SkMask::AlphaIter<SkMask::kARGB32_Format>(
                    reinterpret_cast<const uint32_t*>(
                        src.fImage + y * src.fRowBytes));
                for (int x = 0; x < W; ++x, ++it) {
                    dst[y * W + x] = *it;
                }
            }
        } break;
        case SkMask::kLCD16_Format: {
            for (int y = 0; y < H; ++y) {
                auto it = SkMask::AlphaIter<SkMask::kLCD16_Format>(
                    reinterpret_cast<const uint16_t*>(
                        src.fImage + y * src.fRowBytes));
                for (int x = 0; x < W; ++x, ++it) {
                    dst[y * W + x] = *it;
                }
            }
        } break;
        default:
            SK_ABORT("Unsupported SkMask::Format");
    }

    return SkMask(dst, src.fBounds, SkToU32(W), SkMask::kA8_Format);
}

#endif
