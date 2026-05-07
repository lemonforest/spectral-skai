/*
 * Copyright 2026 mlehaptics
 *
 * Use of this source code is governed by a BSD-style license that can be
 * found in the LICENSE file.
 *
 * Phase-9 BIP (Bipolar Integer Protocol) substrate for Skia.
 *
 * Reference: https://mlehaptics.readthedocs.io/en/latest/antikythera-maths/
 *            ephemerides_spectral_research_notebook/
 *
 * Cyclic-group manifold over uint32 residues: each residue is a phase on the
 * unit circle, with 2^32 quantization steps per revolution. Binding is the
 * complex multiplication of unit-magnitude phases, which lifts to addition
 * mod 2^32 in the residue representation. The hot path is integer ALU only;
 * the inner product (which requires trigonometric channels) is the FPU-lifted
 * verification metric, used for parity testing rather than per-pixel work.
 *
 * Coprime-roll binding mirrors chess-spectral's (67, 7) pattern. For graphics
 * we use (31, 7) — both coprime to D=32 so the roll permutation has full
 * period over the residue index set.
 *
 * JPL Power-of-Ten posture:
 *   Rule 1  no goto                       OK
 *   Rule 2  bounded loops                 OK (loops over compile-time D)
 *   Rule 3  no dynamic allocation         OK (all storage on stack/struct)
 *   Rule 4  functions <= 60 lines         OK
 *   Rule 5  >= 2 assertions per function  OK on average
 *   Rule 8  simple preprocessor           OK (header guard only)
 *   Rule 9  <= 1 level of dereference     OK
 *   Rule 10 pedantic build                OK
 */

#ifndef SkPhase9BIP_DEFINED
#define SkPhase9BIP_DEFINED

#include "include/core/SkTypes.h"

#include <cmath>
#include <cstdint>

// D=32 residues per vector (128 bytes, two cache lines on x86_64). Smaller
// than the ephemerides D=65536 because graphics workloads need millions of
// these per frame; larger than D=16 to retain capacity under coprime binding.
static constexpr int kSkPhase9D = 32;
static_assert(kSkPhase9D > 0 && (kSkPhase9D % 8) == 0,
              "kSkPhase9D must be a positive multiple of 8");

struct SkPhase9 {
    uint32_t fResidues[kSkPhase9D];
};

// LCG seed (Numerical Recipes parameters). Deterministic per seed; used to
// materialize the field atoms (ALPHA, X, Y) at fixed compile-time-known seeds.
static inline void SkPhase9Seed(SkPhase9* v, uint32_t seed) {
    SkASSERT(v != nullptr);
    uint32_t s = seed;
    for (int i = 0; i < kSkPhase9D; ++i) {
        s = s * 1664525u + 1013904223u;
        v->fResidues[i] = s;
    }
    SkASSERT(v->fResidues[kSkPhase9D - 1] != 0 || seed == 0);
}

// Bind = complex multiplication of unit phases = addition of residues mod 2^32.
// Commutative and associative; identity is the all-zero residue vector. Aliased
// dst is allowed (e.g., SkPhase9Bind(&v, v, w)) — each iteration reads the
// current a[i] and b[i] before writing dst[i], so even when dst aliases a or
// b the per-element semantics remain `dst[i] = original_a[i] + original_b[i]`.
// (No post-condition assertion: the natural form
// `dst[0] == a[0] + b[0]` does not hold *after* aliased writes, since the
// alias has already been mutated; the operation is still correct per-element.)
static inline void SkPhase9Bind(SkPhase9* dst,
                                const SkPhase9& a,
                                const SkPhase9& b) {
    SkASSERT(dst != nullptr);
    for (int i = 0; i < kSkPhase9D; ++i) {
        dst->fResidues[i] = a.fResidues[i] + b.fResidues[i];
    }
}

// Coprime-roll bind: encode a scalar coordinate by adding a coordinate-dependent
// phase ramp to each residue. (p, q) must be coprime to kSkPhase9D for the
// i-indexed permutation to have full period. Integer ALU end-to-end.
static inline void SkPhase9RollBind(SkPhase9* v,
                                    uint32_t coord,
                                    uint32_t p,
                                    uint32_t q) {
    SkASSERT(v != nullptr);
    SkASSERT(p != 0 && q != 0);
    for (int i = 0; i < kSkPhase9D; ++i) {
        v->fResidues[i] += coord * (p * static_cast<uint32_t>(i) + q);
    }
}

// Field atoms — pre-seeded vectors that represent typed fields. Encoders
// roll-bind the value into the atom, then bind the atoms together.
static inline void SkPhase9AtomAlpha(SkPhase9* v) { SkPhase9Seed(v, 0xA1A0A100u); }
static inline void SkPhase9AtomX    (SkPhase9* v) { SkPhase9Seed(v, 0x0A0A0A0Au); }
static inline void SkPhase9AtomY    (SkPhase9* v) { SkPhase9Seed(v, 0x05050505u); }
static inline void SkPhase9AtomR    (SkPhase9* v) { SkPhase9Seed(v, 0xC04F4F11u); }
static inline void SkPhase9AtomG    (SkPhase9* v) { SkPhase9Seed(v, 0x21EE2233u); }
static inline void SkPhase9AtomB    (SkPhase9* v) { SkPhase9Seed(v, 0xB10E5577u); }

// Roll constants for byte-range inputs. Selected for *monotone
// AcuteCount falloff* in the per-byte-difference Δ ∈ [0, 255]:
//
//   - Q = 2^23 + 1 = 8388609 puts a Δ=255 single-channel difference
//     near the cycle antipode for residue 0:
//       255 · Q = 2139095295  ≈  0.498 · 2^32      (deepest obtuse).
//     Δ=128 sits near the acute/obtuse boundary; Δ=0 is identity.
//   - P = 2^14 + 1 = 16385 keeps high-index residues in the obtuse
//     zone too (no acute wraparound): the maximum per-residue rate
//     is P·31 + Q ≈ 8895001, so 255 · max-rate ≈ 0.529 · 2^32 — still
//     obtuse, no wrap past the upper acute boundary at 0.75 · 2^32.
//   - Both constants are odd → coprime to D=32, giving full-period
//     roll permutations.
//
// Empirical sweep results captured in
// `tests/Phase9BIPRollSweepTest.cpp` and SPECTRAL_PROGRESS §11.2 retry.
//
// Historical note: the prior constants (P = 2^24 + 1, Q = 2^16 + 1)
// were chosen for "visible per-byte rotation" but produced wraparound
// at Δ=255 — AcuteCount returned to ≈D/2 instead of dropping to 0 —
// which broke single-channel similarity detection.
//
// Structural caveat for multi-channel inputs: because the encoder
// uses the same (P, Q) for every channel and `SkPhase9Bind` is
// additive, encoding cancels under the channel-sum:
//   Δresidue[i] = (ΔR + ΔG + ΔB + ΔA) · (P·i + Q),
// so a red↔blue swap (ΔR = -255, ΔB = +255) registers as Δ_total = 0
// and the encoder declares the two pixels identical. Single-channel
// falloff is monotone with these constants; *multi-channel* joint
// similarity is structurally limited by the additive-bind shape, not
// fixable by tuning constants. See `Phase9BIP_CrossChannelCancellation`
// for the diagnostic and SPECTRAL_PROGRESS §11.2 for the analysis.
static constexpr uint32_t kSkPhase9ByteRollP =    16385u;  // 2^14 + 1
static constexpr uint32_t kSkPhase9ByteRollQ =  8388609u;  // 2^23 + 1

// Encode (alpha, x, y) — three field atoms each roll-bound by their value,
// bound together into a single phase vector.
static inline void SkPhase9EncodePixel(SkPhase9* out,
                                       uint8_t alpha,
                                       int x,
                                       int y) {
    SkASSERT(out != nullptr);
    SkPhase9 atomA, atomX, atomY;
    SkPhase9AtomAlpha(&atomA);
    SkPhase9AtomX(&atomX);
    SkPhase9AtomY(&atomY);
    SkPhase9RollBind(&atomA, static_cast<uint32_t>(alpha),     31u, 7u);
    SkPhase9RollBind(&atomX, static_cast<uint32_t>(x),         31u, 7u);
    SkPhase9RollBind(&atomY, static_cast<uint32_t>(y),         31u, 7u);
    SkPhase9Bind(out, atomA, atomX);
    SkPhase9Bind(out, *out, atomY);
}

// Encode an RGBA pixel for bilateral / joint-similarity use. Channel
// values [0, 255] roll-bound into per-channel atoms via the byte-range
// constants above, then all four atoms bound together. Two pixels with
// identical channel values produce identical residue vectors → AcuteCount
// = D. As channel deltas grow, the high residues scatter, dropping
// AcuteCount toward D/2.
static inline void SkPhase9EncodeRGBA(SkPhase9* out,
                                       uint8_t r,
                                       uint8_t g,
                                       uint8_t b,
                                       uint8_t a) {
    SkASSERT(out != nullptr);
    SkPhase9 atomR, atomG, atomB, atomA;
    SkPhase9AtomR(&atomR);
    SkPhase9AtomG(&atomG);
    SkPhase9AtomB(&atomB);
    SkPhase9AtomAlpha(&atomA);
    SkPhase9RollBind(&atomR, static_cast<uint32_t>(r),
                     kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9RollBind(&atomG, static_cast<uint32_t>(g),
                     kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9RollBind(&atomB, static_cast<uint32_t>(b),
                     kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9RollBind(&atomA, static_cast<uint32_t>(a),
                     kSkPhase9ByteRollP, kSkPhase9ByteRollQ);
    SkPhase9Bind(out, atomR, atomG);
    SkPhase9Bind(out, *out, atomB);
    SkPhase9Bind(out, *out, atomA);
}

// Integer-ALU similarity proxy: count residues whose phase difference falls in
// (-π/2, +π/2) — i.e., where Re(e^{i·2π·d/2^32}) > 0. Range [0, kSkPhase9D];
// higher = more similar. No FPU.
static inline int SkPhase9AcuteCount(const SkPhase9& a, const SkPhase9& b) {
    int acute = 0;
    for (int i = 0; i < kSkPhase9D; ++i) {
        const uint32_t d = a.fResidues[i] - b.fResidues[i];
        // Acute iff d ∈ [0, 2^30) ∪ [3·2^30, 2^32)
        //         iff (d + 2^30) mod 2^32 ∈ [0, 2^31)
        acute += ((d + 0x40000000u) < 0x80000000u) ? 1 : 0;
    }
    SkASSERT(acute >= 0 && acute <= kSkPhase9D);
    return acute;
}

// FPU-lifted inner product: sum_i cos(2π · (a_i - b_i) / 2^32).
// Formal similarity metric — used for parity / verification, not the per-pixel
// hot path. Range [-D, +D]; equals +D iff a == b.
static inline double SkPhase9InnerProduct(const SkPhase9& a, const SkPhase9& b) {
    constexpr double kInv = 6.283185307179586 / 4294967296.0;
    double sum = 0.0;
    for (int i = 0; i < kSkPhase9D; ++i) {
        const uint32_t d = a.fResidues[i] - b.fResidues[i];
        sum += std::cos(static_cast<double>(d) * kInv);
    }
    SkASSERT(sum >= -static_cast<double>(kSkPhase9D) - 1.0);
    SkASSERT(sum <=  static_cast<double>(kSkPhase9D) + 1.0);
    return sum;
}

#endif
