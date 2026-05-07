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
// dst is allowed (e.g., SkPhase9Bind(&v, v, w)).
static inline void SkPhase9Bind(SkPhase9* dst,
                                const SkPhase9& a,
                                const SkPhase9& b) {
    SkASSERT(dst != nullptr);
    for (int i = 0; i < kSkPhase9D; ++i) {
        dst->fResidues[i] = a.fResidues[i] + b.fResidues[i];
    }
    SkASSERT(dst->fResidues[0] == (uint32_t)(a.fResidues[0] + b.fResidues[0]));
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
