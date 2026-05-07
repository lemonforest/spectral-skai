# Spectral framework — Skia integration TODO

This branch (`spectral-faithful`) ports the antikythera-maths spectral
framework to Skia primitives that have a natural lattice-Laplacian /
graph-eigendecomposition interpretation. The mask blur is the first
primitive landed; this file lists what comes next, in rough priority order.

**Checkbox convention:**
- `[ ]` — not yet attempted
- `[x]` — done; details in commit history or `SPECTRAL_PROGRESS.md`
- `[-]` — considered and decided against, with reasoning recorded inline.
        Distinguishes "looked at it, no" from "haven't gotten to it."

Substrate already in place:

- `src/core/SkPhase9BIP.h` — uint32 residue vectors, coprime-roll binding,
  integer-ALU acute-count similarity, FPU-lifted inner product. Reusable
  whenever a primitive wants to *encode* graphics state into HD space
  (e.g., bilateral / state-dependent diffusion).
- `src/core/SkRadix2FFT.{h,cpp}` — minimal radix-2 complex FFT, pow-2
  lengths only.
- `src/core/SkLatticeDCT.{h,cpp}` — DCT-II / DCT-III on the lattice
  Laplacian eigenbasis (Neumann BC), with FFT fast path and direct fallback.
  `SkApplyLatticeHeatKernel` applies `exp(-(σ²/2)·λ_{k,l})` per coefficient.

## Tier 1 — finish the blur story

### 1. Make the FFT-DCT actually fast
The current radix-2 FFT is correct but its constants dominate at typical
mask sizes. Concrete work, in payoff order:

- [x] **Precompute twiddle tables** keyed on `N`. Hoist `cos`/`sin` out of
      the butterfly inner loop. *(Done: SkRadix2FFTComputeTwiddles +
      SkRadix2FFTWithTwiddles, hoisted into transform_2d once per blur.)*
- [x] **Length-N FFT for real input** via Makhoul (permute + length-N
      complex FFT, halves prior length-2N cost). *(Done.)*
      A further ~2× available by exploiting that `z` is real with a true
      real-input FFT (Bergland / pack-and-split) — not yet implemented.
- [x] **Single-arena scratch in `transform_2d`**. Six AutoTMallocs → one,
      sub-allocated with alignment-aware `arena_alloc<T>()`. *(Done.)*
- [x] **Skip the column transpose**. Replaced strided column-pass access
      with: row pass → cache-blocked B×B transpose (B=8) → row pass on
      transposed layout → final transpose. Two contiguous row passes;
      no stride-W loops. *(Done.)*
- [x] **SIMD heat-kernel transfer + precomputed decay tables.**
      `SkApplyLatticeHeatKernel` was calling `exp()` inside the inner
      loop (W·H exp calls). Now W + H exp calls + skvx::Vec<4, double>
      multiply. *(Done.)*
- [x] **Length-N real FFT** for real input. Implemented via length-(N/2)
      complex FFT + Makhoul-style pack/unsplit. *(Done.)*
- [x] **SOA refactor of SkRadix2FFT.** `SkComplex` (AOS) replaced with
      separate `double* re, im` arrays. Twiddles same. *(Done.)*
- [x] **SIMD radix-2 butterflies on the final stage.** Last stage has
      stride=1 in the twiddle table → `skvx::Vec<4, double>` works
      cleanly. *(Done.)*
- [-] **SIMD on earlier butterfly stages.** Needs a Stockham FFT layout
      that alternates between two buffers and reorders data each stage
      so twiddle access stays stride-1. Substantial rewrite; the gain
      is bounded — release-build numbers show the σ regime where DCT
      beats Gaussian doesn't shift much with further FFT speedup.
      *Decided against:* the algorithmic crossover (σ ≈ 384 on a 128² grid)
      is set by complexity, not the constants Stockham would close.
- [-] **Mixed-radix / Bluestein for non-pow-2 N.** Bluestein converts
      a length-N DFT to three FFTs of length M ≥ 2N − 1. For our blur
      dims (e.g., dst=88 padded to 128), pad-to-pow-2 runs ONE length-128
      FFT (≈896 ops); Bluestein would run THREE length-256 FFTs
      (≈6144 ops) — 7× slower, plus 3× the working memory. Pad-to-pow-2
      is correct here. Mixed-radix radix-2/3 could help for sizes that
      factor as 2^a · 3^b (96, 144, 192) but not for arbitrary
      blur-derived sizes. *Decided against* unless we can constrain
      blur dst dimensions to "nice" factors.

Acceptance: spectral DCT path matches separable Gaussian wall-clock at σ ≥ 8
in release build at typical text-rendering mask sizes.

### 2. Cover the remaining mask formats
- [x] **All four mask formats — BW, A8, ARGB32, LCD16.** New
      `SkSpectralMaskBlur` (no format suffix) dispatches by
      `src.fFormat`: A8 direct, the others via `SkExtractAlphaToA8`
      using the standard `SkMask::AlphaIter` conventions (BW: 1 bit
      → 0/255, ARGB32: alpha byte, LCD16: averaged RGB565). Output is
      always A8, matching `SkMaskBuilder::PrepareDestination`. The
      same helper extends `SkBilateralMaskFilterImpl::filterMask` to
      accept all formats. Tests: `SpectralMaskBlurARGB32Equals_A8AlphaChannel`
      proves byte-equivalent output between A8 and ARGB32 paths;
      `SpectralMaskBlurBW_ProducesValidOutput` and the
      `SkBilateralMaskFilter_Accepts{ARGB32,BW}` tests cover format
      acceptance.

### 3. Anisotropic σ (`sigmaW ≠ sigmaH`)
- [x] **DCT path** — already handled per-axis σ via
      `SkApplyLatticeHeatKernel`'s separate decay tables.
- [x] **FwdEuler path** — when `σ_x ≈ σ_y` (within 5%), runs the
      calibrated 2D 5-point integer scheme as before. When σ_x ≠ σ_y,
      routes to `SkSpectralMaskBlurA8_DCT`. The integer-ALU "first
      stage" claim only holds for the isotropic case anyway, since
      Δt = 1/4 making the central coefficient exactly zero is what
      makes truncation-free integer arithmetic possible. *(Tested by
      `SpectralBlurFwdEuler_AnisotropicSpreadsAsymmetrically`.)*
- [-] **Pure-integer separable 1D Forward Euler.** Considered: a
      separable 1D scheme would naturally give per-axis σ and stay in
      integer ALU. *Tested and rejected:* the 1D update
      `(2u + l + r) >> 2` accumulates ~0.5 LSB of truncation drift
      per pass at peaks (constant-field case is exact, but near-peak
      `u ± Δ` cases truncate); over the 2σ² passes large σ needs
      (128 at σ=8), the signal collapses to zero. Round-to-nearest
      `(2u + l + r + 2) >> 2` introduces opposite-direction mass
      injection. Right answer: route anisotropic to the DCT path.

## Tier 2 — extend to other Skia primitives

### 4. `SkBlurImageFilter` (image-filter Gaussian)
Same heat-kernel math, different entry point. Spectral path generalizes
to image-filter use because image filters operate on RGBA8 buffers —
same DCT machinery, four channels.

- [x] **`SkImageFilters::SpectralBlur` public API.** Subclasses
      `SkImageFilter_Base` proper, integrates into Skia's image-filter
      pipeline. Bounds management (3σ kernel reach), child resolution
      to CPU bitmap via `imageAndOffset` + `SkSpecialImages::AsBitmap`,
      runs `SkSpectralBlurRGBA8888` (per-channel SSoT operator), wraps
      result via `FilterResult::MakeFromImage`. Reachable from
      `SkPaint::setImageFilter(...)`. *(Commit listed below; see
      SPECTRAL_PROGRESS.md §13.)* Four integration tests:
      factory validation, computeFastBounds=src+3σ, draw-smears-edge
      through SkCanvas (255→25 at σ=4), serialization round-trip.
- [x] **SSoT refactor.** Extracted `SkApplySpectralHeatKernelA8`
      (originally landed as the file-static
      `apply_spectral_heat_kernel_a8`; promoted to a public TU-level
      symbol in §16 so the new `SkSpectralDistanceField` can call it
      directly) from `SkSpectralMaskBlurA8_DCT` so the operator lives
      in one place. The mask-filter blur, the
      `SkSpectralBlurRGBA8888` (which deinterleaves to 4 A8 planes,
      calls the operator on each, reinterleaves), and the heat-kernel
      SDF all call it. Existing mask-filter parity numbers
      byte-identical post-refactor.
- [-] **GPU shader path.** Investigated and decided against wiring in
      for now. The single-pass SkSL is trivial:
      ```
      uniform shader child;
      half4 main(float2 coord) {
          return (child.eval(coord + float2(-1, 0)) +
                  child.eval(coord + float2( 1, 0)) +
                  child.eval(coord + float2( 0,-1)) +
                  child.eval(coord + float2( 0, 1))) * 0.25;
      }
      ```
      Wired via `SkImageFilters::RuntimeShader(builder, 1.f, "child",
      input)` for one pass, then composing N copies in a chain for
      multi-pass blur with N = ⌈2σ²⌉. *Decided against:*
      - σ=4 → 32 nodes, 32 intermediate textures. Workable but unusual.
      - σ=8 → 128 nodes. Memory and dispatch cost dominate; the
        existing separable Gaussian on GPU is faster and visually
        close enough for real-time use.
      - The spectral path's *value proposition* is mathematical
        exactness (eigenmode-exact, no time-stepping tax) — properties
        that don't show up at the σ ranges where real-time GPU blur
        actually runs. Per "patch shrinks residual," wiring this in
        doesn't move the metric users care about.

      Documentation of the SkSL shader preserved in
      SPECTRAL_PROGRESS.md §15 so the reference exists if a future
      consumer needs it. Today's `SkImageFilters::SpectralBlur` works
      on GPU surfaces via CPU readback — slower than native GPU blur
      but correct, which is the right trade for this primitive's
      current use cases.

### 5. `SkMatrixConvolutionImageFilter`
A general 2D convolution. Today: direct convolution in pixel space
(O(N · k²) for kernel size k). Above k ≈ 7 the spectral path
(FFT(image) · FFT(kernel) → IFFT) wins.

- [ ] Detect kernel size; route k ≥ 7 through FFT-multiply.
- [ ] Reuse `SkRadix2FFT` once the real-FFT and twiddle-cache work above
      is done.

### 6. `SkPerlinNoiseShaderImpl`
Perlin / fractal noise is naturally a spectral synthesis problem: define
the desired frequency spectrum, IFFT to spatial domain. The current Skia
implementation is procedural (gradient-based). A spectral synthesis path
would let users specify directly the noise's power-spectrum shape (1/f,
pink, blue, anisotropic) — which the framework's eigenmode language
makes natural.

- [x] **Primitive landed.** `src/core/SkSpectralNoise.{h,cpp}` —
      `SkSpectralNoiseGenerateA8(W, H, profile, seed, out)`. Four
      profiles: White, Pink (1/√λ), Brown (1/λ), Blue (√λ).
      *(Commit `cf1f5a8a`.)*
- [x] **Validation tests landed.** `tests/SpectralNoiseTest.cpp` —
      reproducibility, spectrum sanity (per-band energy matches P(λ)),
      visible-roughness ordering. *(Commit `9beaa198`.)*
- [x] **Public shader API landed.** `SkShaders::SpectralNoise(...)`
      in `include/effects/SkSpectralNoiseShader.h`. Reachable from any
      `SkPaint::setShader(...)`. *(See SPECTRAL_PROGRESS.md §9.3.)*
- [ ] **Anisotropic / band-pass profiles** — caller-supplied P(λ_x, λ_y)
      function. Lets users specify directional or band-limited noise
      directly (e.g., low-pass at a specific cutoff). The substrate
      already supports this; just needs the public API surface.
- [ ] **Compare visual quality vs `SkPerlinNoiseShader`** with side-by-
      side GMs. Different spectra so they won't match exactly, but the
      goal is to confirm spectral synthesis produces equally usable
      noise textures and to document the parameter mapping.
- [ ] **Performance characterization.** Spectral synthesis costs
      O(WH log(WH)) per tile; Perlin's procedural cost is O(WH · numOctaves)
      per tile. For typical tile sizes (256², numOctaves=4-6) the
      crossover lives around DCT≈Perlin; document the σ regimes where
      each wins.

### 7. Drop shadow / inner shadow
Drop shadow ≡ blur + tint(SrcIn) + offset + merge(orig). The blur is
the heavy step and falls out of #4. After #4 landed, the recipe is just
public-API composition.

- [x] `SkImageFilters::SpectralDropShadow` and
      `SkImageFilters::SpectralDropShadowOnly`. The same recipe Skia's
      regular `DropShadow` uses (cf. `make_drop_shadow_graph` in
      `SkDropShadowImageFilter.cpp`), with `SpectralBlur` as the blur
      step. Three integration tests cover factory validation, the
      with-original variant, and the shadow-only variant. *(See
      SPECTRAL_PROGRESS.md §14.)*

### 8. Kawase / dual-Kawase blur (`gm/kawase_blur_rt.cpp`)
Iterative approximation of Gaussian; currently used in some mobile-GPU
paths because separable Gaussian is bandwidth-bound. The spectral closed
form is exact; for very large σ on large surfaces it may also win.

- [ ] Compare DCT-spectral against Kawase at large σ ∈ {16, 32, 64} on
      surfaces ≥ 1024².

## Tier 3 — primitives where the framework's *state-dependent* operator matters

The notebook's `W_ij(φ) = W_ij^(0) · (1 + α cos(n_ij φ_i − m_ij φ_j))`
is exactly a state-dependent edge weight. In graphics terms: the operator
adapts to local image content.

### 9. Bilateral / edge-preserving smoothing
Bilateral filter ≡ heat equation with a spatially-varying diffusion
coefficient that drops where local gradients are large. Reformulating it
as a graph Laplacian with state-dependent W_ij is a direct match for the
framework's adaptive-Kuramoto language.

- [x] **Skeleton landed.** `src/core/SkSpectralBilateral.{h,cpp}`
      implements Perona-Malik anisotropic diffusion on A8 masks with a
      Gaussian range kernel and Dirichlet BC. *(Commit `2fe97431`.)*
- [x] **Validation tests landed.** `tests/SpectralBilateralTest.cpp`:
      flat-region invariance (max-delta=0), Gaussian-limit operator
      equivalence (max-abs=4 within rounding-mode budget), and edge
      preservation (step edge: source 255 → bilateral 255 → heat 26).
      Edge preservation is the new capability — Skia does not currently
      expose any mask filter that produces this output. *(Documented in
      SPECTRAL_PROGRESS.md §8.2.)*
- [-] **Phase-9 BIP variant for A8 specifically.** With α mapped to a
      half-cycle phase, the cosine-resonance form is the raised-cosine
      window — a kernel-shape variant of the Gaussian, not a different
      operator. For A8 (single-dim state) it doesn't move the residual
      the standard kernel already minimizes. *Decided against for A8.*
      Reasoning in SPECTRAL_PROGRESS.md §8.3.
- [ ] **Phase-9 BIP variant for ARGB32 / multi-channel.** This is the
      BIP form's natural home — bind R/G/B/A atoms into one residue
      vector, compute similarity via SkPhase9AcuteCount, get an
      integer-ALU joint-similarity metric where the multi-dim Gaussian
      would need a 4D table. Implement when the ARGB32 image-filter
      bilateral lands.
- [x] **Public API: `SkMaskFilter::MakeBilateral`.** `SkBilateralMaskFilterImpl`
      subclasses `SkMaskFilterBase`, wraps `SkSpectralBilateralBlurA8`,
      handles CTM-aware sigmaSpatial scaling and serialization. Three
      integration tests (factory validation, filterMask through public
      pipeline, serialization round-trip) all green. Reachable from any
      `SkPaint::setMaskFilter(...)`. *(Commit `0xxxxxxx`; see
      SPECTRAL_PROGRESS.md §8.4.)*
- [x] **Mask-filter color-format acceptance (ARGB32 / LCD16 / BW).**
      Bilateral mask filter accepts all four `SkMask::Format`s via the
      same `SkExtractAlphaToA8` helper used by spectral blur. Output
      stays A8 (mask-filter convention). The "true 4-channel bilateral"
      that exercises the BIP joint-similarity is a *separate*
      capability — Tier 9.b below — exposed via an image filter rather
      than a mask filter, since multi-channel input/output is the
      image-filter idiom.
- [ ] **(Tier 9.b) `SkBilateralImageFilter` — true color bilateral.**
      Image filter that takes an RGBA image and returns RGBA. Uses
      Phase-9 BIP joint-similarity across channels (the deferred BIP
      variant from above). Multi-dim Gaussian as the parity reference.
      *Phase 1 landed:* `SkSpectralBilateralBlurRGBA8888` primitive +
      validation tests (flat-region invariance, colour-edge
      preservation 255→255 at σ_range=16, Gaussian-limit smear
      255→27). Sub-items below.
      - [x] **Phase 1: ARGB32 primitive with multi-dim Gaussian.**
            See SPECTRAL_PROGRESS.md §11.1.
      - [-] **Phase 2: Phase-9 BIP variant.** Implemented and measured:
            *the BIP joint-similarity smears the colour edge (red-step
            255→26) where the Gaussian variant preserves it perfectly
            (255→255).*

            **Original diagnosis (now superseded):** the (2^24+1, 2^16+1)
            roll constants happen to map byte differences of 255 onto
            phase shifts that land in the acute region of the cycle,
            so AcuteCount stays high and weights don't drop.

            **Updated finding (SPECTRAL_PROGRESS §11.2 retry):** a
            constants-tuning sweep adopted strictly better single-channel
            constants `(P, Q) = (2^14+1, 2^23+1)` — clean monotone
            falloff from 32 → 0 with no acute wraparound — but the
            joint-RGBA bilateral failure is *structural*: with the
            additive `SkPhase9Bind` and shared (P, Q) across channels,
            `Δresidue[i] = (ΔR + ΔG + ΔB + ΔA) · (P · i + Q)`. A
            red↔blue swap (ΔR=-255, ΔB=+255) gives Δ_total = 0 and the
            encoder declares the pixels identical. Fixing this requires
            a non-additive bind, per-channel sub-vectors, or
            hash-projected random binding — substantial rewrites of
            the encoding primitive. Out of scope for the constants
            retry; recorded as future work. Diagnostic test
            `Phase9BIP_CrossChannelCancellation` keeps the structural
            finding visible in CI logs.

            Single-channel BIP IS now correct (and is what the
            coordinate-atom and alpha-only consumers use). Joint-RGBA
            BIP bilateral remains `[-]` for the structural reason.
      - [x] **Phase 3: `SkBilateralImage::Apply` public API.** Bitmap-
            level public function in `include/effects/SkBilateralImage.h`.
            Reads source SkImage pixels into a CPU buffer, runs the
            Gaussian-variant primitive, returns a new CPU SkImage. CPU
            only in this revision.
      - [x] **Phase 4: Canvas integration tests.** Three DEF_TESTs:
            factory validation, edge-preservation through public API
            (255→255), drawability through SkCanvas.
      - [ ] **(follow-on) Full `SkImageFilter` subclass.** A proper
            `SkSpectralBilateralImageFilter` that integrates into
            Skia's image-filter pipeline (including chaining and the
            GPU paths). Custom CPU work doesn't fit the modern
            `Builder::eval(shaderFn, bounds)` shader-based pattern
            cleanly; the bilateral's iterative time-stepping isn't a
            single-pass shader operation. Path forward likely involves
            either (a) a custom `FilterResult::Builder` extension, or
            (b) routing through a CPU bitmap intermediate inside an
            `onFilterImage`. Either is a substantial pipeline-side
            change. Deferred until there's a concrete consumer.
- [ ] **`SkBilateralImageFilter`** — image-filter equivalent for use
      via `SkImageFilters` and the GPU pipeline. Larger surface; defer
      until the mask-filter path proves out.

### 10. Distance fields (`SkDistanceFieldGen`)
SDF is not directly a heat-kernel operation, but the eikonal equation
|∇φ| = 1 has a spectral relaxation (the Hopf-Lax minimum-time formulation
maps to a heat-kernel limit at small viscosity). Less faithful than
the heat-equation primitives above; experimental.

- [-] Belkin & Niyogi heat-kernel distance estimation literature review —
      converged on Varadhan's classical asymptotic (which Belkin & Niyogi
      build on for graphs). For our 2D-lattice setting Varadhan is the
      direct, framework-faithful instantiation.
- [x] Prototype SDF via `SkApplyLatticeHeatKernel` at small σ followed by
      `d(x) ≈ √(-2σ²·log u(x,t))`. *Done.* New primitives in
      `src/core/SkSpectralDistanceField.{h,cpp}` (unsigned + signed
      variants, both reuse the SSoT `SkApplySpectralHeatKernelA8`
      operator). Tests in `tests/SpectralDistanceFieldTest.cpp`
      verify sign correctness, monotonic radial growth, asymptotic
      agreement at d ≥ 2σ within 1.5σ tolerance, and far-field
      sentinel clamping. Documented bias profile vs analytical
      half-plane in `SPECTRAL_PROGRESS.md` §16.
- [ ] Comparison vs existing 8-SED chamfer (`SkDistanceFieldGen`) on real
      glyph masks — left for the consumer side, since the spectral SDF
      isn't presently routed through the public SDF text-rendering
      pipeline.

### 11. Heat-kernel signature for shape descriptors
Sun-Ovsjanikov-Guibas (2009): the diagonal of the heat kernel
e^{-tL}(p, p) at multiple t values is a multi-scale shape descriptor.
Useful for icon hashing, glyph similarity, CAS-style content lookup.

- [ ] Research-grade. Skip unless someone has a concrete consumer.

## Tier 4 — primitives where the framework does *not* fit

For completeness — places I considered and ruled out:

- **AAA path scan conversion** (`SkScan_AAAPath`): edge integration along
  scanlines, not naturally a graph operation. Gemini's diff treated it as
  a graph by force; the math doesn't pay back.
- **Color matrix / channel filters**: pointwise pixel ops; no spatial
  structure for a Laplacian to act on.
- **Path stroking / offsetting**: geometric, not field-based.

## Tier 5 — cross-cutting plumbing

### 12. Power-of-Ten audit ratchet
Pin Power-of-Ten compliance for the spectral subdirectory:

- [ ] Add a build-time check: every function in `SkLatticeDCT.cpp`,
      `SkRadix2FFT.cpp`, `SkSpectralBlur.cpp` ≤ 60 lines.
- [ ] Mechanical assertion-density check (Holzmann's discipline: ≥ 2
      asserts per function).
- [ ] `-Werror -Wall -Wextra -Wpedantic` for these TUs (already passing).

### 13. Three-backend parity (FwdEuler ↔ DCT-direct ↔ DCT-FFT)
The framework's `bip` / `c` / `fpu-ref` discipline. We have FwdEuler
(integer-ALU stage) and DCT (FPU-lifted stage), but no separate `bip`
backend yet — the Phase-9 BIP machinery is in place but not consumed.

- [x] **Parity scaffolding landed.** `tests/SkSpectralParity.h` —
      single-header utility namespace with pattern generators
      (`MakeUniformA8`, `MakeColorStepEdgeRGBA`, etc.), `ParityStats` +
      `Compare{A8,RGBA}`, edge / roughness metrics, canonical log
      format. Refactored `SpectralBilateralTest.cpp` and
      `SpectralBilateralRGBA8888Test.cpp` as the demonstration; output
      is byte-identical to before. New primitives ship with ≥ 2
      backends + a parity test using these helpers. See
      SPECTRAL_PROGRESS.md §12.
- [-] **A separate BIP backend for blur (heat equation).** Considered:
      the blur path's "first stage" is integer-ALU 2D 5-point at
      Δt=1/4, which doesn't naturally take a BIP encoding (the BIP
      vocabulary is for state-dependent edge weights, not the linear
      heat operator). The bilateral path's BIP variant exists and was
      tested in §11.2 — it wasn't a meaningful improvement on the
      Gaussian range kernel for our colour-edge tests. *Decided
      against* a parallel BIP-encoded blur — there's no operator the
      BIP encoding adds.
- [ ] Migrate the remaining test files
      (`SpectralBlurParityTest.cpp`, `SpectralFormatCoverageTest.cpp`,
      `SpectralAnisotropicTest.cpp`, `SpectralErrorModeTest.cpp`,
      `SpectralNoiseTest.cpp`, `SkBilateralImageTest.cpp`,
      `SkBilateralMaskFilterTest.cpp`, `SkSpectralNoiseShaderTest.cpp`)
      to use `SkSpectralParity` helpers. Incremental — done as files
      are touched, not a forced sweep.

### 14. GMs
Once the spectral path is enabled by default for any primitive, the
gold-master images for that primitive will diff. Plan:

- [ ] Initially gate on `SK_SPECTRAL_BLUR=1`; default OFF so production
      GMs are stable.
- [ ] When ready to flip default: regenerate GMs in a single coherent
      commit; document the per-pixel max-abs delta vs the prior Gaussian.

---

Status of pieces above:
- Mask blur: **landed** (FwdEuler + DCT-direct + DCT-FFT paths all in)
- Radix-2 FFT: **landed** with twiddle cache, Makhoul DCT, SOA storage,
  length-(N/2) real-input FFT, single-arena scratch, transpose-skip,
  SIMD heat kernel, SIMD final-stage butterfly. Release-build bench in
  `SPECTRAL_PROGRESS.md` §5.8 shows the algorithmic complexity is what
  it should be (`O(WH log WH)`, ~constant in σ); the σ regime where DCT
  beats Gaussian sits well above realistic blur radii.
- Spectral error-mode diagnostic: **landed**
  (`SpectralBlurErrorModes` test). FFTs the residual against the
  reference Gaussian and reports per-band energy. Confirms that ~75–90%
  of the residual is high-frequency uint8 quantization (irreducible),
  not algorithmic; mass conservation and lattice approximation are
  near-perfect; boundary-band energy fades with σ as expected.
- Power-of-Ten posture: **OK** for the spectral TUs; ratchet (12) deferred
- Other primitives: all **TODO**
