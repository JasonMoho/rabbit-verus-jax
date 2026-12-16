import Formal.GpuHvpProofs

/-!
# Formal.RabbitEquivalence — Layer 1 Formal Algebraic Equivalence (`rabbit-verus-jax` ≡ `WMass/rabbit`)

Pure Lean 4 (`v4.36.0`, zero external dependencies, zero `sorry`, zero `admit`, zero custom
`axiom`s; standard Lean axioms only) over ANY linearly ordered characteristic-0 field `R`
(instantiated concretely for `Rat`, and valid identically for `ℝ`).

Establishes universal algebraic and continuous-calculus equivalence between upstream
`WMass/rabbit` (commit `cc42af608d3bc76c75577c41a3d4070c9771b828`) and `rabbit-verus-jax`:

1. **Template Morphing Hinge (`_mthetaalpha` in `rabbit/fitter.py:2523-2528` ≡ `RabbitHalf` in
   `verus/src/kernels.rs` & `rabbit_jax/_verified_kernels.py`)**:
   - Exact polynomial expansion `upstreamAlphaPoly θ = 12θ⁵ - 10θ³ + (15/4)θ`.
   - Exact ε–δ derivative `HasDerivAt upstreamAlphaPoly ((15/4)*(4θ² - 1)²) θ` and global
     non-negativity of the derivative.
   - Exact range bounds `-1 ≤ upstreamAlphaPoly θ ≤ 1` on `[-1/2, 1/2]` via algebraic
     factorization `1 ∓ upstreamAlphaPoly θ = (1/8) * (1 ∓ 2θ)³ * (3(2θ)² ± 9(2θ) + 8)`.
   - Global piecewise equivalence `∀ θ : R, upstreamThetaAlpha θ = rabbitHalfHinge θ`
     (matching `rabbitHalfP θ` on `|θ| ≤ 1/2` and `θ * sign(θ) = |θ|` on `|θ| > 1/2`).
   - Exact symmetric collapse (`logk_up = -logk_down ⇒ logk_halfdiff = 0`), invariant to hinge mode.

2. **Barlow–Beeston-Lite Joint Poisson–Gamma Stationarity (`rabbit/bbstat/bbstat.py:473,914-926`
   ≡ `verus/src/kernels.rs` & `rabbit_jax/_verified_kernels.py`)**:
   - Exact unique stationarity `∂L_joint/∂γ = 0 ↔ γ = (n + m)/(ν + m)` for `n ≥ 0, m > 0, ν > 0, γ > 0`.
   - Exact ε–δ derivative `∂²L_joint/∂γ² = (n + m)/γ² > 0` (strict convexity in `γ`).
   - Exact envelope-theorem identity `γ* - n/ν = m*(ν - n)/(ν*(ν + m)) = bbG1 n m ν`.
   - Exact cancellation-free `x_minus_ln1p` equivalence for the profiled BB-lite NLL (both the
     sum form `n * xMinusLn1p(...) + m * xMinusLn1p(...)` and the GPU difference form
     `n * xMinusLn1p(u) - (n + m) * xMinusLn1p(v)`), non-negativity, and exact Asimov zero.

3. **Weighted Gaussian Constraints & NOI Zero-Weight Equivalence (`rabbit/fitter.py:5472`)**:
   - Exact 1st and 2nd ε–δ derivatives, non-negativity for `w ≥ 0`, and NOI vanishing at `w = 0`.

4. **`ABCD` & `ExtendedABCD` (`rabbit/param_models/abcd_model.py`,
   `extended_abcd_model.py:13,140-142,284-286` ≡ `rabbit_ext.rs:552-585`)**:
   - Log-linear fake-rate extrapolation `f_sig = f_sb² / f_xsb ⇒ D = C * Ax * B² / (Bx * A²)`.
   - Exact yield-correction conservation under `mc_factor_D`.
   - All 5 exact ε–δ partial derivatives (`HasDerivAt`) matching `extended_abcd_predict_f64`.

5. **`SmoothExtendedABCD` Chebyshev & `AxisExpPolyModel` (`smooth_extended_abcd_model.py:221-233,435-451`,
   `param_model.py:1038`)**:
   - Chebyshev recurrence `chebyT`, closed forms `T₀..T₃`, and affine unit rescaling endpoints.
   - Exact log-space exponential equivalence `exp(L_C) * exp(L_Ax) * exp(L_B)² / (exp(L_Bx) * exp(L_A)²) =
     exp(L_C + L_Ax + 2*L_B - L_Bx - 2*L_A)` over any abstract `AbsExp R`.
   - `AxisExpPolyModel` strict positivity, unit value at zero parameters, and exact order nesting
     when the top-order coefficient vanishes.

6. **Mappings (`Project`, `Ratio`, `Asymmetry`, `AngularCoefficients`, `LamTung`)**:
   - Exact ε–δ partial derivatives for `Ratio` & `AngularCoefficients` (`rabbit_ext.rs:600,674`).
   - Exact `[-1, 1]` bounds and antisymmetry for `Asymmetry` (`rabbit/mappings/ratio.py:202`).
   - Exact linearity of `LamTung` (`angular_coefficients.py:161-165`, `rabbit_ext.rs:635`).
   - Exact `Project` & multi-GPU bin-partition sum additivity (`List.append` and `List.flatten`).
-/

namespace Formal.RabbitEquivalence

open Formal.GpuHvpProofs

section OrderedFieldEquivalence
set_option linter.unusedSectionVars false

variable {R : Type} [Lean.Grind.Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
  [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [Lean.Grind.IsCharP R 0]

/-! ### 0. Reusable ε–δ Derivative & Order Helpers -/

private theorem sq_nonneg (x : R) : 0 ≤ x ^ 2 := by
  rcases Std.IsLinearOrder.le_total (0 : R) x with h | h
  · have hm := Lean.Grind.OrderedRing.mul_nonneg h h
    have : x * x = x ^ 2 := by grind
    rw [← this]; exact hm
  · have hm := Lean.Grind.OrderedRing.mul_nonneg (by grind : 0 ≤ -x) (by grind : 0 ≤ -x)
    have : (-x) * (-x) = x ^ 2 := by grind
    rw [← this]; exact hm

private theorem sq_pos_of_ne_zero {x : R} (hx : x ≠ 0) : 0 < x ^ 2 := by
  rcases Std.IsLinearOrder.le_total (0 : R) x with h | h
  · have hpos : 0 < x := by grind
    have hm := mul_pos_of_pos hpos hpos
    have : x * x = x ^ 2 := by grind
    rw [← this]; exact hm
  · have hpos : 0 < -x := by grind
    have hm := mul_pos_of_pos hpos hpos
    have : (-x) * (-x) = x ^ 2 := by grind
    rw [← this]; exact hm

private theorem cube_nonneg_of_nonneg {x : R} (hx : 0 ≤ x) : 0 ≤ x ^ 3 := by
  have h2 : 0 ≤ x ^ 2 := sq_nonneg x
  have hm := Lean.Grind.OrderedRing.mul_nonneg h2 hx
  have : x ^ 2 * x = x ^ 3 := by grind
  rw [← this]; exact hm

private theorem cube_neg_of_neg {x : R} (hx : x < 0) : x ^ 3 < 0 := by
  have hpos : 0 < -x := by grind
  have h2 : 0 < (-x) * (-x) := mul_pos_of_pos hpos hpos
  have h3 : 0 < ((-x) * (-x)) * (-x) := mul_pos_of_pos h2 hpos
  have : ((-x) * (-x)) * (-x) = -(x ^ 3) := by grind
  grind

private theorem div_nonneg_of_nonneg_pos {a b : R} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  have hinv : 0 < b⁻¹ := inv_pos_of_pos hb
  have hm := Lean.Grind.OrderedRing.mul_nonneg ha (by grind : 0 ≤ b⁻¹)
  have hdiv : a / b = a * b⁻¹ := by grind
  rw [hdiv]; exact hm

private theorem absLe_sq' {x B : R} (hx : AbsLe x B) : AbsLe (x ^ 2) (B ^ 2) := by
  have h := absLe_mul hx hx
  have h1 : x * x = x ^ 2 := by grind
  have h2 : B * B = B ^ 2 := by grind
  rw [h1, h2] at h; exact h

private theorem absLe_cube' {x B : R} (hx : AbsLe x B) : AbsLe (x ^ 3) (B ^ 3) := by
  have h := absLe_mul (absLe_sq' hx) hx
  have h1 : x ^ 2 * x = x ^ 3 := by grind
  have h2 : B ^ 2 * B = B ^ 3 := by grind
  rw [h1, h2] at h; exact h

private theorem absLe_const_nonneg' {c : R} (hc : 0 ≤ c) : AbsLe c c :=
  ⟨by grind, by grind⟩

private theorem absLe_const_mul' {c x B : R} (hc : 0 ≤ c) (hx : AbsLe x B) :
    AbsLe (c * x) (c * B) :=
  absLe_mul (absLe_const_nonneg' hc) hx

private theorem absLe_div_of_lower' {y N d d₀ : R}
    (hN : 0 ≤ N) (hd₀ : 0 < d₀) (hy : AbsLe y N) (hd : d₀ ≤ d ∨ d ≤ -d₀) :
    AbsLe (y / d) (N / d₀) := by
  rcases hd with hpos | hneg
  · have hdpos : 0 < d := by grind
    have h1 := absLe_div_of_pos hy hdpos
    have hle : N / d ≤ N / d₀ := by
      have hdiff : N / d₀ - N / d = N * (d - d₀) / (d₀ * d) := by
        have : d₀ ≠ 0 := by grind
        have : d ≠ 0 := by grind
        grind
      have hnum : 0 ≤ N * (d - d₀) := Lean.Grind.OrderedRing.mul_nonneg hN (by grind)
      have hden : 0 < d₀ * d := mul_pos_of_pos hd₀ hdpos
      have hq := div_nonneg_of_nonneg_pos hnum hden
      grind
    exact absLe_mono h1 hle
  · have hdpos : 0 < -d := by grind
    have hy' : AbsLe (-y) N := absLe_neg hy
    have h1 := absLe_div_of_pos hy' hdpos
    have heq : (-y) / (-d) = y / d := by
      have : d ≠ 0 := by grind
      grind
    rw [heq] at h1
    have hle : N / (-d) ≤ N / d₀ := by
      have hdiff : N / d₀ - N / (-d) = N * ((-d) - d₀) / (d₀ * (-d)) := by
        have : d₀ ≠ 0 := by grind
        have : -d ≠ 0 := by grind
        grind
      have hnum : 0 ≤ N * ((-d) - d₀) := Lean.Grind.OrderedRing.mul_nonneg hN (by grind)
      have hden : 0 < d₀ * (-d) := mul_pos_of_pos hd₀ hdpos
      have hq := div_nonneg_of_nonneg_pos hnum hden
      grind
    exact absLe_mono h1 hle

private theorem pos_abs_shift' {x a h : R} (ha : 0 < a) (hx : x = a ∨ x = -a)
    (hh : AbsLe h (a / 2)) :
    (a / 2 ≤ x + h ∨ x + h ≤ -(a / 2)) ∧ x + h ≠ 0 := by
  unfold AbsLe at hh
  rcases hx with rfl | rfl
  · refine ⟨Or.inl (by grind), by grind⟩
  · refine ⟨Or.inr (by grind), by grind⟩

private theorem pos_mul_lower' {p w c : R} (hp : 0 < p) (hw : c ≤ w ∨ w ≤ -c) :
    p * c ≤ p * w ∨ p * w ≤ -(p * c) := by
  rcases hw with h1 | h1
  · left
    have : 0 ≤ p * (w - c) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
    grind
  · right
    have : 0 ≤ p * (-c - w) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
    grind

/-- Congruence of `HasDerivAt` under pointwise function equality. -/
theorem hasDerivAt_congr {f g : R → R} {d x : R} (heq : ∀ t, f t = g t)
    (hd : HasDerivAt f d x) : HasDerivAt g d x := by
  intro ε hε
  obtain ⟨δ, hδ, hspec⟩ := hd ε hε
  refine ⟨δ, hδ, ?_⟩
  intro h hh r hr
  have h1 := hspec h hh r hr
  rw [heq (x + h), heq x] at h1
  exact h1

/-- Exact ε–δ derivative of an affine function `t ↦ k * t + c`. -/
theorem hasDerivAt_affine (k c x : R) :
    HasDerivAt (fun t => k * t + c) k x := by
  apply hasDerivAt_of_quad_remainder (M := 0) (δ₀ := 1) (by grind) (by grind)
  intro h _ r _
  have hrem : (k * (x + h) + c) - (k * x + c) - k * h = 0 := by grind
  rw [hrem]
  have h0 : (0 : R) * (r * r) = 0 := by grind
  rw [h0]
  exact ⟨by grind, by grind⟩

/-- Exact ε–δ derivative of a scaled quadratic `t ↦ k * (t - c)²`. -/
theorem hasDerivAt_const_mul_sub_sq (k c x : R) :
    HasDerivAt (fun t => k * (t - c) ^ 2) (2 * k * (x - c)) x := by
  obtain ⟨K, hK0, hkK⟩ := absLe_of_exists_bound k
  apply hasDerivAt_of_quad_remainder (M := K) (δ₀ := 1) hK0 (by grind)
  intro h _ r hhr
  have hrem : k * (x + h - c) ^ 2 - k * (x - c) ^ 2 - (2 * k * (x - c)) * h = k * (h * h) := by
    grind
  rw [hrem]
  exact absLe_mul hkK (absLe_mul hhr hhr)

/-- Exact ε–δ derivative of `t ↦ k / t + c` for `x ≠ 0`. -/
theorem hasDerivAt_const_div_add (k c x : R) (hx : x ≠ 0) :
    HasDerivAt (fun t => k / t + c) (-k / x ^ 2) x := by
  have ha_ex : ∃ a : R, 0 < a ∧ (x = a ∨ x = -a) := by
    rcases Std.IsLinearOrder.le_total (0 : R) x with h | h
    · exact ⟨x, by grind, Or.inl rfl⟩
    · exact ⟨-x, by grind, Or.inr (by grind)⟩
  obtain ⟨a, ha, hxa⟩ := ha_ex
  have ha2 : 0 < a / 2 := div_pos_of_pos ha (by grind)
  have hx2 : 0 < x ^ 2 := sq_pos_of_ne_zero hx
  let D : R := x ^ 2 * (a / 2)
  have hD : 0 < D := mul_pos_of_pos hx2 ha2
  obtain ⟨K, hK0, hkK⟩ := absLe_of_exists_bound k
  have hM0 : 0 ≤ K / D := div_nonneg_of_nonneg_pos hK0 hD
  apply hasDerivAt_of_quad_remainder (M := K / D) (δ₀ := a / 2) hM0 ha2
  intro h hh r hhr
  obtain ⟨hxh_bnd, hxh_ne⟩ := pos_abs_shift' ha hxa hh
  have hx2_ne : x ^ 2 ≠ 0 := by grind
  have hrem :
      (k / (x + h) + c) - (k / x + c) - (-k / x ^ 2) * h =
        (h * h) * (k / (x ^ 2 * (x + h))) := by
    have hden : x ^ 2 * (x + h) ≠ 0 := by
      intro hz
      have : x ^ 2 = 0 ∨ x + h = 0 := by grind
      rcases this with h0 | h0 <;> contradiction
    grind
  rw [hrem]
  have hd := pos_mul_lower' hx2 hxh_bnd
  have hq : AbsLe (k / (x ^ 2 * (x + h))) (K / D) := absLe_div_of_lower' hK0 hD hkK hd
  have hprod := absLe_mul (absLe_mul hhr hhr) hq
  have hcomm : (r * r) * (K / D) = (K / D) * (r * r) := by grind
  rw [hcomm] at hprod
  exact hprod

/-- Exact ε–δ derivative of `t ↦ k / t²` for `x ≠ 0`. -/
theorem hasDerivAt_const_div_sq (k x : R) (hx : x ≠ 0) :
    HasDerivAt (fun t => k / t ^ 2) (-2 * k / x ^ 3) x := by
  have ha_ex : ∃ a : R, 0 < a ∧ (x = a ∨ x = -a) := by
    rcases Std.IsLinearOrder.le_total (0 : R) x with h | h
    · exact ⟨x, by grind, Or.inl rfl⟩
    · exact ⟨-x, by grind, Or.inr (by grind)⟩
  obtain ⟨a, ha, hxa⟩ := ha_ex
  have ha2 : 0 < a / 2 := div_pos_of_pos ha (by grind)
  have ha2_sq : 0 < (a / 2) ^ 2 := sq_pos_of_ne_zero (by grind)
  have hx2 : 0 < x ^ 2 := sq_pos_of_ne_zero hx
  have hx3_abs : (a ^ 3 : R) ≤ x ^ 3 ∨ x ^ 3 ≤ -(a ^ 3 : R) := by
    rcases hxa with rfl | rfl
    · left; grind
    · right
      have : (-a) ^ 3 = -(a ^ 3 : R) := by grind
      grind
  have ha3 : 0 < a ^ 3 := by
    have h2 := mul_pos_of_pos ha ha
    have h3 := mul_pos_of_pos h2 ha
    have : a * a * a = a ^ 3 := by grind
    rw [← this]; exact h3
  obtain ⟨K, hK0, hkK⟩ := absLe_of_exists_bound k
  have hnum_bnd : 0 ≤ K * (4 * a) := Lean.Grind.OrderedRing.mul_nonneg hK0 (by grind)
  let D : R := a ^ 3 * (a / 2) ^ 2
  have hD : 0 < D := mul_pos_of_pos ha3 ha2_sq
  have hM0 : 0 ≤ (K * (4 * a)) / D := div_nonneg_of_nonneg_pos hnum_bnd hD
  apply hasDerivAt_of_quad_remainder (M := (K * (4 * a)) / D) (δ₀ := a / 2) hM0 ha2
  intro h hh r hhr
  obtain ⟨hxh_bnd, hxh_ne⟩ := pos_abs_shift' ha hxa hh
  have hx3_ne : x ^ 3 ≠ 0 := by
    rcases hx3_abs with h1 | h1 <;> grind
  have hxh2_ne : (x + h) ^ 2 ≠ 0 := by
    have := sq_pos_of_ne_zero hxh_ne
    grind
  have hrem :
      k / (x + h) ^ 2 - k / x ^ 2 - (-2 * k / x ^ 3) * h =
        (h * h) * (k * (3 * x + 2 * h) / (x ^ 3 * (x + h) ^ 2)) := by
    have hden : x ^ 3 * (x + h) ^ 2 ≠ 0 := by
      intro hz
      have : x ^ 3 = 0 ∨ (x + h) ^ 2 = 0 := by grind
      rcases this with h0 | h0 <;> contradiction
    have hx2_ne : x ^ 2 ≠ 0 := by grind
    grind
  rw [hrem]
  have hx_abs : AbsLe x a := by
    rcases hxa with rfl | rfl
    · exact ⟨by grind, by grind⟩
    · exact ⟨by grind, by grind⟩
  have h3x2h : AbsLe (3 * x + 2 * h) (4 * a) := by
    have h1 := absLe_const_mul' (c := 3) (by grind) hx_abs
    have h2 := absLe_const_mul' (c := 2) (by grind) hh
    have hsum := absLe_add h1 h2
    have h4a : 3 * a + 2 * (a / 2) = 4 * a := by grind
    rw [h4a] at hsum
    exact hsum
  have hnum : AbsLe (k * (3 * x + 2 * h)) (K * (4 * a)) := absLe_mul hkK h3x2h
  have hxh2_ge : (a / 2) ^ 2 ≤ (x + h) ^ 2 := by
    rcases hxh_bnd with h1 | h1
    · have : 0 ≤ ((x + h) - a / 2) * ((x + h) + a / 2) :=
        Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
      grind
    · have : 0 ≤ (-(x + h) - a / 2) * (-(x + h) + a / 2) :=
        Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
      grind
  have hden_bnd : D ≤ x ^ 3 * (x + h) ^ 2 ∨ x ^ 3 * (x + h) ^ 2 ≤ -D := by
    have hxh2_pos : 0 < (x + h) ^ 2 := sq_pos_of_ne_zero hxh_ne
    rcases hx3_abs with h1 | h1
    · left
      have p1 : a ^ 3 * (a / 2) ^ 2 ≤ a ^ 3 * (x + h) ^ 2 := by
        have : 0 ≤ a ^ 3 * ((x + h) ^ 2 - (a / 2) ^ 2) :=
          Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
        grind
      have p2 : a ^ 3 * (x + h) ^ 2 ≤ x ^ 3 * (x + h) ^ 2 := by
        have : 0 ≤ (x ^ 3 - a ^ 3) * (x + h) ^ 2 :=
          Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
        grind
      dsimp [D]; grind
    · right
      have hnegx3 : (a ^ 3 : R) ≤ -(x ^ 3 : R) := by grind
      have p1 : a ^ 3 * (a / 2) ^ 2 ≤ a ^ 3 * (x + h) ^ 2 := by
        have : 0 ≤ a ^ 3 * ((x + h) ^ 2 - (a / 2) ^ 2) :=
          Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
        grind
      have p2 : a ^ 3 * (x + h) ^ 2 ≤ (-(x ^ 3 : R)) * (x + h) ^ 2 := by
        have : 0 ≤ (-(x ^ 3 : R) - a ^ 3) * (x + h) ^ 2 :=
          Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
        grind
      have p3 : (-(x ^ 3 : R)) * (x + h) ^ 2 = -(x ^ 3 * (x + h) ^ 2) := by grind
      change x ^ 3 * (x + h) ^ 2 ≤ -(a ^ 3 * (a / 2) ^ 2)
      grind
  have hq : AbsLe (k * (3 * x + 2 * h) / (x ^ 3 * (x + h) ^ 2)) ((K * (4 * a)) / D) :=
    absLe_div_of_lower' hnum_bnd hD hnum hden_bnd
  have hprod := absLe_mul (absLe_mul hhr hhr) hq
  have hcomm : (r * r) * ((K * (4 * a)) / D) = ((K * (4 * a)) / D) * (r * r) := by grind
  rw [hcomm] at hprod
  exact hprod

/-! ### 1. Upstream `_mthetaalpha` (`rabbit/fitter.py:2523-2528`) ≡ `rabbit-verus-jax` `RabbitHalf` Hinge -/

/-- Exact upstream `WMass/rabbit` (`rabbit/fitter.py:2523-2525`) unclipped quintic `alpha(θ)`
polynomial: `0.125 * (2θ) * ((2θ)² * (3*(2θ)² - 10) + 15)`. -/
def upstreamAlphaPoly (θ : R) : R :=
  (1 / 8 : R) * (2 * θ) * (((2 * θ) * (2 * θ)) * (3 * ((2 * θ) * (2 * θ)) - 10) + 15)

/-- Exact 1st derivative of `upstreamAlphaPoly`: `(15/4) * (4θ² - 1)²`. -/
def upstreamAlphaDeriv (θ : R) : R :=
  (15 / 4 : R) * (4 * θ ^ 2 - 1) ^ 2

/-- Expanded monomial form of `upstreamAlphaPoly`: `12θ⁵ - 10θ³ + (15/4)θ`. -/
theorem upstreamAlphaPoly_expanded (θ : R) :
    upstreamAlphaPoly θ = 12 * θ ^ 5 - 10 * θ ^ 3 + (15 / 4 : R) * θ := by
  unfold upstreamAlphaPoly
  grind

/-- Exact Taylor quadratic-remainder factorization for `upstreamAlphaPoly`. -/
theorem upstreamAlphaPoly_remainder_eq (θ h : R) :
    upstreamAlphaPoly (θ + h) - upstreamAlphaPoly θ - upstreamAlphaDeriv θ * h =
      (h * h) * (
        -10 * (3 * θ + h)
        + 12 * (10 * θ ^ 3 + 10 * θ ^ 2 * h + 5 * θ * h ^ 2 + h ^ 3)
      ) := by
  rw [upstreamAlphaPoly_expanded, upstreamAlphaPoly_expanded]
  unfold upstreamAlphaDeriv
  grind

/-- Exact ε–δ derivative: `HasDerivAt upstreamAlphaPoly ((15/4) * (4θ² - 1)²) θ` for all `θ : R`. -/
theorem upstreamAlphaPoly_hasDerivAt (θ : R) :
    HasDerivAt upstreamAlphaPoly ((15 / 4 : R) * (4 * θ ^ 2 - 1) ^ 2) θ := by
  obtain ⟨B, hB0, hθB⟩ := absLe_of_exists_bound θ
  let M : R := 10 * (3 * B + 1) + 12 * (10 * B ^ 3 + 10 * B ^ 2 + 5 * B + 1)
  have hB2 : 0 ≤ B ^ 2 := sq_nonneg B
  have hB3 : 0 ≤ B ^ 3 := cube_nonneg_of_nonneg hB0
  have hM0 : 0 ≤ M := by dsimp [M]; grind
  apply hasDerivAt_of_quad_remainder (M := M) (δ₀ := 1) hM0 (by grind)
  intro h hh1 r hhr
  change AbsLe (upstreamAlphaPoly (θ + h) - upstreamAlphaPoly θ - upstreamAlphaDeriv θ * h) (M * (r * r))
  rw [upstreamAlphaPoly_remainder_eq]
  have hh2 := absLe_sq' hh1
  have hh3 := absLe_cube' hh1
  have hθ2 := absLe_sq' hθB
  have hθ3 := absLe_cube' hθB
  have ht1 : AbsLe (3 * θ + h) (3 * B + 1) :=
    absLe_add (absLe_const_mul' (c := 3) (by grind) hθB) hh1
  have h1 : AbsLe (-10 * (3 * θ + h)) (10 * (3 * B + 1)) := by
    have hneg := absLe_neg (absLe_const_mul' (c := 10) (by grind) ht1)
    have heq : -(10 * (3 * θ + h)) = -10 * (3 * θ + h) := by grind
    rw [heq] at hneg; exact hneg
  have ht2 : AbsLe (10 * θ ^ 3 + 10 * θ ^ 2 * h + 5 * θ * h ^ 2 + h ^ 3)
      (10 * B ^ 3 + 10 * B ^ 2 + 5 * B + 1) := by
    have p1 := absLe_const_mul' (c := 10) (by grind) hθ3
    have p2 : AbsLe (10 * θ ^ 2 * h) (10 * B ^ 2) := by
      have tmp := absLe_mul (absLe_const_mul' (c := 10) (by grind) hθ2) hh1
      have : (10 * B ^ 2) * 1 = 10 * B ^ 2 := by grind
      rw [this] at tmp; exact tmp
    have p3 : AbsLe (5 * θ * h ^ 2) (5 * B) := by
      have tmp := absLe_mul (absLe_const_mul' (c := 5) (by grind) hθB) hh2
      have : (5 * B) * (1 : R) ^ 2 = 5 * B := by grind
      rw [this] at tmp; exact tmp
    have p4 : AbsLe (h ^ 3) 1 := by
      have : (1 : R) ^ 3 = 1 := by grind
      rw [this] at hh3; exact hh3
    exact absLe_add (absLe_add (absLe_add p1 p2) p3) p4
  have h2 := absLe_const_mul' (c := 12) (by grind) ht2
  have hQ := absLe_add h1 h2
  have hprod := absLe_mul (absLe_mul hhr hhr) hQ
  have hcomm : (r * r) * M = M * (r * r) := by grind
  rw [hcomm] at hprod
  exact hprod

/-- Global non-negativity of `upstreamAlphaPoly`'s derivative: `(15/4) * (4θ² - 1)² ≥ 0` everywhere. -/
theorem upstreamAlphaDeriv_nonneg (θ : R) :
    0 ≤ (15 / 4 : R) * (4 * θ ^ 2 - 1) ^ 2 := by
  exact Lean.Grind.OrderedRing.mul_nonneg (by grind) (sq_nonneg (4 * θ ^ 2 - 1))

/-- Exact algebraic factorization of `1 - upstreamAlphaPoly θ`. -/
theorem upstreamAlphaPoly_one_sub_factor (θ : R) :
    1 - upstreamAlphaPoly θ =
      (1 / 8 : R) * (1 - 2 * θ) ^ 3 * (3 * (2 * θ) ^ 2 + 9 * (2 * θ) + 8) := by
  rw [upstreamAlphaPoly_expanded]
  grind

/-- Exact algebraic factorization of `1 + upstreamAlphaPoly θ`. -/
theorem upstreamAlphaPoly_one_add_factor (θ : R) :
    1 + upstreamAlphaPoly θ =
      (1 / 8 : R) * (1 + 2 * θ) ^ 3 * (3 * (2 * θ) ^ 2 - 9 * (2 * θ) + 8) := by
  rw [upstreamAlphaPoly_expanded]
  grind

private theorem quad_pos_plus (u : R) : 0 < 3 * u ^ 2 + 9 * u + 8 := by
  have hsq : 0 ≤ (u + 3 / 2 : R) ^ 2 := sq_nonneg (u + 3 / 2)
  have hid : 3 * u ^ 2 + 9 * u + 8 = 3 * (u + 3 / 2 : R) ^ 2 + 5 / 4 := by grind
  have hm := Lean.Grind.OrderedRing.mul_nonneg (by grind : (0 : R) ≤ 3) hsq
  grind

private theorem quad_pos_minus (u : R) : 0 < 3 * u ^ 2 - 9 * u + 8 := by
  have hsq : 0 ≤ (u - 3 / 2 : R) ^ 2 := sq_nonneg (u - 3 / 2)
  have hid : 3 * u ^ 2 - 9 * u + 8 = 3 * (u - 3 / 2 : R) ^ 2 + 5 / 4 := by grind
  have hm := Lean.Grind.OrderedRing.mul_nonneg (by grind : (0 : R) ≤ 3) hsq
  grind

/-- Exact range bound on `[-1/2, 1/2]`: `-1 ≤ upstreamAlphaPoly θ ≤ 1`. -/
theorem upstreamAlphaPoly_bounds (θ : R) (hlo : -(1 / 2 : R) ≤ θ) (hhi : θ ≤ 1 / 2) :
    -1 ≤ upstreamAlphaPoly θ ∧ upstreamAlphaPoly θ ≤ 1 := by
  constructor
  · have hf := upstreamAlphaPoly_one_add_factor θ
    have hc : 0 ≤ (1 + 2 * θ) ^ 3 := cube_nonneg_of_nonneg (by grind)
    have hq : 0 < 3 * (2 * θ) ^ 2 - 9 * (2 * θ) + 8 := quad_pos_minus (2 * θ)
    have h1 := Lean.Grind.OrderedRing.mul_nonneg (by grind : (0 : R) ≤ 1 / 8) hc
    have h2 := Lean.Grind.OrderedRing.mul_nonneg h1 (by grind : 0 ≤ 3 * (2 * θ) ^ 2 - 9 * (2 * θ) + 8)
    grind
  · have hf := upstreamAlphaPoly_one_sub_factor θ
    have hc : 0 ≤ (1 - 2 * θ) ^ 3 := cube_nonneg_of_nonneg (by grind)
    have hq : 0 < 3 * (2 * θ) ^ 2 + 9 * (2 * θ) + 8 := quad_pos_plus (2 * θ)
    have h1 := Lean.Grind.OrderedRing.mul_nonneg (by grind : (0 : R) ≤ 1 / 8) hc
    have h2 := Lean.Grind.OrderedRing.mul_nonneg h1 (by grind : 0 ≤ 3 * (2 * θ) ^ 2 + 9 * (2 * θ) + 8)
    grind

/-- Outside `[-1/2, 1/2]` on the right (`θ > 1/2`), `upstreamAlphaPoly θ > 1`, so `tf.clip_by_value`
clamps identically to `+1`. -/
theorem upstreamAlphaPoly_gt_one_of_gt_half (θ : R) (hgt : 1 / 2 < θ) :
    1 < upstreamAlphaPoly θ := by
  have hf := upstreamAlphaPoly_one_sub_factor θ
  have hc : (1 - 2 * θ) ^ 3 < 0 := cube_neg_of_neg (by grind)
  have hq : 0 < 3 * (2 * θ) ^ 2 + 9 * (2 * θ) + 8 := quad_pos_plus (2 * θ)
  have hpos1 : 0 < (1 / 8 : R) * (-(1 - 2 * θ) ^ 3) := mul_pos_of_pos (by grind) (by grind)
  have hpos2 : 0 < ((1 / 8 : R) * (-(1 - 2 * θ) ^ 3)) * (3 * (2 * θ) ^ 2 + 9 * (2 * θ) + 8) :=
    mul_pos_of_pos hpos1 hq
  grind

/-- Outside `[-1/2, 1/2]` on the left (`θ < -1/2`), `upstreamAlphaPoly θ < -1`, so `tf.clip_by_value`
clamps identically to `-1`. -/
theorem upstreamAlphaPoly_lt_neg_one_of_lt_neg_half (θ : R) (hlt : θ < -(1 / 2 : R)) :
    upstreamAlphaPoly θ < -1 := by
  have hf := upstreamAlphaPoly_one_add_factor θ
  have hc : (1 + 2 * θ) ^ 3 < 0 := cube_neg_of_neg (by grind)
  have hq : 0 < 3 * (2 * θ) ^ 2 - 9 * (2 * θ) + 8 := quad_pos_minus (2 * θ)
  have hpos1 : 0 < (1 / 8 : R) * (-(1 + 2 * θ) ^ 3) := mul_pos_of_pos (by grind) (by grind)
  have hpos2 : 0 < ((1 / 8 : R) * (-(1 + 2 * θ) ^ 3)) * (3 * (2 * θ) ^ 2 - 9 * (2 * θ) + 8) :=
    mul_pos_of_pos hpos1 hq
  grind

/-- Exact polynomial product identity: `θ * upstreamAlphaPoly θ = rabbitHalfP θ`. -/
theorem theta_mul_upstreamAlphaPoly_eq_rabbitHalfP (θ : R) :
    θ * upstreamAlphaPoly θ = rabbitHalfP θ := by
  rw [upstreamAlphaPoly_expanded, rabbitHalfP_expanded]
  grind

/-- `tf.clip_by_value(x, -1.0, 1.0)` matching `rabbit/fitter.py:2526`. -/
def clipUnit [DecidableLE R] (x : R) : R :=
  if x ≤ -1 then -1 else if 1 ≤ x then 1 else x

/-- Upstream `_mthetaalpha` second component `theta * tf.clip_by_value(alpha, -1, 1)`
(`rabbit/fitter.py:2523-2527`). -/
def upstreamThetaAlpha [DecidableLE R] (θ : R) : R :=
  θ * clipUnit (upstreamAlphaPoly θ)

/-- Absolute value `|θ|` in an ordered field with `DecidableLE`. -/
def absVal [DecidableLE R] (θ : R) : R :=
  if (0 : R) ≤ θ then θ else -θ

/-- Sign function matching `sign(θ)` for `θ ≠ 0`. -/
def signVal [DecidableLE R] (θ : R) : R :=
  if (0 : R) ≤ θ then 1 else -1

/-- `rabbit-verus-jax` piecewise `RabbitHalf` hinge (`rabbit_half_mthetaalpha` in
`verus/src/kernels.rs`). -/
def rabbitHalfHinge [DecidableLE R] (θ : R) : R :=
  if (1 / 2 : R) ≤ θ then θ
  else if θ ≤ -(1 / 2 : R) then -θ
  else rabbitHalfP θ

/-- Interior equivalence (`|θ| ≤ 1/2`): upstream `clip(upstreamAlphaPoly θ, -1, 1) * θ`
is identically equal to `rabbitHalfP θ = 12θ⁶ - 10θ⁴ + (15/4)θ²`. -/
theorem upstreamThetaAlpha_interior_eq_rabbitHalfP [DecidableLE R] (θ : R)
    (hlo : -(1 / 2 : R) ≤ θ) (hhi : θ ≤ 1 / 2) :
    upstreamThetaAlpha θ = rabbitHalfP θ := by
  have ⟨hb1, hb2⟩ := upstreamAlphaPoly_bounds θ hlo hhi
  unfold upstreamThetaAlpha clipUnit
  split
  · rename_i hle
    have heq : upstreamAlphaPoly θ = -1 := by grind
    rw [← theta_mul_upstreamAlphaPoly_eq_rabbitHalfP, heq]
  · split
    · rename_i _ hge
      have heq : upstreamAlphaPoly θ = 1 := by grind
      rw [← theta_mul_upstreamAlphaPoly_eq_rabbitHalfP, heq]
    · exact theta_mul_upstreamAlphaPoly_eq_rabbitHalfP θ

/-- Exterior sign identity: `θ * sign(θ) = |θ|` everywhere. -/
theorem theta_mul_sign_eq_abs [DecidableLE R] (θ : R) :
    θ * signVal θ = absVal θ := by
  unfold signVal absVal
  split <;> grind

/-- Exterior equivalence (`|θ| > 1/2`): upstream `upstreamThetaAlpha θ` is identically equal
to `θ * sign(θ) = |θ|`. -/
theorem upstreamThetaAlpha_exterior_eq_abs [DecidableLE R] (θ : R)
    (hext : (1 / 2 : R) < θ ∨ θ < -(1 / 2 : R)) :
    upstreamThetaAlpha θ = absVal θ := by
  unfold upstreamThetaAlpha clipUnit absVal
  rcases hext with hgt | hlt
  · have h1 := upstreamAlphaPoly_gt_one_of_gt_half θ hgt
    have hnot1 : ¬(upstreamAlphaPoly θ ≤ -1) := by grind
    have h2 : 1 ≤ upstreamAlphaPoly θ := by grind
    have h0 : (0 : R) ≤ θ := by grind
    simp [hnot1, h2, h0]
    grind
  · have h1 := upstreamAlphaPoly_lt_neg_one_of_lt_neg_half θ hlt
    have hle : upstreamAlphaPoly θ ≤ -1 := by grind
    have hnot0 : ¬((0 : R) ≤ θ) := by grind
    simp [hle, hnot0]
    grind

/-- Global piecewise equivalence (`∀ θ : R`): upstream `WMass/rabbit` `_mthetaalpha`
(`fitter.py:2523-2528`) is identically equal to `rabbit-verus-jax`'s `RabbitHalf` hinge everywhere. -/
theorem upstreamThetaAlpha_eq_rabbitHalfHinge [DecidableLE R] (θ : R) :
    upstreamThetaAlpha θ = rabbitHalfHinge θ := by
  unfold rabbitHalfHinge
  split
  · rename_i hge
    by_cases hle : θ ≤ (1 / 2 : R)
    · have hhalf : θ = 1 / 2 := by grind
      rw [hhalf, upstreamThetaAlpha_interior_eq_rabbitHalfP (1 / 2 : R) (by grind) (by grind),
          rabbitHalfP_half]
    · have hgt : (1 / 2 : R) < θ := by grind
      rw [upstreamThetaAlpha_exterior_eq_abs θ (Or.inl hgt)]
      unfold absVal
      have h0 : (0 : R) ≤ θ := by grind
      simp [h0]
  · rename_i hnotge
    split
    · rename_i hle
      by_cases hge2 : -(1 / 2 : R) ≤ θ
      · have hnhalf : θ = -(1 / 2 : R) := Std.Antisymm.antisymm _ _ hle hge2
        rw [hnhalf,
            upstreamThetaAlpha_interior_eq_rabbitHalfP (-(1 / 2 : R)) (by grind) (by grind),
            rabbitHalfP_neg_half]
        grind
      · have hlt : θ < -(1 / 2 : R) := by grind
        rw [upstreamThetaAlpha_exterior_eq_abs θ (Or.inr hlt)]
        unfold absVal
        have hnot0 : ¬((0 : R) ≤ θ) := by grind
        simp [hnot0]
    · rename_i hnotle
      exact upstreamThetaAlpha_interior_eq_rabbitHalfP θ (by grind) (by grind)

/-- Asymmetric log-multiplier exponent `logk_avg * θ + logk_halfdiff * hinge(θ)`
(`rabbit/tensorwriter.py:97-98`, `verus/src/kernels.rs`). -/
def asymLogMultiplier (logk_up logk_down : R) (hinge : R → R) (θ : R) : R :=
  ((logk_up - logk_down) / 2) * θ + ((logk_up + logk_down) / 2) * hinge θ

/-- Exact symmetric collapse: when `logk_up = -logk_down` (so `logk_halfdiff = 0`),
the asymmetric log-multiplier equals the symmetric linear form `logk_up * θ`,
invariant to the hinge function `hinge`. -/
theorem asymLogMultiplier_symmetric_collapse (logk_up logk_down : R) (hinge : R → R) (θ : R)
    (hsym : logk_up = -logk_down) :
    asymLogMultiplier logk_up logk_down hinge θ = logk_up * θ := by
  unfold asymLogMultiplier
  rw [hsym]
  grind

/-! ### 2. Upstream Barlow–Beeston-Lite Joint Poisson–Gamma Stationarity ≡ Profiled `γ*` -/

/-- Exact partial derivative `∂L_joint / ∂γ` of the joint Poisson–Gamma NLL
`L_joint(γ) = (γν - n) - n log(γν/n) + m(γ - 1 - log γ)`
(`rabbit/bbstat/bbstat.py:473,914-926`). -/
def dJointNll_dGamma (n m ν γ : R) : R :=
  ν - n / γ + m - m / γ

/-- Exact 2nd partial derivative `∂²L_joint / ∂γ² = (n + m) / γ²`. -/
def d2JointNll_dGamma2 (n m γ : R) : R :=
  (n + m) / γ ^ 2

/-- Closed-form profiled Barlow–Beeston-lite scale factor `γ* = (n + m) / (ν + m)`
(`verus/src/kernels.rs`). -/
def bbGammaStar (n m ν : R) : R :=
  (n + m) / (ν + m)

/-- Positivity of `γ* = (n + m) / (ν + m)` for `n ≥ 0, m > 0, ν > 0`. -/
theorem bbGammaStar_pos (n m ν : R) (hn : 0 ≤ n) (hm : 0 < m) (hν : 0 < ν) :
    0 < bbGammaStar n m ν := by
  unfold bbGammaStar
  exact div_pos_of_pos (by grind) (by grind)

/-- Exact unique stationarity of the joint Poisson–Gamma NLL in `γ`:
for `n ≥ 0, m > 0, ν > 0, γ > 0`, `∂L_joint/∂γ = 0 ↔ γ = (n + m) / (ν + m)`. -/
theorem dJointNll_dGamma_eq_zero_iff (n m ν γ : R)
    (_hn : 0 ≤ n) (hm : 0 < m) (hν : 0 < ν) (hγ : 0 < γ) :
    dJointNll_dGamma n m ν γ = 0 ↔ γ = bbGammaStar n m ν := by
  unfold dJointNll_dGamma bbGammaStar
  have hγ0 : γ ≠ 0 := by grind
  have hνm0 : ν + m ≠ 0 := by grind
  constructor
  · intro h
    grind
  · intro h
    rw [h]
    have hnm0 : n + m ≠ 0 := by grind
    grind

/-- Exact ε–δ derivative of `dJointNll_dGamma` wrt `γ` equals `(n + m) / γ²`. -/
theorem dJointNll_dGamma_hasDerivAt (n m ν γ : R) (hγ : γ ≠ 0) :
    HasDerivAt (dJointNll_dGamma n m ν) (d2JointNll_dGamma2 n m γ) γ := by
  have hd := hasDerivAt_const_div_add (-(n + m)) (ν + m) γ hγ
  have heq : ∀ t : R, -(n + m) / t + (ν + m) = dJointNll_dGamma n m ν t := by
    intro t; unfold dJointNll_dGamma; grind
  have hderiv : -(-(n + m)) / γ ^ 2 = d2JointNll_dGamma2 n m γ := by
    unfold d2JointNll_dGamma2; grind
  rw [hderiv] at hd
  exact hasDerivAt_congr heq hd

/-- Strict convexity of the joint Poisson–Gamma NLL in `γ`: `∂²L_joint / ∂γ² = (n + m) / γ² > 0`
for `n ≥ 0, m > 0, γ > 0`. -/
theorem d2JointNll_dGamma2_pos (n m γ : R) (hn : 0 ≤ n) (hm : 0 < m) (hγ : 0 < γ) :
    0 < d2JointNll_dGamma2 n m γ := by
  unfold d2JointNll_dGamma2
  exact div_pos_of_pos (by grind) (sq_pos_of_ne_zero (by grind))

/-- Partial derivative `∂L_joint / ∂ν = γ - n / ν` of the joint Poisson–Gamma NLL wrt `ν`
(`verus/src/kernels.rs`). -/
def dJointNll_dNu (n ν γ : R) : R :=
  γ - n / ν

/-- Exact envelope-theorem identity: substituting `γ* = (n + m) / (ν + m)` into
`∂L_joint / ∂ν = γ - n / ν` yields `m * (ν - n) / (ν * (ν + m)) = bbG1 n m ν` identically. -/
theorem bb_envelope_theorem (n m ν : R) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    dJointNll_dNu n ν (bbGammaStar n m ν) = bbG1 n m ν := by
  unfold dJointNll_dNu bbGammaStar
  rw [bbG1_partial_fractions n m ν hν hνm]

/-- Explicit joint Poisson–Gamma NLL in upstream textbook form:
`(γ * ν - n) - n * log(γ * ν / n) + m * (γ - 1 - log γ)`. -/
def bbJointNll (L : LogSpec R) (n m ν γ : R) : R :=
  (γ * ν - n) - n * L.log (γ * ν / n) + m * (γ - 1 - L.log γ)

/-- `rabbit-verus-jax` cancellation-free profiled Barlow–Beeston-lite NLL
(`verus/src/kernels.rs`):
`n * xMinusLn1p((γ*ν - n) / n) + m * xMinusLn1p(γ* - 1)`. -/
def bbProfiledNllCancelFree (L : LogSpec R) (n m ν : R) : R :=
  let γ := bbGammaStar n m ν
  n * xMinusLn1p L ((γ * ν - n) / n) + m * xMinusLn1p L (γ - 1)

/-- Exact cancellation of linear terms at the profiled stationary point `γ*`:
`(γ* ν - n) + m (γ* - 1) = 0`. -/
theorem bbProfiledNll_linear_cancel (n m ν : R) (hνm : ν + m ≠ 0) :
    (bbGammaStar n m ν * ν - n) + m * (bbGammaStar n m ν - 1) = 0 := by
  unfold bbGammaStar
  grind

/-- Exact equivalence between upstream's explicit profiled Poisson–Gamma NLL and
`rabbit-verus-jax`'s cancellation-free `x_minus_ln1p` form for all `n > 0, m > 0, ν > 0`. -/
theorem bbProfiledNll_eq_joint (L : LogSpec R) (n m ν : R)
    (hn : 0 < n) (_hm : 0 < m) (_hν : 0 < ν) :
    bbProfiledNllCancelFree L n m ν = bbJointNll L n m ν (bbGammaStar n m ν) := by
  unfold bbProfiledNllCancelFree bbJointNll xMinusLn1p
  dsimp only
  let γ := bbGammaStar n m ν
  have h1 : 1 + (γ * ν - n) / n = γ * ν / n := one_add_u_eq_nu_div_n n (γ * ν) hn
  have h2 : 1 + (γ - 1) = γ := by grind
  change n * ((γ * ν - n) / n - L.log (1 + (γ * ν - n) / n)) +
      m * (γ - 1 - L.log (1 + (γ - 1))) =
    (γ * ν - n) - n * L.log (γ * ν / n) + m * (γ - 1 - L.log γ)
  rw [h1, h2]
  have hn0 : n ≠ 0 := by grind
  have h3 : n * ((γ * ν - n) / n) = γ * ν - n := by grind
  grind

/-- Unconditional non-negativity of the profiled Barlow–Beeston-lite NLL for `n > 0, m > 0, ν > 0`. -/
theorem bbProfiledNll_nonneg (L : LogSpec R) (n m ν : R)
    (hn : 0 < n) (hm : 0 < m) (hν : 0 < ν) :
    0 ≤ bbProfiledNllCancelFree L n m ν := by
  unfold bbProfiledNllCancelFree
  dsimp only
  let γ := bbGammaStar n m ν
  change 0 ≤ n * xMinusLn1p L ((γ * ν - n) / n) + m * xMinusLn1p L (γ - 1)
  have hγ : 0 < γ := bbGammaStar_pos n m ν (by grind) hm hν
  have hγν : 0 < γ * ν := mul_pos_of_pos hγ hν
  have hu1 : -1 < (γ * ν - n) / n := by
    have h1 := one_add_u_eq_nu_div_n n (γ * ν) hn
    have hpos := div_pos_of_pos hγν hn
    grind
  have hu2 : -1 < γ - 1 := by grind
  have ht1 : 0 ≤ n * xMinusLn1p L ((γ * ν - n) / n) :=
    Lean.Grind.OrderedRing.mul_nonneg (by grind) (xMinusLn1p_nonneg L ((γ * ν - n) / n) hu1)
  have ht2 : 0 ≤ m * xMinusLn1p L (γ - 1) :=
    Lean.Grind.OrderedRing.mul_nonneg (by grind) (xMinusLn1p_nonneg L (γ - 1) hu2)
  grind

/-- Exact zero of the profiled Barlow–Beeston-lite NLL at the Asimov point `ν = n`. -/
theorem bbProfiledNll_asimov_zero (L : LogSpec R) (n m : R) (hn : 0 < n) (hm : 0 < m) :
    bbProfiledNllCancelFree L n m n = 0 := by
  unfold bbProfiledNllCancelFree
  dsimp only
  have hγ1 : bbGammaStar n m n = 1 := by
    unfold bbGammaStar
    have hnm0 : n + m ≠ 0 := by grind
    grind
  rw [hγ1]
  have h0a : (1 * n - n) / n = 0 := by grind
  have h0b : (1 : R) - 1 = 0 := by grind
  rw [h0a, h0b, xMinusLn1p_zero]
  grind

/-- Multiplicative-law extension of `LogSpec` (satisfied by `(ℝ, Real.log)`), used to prove
equivalence with the GPU difference form `n * xMinusLn1p(u) - (n + m) * xMinusLn1p(v)`
(`generated_verified_math.cuh:124`). -/
structure LogMulSpec (R : Type) [Lean.Grind.Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
    [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [Lean.Grind.IsCharP R 0]
    extends LogSpec R where
  log_mul : ∀ x y : R, 0 < x → 0 < y → log (x * y) = log x + log y

/-- Exact equivalence between `bbProfiledNllCancelFree` (CPU `morphing_bbstat.rs:603`) and the
GPU difference form `n * xMinusLn1p((ν - n)/n) - (n + m) * xMinusLn1p((ν - n)/(n + m))`
(`rabbit_jax/_verified_kernels.py:124`). -/
theorem bbProfiledNll_eq_cuh_diff (L : LogMulSpec R) (n m ν : R)
    (hn : 0 < n) (hm : 0 < m) (hν : 0 < ν) :
    bbProfiledNllCancelFree L.toLogSpec n m ν =
      n * xMinusLn1p L.toLogSpec ((ν - n) / n)
        - (n + m) * xMinusLn1p L.toLogSpec ((ν - n) / (n + m)) := by
  rw [bbProfiledNll_eq_joint L.toLogSpec n m ν hn hm hν]
  unfold bbJointNll xMinusLn1p
  let γ := bbGammaStar n m ν
  change (γ * ν - n) - n * L.log (γ * ν / n) + m * (γ - 1 - L.log γ) =
    n * ((ν - n) / n - L.log (1 + (ν - n) / n)) -
      (n + m) * ((ν - n) / (n + m) - L.log (1 + (ν - n) / (n + m)))
  have hnm : 0 < n + m := by grind
  have hνm : 0 < ν + m := by grind
  have hγ : 0 < γ := bbGammaStar_pos n m ν (by grind) hm hν
  have hlin : (γ * ν - n) + m * (γ - 1) = 0 := bbProfiledNll_linear_cancel n m ν (by grind)
  have hu : 1 + (ν - n) / n = ν / n := one_add_u_eq_nu_div_n n ν hn
  have hv : 1 + (ν - n) / (n + m) = (ν + m) / (n + m) := by
    have hnm0 : n + m ≠ 0 := by grind
    grind
  rw [hu, hv]
  have hνn_pos : 0 < ν / n := div_pos_of_pos hν hn
  have hprod1 : γ * (ν / n) = γ * ν / n := by grind
  have hlog1 : L.log (γ * ν / n) = L.log γ + L.log (ν / n) := by
    rw [← hprod1]
    exact L.log_mul γ (ν / n) hγ hνn_pos
  have hinv_pos : 0 < (ν + m) / (n + m) := div_pos_of_pos hνm hnm
  have hmul_inv : γ * ((ν + m) / (n + m)) = 1 := by
    dsimp [γ, bbGammaStar]
    have hnm0 : n + m ≠ 0 := by grind
    have hνm0 : ν + m ≠ 0 := by grind
    grind
  have hlog_inv : L.log ((ν + m) / (n + m)) = -L.log γ := by
    have h1 := L.log_mul γ ((ν + m) / (n + m)) hγ hinv_pos
    rw [hmul_inv, L.log_one] at h1
    grind
  rw [hlog1, hlog_inv]
  have hn0 : n ≠ 0 := by grind
  have hnm0 : n + m ≠ 0 := by grind
  have hcancel1 : n * ((ν - n) / n) = ν - n := by grind
  have hcancel2 : (n + m) * ((ν - n) / (n + m)) = ν - n := by grind
  grind

/-! ### 3. Upstream Weighted Gaussian Constraints & NOI Zero-Weight Equivalence (`fitter.py:5472`) -/

/-- Weighted Gaussian constraint NLL `(1/2) * w * (θ - θ0)²` (`rabbit/fitter.py:5472`). -/
def gaussianConstraintNll (w θ θ0 : R) : R :=
  (1 / 2 : R) * w * (θ - θ0) ^ 2

/-- Exact 1st derivative `w * (θ - θ0)` of `gaussianConstraintNll`. -/
def gaussianConstraintDeriv (w θ θ0 : R) : R :=
  w * (θ - θ0)

/-- Exact ε–δ 1st derivative of `gaussianConstraintNll` wrt `θ`. -/
theorem gaussianConstraintNll_hasDerivAt (w θ θ0 : R) :
    HasDerivAt (fun t => gaussianConstraintNll w t θ0) (gaussianConstraintDeriv w θ θ0) θ := by
  have hd := hasDerivAt_const_mul_sub_sq ((1 / 2 : R) * w) θ0 θ
  have heq : ∀ t : R, ((1 / 2 : R) * w) * (t - θ0) ^ 2 = gaussianConstraintNll w t θ0 := by
    intro t; unfold gaussianConstraintNll; grind
  have hderiv : 2 * ((1 / 2 : R) * w) * (θ - θ0) = gaussianConstraintDeriv w θ θ0 := by
    unfold gaussianConstraintDeriv; grind
  rw [hderiv] at hd
  exact hasDerivAt_congr heq hd

/-- Exact ε–δ 2nd derivative of `gaussianConstraintNll` wrt `θ` equals the precision weight `w`. -/
theorem gaussianConstraintDeriv_hasDerivAt (w θ θ0 : R) :
    HasDerivAt (fun t => gaussianConstraintDeriv w t θ0) w θ := by
  have hd := hasDerivAt_affine w (-w * θ0) θ
  have heq : ∀ t : R, w * t + (-w * θ0) = gaussianConstraintDeriv w t θ0 := by
    intro t; unfold gaussianConstraintDeriv; grind
  exact hasDerivAt_congr heq hd

/-- Non-negativity of the weighted Gaussian constraint NLL whenever `w ≥ 0`. -/
theorem gaussianConstraintNll_nonneg (w θ θ0 : R) (hw : 0 ≤ w) :
    0 ≤ gaussianConstraintNll w θ θ0 := by
  unfold gaussianConstraintNll
  have h1 : 0 ≤ (1 / 2 : R) * w := Lean.Grind.OrderedRing.mul_nonneg (by grind) hw
  exact Lean.Grind.OrderedRing.mul_nonneg h1 (sq_nonneg (θ - θ0))

/-- Exact zero at the constraint center `θ = θ0`. -/
theorem gaussianConstraintNll_at_center (w θ0 : R) :
    gaussianConstraintNll w θ0 θ0 = 0 := by
  unfold gaussianConstraintNll; grind

/-- Exact NOI (`hconstraintweights == 0`) vanishing: zero-weight parameters contribute 0
to both constraint NLL and constraint gradient. -/
theorem gaussianConstraintNll_noi_zero (θ θ0 : R) :
    gaussianConstraintNll 0 θ θ0 = 0 ∧ gaussianConstraintDeriv 0 θ θ0 = 0 := by
  unfold gaussianConstraintNll gaussianConstraintDeriv
  grind

/-! ### 4. Upstream `ABCD` & `ExtendedABCD` (`abcd_model.py`, `extended_abcd_model.py:13,140-142,284-286`)
       ≡ `rabbit_jax` extended ABCD predictor -/

/-- Standard 4-region `ABCD` prediction `D = yieldCorr * c * b / a`
(`rabbit/param_models/abcd_model.py`). -/
def abcdPredict (a b c yieldCorr : R) : R :=
  yieldCorr * c * b / a

/-- Upstream 4-region `ABCD` MC yield-correction factor `mc_C * mc_B / (mc_A * mc_D)`. -/
def abcdMcFactorD (mcA mcB mcC mcD : R) : R :=
  (mcC * mcB) / (mcA * mcD)

/-- Exact yield-correction conservation for 4-region `ABCD`:
with `mc_factor_D = (mc_C * mc_B) / (mc_A * mc_D)`, `mc_D * rnorm_D = (mc_C * c) * (mc_B * b) / (mc_A * a)`. -/
theorem abcd_yield_correction_conservation
    (a b c mcA mcB mcC mcD : R)
    (ha : a ≠ 0) (hmcA : mcA ≠ 0) (hmcD : mcD ≠ 0) :
    let rnorm_D := abcdPredict a b c (abcdMcFactorD mcA mcB mcC mcD)
    mcD * rnorm_D = (mcC * c) * (mcB * b) / (mcA * a) := by
  dsimp only
  unfold abcdPredict abcdMcFactorD
  have h1 : mcA * mcD ≠ 0 := by intro hz; grind
  have h2 : mcA * a ≠ 0 := by intro hz; grind
  grind

/-- `ExtendedABCD` region-D prediction `D = yieldCorr * c * ax * b² / (bx * a²)`
(`rabbit/param_models/extended_abcd_model.py:284-286`, `rabbit_ext.rs:565-568`). -/
def extAbcdPredict (a b c ax bx yieldCorr : R) : R :=
  yieldCorr * c * ax * b ^ 2 / (bx * a ^ 2)

/-- Upstream MC yield-correction factor
`mc_factor_D = (mc_C * mc_Ax * mc_B²) / (mc_Bx * mc_A² * mc_D)`
(`rabbit/param_models/extended_abcd_model.py:140-142`). -/
def extAbcdMcFactorD (mcA mcB mcC mcD mcAx mcBx : R) : R :=
  (mcC * mcAx * mcB ^ 2) / (mcBx * mcA ^ 2 * mcD)

/-- Exact log-linear fake-rate extrapolation identity (`extended_abcd_model.py:13-16`):
with `f_sb = B / A` and `f_xsb = Bx / Ax`, `f_sig = f_sb² / f_xsb` implies
`D = C * f_sig = C * Ax * B² / (Bx * A²)`. -/
theorem extAbcd_fake_rate_extrapolation (a b c ax bx : R)
    (ha : a ≠ 0) (hax : ax ≠ 0) (hbx : bx ≠ 0) :
    let f_sb := b / a
    let f_xsb := bx / ax
    let f_sig := f_sb ^ 2 / f_xsb
    c * f_sig = extAbcdPredict a b c ax bx 1 := by
  dsimp only
  unfold extAbcdPredict
  have ha2 : a ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero ha; grind
  have hden : bx * a ^ 2 ≠ 0 := by
    intro hz
    have : bx = 0 ∨ a ^ 2 = 0 := by grind
    rcases this with h0 | h0 <;> contradiction
  grind

/-- Exact yield-correction conservation (`extended_abcd_model.py:37-40,134-142`):
with `mc_factor_D = (mc_C * mc_Ax * mc_B²) / (mc_Bx * mc_A² * mc_D)`, the predicted yield
`D_yield = mc_D * rnorm_D` satisfies the exact yield-level extended-ABCD equation. -/
theorem extAbcd_yield_correction_conservation
    (a b c ax bx mcA mcB mcC mcD mcAx mcBx : R)
    (ha : a ≠ 0) (hbx : bx ≠ 0)
    (hmcA : mcA ≠ 0) (hmcBx : mcBx ≠ 0) (hmcD : mcD ≠ 0) :
    let rnorm_D := extAbcdPredict a b c ax bx (extAbcdMcFactorD mcA mcB mcC mcD mcAx mcBx)
    mcD * rnorm_D =
      (mcC * c) * (mcAx * ax) * (mcB * b) ^ 2 / ((mcBx * bx) * (mcA * a) ^ 2) := by
  dsimp only
  unfold extAbcdPredict extAbcdMcFactorD
  have ha2 : a ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero ha; grind
  have hmcA2 : mcA ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero hmcA; grind
  have hden1 : bx * a ^ 2 ≠ 0 := by intro hz; grind
  have hden2 : mcBx * mcA ^ 2 * mcD ≠ 0 := by intro hz; grind
  have hden3 : (mcBx * bx) * (mcA * a) ^ 2 ≠ 0 := by
    have hma : mcA * a ≠ 0 := by intro h0; grind
    have hma2 : (mcA * a) ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero hma; grind
    have hmb : mcBx * bx ≠ 0 := by intro h0; grind
    intro hz; grind
  grind

/-- Exact algebraic match with `rabbit-verus-jax`'s factored `inv_denom = yieldCorr / (bx * a²)`
evaluation (`rabbit_ext.rs:566-568`). -/
theorem extAbcd_matches_verus_inv_denom (a b c ax bx yieldCorr : R) :
    let inv_denom := yieldCorr / (bx * a ^ 2)
    c * ax * b ^ 2 * inv_denom = extAbcdPredict a b c ax bx yieldCorr := by
  dsimp only
  unfold extAbcdPredict
  grind

/-- Exact partial derivative `∂D / ∂a = -2 * D / a` matching `rabbit_ext.rs:573`. -/
theorem extAbcd_hasDerivAt_a (a b c ax bx yieldCorr : R) (ha : a ≠ 0) (hbx : bx ≠ 0) :
    HasDerivAt (fun a' => extAbcdPredict a' b c ax bx yieldCorr)
      (-2 * extAbcdPredict a b c ax bx yieldCorr / a) a := by
  let k : R := yieldCorr * c * ax * b ^ 2 / bx
  have hd := hasDerivAt_const_div_sq k a ha
  have heq : ∀ t : R, k / t ^ 2 = extAbcdPredict t b c ax bx yieldCorr := by
    intro t
    unfold extAbcdPredict
    dsimp [k]
    grind
  have hderiv : -2 * k / a ^ 3 = -2 * extAbcdPredict a b c ax bx yieldCorr / a := by
    unfold extAbcdPredict
    dsimp [k]
    have ha2 : a ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero ha; grind
    have ha3 : a ^ 3 ≠ 0 := by
      intro hz; have : a ^ 2 * a = 0 := by grind
      have : a ^ 2 = 0 ∨ a = 0 := by grind
      rcases this with h0 | h0 <;> contradiction
    grind
  rw [hderiv] at hd
  exact hasDerivAt_congr heq hd

/-- Exact partial derivative `∂D / ∂b = 2 * c * ax * b * inv_denom` matching `rabbit_ext.rs:575`. -/
theorem extAbcd_hasDerivAt_b (a b c ax bx yieldCorr : R) :
    HasDerivAt (fun b' => extAbcdPredict a b' c ax bx yieldCorr)
      (2 * c * ax * b * (yieldCorr / (bx * a ^ 2))) b := by
  let k : R := c * ax * (yieldCorr / (bx * a ^ 2))
  have hd := hasDerivAt_const_mul_sub_sq k 0 b
  have heq : ∀ t : R, k * (t - 0) ^ 2 = extAbcdPredict a t c ax bx yieldCorr := by
    intro t; unfold extAbcdPredict; dsimp [k]; grind
  have hderiv : 2 * k * (b - 0) = 2 * c * ax * b * (yieldCorr / (bx * a ^ 2)) := by
    dsimp [k]; grind
  rw [hderiv] at hd
  exact hasDerivAt_congr heq hd

/-- Exact partial derivative `∂D / ∂c = ax * b² * inv_denom` matching `rabbit_ext.rs:576`. -/
theorem extAbcd_hasDerivAt_c (a b c ax bx yieldCorr : R) :
    HasDerivAt (fun c' => extAbcdPredict a b c' ax bx yieldCorr)
      (ax * b ^ 2 * (yieldCorr / (bx * a ^ 2))) c := by
  let k : R := ax * b ^ 2 * (yieldCorr / (bx * a ^ 2))
  have hd := hasDerivAt_affine k 0 c
  have heq : ∀ t : R, k * t + 0 = extAbcdPredict a b t ax bx yieldCorr := by
    intro t; unfold extAbcdPredict; dsimp [k]; grind
  exact hasDerivAt_congr heq hd

/-- Exact partial derivative `∂D / ∂ax = c * b² * inv_denom` matching `rabbit_ext.rs:577`. -/
theorem extAbcd_hasDerivAt_ax (a b c ax bx yieldCorr : R) :
    HasDerivAt (fun ax' => extAbcdPredict a b c ax' bx yieldCorr)
      (c * b ^ 2 * (yieldCorr / (bx * a ^ 2))) ax := by
  let k : R := c * b ^ 2 * (yieldCorr / (bx * a ^ 2))
  have hd := hasDerivAt_affine k 0 ax
  have heq : ∀ t : R, k * t + 0 = extAbcdPredict a b c t bx yieldCorr := by
    intro t; unfold extAbcdPredict; dsimp [k]; grind
  exact hasDerivAt_congr heq hd

/-- Exact partial derivative `∂D / ∂bx = -D / bx` matching `rabbit_ext.rs:581`. -/
theorem extAbcd_hasDerivAt_bx (a b c ax bx yieldCorr : R) (ha : a ≠ 0) (hbx : bx ≠ 0) :
    HasDerivAt (fun bx' => extAbcdPredict a b c ax bx' yieldCorr)
      (-(extAbcdPredict a b c ax bx yieldCorr) / bx) bx := by
  let k : R := yieldCorr * c * ax * b ^ 2 / a ^ 2
  have hd := hasDerivAt_const_div_add k 0 bx hbx
  have heq : ∀ t : R, k / t + 0 = extAbcdPredict a b c ax t yieldCorr := by
    intro t; unfold extAbcdPredict; dsimp [k]; grind
  have hderiv : -k / bx ^ 2 = -(extAbcdPredict a b c ax bx yieldCorr) / bx := by
    unfold extAbcdPredict; dsimp [k]
    have ha2 : a ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero ha; grind
    have hbx2 : bx ^ 2 ≠ 0 := by have := sq_pos_of_ne_zero hbx; grind
    grind
  rw [hderiv] at hd
  exact hasDerivAt_congr heq hd

/-! ### 5. Upstream `SmoothExtendedABCD` Chebyshev & `AxisExpPolyModel` Exponential Basis
       (`smooth_extended_abcd_model.py:221-233,435-451`, `param_model.py:1038`) -/

/-- Chebyshev polynomials of the first kind `T_k(x)` matching the recurrence in
`rabbit/param_models/smooth_extended_abcd_model.py:227-232`. -/
def chebyT : Nat → R → R
  | 0, _ => 1
  | 1, x => x
  | k + 2, x => 2 * x * chebyT (k + 1) x - chebyT k x

theorem chebyT_zero (x : R) : chebyT 0 x = 1 := rfl
theorem chebyT_one (x : R) : chebyT 1 x = x := rfl

theorem chebyT_two (x : R) : chebyT 2 x = 2 * x ^ 2 - 1 := by
  simp only [chebyT]
  grind

theorem chebyT_three (x : R) : chebyT 3 x = 4 * x ^ 3 - 3 * x := by
  simp only [chebyT]
  grind

/-- Every Chebyshev polynomial satisfies `T_k(1) = 1`. -/
theorem chebyT_at_one : ∀ k : Nat, chebyT k (1 : R) = 1
  | 0 => rfl
  | 1 => rfl
  | k + 2 => by
    simp only [chebyT, chebyT_at_one (k + 1), chebyT_at_one k]
    grind

/-- Affine rescaling from `[lo, hi]` to `[-1, 1]`
(`rabbit/param_models/smooth_extended_abcd_model.py:222`). -/
def rescaleToUnit (x lo hi : R) : R :=
  2 * (x - lo) / (hi - lo) - 1

theorem rescaleToUnit_lo (lo hi : R) (hne : lo ≠ hi) :
    rescaleToUnit lo lo hi = -1 := by
  unfold rescaleToUnit
  have hd : hi - lo ≠ 0 := by grind
  grind

theorem rescaleToUnit_hi (lo hi : R) (hne : lo ≠ hi) :
    rescaleToUnit hi lo hi = 1 := by
  unfold rescaleToUnit
  have hd : hi - lo ≠ 0 := by grind
  grind

theorem rescaleToUnit_mid (lo hi : R) (hne : lo ≠ hi) :
    rescaleToUnit ((lo + hi) / 2) lo hi = 0 := by
  unfold rescaleToUnit
  have hd : hi - lo ≠ 0 := by grind
  grind

/-- Characterizing laws of the exponential function in an ordered field `R`
(zero custom `axiom`s; instantiated by `(ℝ, Real.exp)`). -/
structure AbsExp (R : Type) [Lean.Grind.Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
    [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [Lean.Grind.IsCharP R 0] where
  exp : R → R
  exp_zero : exp 0 = 1
  exp_add : ∀ a b : R, exp (a + b) = exp a * exp b
  exp_pos : ∀ a : R, 0 < exp a

theorem absExp_neg (E : AbsExp R) (a : R) : E.exp (-a) = (E.exp a)⁻¹ := by
  have h1 := E.exp_add a (-a)
  have h0 : a + -a = 0 := by grind
  rw [h0, E.exp_zero] at h1
  have hpos := E.exp_pos a
  have hne : E.exp a ≠ 0 := by grind
  grind

theorem absExp_sub (E : AbsExp R) (a b : R) : E.exp (a - b) = E.exp a / E.exp b := by
  have h1 : a - b = a + -b := by grind
  rw [h1, E.exp_add, absExp_neg]
  grind

theorem absExp_two_mul (E : AbsExp R) (a : R) : E.exp (2 * a) = (E.exp a) ^ 2 := by
  have h1 : 2 * a = a + a := by grind
  rw [h1, E.exp_add]
  grind

/-- Exact `SmoothExtendedABCD` log-space equivalence theorem
(`smooth_extended_abcd_model.py:436-449`): evaluating regions via `exp(L_r)` and combining
`C * Ax * B² / (Bx * A²)` is identically equal to `exp(L_C + L_Ax + 2*L_B - L_Bx - 2*L_A)`. -/
theorem smoothExtAbcd_log_space_equiv (E : AbsExp R) (lA lB lC lAx lBx : R) :
    E.exp lC * E.exp lAx * (E.exp lB) ^ 2 / (E.exp lBx * (E.exp lA) ^ 2) =
      E.exp (lC + lAx + 2 * lB - lBx - 2 * lA) := by
  rw [absExp_sub, absExp_sub, E.exp_add, E.exp_add, absExp_two_mul, absExp_two_mul]
  have hA : E.exp lA ≠ 0 := by have := E.exp_pos lA; grind
  have hBx : E.exp lBx ≠ 0 := by have := E.exp_pos lBx; grind
  grind

/-- Finite sum `∑_{i < m} f i` over `Fin m`. -/
def finSum : (m : Nat) → (Fin m → R) → R
  | 0, _ => 0
  | m + 1, f => finSum m (fun i => f i.castSucc) + f (Fin.last m)

/-- General linear-basis exponential model `exp(c₀ + ∑_{k < m} c_k * B_k)` matching
`AxisExpPolyModel` (`rabbit/param_models/param_model.py:1038`). -/
def axisExpPolyEval (E : AbsExp R) {m : Nat} (c0 : R) (c basis : Fin m → R) : R :=
  E.exp (c0 + finSum m (fun i => c i * basis i))

/-- Strict positivity of `AxisExpPolyModel` for all coefficients and basis vectors. -/
theorem axisExpPolyEval_pos (E : AbsExp R) {m : Nat} (c0 : R) (c basis : Fin m → R) :
    0 < axisExpPolyEval E c0 c basis :=
  E.exp_pos _

private theorem finSum_zero_terms : ∀ (m : Nat) (basis : Fin m → R),
    finSum m (fun i => (0 : R) * basis i) = 0
  | 0, _ => rfl
  | m + 1, basis => by
    simp only [finSum]
    rw [finSum_zero_terms m (fun i => basis i.castSucc)]
    grind

/-- At zero parameters `(c₀ = 0, c = 0)`, `AxisExpPolyModel` equals `1` identically. -/
theorem axisExpPolyEval_zero_params (E : AbsExp R) {m : Nat} (basis : Fin m → R) :
    axisExpPolyEval E 0 (fun _ => 0) basis = 1 := by
  unfold axisExpPolyEval
  rw [finSum_zero_terms m basis]
  have h0 : (0 : R) + 0 = 0 := by grind
  rw [h0, E.exp_zero]

/-- Exact order nesting at zero: setting the top-order coefficient `c_top = 0` reduces
order `K` identically to order `K - 1`. -/
theorem axisExpPolyEval_nesting_zero (E : AbsExp R) {m : Nat}
    (c0 : R) (c basis : Fin (m + 1) → R) (htop : c (Fin.last m) = 0) :
    axisExpPolyEval E c0 c basis =
      axisExpPolyEval E c0 (fun i => c i.castSucc) (fun i => basis i.castSucc) := by
  unfold axisExpPolyEval
  simp only [finSum, htop]
  have h0 : c0 + (finSum m (fun i => c i.castSucc * basis i.castSucc) + 0 * basis (Fin.last m)) =
      c0 + finSum m (fun i => c i.castSucc * basis i.castSucc) := by grind
  rw [h0]

/-! ### 6. Upstream Mappings (`Project`, `Ratio`, `Asymmetry`, `AngularCoefficients`, `LamTung`) -/

/-- Elementwise ratio mapping `num / den` (`rabbit/mappings/ratio.py:167`,
`rabbit/mappings/angular_coefficients.py:139`, `rabbit_ext.rs:600,674`). -/
def ratioMap (num den : R) : R :=
  num / den

/-- Exact ε–δ partial derivative `∂(num / den) / ∂num = 1 / den` matching `rabbit_ext.rs:625,688`. -/
theorem ratioMap_hasDerivAt_num (num den : R) :
    HasDerivAt (fun num' => ratioMap num' den) (1 / den) num := by
  have hd := hasDerivAt_affine (1 / den) 0 num
  have heq : ∀ t : R, (1 / den) * t + 0 = ratioMap t den := by
    intro t; unfold ratioMap; grind
  exact hasDerivAt_congr heq hd

/-- Exact ε–δ partial derivative `∂(num / den) / ∂den = -num / den²` matching `rabbit_ext.rs:626,689`. -/
theorem ratioMap_hasDerivAt_den (num den : R) (hden : den ≠ 0) :
    HasDerivAt (fun den' => ratioMap num den') (-num / den ^ 2) den := by
  have hd := hasDerivAt_const_div_add num 0 den hden
  have heq : ∀ t : R, num / t + 0 = ratioMap num t := by
    intro t; unfold ratioMap; grind
  exact hasDerivAt_congr heq hd

/-- Exact match between `rabbit-verus-jax`'s `inv_ul = 1 / sigma_ul` formulas in
`angular_coefficients_f64` (`rabbit_ext.rs:618-626`) and `ratioMap` derivatives. -/
theorem angularCoeff_matches_ratioMap (sigma_m sigma_ul : R) :
    let inv_ul := 1 / sigma_ul
    sigma_m * inv_ul = ratioMap sigma_m sigma_ul ∧
      -sigma_m * (inv_ul * inv_ul) = -sigma_m / sigma_ul ^ 2 := by
  dsimp only
  unfold ratioMap
  grind

/-- Asymmetry mapping `A = (a - b) / (a + b)` (`rabbit/mappings/ratio.py:202`). -/
def asymmetryMap (a b : R) : R :=
  (a - b) / (a + b)

/-- Exact physical bounds `-1 ≤ (a - b)/(a + b) ≤ 1` for non-negative yields `a ≥ 0, b ≥ 0, a + b > 0`. -/
theorem asymmetryMap_bounds (a b : R) (ha : 0 ≤ a) (hb : 0 ≤ b) (hsum : 0 < a + b) :
    -1 ≤ asymmetryMap a b ∧ asymmetryMap a b ≤ 1 := by
  unfold asymmetryMap
  have hsum0 : a + b ≠ 0 := by grind
  have h1 : (a - b) / (a + b) + 1 = (2 * a) / (a + b) := by grind
  have h2 : 1 - (a - b) / (a + b) = (2 * b) / (a + b) := by grind
  have hp1 : 0 ≤ (2 * a) / (a + b) := div_nonneg_of_nonneg_pos (by grind) hsum
  have hp2 : 0 ≤ (2 * b) / (a + b) := div_nonneg_of_nonneg_pos (by grind) hsum
  grind

/-- Exact antisymmetry under argument swap: `asymmetryMap b a = -asymmetryMap a b`. -/
theorem asymmetryMap_antisymm (a b : R) :
    asymmetryMap b a = -asymmetryMap a b := by
  unfold asymmetryMap
  grind

/-- Lam–Tung violation `A₀ - A₂` (`rabbit/mappings/angular_coefficients.py:161-165`,
`rabbit_ext.rs:635-646`). -/
def lamTung (a0 a2 : R) : R :=
  a0 - a2

/-- Exact linearity of `LamTung`: `A₀ - A₂ = (σ₀ - σ₂) / σ_UL`. -/
theorem lamTung_linear_eq (sigma0 sigma2 sigma_ul : R) :
    lamTung (ratioMap sigma0 sigma_ul) (ratioMap sigma2 sigma_ul) =
      (sigma0 - sigma2) / sigma_ul := by
  unfold lamTung ratioMap
  grind

/-- Left-fold sum over a list of bin yields (`Project` / multi-GPU shard reduction). -/
def listSum (xs : List R) : R :=
  xs.foldl (· + ·) 0

private theorem listSum_foldl_shift (acc : R) : ∀ xs : List R,
    xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0
  | [] => by simp; grind
  | x :: xs => by
    simp only [List.foldl_cons]
    rw [listSum_foldl_shift (acc + x) xs, listSum_foldl_shift (0 + x) xs]
    grind

/-- Exact bin-partition sum additivity: `(xs ++ ys).foldl (+) 0 = xs.foldl (+) 0 + ys.foldl (+) 0`. -/
theorem listSum_append (xs ys : List R) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  unfold listSum
  rw [List.foldl_append, listSum_foldl_shift]

/-- Exact total-yield conservation under arbitrary projection or multi-GPU shard partition:
`listSum xss.flatten = listSum (xss.map listSum)`. -/
theorem listSum_flatten : ∀ xss : List (List R),
    listSum xss.flatten = listSum (xss.map listSum)
  | [] => rfl
  | xs :: xss => by
    simp only [List.flatten_cons, List.map_cons]
    rw [listSum_append, listSum_flatten xss]
    change listSum xs + listSum (xss.map listSum) = (listSum xs :: xss.map listSum).foldl (· + ·) 0
    simp only [List.foldl_cons]
    rw [listSum_foldl_shift (0 + listSum xs) (xss.map listSum)]
    unfold listSum
    grind

end OrderedFieldEquivalence

/-! ### 7. Concrete `Rat` Specializations (Zero-Assumption Witness Checks) -/

theorem upstreamThetaAlpha_eq_rabbitHalfHinge_rat (θ : Rat) :
    upstreamThetaAlpha θ = rabbitHalfHinge θ :=
  upstreamThetaAlpha_eq_rabbitHalfHinge θ

theorem upstreamAlphaPoly_hasDerivAt_rat (θ : Rat) :
    HasDerivAt upstreamAlphaPoly ((15 / 4 : Rat) * (4 * θ ^ 2 - 1) ^ 2) θ :=
  upstreamAlphaPoly_hasDerivAt θ

theorem dJointNll_dGamma_eq_zero_iff_rat (n m ν γ : Rat)
    (hn : 0 ≤ n) (hm : 0 < m) (hν : 0 < ν) (hγ : 0 < γ) :
    dJointNll_dGamma n m ν γ = 0 ↔ γ = bbGammaStar n m ν :=
  dJointNll_dGamma_eq_zero_iff n m ν γ hn hm hν hγ

theorem bb_envelope_theorem_rat (n m ν : Rat) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    dJointNll_dNu n ν (bbGammaStar n m ν) = bbG1 n m ν :=
  bb_envelope_theorem n m ν hν hνm

theorem gaussianConstraintNll_hasDerivAt_rat (w θ θ0 : Rat) :
    HasDerivAt (fun t => gaussianConstraintNll w t θ0) (gaussianConstraintDeriv w θ θ0) θ :=
  gaussianConstraintNll_hasDerivAt w θ θ0

theorem extAbcd_hasDerivAt_a_rat (a b c ax bx y : Rat) (ha : a ≠ 0) (hbx : bx ≠ 0) :
    HasDerivAt (fun a' => extAbcdPredict a' b c ax bx y)
      (-2 * extAbcdPredict a b c ax bx y / a) a :=
  extAbcd_hasDerivAt_a a b c ax bx y ha hbx

theorem extAbcd_hasDerivAt_b_rat (a b c ax bx y : Rat) :
    HasDerivAt (fun b' => extAbcdPredict a b' c ax bx y)
      (2 * c * ax * b * (y / (bx * a ^ 2))) b :=
  extAbcd_hasDerivAt_b a b c ax bx y

theorem extAbcd_hasDerivAt_c_rat (a b c ax bx y : Rat) :
    HasDerivAt (fun c' => extAbcdPredict a b c' ax bx y)
      (ax * b ^ 2 * (y / (bx * a ^ 2))) c :=
  extAbcd_hasDerivAt_c a b c ax bx y

theorem extAbcd_hasDerivAt_ax_rat (a b c ax bx y : Rat) :
    HasDerivAt (fun ax' => extAbcdPredict a b c ax' bx y)
      (c * b ^ 2 * (y / (bx * a ^ 2))) ax :=
  extAbcd_hasDerivAt_ax a b c ax bx y

theorem extAbcd_hasDerivAt_bx_rat (a b c ax bx y : Rat) (ha : a ≠ 0) (hbx : bx ≠ 0) :
    HasDerivAt (fun bx' => extAbcdPredict a b c ax bx' y)
      (-(extAbcdPredict a b c ax bx y) / bx) bx :=
  extAbcd_hasDerivAt_bx a b c ax bx y ha hbx

theorem ratioMap_hasDerivAt_num_rat (num den : Rat) :
    HasDerivAt (fun num' => ratioMap num' den) (1 / den) num :=
  ratioMap_hasDerivAt_num num den

theorem ratioMap_hasDerivAt_den_rat (num den : Rat) (hden : den ≠ 0) :
    HasDerivAt (fun den' => ratioMap num den') (-num / den ^ 2) den :=
  ratioMap_hasDerivAt_den num den hden

theorem listSum_flatten_rat (xss : List (List Rat)) :
    listSum xss.flatten = listSum (xss.map listSum) :=
  listSum_flatten xss

end Formal.RabbitEquivalence
