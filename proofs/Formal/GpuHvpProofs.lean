import Std

/-!
# Formal.GpuHvpProofs — Machine-Checked Continuous Calculus & Algebraic Proofs for GPU HVP & NLL

Pure Lean 4 (`v4.36.0`, zero external dependencies, zero `sorry`, zero custom `axiom`s;
standard Lean axioms only) over ANY linearly ordered characteristic-0 field `R`
(instantiated concretely for `Rat`, and valid identically for `ℝ`).

Proves the exact continuous calculus and algebraic invariants underlying the GPU HVP &
cancellation-free profile-likelihood math in `verus/src/kernels.rs`:

1. **Exact ε–δ Calculus (`HasDerivAt`)** over any linearly ordered characteristic-0 field `R`,
   together with a quadratic-remainder derivative theorem (`hasDerivAt_of_quad_remainder`).
2. **`RabbitHalf` (`|θ| = 1/2`) Quintic Polynomial $C^2$ Hinge** (`rabbitHalfP`, `rabbitHalfDP`,
   `rabbitHalfD2P`, matching `WMass/rabbit` `fitter.py:2497` and `rv_gen_hinge_eval_d`):
   - Exact $C^2$ boundary matching at `θ = ±1/2`:
     `P(±1/2) = 1/2`, `P'(1/2) = 1`, `P'(-1/2) = -1`, `P''(±1/2) = 0`.
   - Exact origin values & curvature: `P(0) = 0`, `P'(0) = 0`, `P''(0) = 15/2`.
   - Formal ε–δ `HasDerivAt rabbitHalfP (rabbitHalfDP θ) θ` and
     `HasDerivAt rabbitHalfDP (rabbitHalfD2P θ) θ` for ALL `θ : R`.
   - Bonus: exact $C^2$ boundary & derivative theorems for `HistFactoryOne` (`|θ| = 1`).
3. **Barlow–Beeston-lite Profiled Poisson–Gamma 1st & 2nd Derivatives** (`bbG1`, `bbG2`):
   - Formal ε–δ `HasDerivAt (bbG1 n m) (bbG2 n m ν) ν` whenever `ν ≠ 0` and `ν + m ≠ 0`.
   - Exact Asimov stationary point: `bbG1 n m n = 0` for `n > 0, m > 0`.
   - Exact Asimov Fisher curvature: `bbG2 n m n = m / (n * (n + m)) > 0`, and strictly
     softened below saturated Poisson curvature `1 / n`.
4. **Cancellation-Free `x_minus_ln1p` Saturated Poisson NLL Identity & Non-Negativity**:
   - Exact algebraic equivalence `1 + u = ν / n` and
     `n * (u - log (1 + u)) = (ν - n) - n * log (ν / n)` for `n > 0, ν > 0, u = (ν - n) / n`.
   - Non-negativity `n * (u - log (1 + u)) ≥ 0` (proving mathematically why negative Asimov
     saturated NLL such as `-0.0525` is impossible), strict positivity for `ν ≠ n`, and
     exact zero at Asimov `ν = n`.
   - Exact algebraic equivalence & non-negativity of the 6th-order Horner cancellation-free
     Taylor branch `xMinusLn1pTaylor t` on `|t| ≤ 1/2`.
-/

namespace Formal.GpuHvpProofs

section OrderedFieldCalculus
set_option linter.unusedSectionVars false

variable {R : Type} [Lean.Grind.Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
  [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [Lean.Grind.IsCharP R 0]

/-! ### 1. Exact ε–δ Calculus over Any Linearly Ordered Characteristic-0 Field -/

/-- Order-theoretic bound `|x| ≤ b` (avoids requiring `DecidableLE R`). -/
def AbsLe (x b : R) : Prop := -b ≤ x ∧ x ≤ b

/-- Exact ε–δ Fréchet derivative of `f : R → R` at `x` with derivative `d`:
for every `ε > 0`, there exists `δ > 0` such that whenever `|h| ≤ δ`,
`|f(x + h) - f(x) - d * h| ≤ ε * |h|` (stated via universal upper bound `r ≥ |h|`). -/
def HasDerivAt (f : R → R) (d x : R) : Prop :=
  ∀ ε : R, 0 < ε →
    ∃ δ : R, 0 < δ ∧
      ∀ h : R, AbsLe h δ → ∀ r : R, AbsLe h r →
        AbsLe (f (x + h) - f x - d * h) (ε * r)

theorem absLe_mono {x b₁ b₂ : R} (hx : AbsLe x b₁) (hle : b₁ ≤ b₂) : AbsLe x b₂ := by
  unfold AbsLe at *
  grind

theorem absLe_add {x y a b : R} (hx : AbsLe x a) (hy : AbsLe y b) :
    AbsLe (x + y) (a + b) := by
  unfold AbsLe at *
  grind

theorem absLe_sub {x y a b : R} (hx : AbsLe x a) (hy : AbsLe y b) :
    AbsLe (x - y) (a + b) := by
  unfold AbsLe at *
  grind

theorem absLe_neg {x a : R} (hx : AbsLe x a) : AbsLe (-x) a := by
  unfold AbsLe at *
  grind

theorem absLe_nonneg {x a : R} (hx : AbsLe x a) : 0 ≤ a := by
  unfold AbsLe at *
  grind

theorem absLe_mul {x y a b : R} (hx : AbsLe x a) (hy : AbsLe y b) :
    AbsLe (x * y) (a * b) := by
  unfold AbsLe at *
  have ha : 0 ≤ a := by grind
  have hb : 0 ≤ b := by grind
  have h1 : 0 ≤ (a - x) * (b - y) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
  have h2 : 0 ≤ (a + x) * (b + y) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
  have h3 : 0 ≤ (a - x) * (b + y) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
  have h4 : 0 ≤ (a + x) * (b - y) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
  have hpos : x * y ≤ a * b := by
    have hsum : 0 ≤ (a - x) * (b - y) + (a + x) * (b + y) := by grind
    have hid : (a - x) * (b - y) + (a + x) * (b + y) = 2 * (a * b + x * y) := by grind
    have hsum2 : 0 ≤ (a - x) * (b + y) + (a + x) * (b - y) := by grind
    have hid2 : (a - x) * (b + y) + (a + x) * (b - y) = 2 * (a * b - x * y) := by grind
    grind
  have hneg : -(a * b) ≤ x * y := by
    have hsum : 0 ≤ (a - x) * (b - y) + (a + x) * (b + y) := by grind
    have hid : (a - x) * (b - y) + (a + x) * (b + y) = 2 * (a * b + x * y) := by grind
    grind
  exact ⟨hneg, hpos⟩

theorem mul_pos_of_pos {a b : R} (ha : 0 < a) (hb : 0 < b) : 0 < a * b :=
  Lean.Grind.OrderedRing.mul_pos ha hb

theorem inv_pos_of_pos {a : R} (ha : 0 < a) : 0 < a⁻¹ := by
  have hne : a ≠ 0 := by grind
  have hmul : a * a⁻¹ = 1 := by grind
  rcases Std.IsLinearOrder.le_total (0 : R) a⁻¹ with hle | hle
  · have hne_inv : a⁻¹ ≠ 0 := by
      intro hz
      rw [hz] at hmul
      grind
    grind
  · have hprod : a * a⁻¹ ≤ 0 := by
      have : 0 ≤ a * (-a⁻¹) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
      grind
    grind

theorem div_pos_of_pos {a b : R} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have hinv : 0 < b⁻¹ := inv_pos_of_pos hb
  have hmul : 0 < a * b⁻¹ := mul_pos_of_pos ha hinv
  have hdiv : a / b = a * b⁻¹ := by grind
  rw [hdiv]
  exact hmul

theorem absLe_div_of_pos {x a d : R} (hx : AbsLe x a) (hd : 0 < d) :
    AbsLe (x / d) (a / d) := by
  have hinv : 0 < d⁻¹ := inv_pos_of_pos hd
  have h1 : AbsLe d⁻¹ d⁻¹ := ⟨by grind, by grind⟩
  have hm := absLe_mul hx h1
  have heq1 : x * d⁻¹ = x / d := by grind
  have heq2 : a * d⁻¹ = a / d := by grind
  rw [heq1, heq2] at hm
  exact hm

theorem absLe_of_exists_bound (x : R) : ∃ B : R, 0 ≤ B ∧ AbsLe x B := by
  rcases Std.IsLinearOrder.le_total (0 : R) x with h | h
  · exact ⟨x, h, ⟨by grind, by grind⟩⟩
  · exact ⟨-x, by grind, ⟨by grind, by grind⟩⟩

/-- Key quadratic-remainder derivative principle: if `|f(x + h) - f(x) - d * h| ≤ M * |h|²`
for all `|h| ≤ δ₀` with `M ≥ 0, δ₀ > 0`, then `HasDerivAt f d x`. -/
theorem hasDerivAt_of_quad_remainder {f : R → R} {d x M δ₀ : R}
    (hM : 0 ≤ M) (hδ₀ : 0 < δ₀)
    (hrem : ∀ h : R, AbsLe h δ₀ → ∀ r : R, AbsLe h r →
      AbsLe (f (x + h) - f x - d * h) (M * (r * r))) :
    HasDerivAt f d x := by
  intro ε hε
  have hM1 : (0 : R) < M + 1 := by grind
  let δ₁ : R := ε / (M + 1)
  have hδ₁ : 0 < δ₁ := div_pos_of_pos hε hM1
  rcases Std.IsLinearOrder.le_total δ₀ δ₁ with hmin | hmin
  · refine ⟨δ₀, hδ₀, ?_⟩
    intro h hhδ r hhr
    have hh0 : AbsLe h δ₀ := hhδ
    -- Choose `t = |h|` via linear order
    rcases Std.IsLinearOrder.le_total (0 : R) h with hpos | hneg
    · have hht : AbsLe h h := ⟨by grind, by grind⟩
      have hq := hrem h hh0 h hht
      have htr : h ≤ r := by unfold AbsLe at hhr; grind
      have htδ₁ : h ≤ δ₁ := by unfold AbsLe at hhδ; grind
      have hM_le : M * h ≤ ε := by
        have hmul1 : M * h ≤ (M + 1) * h := by
          have : 0 ≤ 1 * h := by grind
          grind
        have hmul2 : (M + 1) * h ≤ (M + 1) * δ₁ := by
          have : 0 ≤ (M + 1) * (δ₁ - h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have hsimp : (M + 1) * δ₁ = ε := by
          dsimp [δ₁]
          have hne : M + 1 ≠ 0 := by grind
          grind
        grind
      have hbound : M * (h * h) ≤ ε * r := by
        have h1 : M * (h * h) = (M * h) * h := by grind
        have h2 : (M * h) * h ≤ ε * h := by
          have : 0 ≤ (ε - M * h) * h := Lean.Grind.OrderedRing.mul_nonneg (by grind) hpos
          grind
        have h3 : ε * h ≤ ε * r := by
          have : 0 ≤ ε * (r - h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        grind
      exact absLe_mono hq hbound
    · have hht : AbsLe h (-h) := ⟨by grind, by grind⟩
      have hq := hrem h hh0 (-h) hht
      have htr : -h ≤ r := by unfold AbsLe at hhr; grind
      have htδ₁ : -h ≤ δ₁ := by unfold AbsLe at hhδ; grind
      have hM_le : M * (-h) ≤ ε := by
        have hmul1 : M * (-h) ≤ (M + 1) * (-h) := by grind
        have hmul2 : (M + 1) * (-h) ≤ (M + 1) * δ₁ := by
          have : 0 ≤ (M + 1) * (δ₁ - (-h)) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have hsimp : (M + 1) * δ₁ = ε := by
          dsimp [δ₁]
          have hne : M + 1 ≠ 0 := by grind
          grind
        grind
      have hbound : M * ((-h) * (-h)) ≤ ε * r := by
        have h1 : M * ((-h) * (-h)) = (M * (-h)) * (-h) := by grind
        have h2 : (M * (-h)) * (-h) ≤ ε * (-h) := by
          have : 0 ≤ (ε - M * (-h)) * (-h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have h3 : ε * (-h) ≤ ε * r := by
          have : 0 ≤ ε * (r - (-h)) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        grind
      exact absLe_mono hq hbound
  · refine ⟨δ₁, hδ₁, ?_⟩
    intro h hhδ r hhr
    have hh0 : AbsLe h δ₀ := absLe_mono hhδ hmin
    rcases Std.IsLinearOrder.le_total (0 : R) h with hpos | hneg
    · have hht : AbsLe h h := ⟨by grind, by grind⟩
      have hq := hrem h hh0 h hht
      have htr : h ≤ r := by unfold AbsLe at hhr; grind
      have htδ₁ : h ≤ δ₁ := by unfold AbsLe at hhδ; grind
      have hM_le : M * h ≤ ε := by
        have hmul1 : M * h ≤ (M + 1) * h := by grind
        have hmul2 : (M + 1) * h ≤ (M + 1) * δ₁ := by
          have : 0 ≤ (M + 1) * (δ₁ - h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have hsimp : (M + 1) * δ₁ = ε := by
          dsimp [δ₁]
          have hne : M + 1 ≠ 0 := by grind
          grind
        grind
      have hbound : M * (h * h) ≤ ε * r := by
        have h1 : M * (h * h) = (M * h) * h := by grind
        have h2 : (M * h) * h ≤ ε * h := by
          have : 0 ≤ (ε - M * h) * h := Lean.Grind.OrderedRing.mul_nonneg (by grind) hpos
          grind
        have h3 : ε * h ≤ ε * r := by
          have : 0 ≤ ε * (r - h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        grind
      exact absLe_mono hq hbound
    · have hht : AbsLe h (-h) := ⟨by grind, by grind⟩
      have hq := hrem h hh0 (-h) hht
      have htr : -h ≤ r := by unfold AbsLe at hhr; grind
      have htδ₁ : -h ≤ δ₁ := by unfold AbsLe at hhδ; grind
      have hM_le : M * (-h) ≤ ε := by
        have hmul1 : M * (-h) ≤ (M + 1) * (-h) := by grind
        have hmul2 : (M + 1) * (-h) ≤ (M + 1) * δ₁ := by
          have : 0 ≤ (M + 1) * (δ₁ - (-h)) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have hsimp : (M + 1) * δ₁ = ε := by
          dsimp [δ₁]
          have hne : M + 1 ≠ 0 := by grind
          grind
        grind
      have hbound : M * ((-h) * (-h)) ≤ ε * r := by
        have h1 : M * ((-h) * (-h)) = (M * (-h)) * (-h) := by grind
        have h2 : (M * (-h)) * (-h) ≤ ε * (-h) := by
          have : 0 ≤ (ε - M * (-h)) * (-h) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        have h3 : ε * (-h) ≤ ε * r := by
          have : 0 ≤ ε * (r - (-h)) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
          grind
        grind
      exact absLe_mono hq hbound

/-! ### 2. `RabbitHalf` (`|θ| = 1/2`) Quintic Polynomial $C^2$ Hinge -/

/-- Exact `WMass/rabbit` (`fitter.py:2497`) `|θ| = 1/2` quintic $C^2$ hinge polynomial
`p(θ) = θ * (1/8) * (2θ) * ((2θ)² * (3(2θ)² - 10) + 15)`. -/
def rabbitHalfP (θ : R) : R :=
  θ * (1 / 8 : R) * (2 * θ) * ((2 * θ) ^ 2 * (3 * (2 * θ) ^ 2 - 10) + 15)

/-- Exact 1st derivative of `rabbitHalfP`, written in the exact factored form emitted by
`rabbit_half_mthetaalpha` in `verus/src/kernels.rs`. -/
def rabbitHalfDP (θ : R) : R :=
  let u := 2 * θ
  let u2 := u * u
  let alpha := (1 / 8 : R) * u * (u2 * (3 * u2 - 10) + 15)
  let om := 1 - u2
  let da := (15 / 4 : R) * om * om
  alpha + θ * da

/-- Exact 2nd derivative of `rabbitHalfP`, matching `rv_gen_hinge_eval_d`. -/
def rabbitHalfD2P (θ : R) : R :=
  let u := 2 * θ
  let u2 := u * u
  let om := 1 - u2
  let da := (15 / 4 : R) * om * om
  let d2a := -30 * u * om
  2 * da + θ * d2a

theorem rabbitHalfP_expanded (θ : R) :
    rabbitHalfP θ = (15 / 4 : R) * θ ^ 2 - 10 * θ ^ 4 + 12 * θ ^ 6 := by
  unfold rabbitHalfP
  grind

theorem rabbitHalfDP_expanded (θ : R) :
    rabbitHalfDP θ = (15 / 2 : R) * θ - 40 * θ ^ 3 + 72 * θ ^ 5 := by
  unfold rabbitHalfDP
  grind

theorem rabbitHalfD2P_expanded (θ : R) :
    rabbitHalfD2P θ = (15 / 2 : R) - 120 * θ ^ 2 + 360 * θ ^ 4 := by
  unfold rabbitHalfD2P
  grind

-- Exact C^2 boundary matching at θ = +1/2 and θ = -1/2

theorem rabbitHalfP_half : rabbitHalfP (1 / 2 : R) = 1 / 2 := by
  unfold rabbitHalfP; grind

theorem rabbitHalfP_neg_half : rabbitHalfP (-(1 / 2 : R)) = 1 / 2 := by
  unfold rabbitHalfP; grind

theorem rabbitHalfDP_half : rabbitHalfDP (1 / 2 : R) = 1 := by
  unfold rabbitHalfDP; grind

theorem rabbitHalfDP_neg_half : rabbitHalfDP (-(1 / 2 : R)) = -1 := by
  unfold rabbitHalfDP; grind

theorem rabbitHalfD2P_half : rabbitHalfD2P (1 / 2 : R) = 0 := by
  unfold rabbitHalfD2P; grind

theorem rabbitHalfD2P_neg_half : rabbitHalfD2P (-(1 / 2 : R)) = 0 := by
  unfold rabbitHalfD2P; grind

-- Exact origin values & curvature

theorem rabbitHalfP_zero : rabbitHalfP (0 : R) = 0 := by
  unfold rabbitHalfP; grind

theorem rabbitHalfDP_zero : rabbitHalfDP (0 : R) = 0 := by
  unfold rabbitHalfDP; grind

theorem rabbitHalfD2P_zero : rabbitHalfD2P (0 : R) = 15 / 2 := by
  unfold rabbitHalfD2P; grind

-- Parity symmetries

theorem rabbitHalfP_even (θ : R) : rabbitHalfP (-θ) = rabbitHalfP θ := by
  unfold rabbitHalfP; grind

theorem rabbitHalfDP_odd (θ : R) : rabbitHalfDP (-θ) = -rabbitHalfDP θ := by
  unfold rabbitHalfDP; grind

theorem rabbitHalfD2P_even (θ : R) : rabbitHalfD2P (-θ) = rabbitHalfD2P θ := by
  unfold rabbitHalfD2P; grind

/-- Exact Taylor quadratic-remainder factorization for `rabbitHalfP`. -/
theorem rabbitHalfP_remainder_eq (θ h : R) :
    rabbitHalfP (θ + h) - rabbitHalfP θ - rabbitHalfDP θ * h =
      (h * h) * (
        (15 / 4 : R)
        - 10 * (6 * θ ^ 2 + 4 * θ * h + h ^ 2)
        + 12 * (15 * θ ^ 4 + 20 * θ ^ 3 * h + 15 * θ ^ 2 * h ^ 2 + 6 * θ * h ^ 3 + h ^ 4)
      ) := by
  rw [rabbitHalfP_expanded, rabbitHalfP_expanded, rabbitHalfDP_expanded]
  grind

/-- Exact Taylor quadratic-remainder factorization for `rabbitHalfDP`. -/
theorem rabbitHalfDP_remainder_eq (θ h : R) :
    rabbitHalfDP (θ + h) - rabbitHalfDP θ - rabbitHalfD2P θ * h =
      (h * h) * (
        -40 * (3 * θ + h)
        + 72 * (10 * θ ^ 3 + 10 * θ ^ 2 * h + 5 * θ * h ^ 2 + h ^ 3)
      ) := by
  rw [rabbitHalfDP_expanded, rabbitHalfDP_expanded, rabbitHalfD2P_expanded]
  grind

/-- Helper: power bound `|x| ≤ B` implies `|x^k| ≤ B^k` for `k = 2, 3, 4`. -/
private theorem absLe_sq {x B : R} (hx : AbsLe x B) : AbsLe (x ^ 2) (B ^ 2) := by
  have h := absLe_mul hx hx
  have h1 : x * x = x ^ 2 := by grind
  have h2 : B * B = B ^ 2 := by grind
  rw [h1, h2] at h; exact h

private theorem absLe_cube {x B : R} (hx : AbsLe x B) : AbsLe (x ^ 3) (B ^ 3) := by
  have h := absLe_mul (absLe_sq hx) hx
  have h1 : x ^ 2 * x = x ^ 3 := by grind
  have h2 : B ^ 2 * B = B ^ 3 := by grind
  rw [h1, h2] at h; exact h

private theorem absLe_pow4 {x B : R} (hx : AbsLe x B) : AbsLe (x ^ 4) (B ^ 4) := by
  have h := absLe_mul (absLe_sq hx) (absLe_sq hx)
  have h1 : x ^ 2 * x ^ 2 = x ^ 4 := by grind
  have h2 : B ^ 2 * B ^ 2 = B ^ 4 := by grind
  rw [h1, h2] at h; exact h

private theorem absLe_const_nonneg {c : R} (hc : 0 ≤ c) : AbsLe c c :=
  ⟨by grind, by grind⟩

private theorem absLe_const_mul {c x B : R} (hc : 0 ≤ c) (hx : AbsLe x B) :
    AbsLe (c * x) (c * B) :=
  absLe_mul (absLe_const_nonneg hc) hx

private theorem absLe_neg_const_mul {c x B : R} (hc : 0 ≤ c) (hx : AbsLe x B) :
    AbsLe ((-c) * x) (c * B) := by
  have h := absLe_neg (absLe_const_mul hc hx)
  have heq : -(c * x) = (-c) * x := by grind
  rw [heq] at h; exact h

/-- Formal ε–δ theorem: `HasDerivAt rabbitHalfP (rabbitHalfDP θ) θ` for ALL `θ : R`. -/
theorem rabbitHalfP_hasDerivAt (θ : R) :
    HasDerivAt rabbitHalfP (rabbitHalfDP θ) θ := by
  obtain ⟨B, hB0, hθB⟩ := absLe_of_exists_bound θ
  let M : R :=
    (15 / 4 : R)
    + 10 * (6 * B ^ 2 + 4 * B + 1)
    + 12 * (15 * B ^ 4 + 20 * B ^ 3 + 15 * B ^ 2 + 6 * B + 1)
  have hB2 : 0 ≤ B ^ 2 := by
    have : 0 ≤ B * B := Lean.Grind.OrderedRing.mul_nonneg hB0 hB0
    grind
  have hB3 : 0 ≤ B ^ 3 := by
    have : 0 ≤ B ^ 2 * B := Lean.Grind.OrderedRing.mul_nonneg hB2 hB0
    grind
  have hB4 : 0 ≤ B ^ 4 := by
    have : 0 ≤ B ^ 2 * B ^ 2 := Lean.Grind.OrderedRing.mul_nonneg hB2 hB2
    grind
  have hM0 : 0 ≤ M := by dsimp [M]; grind
  apply hasDerivAt_of_quad_remainder (M := M) (δ₀ := 1) hM0 (by grind)
  intro h hh1 r hhr
  rw [rabbitHalfP_remainder_eq]
  have hh2 := absLe_sq hh1
  have hh3 := absLe_cube hh1
  have hh4 := absLe_pow4 hh1
  have hθ2 := absLe_sq hθB
  have hθ3 := absLe_cube hθB
  have hθ4 := absLe_pow4 hθB
  have h1 : AbsLe (15 / 4 : R) (15 / 4 : R) := absLe_const_nonneg (by grind)
  have ht1 : AbsLe (6 * θ ^ 2 + 4 * θ * h + h ^ 2) (6 * B ^ 2 + 4 * B + 1) := by
    have a := absLe_const_mul (c := 6) (by grind) hθ2
    have b := absLe_mul (absLe_const_mul (c := 4) (by grind) hθB) hh1
    have b' : AbsLe (4 * θ * h) (4 * B) := by
      have : (4 * B) * 1 = 4 * B := by grind
      rw [this] at b; exact b
    have c : AbsLe (h ^ 2) 1 := by
      have : (1 : R) ^ 2 = 1 := by grind
      rw [this] at hh2; exact hh2
    exact absLe_add (absLe_add a b') c
  have h2 : AbsLe (-(10 * (6 * θ ^ 2 + 4 * θ * h + h ^ 2))) (10 * (6 * B ^ 2 + 4 * B + 1)) :=
    absLe_neg (absLe_const_mul (c := 10) (by grind) ht1)
  have ht2 : AbsLe (15 * θ ^ 4 + 20 * θ ^ 3 * h + 15 * θ ^ 2 * h ^ 2 + 6 * θ * h ^ 3 + h ^ 4)
      (15 * B ^ 4 + 20 * B ^ 3 + 15 * B ^ 2 + 6 * B + 1) := by
    have p1 := absLe_const_mul (c := 15) (by grind) hθ4
    have p2 : AbsLe (20 * θ ^ 3 * h) (20 * B ^ 3) := by
      have tmp := absLe_mul (absLe_const_mul (c := 20) (by grind) hθ3) hh1
      have : (20 * B ^ 3) * 1 = 20 * B ^ 3 := by grind
      rw [this] at tmp; exact tmp
    have p3 : AbsLe (15 * θ ^ 2 * h ^ 2) (15 * B ^ 2) := by
      have tmp := absLe_mul (absLe_const_mul (c := 15) (by grind) hθ2) hh2
      have : (15 * B ^ 2) * (1 : R) ^ 2 = 15 * B ^ 2 := by grind
      rw [this] at tmp; exact tmp
    have p4 : AbsLe (6 * θ * h ^ 3) (6 * B) := by
      have tmp := absLe_mul (absLe_const_mul (c := 6) (by grind) hθB) hh3
      have : (6 * B) * (1 : R) ^ 3 = 6 * B := by grind
      rw [this] at tmp; exact tmp
    have p5 : AbsLe (h ^ 4) 1 := by
      have : (1 : R) ^ 4 = 1 := by grind
      rw [this] at hh4; exact hh4
    exact absLe_add (absLe_add (absLe_add (absLe_add p1 p2) p3) p4) p5
  have h3 := absLe_const_mul (c := 12) (by grind) ht2
  have hQ : AbsLe
      ((15 / 4 : R)
        - 10 * (6 * θ ^ 2 + 4 * θ * h + h ^ 2)
        + 12 * (15 * θ ^ 4 + 20 * θ ^ 3 * h + 15 * θ ^ 2 * h ^ 2 + 6 * θ * h ^ 3 + h ^ 4)) M := by
    have hsum := absLe_add (absLe_add h1 h2) h3
    have heq : (15 / 4 : R) + -(10 * (6 * θ ^ 2 + 4 * θ * h + h ^ 2))
        + 12 * (15 * θ ^ 4 + 20 * θ ^ 3 * h + 15 * θ ^ 2 * h ^ 2 + 6 * θ * h ^ 3 + h ^ 4)
      = (15 / 4 : R) - 10 * (6 * θ ^ 2 + 4 * θ * h + h ^ 2)
        + 12 * (15 * θ ^ 4 + 20 * θ ^ 3 * h + 15 * θ ^ 2 * h ^ 2 + 6 * θ * h ^ 3 + h ^ 4) := by grind
    rw [heq] at hsum
    exact hsum
  have hprod := absLe_mul (absLe_mul hhr hhr) hQ
  have heqM : (r * r) * M = M * (r * r) := by grind
  rw [heqM] at hprod
  exact hprod

/-- Formal ε–δ theorem: `HasDerivAt rabbitHalfDP (rabbitHalfD2P θ) θ` for ALL `θ : R`. -/
theorem rabbitHalfDP_hasDerivAt (θ : R) :
    HasDerivAt rabbitHalfDP (rabbitHalfD2P θ) θ := by
  obtain ⟨B, hB0, hθB⟩ := absLe_of_exists_bound θ
  let M : R := 40 * (3 * B + 1) + 72 * (10 * B ^ 3 + 10 * B ^ 2 + 5 * B + 1)
  have hB2 : 0 ≤ B ^ 2 := by
    have : 0 ≤ B * B := Lean.Grind.OrderedRing.mul_nonneg hB0 hB0
    grind
  have hB3 : 0 ≤ B ^ 3 := by
    have : 0 ≤ B ^ 2 * B := Lean.Grind.OrderedRing.mul_nonneg hB2 hB0
    grind
  have hM0 : 0 ≤ M := by dsimp [M]; grind
  apply hasDerivAt_of_quad_remainder (M := M) (δ₀ := 1) hM0 (by grind)
  intro h hh1 r hhr
  rw [rabbitHalfDP_remainder_eq]
  have hh2 := absLe_sq hh1
  have hh3 := absLe_cube hh1
  have hθ2 := absLe_sq hθB
  have hθ3 := absLe_cube hθB
  have ht1 : AbsLe (3 * θ + h) (3 * B + 1) :=
    absLe_add (absLe_const_mul (c := 3) (by grind) hθB) hh1
  have h1 : AbsLe (-40 * (3 * θ + h)) (40 * (3 * B + 1)) :=
    absLe_neg_const_mul (c := 40) (by grind) ht1
  have ht2 : AbsLe (10 * θ ^ 3 + 10 * θ ^ 2 * h + 5 * θ * h ^ 2 + h ^ 3)
      (10 * B ^ 3 + 10 * B ^ 2 + 5 * B + 1) := by
    have p1 := absLe_const_mul (c := 10) (by grind) hθ3
    have p2 : AbsLe (10 * θ ^ 2 * h) (10 * B ^ 2) := by
      have tmp := absLe_mul (absLe_const_mul (c := 10) (by grind) hθ2) hh1
      have : (10 * B ^ 2) * 1 = 10 * B ^ 2 := by grind
      rw [this] at tmp; exact tmp
    have p3 : AbsLe (5 * θ * h ^ 2) (5 * B) := by
      have tmp := absLe_mul (absLe_const_mul (c := 5) (by grind) hθB) hh2
      have : (5 * B) * (1 : R) ^ 2 = 5 * B := by grind
      rw [this] at tmp; exact tmp
    have p4 : AbsLe (h ^ 3) 1 := by
      have : (1 : R) ^ 3 = 1 := by grind
      rw [this] at hh3; exact hh3
    exact absLe_add (absLe_add (absLe_add p1 p2) p3) p4
  have h2 := absLe_const_mul (c := 72) (by grind) ht2
  have hQ := absLe_add h1 h2
  have hprod := absLe_mul (absLe_mul hhr hhr) hQ
  have heqM : (r * r) * M = M * (r * r) := by grind
  rw [heqM] at hprod
  exact hprod

/-! ### 2b. Classic `HistFactoryOne` (`|θ| = 1`) Quintic $C^2$ Hinge (Bonus Parity) -/

def histFactoryP (θ : R) : R :=
  (1 / 8 : R) * θ ^ 2 * (15 - 10 * θ ^ 2 + 3 * θ ^ 4)

def histFactoryDP (θ : R) : R :=
  (1 / 4 : R) * θ * (15 - 20 * θ ^ 2 + 9 * θ ^ 4)

def histFactoryD2P (θ : R) : R :=
  (1 / 4 : R) * (15 - 60 * θ ^ 2 + 45 * θ ^ 4)

theorem histFactoryP_one : histFactoryP (1 : R) = 1 := by unfold histFactoryP; grind
theorem histFactoryP_neg_one : histFactoryP (-1 : R) = 1 := by unfold histFactoryP; grind
theorem histFactoryDP_one : histFactoryDP (1 : R) = 1 := by unfold histFactoryDP; grind
theorem histFactoryDP_neg_one : histFactoryDP (-1 : R) = -1 := by unfold histFactoryDP; grind
theorem histFactoryD2P_one : histFactoryD2P (1 : R) = 0 := by unfold histFactoryD2P; grind
theorem histFactoryD2P_neg_one : histFactoryD2P (-1 : R) = 0 := by unfold histFactoryD2P; grind
theorem histFactoryP_zero : histFactoryP (0 : R) = 0 := by unfold histFactoryP; grind
theorem histFactoryDP_zero : histFactoryDP (0 : R) = 0 := by unfold histFactoryDP; grind
theorem histFactoryD2P_zero : histFactoryD2P (0 : R) = 15 / 4 := by unfold histFactoryD2P; grind

/-! ### 3. Barlow–Beeston-lite Profiled Poisson–Gamma 1st & 2nd Derivatives -/

/-- Exact 1st derivative `∂L_BB / ∂ν` of the Barlow–Beeston-lite profiled Poisson–Gamma NLL. -/
def bbG1 (n m ν : R) : R :=
  m * (ν - n) / (ν * (ν + m))

/-- Exact 2nd derivative `∂²L_BB / ∂ν²` of the Barlow–Beeston-lite profiled Poisson–Gamma NLL. -/
def bbG2 (n m ν : R) : R :=
  m * (n * (2 * ν + m) - ν ^ 2) / (ν ^ 2 * (ν + m) ^ 2)

/-- Partial-fraction identity linking `bbG1` to the difference of Poisson and Gamma scores. -/
theorem bbG1_partial_fractions (n m ν : R) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    bbG1 n m ν = (n + m) / (ν + m) - n / ν := by
  unfold bbG1
  grind

/-- Exact Asimov stationary point: at `ν = n`, the Barlow–Beeston-lite gradient is identically 0. -/
theorem bbG1_asimov_stationary (n m : R) (_hn : 0 < n) (_hm : 0 < m) :
    bbG1 n m n = 0 := by
  unfold bbG1
  grind

/-- Exact Asimov Fisher curvature formula: `bbG2 n m n = m / (n * (n + m))`. -/
theorem bbG2_asimov_fisher (n m : R) (hn : 0 < n) (hm : 0 < m) :
    bbG2 n m n = m / (n * (n + m)) := by
  unfold bbG2
  have hn0 : n ≠ 0 := by grind
  have hnm0 : n + m ≠ 0 := by grind
  grind

/-- Strict local convexity at the Asimov point: `bbG2 n m n > 0` for `n > 0, m > 0`. -/
theorem bbG2_asimov_pos (n m : R) (hn : 0 < n) (hm : 0 < m) :
    0 < bbG2 n m n := by
  rw [bbG2_asimov_fisher n m hn hm]
  have hnm : 0 < n + m := by grind
  have hden : 0 < n * (n + m) := mul_pos_of_pos hn hnm
  exact div_pos_of_pos hm hden

/-- MC statistical uncertainty strictly softens the Asimov Fisher information below the
saturated Poisson limit `1 / n`. -/
theorem bbG2_asimov_lt_poisson (n m : R) (hn : 0 < n) (hm : 0 < m) :
    bbG2 n m n < 1 / n := by
  rw [bbG2_asimov_fisher n m hn hm]
  have hnm : 0 < n + m := by grind
  have hden : 0 < n * (n + m) := mul_pos_of_pos hn hnm
  have hdiff : 1 / n - m / (n * (n + m)) = 1 / (n + m) := by
    have hn0 : n ≠ 0 := by grind
    have hnm0 : n + m ≠ 0 := by grind
    grind
  have hpos : 0 < 1 / (n + m) := div_pos_of_pos (by grind) hnm
  grind

/-- Partial-fraction identity for `bbG2`: `∂/∂ν [(n + m)/(ν + m) - n/ν] = n/ν² - (n + m)/(ν + m)²`. -/
theorem bbG2_partial_fractions (n m ν : R) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    bbG2 n m ν = n / ν ^ 2 - (n + m) / (ν + m) ^ 2 := by
  unfold bbG2
  have hν2 : ν ^ 2 ≠ 0 := by
    intro hz
    have : ν * ν = 0 := by grind
    grind
  have hνm2 : (ν + m) ^ 2 ≠ 0 := by
    intro hz
    have : (ν + m) * (ν + m) = 0 := by grind
    grind
  have hden : ν ^ 2 * (ν + m) ^ 2 ≠ 0 := by
    intro hz
    have : ν ^ 2 = 0 ∨ (ν + m) ^ 2 = 0 := by grind
    rcases this with h0 | h0 <;> contradiction
  grind

/-- Exact reciprocal quadratic-remainder identity:
`1 / (x + h) - 1 / x + h / x² = h² / (x² * (x + h))`. -/
private theorem inv_quad_remainder (x h : R) (hx : x ≠ 0) (hxh : x + h ≠ 0) :
    1 / (x + h) - 1 / x + h / x ^ 2 = (h * h) / (x ^ 2 * (x + h)) := by
  have hx2 : x ^ 2 ≠ 0 := by
    intro hz
    have hmul : x * x = 0 := by grind
    grind
  have hden : x ^ 2 * (x + h) ≠ 0 := by
    intro hz
    have : x ^ 2 = 0 ∨ x + h = 0 := by grind
    rcases this with h0 | h0 <;> contradiction
  grind

/-- Exact partial-fraction quadratic-remainder identity for `bbG1`:
`bbG1(ν + h) - bbG1(ν) - bbG2(ν) * h = h² * ((n + m) / ((ν + m)² (ν + h + m)) - n / (ν² (ν + h)))`. -/
theorem bbG1_remainder_eq (n m ν h : R)
    (hν : ν ≠ 0) (hνm : ν + m ≠ 0) (hνh : ν + h ≠ 0) (hνmh : ν + h + m ≠ 0) :
    bbG1 n m (ν + h) - bbG1 n m ν - bbG2 n m ν * h =
      (h * h) * ((n + m) / ((ν + m) ^ 2 * (ν + h + m)) - n / (ν ^ 2 * (ν + h))) := by
  rw [bbG1_partial_fractions n m (ν + h) hνh hνmh,
      bbG1_partial_fractions n m ν hν hνm,
      bbG2_partial_fractions n m ν hν hνm]
  have h1 := inv_quad_remainder ν h hν hνh
  have hνmh' : (ν + m) + h ≠ 0 := by
    have : (ν + m) + h = ν + h + m := by grind
    rw [this]; exact hνmh
  have h2 := inv_quad_remainder (ν + m) h hνm hνmh'
  have hshift : (ν + m) + h = ν + h + m := by grind
  rw [hshift] at h2
  have hlin :
      ((n + m) / (ν + h + m) - n / (ν + h))
      - ((n + m) / (ν + m) - n / ν)
      - (n / ν ^ 2 - (n + m) / (ν + m) ^ 2) * h
      = (n + m) * (1 / (ν + h + m) - 1 / (ν + m) + h / (ν + m) ^ 2)
        - n * (1 / (ν + h) - 1 / ν + h / ν ^ 2) := by
    grind
  rw [hlin, h1, h2]
  grind

/-- Helper: if `|x| = a > 0` and `|h| ≤ a / 2`, then `|x + h| ≥ a / 2` (hence `x + h ≠ 0`). -/
private theorem pos_abs_shift {x a h : R} (ha : 0 < a) (hx : x = a ∨ x = -a)
    (hh : AbsLe h (a / 2)) :
    (a / 2 ≤ x + h ∨ x + h ≤ -(a / 2)) ∧ x + h ≠ 0 := by
  unfold AbsLe at hh
  rcases hx with rfl | rfl
  · refine ⟨Or.inl (by grind), by grind⟩
  · refine ⟨Or.inr (by grind), by grind⟩

/-- Helper: if `|d| ≥ d₀ > 0` and `|y| ≤ N`, then `|y / d| ≤ N / d₀`. -/
private theorem absLe_div_of_lower {y N d d₀ : R}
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
      have hinv : 0 < (d₀ * d)⁻¹ := inv_pos_of_pos hden
      have hq : 0 ≤ N * (d - d₀) * (d₀ * d)⁻¹ :=
        Lean.Grind.OrderedRing.mul_nonneg hnum (by grind)
      have hq' : N * (d - d₀) / (d₀ * d) = N * (d - d₀) * (d₀ * d)⁻¹ := by grind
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
      have hinv : 0 < (d₀ * (-d))⁻¹ := inv_pos_of_pos hden
      have hq : 0 ≤ N * ((-d) - d₀) * (d₀ * (-d))⁻¹ :=
        Lean.Grind.OrderedRing.mul_nonneg hnum (by grind)
      have hq' : N * ((-d) - d₀) / (d₀ * (-d)) = N * ((-d) - d₀) * (d₀ * (-d))⁻¹ := by grind
      grind
    exact absLe_mono h1 hle

/-- Helper: multiplying a positive factor `p > 0` by a lower-bounded factor `|w| ≥ c > 0`
gives `|p * w| ≥ p * c`. -/
private theorem pos_mul_lower {p w c : R} (hp : 0 < p) (_hc : 0 < c) (hw : c ≤ w ∨ w ≤ -c) :
    p * c ≤ p * w ∨ p * w ≤ -(p * c) := by
  rcases hw with h1 | h1
  · left
    have : 0 ≤ p * (w - c) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
    grind
  · right
    have : 0 ≤ p * (-c - w) := Lean.Grind.OrderedRing.mul_nonneg (by grind) (by grind)
    grind

/-- Formal ε–δ theorem: `HasDerivAt (bbG1 n m) (bbG2 n m ν) ν` whenever `ν ≠ 0` and `ν + m ≠ 0`. -/
theorem bbG1_hasDerivAt (n m ν : R) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    HasDerivAt (bbG1 n m) (bbG2 n m ν) ν := by
  have ha_ex : ∃ a : R, 0 < a ∧ (ν = a ∨ ν = -a) := by
    rcases Std.IsLinearOrder.le_total (0 : R) ν with h | h
    · exact ⟨ν, by grind, Or.inl rfl⟩
    · exact ⟨-ν, by grind, Or.inr (by grind)⟩
  have hb_ex : ∃ b : R, 0 < b ∧ (ν + m = b ∨ ν + m = -b) := by
    rcases Std.IsLinearOrder.le_total (0 : R) (ν + m) with h | h
    · exact ⟨ν + m, by grind, Or.inl rfl⟩
    · exact ⟨-(ν + m), by grind, Or.inr (by grind)⟩
  obtain ⟨a, ha, hνa⟩ := ha_ex
  obtain ⟨b, hb, hνmb⟩ := hb_ex
  have ha2_pos : 0 < a / 2 := div_pos_of_pos ha (by grind)
  have hb2_pos : 0 < b / 2 := div_pos_of_pos hb (by grind)
  have hδ₀_ex : ∃ δ₀ : R, 0 < δ₀ ∧ δ₀ ≤ a / 2 ∧ δ₀ ≤ b / 2 := by
    rcases Std.IsLinearOrder.le_total (a / 2) (b / 2) with h | h
    · exact ⟨a / 2, ha2_pos, by grind, h⟩
    · exact ⟨b / 2, hb2_pos, h, by grind⟩
  obtain ⟨δ₀, hδ₀, hδa, hδb⟩ := hδ₀_ex
  obtain ⟨Cn, hCn0, hnc⟩ := absLe_of_exists_bound n
  obtain ⟨Cnm, hCnm0, hnmc⟩ := absLe_of_exists_bound (n + m)
  have hν2_pos : 0 < ν ^ 2 := by
    rcases hνa with rfl | rfl <;> (have := mul_pos_of_pos ha ha; grind)
  have hνm2_pos : 0 < (ν + m) ^ 2 := by
    rcases hνmb with h1 | h1 <;> (rw [h1]; have := mul_pos_of_pos hb hb; grind)
  let D₁ : R := (ν + m) ^ 2 * (b / 2)
  let D₂ : R := ν ^ 2 * (a / 2)
  have hD₁ : 0 < D₁ := mul_pos_of_pos hνm2_pos hb2_pos
  have hD₂ : 0 < D₂ := mul_pos_of_pos hν2_pos ha2_pos
  let M : R := Cnm / D₁ + Cn / D₂
  have hM1 : 0 ≤ Cnm / D₁ := by
    have hinv : 0 < D₁⁻¹ := inv_pos_of_pos hD₁
    have hm := Lean.Grind.OrderedRing.mul_nonneg hCnm0 (by grind : 0 ≤ D₁⁻¹)
    have : Cnm / D₁ = Cnm * D₁⁻¹ := by grind
    rw [this]; exact hm
  have hM2 : 0 ≤ Cn / D₂ := by
    have hinv : 0 < D₂⁻¹ := inv_pos_of_pos hD₂
    have hm := Lean.Grind.OrderedRing.mul_nonneg hCn0 (by grind : 0 ≤ D₂⁻¹)
    have : Cn / D₂ = Cn * D₂⁻¹ := by grind
    rw [this]; exact hm
  have hM0 : 0 ≤ M := by dsimp [M]; grind
  apply hasDerivAt_of_quad_remainder (M := M) (δ₀ := δ₀) hM0 hδ₀
  intro h hhδ r hhr
  have hha : AbsLe h (a / 2) := absLe_mono hhδ hδa
  have hhb : AbsLe h (b / 2) := absLe_mono hhδ hδb
  obtain ⟨hνh_bnd, hνh_ne⟩ := pos_abs_shift ha hνa hha
  have hνmh_shift : (ν + m) + h = ν + h + m := by grind
  obtain ⟨hνmh_bnd, hνmh_ne⟩ := pos_abs_shift hb hνmb hhb
  rw [hνmh_shift] at hνmh_bnd hνmh_ne
  rw [bbG1_remainder_eq n m ν h hν hνm hνh_ne hνmh_ne]
  have hd1 := pos_mul_lower hνm2_pos hb2_pos hνmh_bnd
  have hd2 := pos_mul_lower hν2_pos ha2_pos hνh_bnd
  have ht1 : AbsLe ((n + m) / ((ν + m) ^ 2 * (ν + h + m))) (Cnm / D₁) :=
    absLe_div_of_lower hCnm0 hD₁ hnmc hd1
  have ht2 : AbsLe (n / (ν ^ 2 * (ν + h))) (Cn / D₂) :=
    absLe_div_of_lower hCn0 hD₂ hnc hd2
  have hQ : AbsLe ((n + m) / ((ν + m) ^ 2 * (ν + h + m)) - n / (ν ^ 2 * (ν + h))) M :=
    absLe_sub ht1 ht2
  have hprod := absLe_mul (absLe_mul hhr hhr) hQ
  have heqM : (r * r) * M = M * (r * r) := by grind
  rw [heqM] at hprod
  exact hprod

/-! ### 4. Cancellation-Free `x_minus_ln1p` Saturated Poisson NLL Identity & Non-Negativity -/

/-- Characterizing laws of the natural logarithm on `(0, ∞)` in an ordered field `R`
(concavity tangent bound `log x ≤ x - 1`, strict off `x = 1`, and `log 1 = 0`).
Zero custom `axiom`s: every theorem below holds for ANY `LogSpec R` (in particular `(ℝ, Real.log)`). -/
structure LogSpec (R : Type) [Lean.Grind.Field R] [LE R] [LT R] [Std.LawfulOrderLT R]
    [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R] [Lean.Grind.IsCharP R 0] where
  log : R → R
  log_one : log 1 = 0
  log_le_sub_one : ∀ x : R, 0 < x → log x ≤ x - 1
  log_lt_sub_one : ∀ x : R, 0 < x → x ≠ 1 → log x < x - 1

/-- Cancellation-free building block `x - ln(1 + x)` matching `rv_gen_x_minus_ln1p_d`. -/
def xMinusLn1p (L : LogSpec R) (t : R) : R :=
  t - L.log (1 + t)

/-- Saturated Poisson NLL in cancellation-free form `n * (u - ln(1 + u))` with `u = (ν - n) / n`. -/
def satPoissonNLL (L : LogSpec R) (n ν : R) : R :=
  n * xMinusLn1p L ((ν - n) / n)

/-- Exact identity `1 + (ν - n) / n = ν / n` for `n > 0`. -/
theorem one_add_u_eq_nu_div_n (n ν : R) (hn : 0 < n) :
    1 + (ν - n) / n = ν / n := by
  have hn0 : n ≠ 0 := by grind
  grind

/-- Exact cancellation-free saturated Poisson NLL equivalence:
`n * (u - log(1 + u)) = (ν - n) - n * log(ν / n)` for `n > 0`, `u = (ν - n) / n`. -/
theorem satPoissonNLL_eq_classical (L : LogSpec R) (n ν : R) (hn : 0 < n) :
    n * ((ν - n) / n - L.log (1 + (ν - n) / n)) = (ν - n) - n * L.log (ν / n) := by
  rw [one_add_u_eq_nu_div_n n ν hn]
  have hn0 : n ≠ 0 := by grind
  have h1 : n * ((ν - n) / n) = ν - n := by grind
  grind

/-- Non-negativity of `x - ln(1 + x)` for all `t > -1`. -/
theorem xMinusLn1p_nonneg (L : LogSpec R) (t : R) (ht : -1 < t) :
    0 ≤ xMinusLn1p L t := by
  unfold xMinusLn1p
  have h1t : 0 < 1 + t := by grind
  have hlog := L.log_le_sub_one (1 + t) h1t
  grind

/-- Strict positivity of `x - ln(1 + x)` for `t > -1, t ≠ 0`. -/
theorem xMinusLn1p_pos (L : LogSpec R) (t : R) (ht : -1 < t) (hne : t ≠ 0) :
    0 < xMinusLn1p L t := by
  unfold xMinusLn1p
  have h1t : 0 < 1 + t := by grind
  have h1ne : 1 + t ≠ 1 := by grind
  have hlog := L.log_lt_sub_one (1 + t) h1t h1ne
  grind

/-- Exact zero of `x - ln(1 + x)` at `t = 0`. -/
theorem xMinusLn1p_zero (L : LogSpec R) :
    xMinusLn1p L 0 = 0 := by
  unfold xMinusLn1p
  have h10 : (1 : R) + 0 = 1 := by grind
  rw [h10, L.log_one]
  grind

/-- Non-negativity of saturated Poisson NLL for ALL `n > 0, ν > 0`:
proves mathematically why negative Asimov NLL values (e.g. `-0.0525` from catastrophic
FP64 cancellation in `ν - n - n * log(ν / n)`) are mathematically impossible. -/
theorem satPoissonNLL_nonneg (L : LogSpec R) (n ν : R) (hn : 0 < n) (hν : 0 < ν) :
    0 ≤ satPoissonNLL L n ν := by
  unfold satPoissonNLL
  have hu : -1 < (ν - n) / n := by
    have h1 : 1 + (ν - n) / n = ν / n := one_add_u_eq_nu_div_n n ν hn
    have hpos : 0 < ν / n := div_pos_of_pos hν hn
    grind
  have hx := xMinusLn1p_nonneg L ((ν - n) / n) hu
  exact Lean.Grind.OrderedRing.mul_nonneg (by grind) hx

/-- Strict positivity of saturated Poisson NLL whenever `ν ≠ n`. -/
theorem satPoissonNLL_pos_of_ne (L : LogSpec R) (n ν : R)
    (hn : 0 < n) (hν : 0 < ν) (hne : ν ≠ n) :
    0 < satPoissonNLL L n ν := by
  unfold satPoissonNLL
  have hu : -1 < (ν - n) / n := by
    have h1 : 1 + (ν - n) / n = ν / n := one_add_u_eq_nu_div_n n ν hn
    have hpos : 0 < ν / n := div_pos_of_pos hν hn
    grind
  have hune : (ν - n) / n ≠ 0 := by
    intro hz
    have hn0 : n ≠ 0 := by grind
    have : ν - n = 0 := by
      have : ((ν - n) / n) * n = ν - n := by grind
      rw [hz] at this; grind
    grind
  exact mul_pos_of_pos hn (xMinusLn1p_pos L ((ν - n) / n) hu hune)

/-- Exact zero of saturated Poisson NLL at the Asimov point `ν = n`. -/
theorem satPoissonNLL_asimov_zero (L : LogSpec R) (n : R) (_hn : 0 < n) :
    satPoissonNLL L n n = 0 := by
  unfold satPoissonNLL
  have h0 : (n - n) / n = 0 := by grind
  rw [h0, xMinusLn1p_zero]
  grind

/-- Exact 6th-order Horner Taylor polynomial used in `rv_gen_x_minus_ln1p_d(t)` for `|t| < 1e-4`. -/
def xMinusLn1pTaylor (t : R) : R :=
  t * t * ((1 / 2 : R) - t * ((1 / 3 : R) - t * ((1 / 4 : R) - t * ((1 / 5 : R) - t / 6))))

theorem xMinusLn1pTaylor_expanded (t : R) :
    xMinusLn1pTaylor t =
      (1 / 2 : R) * t ^ 2 - (1 / 3 : R) * t ^ 3 + (1 / 4 : R) * t ^ 4
      - (1 / 5 : R) * t ^ 5 + (1 / 6 : R) * t ^ 6 := by
  unfold xMinusLn1pTaylor
  grind

theorem xMinusLn1pTaylor_zero : xMinusLn1pTaylor (0 : R) = 0 := by
  unfold xMinusLn1pTaylor
  grind

/-- The 6th-order cancellation-free Taylor branch is unconditionally non-negative on `|t| ≤ 1/2`. -/
theorem xMinusLn1pTaylor_nonneg_small (t : R) (ht : AbsLe t (1 / 2 : R)) :
    0 ≤ xMinusLn1pTaylor t := by
  unfold AbsLe at ht
  have ht2 : 0 ≤ t * t := by
    rcases Std.IsLinearOrder.le_total (0 : R) t with h | h
    · exact Lean.Grind.OrderedRing.mul_nonneg h h
    · have := Lean.Grind.OrderedRing.mul_nonneg (by grind : 0 ≤ -t) (by grind : 0 ≤ -t)
      grind
  -- Write the inner quartic as `(1/2 - t/3) + t² * (1/4 - t/5) + t⁴ / 6`
  have hinner :
      (1 / 2 : R) - t * ((1 / 3 : R) - t * ((1 / 4 : R) - t * ((1 / 5 : R) - t / 6))) =
        ((1 / 2 : R) - t / 3) + (t * t) * ((1 / 4 : R) - t / 5) + (t * t) * (t * t) / 6 := by
    grind
  have hp1 : 0 ≤ (1 / 2 : R) - t / 3 := by grind
  have hp2 : 0 ≤ (t * t) * ((1 / 4 : R) - t / 5) :=
    Lean.Grind.OrderedRing.mul_nonneg ht2 (by grind)
  have ht4 : 0 ≤ (t * t) * (t * t) := Lean.Grind.OrderedRing.mul_nonneg ht2 ht2
  have hp3 : 0 ≤ (t * t) * (t * t) / 6 := by
    have h6 : (0 : R) < (6 : R)⁻¹ := inv_pos_of_pos (by grind)
    have hm := Lean.Grind.OrderedRing.mul_nonneg ht4 (by grind : 0 ≤ (6 : R)⁻¹)
    have : (t * t) * (t * t) / 6 = (t * t) * (t * t) * (6 : R)⁻¹ := by grind
    rw [this]; exact hm
  unfold xMinusLn1pTaylor
  rw [hinner]
  exact Lean.Grind.OrderedRing.mul_nonneg ht2 (by grind)

end OrderedFieldCalculus

/-! ### 5. Concrete `Rat` Specializations (Zero-Assumption Witness Checks) -/

theorem rabbitHalfP_hasDerivAt_rat (θ : Rat) :
    HasDerivAt rabbitHalfP (rabbitHalfDP θ) θ :=
  rabbitHalfP_hasDerivAt θ

theorem rabbitHalfDP_hasDerivAt_rat (θ : Rat) :
    HasDerivAt rabbitHalfDP (rabbitHalfD2P θ) θ :=
  rabbitHalfDP_hasDerivAt θ

theorem bbG1_hasDerivAt_rat (n m ν : Rat) (hν : ν ≠ 0) (hνm : ν + m ≠ 0) :
    HasDerivAt (bbG1 n m) (bbG2 n m ν) ν :=
  bbG1_hasDerivAt n m ν hν hνm

end Formal.GpuHvpProofs
