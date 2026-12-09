module

public import GRPO.Prelude
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.LinearMap
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
public import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-!
# Pillar 1B: The Scale-Correlation Safety Cone, Measure-Space CV Safety, and Minimal Finite Witness

This module provides a 100% machine-checked, `sorry`-free formalization of Pillar 1B of
`grpo-convergence-dynamics`:
1. Hyperbolic diagonal congruence inertia identity (`proof/14` Theorem 14.1,
   `proof/21` Theorem 21.1(iii), `proof/29` Theorem 29.6): exact equivalence between full-space
   PSD (and positive-cone copositivity) of `S = (1/2)(D_σ M + M D_σ)` and `M - D_t M D_t` with
   `|t_q| ≤ τ(κ) = (√κ - 1)/(√κ + 1)`, plus the collinear heterogeneous-scale separation witness
   (`u_1 = u_2 ≠ 0, σ = (1, 4)`);
2. Readable safety criteria (`proof/14` Corollaries 14.2–14.5): spectral condition-number
   criterion, operator-norm perturbation & Gershgorin row-sum criteria, `K = 2` exact principal
   minor iff, `K = 3` exact trilinear Sylvester iff, and simplex copositivity criterion with
   positive margin;
3. `|Q|`-independent Coefficient-of-Variation (CV) safety theorem on arbitrary probability measure
   spaces `(Q, μ)` via integral Cauchy–Schwarz (`proof/29` Theorem 29.5), and the Minimal Finite
   Witness Tightness Theorem `K_min(d) = d + 1` on the regular `(d + 1)`-simplex up to
   `κ_crit(d) = (3d + 1 + 2√(2d(d+1))) / (d - 1)` (`proof/29` Theorem 29.7).
-/

@[expose] public section

namespace GRPO.SafetyCone

open scoped BigOperators
open MeasureTheory

/-! ## Section 1: Hyperbolic Diagonal Congruence Inertia Identity -/

/-- Bounded hyperbolic scale parameter `t_q^{(c)} = (σ_q - c) / (σ_q + c) ∈ (-1, 1)`
for positive scale `s = σ_q > 0` and reference scale `c > 0` (`proof/14` §14.1, `proof/29` §29.2). -/
noncomputable def hypT (c s : ℝ) : ℝ :=
  (s - c) / (s + c)

/-- Positive diagonal congruence factor `γ_q^{(c)} = (σ_q + c) / (2 √c) > 0`. -/
noncomputable def hypGamma (c s : ℝ) : ℝ :=
  (s + c) / (2 * Real.sqrt c)

lemma hypGamma_pos {c s : ℝ} (hc : 0 < c) (hs : 0 < s) : 0 < hypGamma c s := by
  unfold hypGamma
  have hrtc : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  positivity

lemma hypT_abs_lt_one {c s : ℝ} (hc : 0 < c) (hs : 0 < s) : |hypT c s| < 1 := by
  unfold hypT
  have hden : 0 < s + c := by linarith
  rw [abs_lt]
  constructor
  · rw [lt_div_iff₀ hden]; linarith
  · rw [div_lt_iff₀ hden]; linarith

/-- Core hyperbolic arithmetic-mean factorization (`proof/29` Theorem 29.6):
`(s₁ + s₂) / 2 = γ^{(c)}(s₁) γ^{(c)}(s₂) (1 - t^{(c)}(s₁) t^{(c)}(s₂))`. -/
theorem hyperbolic_mean_factorization {c s₁ s₂ : ℝ}
    (hc : 0 < c) (hs₁ : 0 < s₁) (hs₂ : 0 < s₂) :
    (s₁ + s₂) / 2 = hypGamma c s₁ * hypGamma c s₂ * (1 - hypT c s₁ * hypT c s₂) := by
  unfold hypGamma hypT
  have hrtc_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have hrtc_ne : Real.sqrt c ≠ 0 := ne_of_gt hrtc_pos
  have hd₁ : s₁ + c ≠ 0 := ne_of_gt (by linarith)
  have hd₂ : s₂ + c ≠ 0 := ne_of_gt (by linarith)
  have hsqc : (Real.sqrt c) ^ 2 = c := Real.sq_sqrt (le_of_lt hc)
  field_simp [hrtc_ne, hd₁, hd₂]
  rw [hsqc]
  ring

/-- Tight uniform bound at the geometric-mean reference scale `c = √(σ_max σ_min)`
(`proof/14` Theorem 14.1(3)): for every `s ∈ [σ_min, σ_max]` with `0 < σ_min`,
`|t^{(c)}(s)| ≤ τ(κ) = (√κ - 1) / (√κ + 1)` where `κ = σ_max / σ_min ≥ 1`. -/
theorem hypT_abs_le_tauScale {σmin σmax s : ℝ}
    (hmin_pos : 0 < σmin) (hs_ge : σmin ≤ s) (hs_le : s ≤ σmax) :
    1 ≤ σmax / σmin ∧ |hypT (Real.sqrt (σmax * σmin)) s| ≤ tauScale (σmax / σmin) := by
  have hmax_ge : σmin ≤ σmax := le_trans hs_ge hs_le
  have hmax_pos : 0 < σmax := lt_of_lt_of_le hmin_pos hmax_ge
  have hκ_ge : 1 ≤ σmax / σmin := (one_le_div hmin_pos).mpr hmax_ge
  refine ⟨hκ_ge, ?_⟩
  let u := Real.sqrt σmin
  let v := Real.sqrt σmax
  have hu_pos : 0 < u := Real.sqrt_pos.mpr hmin_pos
  have hv_pos : 0 < v := Real.sqrt_pos.mpr hmax_pos
  have hu_sq : u ^ 2 = σmin := Real.sq_sqrt (le_of_lt hmin_pos)
  have hv_sq : v ^ 2 = σmax := Real.sq_sqrt (le_of_lt hmax_pos)
  have hc_eq : Real.sqrt (σmax * σmin) = v * u := Real.sqrt_mul (le_of_lt hmax_pos) σmin
  have hτ_eq : tauScale (σmax / σmin) = (v - u) / (v + u) := by
    unfold tauScale
    rw [Real.sqrt_div (le_of_lt hmax_pos)]
    have hu_ne : u ≠ 0 := ne_of_gt hu_pos
    have hvu_ne : v + u ≠ 0 := ne_of_gt (add_pos hv_pos hu_pos)
    have hdiv_ne : v / u + 1 ≠ 0 := by
      have : 0 < v / u + 1 := by positivity
      exact ne_of_gt this
    change (v / u - 1) / (v / u + 1) = (v - u) / (v + u)
    field_simp [hu_ne, hvu_ne, hdiv_ne]
  rw [hc_eq, hτ_eq]
  unfold hypT
  have hs_pos : 0 < s := lt_of_lt_of_le hmin_pos hs_ge
  have hden1 : 0 < s + v * u := by positivity
  have hden2 : 0 < v + u := add_pos hv_pos hu_pos
  rw [abs_le]
  constructor
  · rw [← neg_div, div_le_div_iff₀ hden2 hden1]
    have hdiff : 0 ≤ 2 * v * (s - u ^ 2) := by
      rw [hu_sq]
      exact mul_nonneg (by positivity) (sub_nonneg.mpr hs_ge)
    nlinarith
  · rw [div_le_div_iff₀ hden1 hden2]
    have hdiff : 0 ≤ 2 * u * (v ^ 2 - s) := by
      rw [hv_sq]
      exact mul_nonneg (by positivity) (sub_nonneg.mpr hs_le)
    nlinarith

/-- Symmetrization of the GRPO sign-law quadratic form for any symmetric Gram matrix `M`:
`∑_{q,r} x_q x_r σ_q M_{qr} = ∑_{q,r} x_q x_r ((σ_q + σ_r)/2) M_{qr}`. -/
theorem progress_symmetrization_identity {K : ℕ}
    (x σ : Fin K → ℝ) {M : Fin K → Fin K → ℝ} (hMsym : ∀ q r, M q r = M r q) :
    ∑ q : Fin K, ∑ r : Fin K, x q * x r * σ q * M q r =
      ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r := by
  have hswap :
      ∑ q : Fin K, ∑ r : Fin K, x q * x r * σ q * M q r =
        ∑ q : Fin K, ∑ r : Fin K, x q * x r * σ r * M q r := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hMsym r q]
    ring
  have htwice :
      2 * (∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r) =
        (∑ q : Fin K, ∑ r : Fin K, x q * x r * σ q * M q r) +
        (∑ q : Fin K, ∑ r : Fin K, x q * x r * σ r * M q r) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    ring
  linarith

/-- **Hyperbolic Diagonal Congruence Quadratic Identity** (`proof/14` Theorem 14.1,
`proof/29` Theorem 29.6):
under the positive diagonal rescaling `y_q = γ^{(c)}(σ_q) x_q`,
`∑_{q,r} x_q x_r ((σ_q + σ_r)/2) M_{qr} = ∑_{q,r} y_q y_r (1 - t_q t_r) M_{qr}`. -/
theorem hyperbolic_quadratic_congruence_identity {K : ℕ}
    {c : ℝ} (hc : 0 < c) {σ : Fin K → ℝ} (hσ : ∀ q, 0 < σ q)
    (M : Fin K → Fin K → ℝ) (x : Fin K → ℝ) :
    let y : Fin K → ℝ := fun q => hypGamma c (σ q) * x q
    ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r =
      ∑ q : Fin K, ∑ r : Fin K,
        y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r := by
  intro y
  refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun r _ => ?_
  dsimp [y]
  rw [hyperbolic_mean_factorization hc (hσ q) (hσ r)]
  ring

/-- **Full-Space PSD Inertia Equivalence** (`proof/14` Theorem 14.1(3)):
`S = (1/2)(D_σ M + M D_σ) ⪰ 0` on all `x ∈ ℝ^K` if and only if
`M - D_t M D_t ⪰ 0` on all `y ∈ ℝ^K`. -/
theorem safety_cone_psd_iff_hyperbolic {K : ℕ}
    {c : ℝ} (hc : 0 < c) {σ : Fin K → ℝ} (hσ : ∀ q, 0 < σ q)
    (M : Fin K → Fin K → ℝ) :
    (∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r) ↔
    (∀ y : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K,
        y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r) := by
  constructor
  · intro hS y
    let x : Fin K → ℝ := fun q => y q / hypGamma c (σ q)
    have hx := hS x
    rw [hyperbolic_quadratic_congruence_identity hc hσ M x] at hx
    have hyx : ∀ q : Fin K, hypGamma c (σ q) * x q = y q := fun q =>
      mul_div_cancel₀ (y q) (ne_of_gt (hypGamma_pos hc (hσ q)))
    simpa [hyx] using hx
  · intro hH x
    rw [hyperbolic_quadratic_congruence_identity hc hσ M x]
    exact hH (fun q => hypGamma c (σ q) * x q)

/-- **Positive-Cone Copositivity Equivalence** (`proof/29` Theorem 29.6(3)):
`S = (1/2)(D_σ M + M D_σ)` is copositive on the nonnegative orthant `x ≥ 0` if and only if
`M - D_t M D_t` is copositive on `y ≥ 0`. -/
theorem safety_cone_copositive_iff_hyperbolic {K : ℕ}
    {c : ℝ} (hc : 0 < c) {σ : Fin K → ℝ} (hσ : ∀ q, 0 < σ q)
    (M : Fin K → Fin K → ℝ) :
    (∀ x : Fin K → ℝ, (∀ q, 0 ≤ x q) →
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r) ↔
    (∀ y : Fin K → ℝ, (∀ q, 0 ≤ y q) →
      0 ≤ ∑ q : Fin K, ∑ r : Fin K,
        y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r) := by
  constructor
  · intro hS y hy
    let x : Fin K → ℝ := fun q => y q / hypGamma c (σ q)
    have hx_nonneg : ∀ q, 0 ≤ x q := fun q =>
      div_nonneg (hy q) (le_of_lt (hypGamma_pos hc (hσ q)))
    have hx := hS x hx_nonneg
    rw [hyperbolic_quadratic_congruence_identity hc hσ M x] at hx
    have hyx : ∀ q : Fin K, hypGamma c (σ q) * x q = y q := fun q =>
      mul_div_cancel₀ (y q) (ne_of_gt (hypGamma_pos hc (hσ q)))
    simpa [hyx] using hx
  · intro hH x hx
    rw [hyperbolic_quadratic_congruence_identity hc hσ M x]
    exact hH (fun q => hypGamma c (σ q) * x q) fun q =>
      mul_nonneg (le_of_lt (hypGamma_pos hc (hσ q))) (hx q)

/-- Equivalence between nonnegativity on the probability simplex `Δ_K` and copositivity on the
entire nonnegative orthant `ℝ^K_{≥ 0}`. -/
theorem safety_cone_simplex_iff_copositive {K : ℕ}
    (σ : Fin K → ℝ) (M : Fin K → Fin K → ℝ) :
    (∀ μ : Fin K → ℝ, IsProbVec μ →
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r) ↔
    (∀ x : Fin K → ℝ, (∀ q, 0 ≤ x q) →
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r) := by
  constructor
  · intro hΔ x hx
    by_cases hsum_zero : ∑ q : Fin K, x q = 0
    · have hx_zero : ∀ q : Fin K, x q = 0 := fun q =>
        le_antisymm
          (by
            have hle : x q ≤ ∑ r : Fin K, x r :=
              Finset.single_le_sum (fun r _ => hx r) (Finset.mem_univ q)
            linarith)
          (hx q)
      simp [hx_zero]
    · have hsum_nonneg : 0 ≤ ∑ q : Fin K, x q := Finset.sum_nonneg fun q _ => hx q
      have hsum_pos : 0 < ∑ q : Fin K, x q :=
        lt_of_le_of_ne hsum_nonneg (Ne.symm hsum_zero)
      let S := ∑ q : Fin K, x q
      let μ : Fin K → ℝ := fun q => x q / S
      have hμ : IsProbVec μ := by
        refine ⟨fun q => div_nonneg (hx q) (le_of_lt hsum_pos), ?_⟩
        dsimp [μ]
        rw [← Finset.sum_div]
        exact div_self (ne_of_gt hsum_pos)
      have hQμ := hΔ μ hμ
      have hscale :
          ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r =
            S ^ 2 * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun r _ => ?_
        dsimp [μ]
        have hS_ne : S ≠ 0 := ne_of_gt hsum_pos
        field_simp [hS_ne]
      rw [hscale]
      exact mul_nonneg (sq_nonneg S) hQμ
  · intro hcop μ hμ
    exact hcop μ hμ.1

/-- **Scale-Free Cosine-Matrix PSD Congruence** (`proof/21` Theorem 21.1(iii)):
when `M_{qr} = √(m_q) √(m_r) M̂_{qr}` with `m_q > 0`, `S^P ⪰ 0` iff
`M̂ - D_t M̂ D_t ⪰ 0` (independent of gradient magnitudes `m_q`). -/
theorem safety_cone_cosine_congruence_iff {K : ℕ}
    {c : ℝ} (hc : 0 < c) {σ m : Fin K → ℝ} (hσ : ∀ q, 0 < σ q) (hm : ∀ q, 0 < m q)
    (M Mhat : Fin K → Fin K → ℝ)
    (hcos : ∀ q r, M q r = Real.sqrt (m q) * Real.sqrt (m r) * Mhat q r) :
    (∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r) ↔
    (∀ y : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K,
        y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * Mhat q r) := by
  rw [← safety_cone_psd_iff_hyperbolic hc hσ Mhat]
  have hrtm_pos : ∀ q, 0 < Real.sqrt (m q) := fun q => Real.sqrt_pos.mpr (hm q)
  constructor
  · intro hM z
    let x : Fin K → ℝ := fun q => z q / Real.sqrt (m q)
    have hx := hM x
    have hrew :
        ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r =
          ∑ q : Fin K, ∑ r : Fin K, z q * z r * ((σ q + σ r) / 2) * Mhat q r := by
      refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun r _ => ?_
      dsimp [x]
      rw [hcos q r]
      have hq : Real.sqrt (m q) ≠ 0 := ne_of_gt (hrtm_pos q)
      have hr : Real.sqrt (m r) ≠ 0 := ne_of_gt (hrtm_pos r)
      field_simp [hq, hr]
    linarith
  · intro hMhat x
    let z : Fin K → ℝ := fun q => Real.sqrt (m q) * x q
    have hz := hMhat z
    have hrew :
        ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r =
          ∑ q : Fin K, ∑ r : Fin K, z q * z r * ((σ q + σ r) / 2) * Mhat q r := by
      refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun r _ => ?_
      dsimp [z]
      rw [hcos q r]
      ring
    linarith

/-- **Collinear Heterogeneous-Scale Separation Witness** (`proof/29` Proposition 29.4(2)(iii)):
for `u_1 = u_2 = u_0 ≠ 0` and heterogeneous scales `σ = (1, 4)`, the symmetrized quadratic form
is strictly nonnegative on the entire positive cone `x ≥ 0` (and strictly positive on `Δ_2`), yet
takes strictly negative values on `ℝ^2` (`x = (2, -1)` gives `-2 ‖u_0‖^2 < 0`). Thus full-space
`S ⪰ 0` is strictly stronger than positive-cone copositivity. -/
theorem collinear_heterogeneous_scale_counterexample
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {u₀ : E} (hu₀ : u₀ ≠ 0) :
    let u : Fin 2 → E := ![u₀, u₀]
    let σ : Fin 2 → ℝ := ![1, 4]
    let M : Fin 2 → Fin 2 → ℝ := fun q r => inner ℝ (u q) (u r)
    (∀ x : Fin 2 → ℝ, (∀ q, 0 ≤ x q) →
      0 ≤ ∑ q : Fin 2, ∑ r : Fin 2, x q * x r * ((σ q + σ r) / 2) * M q r) ∧
    (∃ x : Fin 2 → ℝ,
      ∑ q : Fin 2, ∑ r : Fin 2, x q * x r * ((σ q + σ r) / 2) * M q r < 0) := by
  intro u σ M
  have hnorm_pos : 0 < ‖u₀‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hu₀)
  have hM : ∀ q r : Fin 2, M q r = ‖u₀‖ ^ 2 := by
    intro q r
    fin_cases q <;> fin_cases r <;> simp [M, u]
  refine ⟨?_, ?_⟩
  · intro x hx
    simp_rw [hM]
    simp only [Fin.sum_univ_two, σ, Matrix.cons_val_zero, Matrix.cons_val_one]
    have hx0 : 0 ≤ x 0 := hx 0
    have hx1 : 0 ≤ x 1 := hx 1
    have hcoeff : 0 ≤ (x 0) ^ 2 + 5 * (x 0 * x 1) + 4 * (x 1) ^ 2 := by positivity
    nlinarith
  · refine ⟨![2, -1], ?_⟩
    simp_rw [hM]
    simp only [Fin.sum_univ_two, σ, Matrix.cons_val_zero, Matrix.cons_val_one]
    linarith

/-! ## Section 2: Spectral, Perturbation, `K = 2, 3` Exact, and Simplex Copositivity Criteria -/

/-- **Spectral Safety Criterion (General Form)** (`proof/14` Corollary 14.2):
if `lmin ‖z‖_2^2 ≤ z^⊤ M z ≤ lmax ‖z‖_2^2`, `σ_q ∈ [σ_min, σ_max]`, and
`lmax τ(κ)^2 ≤ lmin` (`κ = σ_max / σ_min`), then `S ⪰ 0` on all `ℝ^K`. -/
theorem spectral_safety_criterion {K : ℕ}
    {σ : Fin K → ℝ} {M : Fin K → Fin K → ℝ} {σmin σmax lmin lmax : ℝ}
    (hmin_pos : 0 < σmin)
    (hσ_bounds : ∀ q, σmin ≤ σ q ∧ σ q ≤ σmax)
    (hM_lower : ∀ z : Fin K → ℝ,
      lmin * (∑ q : Fin K, (z q) ^ 2) ≤ ∑ q : Fin K, ∑ r : Fin K, z q * z r * M q r)
    (hM_upper : ∀ z : Fin K → ℝ,
      ∑ q : Fin K, ∑ r : Fin K, z q * z r * M q r ≤ lmax * (∑ q : Fin K, (z q) ^ 2))
    (hlmax_nonneg : 0 ≤ lmax)
    (hcond : lmax * (tauScale (σmax / σmin)) ^ 2 ≤ lmin) :
    ∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r := by
  let c := Real.sqrt (σmax * σmin)
  by_cases hK : Nonempty (Fin K)
  · obtain ⟨q₀⟩ := hK
    have hmax_pos : 0 < σmax :=
      lt_of_lt_of_le hmin_pos (le_trans (hσ_bounds q₀).1 (hσ_bounds q₀).2)
    have hc_pos : 0 < c := Real.sqrt_pos.mpr (mul_pos hmax_pos hmin_pos)
    have hσ_pos : ∀ q, 0 < σ q := fun q => lt_of_lt_of_le hmin_pos (hσ_bounds q).1
    rw [safety_cone_psd_iff_hyperbolic hc_pos hσ_pos M]
    intro y
    let ty : Fin K → ℝ := fun q => hypT c (σ q) * y q
    have hsplit :
        ∑ q : Fin K, ∑ r : Fin K, y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r =
          (∑ q : Fin K, ∑ r : Fin K, y q * y r * M q r) -
          (∑ q : Fin K, ∑ r : Fin K, ty q * ty r * M q r) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun r _ => ?_
      dsimp [ty]
      ring
    rw [hsplit]
    have hlow := hM_lower y
    have hup := hM_upper ty
    have hty_norm : ∑ q : Fin K, (ty q) ^ 2 ≤
        (tauScale (σmax / σmin)) ^ 2 * ∑ q : Fin K, (y q) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun q _ => ?_
      dsimp [ty]
      rw [mul_pow]
      have htb := (hypT_abs_le_tauScale hmin_pos (hσ_bounds q).1 (hσ_bounds q).2)
      have ht_sq : (hypT c (σ q)) ^ 2 ≤ (tauScale (σmax / σmin)) ^ 2 := by
        rw [← sq_abs (hypT c (σ q)), ← sq_abs (tauScale (σmax / σmin)),
            abs_of_nonneg (tauScale_nonneg htb.1)]
        exact pow_le_pow_left₀ (abs_nonneg _) htb.2 2
      exact mul_le_mul_of_nonneg_right ht_sq (sq_nonneg (y q))
    have hup2 : ∑ q : Fin K, ∑ r : Fin K, ty q * ty r * M q r ≤
        lmax * ((tauScale (σmax / σmin)) ^ 2 * ∑ q : Fin K, (y q) ^ 2) :=
      le_trans hup (mul_le_mul_of_nonneg_left hty_norm hlmax_nonneg)
    have hynorm : 0 ≤ ∑ q : Fin K, (y q) ^ 2 := Finset.sum_nonneg fun q _ => sq_nonneg (y q)
    nlinarith
  · intro _x
    have hzero : ∑ q : Fin K, ∑ r : Fin K, _x q * _x r * ((σ q + σ r) / 2) * M q r = 0 :=
      Finset.sum_eq_zero fun q _ => False.elim (hK ⟨q⟩)
    linarith

/-- **Spectral Condition-Number Ratio Criterion** (`proof/14` Corollary 14.2):
for `M ≻ 0` (`0 < lmin`) and `κ = σ_max / σ_min > 1`,
`lmax / lmin ≤ ((√κ + 1)/(√κ - 1))^2 ⟹ S ⪰ 0`. -/
theorem spectral_condition_number_safety_criterion {K : ℕ}
    {σ : Fin K → ℝ} {M : Fin K → Fin K → ℝ} {σmin σmax lmin lmax : ℝ}
    (hmin_pos : 0 < σmin) (hκ_gt : 1 < σmax / σmin) (hlmin : 0 < lmin)
    (hσ_bounds : ∀ q, σmin ≤ σ q ∧ σ q ≤ σmax)
    (hM_lower : ∀ z : Fin K → ℝ,
      lmin * (∑ q : Fin K, (z q) ^ 2) ≤ ∑ q : Fin K, ∑ r : Fin K, z q * z r * M q r)
    (hM_upper : ∀ z : Fin K → ℝ,
      ∑ q : Fin K, ∑ r : Fin K, z q * z r * M q r ≤ lmax * (∑ q : Fin K, (z q) ^ 2))
    (hlmax_nonneg : 0 ≤ lmax)
    (hratio : lmax / lmin ≤
      ((Real.sqrt (σmax / σmin) + 1) / (Real.sqrt (σmax / σmin) - 1)) ^ 2) :
    ∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r := by
  refine spectral_safety_criterion hmin_pos hσ_bounds hM_lower hM_upper hlmax_nonneg ?_
  unfold tauScale
  have hrt_gt : 1 < Real.sqrt (σmax / σmin) := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt (by norm_num) hκ_gt
  have hnum_pos : 0 < Real.sqrt (σmax / σmin) - 1 := by linarith
  have hden_pos : 0 < Real.sqrt (σmax / σmin) + 1 := by linarith
  rw [div_le_iff₀ hlmin] at hratio
  have hmul := mul_le_mul_of_nonneg_right hratio
    (sq_nonneg ((Real.sqrt (σmax / σmin) - 1) / (Real.sqrt (σmax / σmin) + 1)))
  have hcancel :
      ((Real.sqrt (σmax / σmin) + 1) / (Real.sqrt (σmax / σmin) - 1)) ^ 2 *
        ((Real.sqrt (σmax / σmin) - 1) / (Real.sqrt (σmax / σmin) + 1)) ^ 2 = 1 := by
    field_simp [ne_of_gt hnum_pos, ne_of_gt hden_pos]
  nlinarith

/-- Exact algebraic identity `(1 - τ(κ)^2) / (1 + τ(κ)^2) = 2 √κ / (κ + 1)` for `κ ≥ 1`
(`proof/14` Corollary 14.3). -/
lemma tauScale_perturbation_ratio_eq {κ : ℝ} (hκ : 1 ≤ κ) :
    (1 - (tauScale κ) ^ 2) / (1 + (tauScale κ) ^ 2) = 2 * Real.sqrt κ / (κ + 1) := by
  unfold tauScale
  have hκ_nonneg : 0 ≤ κ := le_trans (by norm_num) hκ
  have hrt_sq : (Real.sqrt κ) ^ 2 = κ := Real.sq_sqrt hκ_nonneg
  have hden1 : Real.sqrt κ + 1 ≠ 0 := by
    have : 0 ≤ Real.sqrt κ := Real.sqrt_nonneg κ
    linarith
  have hden2 : κ + 1 ≠ 0 := by linarith
  have hden3 : 1 + ((Real.sqrt κ - 1) / (Real.sqrt κ + 1)) ^ 2 ≠ 0 := by positivity
  field_simp [hden1, hden2, hden3]
  nlinarith [hrt_sq]

/-- **Operator Perturbation Safety Criterion** (`proof/14` Corollary 14.3 & Note 14.3''):
if `M = D_m + E` with `m_q ≥ m_min ≥ 0`, `|z^⊤ E z| ≤ normE ‖z‖_2^2`, `σ_q ∈ [σ_min, σ_max]`,
and `normE ≤ m_min * (2 √κ / (κ + 1))` (`κ = σ_max / σ_min`), then `S ⪰ 0` on all `ℝ^K`
(without requiring `M ≻ 0`). -/
theorem perturbation_safety_criterion {K : ℕ}
    {σ m : Fin K → ℝ} {M E : Fin K → Fin K → ℝ} {σmin σmax m_min normE : ℝ}
    (hmin_pos : 0 < σmin) (hm_min : 0 ≤ m_min) (hnormE_nonneg : 0 ≤ normE)
    (hσ_bounds : ∀ q, σmin ≤ σ q ∧ σ q ≤ σmax)
    (hm_bounds : ∀ q, m_min ≤ m q)
    (hM_decomp : ∀ q r, M q r = (if q = r then m q else 0) + E q r)
    (hE_op : ∀ z : Fin K → ℝ,
      |∑ q : Fin K, ∑ r : Fin K, z q * z r * E q r| ≤ normE * ∑ q : Fin K, (z q) ^ 2)
    (hbound : normE ≤
      m_min * (2 * Real.sqrt (σmax / σmin) / ((σmax / σmin) + 1))) :
    ∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r := by
  by_cases hK : Nonempty (Fin K)
  · obtain ⟨q₀⟩ := hK
    have hmax_ge : σmin ≤ σmax := le_trans (hσ_bounds q₀).1 (hσ_bounds q₀).2
    have hmax_pos : 0 < σmax := lt_of_lt_of_le hmin_pos hmax_ge
    let κ := σmax / σmin
    have hκ : 1 ≤ κ := (one_le_div hmin_pos).mpr hmax_ge
    let c := Real.sqrt (σmax * σmin)
    have hc_pos : 0 < c := Real.sqrt_pos.mpr (mul_pos hmax_pos hmin_pos)
    have hσ_pos : ∀ q, 0 < σ q := fun q => lt_of_lt_of_le hmin_pos (hσ_bounds q).1
    rw [safety_cone_psd_iff_hyperbolic hc_pos hσ_pos M]
    intro y
    let ty : Fin K → ℝ := fun q => hypT c (σ q) * y q
    have hsplit :
        ∑ q : Fin K, ∑ r : Fin K, y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r =
          (∑ q : Fin K, (y q) ^ 2 * (1 - (hypT c (σ q)) ^ 2) * m q) +
          (∑ q : Fin K, ∑ r : Fin K, y q * y r * E q r) -
          (∑ q : Fin K, ∑ r : Fin K, ty q * ty r * E q r) := by
      have h1 :
          ∑ q : Fin K, ∑ r : Fin K, y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * M q r =
            (∑ q : Fin K, ∑ r : Fin K,
              y q * y r * (1 - hypT c (σ q) * hypT c (σ r)) * (if q = r then m q else 0)) +
            (∑ q : Fin K, ∑ r : Fin K, y q * y r * E q r) -
            (∑ q : Fin K, ∑ r : Fin K, ty q * ty r * E q r) := by
        rw [← sub_add_eq_add_sub, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun q _ => ?_
        rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [hM_decomp q r]
        dsimp [ty]
        ring
      rw [h1]
      congr 2
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [Finset.sum_eq_single q]
      · simp [sq]
      · intro r _ hrq
        have hne : q ≠ r := Ne.symm hrq
        simp [hne]
      · intro hq
        exact False.elim (hq (Finset.mem_univ q))
    rw [hsplit]
    have hdiag :
        m_min * (1 - (tauScale κ) ^ 2) * (∑ q : Fin K, (y q) ^ 2) ≤
          ∑ q : Fin K, (y q) ^ 2 * (1 - (hypT c (σ q)) ^ 2) * m q := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun q _ => ?_
      have htb := (hypT_abs_le_tauScale hmin_pos (hσ_bounds q).1 (hσ_bounds q).2).2
      have ht_sq : (hypT c (σ q)) ^ 2 ≤ (tauScale κ) ^ 2 := by
        rw [← sq_abs (hypT c (σ q)), ← sq_abs (tauScale κ),
            abs_of_nonneg (tauScale_nonneg hκ)]
        exact pow_le_pow_left₀ (abs_nonneg _) htb 2
      have hτ_lt : tauScale κ < 1 := tauScale_lt_one hκ
      have h1_sub : 0 ≤ 1 - (tauScale κ) ^ 2 := by
        nlinarith [tauScale_nonneg hκ]
      have hprod_le : m_min * (1 - (tauScale κ) ^ 2) ≤ (1 - (hypT c (σ q)) ^ 2) * m q := by
        nlinarith [hm_bounds q]
      have hmul := mul_le_mul_of_nonneg_right hprod_le (sq_nonneg (y q))
      linarith
    have hEy : -(normE * ∑ q : Fin K, (y q) ^ 2) ≤ ∑ q : Fin K, ∑ r : Fin K, y q * y r * E q r :=
      (abs_le.mp (hE_op y)).1
    have hEty : ∑ q : Fin K, ∑ r : Fin K, ty q * ty r * E q r ≤
        normE * ((tauScale κ) ^ 2 * ∑ q : Fin K, (y q) ^ 2) := by
      have h1 := (abs_le.mp (hE_op ty)).2
      have hty_norm : ∑ q : Fin K, (ty q) ^ 2 ≤ (tauScale κ) ^ 2 * ∑ q : Fin K, (y q) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun q _ => ?_
        dsimp [ty]
        rw [mul_pow]
        have htb := (hypT_abs_le_tauScale hmin_pos (hσ_bounds q).1 (hσ_bounds q).2).2
        have ht_sq : (hypT c (σ q)) ^ 2 ≤ (tauScale κ) ^ 2 := by
          rw [← sq_abs (hypT c (σ q)), ← sq_abs (tauScale κ),
              abs_of_nonneg (tauScale_nonneg hκ)]
          exact pow_le_pow_left₀ (abs_nonneg _) htb 2
        exact mul_le_mul_of_nonneg_right ht_sq (sq_nonneg (y q))
      exact le_trans h1 (mul_le_mul_of_nonneg_left hty_norm hnormE_nonneg)
    have hratio := tauScale_perturbation_ratio_eq hκ
    dsimp [κ] at hratio ⊢
    rw [← hratio] at hbound
    have hden_pos : 0 < 1 + (tauScale (σmax / σmin)) ^ 2 := by positivity
    have hcoeff_nonneg :
        0 ≤ m_min * (1 - (tauScale (σmax / σmin)) ^ 2) -
          normE * (1 + (tauScale (σmax / σmin)) ^ 2) := by
      have hm_div :
          m_min * ((1 - (tauScale (σmax / σmin)) ^ 2) / (1 + (tauScale (σmax / σmin)) ^ 2)) *
            (1 + (tauScale (σmax / σmin)) ^ 2) =
          m_min * (1 - (tauScale (σmax / σmin)) ^ 2) := by
        field_simp [ne_of_gt hden_pos]
      have hmul := mul_le_mul_of_nonneg_right hbound (le_of_lt hden_pos)
      linarith
    have hynorm : 0 ≤ ∑ q : Fin K, (y q) ^ 2 := Finset.sum_nonneg fun q _ => sq_nonneg (y q)
    nlinarith
  · intro _x
    have hzero : ∑ q : Fin K, ∑ r : Fin K, _x q * _x r * ((σ q + σ r) / 2) * M q r = 0 :=
      Finset.sum_eq_zero fun q _ => False.elim (hK ⟨q⟩)
    linarith

/-- **Gershgorin Row-Sum Safety Criterion** (`proof/14` Corollary 14.3):
for unit-diagonal `M = I + E` with symmetric `E` (`E_{qr} = E_{rq}`), if every row sum satisfies
`∑_r |E_{qr}| ≤ 2 √κ / (κ + 1)`, then `S ⪰ 0` on all `ℝ^K`. -/
theorem gershgorin_row_sum_safety_criterion {K : ℕ}
    {σ : Fin K → ℝ} {M E : Fin K → Fin K → ℝ} {σmin σmax : ℝ}
    (hmin_pos : 0 < σmin)
    (hσ_bounds : ∀ q, σmin ≤ σ q ∧ σ q ≤ σmax)
    (hEsym : ∀ q r, E q r = E r q)
    (hM_decomp : ∀ q r, M q r = (if q = r then 1 else 0) + E q r)
    (hrow : ∀ q, ∑ r : Fin K, |E q r| ≤
      2 * Real.sqrt (σmax / σmin) / ((σmax / σmin) + 1)) :
    ∀ x : Fin K → ℝ,
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, x q * x r * ((σ q + σ r) / 2) * M q r := by
  by_cases hK : Nonempty (Fin K)
  · obtain ⟨q₀⟩ := hK
    have hmax_pos : 0 < σmax := lt_of_lt_of_le hmin_pos
      (le_trans (hσ_bounds q₀).1 (hσ_bounds q₀).2)
    let c₀ := 2 * Real.sqrt (σmax / σmin) / ((σmax / σmin) + 1)
    have hc₀_nonneg : 0 ≤ c₀ := by
      dsimp [c₀]
      positivity
    refine perturbation_safety_criterion (m := fun _ => 1) (m_min := 1) (normE := c₀)
      hmin_pos (by norm_num) hc₀_nonneg hσ_bounds (fun _ => le_rfl) hM_decomp ?_ (by linarith)
    intro z
    calc
      |∑ q : Fin K, ∑ r : Fin K, z q * z r * E q r|
        ≤ ∑ q : Fin K, ∑ r : Fin K, |z q * z r * E q r| := by
          refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
          exact Finset.sum_le_sum fun q _ => Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ q : Fin K, ∑ r : Fin K, (((z q) ^ 2 + (z r) ^ 2) / 2) * |E q r| := by
          refine Finset.sum_le_sum fun q _ => Finset.sum_le_sum fun r _ => ?_
          rw [abs_mul, abs_mul]
          refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg (E q r))
          have hsq : 0 ≤ (|z q| - |z r|) ^ 2 := sq_nonneg _
          have h1 : |z q| ^ 2 = (z q) ^ 2 := sq_abs (z q)
          have h2 : |z r| ^ 2 = (z r) ^ 2 := sq_abs (z r)
          linarith
      _ = ∑ q : Fin K, (z q) ^ 2 * ∑ r : Fin K, |E q r| := by
          have hsplit :
              ∑ q : Fin K, ∑ r : Fin K, (((z q) ^ 2 + (z r) ^ 2) / 2) * |E q r| =
                (1 / 2 : ℝ) * (∑ q : Fin K, ∑ r : Fin K, (z q) ^ 2 * |E q r|) +
                (1 / 2 : ℝ) * (∑ q : Fin K, ∑ r : Fin K, (z r) ^ 2 * |E q r|) := by
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun q _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl fun r _ => ?_
            ring
          have hsym_sum :
              ∑ q : Fin K, ∑ r : Fin K, (z r) ^ 2 * |E q r| =
                ∑ q : Fin K, ∑ r : Fin K, (z q) ^ 2 * |E q r| := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun r _ => ?_
            rw [hEsym r q]
          rw [hsplit, hsym_sum]
          have hpull :
              ∑ q : Fin K, ∑ r : Fin K, (z q) ^ 2 * |E q r| =
                ∑ q : Fin K, (z q) ^ 2 * ∑ r : Fin K, |E q r| :=
            Finset.sum_congr rfl fun q _ => (Finset.mul_sum _ _ _).symm
          linarith
      _ ≤ c₀ * ∑ q : Fin K, (z q) ^ 2 := by
          rw [Finset.mul_sum]
          refine Finset.sum_le_sum fun q _ => ?_
          rw [mul_comm c₀ ((z q) ^ 2)]
          exact mul_le_mul_of_nonneg_left (hrow q) (sq_nonneg (z q))
  · intro _x
    have hzero : ∑ q : Fin K, ∑ r : Fin K, _x q * _x r * ((σ q + σ r) / 2) * M q r = 0 :=
      Finset.sum_eq_zero fun q _ => False.elim (hK ⟨q⟩)
    linarith

/-- **`K = 2` Principal Minor Necessary and Sufficient Criterion** (`proof/14` Corollary 14.4 & §14.7):
for `σ_1, σ_2, m_1, m_2 > 0`, the `2 × 2` symmetrized quadratic form is PSD on `ℝ^2` if and only if
`|M_{12}| ≤ (2 √(σ_1 σ_2) / (σ_1 + σ_2)) √(m_1 m_2)`. -/
theorem safety_cone_K2_principal_minor_iff
    {σ₁ σ₂ m₁ m₂ M₁₂ : ℝ}
    (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂) (hm₁ : 0 < m₁) (hm₂ : 0 < m₂) :
    (∀ x₁ x₂ : ℝ,
      0 ≤ x₁ ^ 2 * σ₁ * m₁ + x₂ ^ 2 * σ₂ * m₂ + 2 * x₁ * x₂ * ((σ₁ + σ₂) / 2) * M₁₂) ↔
    |M₁₂| ≤ (2 * Real.sqrt (σ₁ * σ₂) / (σ₁ + σ₂)) * Real.sqrt (m₁ * m₂) := by
  let A := σ₁ * m₁
  let C := σ₂ * m₂
  let B := ((σ₁ + σ₂) / 2) * M₁₂
  have hA : 0 < A := mul_pos hσ₁ hm₁
  have hC : 0 < C := mul_pos hσ₂ hm₂
  have hsum_pos : 0 < (σ₁ + σ₂) / 2 := by linarith
  have hsq_id : ∀ x₁ x₂ : ℝ,
      A * (x₁ ^ 2 * σ₁ * m₁ + x₂ ^ 2 * σ₂ * m₂ + 2 * x₁ * x₂ * ((σ₁ + σ₂) / 2) * M₁₂) =
        (A * x₁ + B * x₂) ^ 2 + (A * C - B ^ 2) * x₂ ^ 2 := by
    intro x₁ x₂
    dsimp [A, C, B]
    ring
  have hdet_iff :
      B ^ 2 ≤ A * C ↔ |M₁₂| ≤ (2 * Real.sqrt (σ₁ * σ₂) / (σ₁ + σ₂)) * Real.sqrt (m₁ * m₂) := by
    have hAC_sqrt : Real.sqrt (A * C) = Real.sqrt (σ₁ * σ₂) * Real.sqrt (m₁ * m₂) := by
      dsimp [A, C]
      rw [show (σ₁ * m₁) * (σ₂ * m₂) = (σ₁ * σ₂) * (m₁ * m₂) by ring,
          Real.sqrt_mul (le_of_lt (mul_pos hσ₁ hσ₂))]
    have hB_abs : |B| = ((σ₁ + σ₂) / 2) * |M₁₂| := by
      dsimp [B]
      rw [abs_mul, abs_of_pos hsum_pos]
    constructor
    · intro hle
      have habs : |B| ≤ Real.sqrt (A * C) := by
        rw [← Real.sqrt_sq_eq_abs]
        exact Real.sqrt_le_sqrt hle
      rw [hB_abs, hAC_sqrt] at habs
      have hdiv : |M₁₂| ≤ (Real.sqrt (σ₁ * σ₂) * Real.sqrt (m₁ * m₂)) / ((σ₁ + σ₂) / 2) :=
        (le_div_iff₀' hsum_pos).mpr habs
      have hrhs : (Real.sqrt (σ₁ * σ₂) * Real.sqrt (m₁ * m₂)) / ((σ₁ + σ₂) / 2) =
          (2 * Real.sqrt (σ₁ * σ₂) / (σ₁ + σ₂)) * Real.sqrt (m₁ * m₂) := by
        field_simp [ne_of_gt (add_pos hσ₁ hσ₂)]
      linarith
    · intro hle
      have hmul : ((σ₁ + σ₂) / 2) * |M₁₂| ≤ Real.sqrt (σ₁ * σ₂) * Real.sqrt (m₁ * m₂) := by
        have h1 := mul_le_mul_of_nonneg_left hle (le_of_lt hsum_pos)
        have h2 : ((σ₁ + σ₂) / 2) * ((2 * Real.sqrt (σ₁ * σ₂) / (σ₁ + σ₂)) * Real.sqrt (m₁ * m₂)) =
            Real.sqrt (σ₁ * σ₂) * Real.sqrt (m₁ * m₂) := by
          field_simp [ne_of_gt (add_pos hσ₁ hσ₂)]
        linarith
      rw [← hB_abs, ← hAC_sqrt] at hmul
      have hsq := pow_le_pow_left₀ (abs_nonneg B) hmul 2
      rwa [sq_abs, Real.sq_sqrt (le_of_lt (mul_pos hA hC))] at hsq
  rw [← hdet_iff]
  constructor
  · intro hpsd
    have htest := hpsd (-B) A
    have hid := hsq_id (-B) A
    have h0 : A * (-B) + B * A = 0 := by ring
    rw [h0] at hid
    have hmul : 0 ≤ A * ((-B) ^ 2 * σ₁ * m₁ + A ^ 2 * σ₂ * m₂ +
        2 * (-B) * A * ((σ₁ + σ₂) / 2) * M₁₂) := mul_nonneg (le_of_lt hA) htest
    have hA2 : 0 < A ^ 2 := sq_pos_of_pos hA
    nlinarith
  · intro hdet x₁ x₂
    have hid := hsq_id x₁ x₂
    have hrhs : 0 ≤ (A * x₁ + B * x₂) ^ 2 + (A * C - B ^ 2) * x₂ ^ 2 :=
      add_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr hdet) (sq_nonneg _))
    nlinarith

/-- **`K = 3` Exact Trilinear Sylvester Algebraic Boundary** (`proof/14` Corollary 14.4'):
for `a_1, a_2, a_3 > 0` (such as `a_q = 1 - t_q^2 ∈ (0, 1]` in `M - D_t M D_t`), the `3 × 3`
symmetric quadratic form is PSD on `ℝ^3` iff all three `2 × 2` principal minors and the explicit
trilinear determinant are nonnegative. -/
theorem safety_cone_K3_sylvester_iff
    {a₁ a₂ a₃ b₁₂ b₂₃ b₁₃ : ℝ}
    (ha₁ : 0 < a₁) (ha₂ : 0 < a₂) (ha₃ : 0 < a₃) :
    (∀ y₁ y₂ y₃ : ℝ,
      0 ≤ a₁ * y₁ ^ 2 + a₂ * y₂ ^ 2 + a₃ * y₃ ^ 2 +
        2 * b₁₂ * y₁ * y₂ + 2 * b₂₃ * y₂ * y₃ + 2 * b₁₃ * y₁ * y₃) ↔
    (b₁₂ ^ 2 ≤ a₁ * a₂ ∧ b₂₃ ^ 2 ≤ a₂ * a₃ ∧ b₁₃ ^ 2 ≤ a₁ * a₃ ∧
      0 ≤ a₁ * a₂ * a₃ + 2 * b₁₂ * b₂₃ * b₁₃ - a₁ * b₂₃ ^ 2 - a₂ * b₁₃ ^ 2 - a₃ * b₁₂ ^ 2) := by
  have _ := ha₃
  let A₂ := a₁ * a₂ - b₁₂ ^ 2
  let C₂ := a₁ * a₃ - b₁₃ ^ 2
  let B₂ := a₁ * b₂₃ - b₁₂ * b₁₃
  let det3 := a₁ * a₂ * a₃ + 2 * b₁₂ * b₂₃ * b₁₃ - a₁ * b₂₃ ^ 2 - a₂ * b₁₃ ^ 2 - a₃ * b₁₂ ^ 2
  have hschur : ∀ y₁ y₂ y₃ : ℝ,
      a₁ * (a₁ * y₁ ^ 2 + a₂ * y₂ ^ 2 + a₃ * y₃ ^ 2 +
        2 * b₁₂ * y₁ * y₂ + 2 * b₂₃ * y₂ * y₃ + 2 * b₁₃ * y₁ * y₃) =
      (a₁ * y₁ + b₁₂ * y₂ + b₁₃ * y₃) ^ 2 + (A₂ * y₂ ^ 2 + 2 * B₂ * y₂ * y₃ + C₂ * y₃ ^ 2) := by
    intro y₁ y₂ y₃
    dsimp [A₂, C₂, B₂]
    ring
  have hdet_rel : A₂ * C₂ - B₂ ^ 2 = a₁ * det3 := by
    dsimp [A₂, C₂, B₂, det3]
    ring
  constructor
  · intro hpsd
    have hm12 : b₁₂ ^ 2 ≤ a₁ * a₂ := by
      have h := hpsd (-b₁₂) a₁ 0
      nlinarith
    have hm23 : b₂₃ ^ 2 ≤ a₂ * a₃ := by
      have h := hpsd 0 (-b₂₃) a₂
      nlinarith
    have hm13 : b₁₃ ^ 2 ≤ a₁ * a₃ := by
      have h := hpsd (-b₁₃) 0 a₁
      nlinarith
    have hdet : 0 ≤ det3 := by
      by_cases hA₂_zero : A₂ = 0
      · let hy₁ : ℝ → ℝ := fun t => -(b₁₂ * t + b₁₃ * 1) / a₁
        have hval : ∀ t : ℝ, 0 ≤ 2 * B₂ * t + C₂ := by
          intro t
          have h := mul_nonneg (le_of_lt ha₁) (hpsd (hy₁ t) t 1)
          rw [hschur (hy₁ t) t 1] at h
          have hcancel : a₁ * hy₁ t + b₁₂ * t + b₁₃ * 1 = 0 := by
            dsimp [hy₁]
            field_simp [ne_of_gt ha₁]
            ring
          rw [hcancel, hA₂_zero] at h
          linarith
        have hB₂_zero : B₂ = 0 := by
          by_contra hne
          have ht := hval (-(C₂ + 1) / (2 * B₂))
          have hm : 2 * B₂ * (-(C₂ + 1) / (2 * B₂)) = -(C₂ + 1) := by
            field_simp [hne]
          linarith
        have hrel : 0 = a₁ * det3 := by
          rw [← hdet_rel, hA₂_zero, hB₂_zero]
          ring
        nlinarith
      · have hA₂_pos : 0 < A₂ := lt_of_le_of_ne (sub_nonneg.mpr hm12) (Ne.symm hA₂_zero)
        let y₂ := -B₂
        let y₃ := A₂
        let y₁ := -(b₁₂ * y₂ + b₁₃ * y₃) / a₁
        have h := mul_nonneg (le_of_lt ha₁) (hpsd y₁ y₂ y₃)
        rw [hschur y₁ y₂ y₃] at h
        have hcancel : a₁ * y₁ + b₁₂ * y₂ + b₁₃ * y₃ = 0 := by
          dsimp [y₁]
          field_simp [ne_of_gt ha₁]
          ring
        rw [hcancel] at h
        have h2 : A₂ * y₂ ^ 2 + 2 * B₂ * y₂ * y₃ + C₂ * y₃ ^ 2 = (A₂ * C₂ - B₂ ^ 2) * A₂ := by
          dsimp [y₂, y₃]
          ring
        rw [h2, hdet_rel] at h
        have hpos_prod : 0 < a₁ * A₂ := mul_pos ha₁ hA₂_pos
        nlinarith
    exact ⟨hm12, hm23, hm13, hdet⟩
  · rintro ⟨hm12, _hm23, hm13, hdet⟩ y₁ y₂ y₃
    have hA₂_nonneg : 0 ≤ A₂ := sub_nonneg.mpr hm12
    have hC₂_nonneg : 0 ≤ C₂ := sub_nonneg.mpr hm13
    have hAC : B₂ ^ 2 ≤ A₂ * C₂ := by
      have : 0 ≤ A₂ * C₂ - B₂ ^ 2 := by
        rw [hdet_rel]
        exact mul_nonneg (le_of_lt ha₁) hdet
      linarith
    have h2form : 0 ≤ A₂ * y₂ ^ 2 + 2 * B₂ * y₂ * y₃ + C₂ * y₃ ^ 2 := by
      by_cases hA₂_zero : A₂ = 0
      · have hB₂_sq : B₂ ^ 2 ≤ 0 := by simpa [hA₂_zero] using hAC
        have hB₂_zero : B₂ = 0 := sq_eq_zero_iff.mp (le_antisymm hB₂_sq (sq_nonneg B₂))
        rw [hA₂_zero, hB₂_zero]
        nlinarith [sq_nonneg y₃]
      · have hA₂_pos : 0 < A₂ := lt_of_le_of_ne hA₂_nonneg (Ne.symm hA₂_zero)
        have hsq : A₂ * (A₂ * y₂ ^ 2 + 2 * B₂ * y₂ * y₃ + C₂ * y₃ ^ 2) =
            (A₂ * y₂ + B₂ * y₃) ^ 2 + (A₂ * C₂ - B₂ ^ 2) * y₃ ^ 2 := by ring
        have hrhs : 0 ≤ (A₂ * y₂ + B₂ * y₃) ^ 2 + (A₂ * C₂ - B₂ ^ 2) * y₃ ^ 2 :=
          add_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr hAC) (sq_nonneg _))
        nlinarith
    have hid := hschur y₁ y₂ y₃
    have hrhs : 0 ≤ (a₁ * y₁ + b₁₂ * y₂ + b₁₃ * y₃) ^ 2 +
        (A₂ * y₂ ^ 2 + 2 * B₂ * y₂ * y₃ + C₂ * y₃ ^ 2) :=
      add_nonneg (sq_nonneg _) h2form
    nlinarith

/-- Finite Cauchy–Schwarz on any `Finset`: `(∑_{i ∈ s} f i)^2 ≤ s.card * ∑_{i ∈ s} (f i)^2`. -/
lemma finset_sq_sum_le_card_mul_sum_sq {α : Type*} (s : Finset α) (f : α → ℝ) :
    (∑ i ∈ s, f i) ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, (f i) ^ 2 := by
  have hnonneg : 0 ≤ ∑ i ∈ s, ∑ j ∈ s, (f i - f j) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hexp :
      ∑ i ∈ s, ∑ j ∈ s, (f i - f j) ^ 2 =
        2 * (s.card : ℝ) * (∑ i ∈ s, (f i) ^ 2) - 2 * (∑ i ∈ s, f i) ^ 2 := by
    have hinner : ∀ i ∈ s,
        ∑ j ∈ s, (f i - f j) ^ 2 =
          (s.card : ℝ) * (f i) ^ 2 - 2 * f i * (∑ j ∈ s, f j) + ∑ j ∈ s, (f j) ^ 2 := by
      intro i _
      have hterm : ∀ j : α, (f i - f j) ^ 2 = (f i) ^ 2 - 2 * f i * f j + (f j) ^ 2 :=
        fun _ => by ring
      simp_rw [hterm]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
          ← Finset.mul_sum]
    rw [Finset.sum_congr rfl hinner, Finset.sum_add_distrib, Finset.sum_sub_distrib,
        ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
    have hmid : ∑ i ∈ s, 2 * f i * (∑ j ∈ s, f j) = 2 * (∑ i ∈ s, f i) ^ 2 := by
      calc
        ∑ i ∈ s, 2 * f i * (∑ j ∈ s, f j)
          = ∑ i ∈ s, (2 * ∑ j ∈ s, f j) * f i :=
            Finset.sum_congr rfl fun _ _ => by ring
        _ = (2 * ∑ j ∈ s, f j) * ∑ i ∈ s, f i := (Finset.mul_sum _ _ _).symm
        _ = 2 * (∑ i ∈ s, f i) ^ 2 := by ring
    rw [hmid]
    ring
  linarith

/-- **Simplex Copositivity Safety Criterion with Quantitative Margin**
(`proof/14` Corollary 14.5 & §14.7(S1)):
for `K ≥ 2`, if `M_{qq} = 1`, `M_{qr} ≥ -ν` (`q ≠ r`, `ν ≥ 0`), `σ_q ∈ [σ_min, σ_max]`, and
`ν ≤ 1 / ((K - 1) κ)` (`κ = σ_max / σ_min`), then for EVERY probability vector `μ ∈ Δ_K`,
`Q(μ) ≥ σ_min / K - σ_max ν (K - 1) / K ≥ 0` (even if `S` has negative eigenvalues). -/
theorem simplex_copositivity_safety_criterion {K : ℕ} (hK : 2 ≤ K)
    {σ : Fin K → ℝ} {M : Fin K → Fin K → ℝ} {σmin σmax ν : ℝ}
    (hmin_pos : 0 < σmin) (hν_nonneg : 0 ≤ ν)
    (hσ_bounds : ∀ q, σmin ≤ σ q ∧ σ q ≤ σmax)
    (hM_diag : ∀ q, M q q = 1)
    (hM_off : ∀ q r, q ≠ r → -ν ≤ M q r)
    (hν_bound : ν ≤ 1 / (((K : ℝ) - 1) * (σmax / σmin))) :
    ∀ μ : Fin K → ℝ, IsProbVec μ →
      σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) ≤
        ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r ∧
      0 ≤ ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r := by
  intro μ ⟨hμ_nonneg, hμ_sum⟩
  have hK_pos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hK)
  have hK1_pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  have hmax_ge : σmin ≤ σmax := le_trans (hσ_bounds ⟨0, lt_of_lt_of_le (by norm_num) hK⟩).1
    (hσ_bounds ⟨0, lt_of_lt_of_le (by norm_num) hK⟩).2
  have hmax_pos : 0 < σmax := lt_of_lt_of_le hmin_pos hmax_ge
  have hterm_lb : ∀ q r : Fin K,
      (if q = r then (μ q) ^ 2 * σmin else -(μ q * μ r * σmax * ν)) ≤
        μ q * μ r * ((σ q + σ r) / 2) * M q r := by
    intro q r
    by_cases hqr : q = r
    · subst hqr
      simp only [↓reduceIte, hM_diag, mul_one]
      have h1 : σmin ≤ (σ q + σ q) / 2 := by linarith [(hσ_bounds q).1]
      have h2 : 0 ≤ (μ q) ^ 2 := sq_nonneg (μ q)
      rw [show μ q * μ q = (μ q) ^ 2 by ring]
      exact mul_le_mul_of_nonneg_left h1 h2
    · simp only [hqr, ↓reduceIte]
      have hμqr : 0 ≤ μ q * μ r := mul_nonneg (hμ_nonneg q) (hμ_nonneg r)
      have hσ_avg_pos : 0 ≤ (σ q + σ r) / 2 := by
        linarith [(hσ_bounds q).1, (hσ_bounds r).1]
      have hσ_avg_le : (σ q + σ r) / 2 ≤ σmax := by
        linarith [(hσ_bounds q).2, (hσ_bounds r).2]
      have h1 : μ q * μ r * ((σ q + σ r) / 2) * (-ν) ≤
          μ q * μ r * ((σ q + σ r) / 2) * M q r :=
        mul_le_mul_of_nonneg_left (hM_off q r hqr) (mul_nonneg hμqr hσ_avg_pos)
      have h2 : -(μ q * μ r * σmax * ν) ≤ μ q * μ r * ((σ q + σ r) / 2) * (-ν) := by
        have : μ q * μ r * ((σ q + σ r) / 2) * ν ≤ μ q * μ r * σmax * ν :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hσ_avg_le hμqr) hν_nonneg
        linarith
      exact le_trans h2 h1
  have hsum_lb :
      ∑ q : Fin K, ∑ r : Fin K,
          (if q = r then (μ q) ^ 2 * σmin else -(μ q * μ r * σmax * ν)) ≤
        ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r :=
    Finset.sum_le_sum fun q _ => Finset.sum_le_sum fun r _ => hterm_lb q r
  have hlhs_eval :
      ∑ q : Fin K, ∑ r : Fin K,
          (if q = r then (μ q) ^ 2 * σmin else -(μ q * μ r * σmax * ν)) =
        (σmin + σmax * ν) * (∑ q : Fin K, (μ q) ^ 2) - σmax * ν := by
    have hsplit : ∀ q r : Fin K,
        (if q = r then (μ q) ^ 2 * σmin else -(μ q * μ r * σmax * ν)) =
          (if q = r then (μ q) ^ 2 * (σmin + σmax * ν) else 0) - (σmax * ν) * (μ q * μ r) := by
      intro q r
      by_cases hqr : q = r
      · subst hqr; simp [sq]; ring
      · simp [hqr]; ring
    simp_rw [hsplit, Finset.sum_sub_distrib]
    have hdiag : ∑ q : Fin K, ∑ r : Fin K,
        (if q = r then (μ q) ^ 2 * (σmin + σmax * ν) else 0) =
        (σmin + σmax * ν) * ∑ q : Fin K, (μ q) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [Finset.sum_eq_single q]
      · simp [mul_comm]
      · intro r _ hrq; simp [Ne.symm hrq]
      · intro hq; exact False.elim (hq (Finset.mem_univ q))
    have hoff : ∑ q : Fin K, ∑ r : Fin K, (σmax * ν) * (μ q * μ r) = σmax * ν := by
      have h1 : ∑ q : Fin K, ∑ r : Fin K, (σmax * ν) * (μ q * μ r) =
          (σmax * ν) * ((∑ q : Fin K, μ q) * (∑ r : Fin K, μ r)) := by
        rw [Finset.sum_mul]
        simp_rw [Finset.mul_sum]
      rw [h1, hμ_sum]
      ring
    rw [hdiag, hoff]
  have hcs := finset_sq_sum_le_card_mul_sum_sq (Finset.univ : Finset (Fin K)) μ
  rw [Finset.card_univ, Fintype.card_fin, hμ_sum, one_pow] at hcs
  have hsq_ge : 1 / (K : ℝ) ≤ ∑ q : Fin K, (μ q) ^ 2 := by
    rw [div_le_iff₀ hK_pos]
    linarith
  have hmargin :
      σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) ≤
        (σmin + σmax * ν) * (∑ q : Fin K, (μ q) ^ 2) - σmax * ν := by
    have hcoeff_pos : 0 ≤ σmin + σmax * ν := by positivity
    have hmul := mul_le_mul_of_nonneg_left hsq_ge hcoeff_pos
    have hid : (σmin + σmax * ν) * (1 / (K : ℝ)) - σmax * ν =
        σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) := by
      field_simp [ne_of_gt hK_pos]
      ring
    linarith
  have hfirst : σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) ≤
      ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * ((σ q + σ r) / 2) * M q r := by
    linarith
  have hmargin_nonneg : 0 ≤ σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) := by
    have hden_pos : 0 < ((K : ℝ) - 1) * (σmax / σmin) :=
      mul_pos hK1_pos (div_pos hmax_pos hmin_pos)
    have h1 : ν * (((K : ℝ) - 1) * (σmax / σmin)) ≤ 1 :=
      (le_div_iff₀ hden_pos).mp hν_bound
    have h2 : (ν * (((K : ℝ) - 1) * (σmax / σmin))) * σmin ≤ 1 * σmin :=
      mul_le_mul_of_nonneg_right h1 (le_of_lt hmin_pos)
    have h3 : ν * (((K : ℝ) - 1) * (σmax / σmin)) * σmin = σmax * ν * ((K : ℝ) - 1) := by
      field_simp [ne_of_gt hmin_pos]
    rw [h3, one_mul] at h2
    have h4 : (σmin - σmax * ν * ((K : ℝ) - 1)) / (K : ℝ) =
        σmin / (K : ℝ) - σmax * ν * (((K : ℝ) - 1) / (K : ℝ)) := by
      field_simp [ne_of_gt hK_pos]
    rw [← h4]
    exact div_nonneg (by linarith) (le_of_lt hK_pos)
  exact ⟨hfirst, le_trans hmargin_nonneg hfirst⟩

/-! ## Section 3: `|Q|`-Independent Measure-Space CV Safety & Minimal Finite Witness Theorem -/

/-- Integral Cauchy–Schwarz inequality `(∫ f g dμ)^2 ≤ (∫ f^2 dμ)(∫ g^2 dμ)` on any measure space
for real square-integrable functions (`proof/29` Theorem 29.5). -/
theorem integral_cauchy_schwarz_sq
    {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    {f g : Q → ℝ}
    (hf2 : Integrable (fun q => (f q) ^ 2) μ)
    (hg2 : Integrable (fun q => (g q) ^ 2) μ)
    (hfg : Integrable (fun q => f q * g q) μ) :
    (∫ q, f q * g q ∂μ) ^ 2 ≤ (∫ q, (f q) ^ 2 ∂μ) * (∫ q, (g q) ^ 2 ∂μ) := by
  let A := ∫ q, (f q) ^ 2 ∂μ
  let B := ∫ q, f q * g q ∂μ
  let C := ∫ q, (g q) ^ 2 ∂μ
  have hC_nonneg : 0 ≤ C := integral_nonneg fun q => sq_nonneg (g q)
  have hquad : ∀ t : ℝ, 0 ≤ A + 2 * t * B + t ^ 2 * C := by
    intro t
    have hnonneg : 0 ≤ ∫ q, (f q + t * g q) ^ 2 ∂μ :=
      integral_nonneg fun q => sq_nonneg (f q + t * g q)
    have hexp : (fun q => (f q + t * g q) ^ 2) =
        fun q => ((f q) ^ 2 + (2 * t) * (f q * g q)) + t ^ 2 * (g q) ^ 2 := by
      funext q; ring
    have hi1 : Integrable (fun q => (2 * t) * (f q * g q)) μ := hfg.const_mul (2 * t)
    have hi2 : Integrable (fun q => t ^ 2 * (g q) ^ 2) μ := hg2.const_mul (t ^ 2)
    have hsum1 : Integrable (fun q => (f q) ^ 2 + (2 * t) * (f q * g q)) μ := hf2.add hi1
    rw [hexp, integral_add hsum1 hi2, integral_add hf2 hi1,
        integral_const_mul, integral_const_mul] at hnonneg
    dsimp [A, B, C]
    linarith
  by_cases hC_zero : C = 0
  · by_cases hB_zero : B = 0
    · simp [B, C, hB_zero, hC_zero]
    · exfalso
      have ht := hquad (-(A + 1) / (2 * B))
      rw [hC_zero, mul_zero, add_zero] at ht
      have hmul : 2 * (-(A + 1) / (2 * B)) * B = -(A + 1) := by
        field_simp [hB_zero]
      linarith
  · have hC_pos : 0 < C := lt_of_le_of_ne hC_nonneg (Ne.symm hC_zero)
    have ht := hquad (-B / C)
    have hmul := mul_nonneg ht (le_of_lt hC_pos)
    have hsimp : (A + 2 * (-B / C) * B + (-B / C) ^ 2 * C) * C = A * C - B ^ 2 := by
      field_simp [ne_of_gt hC_pos]
      ring
    linarith

/-- Square-root form of integral Cauchy–Schwarz:
`|∫ f g dμ| ≤ √(∫ f^2 dμ) * √(∫ g^2 dμ)`. -/
theorem abs_integral_mul_le_sqrt
    {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    {f g : Q → ℝ}
    (hf2 : Integrable (fun q => (f q) ^ 2) μ)
    (hg2 : Integrable (fun q => (g q) ^ 2) μ)
    (hfg : Integrable (fun q => f q * g q) μ) :
    |∫ q, f q * g q ∂μ| ≤
      Real.sqrt (∫ q, (f q) ^ 2 ∂μ) * Real.sqrt (∫ q, (g q) ^ 2 ∂μ) := by
  have hA : 0 ≤ ∫ q, (f q) ^ 2 ∂μ := integral_nonneg fun q => sq_nonneg (f q)
  rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul hA]
  exact Real.sqrt_le_sqrt (integral_cauchy_schwarz_sq μ hf2 hg2 hfg)

/-- Mean scale `𝔼_μ[σ]` on `(Q, μ)`. -/
noncomputable def meanSigma {Q : Type*} [MeasurableSpace Q] (μ : Measure Q) (σ : Q → ℝ) : ℝ :=
  ∫ q, σ q ∂μ

/-- Scale standard deviation `sd_μ(σ) = √(∫ (σ_q - 𝔼_μ[σ])^2 dμ)`. -/
noncomputable def sdSigma {Q : Type*} [MeasurableSpace Q] (μ : Measure Q) (σ : Q → ℝ) : ℝ :=
  Real.sqrt (∫ q, (σ q - meanSigma μ σ) ^ 2 ∂μ)

/-- Mean normalized gradient direction `ū = ∫ u_q dμ`. -/
noncomputable def meanDir {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [NormedSpace ℝ E] (u : Q → E) : E :=
  ∫ q, u q ∂μ

/-- Unit drift direction `ê = ū / ‖ū‖` (`0` when `ū = 0`). -/
noncomputable def unitDriftDir {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [NormedSpace ℝ E] (u : Q → E) : E :=
  (‖meanDir μ u‖)⁻¹ • meanDir μ u

/-- Longitudinal directional variance `Var_μ(⟨u_q, ê⟩) = ∫ ⟨u_q - ū, ê⟩^2 dμ`. -/
noncomputable def longitudinalVar {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] (u : Q → E) : ℝ :=
  ∫ q, (inner ℝ (u q - meanDir μ u) (unitDriftDir μ u)) ^ 2 ∂μ

/-- Local helper commuting inner product and Bochner integral (keeps `SafetyCone.lean` completely
independent of `SignLaw.lean`). -/
private lemma inner_integral_left_aux
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {f : Q → E} (hf : Integrable f μ) (y : E) :
    inner ℝ (∫ q, f q ∂μ) y = ∫ q, inner ℝ (f q) y ∂μ := by
  rw [real_inner_comm]
  have h := (innerSL ℝ y).integral_comp_comm hf
  simpa [innerSL_apply_apply, real_inner_comm] using h.symm

/-- **`|Q|`-Independent CV Safety Lower Bound** (`proof/29` Theorem 29.5(a)):
on any probability space `(Q, μ)` and complete real inner product space `E`,
`∫ σ_q ⟪u_q, ū⟫ dμ ≥ 𝔼_μ[σ] ‖ū‖^2 - sd_μ(σ) * √(Var_μ(⟪u_q, ê⟫)) * ‖ū‖`. -/
theorem cv_safety_lower_bound
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q) [IsProbabilityMeasure μ]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {σ : Q → ℝ} {u : Q → E}
    (hσ : Integrable σ μ)
    (hσ2 : Integrable (fun q => (σ q - meanSigma μ σ) ^ 2) μ)
    (hu : Integrable u μ)
    (hσu : Integrable (fun q => σ q • u q) μ)
    (hu2 : Integrable (fun q => (inner ℝ (u q - meanDir μ u) (unitDriftDir μ u)) ^ 2) μ) :
    meanSigma μ σ * ‖meanDir μ u‖ ^ 2 -
        sdSigma μ σ * Real.sqrt (longitudinalVar μ u) * ‖meanDir μ u‖ ≤
      ∫ q, σ q * inner ℝ (u q) (meanDir μ u) ∂μ := by
  let σbar := meanSigma μ σ
  let ubar := meanDir μ u
  let ehat := unitDriftDir μ u
  have h1 : Integrable (fun q => σ q • ubar) μ := hσ.smul_const ubar
  have h2 : Integrable (fun q => σbar • u q) μ := hu.smul σbar
  have h3 : Integrable (fun _ : Q => σbar • ubar) μ := integrable_const (σbar • ubar)
  have hdiff1 : Integrable (fun q => σ q • u q - σ q • ubar) μ := hσu.sub h1
  have hdiff2 : Integrable (fun q => (σ q • u q - σ q • ubar) - σbar • u q) μ := hdiff1.sub h2
  have hexp_cov : (fun q => (σ q - σbar) • (u q - ubar)) =
      fun q => ((σ q • u q - σ q • ubar) - σbar • u q) + σbar • ubar := by
    funext q
    rw [sub_smul, smul_sub, smul_sub]
    abel
  have hcov_vec_int : Integrable (fun q => (σ q - σbar) • (u q - ubar)) μ := by
    rw [hexp_cov]
    exact hdiff2.add h3
  have hcov_eq :
      ∫ q, (σ q - σbar) • (u q - ubar) ∂μ = (∫ q, σ q • u q ∂μ) - σbar • ubar := by
    rw [hexp_cov, integral_add hdiff2 h3, integral_sub hdiff1 h2, integral_sub hσu h1]
    have hi1 : ∫ q, σ q • ubar ∂μ = σbar • ubar := by
      simpa [σbar, meanSigma] using integral_smul_const σ ubar
    have hi2 : ∫ q, σbar • u q ∂μ = σbar • ubar := integral_smul σbar u
    have hi3 : ∫ _ : Q, σbar • ubar ∂μ = σbar • ubar := by simp [integral_const]
    rw [hi1, hi2, hi3]
    abel
  have hdecomp :
      ∫ q, σ q * inner ℝ (u q) ubar ∂μ =
        σbar * ‖ubar‖ ^ 2 + inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) ubar := by
    rw [hcov_eq, inner_sub_left, inner_smul_left, real_inner_self_eq_norm_sq,
        inner_integral_left_aux μ hσu ubar]
    simp only [conj_trivial]
    have hlhs : ∫ q, inner ℝ (σ q • u q) ubar ∂μ = ∫ q, σ q * inner ℝ (u q) ubar ∂μ := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun q => ?_)
      dsimp only
      rw [inner_smul_left]
      simp
    rw [hlhs]
    ring
  by_cases hubar : ubar = 0
  · have hzero : (fun q => σ q * inner ℝ (u q) (meanDir μ u)) = fun _ => 0 := by
      funext q
      change σ q * inner ℝ (u q) ubar = 0
      rw [hubar, inner_zero_right, mul_zero]
    rw [hzero, integral_zero]
    change σbar * ‖ubar‖ ^ 2 - sdSigma μ σ * Real.sqrt (longitudinalVar μ u) * ‖ubar‖ ≤ 0
    simp [hubar]
  · have hnorm_ne : ‖ubar‖ ≠ 0 := norm_ne_zero_iff.mpr hubar
    have hubar_ehat : ubar = ‖ubar‖ • ehat := by
      dsimp [ehat, unitDriftDir, ubar]
      rw [smul_smul, mul_inv_cancel₀ hnorm_ne, one_smul]
    have hcov_proj :
        inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) ubar =
          ‖ubar‖ * ∫ q, (σ q - σbar) * inner ℝ (u q - ubar) ehat ∂μ := by
      calc
        inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) ubar
          = inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) (‖ubar‖ • ehat) := by
              congr 1
        _ = ‖ubar‖ * inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) ehat := by
              rw [inner_smul_right]
        _ = ‖ubar‖ * ∫ q, inner ℝ ((σ q - σbar) • (u q - ubar)) ehat ∂μ := by
              rw [inner_integral_left_aux μ hcov_vec_int ehat]
        _ = ‖ubar‖ * ∫ q, (σ q - σbar) * inner ℝ (u q - ubar) ehat ∂μ := by
              congr 1
              refine integral_congr_ae (Filter.Eventually.of_forall fun q => ?_)
              dsimp only
              rw [inner_smul_left]
              simp
    have hprod_int : Integrable (fun q => (σ q - σbar) * inner ℝ (u q - ubar) ehat) μ := by
      have h := (innerSL ℝ ehat).integrable_comp hcov_vec_int
      refine h.congr (Filter.Eventually.of_forall fun q => ?_)
      dsimp only [Function.comp_apply]
      rw [innerSL_apply_apply, real_inner_comm, inner_smul_left]
      simp
    have hcs := abs_integral_mul_le_sqrt μ hσ2 hu2 hprod_int
    have hneg_le : -(sdSigma μ σ * Real.sqrt (longitudinalVar μ u)) ≤
        ∫ q, (σ q - σbar) * inner ℝ (u q - ubar) ehat ∂μ := by
      have h1 := (abs_le.mp hcs).1
      simpa [sdSigma, longitudinalVar, σbar, ubar, ehat] using h1
    have hmul := mul_le_mul_of_nonneg_left hneg_le (norm_nonneg ubar)
    rw [hdecomp, hcov_proj]
    linarith

/-- **`|Q|`-Independent CV Safety Theorem** (`proof/29` Theorem 29.5(a)):
on any probability space `(Q, μ)` (of arbitrary, possibly uncountable cardinality) and any real
Hilbert space `E`, whenever `sd_μ(σ) * √(Var_μ(⟪u_q, ê⟫)) ≤ 𝔼_μ[σ] ‖ū‖` (equivalently
`CV_μ(σ) * √(Var_μ(⟪u_q, ê⟫)) ≤ ‖ū‖` when `𝔼_μ[σ] > 0`), the GRPO progress rate satisfies
`Q(μ) = κ_G ∫ σ_q ⟪u_q, ū⟫ dμ ≥ 0`. -/
theorem cv_safety_theorem
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q) [IsProbabilityMeasure μ]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {G : ℕ} (hG : 2 ≤ G) {σ : Q → ℝ} {u : Q → E}
    (hσ : Integrable σ μ)
    (hσ2 : Integrable (fun q => (σ q - meanSigma μ σ) ^ 2) μ)
    (hu : Integrable u μ)
    (hσu : Integrable (fun q => σ q • u q) μ)
    (hu2 : Integrable (fun q => (inner ℝ (u q - meanDir μ u) (unitDriftDir μ u)) ^ 2) μ)
    (hcv : sdSigma μ σ * Real.sqrt (longitudinalVar μ u) ≤ meanSigma μ σ * ‖meanDir μ u‖) :
    0 ≤ kappaG G * ∫ q, σ q * inner ℝ (u q) (meanDir μ u) ∂μ := by
  have hlb := cv_safety_lower_bound μ hσ hσ2 hu hσu hu2
  have hdiff_nonneg :
      0 ≤ meanSigma μ σ * ‖meanDir μ u‖ ^ 2 -
        sdSigma μ σ * Real.sqrt (longitudinalVar μ u) * ‖meanDir μ u‖ := by
    have hmul := mul_le_mul_of_nonneg_right hcv (norm_nonneg (meanDir μ u))
    linarith
  exact mul_nonneg (le_of_lt (kappaG_pos hG)) (le_trans hdiff_nonneg hlb)

/-! ### Minimal Finite Witness Theorem `K_min(d) = d + 1` on the Regular `(d + 1)`-Simplex -/

/-- Rank-1 (`d = 1`) two-point witness theorem (`proof/29` Theorem 29.7(a)):
whenever two 1D prompt directions are oppositely oriented (`α₁ α₂ < 0`) with unequal positive
scales (`σ₁ ≠ σ₂`), there exists a strict two-point probability vector `(μ₁, μ₂) ∈ Δ_2°` producing
strict anti-learning `(μ₁ α₁ + μ₂ α₂)(μ₁ σ₁ α₁ + μ₂ σ₂ α₂) < 0`. -/
theorem rank_one_two_point_witness
    {α₁ α₂ σ₁ σ₂ : ℝ} (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂)
    (hopp : α₁ * α₂ < 0) (hne : σ₁ ≠ σ₂) :
    ∃ μ : Fin 2 → ℝ, IsStrictProbVec μ ∧
      (μ 0 * α₁ + μ 1 * α₂) * (μ 0 * σ₁ * α₁ + μ 1 * σ₂ * α₂) < 0 := by
  have hwlog : ∀ {a b s₁ s₂ : ℝ}, 0 < a → 0 < b → 0 < s₁ → s₁ < s₂ →
      ∃ p : ℝ, 0 < p ∧ p < 1 ∧ ((1 - p) * a - p * b) * ((1 - p) * s₁ * a - p * s₂ * b) < 0 := by
    intro a b s₁ s₂ ha hb hs₁ hs₁₂
    let r := ((s₁ * a) / (s₂ * b) + a / b) / 2
    have hs₂ : 0 < s₂ := lt_trans hs₁ hs₁₂
    have hab : 0 < a * b := mul_pos ha hb
    have hfrac : (s₁ * a) / (s₂ * b) < a / b := by
      rw [div_lt_div_iff₀ (mul_pos hs₂ hb) hb]
      nlinarith [hab]
    have hr_gt : (s₁ * a) / (s₂ * b) < r := by dsimp [r]; linarith
    have hr_lt : r < a / b := by dsimp [r]; linarith
    have hr_pos : 0 < r := lt_trans (by positivity) hr_gt
    let p := r / (1 + r)
    have hp_pos : 0 < p := div_pos hr_pos (by linarith)
    have hp_lt : p < 1 := (div_lt_one (by linarith)).mpr (by linarith)
    have h1p : 1 - p = 1 / (1 + r) := by
      dsimp [p]
      field_simp [ne_of_gt (by linarith : 0 < 1 + r)]
      ring
    have hf1 : 0 < (1 - p) * a - p * b := by
      rw [h1p]
      dsimp [p]
      have hden : 0 < 1 + r := by linarith
      have : (1 / (1 + r)) * a - (r / (1 + r)) * b = (a - r * b) / (1 + r) := by ring
      rw [this]
      refine div_pos ?_ hden
      have := (lt_div_iff₀ hb).mp hr_lt
      linarith
    have hf2 : (1 - p) * s₁ * a - p * s₂ * b < 0 := by
      rw [h1p]
      dsimp [p]
      have hden : 0 < 1 + r := by linarith
      have : (1 / (1 + r)) * s₁ * a - (r / (1 + r)) * s₂ * b =
          (s₁ * a - r * (s₂ * b)) / (1 + r) := by ring
      rw [this]
      refine div_neg_of_neg_of_pos ?_ hden
      have := (div_lt_iff₀ (mul_pos hs₂ hb)).mp hr_gt
      linarith
    exact ⟨p, hp_pos, hp_lt, mul_neg_of_pos_of_neg hf1 hf2⟩
  rcases lt_or_gt_of_ne hne with hσlt | hσgt
  · by_cases hα₁ : 0 < α₁
    · have hα₂ : α₂ < 0 := by nlinarith
      obtain ⟨p, hp0, hp1, hneg⟩ := hwlog hα₁ (neg_pos.mpr hα₂) hσ₁ hσlt
      refine ⟨![1 - p, p], ⟨fun q => by fin_cases q <;> simp <;> linarith, ?_⟩, ?_⟩
      · simp [Fin.sum_univ_two]
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        convert hneg using 1
        ring
    · have hα₁_neg : α₁ < 0 := lt_of_le_of_ne (le_of_not_gt hα₁) (by intro h; simp [h] at hopp)
      have hα₂_pos : 0 < α₂ := by nlinarith
      obtain ⟨p, hp0, hp1, hneg⟩ := hwlog (neg_pos.mpr hα₁_neg) hα₂_pos hσ₁ hσlt
      refine ⟨![1 - p, p], ⟨fun q => by fin_cases q <;> simp <;> linarith, ?_⟩, ?_⟩
      · simp [Fin.sum_univ_two]
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        have : ((1 - p) * α₁ + p * α₂) * ((1 - p) * σ₁ * α₁ + p * σ₂ * α₂) =
            ((1 - p) * (-α₁) - p * α₂) * ((1 - p) * σ₁ * (-α₁) - p * σ₂ * α₂) := by ring
        rwa [this]
  · by_cases hα₂ : 0 < α₂
    · have hα₁ : α₁ < 0 := by nlinarith
      obtain ⟨p, hp0, hp1, hneg⟩ := hwlog hα₂ (neg_pos.mpr hα₁) hσ₂ hσgt
      refine ⟨![p, 1 - p], ⟨fun q => by fin_cases q <;> simp <;> linarith, ?_⟩, ?_⟩
      · simp [Fin.sum_univ_two]
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        convert hneg using 1
        ring
    · have hα₂_neg : α₂ < 0 := lt_of_le_of_ne (le_of_not_gt hα₂) (by intro h; simp [h] at hopp)
      have hα₁_pos : 0 < α₁ := by nlinarith
      obtain ⟨p, hp0, hp1, hneg⟩ := hwlog (neg_pos.mpr hα₂_neg) hα₁_pos hσ₂ hσgt
      refine ⟨![p, 1 - p], ⟨fun q => by fin_cases q <;> simp <;> linarith, ?_⟩, ?_⟩
      · simp [Fin.sum_univ_two]
      · simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
        have : (p * α₁ + (1 - p) * α₂) * (p * σ₁ * α₁ + (1 - p) * σ₂ * α₂) =
            ((1 - p) * (-α₂) - p * α₁) * ((1 - p) * σ₂ * (-α₂) - p * σ₁ * α₁) := by ring
        rwa [this]

/-- Regular `(d + 1)`-simplex unit-diagonal equiangular Gram matrix on `Fin (d + 1)`:
`M_{qq} = 1` and `M_{qr} = -1/d` for `q ≠ r` (`proof/29` Theorem 29.7(c)). -/
noncomputable def simplexGram (d : ℕ) (q r : Fin (d + 1)) : ℝ :=
  if q = r then 1 else -1 / (d : ℝ)

/-- Scale profile `(1, …, 1, κ)` on `Fin (d + 1)` assigning scale `κ` to the last vertex and `1`
to the remaining `d` vertices. -/
def simplexScale (d : ℕ) (κ : ℝ) (q : Fin (d + 1)) : ℝ :=
  if q = Fin.last d then κ else 1

/-- Progress quadratic form `Q(μ) = κ_G ∑_{q,r} μ_q μ_r σ_q M_{qr}` on the `(d + 1)`-simplex. -/
noncomputable def simplexProgress (G d : ℕ) (κ : ℝ) (μ : Fin (d + 1) → ℝ) : ℝ :=
  kappaG G * ∑ q : Fin (d + 1), ∑ r : Fin (d + 1),
    μ q * μ r * simplexScale d κ q * simplexGram d q r

/-- Critical scale threshold `κ_crit(d) = (3d + 1 + 2√(2d(d+1))) / (d - 1)` below which NO
probability distribution supported on `≤ d` points can witness `Q < 0`
(`proof/29` Theorem 29.7(c)). -/
noncomputable def kappaCrit (d : ℕ) : ℝ :=
  (3 * (d : ℝ) + 1 + 2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1))) / ((d : ℝ) - 1)

/-- Unified rank-1 perturbation expansion of `simplexGram d`:
`M_{qr} = ((d + 1)/d) δ_{qr} - 1/d` for all `q, r`. -/
lemma simplexGram_eq_diag_sub {d : ℕ} (hd : 1 ≤ d) (q r : Fin (d + 1)) :
    simplexGram d q r =
      (((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hd)
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_pos
  unfold simplexGram
  by_cases hqr : q = r
  · subst hqr
    simp only [↓reduceIte]
    field_simp [hd_ne]
    ring
  · simp only [hqr, ↓reduceIte]
    ring

/-- Closed-form evaluation of `∑_{q,r} ν_q ν_r σ_q M_{qr}` whenever `∑_r ν_r = 1`:
`∑_{q,r} ν_q ν_r σ_q M_{qr} = ((d + 1)/d) ∑_q ν_q^2 σ_q - (1/d) ∑_q ν_q σ_q`. -/
lemma simplex_raw_quadratic_eq {d : ℕ} (hd : 1 ≤ d)
    (σ ν : Fin (d + 1) → ℝ) (hν_sum : ∑ r : Fin (d + 1), ν r = 1) :
    ∑ q : Fin (d + 1), ∑ r : Fin (d + 1), ν q * ν r * σ q * simplexGram d q r =
      (((d : ℝ) + 1) / (d : ℝ)) * (∑ q : Fin (d + 1), (ν q) ^ 2 * σ q) -
        (1 / (d : ℝ)) * (∑ q : Fin (d + 1), ν q * σ q) := by
  simp_rw [simplexGram_eq_diag_sub hd]
  have hrow : ∀ q : Fin (d + 1),
      ∑ r : Fin (d + 1),
          ν q * ν r * σ q *
            ((((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ)) =
        (((d : ℝ) + 1) / (d : ℝ)) * ((ν q) ^ 2 * σ q) - (1 / (d : ℝ)) * (ν q * σ q) := by
    intro q
    have hsplit : ∀ r : Fin (d + 1),
        ν q * ν r * σ q *
          ((((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ)) =
        ((((d : ℝ) + 1) / (d : ℝ)) * ν q * σ q) * (if q = r then ν r else 0) -
          ((1 / (d : ℝ)) * (ν q * σ q)) * ν r := by
      intro r
      split_ifs <;> ring
    simp_rw [hsplit]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hν_sum, mul_one]
    have hite : ∑ r : Fin (d + 1), (if q = r then ν r else 0) = ν q := by simp
    rw [hite]
    ring
  simp_rw [hrow]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

/-- `simplexGram d` is positive semidefinite on `ℝ^{d+1}` for every `d ≥ 1` (confirming it is a
valid Euclidean Gram matrix of `d + 1` unit vectors with pairwise inner products `-1/d`). -/
theorem simplexGram_psd {d : ℕ} (hd : 1 ≤ d) (x : Fin (d + 1) → ℝ) :
    0 ≤ ∑ q : Fin (d + 1), ∑ r : Fin (d + 1), x q * x r * simplexGram d q r := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hd)
  simp_rw [simplexGram_eq_diag_sub hd]
  have hid :
      ∑ q : Fin (d + 1), ∑ r : Fin (d + 1),
          x q * x r * ((((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ)) =
        (1 / (d : ℝ)) * (((d : ℝ) + 1) * (∑ q : Fin (d + 1), (x q) ^ 2) -
          (∑ q : Fin (d + 1), x q) ^ 2) := by
    have hrow : ∀ q : Fin (d + 1),
        ∑ r : Fin (d + 1),
            x q * x r * ((((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ)) =
          (((d : ℝ) + 1) / (d : ℝ)) * (x q) ^ 2 - (1 / (d : ℝ)) * x q * (∑ r : Fin (d + 1), x r) := by
      intro q
      have hsplit : ∀ r : Fin (d + 1),
          x q * x r * ((((d : ℝ) + 1) / (d : ℝ)) * (if q = r then 1 else 0) - 1 / (d : ℝ)) =
            ((((d : ℝ) + 1) / (d : ℝ)) * x q) * (if q = r then x r else 0) -
              ((1 / (d : ℝ)) * x q) * x r := by
        intro r
        split_ifs <;> ring
      simp_rw [hsplit]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      have hite : ∑ r : Fin (d + 1), (if q = r then x r else 0) = x q := by simp
      rw [hite]
      ring
    simp_rw [hrow]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
    have h2 : ∑ q : Fin (d + 1), (1 / (d : ℝ)) * x q * (∑ r : Fin (d + 1), x r) =
        (1 / (d : ℝ)) * (∑ q : Fin (d + 1), x q) ^ 2 := by
      calc
        ∑ q : Fin (d + 1), (1 / (d : ℝ)) * x q * (∑ r : Fin (d + 1), x r)
          = ∑ q : Fin (d + 1), ((1 / (d : ℝ)) * ∑ r : Fin (d + 1), x r) * x q :=
            Finset.sum_congr rfl fun _ _ => by ring
        _ = ((1 / (d : ℝ)) * ∑ r : Fin (d + 1), x r) * ∑ q : Fin (d + 1), x q :=
            (Finset.mul_sum _ _ _).symm
        _ = (1 / (d : ℝ)) * (∑ q : Fin (d + 1), x q) ^ 2 := by ring
    rw [h2]
    ring
  rw [hid]
  have hcs := finset_sq_sum_le_card_mul_sum_sq (Finset.univ : Finset (Fin (d + 1))) x
  rw [Finset.card_univ, Fintype.card_fin, Nat.cast_add, Nat.cast_one] at hcs
  exact mul_nonneg (by positivity) (by linarith)

/-- `κ_crit(d) > 3 + 2√2 > 5` (in particular `1 < κ_crit(d)`) for all `d ≥ 2`. -/
theorem one_lt_kappaCrit {d : ℕ} (hd : 2 ≤ d) : 1 < kappaCrit d := by
  unfold kappaCrit
  have hd_ge2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hden : 0 < (d : ℝ) - 1 := by linarith
  have hrt : 0 ≤ Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1)) := Real.sqrt_nonneg _
  rw [one_lt_div hden]
  linarith

/-- **Part 1 of Theorem 29.7(c): Full `(d + 1)`-Point Support Admits Strict Anti-Learning**
for EVERY `d ≥ 2`, `G ≥ 2`, and `κ > 1`. -/
theorem regular_simplex_full_support_anti_learning
    {d G : ℕ} (hd : 2 ≤ d) (hG : 2 ≤ G) {κ : ℝ} (hκ : 1 < κ) :
    ∃ μ : Fin (d + 1) → ℝ, IsStrictProbVec μ ∧ simplexProgress G d κ μ < 0 := by
  have hd1 : 1 ≤ d := le_trans (by norm_num) hd
  have hd_ge2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := by linarith
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt hd_pos
  have hd1_pos : (0 : ℝ) < (d : ℝ) + 1 := by linarith
  have hdk_pos : (0 : ℝ) < (d : ℝ) * κ + 1 := by nlinarith
  let ε := (1 / ((d : ℝ) * κ + 1) + 1 / ((d : ℝ) + 1)) / 2
  have hfrac_lt : 1 / ((d : ℝ) * κ + 1) < 1 / ((d : ℝ) + 1) := by
    rw [div_lt_div_iff₀ hdk_pos hd1_pos]
    nlinarith
  have hε_gt : 1 / ((d : ℝ) * κ + 1) < ε := by dsimp [ε]; linarith
  have hε_lt : ε < 1 / ((d : ℝ) + 1) := by dsimp [ε]; linarith
  have hε_pos : 0 < ε := lt_trans (div_pos zero_lt_one hdk_pos) hε_gt
  have hε_lt1 : ε < 1 := lt_trans hε_lt ((div_lt_one hd1_pos).mpr (by linarith))
  let μ : Fin (d + 1) → ℝ := fun q => if q = Fin.last d then ε else (1 - ε) / (d : ℝ)
  have hμ_strict : IsStrictProbVec μ := by
    refine ⟨fun q => ?_, ?_⟩
    · dsimp [μ]
      split_ifs
      · exact hε_pos
      · exact div_pos (by linarith) hd_pos
    · rw [Fin.sum_univ_castSucc]
      have hcast : ∀ i : Fin d, μ (Fin.castSucc i) = (1 - ε) / (d : ℝ) := by
        intro i
        dsimp [μ]
        simp only [Fin.castSucc_ne_last i, ↓reduceIte]
      simp_rw [hcast]
      have hlast : μ (Fin.last d) = ε := by dsimp [μ]; simp
      rw [hlast, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hd_ne]
      ring
  refine ⟨μ, hμ_strict, ?_⟩
  unfold simplexProgress
  rw [simplex_raw_quadratic_eq hd1 (simplexScale d κ) μ hμ_strict.2]
  have hsum1 : ∑ q : Fin (d + 1), μ q * simplexScale d κ q = (1 - ε) + ε * κ := by
    rw [Fin.sum_univ_castSucc]
    have hcast : ∀ i : Fin d,
        μ (Fin.castSucc i) * simplexScale d κ (Fin.castSucc i) = (1 - ε) / (d : ℝ) := by
      intro i
      dsimp [μ, simplexScale]
      simp only [Fin.castSucc_ne_last i, ↓reduceIte, mul_one]
    simp_rw [hcast]
    have hlast : μ (Fin.last d) * simplexScale d κ (Fin.last d) = ε * κ := by
      dsimp [μ, simplexScale]; simp
    rw [hlast, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hd_ne]
  have hsum2 : ∑ q : Fin (d + 1), (μ q) ^ 2 * simplexScale d κ q =
      (1 - ε) ^ 2 / (d : ℝ) + ε ^ 2 * κ := by
    rw [Fin.sum_univ_castSucc]
    have hcast : ∀ i : Fin d,
        (μ (Fin.castSucc i)) ^ 2 * simplexScale d κ (Fin.castSucc i) =
          ((1 - ε) / (d : ℝ)) ^ 2 := by
      intro i
      dsimp [μ, simplexScale]
      simp only [Fin.castSucc_ne_last i, ↓reduceIte, mul_one]
    simp_rw [hcast]
    have hlast : (μ (Fin.last d)) ^ 2 * simplexScale d κ (Fin.last d) = ε ^ 2 * κ := by
      dsimp [μ, simplexScale]; simp
    rw [hlast, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hd_ne]
  rw [hsum1, hsum2]
  have hfac :
      (((d : ℝ) + 1) / (d : ℝ)) * ((1 - ε) ^ 2 / (d : ℝ) + ε ^ 2 * κ) -
          (1 / (d : ℝ)) * ((1 - ε) + ε * κ) =
        (1 - ((d : ℝ) + 1) * ε) * (1 - ((d : ℝ) * κ + 1) * ε) / (d : ℝ) ^ 2 := by
    field_simp [hd_ne]
    ring
  rw [hfac]
  have hf1 : 0 < 1 - ((d : ℝ) + 1) * ε := by
    have := (lt_div_iff₀' hd1_pos).mp hε_lt
    linarith
  have hf2 : 1 - ((d : ℝ) * κ + 1) * ε < 0 := by
    have := (div_lt_iff₀' hdk_pos).mp hε_gt
    linarith
  have hraw_neg : (1 - ((d : ℝ) + 1) * ε) * (1 - ((d : ℝ) * κ + 1) * ε) / (d : ℝ) ^ 2 < 0 :=
    div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hf1 hf2) (sq_pos_of_pos hd_pos)
  exact mul_neg_of_pos_of_neg (kappaG_pos hG) hraw_neg

/-- **Part 2 of Theorem 29.7(c) (Coordinate-Zero Form): Every `≤ d`-Point Supported Probability
Distribution Satisfies `Q(ν) ≥ 0`** whenever `1 < κ ≤ κ_crit(d)`. -/
theorem regular_simplex_subset_nonneg_of_zero_coord
    {d G : ℕ} (hd : 2 ≤ d) (hG : 2 ≤ G) {κ : ℝ} (hκ_gt : 1 < κ) (hκ_le : κ ≤ kappaCrit d)
    {ν : Fin (d + 1) → ℝ} (hν : IsProbVec ν) {q₀ : Fin (d + 1)} (hq₀ : ν q₀ = 0) :
    0 ≤ simplexProgress G d κ ν := by
  have hd1 : 1 ≤ d := le_trans (by norm_num) hd
  have hd_ge2 : (2 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
  have hd_pos : (0 : ℝ) < (d : ℝ) := by linarith
  have hd1_pos : (0 : ℝ) < (d : ℝ) - 1 := by linarith
  unfold simplexProgress
  refine mul_nonneg (le_of_lt (kappaG_pos hG)) ?_
  rw [simplex_raw_quadratic_eq hd1 (simplexScale d κ) ν hν.2]
  let p := ν (Fin.last d)
  have hsum_cast : ∑ i : Fin d, ν (Fin.castSucc i) = 1 - p := by
    have htot := hν.2
    rw [Fin.sum_univ_castSucc] at htot
    dsimp [p]
    linarith
  have hlin_eval : ∑ q : Fin (d + 1), ν q * simplexScale d κ q = 1 + (κ - 1) * p := by
    rw [Fin.sum_univ_castSucc]
    have hcast : ∀ i : Fin d,
        ν (Fin.castSucc i) * simplexScale d κ (Fin.castSucc i) = ν (Fin.castSucc i) := by
      intro i
      dsimp [simplexScale]
      simp only [Fin.castSucc_ne_last i, ↓reduceIte, mul_one]
    simp_rw [hcast]
    have hlast : ν (Fin.last d) * simplexScale d κ (Fin.last d) = p * κ := by
      dsimp [simplexScale, p]; simp
    rw [hlast, hsum_cast]
    ring
  have hsq_eval : ∑ q : Fin (d + 1), (ν q) ^ 2 * simplexScale d κ q =
      (∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2) + κ * p ^ 2 := by
    rw [Fin.sum_univ_castSucc]
    have hcast : ∀ i : Fin d,
        (ν (Fin.castSucc i)) ^ 2 * simplexScale d κ (Fin.castSucc i) =
          (ν (Fin.castSucc i)) ^ 2 := by
      intro i
      dsimp [simplexScale]
      simp only [Fin.castSucc_ne_last i, ↓reduceIte, mul_one]
    simp_rw [hcast]
    have hlast : (ν (Fin.last d)) ^ 2 * simplexScale d κ (Fin.last d) = κ * p ^ 2 := by
      dsimp [simplexScale, p]; simp [mul_comm]
    rw [hlast]
  rw [hlin_eval, hsq_eval]
  revert hq₀
  refine Fin.lastCases (motive := fun q => ν q = 0 → _) ?_ ?_ q₀
  · intro hlast_zero
    have hp_zero : p = 0 := hlast_zero
    have hcs := finset_sq_sum_le_card_mul_sum_sq (Finset.univ : Finset (Fin d))
      (fun i => ν (Fin.castSucc i))
    rw [Finset.card_univ, Fintype.card_fin, hsum_cast, hp_zero, sub_zero, one_pow] at hcs
    have hsq_lb : 1 / (d : ℝ) ≤ ∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2 :=
      (div_le_iff₀ hd_pos).mpr (by linarith)
    rw [hp_zero]
    have h1 : (((d : ℝ) + 1) / (d : ℝ)) * (1 / (d : ℝ) + κ * 0 ^ 2) -
        (1 / (d : ℝ)) * (1 + (κ - 1) * 0) = 1 / (d : ℝ) ^ 2 := by
      field_simp [ne_of_gt hd_pos]
      ring
    have hmono : (((d : ℝ) + 1) / (d : ℝ)) * (1 / (d : ℝ) + κ * 0 ^ 2) ≤
        (((d : ℝ) + 1) / (d : ℝ)) * ((∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2) + κ * 0 ^ 2) := by
      refine mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    have hpos : 0 ≤ 1 / (d : ℝ) ^ 2 := by positivity
    linarith
  · intro i₀ hi₀_zero
    let S : Finset (Fin d) := Finset.univ.erase i₀
    have hcardS : (S.card : ℝ) = (d : ℝ) - 1 := by
      dsimp [S]
      rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ, Fintype.card_fin,
          Nat.cast_sub hd1, Nat.cast_one]
    have hsumS : ∑ i ∈ S, ν (Fin.castSucc i) = 1 - p := by
      have hadd := Finset.add_sum_erase (Finset.univ : Finset (Fin d))
        (fun i => ν (Fin.castSucc i)) (Finset.mem_univ i₀)
      rw [hi₀_zero, zero_add, hsum_cast] at hadd
      exact hadd
    have hcs := finset_sq_sum_le_card_mul_sum_sq S (fun i => ν (Fin.castSucc i))
    rw [hcardS, hsumS] at hcs
    have hsub_le : ∑ i ∈ S, (ν (Fin.castSucc i)) ^ 2 ≤
        ∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2 :=
      Finset.sum_le_univ_sum_of_nonneg fun i => sq_nonneg _
    have hsq_lb : (1 - p) ^ 2 ≤ ((d : ℝ) - 1) * ∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2 :=
      le_trans hcs (mul_le_mul_of_nonneg_left hsub_le (le_of_lt hd1_pos))
    let X := ((d : ℝ) - 1) * κ
    let Ap := ((d : ℝ) + 1) * (1 + X)
    let Bp := X + (d : ℝ) + 3
    have hX_gt : (d : ℝ) - 1 < X := by
      dsimp [X]
      nlinarith
    have hAp_pos : 0 < Ap := by
      dsimp [Ap]
      nlinarith
    have hX_upper : X - (3 * (d : ℝ) + 1) ≤ 2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1)) := by
      unfold kappaCrit at hκ_le
      have := (le_div_iff₀' hd1_pos).mp hκ_le
      dsimp [X]
      linarith
    have hX_lower : -(2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1))) ≤ X - (3 * (d : ℝ) + 1) := by
      have h1 : -(2 * (d : ℝ) + 2) < X - (3 * (d : ℝ) + 1) := by linarith
      have h2 : 2 * (d : ℝ) + 2 ≤ 2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1)) := by
        have hpos_lhs : 0 ≤ 2 * (d : ℝ) + 2 := by linarith
        rw [← Real.sqrt_sq hpos_lhs]
        have hrhs_eq : 2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1)) =
            Real.sqrt (4 * (2 * (d : ℝ) * ((d : ℝ) + 1))) := by
          rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4),
              show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
        rw [hrhs_eq]
        refine Real.sqrt_le_sqrt ?_
        nlinarith
      linarith
    have hdisc_nonneg : 0 ≤ 8 * Ap - Bp ^ 2 := by
      have hrt_sq : (2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1))) ^ 2 =
          8 * (d : ℝ) * ((d : ℝ) + 1) := by
        rw [mul_pow, Real.sq_sqrt (by positivity)]
        ring
      have halg : 8 * Ap - Bp ^ 2 =
          8 * (d : ℝ) * ((d : ℝ) + 1) - (X - (3 * (d : ℝ) + 1)) ^ 2 := by
        dsimp [Ap, Bp]
        ring
      rw [halg, ← hrt_sq]
      have habs : |X - (3 * (d : ℝ) + 1)| ≤ 2 * Real.sqrt (2 * (d : ℝ) * ((d : ℝ) + 1)) :=
        abs_le.mpr ⟨hX_lower, hX_upper⟩
      have hsq := pow_le_pow_left₀ (abs_nonneg _) habs 2
      rw [sq_abs] at hsq
      linarith
    have hpoly_nonneg : 0 ≤ Ap * p ^ 2 - Bp * p + 2 := by
      have h4 : 4 * Ap * (Ap * p ^ 2 - Bp * p + 2) =
          (2 * Ap * p - Bp) ^ 2 + (8 * Ap - Bp ^ 2) := by ring
      have hrhs : 0 ≤ (2 * Ap * p - Bp) ^ 2 + (8 * Ap - Bp ^ 2) :=
        add_nonneg (sq_nonneg _) hdisc_nonneg
      nlinarith
    have hscaled :
        Ap * p ^ 2 - Bp * p + 2 ≤
          ((d : ℝ) * ((d : ℝ) - 1)) *
            ((((d : ℝ) + 1) / (d : ℝ)) *
              ((∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2) + κ * p ^ 2) -
              (1 / (d : ℝ)) * (1 + (κ - 1) * p)) := by
      have hident :
          ((d : ℝ) * ((d : ℝ) - 1)) *
            ((((d : ℝ) + 1) / (d : ℝ)) *
              ((∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2) + κ * p ^ 2) -
              (1 / (d : ℝ)) * (1 + (κ - 1) * p)) =
          ((d : ℝ) + 1) * (((d : ℝ) - 1) * ∑ i : Fin d, (ν (Fin.castSucc i)) ^ 2) +
            (((d : ℝ) ^ 2 - 1) * κ * p ^ 2 - ((d : ℝ) - 1) * (1 + (κ - 1) * p)) := by
        field_simp [ne_of_gt hd_pos]
        ring
      have hpoly_id :
          ((d : ℝ) + 1) * (1 - p) ^ 2 +
            (((d : ℝ) ^ 2 - 1) * κ * p ^ 2 - ((d : ℝ) - 1) * (1 + (κ - 1) * p)) =
            Ap * p ^ 2 - Bp * p + 2 := by
        dsimp [Ap, Bp, X]
        ring
      rw [hident]
      have hmul := mul_le_mul_of_nonneg_left hsq_lb (by linarith : (0 : ℝ) ≤ (d : ℝ) + 1)
      linarith
    have hd_prod_pos : 0 < (d : ℝ) * ((d : ℝ) - 1) := mul_pos hd_pos hd1_pos
    have hcomb := le_trans hpoly_nonneg hscaled
    exact nonneg_of_mul_nonneg_right hcomb hd_prod_pos

/-- **Part 2 of Theorem 29.7(c) (Support-Cardinality Form)**:
any probability vector `ν ∈ Δ_{d+1}` supported on at most `d` points satisfies `Q(ν) ≥ 0`
whenever `1 < κ ≤ κ_crit(d)`. -/
theorem regular_simplex_subset_nonneg
    {d G : ℕ} (hd : 2 ≤ d) (hG : 2 ≤ G) {κ : ℝ} (hκ_gt : 1 < κ) (hκ_le : κ ≤ kappaCrit d)
    {ν : Fin (d + 1) → ℝ} (hν : IsProbVec ν)
    (hsupp : (Finset.univ.filter (fun q : Fin (d + 1) => ν q ≠ 0)).card ≤ d) :
    0 ≤ simplexProgress G d κ ν := by
  have hlt : (Finset.univ.filter (fun q : Fin (d + 1) => ν q ≠ 0)).card <
      (Finset.univ : Finset (Fin (d + 1))).card := by
    rw [Finset.card_univ, Fintype.card_fin]
    omega
  have hne : Finset.univ.filter (fun q : Fin (d + 1) => ν q ≠ 0) ≠ Finset.univ := by
    intro heq
    rw [heq] at hlt
    exact lt_irrefl _ hlt
  have hex : ∃ q₀ : Fin (d + 1), ν q₀ = 0 := by
    by_contra hall
    apply hne
    ext q
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
    intro hzero
    exact hall ⟨q, hzero⟩
  obtain ⟨q₀, hq₀⟩ := hex
  exact regular_simplex_subset_nonneg_of_zero_coord hd hG hκ_gt hκ_le hν hq₀

/-- **Minimal Finite Witness Tightness Theorem `K_min(d) = d + 1`**
(`proof/29` Theorem 29.7(c)):
for every dimension `d ≥ 2`, group size `G ≥ 2`, and scale ratio `1 < κ ≤ κ_crit(d)`, the regular
`(d + 1)`-simplex family with scales `(1, …, 1, κ)` simultaneously satisfies:
1. There exists a `(d + 1)`-point strictly positive probability distribution `μ ∈ Δ_{d+1}°`
   producing strict anti-learning `Q(μ) < 0`; AND
2. EVERY probability distribution `ν ∈ Δ_{d+1}` supported on at most `d` points satisfies
   `Q(ν) ≥ 0`! -/
theorem minimal_finite_witness_tightness
    {d G : ℕ} (hd : 2 ≤ d) (hG : 2 ≤ G) {κ : ℝ} (hκ_gt : 1 < κ) (hκ_le : κ ≤ kappaCrit d) :
    (∃ μ : Fin (d + 1) → ℝ, IsStrictProbVec μ ∧ simplexProgress G d κ μ < 0) ∧
    (∀ ν : Fin (d + 1) → ℝ, IsProbVec ν →
      (Finset.univ.filter (fun q : Fin (d + 1) => ν q ≠ 0)).card ≤ d →
      0 ≤ simplexProgress G d κ ν) :=
  ⟨regular_simplex_full_support_anti_learning hd hG hκ_gt,
   fun _ hν hsupp => regular_simplex_subset_nonneg hd hG hκ_gt hκ_le hν hsupp⟩

end GRPO.SafetyCone

end
