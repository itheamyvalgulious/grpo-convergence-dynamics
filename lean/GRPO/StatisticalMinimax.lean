module

public import GRPO.Prelude
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Pi
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.Set

/-!
# Pillar IV (Part 1): `|A|`- and `G`-Independent Variance Bounds, Directional Statistical Resolution, and `d`-Dimensional Assouad Minimax Lower Bounds

This module formalizes Pillar IV (first half) of `grpo-convergence-dynamics`:
1. **`|A|`-Independent and `G`-Independent Sample-Path Cauchy–Schwarz Norm Bound & Fisher Trace
   Second-Moment Upper Bound** (`proof/28-fa-statistical-minimax.md`, Theorem 28.1(a)):
   pointwise squared and norm bounds `‖g^{(S)}‖^2 ≤ (1/G) ∑_i ‖S_i‖^2` with exact cancellation of
   `√G` and zero dependence on `|A|` or `G`, plus expectation bound `𝔼[‖g^{(S)}‖^2] ≤ tr F(θ)`.
2. **Mirror-Family Signal Compression, Directional Statistical Resolution, and Critical Step-Size
   Ceiling `η_max`** (`proof/12-statistical-resolution.md` Theorem 12.2,
   `proof/16-reductions.md` Proposition 16.2, `proof/28` Theorem 28.1(b)):
   negative-affine mirror drift cancellation and kernel compression, orthogonal projection
   `sin² ∠` lower/upper bounds (pointwise and tail-truncated expectation), and exact local
   quadratic non-decrease threshold `η_max = 2 ‖m‖^2 / (L (‖m‖^2 + tr Σ / G))`.
3. **`d`-Dimensional Assouad Hypercube Minimax Lower Bound, Value Suboptimality Separation,
   and Global-Std Matching Upper Bound** (`proof/28` Theorem 28.2):
   hyperbolic-logarithmic KL bound `2γ log((1+2γ)/(1-2γ)) ≤ 8γ²/(1-4γ²)`, exact discrete GRPO
   single-step adjacent KL, complete first-principles proof of Assouad's Hypercube Lemma on
   `Fin d → Bool` (randomized and deterministic estimators, measure-theoretic and discrete),
   first-principles discrete Pinsker inequality and `N`-fold product KL additivity, value-gap
   conversion `J_s⋆ - J_s(θ̂) ≥ ((c-1)/(4d)) ρ_H(ŝ, s) ⟹ ValueGap ≥ (c-1)/16`, and Global-Std
   union-bound upper bound `≤ d exp(-N (1/2+γ)(1 - 2^{-(G-1)}) / d) ≤ β`.
-/

@[expose] public section

namespace GRPO.StatisticalMinimax

open scoped BigOperators RealInnerProductSpace
open MeasureTheory

/-!
## 1. `|A|`-Independent and `G`-Independent Sample-Path Variance & Fisher Trace Bounds
(`proof/28` Theorem 28.1(a))
-/

section SamplePathVarianceBound

/-- Empirical mean `R̄ = (1/G) ∑_{i=1}^G R_i` of a group of `G` sampled rewards. -/
noncomputable def groupMean {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, R i) / (G : ℝ)

/-- Empirical variance `s^2 = (1/G) ∑_{i=1}^G (R_i - R̄)^2` of a group of `G` sampled rewards. -/
noncomputable def groupVar {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, (R i - groupMean R) ^ 2) / (G : ℝ)

/-- Empirical standard deviation `s = √((1/G) ∑_{i=1}^G (R_i - R̄)^2)`. -/
noncomputable def groupStd {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  Real.sqrt (groupVar R)

lemma groupVar_nonneg {G : ℕ} (R : Fin G → ℝ) : 0 ≤ groupVar R := by
  unfold groupVar
  exact div_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (Nat.cast_nonneg G)

lemma groupStd_nonneg {G : ℕ} (R : Fin G → ℝ) : 0 ≤ groupStd R :=
  Real.sqrt_nonneg _

lemma sum_sq_sub_groupMean_eq {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ) :
    ∑ i : Fin G, (R i - groupMean R) ^ 2 = (G : ℝ) * (groupStd R) ^ 2 := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  unfold groupStd
  rw [Real.sq_sqrt (groupVar_nonneg R)]
  unfold groupVar
  exact (mul_div_cancel₀ _ (ne_of_gt hG_pos)).symm

/-- Additive smoothing sample-std weight `w = 1 / (s + δ)` (`0` on degenerate groups `s = 0`). -/
noncomputable def addSmoothWeight (s δ : ℝ) : ℝ :=
  if s = 0 then 0 else 1 / (s + δ)

/-- Quadratic smoothing sample-std weight `w = 1 / √(s^2 + δ^2)` (`0` on degenerate groups `s = 0`). -/
noncomputable def quadSmoothWeight (s δ : ℝ) : ℝ :=
  if s = 0 then 0 else 1 / Real.sqrt (s ^ 2 + δ ^ 2)

lemma addSmoothWeight_nonneg {s δ : ℝ} (hs : 0 ≤ s) (hδ : 0 ≤ δ) :
    0 ≤ addSmoothWeight s δ := by
  unfold addSmoothWeight
  split_ifs with h0
  · exact le_rfl
  · have hs_pos : 0 < s := lt_of_le_of_ne hs (Ne.symm h0)
    positivity

lemma addSmoothWeight_le_inv_add {s δ : ℝ} (hs : s ≠ 0) :
    addSmoothWeight s δ ≤ 1 / (s + δ) := by
  simp [addSmoothWeight, hs]

lemma quadSmoothWeight_nonneg {s : ℝ} (δ : ℝ) :
    0 ≤ quadSmoothWeight s δ := by
  unfold quadSmoothWeight
  split_ifs
  · exact le_rfl
  · positivity

lemma quadSmoothWeight_mul_le_one {s δ : ℝ} (hs : 0 ≤ s) :
    quadSmoothWeight s δ * s ≤ 1 := by
  unfold quadSmoothWeight
  split_ifs with h0
  · simp
  · have hs_pos : 0 < s := lt_of_le_of_ne hs (Ne.symm h0)
    have hrad : s ^ 2 ≤ s ^ 2 + δ ^ 2 := le_add_of_nonneg_right (sq_nonneg δ)
    have hsqrt_pos : 0 < Real.sqrt (s ^ 2 + δ ^ 2) :=
      Real.sqrt_pos.mpr (lt_of_lt_of_le (sq_pos_of_pos hs_pos) hrad)
    have hs_le : s ≤ Real.sqrt (s ^ 2 + δ ^ 2) := by
      calc
        s = Real.sqrt (s ^ 2) := (Real.sqrt_sq hs).symm
        _ ≤ Real.sqrt (s ^ 2 + δ ^ 2) := Real.sqrt_le_sqrt hrad
    rw [one_div_mul_eq_div, div_le_one hsqrt_pos]
    exact hs_le

lemma weight_mul_std_le_one_of_le_inv_add {s δ w : ℝ}
    (hs : 0 ≤ s) (hδ : 0 ≤ δ) (hw : s ≠ 0 → w ≤ 1 / (s + δ)) :
    (if s = 0 then 0 else w * s) ≤ 1 := by
  split_ifs with h0
  · norm_num
  · have hs_pos : 0 < s := lt_of_le_of_ne hs (Ne.symm h0)
    have hden_pos : 0 < s + δ := by linarith
    calc
      w * s ≤ (1 / (s + δ)) * s :=
        mul_le_mul_of_nonneg_right (hw h0) hs
      _ = s / (s + δ) := one_div_mul_eq_div _ _
      _ ≤ 1 := (div_le_one hden_pos).mpr (by linarith)

/-- Sample-std GRPO score-function gradient estimator in an arbitrary real normed space `E`:
`g^{(S)} = (w / G) ∑_{i=1}^G (R_i - R̄) S_i`, with convention `g^{(S)} = 0` when `s = 0`. -/
noncomputable def sampleStdGrad {G : ℕ} {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (R : Fin G → ℝ) (w : ℝ) (S : Fin G → E) : E :=
  if groupStd R = 0 then 0
  else (w / (G : ℝ)) • ∑ i : Fin G, (R i - groupMean R) • S i

/-- **Core vector Cauchy–Schwarz lemma on `Fin G`** in any real seminormed space `E`:
`‖∑_i a_i • S_i‖^2 ≤ (∑_i a_i^2) (∑_i ‖S_i‖^2)`. -/
lemma norm_sum_smul_sq_le {G : ℕ} {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (a : Fin G → ℝ) (S : Fin G → E) :
    ‖∑ i : Fin G, a i • S i‖ ^ 2 ≤
      (∑ i : Fin G, (a i) ^ 2) * (∑ i : Fin G, ‖S i‖ ^ 2) := by
  have htri : ‖∑ i : Fin G, a i • S i‖ ≤ ∑ i : Fin G, |a i| * ‖S i‖ := by
    calc
      ‖∑ i : Fin G, a i • S i‖ ≤ ∑ i : Fin G, ‖a i • S i‖ := norm_sum_le _ _
      _ = ∑ i : Fin G, |a i| * ‖S i‖ := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [norm_smul, Real.norm_eq_abs]
  have hsq : ‖∑ i : Fin G, a i • S i‖ ^ 2 ≤ (∑ i : Fin G, |a i| * ‖S i‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) htri 2
  have hcs : (∑ i : Fin G, |a i| * ‖S i‖) ^ 2 ≤
      (∑ i : Fin G, |a i| ^ 2) * (∑ i : Fin G, ‖S i‖ ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => |a i|) (fun i => ‖S i‖)
  simpa only [sq_abs] using hsq.trans hcs

/-- **Theorem 28.1(a) (Squared Form, General Weight `w * s ≤ 1`)**:
For any `G ≥ 1`, any real normed/inner-product space `E`, any reward vector `R : Fin G → ℝ`,
and any weight `0 ≤ w` satisfying `w * s ≤ 1` when `s > 0` (covering both additive `1/(s+δ)` and
quadratic `1/√(s^2+δ^2)` smoothing for all `δ ≥ 0`), the factor `G` cancels identically to give
the `|A|`-independent and `G`-independent sample-path bound
`‖g^{(S)}‖^2 ≤ (1/G) ∑_{i=1}^G ‖S_i‖^2`. -/
theorem sampleStdGrad_norm_sq_le_of_mul_le_one {G : ℕ} {E : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (hG : 1 ≤ G) (R : Fin G → ℝ) {w : ℝ} (hw_nonneg : 0 ≤ w)
    (hw_le : groupStd R ≠ 0 → w * groupStd R ≤ 1) (S : Fin G → E) :
    ‖sampleStdGrad R w S‖ ^ 2 ≤ (∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ) := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  unfold sampleStdGrad
  split_ifs with hs0
  · simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
    exact div_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (le_of_lt hG_pos)
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hw_nonneg (le_of_lt hG_pos)),
      mul_pow]
    have hcs := norm_sum_smul_sq_le (fun i => R i - groupMean R) S
    rw [sum_sq_sub_groupMean_eq hG R] at hcs
    have hws_nonneg : 0 ≤ w * groupStd R := mul_nonneg hw_nonneg (groupStd_nonneg R)
    have hws_sq_le : (w * groupStd R) ^ 2 ≤ 1 := by
      have h1 := hw_le hs0
      nlinarith
    have hsum_nonneg : 0 ≤ ∑ i : Fin G, ‖S i‖ ^ 2 :=
      Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    calc
      (w / (G : ℝ)) ^ 2 * ‖∑ i : Fin G, (R i - groupMean R) • S i‖ ^ 2
        ≤ (w / (G : ℝ)) ^ 2 * (((G : ℝ) * (groupStd R) ^ 2) * ∑ i : Fin G, ‖S i‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hcs (sq_nonneg _)
      _ = (w * groupStd R) ^ 2 * ((∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ)) := by
          field_simp [ne_of_gt hG_pos]
      _ ≤ 1 * ((∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ)) :=
          mul_le_mul_of_nonneg_right hws_sq_le (div_nonneg hsum_nonneg (le_of_lt hG_pos))
      _ = (∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ) := one_mul _

/-- **Theorem 28.1(a) (Squared Form, `0 ≤ w ≤ 1 / (s + δ)`)**:
Pointwise sample-path bound `‖g^{(S)}‖^2 ≤ (1/G) ∑_{i=1}^G ‖S_i‖^2` for any `G ≥ 1`, `δ ≥ 0`,
and `0 ≤ w ≤ 1 / (s + δ)`, completely independent of action-space cardinality `|A|` and `G`. -/
theorem sampleStdGrad_norm_sq_le {G : ℕ} {E : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (hG : 1 ≤ G) (R : Fin G → ℝ) {δ w : ℝ} (hδ : 0 ≤ δ) (hw_nonneg : 0 ≤ w)
    (hw_le : groupStd R ≠ 0 → w ≤ 1 / (groupStd R + δ)) (S : Fin G → E) :
    ‖sampleStdGrad R w S‖ ^ 2 ≤ (∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ) := by
  refine sampleStdGrad_norm_sq_le_of_mul_le_one hG R hw_nonneg (fun hs0 => ?_) S
  have h := weight_mul_std_le_one_of_le_inv_add (groupStd_nonneg R) hδ hw_le
  simpa [hs0] using h

/-- **Theorem 28.1(a) (Norm Form)**:
`‖g^{(S)}‖ ≤ √((1/G) ∑_{i=1}^G ‖S_i‖^2)` for any `G ≥ 1`, `δ ≥ 0`, and `0 ≤ w ≤ 1 / (s + δ)`. -/
theorem sampleStdGrad_norm_le {G : ℕ} {E : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (hG : 1 ≤ G) (R : Fin G → ℝ) {δ w : ℝ} (hδ : 0 ≤ δ) (hw_nonneg : 0 ≤ w)
    (hw_le : groupStd R ≠ 0 → w ≤ 1 / (groupStd R + δ)) (S : Fin G → E) :
    ‖sampleStdGrad R w S‖ ≤ Real.sqrt ((∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ)) := by
  rw [← Real.sqrt_sq (norm_nonneg _)]
  exact Real.sqrt_le_sqrt (sampleStdGrad_norm_sq_le hG R hδ hw_nonneg hw_le S)

/-- Uniform bounded-score corollary: if `‖S_i‖ ≤ B_S` for all `i`, then `‖g^{(S)}‖ ≤ B_S`. -/
theorem sampleStdGrad_norm_le_uniform {G : ℕ} {E : Type*}
    [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (hG : 1 ≤ G) (R : Fin G → ℝ) {δ w B_S : ℝ} (hδ : 0 ≤ δ) (hw_nonneg : 0 ≤ w)
    (hw_le : groupStd R ≠ 0 → w ≤ 1 / (groupStd R + δ))
    (S : Fin G → E) (hB_nonneg : 0 ≤ B_S) (hS : ∀ i, ‖S i‖ ≤ B_S) :
    ‖sampleStdGrad R w S‖ ≤ B_S := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  have hsq := sampleStdGrad_norm_sq_le hG R hδ hw_nonneg hw_le S
  have hsum : (∑ i : Fin G, ‖S i‖ ^ 2) / (G : ℝ) ≤ B_S ^ 2 := by
    rw [div_le_iff₀ hG_pos]
    calc
      ∑ i : Fin G, ‖S i‖ ^ 2 ≤ ∑ _i : Fin G, B_S ^ 2 :=
        Finset.sum_le_sum (fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hS i) 2)
      _ = B_S ^ 2 * (G : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
  have hnorm_sq : ‖sampleStdGrad R w S‖ ^ 2 ≤ B_S ^ 2 := hsq.trans hsum
  have := Real.sqrt_le_sqrt hnorm_sq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq hB_nonneg] at this

/-- Explicit Euclidean `ℓ_2` squared norm on `Fin d → ℝ`. -/
def euclidNormSq {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (v j) ^ 2

/-- Sample-std GRPO estimator explicitly represented on coordinate parameter space `Fin d → ℝ`. -/
noncomputable def sampleStdGradFin {G d : ℕ}
    (R : Fin G → ℝ) (w : ℝ) (S : Fin G → Fin d → ℝ) : Fin d → ℝ :=
  fun j => if groupStd R = 0 then 0
    else (w / (G : ℝ)) * ∑ i : Fin G, (R i - groupMean R) * S i j

/-- **Theorem 28.1(a) on `Fin d → ℝ` (Coordinate Euclidean Norm Form)**:
`∑_{j=1}^d (g^{(S)}_j)^2 ≤ (1/G) ∑_{i=1}^G ∑_{j=1}^d (S_{i,j})^2`. -/
theorem sampleStdGradFin_euclidNormSq_le {G d : ℕ}
    (hG : 1 ≤ G) (R : Fin G → ℝ) {δ w : ℝ} (hδ : 0 ≤ δ) (hw_nonneg : 0 ≤ w)
    (hw_le : groupStd R ≠ 0 → w ≤ 1 / (groupStd R + δ))
    (S : Fin G → Fin d → ℝ) :
    euclidNormSq (sampleStdGradFin R w S) ≤
      (∑ i : Fin G, euclidNormSq (S i)) / (G : ℝ) := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  unfold euclidNormSq sampleStdGradFin
  by_cases hs0 : groupStd R = 0
  · simp only [hs0, ↓reduceIte, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
      Finset.sum_const_zero]
    exact div_nonneg
      (Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _)))
      (le_of_lt hG_pos)
  · simp only [hs0, ↓reduceIte]
    have hcoord : ∀ j : Fin d,
        ((w / (G : ℝ)) * ∑ i : Fin G, (R i - groupMean R) * S i j) ^ 2 ≤
          (w / (G : ℝ)) ^ 2 * (((G : ℝ) * (groupStd R) ^ 2) * ∑ i : Fin G, (S i j) ^ 2) := by
      intro j
      rw [mul_pow]
      refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun i : Fin G => R i - groupMean R) (fun i : Fin G => S i j)
      rwa [sum_sq_sub_groupMean_eq hG R] at hcs
    have hsum_j := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin d))) (fun j _ => hcoord j)
    rw [← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_comm (s := Finset.univ) (t := Finset.univ)]
      at hsum_j
    have hws_le : (w * groupStd R) ^ 2 ≤ 1 := by
      have h1 : w * groupStd R ≤ 1 := by
        have h := weight_mul_std_le_one_of_le_inv_add (groupStd_nonneg R) hδ hw_le
        simpa [hs0] using h
      have h0 : 0 ≤ w * groupStd R := mul_nonneg hw_nonneg (groupStd_nonneg R)
      nlinarith
    have hS_nonneg : 0 ≤ ∑ x : Fin G, ∑ y : Fin d, (S x y) ^ 2 :=
      Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
    calc
      ∑ j : Fin d, (w / (G : ℝ) * ∑ i : Fin G, (R i - groupMean R) * S i j) ^ 2
        ≤ (w / (G : ℝ)) ^ 2 *
            ((G : ℝ) * groupStd R ^ 2 * ∑ x : Fin G, ∑ y : Fin d, (S x y) ^ 2) := hsum_j
      _ = (w * groupStd R) ^ 2 * ((∑ x : Fin G, ∑ y : Fin d, (S x y) ^ 2) / (G : ℝ)) := by
          field_simp [ne_of_gt hG_pos]
      _ ≤ 1 * ((∑ x : Fin G, ∑ y : Fin d, (S x y) ^ 2) / (G : ℝ)) :=
          mul_le_mul_of_nonneg_right hws_le (div_nonneg hS_nonneg (le_of_lt hG_pos))
      _ = (∑ x : Fin G, ∑ y : Fin d, (S x y) ^ 2) / (G : ℝ) := one_mul _

/-- **Theorem 28.1(a) (Measure-Theoretic Second-Moment / Fisher Trace Upper Bound)**:
Taking expectation over any probability space `(Ω, μ)` where each group slot has expected squared
score norm `𝔼[‖S_i‖^2] ≤ trF` (equal to `tr F(θ)` under `a_i ~ π_θ`), we obtain
`𝔼[‖g^{(S)}‖^2] ≤ tr F(θ)`, completely independent of `|A|` and `G`. -/
theorem expected_sampleStdGrad_norm_sq_le_fisherTrace
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {G : ℕ} {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (hG : 1 ≤ G)
    (R : Ω → Fin G → ℝ) (δ : ℝ) (hδ : 0 ≤ δ)
    (w : Ω → ℝ) (hw_nonneg : ∀ ω, 0 ≤ w ω)
    (hw_le : ∀ ω, groupStd (R ω) ≠ 0 → w ω ≤ 1 / (groupStd (R ω) + δ))
    (S : Ω → Fin G → E) (trF : ℝ)
    (hg_int : Integrable (fun ω => ‖sampleStdGrad (R ω) (w ω) (S ω)‖ ^ 2) μ)
    (hS_int : ∀ i : Fin G, Integrable (fun ω => ‖S ω i‖ ^ 2) μ)
    (hS_tr : ∀ i : Fin G, ∫ ω, ‖S ω i‖ ^ 2 ∂μ ≤ trF) :
    ∫ ω, ‖sampleStdGrad (R ω) (w ω) (S ω)‖ ^ 2 ∂μ ≤ trF := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  have hsum_int : Integrable (fun ω => ∑ i : Fin G, ‖S ω i‖ ^ 2) μ :=
    integrable_finsetSum Finset.univ (fun i _ => hS_int i)
  have hrhs_int : Integrable (fun ω => (∑ i : Fin G, ‖S ω i‖ ^ 2) / (G : ℝ)) μ :=
    hsum_int.div_const (G : ℝ)
  have hmono : ∫ ω, ‖sampleStdGrad (R ω) (w ω) (S ω)‖ ^ 2 ∂μ ≤
      ∫ ω, (∑ i : Fin G, ‖S ω i‖ ^ 2) / (G : ℝ) ∂μ :=
    integral_mono hg_int hrhs_int (fun ω =>
      sampleStdGrad_norm_sq_le hG (R ω) hδ (hw_nonneg ω) (hw_le ω) (S ω))
  calc
    ∫ ω, ‖sampleStdGrad (R ω) (w ω) (S ω)‖ ^ 2 ∂μ
      ≤ ∫ ω, (∑ i : Fin G, ‖S ω i‖ ^ 2) / (G : ℝ) ∂μ := hmono
    _ = (∑ i : Fin G, ∫ ω, ‖S ω i‖ ^ 2 ∂μ) / (G : ℝ) := by
        rw [integral_div, integral_finsetSum Finset.univ (fun i _ => hS_int i)]
    _ ≤ ((G : ℝ) * trF) / (G : ℝ) := by
        refine div_le_div_of_nonneg_right ?_ (le_of_lt hG_pos)
        calc
          ∑ i : Fin G, ∫ ω, ‖S ω i‖ ^ 2 ∂μ ≤ ∑ _i : Fin G, trF :=
            Finset.sum_le_sum (fun i _ => hS_tr i)
          _ = (G : ℝ) * trF := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = trF := mul_div_cancel_left₀ trF (ne_of_gt hG_pos)

end SamplePathVarianceBound

/-!
## 2. Mirror-Family Signal Compression, Directional Resolution, and Critical Step-Size Ceiling `η_max`
(`proof/12` Theorem 12.2, `proof/16` Proposition 16.2, `proof/28` Theorem 28.1(b))
-/

section MirrorResolutionAndStepCeiling

/-- Negative-affine mirror reward `r₁(a) = A_const - c · r₀(a)` (`c > 1`). -/
def mirrorReward {A : ℕ} (A_const c : ℝ) (r₀ : Fin A → ℝ) : Fin A → ℝ :=
  fun a => A_const - c * r₀ a

lemma centeredReward_mirrorReward {A : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (A_const c : ℝ) (r₀ : Fin A → ℝ) (a : Fin A) :
    centeredReward π (mirrorReward A_const c r₀) a = -c * centeredReward π r₀ a := by
  unfold centeredReward policyMean mirrorReward
  have hmean : ∑ x : Fin A, π x * (A_const - c * r₀ x) =
      A_const - c * ∑ x : Fin A, π x * r₀ x := by
    calc
      ∑ x : Fin A, π x * (A_const - c * r₀ x)
        = ∑ x : Fin A, (π x * A_const - c * (π x * r₀ x)) := by
            refine Finset.sum_congr rfl (fun x _ => by ring)
      _ = (∑ x : Fin A, π x) * A_const - c * ∑ x : Fin A, π x * r₀ x := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
      _ = A_const - c * ∑ x : Fin A, π x * r₀ x := by rw [hsum, one_mul]
  rw [hmean]
  ring

lemma policyVar_mirrorReward {A : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (A_const c : ℝ) (r₀ : Fin A → ℝ) :
    policyVar π (mirrorReward A_const c r₀) = c ^ 2 * policyVar π r₀ := by
  unfold policyVar
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [centeredReward_mirrorReward hsum A_const c r₀ a]
  ring

lemma policyStd_mirrorReward {A : ℕ} {π : Fin A → ℝ} (hπ : IsProbVec π)
    (A_const : ℝ) {c : ℝ} (hc : 0 ≤ c) (r₀ : Fin A → ℝ) :
    policyStd π (mirrorReward A_const c r₀) = c * policyStd π r₀ := by
  unfold policyStd
  rw [policyVar_mirrorReward hπ.2 A_const c r₀,
    Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

lemma policyGrad_mirrorReward {A : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (A_const c : ℝ) (r₀ : Fin A → ℝ) (S : Fin A → E) :
    (∑ a : Fin A, (π a * centeredReward π (mirrorReward A_const c r₀) a) • S a) =
      (-c) • (∑ a : Fin A, (π a * centeredReward π r₀ a) • S a) := by
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [centeredReward_mirrorReward hsum A_const c r₀ a, smul_smul]
  congr 1
  ring

/-- Kernel-smoothed population weight `w_δ(σ) = σ⁻¹ φ(δ / σ)`. -/
noncomputable def kernelSmoothWeight (φ : ℝ → ℝ) (δ σ : ℝ) : ℝ :=
  φ (δ / σ) / σ

/-- Balanced (`μ = (1/2, 1/2)`) mirror-family net GRPO drift under kernel weight `w_δ(σ)`,
where prompt `0` has `(σ₀, ∇J₀)` and prompt `1` has `(c σ₀, -c ∇J₀)`. -/
noncomputable def mirrorNetDrift {E : Type*} [AddCommGroup E] [Module ℝ E]
    (G : ℕ) (φ : ℝ → ℝ) (δ σ₀ c : ℝ) (gradJ₀ : E) : E :=
  ((1 / 2 : ℝ) * kappaG G * kernelSmoothWeight φ δ σ₀) • gradJ₀ +
    ((1 / 2 : ℝ) * kappaG G * kernelSmoothWeight φ δ (c * σ₀)) • ((-c) • gradJ₀)

/-- **Exact Mirror-Family Signal Compression Identity** (`proof/12` §12.0, `proof/28` Theorem 28.1(b)):
Under negative-affine mirror reward `r₁ = A - c r₀` (`c > 0`, `σ₀ > 0`), the scale `c` cancels
between `∇J₁ = -c ∇J₀` and `σ₁ = c σ₀`, leaving net drift
`m_δ = (1/2) κ_G [φ(δ / σ₀) - φ(δ / (c σ₀))] u₀` where `u₀ = σ₀⁻¹ ∇J₀`. -/
theorem mirrorNetDrift_eq {E : Type*} [AddCommGroup E] [Module ℝ E]
    (G : ℕ) (φ : ℝ → ℝ) (δ : ℝ) {σ₀ c : ℝ} (hσ₀ : σ₀ ≠ 0) (hc : c ≠ 0) (gradJ₀ : E) :
    mirrorNetDrift G φ δ σ₀ c gradJ₀ =
      ((1 / 2 : ℝ) * kappaG G * (φ (δ / σ₀) - φ (δ / (c * σ₀)))) • ((1 / σ₀) • gradJ₀) := by
  unfold mirrorNetDrift kernelSmoothWeight
  rw [smul_smul, smul_smul, ← add_smul]
  congr 1
  let φ0 := φ (δ / σ₀)
  let φ1 := φ (δ / (c * σ₀))
  change (1 / 2 : ℝ) * kappaG G * (φ0 / σ₀) +
      (1 / 2 : ℝ) * kappaG G * (φ1 / (c * σ₀)) * (-c) =
    (1 / 2 : ℝ) * kappaG G * (φ0 - φ1) * (1 / σ₀)
  field_simp [hσ₀, hc]
  ring

/-- At `δ = 0` (in particular with `φ(0) = 1`), the mirror-family net drift cancels identically to `0`. -/
theorem mirrorNetDrift_zero_at_delta_zero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (G : ℕ) (φ : ℝ → ℝ) {σ₀ c : ℝ} (hσ₀ : σ₀ ≠ 0) (hc : c ≠ 0) (gradJ₀ : E) :
    mirrorNetDrift G φ 0 σ₀ c gradJ₀ = 0 := by
  rw [mirrorNetDrift_eq G φ 0 hσ₀ hc gradJ₀]
  simp

/-- Squared sine of the angle between `g` and `m` in a real inner product space:
`sin²∠(g, m) = 1 - ⟪g, m⟫^2 / (‖g‖^2 ‖m‖^2)`. -/
noncomputable def sinSqAngle {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g m : E) : ℝ :=
  1 - ⟪g, m⟫ ^ 2 / (‖g‖ ^ 2 * ‖m‖ ^ 2)

/-- Two-vector Bessel inequality in any real inner product space: if `‖u₁‖ = 1`, `‖u₂‖ = 1`,
and `⟪u₁, u₂⟫ = 0`, then `⟪g, u₁⟫^2 + ⟪g, u₂⟫^2 ≤ ‖g‖^2`. -/
lemma bessel_two_orthonormal {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g u₁ u₂ : E) (hu₁ : ‖u₁‖ = 1) (hu₂ : ‖u₂‖ = 1) (horth : ⟪u₁, u₂⟫ = 0) :
    ⟪g, u₁⟫ ^ 2 + ⟪g, u₂⟫ ^ 2 ≤ ‖g‖ ^ 2 := by
  have hnonneg : 0 ≤ ‖g - ⟪g, u₁⟫ • u₁ - ⟪g, u₂⟫ • u₂‖ ^ 2 := sq_nonneg _
  have hu₁_self : ⟪u₁, u₁⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hu₁, one_pow]
  have hu₂_self : ⟪u₂, u₂⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hu₂, one_pow]
  have horth' : ⟪u₂, u₁⟫ = 0 := by rw [real_inner_comm, horth]
  rw [← real_inner_self_eq_norm_sq] at hnonneg
  simp only [inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
    RCLike.conj_to_real, hu₁_self, hu₂_self, horth, horth', mul_one, mul_zero, sub_zero] at hnonneg
  have hgu₁ : ⟪u₁, g⟫ = ⟪g, u₁⟫ := real_inner_comm g u₁
  have hgu₂ : ⟪u₂, g⟫ = ⟪g, u₂⟫ := real_inner_comm g u₂
  rw [hgu₁, hgu₂, real_inner_self_eq_norm_sq] at hnonneg
  nlinarith

/-- **Orthogonal Directional Angular Resolution Lower Bound** (`proof/12` Theorem 12.2(c),
`proof/28` Theorem 28.1(b)):
For any `g ≠ 0`, `m ≠ 0`, and unit vector `e_perp ⊥ m`,
`sin²∠(g, m) ≥ ⟪g - m, e_perp⟫^2 / ‖g‖^2`. -/
theorem sinSqAngle_ge_orth_proj {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g m e_perp : E} (hg : g ≠ 0) (hm : m ≠ 0)
    (horth : ⟪m, e_perp⟫ = 0) (he : ‖e_perp‖ = 1) :
    ⟪g - m, e_perp⟫ ^ 2 / ‖g‖ ^ 2 ≤ sinSqAngle g m := by
  have hg_pos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  have hm_pos : 0 < ‖m‖ := norm_pos_iff.mpr hm
  let u₁ : E := (1 / ‖m‖) • m
  have hu₁ : ‖u₁‖ = 1 := by
    simp [u₁, norm_smul, ne_of_gt hm_pos]
  have hu₁_orth : ⟪u₁, e_perp⟫ = 0 := by
    simp [u₁, inner_smul_left, horth]
  have hbessel := bessel_two_orthonormal g u₁ e_perp hu₁ he hu₁_orth
  have hgu₁ : ⟪g, u₁⟫ ^ 2 = ⟪g, m⟫ ^ 2 / ‖m‖ ^ 2 := by
    simp only [u₁, inner_smul_right]
    field_simp [ne_of_gt hm_pos]
  have hge_perp : ⟪g, e_perp⟫ = ⟪g - m, e_perp⟫ := by
    rw [inner_sub_left, horth, sub_zero]
  rw [hgu₁, hge_perp] at hbessel
  unfold sinSqAngle
  have hg2_pos : 0 < ‖g‖ ^ 2 := sq_pos_of_pos hg_pos
  have hm2_pos : 0 < ‖m‖ ^ 2 := sq_pos_of_pos hm_pos
  have hmul := mul_le_mul_of_nonneg_right hbessel (le_of_lt hm2_pos)
  have hsimp : (⟪g, m⟫ ^ 2 / ‖m‖ ^ 2 + ⟪g - m, e_perp⟫ ^ 2) * ‖m‖ ^ 2 =
      ⟪g, m⟫ ^ 2 + ⟪g - m, e_perp⟫ ^ 2 * ‖m‖ ^ 2 := by
    field_simp [ne_of_gt hm2_pos]
  rw [hsimp] at hmul
  rw [le_sub_iff_add_le]
  have htarget : ⟪g - m, e_perp⟫ ^ 2 / ‖g‖ ^ 2 + ⟪g, m⟫ ^ 2 / (‖g‖ ^ 2 * ‖m‖ ^ 2) =
      (⟪g - m, e_perp⟫ ^ 2 * ‖m‖ ^ 2 + ⟪g, m⟫ ^ 2) / (‖g‖ ^ 2 * ‖m‖ ^ 2) := by
    field_simp [ne_of_gt hg2_pos, ne_of_gt hm2_pos]
  rw [htarget, div_le_one (mul_pos hg2_pos hm2_pos)]
  linarith

/-- On the bounded-norm event `‖ḡ_N‖ ≤ 2 ‖m_δ‖`, if `⟪ḡ_N - m_δ, e_perp⟫^2 ≥ σ_perp_sq`,
then `sin²∠(ḡ_N, m_δ) ≥ σ_perp_sq / (4 ‖m_δ‖^2)`. -/
theorem sinSqAngle_ge_quarter_of_orth_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g m e_perp : E} {σ_perp_sq : ℝ}
    (hm : m ≠ 0) (horth : ⟪m, e_perp⟫ = 0) (he : ‖e_perp‖ = 1)
    (hnorm : ‖g‖ ≤ 2 * ‖m‖) (hproj : σ_perp_sq ≤ ⟪g - m, e_perp⟫ ^ 2)
    (hσ : 0 < σ_perp_sq) :
    σ_perp_sq / (4 * ‖m‖ ^ 2) ≤ sinSqAngle g m := by
  have hm_pos : 0 < ‖m‖ := norm_pos_iff.mpr hm
  have hg : g ≠ 0 := by
    intro hg0
    rw [hg0, zero_sub, inner_neg_left, horth, neg_zero, zero_pow two_ne_zero] at hproj
    linarith
  have hg_pos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  have h1 := sinSqAngle_ge_orth_proj hg hm horth he
  have hg_sq : ‖g‖ ^ 2 ≤ 4 * ‖m‖ ^ 2 := by
    have := pow_le_pow_left₀ (norm_nonneg g) hnorm 2
    linarith
  calc
    σ_perp_sq / (4 * ‖m‖ ^ 2)
      ≤ ⟪g - m, e_perp⟫ ^ 2 / (4 * ‖m‖ ^ 2) :=
        div_le_div_of_nonneg_right hproj (by positivity)
    _ ≤ ⟪g - m, e_perp⟫ ^ 2 / ‖g‖ ^ 2 :=
        div_le_div_of_nonneg_left (sq_nonneg _) (sq_pos_of_pos hg_pos) hg_sq
    _ ≤ sinSqAngle g m := h1

/-- Non-negativity of `sinSqAngle g m` by Cauchy–Schwarz (`⟪g, m⟫^2 ≤ ‖g‖^2 ‖m‖^2`). -/
lemma sinSqAngle_nonneg {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g m : E) : 0 ≤ sinSqAngle g m := by
  unfold sinSqAngle
  by_cases h0 : ‖g‖ ^ 2 * ‖m‖ ^ 2 = 0
  · simp [h0]
  · have hpos : 0 < ‖g‖ ^ 2 * ‖m‖ ^ 2 :=
      lt_of_le_of_ne (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (Ne.symm h0)
    rw [sub_nonneg, div_le_one hpos]
    have hcs : |⟪g, m⟫| ≤ ‖g‖ * ‖m‖ := abs_real_inner_le_norm g m
    have hcs2 := pow_le_pow_left₀ (abs_nonneg _) hcs 2
    simpa [sq_abs, mul_pow] using hcs2

/-- **Expectation Tail-Truncation Angular Resolution Lower Bound** (`proof/12` Theorem 12.2(c)):
On a probability space `(Ω, μ)`, setting `E_good = {ω | ‖ĝ(ω)‖ ≤ 2 ‖m‖}`,
`𝔼[sin²∠(ĝ, m)] ≥ (𝔼[⟪ĝ - m, e_perp⟫^2] - ∫_{E_goodᶜ} ⟪ĝ - m, e_perp⟫^2 dμ) / (4 ‖m‖^2)`. -/
theorem expected_sinSqAngle_tail_truncation_lb
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g_hat : Ω → E) {m e_perp : E} (hm : m ≠ 0)
    (horth : ⟪m, e_perp⟫ = 0) (he : ‖e_perp‖ = 1)
    (hE_meas : MeasurableSet {ω : Ω | ‖g_hat ω‖ ≤ 2 * ‖m‖})
    (hsin_int : Integrable (fun ω => sinSqAngle (g_hat ω) m) μ)
    (hxi_int : Integrable (fun ω => ⟪g_hat ω - m, e_perp⟫ ^ 2) μ) :
    ((∫ ω, ⟪g_hat ω - m, e_perp⟫ ^ 2 ∂μ) -
        ∫ ω in {ω : Ω | ‖g_hat ω‖ ≤ 2 * ‖m‖}ᶜ, ⟪g_hat ω - m, e_perp⟫ ^ 2 ∂μ) /
      (4 * ‖m‖ ^ 2) ≤
      ∫ ω, sinSqAngle (g_hat ω) m ∂μ := by
  let S_good : Set Ω := {ω : Ω | ‖g_hat ω‖ ≤ 2 * ‖m‖}
  have hm_pos : 0 < ‖m‖ := norm_pos_iff.mpr hm
  have hpt : ∀ ω, (S_good.indicator (fun ω => ⟪g_hat ω - m, e_perp⟫ ^ 2) ω) / (4 * ‖m‖ ^ 2) ≤
      sinSqAngle (g_hat ω) m := by
    intro ω
    by_cases hω : ω ∈ S_good
    · rw [Set.indicator_of_mem hω]
      by_cases hxi0 : ⟪g_hat ω - m, e_perp⟫ ^ 2 = 0
      · rw [hxi0, zero_div]
        exact sinSqAngle_nonneg (g_hat ω) m
      · have hxi_pos : 0 < ⟪g_hat ω - m, e_perp⟫ ^ 2 :=
          lt_of_le_of_ne (sq_nonneg _) (Ne.symm hxi0)
        exact sinSqAngle_ge_quarter_of_orth_sq hm horth he hω le_rfl hxi_pos
    · rw [Set.indicator_of_notMem hω, zero_div]
      exact sinSqAngle_nonneg (g_hat ω) m
  have hind_int : Integrable
      (fun ω => (S_good.indicator (fun ω => ⟪g_hat ω - m, e_perp⟫ ^ 2) ω) / (4 * ‖m‖ ^ 2)) μ :=
    (hxi_int.indicator hE_meas).div_const (4 * ‖m‖ ^ 2)
  have hmono := integral_mono hind_int hsin_int hpt
  rw [integral_div, integral_indicator hE_meas] at hmono
  have hsplit := integral_add_compl hE_meas hxi_int
  have hgood_eq : ∫ ω in S_good, ⟪g_hat ω - m, e_perp⟫ ^ 2 ∂μ =
      (∫ ω, ⟪g_hat ω - m, e_perp⟫ ^ 2 ∂μ) -
        ∫ ω in S_goodᶜ, ⟪g_hat ω - m, e_perp⟫ ^ 2 ∂μ := by
    linarith
  rwa [hgood_eq] at hmono

/-- **Matching Angular Resolution Upper Bound** (`proof/12` Theorem 12.2(d), `proof/28` Theorem 28.1(b)):
For any `g ≠ 0` and `m ≠ 0`, `sin²∠(g, m) ≤ ‖g - m‖^2 / ‖m‖^2`. -/
theorem sinSqAngle_le_err_sq_div_norm_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g m : E} (hg : g ≠ 0) (hm : m ≠ 0) :
    sinSqAngle g m ≤ ‖g - m‖ ^ 2 / ‖m‖ ^ 2 := by
  have hg2_pos : 0 < ‖g‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hg)
  have hm2_pos : 0 < ‖m‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hm)
  unfold sinSqAngle
  rw [sub_le_iff_le_add]
  have htarget : ‖g - m‖ ^ 2 / ‖m‖ ^ 2 + ⟪g, m⟫ ^ 2 / (‖g‖ ^ 2 * ‖m‖ ^ 2) =
      (‖g - m‖ ^ 2 * ‖g‖ ^ 2 + ⟪g, m⟫ ^ 2) / (‖g‖ ^ 2 * ‖m‖ ^ 2) := by
    field_simp [ne_of_gt hg2_pos, ne_of_gt hm2_pos]
  rw [htarget, one_le_div (mul_pos hg2_pos hm2_pos), norm_sub_sq_real]
  nlinarith [sq_nonneg (‖g‖ ^ 2 - ⟪g, m⟫)]

/-- Expected single-step objective change under the local `L`-smooth quadratic model:
`𝔼[J_{n+1} - J_n] = η ‖m‖^2 - (η^2 L / 2) (‖m‖^2 + tr Σ / G)`. -/
noncomputable def quadExpectedProgress (norm_m_sq L trSigma G η : ℝ) : ℝ :=
  η * norm_m_sq - (η ^ 2 * L / 2) * (norm_m_sq + trSigma / G)

/-- Critical step-size ceiling `η_max = 2 ‖m‖^2 / (L (‖m‖^2 + tr Σ / G))`
(`proof/16` Proposition 16.2(1), `proof/28` Theorem 28.1(b)). -/
noncomputable def etaMax (norm_m_sq L trSigma G : ℝ) : ℝ :=
  2 * norm_m_sq / (L * (norm_m_sq + trSigma / G))

lemma quadExpectedProgress_factor {norm_m_sq L trSigma G : ℝ} (η : ℝ)
    (hL : L ≠ 0) (hdenom : norm_m_sq + trSigma / G ≠ 0) :
    quadExpectedProgress norm_m_sq L trSigma G η =
      (L * (norm_m_sq + trSigma / G) / 2) * η * (etaMax norm_m_sq L trSigma G - η) := by
  unfold quadExpectedProgress etaMax
  field_simp [hL, hdenom]

/-- **Proposition 16.2 / Theorem 28.1(b) (Exact Critical Step-Size Ceiling `η_max`)**:
For `η > 0`, `L > 0`, `‖m‖^2 > 0`, `tr Σ ≥ 0`, and `G > 0`, the expected one-step quadratic
objective progress is non-negative if and only if `η ≤ η_max = 2 ‖m‖^2 / (L (‖m‖^2 + tr Σ / G))`. -/
theorem quadExpectedProgress_nonneg_iff {norm_m_sq L trSigma G η : ℝ}
    (hm : 0 < norm_m_sq) (hL : 0 < L) (htr : 0 ≤ trSigma) (hG : 0 < G) (hη : 0 < η) :
    0 ≤ quadExpectedProgress norm_m_sq L trSigma G η ↔
      η ≤ etaMax norm_m_sq L trSigma G := by
  have hdenom_pos : 0 < norm_m_sq + trSigma / G :=
    add_pos_of_pos_of_nonneg hm (div_nonneg htr (le_of_lt hG))
  have hcoef_pos : 0 < (L * (norm_m_sq + trSigma / G) / 2) * η := by positivity
  rw [quadExpectedProgress_factor η (ne_of_gt hL) (ne_of_gt hdenom_pos)]
  constructor
  · intro h
    have hsub : 0 ≤ etaMax norm_m_sq L trSigma G - η :=
      nonneg_of_mul_nonneg_right h hcoef_pos
    linarith
  · intro h
    exact mul_nonneg (le_of_lt hcoef_pos) (sub_nonneg.mpr h)

/-- Strict single-step expected improvement holds iff `0 < η < η_max`. -/
theorem quadExpectedProgress_pos_iff {norm_m_sq L trSigma G η : ℝ}
    (hm : 0 < norm_m_sq) (hL : 0 < L) (htr : 0 ≤ trSigma) (hG : 0 < G) (hη : 0 < η) :
    0 < quadExpectedProgress norm_m_sq L trSigma G η ↔
      η < etaMax norm_m_sq L trSigma G := by
  have hdenom_pos : 0 < norm_m_sq + trSigma / G :=
    add_pos_of_pos_of_nonneg hm (div_nonneg htr (le_of_lt hG))
  have hcoef_pos : 0 < (L * (norm_m_sq + trSigma / G) / 2) * η := by positivity
  rw [quadExpectedProgress_factor η (ne_of_gt hL) (ne_of_gt hdenom_pos)]
  constructor
  · intro h
    have hsub : 0 < etaMax norm_m_sq L trSigma G - η :=
      pos_of_mul_pos_right h (le_of_lt hcoef_pos)
    linarith
  · intro h
    exact mul_pos hcoef_pos (sub_pos.mpr h)

end MirrorResolutionAndStepCeiling

/-!
## 3. `d`-Dimensional Assouad Hypercube Minimax Lower Bound, Value Suboptimality Separation,
and Global-Std Matching Upper Bound (`proof/28` Theorem 28.2)
-/

section AssouadMinimax

/-! ### 3.1 Hyperbolic-Logarithmic Inequality and Exact Discrete GRPO Single-Step Adjacent KL -/

/-- For all `t ≥ 0`, `t ≤ sinh t`, proved via `deriv (sinh t - t) = cosh t - 1 ≥ 0`. -/
lemma id_le_sinh_of_nonneg {t : ℝ} (ht : 0 ≤ t) : t ≤ Real.sinh t := by
  let h : ℝ → ℝ := fun x => Real.sinh x - x
  have hderiv : ∀ x, HasDerivAt h (Real.cosh x - 1) x := fun x =>
    (Real.hasDerivAt_sinh x).sub (hasDerivAt_id x)
  have hdiff : Differentiable ℝ h := fun x => (hderiv x).differentiableAt
  have hmono : Monotone h := monotone_of_deriv_nonneg hdiff (fun x => by
    rw [(hderiv x).deriv]
    linarith [Real.one_le_cosh x])
  have h0 : h 0 ≤ h t := hmono ht
  simp only [h, Real.sinh_zero, sub_self] at h0
  linarith

/-- Symmetric logarithmic upper bound: `log y ≤ (y - y⁻¹) / 2` for all `y ≥ 1`. -/
theorem log_le_half_sub_inv {y : ℝ} (hy : 1 ≤ y) :
    Real.log y ≤ (y - y⁻¹) / 2 := by
  have hy_pos : 0 < y := lt_of_lt_of_le zero_lt_one hy
  have ht : 0 ≤ Real.log y := Real.log_nonneg hy
  have hsinh := id_le_sinh_of_nonneg ht
  rw [Real.sinh_eq, Real.exp_log hy_pos, Real.exp_neg, Real.exp_log hy_pos] at hsinh
  exact hsinh

/-- **Exact Single-Step Adjacent KL Logarithmic Upper Bound** (`proof/28` Theorem 28.2(a)(i)):
For `γ ∈ [0, 1/2)`, `2γ log((1 + 2γ) / (1 - 2γ)) ≤ 8γ² / (1 - 4γ²)`. -/
theorem two_gamma_mul_log_ratio_le {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ_lt : γ < 1 / 2) :
    2 * γ * Real.log ((1 + 2 * γ) / (1 - 2 * γ)) ≤ 8 * γ ^ 2 / (1 - 4 * γ ^ 2) := by
  have hden1 : 0 < 1 - 2 * γ := by linarith
  have hden2 : 0 < 1 + 2 * γ := by linarith
  have hden_prod : 0 < 1 - 4 * γ ^ 2 := by nlinarith
  let y : ℝ := (1 + 2 * γ) / (1 - 2 * γ)
  have hy1 : 1 ≤ y := by
    unfold y
    rw [one_le_div hden1]
    linarith
  have hlog := log_le_half_sub_inv hy1
  have hy_sub : (y - y⁻¹) / 2 = 4 * γ / (1 - 4 * γ ^ 2) := by
    unfold y
    rw [eq_div_iff (ne_of_gt hden_prod)]
    field_simp [ne_of_gt hden1, ne_of_gt hden2]
    ring
  rw [hy_sub] at hlog
  calc
    2 * γ * Real.log y ≤ 2 * γ * (4 * γ / (1 - 4 * γ ^ 2)) :=
      mul_le_mul_of_nonneg_left hlog (by positivity)
    _ = 8 * γ ^ 2 / (1 - 4 * γ ^ 2) := by ring

/-- Boolean hypercube `{false, true}^d ≃ {-1, +1}^d`. -/
abbrev Hypercube (d : ℕ) := Fin d → Bool

/-- Flip coordinate `j` on the hypercube `Fin d → Bool`. -/
def flipBit {d : ℕ} (j : Fin d) (s : Hypercube d) : Hypercube d :=
  Function.update s j (!s j)

lemma flipBit_involutive {d : ℕ} (j : Fin d) : Function.Involutive (flipBit j) := by
  intro s
  ext k
  unfold flipBit
  by_cases hkj : k = j
  · subst hkj
    simp
  · simp [hkj]

/-- `flipBit j` as an explicit bijection (`Equiv.Perm`) on `Hypercube d`. -/
def flipBitEquiv {d : ℕ} (j : Fin d) : Equiv.Perm (Hypercube d) :=
  (flipBit_involutive j).toPerm (flipBit j)

@[simp]
lemma flipBitEquiv_apply {d : ℕ} (j : Fin d) (s : Hypercube d) :
    flipBitEquiv j s = flipBit j s := by
  simp [flipBitEquiv]

/-- Hamming distance `ρ_H(ŝ, s) = ∑_{j=1}^d 1[ŝ_j ≠ s_j]` valued in `ℝ`. -/
def hammingLoss {d : ℕ} (s_hat s : Hypercube d) : ℝ :=
  ∑ j : Fin d, if s_hat j ≠ s j then (1 : ℝ) else 0

/-- Coarsened atomic observation alphabet of the single-step `δ = 0` per-prompt GRPO oracle at `θ₀ = 0`:
`none` represents the zero gradient (degenerate group `M ∈ {0, G}` of binomial probability `2^{-(G-1)}`),
and `some (j, τ)` represents a non-degenerate gradient direction `±e_j` (`τ = true` for `+e_j`,
`τ = false` for `-e_j`, merging the `1 - 2^{-(G-1)}` non-degenerate binomial mass). -/
abbrev GRPOAtom (d : ℕ) := Option (Fin d × Bool)

/-- Exact atomic probabilities of `P_s^{GRPO}` at `θ₀ = 0` (`proof/28` Theorem 28.2(a)(i)). -/
noncomputable def grpoAtomProb {d : ℕ} (G : ℕ) (γ : ℝ) (s : Hypercube d) : GRPOAtom d → ℝ
  | none => (1 / 2 : ℝ) ^ (G - 1)
  | some (j, τ) =>
      (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) *
        (if τ == s j then (1 / 2 + γ) else (1 / 2 - γ))

lemma grpoAtomProb_nonneg {d : ℕ} (G : ℕ) {γ : ℝ} (hγ0 : 0 ≤ γ) (hγ_le : γ ≤ 1 / 2)
    (s : Hypercube d) (x : GRPOAtom d) :
    0 ≤ grpoAtomProb G γ s x := by
  cases x with
  | none =>
      unfold grpoAtomProb
      positivity
  | some p =>
      rcases p with ⟨j, τ⟩
      unfold grpoAtomProb
      have hpow : (1 / 2 : ℝ) ^ (G - 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      have h1 : 0 ≤ (1 / (d : ℝ)) := by positivity
      have h2 : 0 ≤ 1 - (1 / 2 : ℝ) ^ (G - 1) := by linarith
      have h3 : 0 ≤ (if τ == s j then (1 / 2 + γ) else (1 / 2 - γ)) := by
        split_ifs <;> linarith
      exact mul_nonneg (mul_nonneg h1 h2) h3

lemma grpoAtomProb_sum_eq_one {d : ℕ} (hd : 1 ≤ d) (G : ℕ) (γ : ℝ) (s : Hypercube d) :
    ∑ x : GRPOAtom d, grpoAtomProb G γ s x = 1 := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  rw [Fintype.sum_option, Fintype.sum_prod_type]
  have hinner : ∀ j : Fin d,
      ∑ τ : Bool, grpoAtomProb G γ s (some (j, τ)) =
        (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) := by
    intro j
    rw [Fintype.sum_bool]
    unfold grpoAtomProb
    cases hsj : s j <;> simp [hsj] <;> ring
  simp_rw [hinner]
  unfold grpoAtomProb
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [ne_of_gt hd_pos]
  ring

/-- Discrete Kullback–Leibler divergence `KL(p ‖ q) = ∑_x p(x) log(p(x) / q(x))`. -/
noncomputable def discreteKL {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  ∑ x : α, p x * Real.log (p x / q x)

/-- **Theorem 28.2(a)(i) (Exact Single-Step Adjacent Discrete KL Identity)**:
For any `s : Hypercube d` and coordinate `j : Fin d`,
`KL(P_s^{GRPO} ‖ P_{flip_j(s)}^{GRPO}) = (1/d)(1 - 2^{-(G-1)}) · 2γ log((1 + 2γ) / (1 - 2γ))`. -/
theorem grpo_adjacent_single_step_KL_eq {d : ℕ} (hd : 1 ≤ d) (G : ℕ) {γ : ℝ}
    (hγ_lt : |γ| < 1 / 2) (s : Hypercube d) (j : Fin d) :
    discreteKL (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s)) =
      (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) *
        (2 * γ * Real.log ((1 + 2 * γ) / (1 - 2 * γ))) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have hγ_abs := abs_lt.mp hγ_lt
  have hp_pos : 0 < 1 / 2 + γ := by linarith
  have hm_pos : 0 < 1 / 2 - γ := by linarith
  unfold discreteKL
  rw [Fintype.sum_option, Fintype.sum_prod_type]
  have hnone : grpoAtomProb G γ s none *
      Real.log (grpoAtomProb G γ s none / grpoAtomProb G γ (flipBit j s) none) = 0 := by
    have hpos : 0 < grpoAtomProb G γ s none := by unfold grpoAtomProb; positivity
    rw [show grpoAtomProb G γ (flipBit j s) none = grpoAtomProb G γ s none from rfl,
      div_self (ne_of_gt hpos), Real.log_one, mul_zero]
  rw [hnone, zero_add]
  have hoff : ∀ k : Fin d, k ≠ j →
      ∑ τ : Bool, grpoAtomProb G γ s (some (k, τ)) *
        Real.log (grpoAtomProb G γ s (some (k, τ)) /
          grpoAtomProb G γ (flipBit j s) (some (k, τ))) = 0 := by
    intro k hkj
    refine Finset.sum_eq_zero (fun τ _ => ?_)
    have heq : grpoAtomProb G γ (flipBit j s) (some (k, τ)) =
        grpoAtomProb G γ s (some (k, τ)) := by
      simp [grpoAtomProb, flipBit, hkj]
    rw [heq]
    by_cases hp0 : grpoAtomProb G γ s (some (k, τ)) = 0
    · simp [hp0]
    · rw [div_self hp0, Real.log_one, mul_zero]
  rw [Finset.sum_eq_single j (fun k _ hkj => hoff k hkj) (fun hj => (hj (Finset.mem_univ j)).elim)]
  rw [Fintype.sum_bool]
  simp only [grpoAtomProb]
  by_cases hG1 : (1 - (1 / 2 : ℝ) ^ (G - 1)) = 0
  · rw [hG1]
    simp
  · have hc_ne : (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) ≠ 0 :=
      mul_ne_zero (one_div_ne_zero (ne_of_gt hd_pos)) hG1
    have hflip : (flipBit j s) j = !s j := by simp [flipBit]
    rw [hflip]
    have hlog_inv : Real.log ((1 / 2 - γ) / (1 / 2 + γ)) =
        -Real.log ((1 + 2 * γ) / (1 - 2 * γ)) := by
      have hrat : (1 / 2 - γ) / (1 / 2 + γ) = ((1 + 2 * γ) / (1 - 2 * γ))⁻¹ := by
        field_simp [ne_of_gt hp_pos, ne_of_gt hm_pos]
      rw [hrat, Real.log_inv]
    have hlog_id : Real.log ((1 / 2 + γ) / (1 / 2 - γ)) =
        Real.log ((1 + 2 * γ) / (1 - 2 * γ)) := by
      congr 1
      field_simp [ne_of_gt hp_pos, ne_of_gt hm_pos]
    cases hsj : s j
    · simp only [Bool.not_false, Bool.not_true, beq_self_eq_true,
        Bool.false_beq, Bool.true_beq, Bool.false_eq_true, ↓reduceIte]
      rw [mul_div_mul_left _ _ hc_ne, mul_div_mul_left _ _ hc_ne, hlog_inv, hlog_id]
      ring
    · simp only [Bool.not_true, beq_self_eq_true,
        Bool.false_beq, Bool.true_beq, Bool.false_eq_true, ↓reduceIte]
      rw [mul_div_mul_left _ _ hc_ne, mul_div_mul_left _ _ hc_ne, hlog_inv, hlog_id]
      ring

/-- **Theorem 28.2(a)(i) (Single-Step Adjacent Discrete KL Quadratic Upper Bound)**:
For `d ≥ 1`, `G ≥ 1`, and `γ ∈ [0, 1/2)`,
`KL(P_s^{GRPO} ‖ P_{flip_j(s)}^{GRPO}) ≤ 8 (1 - 2^{-(G-1)}) γ^2 / (d (1 - 4γ^2))`. -/
theorem grpo_adjacent_single_step_KL_le {d : ℕ} (hd : 1 ≤ d) (G : ℕ) {γ : ℝ}
    (hγ0 : 0 ≤ γ) (hγ_lt : γ < 1 / 2) (s : Hypercube d) (j : Fin d) :
    discreteKL (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s)) ≤
      8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2)) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have h1m4 : 0 < 1 - 4 * γ ^ 2 := by nlinarith
  have hγ_abs : |γ| < 1 / 2 := by rw [abs_of_nonneg hγ0]; exact hγ_lt
  rw [grpo_adjacent_single_step_KL_eq hd G hγ_abs s j]
  have hpow : (1 / 2 : ℝ) ^ (G - 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hcoef : 0 ≤ (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) :=
    mul_nonneg (by positivity) (by linarith)
  have hlog := two_gamma_mul_log_ratio_le hγ0 hγ_lt
  calc
    (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) *
        (2 * γ * Real.log ((1 + 2 * γ) / (1 - 2 * γ)))
      ≤ (1 / (d : ℝ)) * (1 - (1 / 2 : ℝ) ^ (G - 1)) *
          (8 * γ ^ 2 / (1 - 4 * γ ^ 2)) :=
        mul_le_mul_of_nonneg_left hlog hcoef
    _ = 8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2)) := by
        field_simp [ne_of_gt hd_pos, ne_of_gt h1m4]

/-! ### 3.2 First-Principles Formalization of Assouad's Hypercube Lemma -/

/-- A randomized decision rule `Q : X → Hypercube d → ℝ` mapping each observation `x : X`
to a probability distribution over `Hypercube d`. -/
def IsRandEstimator {X : Type*} {d : ℕ} (Q : X → Hypercube d → ℝ) : Prop :=
  (∀ x s_hat, 0 ≤ Q x s_hat) ∧ (∀ x, ∑ s_hat : Hypercube d, Q x s_hat = 1)

/-- Canonical embedding of a deterministic estimator `ŝ : X → Hypercube d` as a randomized rule. -/
def detToRand {X : Type*} {d : ℕ} (s_hat : X → Hypercube d) : X → Hypercube d → ℝ :=
  fun x s' => if s' = s_hat x then 1 else 0

lemma isRandEstimator_detToRand {X : Type*} {d : ℕ} (s_hat : X → Hypercube d) :
    IsRandEstimator (detToRand s_hat) := by
  refine ⟨fun x s' => ?_, fun x => ?_⟩
  · unfold detToRand; split_ifs <;> norm_num
  · unfold detToRand; simp

/-- Pointwise conditional expected Hamming loss of randomized rule `Q` given observation `x`
when the true hypercube vertex is `s`. -/
def condHammingLoss {X : Type*} {d : ℕ} (Q : X → Hypercube d → ℝ) (x : X) (s : Hypercube d) : ℝ :=
  ∑ s_hat : Hypercube d, Q x s_hat * hammingLoss s_hat s

lemma condHammingLoss_detToRand {X : Type*} {d : ℕ} (s_hat : X → Hypercube d)
    (x : X) (s : Hypercube d) :
    condHammingLoss (detToRand s_hat) x s = hammingLoss (s_hat x) s := by
  unfold condHammingLoss detToRand
  simp

/-- Marginal probability that randomized rule `Q` predicts `true` on coordinate `j` given `x`. -/
def randCoordProbTrue {X : Type*} {d : ℕ} (Q : X → Hypercube d → ℝ) (j : Fin d) (x : X) : ℝ :=
  ∑ s_hat : Hypercube d, if s_hat j = true then Q x s_hat else 0

lemma randCoordProbTrue_mem_Icc {X : Type*} {d : ℕ} {Q : X → Hypercube d → ℝ}
    (hQ : IsRandEstimator Q) (j : Fin d) (x : X) :
    0 ≤ randCoordProbTrue Q j x ∧ randCoordProbTrue Q j x ≤ 1 := by
  unfold randCoordProbTrue
  constructor
  · exact Finset.sum_nonneg (fun s_hat _ => by split_ifs; exact hQ.1 x s_hat; exact le_rfl)
  · calc
      (∑ s_hat : Hypercube d, if s_hat j = true then Q x s_hat else 0)
        ≤ ∑ s_hat : Hypercube d, Q x s_hat :=
          Finset.sum_le_sum (fun s_hat _ => by split_ifs; exact le_rfl; exact hQ.1 x s_hat)
      _ = 1 := hQ.2 x

/-- Coordinate decomposition of `condHammingLoss`:
`condHammingLoss Q x s = ∑_j (if s j = true then 1 - ψ_j(x) else ψ_j(x))`. -/
lemma condHammingLoss_eq_sum_coord {X : Type*} {d : ℕ} {Q : X → Hypercube d → ℝ}
    (hQ : IsRandEstimator Q) (x : X) (s : Hypercube d) :
    condHammingLoss Q x s =
      ∑ j : Fin d, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) := by
  unfold condHammingLoss hammingLoss
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  unfold randCoordProbTrue
  cases hsj : s j
  · simp only [Bool.false_eq_true, ↓reduceIte]
    refine Finset.sum_congr rfl (fun s_hat _ => ?_)
    cases s_hat j <;> simp
  · simp only [↓reduceIte]
    have h1 : 1 - (∑ s_hat : Hypercube d, if s_hat j = true then Q x s_hat else 0) =
        ∑ s_hat : Hypercube d, (Q x s_hat - if s_hat j = true then Q x s_hat else 0) := by
      rw [Finset.sum_sub_distrib, hQ.2 x]
    rw [h1]
    refine Finset.sum_congr rfl (fun s_hat _ => ?_)
    cases s_hat j <;> simp

/-- Two-point Neyman–Pearson / Le Cam pointwise lower bound: for any `ψ ∈ [0, 1]` and `a, b ∈ ℝ`,
`(1 - ψ) a + ψ b ≥ (a + b - |a - b|) / 2`. -/
lemma two_point_test_pointwise_lb {ψ a b : ℝ} (hψ0 : 0 ≤ ψ) (hψ1 : ψ ≤ 1) :
    (a + b - |a - b|) / 2 ≤ (1 - ψ) * a + ψ * b := by
  by_cases hab : a ≤ b
  · have habs : |a - b| = b - a := by
      rw [abs_of_nonpos (by linarith)]
      ring
    rw [habs]
    nlinarith
  · have habs : |a - b| = a - b := abs_of_pos (by linarith)
    rw [habs]
    nlinarith

/-- Total variation distance `TV(p, q) = (1/2) ∫ |p(x) - q(x)| dν(x)` between two `ν`-densities. -/
noncomputable def densityTV {X : Type*} [MeasurableSpace X] (ν : Measure X) (p q : X → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∫ x, |p x - q x| ∂ν

/-- Expected Hamming risk `𝔼_s[ρ_H(ŝ, s)] = ∫ condHammingLoss Q x s · p_s(x) dν(x)` under density `p_s`. -/
noncomputable def densityHammingRisk {X : Type*} [MeasurableSpace X] {d : ℕ}
    (ν : Measure X) (p : Hypercube d → X → ℝ) (Q : X → Hypercube d → ℝ) (s : Hypercube d) : ℝ :=
  ∫ x, condHammingLoss Q x s * p s x ∂ν

/-- **Assouad's Hypercube Lemma (Measure-Theoretic Density Form, Average & Minimax Lower Bound)**:
For any measurable space `(X, ν)`, any density family `{p_s}_{s ∈ {0,1}^d}` (`p_s ≥ 0`, `∫ p_s dν = 1`),
any randomized (or deterministic) estimator `Q`, and any uniform bound `τ_max` on adjacent TV distances
`TV(p_s, p_{flip_j(s)}) ≤ τ_max`, the hypercube-average Hamming risk — and hence the worst-case
risk — is at least `(d / 2) (1 - τ_max)`. -/
theorem assouad_hypercube_density_lb
    {X : Type*} [MeasurableSpace X] (ν : Measure X) {d : ℕ}
    (p : Hypercube d → X → ℝ)
    (_hp_nonneg : ∀ s x, 0 ≤ p s x)
    (hp_int : ∀ s, Integrable (p s) ν)
    (hp_prob : ∀ s, ∫ x, p s x ∂ν = 1)
    (Q : X → Hypercube d → ℝ) (hQ : IsRandEstimator Q)
    (hQ_int : ∀ s s_hat, Integrable (fun x => Q x s_hat * p s x) ν)
    {τ_max : ℝ} (hTV : ∀ (j : Fin d) (s : Hypercube d), densityTV ν (p s) (p (flipBit j s)) ≤ τ_max) :
    ((d : ℝ) / 2) * (1 - τ_max) ≤
        (∑ s : Hypercube d, densityHammingRisk ν p Q s) / ((Fintype.card (Hypercube d) : ℕ) : ℝ) ∧
      ∃ s_star : Hypercube d, ((d : ℝ) / 2) * (1 - τ_max) ≤ densityHammingRisk ν p Q s_star := by
  let cardH : ℝ := ((Fintype.card (Hypercube d) : ℕ) : ℝ)
  have hcard_pos : 0 < cardH := by
    dsimp [cardH]
    exact_mod_cast Fintype.card_pos (α := Hypercube d)
  have hpsi_int : ∀ (j : Fin d) (s : Hypercube d),
      Integrable (fun x =>
        (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x) ν := by
    intro j s
    have htrue_int : Integrable (fun x => randCoordProbTrue Q j x * p s x) ν := by
      unfold randCoordProbTrue
      simp_rw [Finset.sum_mul]
      refine integrable_finsetSum Finset.univ (fun s_hat _ => ?_)
      split_ifs
      · exact hQ_int s s_hat
      · simp
    cases hsj : s j
    · simpa [hsj] using htrue_int
    · simp only [↓reduceIte]
      convert (hp_int s).sub htrue_int using 1
      ext x
      simp only [Pi.sub_apply]
      ring
  have hrisk_decomp : ∀ s : Hypercube d,
      densityHammingRisk ν p Q s =
        ∑ j : Fin d, ∫ x,
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            p s x ∂ν := by
    intro s
    unfold densityHammingRisk
    have hcongr : (fun x => condHammingLoss Q x s * p s x) =
        (fun x => ∑ j : Fin d,
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            p s x) := by
      ext x
      rw [condHammingLoss_eq_sum_coord hQ x s, Finset.sum_mul]
    rw [hcongr, integral_finsetSum Finset.univ (fun j _ => hpsi_int j s)]
  have hpair_lb : ∀ (j : Fin d) (s : Hypercube d),
      1 - τ_max ≤
        (∫ x, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
          p s x ∂ν) +
        (∫ x, (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x
          else randCoordProbTrue Q j x) * p (flipBit j s) x ∂ν) := by
    intro j s
    have hsum_int : Integrable (fun x => p s x + p (flipBit j s) x) ν :=
      (hp_int s).add (hp_int (flipBit j s))
    have habs_int : Integrable (fun x => |p s x - p (flipBit j s) x|) ν :=
      ((hp_int s).sub (hp_int (flipBit j s))).abs
    have hmin_int : Integrable (fun x => (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) / 2) ν :=
      (hsum_int.sub habs_int).div_const 2
    have hpt : ∀ x,
        (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) / 2 ≤
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x +
          (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            p (flipBit j s) x := by
      intro x
      have hψ := randCoordProbTrue_mem_Icc hQ j x
      have hflip : (flipBit j s) j = !s j := by simp [flipBit]
      rw [hflip]
      cases hsj : s j
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false]
        have := two_point_test_pointwise_lb (a := p (flipBit j s) x) (b := p s x) hψ.1 hψ.2
        rw [abs_sub_comm (p (flipBit j s) x) (p s x)] at this
        linarith
      · simp only [↓reduceIte, Bool.not_true, Bool.false_eq_true]
        exact two_point_test_pointwise_lb hψ.1 hψ.2
    have hrhs_int : Integrable (fun x =>
        (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x +
        (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
          p (flipBit j s) x) ν :=
      (hpsi_int j s).add (hpsi_int j (flipBit j s))
    have hint_le : ∫ x, (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) / 2 ∂ν ≤
        (∫ x, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x ∂ν) +
        (∫ x, (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
          p (flipBit j s) x ∂ν) := by
      calc
        ∫ x, (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) / 2 ∂ν
          ≤ ∫ x, ((if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x +
              (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
                p (flipBit j s) x) ∂ν := integral_mono hmin_int hrhs_int hpt
        _ = (∫ x, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * p s x ∂ν) +
            (∫ x, (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
              p (flipBit j s) x ∂ν) := integral_add (hpsi_int j s) (hpsi_int j (flipBit j s))
    have hint_eq : ∫ x, (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) / 2 ∂ν =
        1 - densityTV ν (p s) (p (flipBit j s)) := by
      rw [integral_div]
      have h1 : ∫ x, (p s x + p (flipBit j s) x - |p s x - p (flipBit j s) x|) ∂ν =
          (∫ x, (p s x + p (flipBit j s) x) ∂ν) - ∫ x, |p s x - p (flipBit j s) x| ∂ν :=
        integral_sub hsum_int habs_int
      have h2 : ∫ x, (p s x + p (flipBit j s) x) ∂ν =
          (∫ x, p s x ∂ν) + ∫ x, p (flipBit j s) x ∂ν :=
        integral_add (hp_int s) (hp_int (flipBit j s))
      rw [h1, h2, hp_prob s, hp_prob (flipBit j s)]
      unfold densityTV
      ring
    linarith [hTV j s]
  have hcoord_sum : ∀ j : Fin d,
      cardH * ((1 - τ_max) / 2) ≤
        ∑ s : Hypercube d, ∫ x,
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            p s x ∂ν := by
    intro j
    let f : Hypercube d → ℝ := fun s =>
      ∫ x, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
        p s x ∂ν
    have hbij : ∑ s : Hypercube d, f (flipBit j s) = ∑ s : Hypercube d, f s :=
      Equiv.sum_comp (flipBitEquiv j) f
    have hsum2 : ∑ s : Hypercube d, (1 - τ_max) ≤ ∑ s : Hypercube d, (f s + f (flipBit j s)) :=
      Finset.sum_le_sum (fun s _ => hpair_lb j s)
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.sum_add_distrib, hbij] at hsum2
    dsimp [cardH, f] at hsum2 ⊢
    linarith
  have havg : ((d : ℝ) / 2) * (1 - τ_max) ≤
      (∑ s : Hypercube d, densityHammingRisk ν p Q s) / cardH := by
    rw [le_div_iff₀ hcard_pos]
    simp_rw [hrisk_decomp]
    rw [Finset.sum_comm]
    calc
      ((d : ℝ) / 2) * (1 - τ_max) * cardH
        = ∑ _j : Fin d, cardH * ((1 - τ_max) / 2) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
      _ ≤ ∑ j : Fin d, ∑ s : Hypercube d, ∫ x,
            (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
              p s x ∂ν :=
            Finset.sum_le_sum (fun j _ => hcoord_sum j)
  refine ⟨havg, ?_⟩
  by_contra! hlt
  have hsum_lt : ∑ s : Hypercube d, densityHammingRisk ν p Q s <
      ∑ _s : Hypercube d, ((d : ℝ) / 2) * (1 - τ_max) :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun s _ => hlt s)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hsum_lt
  have hdiv_lt : (∑ s : Hypercube d, densityHammingRisk ν p Q s) / cardH <
      ((d : ℝ) / 2) * (1 - τ_max) := by
    rw [div_lt_iff₀ hcard_pos]
    linarith
  linarith

/-- Discrete total variation distance `TV(p, q) = (1/2) ∑_x |p(x) - q(x)|` on a finite space `X`. -/
noncomputable def discreteTV {X : Type*} [Fintype X] (p q : X → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ x : X, |p x - q x|

/-- Discrete expected Hamming risk `𝔼_s[ρ_H(ŝ, s)] = ∑_x condHammingLoss Q x s · P_s(x)`. -/
noncomputable def discreteHammingRisk {X : Type*} [Fintype X] {d : ℕ}
    (P : Hypercube d → X → ℝ) (Q : X → Hypercube d → ℝ) (s : Hypercube d) : ℝ :=
  ∑ x : X, condHammingLoss Q x s * P s x

/-- **Assouad's Hypercube Lemma (Finite / Discrete Observation Space, Zero Integrability Side-Conditions)**:
For any finite observation space `X`, any probability distribution family `{P_s}_{s ∈ {0,1}^d}`,
and any randomized (or deterministic) decision rule `Q`,
`max_s 𝔼_s[ρ_H(ŝ, s)] ≥ (1 / 2^d) ∑_s 𝔼_s[ρ_H(ŝ, s)] ≥ (d / 2) (1 - max_{j, s} TV(P_s, P_{flip_j(s)}))`. -/
theorem assouad_hypercube_discrete_lb
    {X : Type*} [Fintype X] {d : ℕ}
    (P : Hypercube d → X → ℝ)
    (hP_prob : ∀ s, ∑ x : X, P s x = 1)
    (Q : X → Hypercube d → ℝ) (hQ : IsRandEstimator Q)
    {τ_max : ℝ} (hTV : ∀ (j : Fin d) (s : Hypercube d), discreteTV (P s) (P (flipBit j s)) ≤ τ_max) :
    ((d : ℝ) / 2) * (1 - τ_max) ≤
        (∑ s : Hypercube d, discreteHammingRisk P Q s) / ((Fintype.card (Hypercube d) : ℕ) : ℝ) ∧
      ∃ s_star : Hypercube d, ((d : ℝ) / 2) * (1 - τ_max) ≤ discreteHammingRisk P Q s_star := by
  let cardH : ℝ := ((Fintype.card (Hypercube d) : ℕ) : ℝ)
  have hcard_pos : 0 < cardH := by
    dsimp [cardH]
    exact_mod_cast Fintype.card_pos (α := Hypercube d)
  have hrisk_decomp : ∀ s : Hypercube d,
      discreteHammingRisk P Q s =
        ∑ j : Fin d, ∑ x : X,
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            P s x := by
    intro s
    unfold discreteHammingRisk
    simp_rw [condHammingLoss_eq_sum_coord hQ _ s, Finset.sum_mul]
    rw [Finset.sum_comm]
  have hpair_lb : ∀ (j : Fin d) (s : Hypercube d),
      1 - τ_max ≤
        (∑ x : X, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
          P s x) +
        (∑ x : X, (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x
          else randCoordProbTrue Q j x) * P (flipBit j s) x) := by
    intro j s
    rw [← Finset.sum_add_distrib]
    have hpt : ∀ x : X,
        (P s x + P (flipBit j s) x - |P s x - P (flipBit j s) x|) / 2 ≤
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) * P s x +
          (if (flipBit j s) j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            P (flipBit j s) x := by
      intro x
      have hψ := randCoordProbTrue_mem_Icc hQ j x
      have hflip : (flipBit j s) j = !s j := by simp [flipBit]
      rw [hflip]
      cases hsj : s j
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false]
        have := two_point_test_pointwise_lb (a := P (flipBit j s) x) (b := P s x) hψ.1 hψ.2
        rw [abs_sub_comm (P (flipBit j s) x) (P s x)] at this
        linarith
      · simp only [↓reduceIte, Bool.not_true, Bool.false_eq_true]
        exact two_point_test_pointwise_lb hψ.1 hψ.2
    have hsum_le := Finset.sum_le_sum (s := (Finset.univ : Finset X)) (fun x _ => hpt x)
    have hsum_eq : (∑ x : X, (P s x + P (flipBit j s) x - |P s x - P (flipBit j s) x|) / 2) =
        1 - discreteTV (P s) (P (flipBit j s)) := by
      rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib,
        hP_prob s, hP_prob (flipBit j s)]
      unfold discreteTV
      ring
    linarith [hTV j s]
  have hcoord_sum : ∀ j : Fin d,
      cardH * ((1 - τ_max) / 2) ≤
        ∑ s : Hypercube d, ∑ x : X,
          (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
            P s x := by
    intro j
    let f : Hypercube d → ℝ := fun s =>
      ∑ x : X, (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
        P s x
    have hbij : ∑ s : Hypercube d, f (flipBit j s) = ∑ s : Hypercube d, f s :=
      Equiv.sum_comp (flipBitEquiv j) f
    have hsum2 : ∑ s : Hypercube d, (1 - τ_max) ≤ ∑ s : Hypercube d, (f s + f (flipBit j s)) :=
      Finset.sum_le_sum (fun s _ => hpair_lb j s)
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.sum_add_distrib, hbij] at hsum2
    dsimp [cardH, f] at hsum2 ⊢
    linarith
  have havg : ((d : ℝ) / 2) * (1 - τ_max) ≤
      (∑ s : Hypercube d, discreteHammingRisk P Q s) / cardH := by
    rw [le_div_iff₀ hcard_pos]
    simp_rw [hrisk_decomp]
    rw [Finset.sum_comm]
    calc
      ((d : ℝ) / 2) * (1 - τ_max) * cardH
        = ∑ _j : Fin d, cardH * ((1 - τ_max) / 2) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
      _ ≤ ∑ j : Fin d, ∑ s : Hypercube d, ∑ x : X,
            (if s j = true then 1 - randCoordProbTrue Q j x else randCoordProbTrue Q j x) *
              P s x :=
            Finset.sum_le_sum (fun j _ => hcoord_sum j)
  refine ⟨havg, ?_⟩
  by_contra! hlt
  have hsum_lt : ∑ s : Hypercube d, discreteHammingRisk P Q s <
      ∑ _s : Hypercube d, ((d : ℝ) / 2) * (1 - τ_max) :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun s _ => hlt s)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at hsum_lt
  have hdiv_lt : (∑ s : Hypercube d, discreteHammingRisk P Q s) / cardH <
      ((d : ℝ) / 2) * (1 - τ_max) := by
    rw [div_lt_iff₀ hcard_pos]
    linarith
  linarith

/-! ### 3.3 First-Principles Discrete Pinsker Inequality and `N`-Step Product KL Additivity -/

private lemma hasDerivAt_const_sub_id (c x : ℝ) :
    HasDerivAt (fun y : ℝ => c - y) (-1) x := by
  convert (hasDerivAt_const x c).sub (hasDerivAt_id x) using 1
  · ext y; rfl
  · ring

private lemma two_sq_le_neg_log_one_sub {u : ℝ} (hu0 : 0 < u) (hu1 : u < 1) :
    2 * u ^ 2 ≤ -Real.log (1 - u) := by
  let g : ℝ → ℝ := fun x => -Real.log (1 - x) - 2 * x ^ 2
  have hg_deriv : ∀ x ∈ Set.Icc (0 : ℝ) u,
      HasDerivAt g ((1 / (1 - x)) - 4 * x) x := by
    intro x hx
    have h1mx : 1 - x ≠ 0 := by linarith [hx.2]
    have h1 : HasDerivAt (fun y : ℝ => -Real.log (1 - y)) (1 / (1 - x)) x := by
      convert ((hasDerivAt_const_sub_id 1 x).log h1mx).neg using 1
      ring
    have h2 : HasDerivAt (fun y : ℝ => 2 * y ^ 2) (4 * x) x := by
      convert ((hasDerivAt_pow 2 x).const_mul (2 : ℝ)) using 1
      ring
    exact h1.sub h2
  have hg_mono : MonotoneOn g (Set.Icc 0 u) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := fun x => (1 / (1 - x)) - 4 * x) (convex_Icc 0 u)
      (fun x hx => (hg_deriv x hx).continuousAt.continuousWithinAt)
      (fun x hx => ?_) (fun x hx => ?_)
    · rw [interior_Icc] at hx
      exact (hg_deriv x ⟨le_of_lt hx.1, le_of_lt hx.2⟩).hasDerivWithinAt
    · rw [interior_Icc] at hx
      have hx1 : 0 < 1 - x := by linarith [hx.2]
      have hrew : (1 / (1 - x)) - 4 * x = (1 - 2 * x) ^ 2 / (1 - x) := by
        field_simp [ne_of_gt hx1]
        ring
      rw [hrew]
      positivity
  have h0u := hg_mono ⟨le_rfl, le_of_lt hu0⟩ ⟨le_of_lt hu0, le_rfl⟩ (le_of_lt hu0)
  simp only [g, sub_zero, Real.log_one, neg_zero, ne_eq, OfNat.ofNat_ne_zero,
    not_false_eq_true, zero_pow, mul_zero] at h0u
  linarith

/-- Two-point Bernoulli Pinsker inequality: for `a ∈ [0, 1]` and `b ∈ (0, 1)`,
`2 (a - b)^2 ≤ a log(a / b) + (1 - a) log((1 - a) / (1 - b))`. -/
lemma bernoulli_pinsker {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 < b) (hb1 : b < 1) :
    2 * (a - b) ^ 2 ≤
      (if a = 0 then 0 else a * Real.log (a / b)) +
      (if a = 1 then 0 else (1 - a) * Real.log ((1 - a) / (1 - b))) := by
  have h1mb_pos : 0 < 1 - b := by linarith
  by_cases ha_zero : a = 0
  · subst ha_zero
    simp only [↓reduceIte, zero_ne_one, sub_zero, one_mul, one_div, zero_add, Real.log_inv]
    have h := two_sq_le_neg_log_one_sub hb0 hb1
    linarith
  · by_cases ha_one : a = 1
    · subst ha_one
      simp only [one_ne_zero, ↓reduceIte, one_mul, one_div, add_zero, Real.log_inv]
      have h := two_sq_le_neg_log_one_sub (u := 1 - b) h1mb_pos (by linarith)
      simp only [sub_sub_cancel] at h
      linarith
    · simp only [ha_zero, ha_one, ↓reduceIte]
      have ha_pos : 0 < a := lt_of_le_of_ne ha0 (Ne.symm ha_zero)
      have h1ma_pos : 0 < 1 - a := sub_pos.mpr (lt_of_le_of_ne ha1 ha_one)
      let φ : ℝ → ℝ := fun x =>
        a * Real.log (a / x) + (1 - a) * Real.log ((1 - a) / (1 - x)) - 2 * (a - x) ^ 2
      have hφ_eq : ∀ x ∈ Set.Ioo (0 : ℝ) 1,
          φ x = (a * Real.log a + (1 - a) * Real.log (1 - a)) -
            a * Real.log x - (1 - a) * Real.log (1 - x) - 2 * (a - x) ^ 2 := by
        intro x hx
        have hx1 : 0 < 1 - x := by linarith [hx.2]
        dsimp [φ]
        rw [Real.log_div (ne_of_gt ha_pos) (ne_of_gt hx.1),
          Real.log_div (ne_of_gt h1ma_pos) (ne_of_gt hx1)]
        ring
      have hφ_deriv : ∀ x ∈ Set.Ioo (0 : ℝ) 1,
          HasDerivAt φ ((x - a) * (1 - 2 * x) ^ 2 / (x * (1 - x))) x := by
        intro x hx
        have hx0 : x ≠ 0 := ne_of_gt hx.1
        have hx1_pos : 0 < 1 - x := by linarith [hx.2]
        have hx1 : 1 - x ≠ 0 := ne_of_gt hx1_pos
        let ψ : ℝ → ℝ := fun y =>
          (a * Real.log a + (1 - a) * Real.log (1 - a)) -
            a * Real.log y - (1 - a) * Real.log (1 - y) - 2 * (a - y) ^ 2
        have hψ_deriv : HasDerivAt ψ ((x - a) * (1 - 2 * x) ^ 2 / (x * (1 - x))) x := by
          have hd1 : HasDerivAt (fun y : ℝ => a * Real.log y) (a / x) x := by
            convert (Real.hasDerivAt_log hx0).const_mul a using 1
            ring
          have hd2 : HasDerivAt (fun y : ℝ => (1 - a) * Real.log (1 - y)) (-(1 - a) / (1 - x)) x := by
            convert ((hasDerivAt_const_sub_id 1 x).log hx1).const_mul (1 - a) using 1
            ring
          have hd3 : HasDerivAt (fun y : ℝ => 2 * (a - y) ^ 2) (-4 * (a - x)) x := by
            convert (((hasDerivAt_const_sub_id a x).pow 2).const_mul 2) using 1
            ring
          have hconst := hasDerivAt_const x (a * Real.log a + (1 - a) * Real.log (1 - a))
          convert ((hconst.sub hd1).sub hd2).sub hd3 using 1
          field_simp [hx0, hx1]
          ring
        refine hψ_deriv.congr_of_eventuallyEq ?_
        filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy
        exact hφ_eq y hy
      have hφ_a : φ a = 0 := by
        dsimp [φ]
        rw [div_self (ne_of_gt ha_pos), div_self (ne_of_gt h1ma_pos), Real.log_one]
        ring
      by_cases hba : a ≤ b
      · have hmono : MonotoneOn φ (Set.Icc a b) := by
          refine monotoneOn_of_hasDerivWithinAt_nonneg (f' := fun x => (x - a) * (1 - 2 * x) ^ 2 / (x * (1 - x))) (convex_Icc a b)
            (fun x hx => (hφ_deriv x ⟨lt_of_lt_of_le ha_pos hx.1, lt_of_le_of_lt hx.2 hb1⟩).continuousAt.continuousWithinAt)
            (fun x hx => ?_) (fun x hx => ?_)
          · rw [interior_Icc] at hx
            exact (hφ_deriv x ⟨lt_trans ha_pos hx.1, lt_trans hx.2 hb1⟩).hasDerivWithinAt
          · rw [interior_Icc] at hx
            have hx_pos : 0 < x := lt_trans ha_pos hx.1
            have hx1_pos : 0 < 1 - x := by linarith [hx.2]
            have hxa : 0 ≤ x - a := by linarith [hx.1]
            positivity
        have h := hmono ⟨le_rfl, hba⟩ ⟨hba, le_rfl⟩ hba
        rw [hφ_a] at h
        dsimp [φ] at h
        linarith
      · have hba_lt : b < a := lt_of_not_ge hba
        have ha_lt1 : a < 1 := lt_of_le_of_ne ha1 ha_one
        have hanti : AntitoneOn φ (Set.Icc b a) := by
          refine antitoneOn_of_hasDerivWithinAt_nonpos (f' := fun x => (x - a) * (1 - 2 * x) ^ 2 / (x * (1 - x))) (convex_Icc b a)
            (fun x hx => (hφ_deriv x ⟨lt_of_lt_of_le hb0 hx.1, lt_of_le_of_lt hx.2 ha_lt1⟩).continuousAt.continuousWithinAt)
            (fun x hx => ?_) (fun x hx => ?_)
          · rw [interior_Icc] at hx
            exact (hφ_deriv x ⟨lt_trans hb0 hx.1, lt_trans hx.2 ha_lt1⟩).hasDerivWithinAt
          · rw [interior_Icc] at hx
            have hx_pos : 0 < x := lt_trans hb0 hx.1
            have hx1_pos : 0 < 1 - x := by linarith [hx.2]
            have hxa : x - a ≤ 0 := by linarith [hx.2]
            exact div_nonpos_of_nonpos_of_nonneg
              (mul_nonpos_of_nonpos_of_nonneg hxa (sq_nonneg _)) (by positivity)
        have h := hanti ⟨le_rfl, le_of_lt hba_lt⟩ ⟨le_of_lt hba_lt, le_rfl⟩ (le_of_lt hba_lt)
        rw [hφ_a] at h
        dsimp [φ] at h
        linarith

/-- Log-sum inequality on a finite set `S`:
if `u_i ≥ 0`, `v_i > 0` on `S`, then
`(∑_{i ∈ S} u_i) log((∑_{i ∈ S} u_i) / (∑_{i ∈ S} v_i)) ≤ ∑_{i ∈ S} u_i log(u_i / v_i)`. -/
lemma finset_log_sum_ineq {α : Type*} (S : Finset α) (u v : α → ℝ)
    (hu : ∀ i ∈ S, 0 ≤ u i) (hv : ∀ i ∈ S, 0 < v i) :
    (if ∑ i ∈ S, u i = 0 then 0
      else (∑ i ∈ S, u i) * Real.log ((∑ i ∈ S, u i) / (∑ i ∈ S, v i))) ≤
      ∑ i ∈ S, u i * Real.log (u i / v i) := by
  let U := ∑ i ∈ S, u i
  let V := ∑ i ∈ S, v i
  split_ifs with hU0
  · refine Finset.sum_nonneg (fun i hi => ?_)
    have hui0 : u i = 0 :=
      le_antisymm ((Finset.single_le_sum hu hi).trans (le_of_eq hU0)) (hu i hi)
    simp [hui0]
  · have hU_nonneg : 0 ≤ U := Finset.sum_nonneg hu
    have hU_pos : 0 < U := lt_of_le_of_ne hU_nonneg (Ne.symm hU0)
    have hS_ne : S.Nonempty := by
      by_contra hne
      rw [Finset.not_nonempty_iff_eq_empty] at hne
      simp [hne] at hU0
    have hV_pos : 0 < V := Finset.sum_pos hv hS_ne
    have hterm : ∀ i ∈ S, u i * Real.log (U / V) - u i * Real.log (u i / v i) ≤
        (U / V) * v i - u i := by
      intro i hi
      by_cases hui0 : u i = 0
      · simp only [hui0, zero_mul, sub_zero]
        exact mul_nonneg (le_of_lt (div_pos hU_pos hV_pos)) (le_of_lt (hv i hi))
      · have hui_pos : 0 < u i := lt_of_le_of_ne (hu i hi) (Ne.symm hui0)
        have hvi_pos : 0 < v i := hv i hi
        have hrat_pos : 0 < (U * v i) / (V * u i) := by positivity
        have hlog := Real.log_le_sub_one_of_pos hrat_pos
        have hlog_eq : Real.log ((U * v i) / (V * u i)) =
            Real.log (U / V) - Real.log (u i / v i) := by
          have : (U * v i) / (V * u i) = (U / V) / (u i / v i) := by
            field_simp [ne_of_gt hV_pos, ne_of_gt hui_pos, ne_of_gt hvi_pos]
          rw [this, Real.log_div (ne_of_gt (div_pos hU_pos hV_pos))
            (ne_of_gt (div_pos hui_pos hvi_pos))]
        rw [hlog_eq] at hlog
        have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hui_pos)
        calc
          u i * Real.log (U / V) - u i * Real.log (u i / v i)
            = u i * (Real.log (U / V) - Real.log (u i / v i)) := by ring
          _ ≤ u i * ((U * v i) / (V * u i) - 1) := hmul
          _ = (U / V) * v i - u i := by
              field_simp [ne_of_gt hV_pos, ne_of_gt hui_pos]
    have hsum := Finset.sum_le_sum hterm
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
    have hrhs : (U / V) * V - U = 0 := by
      rw [div_mul_cancel₀ U (ne_of_gt hV_pos), sub_self]
    dsimp [U, V] at hrhs hsum ⊢
    linarith

/-- **Discrete Pinsker's Inequality** (proved from first principles):
For any finite alphabet `α` and probability distributions `p, q : α → ℝ` with `p ≥ 0`, `q > 0`,
`∑ p = 1`, `∑ q = 1`, we have `TV(p, q) ≤ √((1/2) KL(p ‖ q))`. -/
theorem discrete_pinsker {α : Type*} [Fintype α] [DecidableEq α]
    (p q : α → ℝ)
    (hp_nonneg : ∀ x, 0 ≤ p x) (hp_sum : ∑ x, p x = 1)
    (hq_pos : ∀ x, 0 < q x) (hq_sum : ∑ x, q x = 1) :
    discreteTV p q ≤ Real.sqrt ((1 / 2 : ℝ) * discreteKL p q) := by
  let A : Finset α := Finset.univ.filter (fun x => q x ≤ p x)
  let Ac : Finset α := Finset.univ.filter (fun x => ¬(q x ≤ p x))
  have hdisj : Disjoint A Ac :=
    Finset.disjoint_filter.mpr (fun _ _ h1 h2 => h2 h1)
  have hunion : A ∪ Ac = Finset.univ := by
    ext x
    simp only [A, Ac, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
    exact em (q x ≤ p x)
  by_cases hA_empty : A = ∅
  · have hlt : ∀ x, p x < q x := by
      intro x
      have hx : x ∉ A := by simp [hA_empty]
      simp only [A, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hx
      exact hx
    have hne : (Finset.univ : Finset α).Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      simp [hempty] at hp_sum
    have := Finset.sum_lt_sum_of_nonempty hne (fun x _ => hlt x)
    linarith
  · by_cases hAc_empty : Ac = ∅
    · have hge : ∀ x, q x ≤ p x := by
        intro x
        have hx : x ∉ Ac := by simp [hAc_empty]
        simp only [Ac, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hx
        exact hx
      have heq : ∀ x, p x = q x := by
        intro x
        by_contra hne_x
        have hstrict : q x < p x := lt_of_le_of_ne (hge x) (Ne.symm hne_x)
        have hsum_lt : ∑ y, q y < ∑ y, p y :=
          Finset.sum_lt_sum (fun y _ => hge y) ⟨x, Finset.mem_univ x, hstrict⟩
        linarith
      have hTV0 : discreteTV p q = 0 := by
        unfold discreteTV
        simp [heq]
      rw [hTV0]
      exact Real.sqrt_nonneg _
    · have hA_ne : A.Nonempty := Finset.nonempty_iff_ne_empty.mpr hA_empty
      have hAc_ne : Ac.Nonempty := Finset.nonempty_iff_ne_empty.mpr hAc_empty
      let a := ∑ x ∈ A, p x
      let b := ∑ x ∈ A, q x
      have ha_compl : ∑ x ∈ Ac, p x = 1 - a := by
        have := Finset.sum_union hdisj (f := p)
        rw [hunion, hp_sum] at this
        dsimp [a]
        linarith
      have hb_compl : ∑ x ∈ Ac, q x = 1 - b := by
        have := Finset.sum_union hdisj (f := q)
        rw [hunion, hq_sum] at this
        dsimp [b]
        linarith
      have hb0 : 0 < b := Finset.sum_pos (fun x _ => hq_pos x) hA_ne
      have h1mb_pos : 0 < 1 - b := by
        rw [← hb_compl]
        exact Finset.sum_pos (fun x _ => hq_pos x) hAc_ne
      have hb1 : b < 1 := by linarith
      have ha0 : 0 ≤ a := Finset.sum_nonneg (fun x _ => hp_nonneg x)
      have ha1 : a ≤ 1 := by
        have : 0 ≤ 1 - a := by
          rw [← ha_compl]
          exact Finset.sum_nonneg (fun x _ => hp_nonneg x)
        linarith
      have hTV_eq : discreteTV p q = a - b := by
        unfold discreteTV
        rw [← hunion, Finset.sum_union hdisj]
        have hA_abs : ∑ x ∈ A, |p x - q x| = a - b := by
          calc
            ∑ x ∈ A, |p x - q x| = ∑ x ∈ A, (p x - q x) := by
              refine Finset.sum_congr rfl (fun x hx => ?_)
              simp only [A, Finset.mem_filter, Finset.mem_univ, true_and] at hx
              exact abs_of_nonneg (sub_nonneg.mpr hx)
            _ = a - b := Finset.sum_sub_distrib _ _
        have hAc_abs : ∑ x ∈ Ac, |p x - q x| = a - b := by
          calc
            ∑ x ∈ Ac, |p x - q x| = ∑ x ∈ Ac, (q x - p x) := by
              refine Finset.sum_congr rfl (fun x hx => ?_)
              simp only [Ac, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hx
              rw [abs_of_neg (sub_neg.mpr hx), neg_sub]
            _ = (1 - b) - (1 - a) := by rw [Finset.sum_sub_distrib, hb_compl, ha_compl]
            _ = a - b := by ring
        rw [hA_abs, hAc_abs]
        ring
      have hTV_nonneg : 0 ≤ discreteTV p q :=
        mul_nonneg (by norm_num) (Finset.sum_nonneg (fun _ _ => abs_nonneg _))
      have hlsA := finset_log_sum_ineq A p q (fun x _ => hp_nonneg x) (fun x _ => hq_pos x)
      have hlsAc := finset_log_sum_ineq Ac p q (fun x _ => hp_nonneg x) (fun x _ => hq_pos x)
      rw [ha_compl, hb_compl] at hlsAc
      have h1ma_zero_iff : (1 - a = 0) ↔ (a = 1) := by
        constructor <;> intro h <;> linarith
      simp only [h1ma_zero_iff] at hlsAc
      have hKL_split : discreteKL p q =
          (∑ x ∈ A, p x * Real.log (p x / q x)) +
          (∑ x ∈ Ac, p x * Real.log (p x / q x)) := by
        unfold discreteKL
        rw [← hunion, Finset.sum_union hdisj]
      have hbern := bernoulli_pinsker ha0 ha1 hb0 hb1
      have hKL_lb : 2 * (discreteTV p q) ^ 2 ≤ discreteKL p q := by
        rw [hTV_eq, hKL_split]
        dsimp [a, b] at hbern
        linarith
      rw [← Real.sqrt_sq hTV_nonneg]
      refine Real.sqrt_le_sqrt ?_
      linarith

/-- `N`-step i.i.d. product distribution `p^{⊗ N}(x) = ∏_{t=0}^{N-1} p(x_t)` on `Fin N → α`. -/
def prodDist {α : Type*} (N : ℕ) (p : α → ℝ) : (Fin N → α) → ℝ :=
  fun x => ∏ t : Fin N, p (x t)

lemma prodDist_pos {α : Type*} (N : ℕ) {p : α → ℝ} (hp : ∀ a, 0 < p a) (x : Fin N → α) :
    0 < prodDist N p x :=
  Finset.prod_pos (fun t _ => hp (x t))

lemma prodDist_nonneg {α : Type*} (N : ℕ) {p : α → ℝ} (hp : ∀ a, 0 ≤ p a) (x : Fin N → α) :
    0 ≤ prodDist N p x :=
  Finset.prod_nonneg (fun t _ => hp (x t))

lemma prodDist_sum_eq_one {α : Type*} [Fintype α] (N : ℕ) {p : α → ℝ}
    (hp_sum : ∑ a : α, p a = 1) :
    ∑ x : (Fin N → α), prodDist N p x = 1 := by
  unfold prodDist
  have h := (Fintype.prod_sum (fun (_ : Fin N) (a : α) => p a)).symm
  simpa [hp_sum] using h

/-- **Exact `N`-Fold Product KL Tensorization**:
`KL(p^{⊗ N} ‖ q^{⊗ N}) = N · KL(p ‖ q)` for strictly positive discrete probability distributions. -/
theorem discreteKL_prodDist {α : Type*} [Fintype α] (N : ℕ) (p q : α → ℝ)
    (hp_pos : ∀ a, 0 < p a) (hp_sum : ∑ a, p a = 1) (hq_pos : ∀ a, 0 < q a) :
    discreteKL (prodDist N p) (prodDist N q) = (N : ℝ) * discreteKL p q := by
  unfold discreteKL
  have hlog_prod : ∀ x : (Fin N → α),
      Real.log (prodDist N p x / prodDist N q x) =
        ∑ t₀ : Fin N, Real.log (p (x t₀) / q (x t₀)) := by
    intro x
    unfold prodDist
    rw [← Finset.prod_div_distrib,
      Real.log_prod (fun t _ => ne_of_gt (div_pos (hp_pos (x t)) (hq_pos (x t))))]
  have hlhs : (∑ x : (Fin N → α), prodDist N p x * Real.log (prodDist N p x / prodDist N q x)) =
      ∑ t₀ : Fin N, ∑ x : (Fin N → α), prodDist N p x * Real.log (p (x t₀) / q (x t₀)) := by
    simp_rw [hlog_prod, Finset.mul_sum]
    exact Finset.sum_comm
  rw [hlhs]
  have hterm : ∀ t₀ : Fin N,
      ∑ x : (Fin N → α), prodDist N p x * Real.log (p (x t₀) / q (x t₀)) =
        ∑ a : α, p a * Real.log (p a / q a) := by
    intro t₀
    let e : (Fin N → α) ≃ α × ({t : Fin N // t ≠ t₀} → α) :=
      { toFun := fun x => (x t₀, fun t => x t.1)
        invFun := fun ⟨a, y⟩ t => if h : t = t₀ then a else y ⟨t, h⟩
        left_inv := fun x => by ext t; by_cases h : t = t₀ <;> simp [h]
        right_inv := fun ⟨a, y⟩ => by
          ext <;> simp
          intro h
          exact (‹{t : Fin N // t ≠ t₀}›.2 h).elim }
    rw [← Equiv.sum_comp e.symm]
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    have hsplit : ∀ y : ({t : Fin N // t ≠ t₀} → α),
        prodDist N p (e.symm (a, y)) * Real.log (p (e.symm (a, y) t₀) / q (e.symm (a, y) t₀)) =
          (p a * Real.log (p a / q a)) * ∏ t : {t : Fin N // t ≠ t₀}, p (y t) := by
      intro y
      have ht₀ : e.symm (a, y) t₀ = a := by simp [e]
      rw [ht₀]
      have hprod : prodDist N p (e.symm (a, y)) =
          p a * ∏ t : {t : Fin N // t ≠ t₀}, p (y t) := by
        unfold prodDist
        rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ t₀), ht₀]
        congr 1
        let e_erase : {t : Fin N // t ∈ Finset.univ.erase t₀} ≃ {t : Fin N // t ≠ t₀} :=
          { toFun := fun t => ⟨t.1, (Finset.mem_erase.mp t.2).1⟩
            invFun := fun t => ⟨t.1, Finset.mem_erase.mpr ⟨t.2, Finset.mem_univ _⟩⟩
            left_inv := fun _ => rfl
            right_inv := fun _ => rfl }
        rw [← Finset.prod_coe_sort (Finset.univ.erase t₀), ← Equiv.prod_comp e_erase.symm]
        refine Finset.prod_congr rfl (fun t _ => ?_)
        simp [e, e_erase, t.2]
      rw [hprod]
      ring
    simp_rw [hsplit, ← Finset.mul_sum]
    have hrest : ∑ y : ({t : Fin N // t ≠ t₀} → α),
        ∏ t : {t : Fin N // t ≠ t₀}, p (y t) = 1 := by
      have h := (Fintype.prod_sum (fun (_ : {t : Fin N // t ≠ t₀}) (b : α) => p b)).symm
      simpa [hp_sum] using h
    rw [hrest, mul_one]
  simp_rw [hterm]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- **`N`-Fold Product Pinsker Bound** (proved completely from first principles):
`TV(p^{⊗ N}, q^{⊗ N}) ≤ √((N / 2) KL(p ‖ q))`. -/
theorem discreteTV_prodDist_le_sqrt_half_N_KL {α : Type*} [Fintype α] [DecidableEq α]
    (N : ℕ) (p q : α → ℝ)
    (hp_pos : ∀ a, 0 < p a) (hp_sum : ∑ a, p a = 1)
    (hq_pos : ∀ a, 0 < q a) (hq_sum : ∑ a, q a = 1) :
    discreteTV (prodDist N p) (prodDist N q) ≤
      Real.sqrt (((N : ℝ) / 2) * discreteKL p q) := by
  have hpN_nonneg : ∀ x, 0 ≤ prodDist N p x :=
    prodDist_nonneg N (fun a => le_of_lt (hp_pos a))
  have hpN_sum := prodDist_sum_eq_one N hp_sum
  have hqN_pos : ∀ x, 0 < prodDist N q x := prodDist_pos N hq_pos
  have hqN_sum := prodDist_sum_eq_one N hq_sum
  have hpinsker := discrete_pinsker (prodDist N p) (prodDist N q)
    hpN_nonneg hpN_sum hqN_pos hqN_sum
  rw [discreteKL_prodDist N p q hp_pos hp_sum hq_pos] at hpinsker
  convert hpinsker using 2
  ring

/-! ### 3.4 Sample-Complexity Threshold `N ≤ d(1-4γ²)/(16(1-2^{-(G-1)})γ²) ⟹ Hamming ≥ d/4`,
Value Suboptimality Conversion `≥ (c-1)/16`, and Global-Std Matching Upper Bound -/

/-- General Assouad + Pinsker sample-threshold lemma:
whenever adjacent `N`-step distributions satisfy `TV ≤ √((N / 2) KL₁)` with
`KL₁ ≤ 8 (1 - 2^{-(G-1)}) γ^2 / (d (1 - 4γ^2))`, and
`N ≤ d (1 - 4γ^2) / (16 (1 - 2^{-(G-1)}) γ^2)`,
every randomized or deterministic estimator suffers minimax Hamming risk `≥ d / 4`. -/
theorem assouad_pinsker_sample_threshold_hamming_lb
    {X : Type*} [MeasurableSpace X] (ν : Measure X) {d G N : ℕ}
    (hd : 1 ≤ d) (hG : 2 ≤ G) {γ KL₁ : ℝ} (hγ0 : 0 < γ) (hγ_lt : γ < 1 / 2)
    (pN : Hypercube d → X → ℝ)
    (hp_nonneg : ∀ s x, 0 ≤ pN s x)
    (hp_int : ∀ s, Integrable (pN s) ν)
    (hp_prob : ∀ s, ∫ x, pN s x ∂ν = 1)
    (Q : X → Hypercube d → ℝ) (hQ : IsRandEstimator Q)
    (hQ_int : ∀ s s_hat, Integrable (fun x => Q x s_hat * pN s x) ν)
    (hTV_pinsker : ∀ (j : Fin d) (s : Hypercube d),
      densityTV ν (pN s) (pN (flipBit j s)) ≤ Real.sqrt (((N : ℝ) / 2) * KL₁))
    (hKL₁ : KL₁ ≤ 8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2)))
    (hN : (N : ℝ) ≤
      (d : ℝ) * (1 - 4 * γ ^ 2) / (16 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2)) :
    (d : ℝ) / 4 ≤
        (∑ s : Hypercube d, densityHammingRisk ν pN Q s) / ((Fintype.card (Hypercube d) : ℕ) : ℝ) ∧
      ∃ s_star : Hypercube d, (d : ℝ) / 4 ≤ densityHammingRisk ν pN Q s_star := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have h1m4 : 0 < 1 - 4 * γ ^ 2 := by nlinarith
  have hpow_lt : (1 / 2 : ℝ) ^ (G - 1) < 1 := by
    have hGm1 : 1 ≤ G - 1 := Nat.le_sub_of_add_le hG
    exact pow_lt_one₀ (by norm_num) (by norm_num) (Nat.ne_of_gt hGm1)
  have h1mpow : 0 < 1 - (1 / 2 : ℝ) ^ (G - 1) := by linarith
  have hprod : ((N : ℝ) / 2) * KL₁ ≤ 1 / 4 := by
    calc
      ((N : ℝ) / 2) * KL₁
        ≤ ((N : ℝ) / 2) *
            (8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2))) :=
          mul_le_mul_of_nonneg_left hKL₁ (by positivity)
      _ ≤ (((d : ℝ) * (1 - 4 * γ ^ 2) / (16 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2)) / 2) *
            (8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2))) :=
          mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hN (by norm_num)) (by positivity)
      _ = 1 / 4 := by
          field_simp [ne_of_gt hd_pos, ne_of_gt h1m4, ne_of_gt h1mpow, ne_of_gt hγ0]
          ring
  have hsqrt_le : Real.sqrt (((N : ℝ) / 2) * KL₁) ≤ 1 / 2 := by
    have hquarter : (1 / 2 : ℝ) = Real.sqrt (1 / 4) := by
      rw [show (1 / 4 : ℝ) = (1 / 2 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [hquarter]
    exact Real.sqrt_le_sqrt hprod
  have hTV_half : ∀ (j : Fin d) (s : Hypercube d),
      densityTV ν (pN s) (pN (flipBit j s)) ≤ 1 / 2 :=
    fun j s => (hTV_pinsker j s).trans hsqrt_le
  have hassouad := assouad_hypercube_density_lb ν pN hp_nonneg hp_int hp_prob Q hQ hQ_int hTV_half
  have hquarter_eq : ((d : ℝ) / 2) * (1 - (1 / 2 : ℝ)) = (d : ℝ) / 4 := by ring
  rw [hquarter_eq] at hassouad
  exact hassouad

/-- **Theorem 28.2(a)(ii) (Unconditional Discrete `N`-Step GRPO Product-Oracle Hamming Lower Bound)**:
Proved completely from first principles (combining `grpo_adjacent_single_step_KL_le`,
`discreteTV_prodDist_le_sqrt_half_N_KL`, and `assouad_hypercube_discrete_lb` with zero external
Pinsker or KL assumptions!):
whenever `N ≤ d (1 - 4γ^2) / (16 (1 - 2^{-(G-1)}) γ^2)`, any randomized or deterministic estimator
`Q` based on `N` observations from `P_s^{GRPO}` has minimax Hamming risk `≥ d / 4`. -/
theorem grpo_product_oracle_minimax_hamming_lb
    {d G N : ℕ} (hd : 1 ≤ d) (hG : 2 ≤ G) {γ : ℝ} (hγ0 : 0 < γ) (hγ_lt : γ < 1 / 2)
    (Q : (Fin N → GRPOAtom d) → Hypercube d → ℝ) (hQ : IsRandEstimator Q)
    (hN : (N : ℝ) ≤
      (d : ℝ) * (1 - 4 * γ ^ 2) / (16 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2)) :
    (d : ℝ) / 4 ≤
        (∑ s : Hypercube d,
          discreteHammingRisk (fun s => prodDist N (grpoAtomProb G γ s)) Q s) /
          ((Fintype.card (Hypercube d) : ℕ) : ℝ) ∧
      ∃ s_star : Hypercube d,
        (d : ℝ) / 4 ≤ discreteHammingRisk (fun s => prodDist N (grpoAtomProb G γ s)) Q s_star := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have h1m4 : 0 < 1 - 4 * γ ^ 2 := by nlinarith
  have hpow_lt : (1 / 2 : ℝ) ^ (G - 1) < 1 := by
    have hGm1 : 1 ≤ G - 1 := Nat.le_sub_of_add_le hG
    exact pow_lt_one₀ (by norm_num) (by norm_num) (Nat.ne_of_gt hGm1)
  have h1mpow : 0 < 1 - (1 / 2 : ℝ) ^ (G - 1) := by linarith
  have hatom_pos : ∀ (s : Hypercube d) (a : GRPOAtom d), 0 < grpoAtomProb G γ s a := by
    intro s a
    cases a with
    | none => unfold grpoAtomProb; positivity
    | some p =>
        rcases p with ⟨j, τ⟩
        unfold grpoAtomProb
        have h3 : 0 < (if τ == s j then (1 / 2 + γ) else (1 / 2 - γ)) := by
          split_ifs <;> linarith
        positivity
  have hTV_half : ∀ (j : Fin d) (s : Hypercube d),
      discreteTV (prodDist N (grpoAtomProb G γ s))
        (prodDist N (grpoAtomProb G γ (flipBit j s))) ≤ 1 / 2 := by
    intro j s
    have hpinsker := discreteTV_prodDist_le_sqrt_half_N_KL N
      (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s))
      (hatom_pos s) (grpoAtomProb_sum_eq_one hd G γ s)
      (hatom_pos (flipBit j s)) (grpoAtomProb_sum_eq_one hd G γ (flipBit j s))
    have hkl := grpo_adjacent_single_step_KL_le hd G (le_of_lt hγ0) hγ_lt s j
    have hprod : ((N : ℝ) / 2) *
        discreteKL (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s)) ≤ 1 / 4 := by
      calc
        ((N : ℝ) / 2) * discreteKL (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s))
          ≤ ((N : ℝ) / 2) *
              (8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2))) :=
            mul_le_mul_of_nonneg_left hkl (by positivity)
        _ ≤ (((d : ℝ) * (1 - 4 * γ ^ 2) / (16 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2)) / 2) *
              (8 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2 / ((d : ℝ) * (1 - 4 * γ ^ 2))) :=
            mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right hN (by norm_num)) (by positivity)
        _ = 1 / 4 := by
            field_simp [ne_of_gt hd_pos, ne_of_gt h1m4, ne_of_gt h1mpow, ne_of_gt hγ0]
            ring
    calc
      discreteTV (prodDist N (grpoAtomProb G γ s))
          (prodDist N (grpoAtomProb G γ (flipBit j s)))
        ≤ Real.sqrt (((N : ℝ) / 2) *
            discreteKL (grpoAtomProb G γ s) (grpoAtomProb G γ (flipBit j s))) := hpinsker
      _ ≤ Real.sqrt (1 / 4) := Real.sqrt_le_sqrt hprod
      _ = 1 / 2 := by
          rw [show (1 / 4 : ℝ) = (1 / 2 : ℝ) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hassouad := assouad_hypercube_discrete_lb
    (fun s => prodDist N (grpoAtomProb G γ s))
    (fun s => prodDist_sum_eq_one N (grpoAtomProb_sum_eq_one hd G γ s))
    Q hQ hTV_half
  have hquarter_eq : ((d : ℝ) / 2) * (1 - (1 / 2 : ℝ)) = (d : ℝ) / 4 := by ring
  rw [hquarter_eq] at hassouad
  exact hassouad

/-- Standard logistic sigmoid `σ_log(u) = 1 / (1 + e^{-u})`. -/
noncomputable def logisticSigmoid (u : ℝ) : ℝ :=
  1 / (1 + Real.exp (-u))

lemma logisticSigmoid_mem_Ioo (u : ℝ) :
    0 < logisticSigmoid u ∧ logisticSigmoid u < 1 := by
  unfold logisticSigmoid
  have hexp : 0 < Real.exp (-u) := Real.exp_pos _
  exact ⟨by positivity, (div_lt_one (by linarith)).mpr (by linarith)⟩

lemma one_sub_logisticSigmoid_ge_half_of_neg {u : ℝ} (hu : u < 0) :
    1 / 2 ≤ 1 - logisticSigmoid u := by
  unfold logisticSigmoid
  have hexp_gt : 1 < Real.exp (-u) := Real.one_lt_exp_iff.mpr (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-u) := by linarith
  rw [one_sub_div (ne_of_gt hden_pos), div_le_div_iff₀ (by norm_num) hden_pos]
  linarith

lemma logisticSigmoid_ge_half_of_nonneg {u : ℝ} (hu : 0 ≤ u) :
    1 / 2 ≤ logisticSigmoid u := by
  unfold logisticSigmoid
  have hexp_le : Real.exp (-u) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hden_pos : 0 < 1 + Real.exp (-u) := by positivity
  rw [div_le_div_iff₀ (by norm_num) hden_pos]
  linarith

/-- Sign decoder `ŝ_j(θ̂) := (θ̂_j ≥ 0)` (`true` for `+1`, `false` for `-1`, breaking ties at `0` to `+1`). -/
noncomputable def thetaSign {d : ℕ} (θ : Fin d → ℝ) : Hypercube d :=
  fun j => decide (0 ≤ θ j)

/-- True expected value `J_s(θ)` of the `d`-dimensional contextual linear Softmax family `𝒫_d`
(`proof/28` §28.2, Eq. (105)). -/
noncomputable def assouadValue {d : ℕ} (c γ : ℝ) (s : Hypercube d) (θ : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d,
    let p_j := logisticSigmoid (2 * θ j)
    (1 / (d : ℝ)) *
      (if s j = true then
        c * (1 / 2 + γ) * p_j + (1 / 2 - γ) * (1 - p_j)
      else
        c * (1 / 2 + γ) * (1 - p_j) + (1 / 2 - γ) * p_j)

/-- Supremum value `J_s⋆ = c (1/2 + γ)` of every instance `s ∈ 𝒫_d`. -/
noncomputable def assouadOptValue (c γ : ℝ) : ℝ :=
  c * (1 / 2 + γ)

/-- **Coordinate Misidentification to True Value Suboptimality Conversion Lemma**
(`proof/28` Theorem 28.2(a)(ii), Eq. (109)–(111)):
For any `d ≥ 1`, `c ≥ 1`, `γ ≥ 0`, `s ∈ Hypercube d`, and parameter estimate `θ̂ : Fin d → ℝ`,
`J_s⋆ - J_s(θ̂) ≥ ((c - 1) / (4 d)) ρ_H(ŝ(θ̂), s)`. -/
theorem valueGap_ge_hammingLoss {d : ℕ} (hd : 1 ≤ d) {c γ : ℝ} (hc : 1 ≤ c) (hγ0 : 0 ≤ γ)
    (s : Hypercube d) (θ : Fin d → ℝ) :
    ((c - 1) / (4 * (d : ℝ))) * hammingLoss (thetaSign θ) s ≤
      assouadOptValue c γ - assouadValue c γ s θ := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have hopt_sum : assouadOptValue c γ = ∑ _j : Fin d, (1 / (d : ℝ)) * (c * (1 / 2 + γ)) := by
    unfold assouadOptValue
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hd_pos]
  rw [hopt_sum]
  unfold assouadValue hammingLoss
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum (fun j _ => ?_)
  dsimp only
  let p_j := logisticSigmoid (2 * θ j)
  have hp_bounds : 0 < p_j ∧ p_j < 1 := logisticSigmoid_mem_Ioo (2 * θ j)
  have hgap_coef : (c - 1) / 2 ≤ c * (1 / 2 + γ) - (1 / 2 - γ) := by
    have : (c * (1 / 2 + γ) - (1 / 2 - γ)) - (c - 1) / 2 = (c + 1) * γ := by ring
    nlinarith
  cases hsj : s j
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hdiff : (1 / (d : ℝ)) * (c * (1 / 2 + γ)) -
        (1 / (d : ℝ)) * (c * (1 / 2 + γ) * (1 - p_j) + (1 / 2 - γ) * p_j) =
        (1 / (d : ℝ)) * (c * (1 / 2 + γ) - (1 / 2 - γ)) * p_j := by ring
    rw [hdiff]
    by_cases hθ : 0 ≤ θ j
    · have hsign : thetaSign θ j = true := by simp [thetaSign, hθ]
      rw [hsign]
      simp only [ne_eq, Bool.true_eq_false, not_false_eq_true, ↓reduceIte, mul_one]
      have hp_half : 1 / 2 ≤ p_j := logisticSigmoid_ge_half_of_nonneg (by linarith)
      calc
        (c - 1) / (4 * (d : ℝ))
          = (1 / (d : ℝ)) * ((c - 1) / 2) * (1 / 2) := by ring
        _ ≤ (1 / (d : ℝ)) * (c * (1 / 2 + γ) - (1 / 2 - γ)) * p_j := by
            refine mul_le_mul ?_ hp_half (by norm_num) ?_
            · exact mul_le_mul_of_nonneg_left hgap_coef (by positivity)
            · exact mul_nonneg (by positivity) (by linarith)
    · have hθ_neg : θ j < 0 := lt_of_not_ge hθ
      have hsign : thetaSign θ j = false := by simp [thetaSign, not_le.mpr hθ_neg]
      rw [hsign]
      simp only [ne_eq, not_true_eq_false, ↓reduceIte, mul_zero]
      exact mul_nonneg (mul_nonneg (by positivity) (by linarith)) (le_of_lt hp_bounds.1)
  · simp only [↓reduceIte]
    have hdiff : (1 / (d : ℝ)) * (c * (1 / 2 + γ)) -
        (1 / (d : ℝ)) * (c * (1 / 2 + γ) * p_j + (1 / 2 - γ) * (1 - p_j)) =
        (1 / (d : ℝ)) * (c * (1 / 2 + γ) - (1 / 2 - γ)) * (1 - p_j) := by ring
    rw [hdiff]
    by_cases hθ : 0 ≤ θ j
    · have hsign : thetaSign θ j = true := by simp [thetaSign, hθ]
      rw [hsign]
      simp only [ne_eq, not_true_eq_false, ↓reduceIte, mul_zero]
      exact mul_nonneg (mul_nonneg (by positivity) (by linarith)) (by linarith [hp_bounds.2])
    · have hθ_neg : θ j < 0 := lt_of_not_ge hθ
      have hsign : thetaSign θ j = false := by simp [thetaSign, not_le.mpr hθ_neg]
      rw [hsign]
      simp only [ne_eq, Bool.false_eq_true, not_false_eq_true, ↓reduceIte, mul_one]
      have h1mp_half : 1 / 2 ≤ 1 - p_j := one_sub_logisticSigmoid_ge_half_of_neg (by linarith)
      calc
        (c - 1) / (4 * (d : ℝ))
          = (1 / (d : ℝ)) * ((c - 1) / 2) * (1 / 2) := by ring
        _ ≤ (1 / (d : ℝ)) * (c * (1 / 2 + γ) - (1 / 2 - γ)) * (1 - p_j) := by
            refine mul_le_mul ?_ h1mp_half (by norm_num) ?_
            · exact mul_le_mul_of_nonneg_left hgap_coef (by positivity)
            · exact mul_nonneg (by positivity) (by linarith)

/-- **Theorem 28.2(a)(ii) (Minimax Value-Function Suboptimality Lower Bound `≥ (c - 1) / 16`)**:
For any parameter estimator `θ_hat : (Fin N → GRPOAtom d) → (Fin d → ℝ)`, whenever
`N ≤ d (1 - 4γ^2) / (16 (1 - 2^{-(G-1)}) γ^2)`, there exists an instance `s_star ∈ Hypercube d`
whose expected true value suboptimality satisfies `𝔼_{s_star}[J_{s_star}⋆ - J_{s_star}(θ̂)] ≥ (c - 1) / 16`. -/
theorem grpo_product_oracle_minimax_valueGap_lb
    {d G N : ℕ} (hd : 1 ≤ d) (hG : 2 ≤ G) {c γ : ℝ} (hc : 1 ≤ c)
    (hγ0 : 0 < γ) (hγ_lt : γ < 1 / 2)
    (θ_hat : (Fin N → GRPOAtom d) → (Fin d → ℝ))
    (hN : (N : ℝ) ≤
      (d : ℝ) * (1 - 4 * γ ^ 2) / (16 * (1 - (1 / 2 : ℝ) ^ (G - 1)) * γ ^ 2)) :
    ∃ s_star : Hypercube d,
      (c - 1) / 16 ≤
        ∑ x : (Fin N → GRPOAtom d),
          (assouadOptValue c γ - assouadValue c γ s_star (θ_hat x)) *
            prodDist N (grpoAtomProb G γ s_star) x := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  let s_hat : (Fin N → GRPOAtom d) → Hypercube d := fun x => thetaSign (θ_hat x)
  obtain ⟨s_star, hs_star⟩ :=
    (grpo_product_oracle_minimax_hamming_lb hd hG hγ0 hγ_lt
      (detToRand s_hat) (isRandEstimator_detToRand s_hat) hN).2
  refine ⟨s_star, ?_⟩
  have hrisk_eq : discreteHammingRisk (fun s => prodDist N (grpoAtomProb G γ s))
      (detToRand s_hat) s_star =
      ∑ x : (Fin N → GRPOAtom d),
        hammingLoss (thetaSign (θ_hat x)) s_star * prodDist N (grpoAtomProb G γ s_star) x := by
    unfold discreteHammingRisk
    refine Finset.sum_congr rfl (fun x _ => ?_)
    rw [condHammingLoss_detToRand]
  rw [hrisk_eq] at hs_star
  calc
    (c - 1) / 16
      = ((c - 1) / (4 * (d : ℝ))) * ((d : ℝ) / 4) := by
          field_simp [ne_of_gt hd_pos]; ring
    _ ≤ ((c - 1) / (4 * (d : ℝ))) *
          ∑ x : (Fin N → GRPOAtom d),
            hammingLoss (thetaSign (θ_hat x)) s_star * prodDist N (grpoAtomProb G γ s_star) x :=
          mul_le_mul_of_nonneg_left hs_star (by positivity)
    _ = ∑ x : (Fin N → GRPOAtom d),
          (((c - 1) / (4 * (d : ℝ))) * hammingLoss (thetaSign (θ_hat x)) s_star) *
            prodDist N (grpoAtomProb G γ s_star) x := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun x _ => by ring)
    _ ≤ ∑ x : (Fin N → GRPOAtom d),
          (assouadOptValue c γ - assouadValue c γ s_star (θ_hat x)) *
            prodDist N (grpoAtomProb G γ s_star) x := by
          refine Finset.sum_le_sum (fun x _ => ?_)
          have hp_nonneg : 0 ≤ prodDist N (grpoAtomProb G γ s_star) x :=
            prodDist_nonneg N
              (fun a => grpoAtomProb_nonneg G (le_of_lt hγ0) (le_of_lt hγ_lt) s_star a) x
          exact mul_le_mul_of_nonneg_right
            (valueGap_ge_hammingLoss hd hc (le_of_lt hγ0) s_star (θ_hat x)) hp_nonneg

/-- At `γ = 0` (balanced scale-heterogeneous blocks), `P_s^{GRPO}` is completely independent of `s`,
so for **every** finite horizon `N < ∞`, minimax Hamming risk is `≥ d / 2` and value suboptimality
is `≥ (c - 1) / 8` (`proof/28` Theorem 28.2(a)(ii)). -/
theorem grpo_product_oracle_gamma_zero_unidentifiable
    {d G N : ℕ} (hd : 1 ≤ d) {c : ℝ} (hc : 1 ≤ c)
    (θ_hat : (Fin N → GRPOAtom d) → (Fin d → ℝ)) :
    ∃ s_star : Hypercube d,
      (c - 1) / 8 ≤
        ∑ x : (Fin N → GRPOAtom d),
          (assouadOptValue c 0 - assouadValue c 0 s_star (θ_hat x)) *
            prodDist N (grpoAtomProb G 0 s_star) x := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have hatom_indep : ∀ (s₁ s₂ : Hypercube d), grpoAtomProb G 0 s₁ = grpoAtomProb G 0 s₂ := by
    intro s₁ s₂
    ext a
    cases a with
    | none => rfl
    | some p =>
        rcases p with ⟨j, τ⟩
        simp [grpoAtomProb]
  have hTV0 : ∀ (j : Fin d) (s : Hypercube d),
      discreteTV (prodDist N (grpoAtomProb G 0 s))
        (prodDist N (grpoAtomProb G 0 (flipBit j s))) ≤ 0 := by
    intro j s
    rw [hatom_indep s (flipBit j s)]
    unfold discreteTV
    simp
  let s_hat : (Fin N → GRPOAtom d) → Hypercube d := fun x => thetaSign (θ_hat x)
  obtain ⟨s_star, hs_star⟩ :=
    (assouad_hypercube_discrete_lb
      (fun s => prodDist N (grpoAtomProb G 0 s))
      (fun s => prodDist_sum_eq_one N (grpoAtomProb_sum_eq_one hd G 0 s))
      (detToRand s_hat) (isRandEstimator_detToRand s_hat) hTV0).2
  simp only [sub_zero, mul_one] at hs_star
  refine ⟨s_star, ?_⟩
  calc
    (c - 1) / 8
      = ((c - 1) / (4 * (d : ℝ))) * ((d : ℝ) / 2) := by
          field_simp [ne_of_gt hd_pos]; ring
    _ ≤ ((c - 1) / (4 * (d : ℝ))) *
          discreteHammingRisk (fun s => prodDist N (grpoAtomProb G 0 s))
            (detToRand s_hat) s_star :=
          mul_le_mul_of_nonneg_left hs_star (by positivity)
    _ = ∑ x : (Fin N → GRPOAtom d),
          (((c - 1) / (4 * (d : ℝ))) * hammingLoss (thetaSign (θ_hat x)) s_star) *
            prodDist N (grpoAtomProb G 0 s_star) x := by
          unfold discreteHammingRisk
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun x _ => ?_)
          rw [condHammingLoss_detToRand]
          ring
    _ ≤ ∑ x : (Fin N → GRPOAtom d),
          (assouadOptValue c 0 - assouadValue c 0 s_star (θ_hat x)) *
            prodDist N (grpoAtomProb G 0 s_star) x := by
          refine Finset.sum_le_sum (fun x _ => ?_)
          have hp_nonneg : 0 ≤ prodDist N (grpoAtomProb G 0 s_star) x :=
            prodDist_nonneg N
              (fun a => grpoAtomProb_nonneg G le_rfl (by norm_num) s_star a) x
          exact mul_le_mul_of_nonneg_right
            (valueGap_ge_hammingLoss hd hc le_rfl s_star (θ_hat x)) hp_nonneg

/-- **Theorem 28.2(a)(iii) (Global-Std Union-Bound Exponential Decay & `O(d log(d / β))` Upper Bound)**:
For `d ≥ 1`, `G ≥ 2`, `γ ∈ [0, 1/2]`, `N : ℕ`, and `β > 0`:
1. `d (1 - ((1/2 + γ)(1 - 2^{-(G-1)}) / d))^N ≤ d exp(-N (1/2 + γ)(1 - 2^{-(G-1)}) / d)`;
2. Whenever `N ≥ d log(d / β) / ((1/2 + γ)(1 - 2^{-(G-1)}))`, the union-bound failure probability
   is at most `β`. -/
theorem globalStd_union_bound_le_exp_and_beta
    {d G N : ℕ} (hd : 1 ≤ d) (hG : 2 ≤ G) {γ β : ℝ}
    (hγ0 : 0 ≤ γ) (hγ_le : γ ≤ 1 / 2) (hβ : 0 < β)
    (hN : (d : ℝ) * Real.log ((d : ℝ) / β) /
      ((1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1))) ≤ (N : ℝ)) :
    (d : ℝ) * (1 - ((1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1))) / (d : ℝ)) ^ N ≤
        (d : ℝ) * Real.exp (-(N : ℝ) * (1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1)) / (d : ℝ)) ∧
      (d : ℝ) * Real.exp (-(N : ℝ) * (1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1)) / (d : ℝ)) ≤ β := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hd)
  have hpow_lt : (1 / 2 : ℝ) ^ (G - 1) < 1 := by
    have hGm1 : 1 ≤ G - 1 := Nat.le_sub_of_add_le hG
    exact pow_lt_one₀ (by norm_num) (by norm_num) (Nat.ne_of_gt hGm1)
  have h1mpow : 0 < 1 - (1 / 2 : ℝ) ^ (G - 1) := by linarith
  have h1mpow_le1 : 1 - (1 / 2 : ℝ) ^ (G - 1) ≤ 1 := by
    have : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (G - 1) := by positivity
    linarith
  let p_hit : ℝ := ((1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1))) / (d : ℝ)
  have hp_pos : 0 < p_hit := by
    dsimp [p_hit]
    positivity
  have hp_le1 : p_hit ≤ 1 := by
    dsimp [p_hit]
    rw [div_le_one hd_pos]
    have : (1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1)) ≤ 1 * 1 :=
      mul_le_mul (by linarith) h1mpow_le1 (le_of_lt h1mpow) zero_le_one
    have hd_ge1 : (1 : ℝ) ≤ (d : ℝ) := by exact_mod_cast hd
    linarith
  have h1mp_nonneg : 0 ≤ 1 - p_hit := by linarith
  have h1mp_exp : 1 - p_hit ≤ Real.exp (-p_hit) := by
    have h := Real.add_one_le_exp (-p_hit)
    linarith
  have hpow_exp : (1 - p_hit) ^ N ≤ Real.exp (-(N : ℝ) * p_hit) := by
    calc
      (1 - p_hit) ^ N ≤ (Real.exp (-p_hit)) ^ N :=
        pow_le_pow_left₀ h1mp_nonneg h1mp_exp N
      _ = Real.exp ((N : ℝ) * (-p_hit)) := (Real.exp_nat_mul (-p_hit) N).symm
      _ = Real.exp (-(N : ℝ) * p_hit) := by ring_nf
  have hexp_eq : -(N : ℝ) * p_hit =
      -(N : ℝ) * (1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1)) / (d : ℝ) := by
    dsimp [p_hit]; ring
  constructor
  · rw [← hexp_eq]
    exact mul_le_mul_of_nonneg_left hpow_exp (le_of_lt hd_pos)
  · rw [← hexp_eq]
    have hnum_pos : 0 < (1 / 2 + γ) * (1 - (1 / 2 : ℝ) ^ (G - 1)) := by positivity
    have hlog_le : Real.log ((d : ℝ) / β) ≤ (N : ℝ) * p_hit := by
      dsimp [p_hit]
      rw [div_le_iff₀ hnum_pos] at hN
      rw [← mul_div_assoc, le_div_iff₀ hd_pos]
      linarith
    have hexp_le : Real.exp (-(N : ℝ) * p_hit) ≤ β / (d : ℝ) := by
      have h1 : -(N : ℝ) * p_hit ≤ -Real.log ((d : ℝ) / β) := by linarith
      have h2 : -Real.log ((d : ℝ) / β) = Real.log (β / (d : ℝ)) := by
        rw [← Real.log_inv, inv_div]
      rw [h2] at h1
      calc
        Real.exp (-(N : ℝ) * p_hit) ≤ Real.exp (Real.log (β / (d : ℝ))) :=
          Real.exp_le_exp.mpr h1
        _ = β / (d : ℝ) := Real.exp_log (div_pos hβ hd_pos)
    calc
      (d : ℝ) * Real.exp (-(N : ℝ) * p_hit)
        ≤ (d : ℝ) * (β / (d : ℝ)) := mul_le_mul_of_nonneg_left hexp_le (le_of_lt hd_pos)
      _ = β := mul_div_cancel₀ β (ne_of_gt hd_pos)

end AssouadMinimax

end GRPO.StatisticalMinimax

end
