module

public import GRPO.Prelude
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Fin.VecNotation
public import Mathlib.Topology.Order.IntermediateValue

/-!
# GRPO Pillar II (Part B): Boundary Singular Blowup, One-Hot Lyapunov & Whole-Chart Basins

This module provides a 100% `sorry`-free Lean 4 (`v4.35.0` + Mathlib4) formalization of the second
half of Pillar II of `grpo-convergence-dynamics`:

1. **Boundary Singular Blowup & Structural Blindness of `Q ≥ c ‖∇J‖^2`**
   (`proof/13-boundary-dynamics.md` Theorems 13.7 & 13.10, `proof/25-fa-boundary-blowup.md` Theorem 25.3):
   - Vertex spherical blowup radial exponent `Λ(y) = ∑_b y_b (1 + y_b) h_b(y)` and leading progress
     identity `Ψ_a(y*) = ⟨y*, δ̄⟩ Λ(y*)` at transverse equilibria;
   - Structural blindness theorem: at any strictly suboptimal attracting vertex (`J(e_a) < J*`,
     `Λ(y*) > 0`, `G(y*) > 0`) with `⟨y*, δ̄⟩ > 0`, for **arbitrarily large** `c > 0`, there exists
     `ε_c > 0` such that `ε^{3/2} Ψ_a(y*) ≥ c ε^2 G(y*)` for all `0 < ε < ε_c` (plus general FA
     remainder version & explicit rational suboptimal witness);
   - Exact verification of the `120°` pool at the strictly worst attracting vertex `e_0`, proving
     existence of the interior equilibrium `y* ∈ (7/10, 71/100)` with `Λ(y*) > 0`, `Ψ_0(y*) < 0`,
     and ratio divergence `ε^{3/2} Ψ_0(y*) / (ε^2 G(y*)) → -∞`.

2. **Arbitrary-`K` One-Hot Equilibria, `π`-Cone Invariance, Explicit Lyapunov & Scale Erasure**
   (`proof/17-onehot.md` Theorems 17.8-A/B/C/D, `proof/31-apriori-assumptions-infinite-basins-rkhs.md` Lemma 31.7):
   - Necessary and sufficient condition `μ_a^2 > ∑_{b ≠ a} μ_b^2` for a unique `Λ > 0` interior
     transverse equilibrium (and absence of `Λ ≤ 0` equilibria), plus absence of interior equilibria
     for the original one-hot simplex flow (Theorem 17.8-D1);
   - Log-ratio `π`-cone facet positive invariance criterion (`μ_a ≥ max_{b ≠ a} μ_b`), persistence
     lower bound, and rational exit counterexample when `μ_a < μ_b` (Proposition 17.8-B);
   - Explicit Lyapunov descent `- (κ_G / 2) [∑_b y_b w_b^2 - (∑_b y_b w_b)^2] ≤ 0` for all
     `y ∈ Δ_{K-1}` with equality iff `w_b` is constant on `{b : y_b > 0}` (Theorem 17.8-C);
   - Exact pointwise erasure of arbitrary positive context scale `R(q) > 0` and shift `r_0(q)` under
     `δ = 0` population std and finite-`G` sample std on every sample path (Lemma 31.7).

3. **Exact Algebraic Cure of `√1.05` (SOS Identity & `γ_∞`) and Feature-Preconditioned Whole-Chart Basins**
   (`proof/26-fa-basins-cones.md` Theorem 26.1, `proof/31` Theorems 31.8–31.10):
   - Symmetric-pool Sum-of-Squares (SOS) identity for all `m ≥ 1` and `y ∈ Δ_{m-1}` (Theorem 31.8(a)),
     proving zero gap `(H_Λ) ↔ (H)` on symmetric pools and `Λ < 0` globally for uniform weights;
   - Exact algebraic constant chain `1 < 7 / (4 √3) < √((15 + 7 √7) / 32) < √(21 / 20)`
     (`1 < γ*(2) < γ_∞ < √1.05`) and universal dimension-free `γ_∞` upper bound (Theorem 31.8(b));
   - Feature-preconditioned Theorem 26.1 three core structures:
     (a) Equicorrelated invisibility `u(y)ᵀ (α I + ρ 1 1ᵀ) v̂ = α u(y)ᵀ v̂`;
     (b) Universal feature-invariant `(H)` barrier `Λ_G(y°) = κ_G (μ_a - ‖μ_{-a}‖_2) u(y°)ᵀ G_Φ u(y°)`;
     (c) Perturbation bound `B_Φ(μ)`, whole-chart linear lower bound giving `g_G(ε, y) > 0` on
         `0 ≤ ε < ε_crit(μ, G_Φ)`, and closed-form zero-initialization bad-basin thresholds
         (Theorem 31.10(c)).
-/

@[expose] public section

namespace GRPO.BoundaryBasins

open scoped BigOperators

lemma rpow_three_halves {x : ℝ} (hx : 0 ≤ x) :
    x ^ ((3 : ℝ) / 2) = x * Real.sqrt x := by
  have h : (3 : ℝ) / 2 = 1 + 1 / 2 := by norm_num
  rw [h, Real.rpow_add' hx (by norm_num), Real.rpow_one, ← Real.sqrt_eq_rpow]

/-! ## Section 1: Boundary Singular Blowup & Structural Blindness of `Q ≥ c ‖∇J‖^2` -/

/-- Transverse reward standard-deviation scale `s_q(y) = √(∑_b y_b Δ_{q,b}^2)` on a vertex chart
with `m` competitor actions (`Δ_{q,b} = r_q(a) - r_q(b)`). -/
noncomputable def transStd {K m : ℕ} (Δ : Fin K → Fin m → ℝ) (q : Fin K) (y : Fin m → ℝ) : ℝ :=
  Real.sqrt (∑ b : Fin m, y b * (Δ q b) ^ 2)

/-- Blowup transverse drift component `h_b(y) = κ_G ∑_q μ_q Δ_{q,b} / s_q(y)` (Theorem 13.10). -/
noncomputable def blowupH {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ) (Δ : Fin K → Fin m → ℝ)
    (y : Fin m → ℝ) : Fin m → ℝ :=
  fun b => kappaG G * ∑ q : Fin K, μ q * (Δ q b / transStd Δ q y)

/-- Vertex spherical blowup radial exponent `Λ(y) = ∑_b y_b (1 + y_b) h_b(y)` (Theorem 13.10). -/
noncomputable def radialLambda {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ) (Δ : Fin K → Fin m → ℝ)
    (y : Fin m → ℝ) : ℝ :=
  ∑ b : Fin m, y b * (1 + y b) * blowupH G μ Δ y b

/-- Reduced transverse blowup vector field `dy_b / dτ = -y_b (y_b h_b(y) - ⟨y^2, h(y)⟩)`
(Theorem 13.10(4) — distinct from replicator dynamics by the extra `y_b` factor). -/
noncomputable def transFlow {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ) (Δ : Fin K → Fin m → ℝ)
    (y : Fin m → ℝ) : Fin m → ℝ :=
  fun b =>
    -y b * (y b * blowupH G μ Δ y b - ∑ c : Fin m, (y c) ^ 2 * blowupH G μ Δ y c)

/-- Pooled expected reward difference `δ̄_b = ∑_q μ_q Δ_{q,b} = r̄(a) - r̄(b)`. -/
def meanGap {K m : ℕ} (μ : Fin K → ℝ) (Δ : Fin K → Fin m → ℝ) : Fin m → ℝ :=
  fun b => ∑ q : Fin K, μ q * Δ q b

/-- Leading `ε^2` factor `G(y) = ⟨y, δ̄⟩^2 + ∑_b (y_b δ̄_b)^2` of `‖∇J‖^2 = ε^2 G(y) + O(ε^3)`. -/
def gradNormLead {m : ℕ} (barDelta y : Fin m → ℝ) : ℝ :=
  (∑ b : Fin m, y b * barDelta b) ^ 2 + ∑ b : Fin m, (y b * barDelta b) ^ 2

/-- Leading `ε^{3/2}` factor `Ψ_a(y) = ⟨y, δ̄⟩ ⟨y, h(y)⟩ + ∑_b y_b^2 δ̄_b h_b(y)` of `Q`
(Theorem 13.7). -/
noncomputable def psiLead {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ) (Δ : Fin K → Fin m → ℝ)
    (y : Fin m → ℝ) : ℝ :=
  let δBar := meanGap μ Δ
  let h := blowupH G μ Δ y
  (∑ b : Fin m, y b * δBar b) * (∑ b : Fin m, y b * h b) +
    ∑ b : Fin m, (y b) ^ 2 * δBar b * h b

lemma radialLambda_eq_linear_add_quad {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ)
    (Δ : Fin K → Fin m → ℝ) (y : Fin m → ℝ) :
    radialLambda G μ Δ y =
      (∑ b : Fin m, y b * blowupH G μ Δ y b) +
        (∑ b : Fin m, (y b) ^ 2 * blowupH G μ Δ y b) := by
  unfold radialLambda
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun b _ => by ring

/-- **Theorem 13.7 (Equilibrium Factorization Identity `Ψ_a(y*) = ⟨y*, δ̄⟩ Λ(y*)`)**.
At any transverse equilibrium `y*` of the reduced blowup flow (`∀ b, transFlow G μ Δ y* b = 0`,
or equivalently `y*_b h_b(y*) = ⟨(y*)^2, h(y*)⟩` on `supp(y*)`), we have the exact identity
`Ψ_a(y*) = ⟨y*, δ̄⟩ Λ(y*)`. -/
theorem thm13_7_psi_equilibrium_identity {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ)
    (Δ : Fin K → Fin m → ℝ) {yStar : Fin m → ℝ}
    (hEq : ∀ b : Fin m, transFlow G μ Δ yStar b = 0) :
    psiLead G μ Δ yStar =
      (∑ b : Fin m, yStar b * meanGap μ Δ b) * radialLambda G μ Δ yStar := by
  set χ : ℝ := ∑ c : Fin m, (yStar c) ^ 2 * blowupH G μ Δ yStar c
  have hcoord : ∀ b : Fin m, (yStar b) ^ 2 * blowupH G μ Δ yStar b = yStar b * χ := by
    intro b
    have hb := hEq b
    unfold transFlow at hb
    rcases mul_eq_zero.mp hb with hy0 | hdiff
    · have hyb : yStar b = 0 := by linarith
      simp [hyb]
    · have h1 : yStar b * blowupH G μ Δ yStar b = χ := sub_eq_zero.mp hdiff
      calc
        (yStar b) ^ 2 * blowupH G μ Δ yStar b = yStar b * (yStar b * blowupH G μ Δ yStar b) := by
          ring
        _ = yStar b * χ := by rw [h1]
  unfold psiLead
  dsimp only
  rw [radialLambda_eq_linear_add_quad]
  have hquad :
      (∑ b : Fin m, (yStar b) ^ 2 * meanGap μ Δ b * blowupH G μ Δ yStar b) =
        (∑ b : Fin m, yStar b * meanGap μ Δ b) * χ := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun b _ => ?_
    calc
      (yStar b) ^ 2 * meanGap μ Δ b * blowupH G μ Δ yStar b
          = meanGap μ Δ b * ((yStar b) ^ 2 * blowupH G μ Δ yStar b) := by ring
      _ = meanGap μ Δ b * (yStar b * χ) := by rw [hcoord b]
      _ = yStar b * meanGap μ Δ b * χ := by ring
  rw [hquad]
  change (∑ b, yStar b * meanGap μ Δ b) * (∑ b, yStar b * blowupH G μ Δ yStar b) +
      (∑ b, yStar b * meanGap μ Δ b) * χ =
    (∑ b, yStar b * meanGap μ Δ b) * ((∑ b, yStar b * blowupH G μ Δ yStar b) + χ)
  ring

/-- **Theorem 13.7 & Corollary 13.7'' (Structural Blindness of `Q ≥ c ‖∇J‖^2` at Suboptimal Vertices)**.
Suppose `e_a` is a strictly suboptimal attracting vertex (`J_a < J_star`, `Λ(y*) > 0`, `G(y*) > 0`)
at a transverse equilibrium `y*` with `⟨y*, δ̄⟩ > 0`. Then `Ψ_a(y*) = ⟨y*, δ̄⟩ Λ(y*) > 0`, and for
**arbitrarily large** `c > 0`, there exists `ε_c > 0` such that for all `0 < ε < ε_c`:
`ε^{3/2} Ψ_a(y*) ≥ c · ε^2 G(y*)` (in fact strictly `>`).
Hence local satisfaction of `Q ≥ c ‖∇J‖^2` cannot distinguish optimal from strictly suboptimal
attracting vertices. -/
theorem thm13_7_structural_blindness_positivity {K m : ℕ} (G : ℕ) (μ : Fin K → ℝ)
    (Δ : Fin K → Fin m → ℝ) {yStar : Fin m → ℝ}
    {Ja Jstar : ℝ} (_hSubopt : Ja < Jstar)
    (hEq : ∀ b : Fin m, transFlow G μ Δ yStar b = 0)
    (hLambda : 0 < radialLambda G μ Δ yStar)
    (hGrad : 0 < gradNormLead (meanGap μ Δ) yStar)
    (hGapPos : 0 < ∑ b : Fin m, yStar b * meanGap μ Δ b) :
    0 < psiLead G μ Δ yStar ∧
    ∀ c : ℝ, 0 < c →
      ∃ εc : ℝ, 0 < εc ∧
        ∀ ε : ℝ, 0 < ε → ε < εc →
          c * ε ^ 2 * gradNormLead (meanGap μ Δ) yStar ≤
            ε ^ ((3 : ℝ) / 2) * psiLead G μ Δ yStar := by
  have hPsiEq := thm13_7_psi_equilibrium_identity G μ Δ hEq
  have hPsiPos : 0 < psiLead G μ Δ yStar := by
    rw [hPsiEq]; exact mul_pos hGapPos hLambda
  refine ⟨hPsiPos, ?_⟩
  intro c hc
  set Ψ := psiLead G μ Δ yStar
  set Gval := gradNormLead (meanGap μ Δ) yStar
  let εc : ℝ := (Ψ / (c * Gval)) ^ 2
  have hratio_pos : 0 < Ψ / (c * Gval) := div_pos hPsiPos (mul_pos hc hGrad)
  refine ⟨εc, sq_pos_of_pos hratio_pos, ?_⟩
  intro ε hε_pos hε_lt
  rw [rpow_three_halves (le_of_lt hε_pos)]
  have hsqrt_lt : Real.sqrt ε < Ψ / (c * Gval) := by
    rw [← Real.sqrt_sq (le_of_lt hratio_pos)]
    exact Real.sqrt_lt_sqrt (le_of_lt hε_pos) hε_lt
  have hmul : Real.sqrt ε * (c * Gval) < Ψ := (lt_div_iff₀ (mul_pos hc hGrad)).mp hsqrt_lt
  have hmul_ε : ε * (Real.sqrt ε * (c * Gval)) < ε * Ψ := mul_lt_mul_of_pos_left hmul hε_pos
  have hlhs : c * ε ^ 2 * Gval = ε * (Real.sqrt ε * (c * Gval)) * Real.sqrt ε := by
    have hsq : (Real.sqrt ε) ^ 2 = ε := Real.sq_sqrt (le_of_lt hε_pos)
    calc
      c * ε ^ 2 * Gval = c * (ε * (Real.sqrt ε) ^ 2) * Gval := by rw [hsq]; ring
      _ = ε * (Real.sqrt ε * (c * Gval)) * Real.sqrt ε := by ring
  -- Direct bound without extra `√ε`: `ε^2 = ε * √ε * √ε`!
  clear hlhs hmul_ε
  have hsq : ε * (c * Gval * Real.sqrt ε) < ε * Ψ := by
    calc
      ε * (c * Gval * Real.sqrt ε) = ε * (Real.sqrt ε * (c * Gval)) := by ring
      _ < ε * Ψ := mul_lt_mul_of_pos_left hmul hε_pos
  have hsqrt_pos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε_pos
  have hfinal : (ε * Real.sqrt ε) * (c * Gval * Real.sqrt ε) < (ε * Real.sqrt ε) * Ψ := by
    have h1 : Real.sqrt ε * (c * Gval) < Ψ := hmul
    exact mul_lt_mul_of_pos_left (by linarith) (mul_pos hε_pos hsqrt_pos)
  have hrew : (ε * Real.sqrt ε) * (c * Gval * Real.sqrt ε) = c * ε ^ 2 * Gval := by
    have hs : Real.sqrt ε * Real.sqrt ε = ε := Real.mul_self_sqrt (le_of_lt hε_pos)
    calc
      (ε * Real.sqrt ε) * (c * Gval * Real.sqrt ε)
          = c * (ε * (Real.sqrt ε * Real.sqrt ε)) * Gval := by ring
      _ = c * ε ^ 2 * Gval := by rw [hs]; ring
  rw [← hrew]
  exact le_of_lt hfinal

/-- **Theorem 25.3 (General Function-Approximation Boundary Positivity Blindness with Remainders)**.
Under any smooth parameterization and PSD preconditioner `P`, if `Q^P(ε)` and `‖∇J(ε)‖_P^2` satisfy
the boundary expansions `|Q^P(ε) - ε^{3/2} Ψ_lim| ≤ C_Q ε^2` and
`|‖∇J(ε)‖_P^2 - ε^2 G_lim| ≤ C_G ε^3` with `Ψ_lim > 0` and `G_lim > 0`, then for **every** `c > 0`,
there exists `ε_c ∈ (0, 1)` such that `Q^P(ε) ≥ c ‖∇J(ε)‖_P^2` for all `0 < ε < ε_c`. -/
theorem thm25_3_fa_positivity_blindness
    {Ψlim Glim CQ CG : ℝ} (hΨ : 0 < Ψlim) (hG : 0 < Glim) (hCQ : 0 ≤ CQ) (hCG : 0 ≤ CG)
    {QP gradSqP : ℝ → ℝ}
    (hQP : ∀ ε, 0 < ε → ε < 1 → |QP ε - ε ^ ((3 : ℝ) / 2) * Ψlim| ≤ CQ * ε ^ 2)
    (hGradP : ∀ ε, 0 < ε → ε < 1 → |gradSqP ε - ε ^ 2 * Glim| ≤ CG * ε ^ 3) :
    ∀ c : ℝ, 0 < c →
      ∃ εc : ℝ, 0 < εc ∧ εc ≤ 1 ∧
        ∀ ε : ℝ, 0 < ε → ε < εc → c * gradSqP ε ≤ QP ε := by
  intro c hc
  let M : ℝ := CQ + c * (Glim + CG)
  have hM_pos : 0 < M := by positivity
  let r0 : ℝ := min 1 (Ψlim / M)
  have hr0_pos : 0 < r0 := lt_min zero_lt_one (div_pos hΨ hM_pos)
  refine ⟨r0 ^ 2, sq_pos_of_pos hr0_pos, ?_, ?_⟩
  · have hr0_le : r0 ≤ 1 := min_le_left _ _
    nlinarith [hr0_pos]
  · intro ε hε_pos hε_lt
    have hr0_le1 : r0 ≤ 1 := min_le_left _ _
    have hε_lt1 : ε < 1 := lt_of_lt_of_le hε_lt (by nlinarith [hr0_pos])
    have hsqrt_lt : Real.sqrt ε < r0 := by
      rw [← Real.sqrt_sq (le_of_lt hr0_pos)]
      exact Real.sqrt_lt_sqrt (le_of_lt hε_pos) hε_lt
    have hsqrt_bound : Real.sqrt ε * M < Ψlim := by
      have h1 : Real.sqrt ε < Ψlim / M := lt_of_lt_of_le hsqrt_lt (min_le_right _ _)
      exact (lt_div_iff₀ hM_pos).mp h1
    have hQ_lb : ε ^ ((3 : ℝ) / 2) * Ψlim - CQ * ε ^ 2 ≤ QP ε := by
      have habs := (abs_le.mp (hQP ε hε_pos hε_lt1)).1
      linarith
    have hG_ub : gradSqP ε ≤ ε ^ 2 * Glim + CG * ε ^ 3 := by
      have habs := (abs_le.mp (hGradP ε hε_pos hε_lt1)).2
      linarith
    have hε3_le : CG * ε ^ 3 ≤ CG * ε ^ 2 := by
      have hε2_nonneg : 0 ≤ CG * ε ^ 2 := by positivity
      nlinarith
    have hε_rpow : ε ^ ((3 : ℝ) / 2) = ε * Real.sqrt ε := rpow_three_halves (le_of_lt hε_pos)
    have hε2_eq : ε ^ 2 = (ε * Real.sqrt ε) * Real.sqrt ε := by
      have hs : Real.sqrt ε * Real.sqrt ε = ε := Real.mul_self_sqrt (le_of_lt hε_pos)
      calc
        ε ^ 2 = ε * (Real.sqrt ε * Real.sqrt ε) := by rw [hs]; ring
        _ = (ε * Real.sqrt ε) * Real.sqrt ε := by ring
    have hmain : c * (ε ^ 2 * Glim + CG * ε ^ 2) < ε ^ ((3 : ℝ) / 2) * Ψlim - CQ * ε ^ 2 := by
      rw [hε_rpow, hε2_eq]
      have hpos_factor : 0 < ε * Real.sqrt ε := mul_pos hε_pos (Real.sqrt_pos.mpr hε_pos)
      have hlin : (ε * Real.sqrt ε) * (Real.sqrt ε * M) < (ε * Real.sqrt ε) * Ψlim :=
        mul_lt_mul_of_pos_left hsqrt_bound hpos_factor
      dsimp [M] at hlin
      linarith
    have hcg : c * gradSqP ε ≤ c * (ε ^ 2 * Glim + CG * ε ^ 2) := by
      nlinarith [hc, hG_ub, hε3_le]
    linarith

/-- Explicit 3-action witness where vertex `e_0` is strictly suboptimal (`J(e_0) = 1 < 3/2 = J(e_2)`)
yet is an attracting transverse equilibrium (`y* = (1/2, 1/2)`, `Λ(y*) > 0`, `G(y*) > 0`) with
`⟨y*, δ̄⟩ = 3/20 > 0` and `Ψ_0(y*) > 0` (so `Q / ‖∇J‖^2 → +∞` near `e_0`). -/
theorem thm13_7_suboptimal_attracting_pos_psi_witness :
    let μ : Fin 3 → ℝ := ![3 / 5, 1 / 5, 1 / 5]
    let r : Fin 3 → Fin 3 → ℝ := ![![5 / 3, 0, 0], ![0, 1, 0], ![0, 0, 15 / 2]]
    let Δ : Fin 3 → Fin 2 → ℝ := fun q b => r q 0 - r q b.succ
    let yStar : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    let J0 : ℝ := ∑ q : Fin 3, μ q * r q 0
    let J2 : ℝ := ∑ q : Fin 3, μ q * r q 2
    J0 < J2 ∧
    IsStrictProbVec yStar ∧
    (∀ b : Fin 2, transFlow 3 μ Δ yStar b = 0) ∧
    0 < radialLambda 3 μ Δ yStar ∧
    0 < gradNormLead (meanGap μ Δ) yStar ∧
    0 < (∑ b : Fin 2, yStar b * meanGap μ Δ b) ∧
    0 < psiLead 3 μ Δ yStar := by
  intro μ r Δ yStar J0 J2
  have hJ : J0 < J2 := by
    simp [J0, J2, μ, r, Fin.sum_univ_three]
    norm_num
  have hyProb : IsStrictProbVec yStar := by
    refine ⟨?_, ?_⟩
    · intro b; fin_cases b <;> norm_num [yStar]
    · simp [yStar, Fin.sum_univ_two]; norm_num
  have hs0 : transStd Δ 0 yStar = 5 / 3 := by
    unfold transStd
    simp [Δ, r, yStar, Fin.sum_univ_two]
    norm_num
  have hs1 : transStd Δ 1 yStar = 1 / Real.sqrt 2 := by
    unfold transStd
    simp [Δ, r, yStar, Fin.sum_univ_two]
  have hs2 : transStd Δ 2 yStar = (15 / 2) / Real.sqrt 2 := by
    unfold transStd
    simp [Δ, r, yStar, Fin.sum_univ_two]
    norm_num
    ring
  have hh0 : blowupH 3 μ Δ yStar 0 = (2 / 3) * (3 / 5 - Real.sqrt 2 / 5) := by
    unfold blowupH
    rw [Fin.sum_univ_three, hs0, hs1, hs2]
    simp [kappaG, μ, Δ, r]
    have hs2_ne : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
    field_simp [hs2_ne]
    ring
  have hh1 : blowupH 3 μ Δ yStar 1 = (2 / 3) * (3 / 5 - Real.sqrt 2 / 5) := by
    unfold blowupH
    rw [Fin.sum_univ_three, hs0, hs1, hs2]
    simp [kappaG, μ, Δ, r]
    have hs2_ne : Real.sqrt 2 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
    field_simp [hs2_ne]
    ring
  have hFlow : ∀ b : Fin 2, transFlow 3 μ Δ yStar b = 0 := by
    intro b
    fin_cases b <;>
      · unfold transFlow
        simp only [Fin.zero_eta, Fin.mk_one, Fin.sum_univ_two, hh0, hh1]
        simp [yStar]
        ring
  have hs2_lt3 : Real.sqrt 2 < 3 := by
    rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hLam : 0 < radialLambda 3 μ Δ yStar := by
    unfold radialLambda
    rw [Fin.sum_univ_two, hh0, hh1]
    simp [yStar]
    linarith
  have hGrad : 0 < gradNormLead (meanGap μ Δ) yStar := by
    unfold gradNormLead meanGap
    simp [μ, Δ, r, yStar, Fin.sum_univ_two, Fin.sum_univ_three]
    norm_num
  have hGap : 0 < ∑ b : Fin 2, yStar b * meanGap μ Δ b := by
    unfold meanGap
    simp [μ, Δ, r, yStar, Fin.sum_univ_two, Fin.sum_univ_three]
    norm_num
  have hPsi : 0 < psiLead 3 μ Δ yStar :=
    (thm13_7_structural_blindness_positivity 3 μ Δ hJ hFlow hLam hGrad hGap).1
  exact ⟨hJ, hyProb, hFlow, hLam, hGrad, hGap, hPsi⟩

/-! ### The `120°` Pool at Attracting Worst Vertex `e_0`: `Ψ_0(y*) < 0` & Divergence to `-∞` -/

/-- Prompt weights `μ = (1/2, 3/10, 1/5)` for the `120°` anti-learning pool (§13.6.1). -/
noncomputable def mu120 : Fin 3 → ℝ := ![1 / 2, 3 / 10, 1 / 5]

/-- Rewards `r₁ = (1, -1, 0)`, `r₂ = (0, 1, -1)`, `r₃ = (-10, 0, 10)` for the `120°` pool. -/
def r120 : Fin 3 → Fin 3 → ℝ := ![![1, -1, 0], ![0, 1, -1], ![-10, 0, 10]]

/-- Vertex-`e_0` reward difference matrix `Δ_{q,b} = r_q(0) - r_q(b+1)` (`b ∈ {0, 1}`) for `120°`. -/
def delta120 : Fin 3 → Fin 2 → ℝ :=
  fun q b => r120 q 0 - r120 q b.succ

/-- **Theorem 13.7b (`120°` Pool Attracting Worst Vertex: `Ψ_0(y*) < 0` & Ratio `→ -∞`)**.
For the `120°` pool (`|A| = K = G = 3`, `μ = (1/2, 3/10, 1/5)`, `r₁ = (1, -1, 0)`,
`r₂ = (0, 1, -1)`, `r₃ = (-10, 0, 10)`):
1. Vertex `e_0` is strictly the **worst** action (`r̄(0) = -3/2 < r̄(1) = -1/5 < r̄(2) = 17/10`);
2. On `e_0`'s transverse simplex `y = (y₁, 1 - y₁)`, there exists an interior equilibrium
   `y*` with `y*₁ ∈ (7/10, 71/100)` (`transFlow 3 mu120 delta120 y* = 0`);
3. `e_0` is radially attracting (`Λ(y*) > 0`) and non-degenerate (`G(y*) > 0`), yet
   `⟨y*, δ̄⟩ < 0` and `Ψ_0(y*) = ⟨y*, δ̄⟩ Λ(y*) < 0`;
4. Consequently, the leading progress-to-gradient-norm ratio diverges to **`-∞`**:
   for every `M > 0`, there exists `ε_M > 0` such that for all `0 < ε < ε_M`,
   `(ε^{3/2} Ψ_0(y*)) / (ε^2 G(y*)) < -M`. -/
theorem thm13_7b_pool120_bad_vertex_neg_divergence :
    let rBar : Fin 3 → ℝ := fun a => ∑ q : Fin 3, mu120 q * r120 q a
    (rBar 0 = -3 / 2 ∧ rBar 1 = -1 / 5 ∧ rBar 2 = 17 / 10) ∧
    ∃ yStar : Fin 2 → ℝ,
      IsStrictProbVec yStar ∧
      (7 / 10 : ℝ) < yStar 0 ∧ yStar 0 < 71 / 100 ∧
      (∀ b : Fin 2, transFlow 3 mu120 delta120 yStar b = 0) ∧
      0 < radialLambda 3 mu120 delta120 yStar ∧
      0 < gradNormLead (meanGap mu120 delta120) yStar ∧
      (∑ b : Fin 2, yStar b * meanGap mu120 delta120 b) < 0 ∧
      psiLead 3 mu120 delta120 yStar < 0 ∧
      (∀ M : ℝ, 0 < M →
        ∃ εM : ℝ, 0 < εM ∧
          ∀ ε : ℝ, 0 < ε → ε < εM →
            (ε ^ ((3 : ℝ) / 2) * psiLead 3 mu120 delta120 yStar) /
              (ε ^ 2 * gradNormLead (meanGap mu120 delta120) yStar) < -M) := by
  intro rBar
  have hrBar : rBar 0 = -3 / 2 ∧ rBar 1 = -1 / 5 ∧ rBar 2 = 17 / 10 := by
    refine ⟨?_, ?_, ?_⟩ <;>
      · simp [rBar, mu120, r120, Fin.sum_univ_three]; norm_num
  refine ⟨hrBar, ?_⟩
  -- Define 1D transverse equilibrium function `φ(t) = t h_1(t, 1-t) - (1-t) h_2(t, 1-t)`
  let yOf (t : ℝ) : Fin 2 → ℝ := ![t, 1 - t]
  let φ (t : ℝ) : ℝ :=
    t * blowupH 3 mu120 delta120 (yOf t) 0 - (1 - t) * blowupH 3 mu120 delta120 (yOf t) 1
  -- Evaluate `transStd` cleanly for `t ∈ [0, 1]`
  have hs0_eq : ∀ t : ℝ, transStd delta120 0 (yOf t) = Real.sqrt (3 * t + 1) := by
    intro t
    unfold transStd
    simp [delta120, r120, yOf, Fin.sum_univ_two]
    congr 1; ring
  have hs1_eq : ∀ t : ℝ, transStd delta120 1 (yOf t) = 1 := by
    intro t
    unfold transStd
    simp [delta120, r120, yOf, Fin.sum_univ_two]
  have hs2_eq : ∀ t : ℝ, transStd delta120 2 (yOf t) = 10 * Real.sqrt (4 - 3 * t) := by
    intro t
    unfold transStd
    simp [delta120, r120, yOf, Fin.sum_univ_two]
    have h1 : t * (10 : ℝ) ^ 2 + (1 - t) * (-10 - 10) ^ 2 = (10 : ℝ) ^ 2 * (4 - 3 * t) := by ring
    rw [h1, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  have hφ_closed :
      ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
        φ t = (2 / 3) * ((3 * t - 1) / (2 * Real.sqrt (3 * t + 1)) - 3 / 10 +
                (2 - 3 * t) / (5 * Real.sqrt (4 - 3 * t))) := by
    intro t ht0 ht1
    have h1 : 0 < Real.sqrt (3 * t + 1) := Real.sqrt_pos.mpr (by linarith)
    have h2 : 0 < Real.sqrt (4 - 3 * t) := Real.sqrt_pos.mpr (by linarith)
    simp [φ, blowupH, Fin.sum_univ_three, hs0_eq, hs1_eq, hs2_eq, kappaG, mu120, delta120, r120, yOf]
    field_simp [ne_of_gt h1, ne_of_gt h2]
    ring
  -- Show `φ (7/10) < 0` and `0 < φ (71/100)` via rational sqrt bounds
  have hφ_lo : φ (7 / 10) < 0 := by
    rw [hφ_closed (7 / 10) (by norm_num) (by norm_num)]
    have ha : (3 : ℝ) * (7 / 10) + 1 = 31 / 10 := by norm_num
    have hb : (4 : ℝ) - 3 * (7 / 10) = 19 / 10 := by norm_num
    have hc : (3 : ℝ) * (7 / 10) - 1 = 11 / 10 := by norm_num
    have hd : (2 : ℝ) - 3 * (7 / 10) = -1 / 10 := by norm_num
    rw [ha, hb, hc, hd]
    have hs31 : (44 / 25 : ℝ) < Real.sqrt (31 / 10) := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    have hs19 : Real.sqrt (19 / 10) < 7 / 5 := by
      rw [Real.sqrt_lt' (by norm_num)]; norm_num
    have hs19_pos : 0 < Real.sqrt (19 / 10) := Real.sqrt_pos.mpr (by norm_num)
    have hterm1 : (11 / 10 : ℝ) / (2 * Real.sqrt (31 / 10)) < (11 / 10) / (2 * (44 / 25)) :=
      div_lt_div_of_pos_left (by norm_num) (by norm_num) (by linarith)
    have hterm2 : (-1 / 10 : ℝ) / (5 * Real.sqrt (19 / 10)) < (-1 / 10) / (5 * (7 / 5)) := by
      have hdiv : 1 / (5 * (7 / 5 : ℝ)) < 1 / (5 * Real.sqrt (19 / 10)) :=
        one_div_lt_one_div_of_lt (by positivity) (by linarith)
      exact (div_eq_mul_one_div (-1 / 10 : ℝ) (5 * Real.sqrt (19 / 10))) ▸
        (div_eq_mul_one_div (-1 / 10 : ℝ) (5 * (7 / 5))) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    linarith
  have hφ_hi : 0 < φ (71 / 100) := by
    rw [hφ_closed (71 / 100) (by norm_num) (by norm_num)]
    have ha : (3 : ℝ) * (71 / 100) + 1 = 313 / 100 := by norm_num
    have hb : (4 : ℝ) - 3 * (71 / 100) = 187 / 100 := by norm_num
    have hc : (3 : ℝ) * (71 / 100) - 1 = 113 / 100 := by norm_num
    have hd : (2 : ℝ) - 3 * (71 / 100) = -13 / 100 := by norm_num
    rw [ha, hb, hc, hd]
    have hs313 : Real.sqrt (313 / 100) < 177 / 100 := by
      rw [Real.sqrt_lt' (by norm_num)]; norm_num
    have hs187 : (34 / 25 : ℝ) < Real.sqrt (187 / 100) := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    have hs313_pos : 0 < Real.sqrt (313 / 100) := Real.sqrt_pos.mpr (by norm_num)
    have hterm1 : (113 / 100 : ℝ) / (2 * (177 / 100)) < (113 / 100) / (2 * Real.sqrt (313 / 100)) :=
      div_lt_div_of_pos_left (by norm_num) (by positivity) (by linarith)
    have hterm2 : (-13 / 100 : ℝ) / (5 * (34 / 25)) < (-13 / 100) / (5 * Real.sqrt (187 / 100)) := by
      have hdiv : 1 / (5 * Real.sqrt (187 / 100)) < 1 / (5 * (34 / 25 : ℝ)) :=
        one_div_lt_one_div_of_lt (by norm_num) (by linarith)
      exact (div_eq_mul_one_div (-13 / 100 : ℝ) (5 * Real.sqrt (187 / 100))) ▸
        (div_eq_mul_one_div (-13 / 100 : ℝ) (5 * (34 / 25))) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    linarith
  -- Continuity of `φ` on `[7/10, 71/100]`
  let φ_explicit (t : ℝ) : ℝ :=
    (2 / 3) * ((3 * t - 1) / (2 * Real.sqrt (3 * t + 1)) - 3 / 10 +
      (2 - 3 * t) / (5 * Real.sqrt (4 - 3 * t)))
  have hCont_exp : ContinuousOn φ_explicit (Set.Icc (7 / 10) (71 / 100)) := by
    have hc1 : ContinuousOn (fun t : ℝ => 2 * Real.sqrt (3 * t + 1))
        (Set.Icc (7 / 10) (71 / 100)) :=
      continuousOn_const.mul (Real.continuous_sqrt.comp_continuousOn
        ((continuousOn_const.mul continuousOn_id).add continuousOn_const))
    have hc2 : ContinuousOn (fun t : ℝ => 5 * Real.sqrt (4 - 3 * t))
        (Set.Icc (7 / 10) (71 / 100)) :=
      continuousOn_const.mul (Real.continuous_sqrt.comp_continuousOn
        (continuousOn_const.sub (continuousOn_const.mul continuousOn_id)))
    have hne1 : ∀ t ∈ Set.Icc (7 / 10 : ℝ) (71 / 100), 2 * Real.sqrt (3 * t + 1) ≠ 0 := by
      intro t ht
      have hpos : 0 < 3 * t + 1 := by linarith [ht.1]
      exact ne_of_gt (mul_pos (by norm_num) (Real.sqrt_pos.mpr hpos))
    have hne2 : ∀ t ∈ Set.Icc (7 / 10 : ℝ) (71 / 100), 5 * Real.sqrt (4 - 3 * t) ≠ 0 := by
      intro t ht
      have hpos : 0 < 4 - 3 * t := by linarith [ht.2]
      exact ne_of_gt (mul_pos (by norm_num) (Real.sqrt_pos.mpr hpos))
    have hdiv1 : ContinuousOn (fun t : ℝ => (3 * t - 1) / (2 * Real.sqrt (3 * t + 1)))
        (Set.Icc (7 / 10) (71 / 100)) :=
      ((continuousOn_const.mul continuousOn_id).sub continuousOn_const).div hc1 hne1
    have hdiv2 : ContinuousOn (fun t : ℝ => (2 - 3 * t) / (5 * Real.sqrt (4 - 3 * t)))
        (Set.Icc (7 / 10) (71 / 100)) :=
      (continuousOn_const.sub (continuousOn_const.mul continuousOn_id)).div hc2 hne2
    exact continuousOn_const.mul ((hdiv1.sub continuousOn_const).add hdiv2)
  have hCont_φ : ContinuousOn φ (Set.Icc (7 / 10) (71 / 100)) := by
    refine hCont_exp.congr fun t ht => ?_
    exact hφ_closed t (by linarith [ht.1]) (by linarith [ht.2])
  have h0_in : (0 : ℝ) ∈ Set.Icc (φ (7 / 10)) (φ (71 / 100)) :=
    ⟨le_of_lt hφ_lo, le_of_lt hφ_hi⟩
  obtain ⟨tStar, ht_mem, hφ_zero⟩ :=
    intermediate_value_Icc (by norm_num : (7 / 10 : ℝ) ≤ 71 / 100) hCont_φ h0_in
  have ht_gt : (7 / 10 : ℝ) < tStar := by
    rcases eq_or_lt_of_le ht_mem.1 with hEq | hlt
    · exfalso; rw [← hEq] at hφ_zero; linarith
    · exact hlt
  have ht_lt : tStar < 71 / 100 := by
    rcases eq_or_lt_of_le ht_mem.2 with hEq | hlt
    · exfalso; rw [hEq] at hφ_zero; linarith
    · exact hlt
  let yStar := yOf tStar
  have hyStar_prob : IsStrictProbVec yStar := by
    refine ⟨?_, ?_⟩
    · intro b; fin_cases b <;> simp [yStar, yOf] <;> linarith
    · simp [yStar, yOf, Fin.sum_univ_two]
  have hy0 : yStar 0 = tStar := rfl
  have hy1 : yStar 1 = 1 - tStar := rfl
  have hφ0 :
      tStar * blowupH 3 mu120 delta120 yStar 0 -
        (1 - tStar) * blowupH 3 mu120 delta120 yStar 1 = 0 := hφ_zero
  have hFlow0 : ∀ b : Fin 2, transFlow 3 mu120 delta120 yStar b = 0 := by
    intro b
    fin_cases b
    · unfold transFlow
      simp only [Fin.zero_eta, Fin.sum_univ_two, hy0, hy1]
      linear_combination -tStar * (1 - tStar) * hφ0
    · unfold transFlow
      simp only [Fin.mk_one, Fin.sum_univ_two, hy0, hy1]
      linear_combination tStar * (1 - tStar) * hφ0
  -- Prove `h_1(y*) > 0` and hence `Λ(y*) = 3 * tStar * h_1(y*) > 0`!
  have hh0_pos : 0 < blowupH 3 mu120 delta120 yStar 0 := by
    unfold blowupH
    simp only [Fin.sum_univ_three, yStar, hs0_eq, hs1_eq, hs2_eq, kappaG, mu120, delta120, r120,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    have hs_ub : Real.sqrt (3 * tStar + 1) < 9 / 5 := by
      rw [Real.sqrt_lt' (by norm_num)]; linarith
    have hs_lb : (13 / 10 : ℝ) < Real.sqrt (4 - 3 * tStar) := by
      rw [Real.lt_sqrt (by norm_num)]; linarith
    have hs0_pos : 0 < Real.sqrt (3 * tStar + 1) := Real.sqrt_pos.mpr (by linarith)
    have ht1 : (1 / 2 : ℝ) * (2 / (9 / 5)) < (1 / 2) * (2 / Real.sqrt (3 * tStar + 1)) := by
      have h := div_lt_div_of_pos_left (by norm_num : (0 : ℝ) < 2) hs0_pos hs_ub
      linarith
    have ht2 : (1 / 5 : ℝ) * (-10 / (10 * (13 / 10))) <
        (1 / 5) * (-10 / (10 * Real.sqrt (4 - 3 * tStar))) := by
      have hdiv : 1 / (10 * Real.sqrt (4 - 3 * tStar)) < 1 / (10 * (13 / 10 : ℝ)) :=
        one_div_lt_one_div_of_lt (by norm_num) (by linarith)
      have hneg : (-10 : ℝ) / (10 * (13 / 10)) < (-10) / (10 * Real.sqrt (4 - 3 * tStar)) :=
        (div_eq_mul_one_div (-10 : ℝ) (10 * (13 / 10))) ▸
          (div_eq_mul_one_div (-10 : ℝ) (10 * Real.sqrt (4 - 3 * tStar))) ▸
          mul_lt_mul_of_neg_left hdiv (by norm_num)
      linarith
    norm_num at ht1 ht2 ⊢
    linarith
  have hLam_pos : 0 < radialLambda 3 mu120 delta120 yStar := by
    have hLam_eq : radialLambda 3 mu120 delta120 yStar =
        3 * tStar * blowupH 3 mu120 delta120 yStar 0 := by
      unfold radialLambda
      simp only [Fin.sum_univ_two, hy0, hy1]
      linear_combination -(2 - tStar) * hφ0
    rw [hLam_eq]
    have ht_pos : 0 < tStar := by linarith
    positivity
  have hGap0 : meanGap mu120 delta120 0 = -13 / 10 := by
    unfold meanGap; simp [mu120, delta120, r120, Fin.sum_univ_three]; norm_num
  have hGap1 : meanGap mu120 delta120 1 = -16 / 5 := by
    unfold meanGap; simp [mu120, delta120, r120, Fin.sum_univ_three]; norm_num
  have hGap_neg : (∑ b : Fin 2, yStar b * meanGap mu120 delta120 b) < 0 := by
    rw [Fin.sum_univ_two, hGap0, hGap1]
    simp [yStar, yOf]
    linarith
  have hGrad_pos : 0 < gradNormLead (meanGap mu120 delta120) yStar := by
    unfold gradNormLead
    have hsq_pos : 0 < (∑ b : Fin 2, yStar b * meanGap mu120 delta120 b) ^ 2 :=
      sq_pos_of_ne_zero (ne_of_lt hGap_neg)
    have hsum_nn : 0 ≤ ∑ b : Fin 2, (yStar b * meanGap mu120 delta120 b) ^ 2 :=
      Finset.sum_nonneg fun b _ => sq_nonneg _
    linarith
  have hPsi_neg : psiLead 3 mu120 delta120 yStar < 0 := by
    rw [thm13_7_psi_equilibrium_identity 3 mu120 delta120 hFlow0]
    exact mul_neg_of_neg_of_pos hGap_neg hLam_pos
  refine ⟨yStar, hyStar_prob, ht_gt, ht_lt, hFlow0, hLam_pos, hGrad_pos, hGap_neg, hPsi_neg, ?_⟩
  intro M hM
  set Ψ := psiLead 3 mu120 delta120 yStar
  set Gv := gradNormLead (meanGap mu120 delta120) yStar
  let εM : ℝ := ((-Ψ) / (M * Gv)) ^ 2
  have hratio_pos : 0 < (-Ψ) / (M * Gv) := div_pos (by linarith) (mul_pos hM hGrad_pos)
  refine ⟨εM, sq_pos_of_pos hratio_pos, ?_⟩
  intro ε hε_pos hε_lt
  have hsqrt_pos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε_pos
  have hsqrt_lt : Real.sqrt ε < (-Ψ) / (M * Gv) := by
    rw [← Real.sqrt_sq (le_of_lt hratio_pos)]
    exact Real.sqrt_lt_sqrt (le_of_lt hε_pos) hε_lt
  have hmul : Real.sqrt ε * (M * Gv) < -Ψ := (lt_div_iff₀ (mul_pos hM hGrad_pos)).mp hsqrt_lt
  have hsimpl :
      (ε ^ ((3 : ℝ) / 2) * Ψ) / (ε ^ 2 * Gv) = Ψ / (Real.sqrt ε * Gv) := by
    rw [rpow_three_halves (le_of_lt hε_pos)]
    have hs : Real.sqrt ε * Real.sqrt ε = ε := Real.mul_self_sqrt (le_of_lt hε_pos)
    have hden : ε ^ 2 * Gv = (ε * Real.sqrt ε) * (Real.sqrt ε * Gv) := by
      calc
        ε ^ 2 * Gv = (ε * (Real.sqrt ε * Real.sqrt ε)) * Gv := by rw [hs]; ring
        _ = (ε * Real.sqrt ε) * (Real.sqrt ε * Gv) := by ring
    rw [hden, mul_div_mul_left _ _ (ne_of_gt (mul_pos hε_pos hsqrt_pos))]
  rw [hsimpl, div_lt_iff₀ (mul_pos hsqrt_pos hGrad_pos)]
  linarith

/-! ## Section 2: Arbitrary-`K` One-Hot Equilibria, `π`-Cone Invariance, Lyapunov & Scale Erasure -/

/-- One-hot transverse velocity potential `w_b(y) = μ_a y_b - μ_b √y_b` (Theorem 17.8-C). -/
noncomputable def oneHotW {m : ℕ} (μa : ℝ) (μComp y : Fin m → ℝ) : Fin m → ℝ :=
  fun b => μa * y b - μComp b * Real.sqrt (y b)

/-- Weighted transverse Lagrange multiplier `λ̃(y) = ∑_b y_b w_b(y)` (Theorem 17.8-A/C). -/
noncomputable def oneHotTildeLambda {m : ℕ} (μa : ℝ) (μComp y : Fin m → ℝ) : ℝ :=
  ∑ b : Fin m, y b * oneHotW μa μComp y b

/-- Reduced one-hot transverse flow `dy_b / dτ = -κ_G y_b (w_b(y) - λ̃(y))` (Theorem 17.8-C). -/
noncomputable def oneHotTransFlow {m : ℕ} (G : ℕ) (μa : ℝ) (μComp y : Fin m → ℝ) : Fin m → ℝ :=
  fun b => -kappaG G * y b * (oneHotW μa μComp y b - oneHotTildeLambda μa μComp y)

/-- One-hot radial blowup exponent `Λ(y) = κ_G ∑_b (1 + y_b) w_b(y)` (Theorem 17.8-A). -/
noncomputable def oneHotRadialLambda {m : ℕ} (G : ℕ) (μa : ℝ) (μComp y : Fin m → ℝ) : ℝ :=
  kappaG G * ∑ b : Fin m, (1 + y b) * oneHotW μa μComp y b

/-- **Lemma 17.8-G0 (Every Closed-Simplex Equilibrium Has `λ̃ > 0` Under `(H)`)**.
If `μ_a > 0`, `μ_b ≥ 0`, and `μ_a^2 > ∑_b μ_b^2`, then **every** equilibrium `y ∈ Δ_{m-1}`
(interior OR on any boundary face!) satisfies `λ̃(y) > 0` and `Λ(y) > 0`. -/
lemma lemma17_8G0_all_equilibria_pos_lambda {m : ℕ} {μa : ℝ} {μComp y : Fin m → ℝ}
    (hμa : 0 < μa) (_hμb : ∀ b, 0 ≤ μComp b) (hH : (∑ b : Fin m, (μComp b) ^ 2) < μa ^ 2)
    (hy : IsProbVec y)
    (hEq : ∀ b : Fin m, 0 < y b → oneHotW μa μComp y b = oneHotTildeLambda μa μComp y) :
    0 < oneHotTildeLambda μa μComp y := by
  by_contra hle
  push Not at hle
  have hbound : ∀ b : Fin m, y b ≤ (μComp b / μa) ^ 2 := by
    intro b
    rcases eq_or_lt_of_le (hy.1 b) with hy0 | hy_pos
    · rw [← hy0]; exact sq_nonneg _
    · have hw : μa * y b - μComp b * Real.sqrt (y b) ≤ 0 := by
        have := hEq b hy_pos
        unfold oneHotW at this
        linarith
      have hsqrt_pos : 0 < Real.sqrt (y b) := Real.sqrt_pos.mpr hy_pos
      have hy_sq : y b = (Real.sqrt (y b)) ^ 2 := (Real.sq_sqrt (le_of_lt hy_pos)).symm
      have hmul_le : μa * Real.sqrt (y b) ≤ μComp b := by
        have : Real.sqrt (y b) * (μa * Real.sqrt (y b) - μComp b) ≤ 0 := by
          calc
            Real.sqrt (y b) * (μa * Real.sqrt (y b) - μComp b)
                = μa * (Real.sqrt (y b)) ^ 2 - μComp b * Real.sqrt (y b) := by ring
            _ = μa * y b - μComp b * Real.sqrt (y b) := by rw [← hy_sq]
            _ ≤ 0 := hw
        exact sub_nonpos.mp (nonpos_of_mul_nonpos_right this hsqrt_pos)
      have hdiv_le : Real.sqrt (y b) ≤ μComp b / μa := (le_div_iff₀ hμa).mpr (by linarith)
      rw [hy_sq]
      exact sq_le_sq' (by linarith [hsqrt_pos, hdiv_le]) hdiv_le
  have hsum_le : (1 : ℝ) ≤ (∑ b : Fin m, (μComp b) ^ 2) / μa ^ 2 := by
    rw [← hy.2]
    calc
      (∑ b : Fin m, y b) ≤ ∑ b : Fin m, (μComp b / μa) ^ 2 :=
        Finset.sum_le_sum fun b _ => hbound b
      _ = (∑ b : Fin m, (μComp b) ^ 2) / μa ^ 2 := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun b _ => div_pow (μComp b) μa 2
  have hlt1 : (∑ b : Fin m, (μComp b) ^ 2) / μa ^ 2 < 1 :=
    (div_lt_one (sq_pos_of_pos hμa)).mpr hH
  linarith

/-- **Theorem 17.8-A (Transverse Chart `Λ > 0` Interior Equilibrium Iff `μ_a^2 > ∑_{b ≠ a} μ_b^2`)**.
For `m ≥ 1` (`|A| = m + 1`), `G ≥ 2`, `μ_a > 0`, and `∀ b, μ_b > 0`:
1. There exists an interior equilibrium `y* ∈ Δ_{m-1}°` of the reduced one-hot transverse flow
   with `Λ(y*) > 0` **if and only if** `μ_a^2 > ∑_{b ≠ a} μ_b^2`;
2. Moreover, when `μ_a^2 > ∑_{b ≠ a} μ_b^2`, the interior equilibrium `y*` is **unique** among all
   interior equilibria (regardless of the sign of `Λ`), and satisfies
   `Λ(y*) = (m + 1) κ_G λ̃(y*) > 0`. -/
theorem thm17_8A_chart_pos_equilibrium_iff {m : ℕ} (hm : 1 ≤ m) {G : ℕ} (hG : 2 ≤ G)
    {μa : ℝ} (hμa : 0 < μa) {μComp : Fin m → ℝ} (hμComp : ∀ b, 0 < μComp b) :
    ((∃ yStar : Fin m → ℝ,
        IsStrictProbVec yStar ∧
        (∀ b : Fin m, oneHotTransFlow G μa μComp yStar b = 0) ∧
        0 < oneHotRadialLambda G μa μComp yStar) ↔
      (∑ b : Fin m, (μComp b) ^ 2) < μa ^ 2) ∧
    ((∑ b : Fin m, (μComp b) ^ 2) < μa ^ 2 →
      ∃! yStar : Fin m → ℝ,
        IsStrictProbVec yStar ∧
        (∀ b : Fin m, oneHotTransFlow G μa μComp yStar b = 0)) := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  -- Helper: at any interior equilibrium `y`, `oneHotW y b = oneHotTildeLambda y` and
  -- `oneHotRadialLambda y = (m + 1) * κ_G * oneHotTildeLambda y`
  have hint_eq :
      ∀ y : Fin m → ℝ, IsStrictProbVec y →
        ((∀ b, oneHotTransFlow G μa μComp y b = 0) ↔
          (∀ b, oneHotW μa μComp y b = oneHotTildeLambda μa μComp y)) := by
    intro y hy
    constructor
    · intro hF b
      have hb := hF b
      unfold oneHotTransFlow at hb
      have hne : -kappaG G * y b ≠ 0 :=
        mul_ne_zero (neg_ne_zero.mpr (ne_of_gt hκ_pos)) (ne_of_gt (hy.1 b))
      exact sub_eq_zero.mp ((mul_eq_zero.mp hb).resolve_left hne)
    · intro hW b
      unfold oneHotTransFlow
      rw [hW b, sub_self, mul_zero]
  have hLam_at_eq :
      ∀ y : Fin m → ℝ, IsStrictProbVec y →
        (∀ b, oneHotW μa μComp y b = oneHotTildeLambda μa μComp y) →
        oneHotRadialLambda G μa μComp y =
          ((m : ℝ) + 1) * kappaG G * oneHotTildeLambda μa μComp y := by
    intro y hy hW
    unfold oneHotRadialLambda
    simp_rw [hW]
    rw [← Finset.sum_mul, Finset.sum_add_distrib, hy.2, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  -- Closed-form root curve `v_b(λ) = (μ_b + √(μ_b^2 + 4 μ_a λ)) / (2 μ_a)` for `λ ≥ 0`
  let vCurve (b : Fin m) (lam : ℝ) : ℝ :=
    (μComp b + Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam)) / (2 * μa)
  let F (lam : ℝ) : ℝ := ∑ b : Fin m, (vCurve b lam) ^ 2
  have hv_strictMono : ∀ b : Fin m, StrictMonoOn (vCurve b) (Set.Ici 0) := by
    intro b l1 hl1 l2 hl2 hlt
    dsimp [vCurve]
    have hrad : (μComp b) ^ 2 + 4 * μa * l1 < (μComp b) ^ 2 + 4 * μa * l2 := by nlinarith
    have hnn1 : 0 ≤ (μComp b) ^ 2 + 4 * μa * l1 := by
      have : 0 ≤ l1 := hl1
      nlinarith [sq_nonneg (μComp b)]
    have hsq_lt : Real.sqrt ((μComp b) ^ 2 + 4 * μa * l1) <
        Real.sqrt ((μComp b) ^ 2 + 4 * μa * l2) := Real.sqrt_lt_sqrt hnn1 hrad
    exact (div_lt_div_iff_of_pos_right (by linarith)).mpr (by linarith)
  have hv_pos : ∀ b : Fin m, ∀ lam : ℝ, 0 ≤ lam → 0 < vCurve b lam := by
    intro b lam hlam
    dsimp [vCurve]
    have h1 : 0 ≤ Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam) := Real.sqrt_nonneg _
    exact div_pos (by linarith [hμComp b]) (by linarith)
  have hF_strictMono : StrictMonoOn F (Set.Ici 0) := by
    intro l1 hl1 l2 hl2 hlt
    dsimp [F]
    have hb0 : Fin m := ⟨0, lt_of_lt_of_le Nat.zero_lt_one hm⟩
    refine Finset.sum_lt_sum (fun b _ => ?_) ⟨hb0, Finset.mem_univ hb0, ?_⟩
    · have hv1 := hv_pos b l1 hl1
      have hv_lt := hv_strictMono b hl1 hl2 hlt
      nlinarith
    · have hv1 := hv_pos hb0 l1 hl1
      have hv_lt := hv_strictMono hb0 hl1 hl2 hlt
      nlinarith
  have hv_quad : ∀ b : Fin m, ∀ lam : ℝ, 0 ≤ lam →
      μa * (vCurve b lam) ^ 2 - μComp b * (vCurve b lam) = lam := by
    intro b lam hlam
    dsimp [vCurve]
    have hnn : 0 ≤ (μComp b) ^ 2 + 4 * μa * lam := by nlinarith [sq_nonneg (μComp b)]
    set s := Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam)
    have hsq : s ^ 2 = (μComp b) ^ 2 + 4 * μa * lam := Real.sq_sqrt hnn
    have hμa_ne : 2 * μa ≠ 0 := ne_of_gt (by linarith)
    field_simp [hμa_ne]
    nlinarith [hsq]
  have hv_unique_pos_root :
      ∀ (b : Fin m) (v lam : ℝ), 0 < v → 0 < lam →
        μa * v ^ 2 - μComp b * v = lam → v = vCurve b lam := by
    intro b v lam hv_pos' hlam_pos hquad
    have hprod :
        μa * (v - vCurve b lam) *
          (v + (Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam) - μComp b) / (2 * μa)) = 0 := by
      dsimp [vCurve]
      have hnn : 0 ≤ (μComp b) ^ 2 + 4 * μa * lam := by nlinarith [sq_nonneg (μComp b)]
      set s := Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam)
      have hsq : s ^ 2 = (μComp b) ^ 2 + 4 * μa * lam := Real.sq_sqrt hnn
      have h2μ : 2 * μa ≠ 0 := ne_of_gt (by linarith)
      field_simp [h2μ]
      nlinarith [hquad, hsq]
    have hsecond_pos :
        0 < v + (Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam) - μComp b) / (2 * μa) := by
      have hgt : μComp b < Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam) := by
        rw [Real.lt_sqrt (le_of_lt (hμComp b))]
        nlinarith
      have hdiv_pos : 0 < (Real.sqrt ((μComp b) ^ 2 + 4 * μa * lam) - μComp b) / (2 * μa) :=
        div_pos (by linarith) (by linarith)
      linarith
    have hfirst_zero : μa * (v - vCurve b lam) = 0 :=
      (mul_eq_zero.mp hprod).resolve_right (ne_of_gt hsecond_pos)
    have : v - vCurve b lam = 0 := (mul_eq_zero.mp hfirst_zero).resolve_left (ne_of_gt hμa)
    linarith
  -- Construct existence helper when `∑ μ_b^2 < μ_a^2`
  have hexists_of_H :
      (∑ b : Fin m, (μComp b) ^ 2) < μa ^ 2 →
        ∃ yStar : Fin m → ℝ,
          IsStrictProbVec yStar ∧
          (∀ b : Fin m, oneHotTransFlow G μa μComp yStar b = 0) ∧
          0 < oneHotRadialLambda G μa μComp yStar := by
    intro hH
    have hF0 : F 0 = (∑ b : Fin m, (μComp b) ^ 2) / μa ^ 2 := by
      dsimp [F, vCurve]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp only [mul_zero, add_zero, Real.sqrt_sq (le_of_lt (hμComp b))]
      field_simp [ne_of_gt hμa]
      ring
    have hF0_lt1 : F 0 < 1 := by
      rw [hF0]; exact (div_lt_one (sq_pos_of_pos hμa)).mpr hH
    have hF_hi : 1 < F μa := by
      dsimp [F]
      have hb0 : Fin m := ⟨0, lt_of_lt_of_le Nat.zero_lt_one hm⟩
      have hvb0_gt1 : 1 < vCurve hb0 μa := by
        dsimp [vCurve]
        have hsq_gt : 2 * μa ≤ Real.sqrt ((μComp hb0) ^ 2 + 4 * μa * μa) := by
          rw [Real.le_sqrt (by linarith) (by nlinarith [sq_nonneg (μComp hb0)])]
          nlinarith [sq_nonneg (μComp hb0)]
        rw [one_lt_div (by linarith)]
        linarith [hμComp hb0]
      have hrest_nn : 0 ≤ ∑ b ∈ Finset.univ.erase hb0, (vCurve b μa) ^ 2 :=
        Finset.sum_nonneg fun b _ => sq_nonneg _
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ hb0)]
      nlinarith
    have hContF : ContinuousOn F (Set.Icc 0 μa) := by
      refine continuousOn_finsetSum Finset.univ fun b _ => ?_
      refine ContinuousOn.pow ?_ 2
      refine ContinuousOn.div ?_ continuousOn_const (fun _ _ => ne_of_gt (by linarith))
      exact continuousOn_const.add (Real.continuous_sqrt.comp_continuousOn
        (continuousOn_const.add (continuousOn_const.mul continuousOn_id)))
    obtain ⟨lamStar, hlam_mem, hFlam⟩ :=
      intermediate_value_Icc (le_of_lt hμa) hContF ⟨le_of_lt hF0_lt1, le_of_lt hF_hi⟩
    have hlam_pos : 0 < lamStar := by
      rcases eq_or_lt_of_le hlam_mem.1 with h0 | hgt
      · exfalso; rw [← h0] at hFlam; linarith
      · exact hgt
    let yStar : Fin m → ℝ := fun b => (vCurve b lamStar) ^ 2
    have hy_strict : IsStrictProbVec yStar :=
      ⟨fun b => sq_pos_of_pos (hv_pos b lamStar (le_of_lt hlam_pos)), hFlam⟩
    have hW_lam : ∀ b : Fin m, oneHotW μa μComp yStar b = lamStar := by
      intro b
      unfold oneHotW
      dsimp [yStar]
      rw [Real.sqrt_sq (le_of_lt (hv_pos b lamStar (le_of_lt hlam_pos)))]
      exact hv_quad b lamStar (le_of_lt hlam_pos)
    have hTilde_eq : oneHotTildeLambda μa μComp yStar = lamStar := by
      unfold oneHotTildeLambda
      simp_rw [hW_lam]
      rw [← Finset.sum_mul, hy_strict.2, one_mul]
    have hW_eq : ∀ b, oneHotW μa μComp yStar b = oneHotTildeLambda μa μComp yStar := by
      intro b; rw [hW_lam b, hTilde_eq]
    have hFlow0 : ∀ b, oneHotTransFlow G μa μComp yStar b = 0 :=
      (hint_eq yStar hy_strict).mpr hW_eq
    have hLam_pos : 0 < oneHotRadialLambda G μa μComp yStar := by
      rw [hLam_at_eq yStar hy_strict hW_eq, hTilde_eq]
      have hm_pos : (0 : ℝ) < (m : ℝ) + 1 := by positivity
      positivity
    exact ⟨yStar, hy_strict, hFlow0, hLam_pos⟩
  constructor
  · constructor
    · rintro ⟨yStar, hy_strict, hFlow, hLam_pos⟩
      have hW_eq := (hint_eq yStar hy_strict).mp hFlow
      have hlam_pos : 0 < oneHotTildeLambda μa μComp yStar := by
        rw [hLam_at_eq yStar hy_strict hW_eq] at hLam_pos
        have hm_pos : 0 < ((m : ℝ) + 1) * kappaG G := by positivity
        exact pos_of_mul_pos_right hLam_pos (le_of_lt hm_pos)
      -- Each `yStar b > (μ_b / μ_a)^2` because `μ_a y*_b - μ_b √y*_b = λ̃ > 0`!
      have hy_gt : ∀ b : Fin m, (μComp b / μa) ^ 2 < yStar b := by
        intro b
        have hw : 0 < μa * yStar b - μComp b * Real.sqrt (yStar b) := by
          have := hW_eq b; unfold oneHotW at this; linarith
        have hv_pos' : 0 < Real.sqrt (yStar b) := Real.sqrt_pos.mpr (hy_strict.1 b)
        have hy_sq : yStar b = (Real.sqrt (yStar b)) ^ 2 :=
          (Real.sq_sqrt (le_of_lt (hy_strict.1 b))).symm
        have hgt_div : μComp b / μa < Real.sqrt (yStar b) := by
          rw [div_lt_iff₀ hμa]
          have hsp : Real.sqrt (yStar b) * Real.sqrt (yStar b) = yStar b :=
            Real.mul_self_sqrt (le_of_lt (hy_strict.1 b))
          have : 0 < Real.sqrt (yStar b) * (μa * Real.sqrt (yStar b) - μComp b) := by
            nlinarith [hw, hsp]
          have := pos_of_mul_pos_right this (le_of_lt hv_pos')
          linarith
        rw [hy_sq]
        have hdiv_pos : 0 < μComp b / μa := div_pos (hμComp b) hμa
        nlinarith
      have hb0 : Fin m := ⟨0, lt_of_lt_of_le Nat.zero_lt_one hm⟩
      have hsum_lt : (∑ b : Fin m, (μComp b / μa) ^ 2) < 1 := by
        rw [← hy_strict.2]
        exact Finset.sum_lt_sum (fun b _ => le_of_lt (hy_gt b))
          ⟨hb0, Finset.mem_univ hb0, hy_gt hb0⟩
      have hsum_eq : (∑ b : Fin m, (μComp b / μa) ^ 2) = (∑ b : Fin m, (μComp b) ^ 2) / μa ^ 2 := by
        rw [Finset.sum_div]
        refine Finset.sum_congr rfl fun b _ => div_pow (μComp b) μa 2
      rw [hsum_eq, div_lt_one (sq_pos_of_pos hμa)] at hsum_lt
      exact hsum_lt
    · exact hexists_of_H
  · intro hH
    obtain ⟨yStar, hy_strict, hFlow, _⟩ := hexists_of_H hH
    refine ⟨yStar, ⟨hy_strict, hFlow⟩, ?_⟩
    rintro y' ⟨hy'_strict, hFlow'⟩
    have hW_Star := (hint_eq yStar hy_strict).mp hFlow
    have hW_y' := (hint_eq y' hy'_strict).mp hFlow'
    have hlam_Star : 0 < oneHotTildeLambda μa μComp yStar :=
      lemma17_8G0_all_equilibria_pos_lambda hμa (fun b => le_of_lt (hμComp b)) hH
        hy_strict.isProbVec (fun b _ => hW_Star b)
    have hlam_y' : 0 < oneHotTildeLambda μa μComp y' :=
      lemma17_8G0_all_equilibria_pos_lambda hμa (fun b => le_of_lt (hμComp b)) hH
        hy'_strict.isProbVec (fun b _ => hW_y' b)
    set lamS := oneHotTildeLambda μa μComp yStar
    set lamY := oneHotTildeLambda μa μComp y'
    have hyS_curve : ∀ b, yStar b = (vCurve b lamS) ^ 2 := by
      intro b
      have hv_eq := hv_unique_pos_root b (Real.sqrt (yStar b)) lamS
        (Real.sqrt_pos.mpr (hy_strict.1 b)) hlam_Star (by
          rw [Real.sq_sqrt (le_of_lt (hy_strict.1 b))]
          exact hW_Star b)
      rw [← hv_eq, Real.sq_sqrt (le_of_lt (hy_strict.1 b))]
    have hyY_curve : ∀ b, y' b = (vCurve b lamY) ^ 2 := by
      intro b
      have hv_eq := hv_unique_pos_root b (Real.sqrt (y' b)) lamY
        (Real.sqrt_pos.mpr (hy'_strict.1 b)) hlam_y' (by
          rw [Real.sq_sqrt (le_of_lt (hy'_strict.1 b))]
          exact hW_y' b)
      rw [← hv_eq, Real.sq_sqrt (le_of_lt (hy'_strict.1 b))]
    have hF_eq : F lamY = F lamS := by
      dsimp [F]
      rw [← Finset.sum_congr rfl (fun b _ => hyY_curve b),
        ← Finset.sum_congr rfl (fun b _ => hyS_curve b),
        hy'_strict.2, hy_strict.2]
    have hlam_eq : lamY = lamS :=
      hF_strictMono.injOn (le_of_lt hlam_y') (le_of_lt hlam_Star) hF_eq
    funext b
    rw [hyY_curve b, hyS_curve b, hlam_eq]

/-! ### Original One-Hot Simplex Flow: Absence of Interior Equilibria (Theorem 17.8-D1) & `π`-Cone -/

/-- Original one-hot drift potential `Φ_c(π) = κ_G [ μ_c / √(π_c(1-π_c)) - ∑_d μ_d √(π_d/(1-π_d)) ]`
on the full simplex `Δ_K°` (`proof/17` Prop 17.1 & Theorem 17.8-D1). -/
noncomputable def oneHotDriftPot {K : ℕ} (G : ℕ) (μ π : Fin K → ℝ) : Fin K → ℝ :=
  fun c =>
    kappaG G *
      (μ c / Real.sqrt (π c * (1 - π c)) -
        ∑ d : Fin K, μ d * Real.sqrt (π d / (1 - π d)))

/-- Original one-hot tabular softmax flow `dπ_c / dt = π_c (π_c Φ_c(π) - ∑_d π_d^2 Φ_d(π))`
(`proof/17` §17.8.5). -/
noncomputable def oneHotSimplexFlow {K : ℕ} (G : ℕ) (μ π : Fin K → ℝ) : Fin K → ℝ :=
  fun c =>
    π c * (π c * oneHotDriftPot G μ π c - ∑ d : Fin K, (π d) ^ 2 * oneHotDriftPot G μ π d)

/-- **Theorem 17.8-D1 (Necessary Condition for Interior Equilibria & Non-Existence Under `(H)`)**.
Let `K ≥ 3`, `G ≥ 2`, and `μ ∈ Δ_K°`:
1. If `π ∈ Δ_K°` is an interior equilibrium of the original one-hot flow
   (`∀ c, oneHotSimplexFlow G μ π c = 0`), then for **every** `c : Fin K`,
   `(μ c)^2 < ∑_{b ≠ c} (μ b)^2`;
2. Consequently, whenever there exists an action `a` with `(μ a)^2 ≥ ∑_{b ≠ a} (μ b)^2`
   (and in particular under `(H): (μ a)^2 > ∑_{b ≠ a} (μ b)^2`), the original one-hot flow has
   **no** interior equilibrium on `Δ_K°`! -/
theorem thm17_8D1_original_flow_no_interior_equilibrium {K : ℕ} (hK : 3 ≤ K) {G : ℕ} (hG : 2 ≤ G)
    {μ : Fin K → ℝ} (hμ : IsStrictProbVec μ) :
    (∀ π : Fin K → ℝ, IsStrictProbVec π →
      (∀ c : Fin K, oneHotSimplexFlow G μ π c = 0) →
      ∀ c : Fin K, (μ c) ^ 2 < ∑ b ∈ Finset.univ.erase c, (μ b) ^ 2) ∧
    ((∃ a : Fin K, (∑ b ∈ Finset.univ.erase a, (μ b) ^ 2) ≤ (μ a) ^ 2) →
      ¬ ∃ π : Fin K → ℝ, IsStrictProbVec π ∧ ∀ c : Fin K, oneHotSimplexFlow G μ π c = 0) := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hK_pos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hK)
  have hnec :
      ∀ π : Fin K → ℝ, IsStrictProbVec π →
        (∀ c : Fin K, oneHotSimplexFlow G μ π c = 0) →
        ∀ c : Fin K, (μ c) ^ 2 < ∑ b ∈ Finset.univ.erase c, (μ b) ^ 2 := by
    intro π hπ hEq c
    have hπ_lt1 : ∀ d : Fin K, π d < 1 := by
      intro d
      have hrest : 0 < ∑ e ∈ Finset.univ.erase d, π e := by
        have hcard : 2 ≤ (Finset.univ.erase d).card := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ d), Finset.card_univ, Fintype.card_fin]
          omega
        obtain ⟨e0, he0⟩ := Finset.card_pos.mp (lt_of_lt_of_le Nat.zero_lt_two hcard)
        exact Finset.sum_pos' (fun e _ => le_of_lt (hπ.1 e)) ⟨e0, he0, hπ.1 e0⟩
      have hsplit := Finset.add_sum_erase Finset.univ π (Finset.mem_univ d)
      linarith [hπ.2]
    set m : ℝ := ∑ d : Fin K, (π d) ^ 2 * oneHotDriftPot G μ π d
    have hπΦ_eq : ∀ d : Fin K, π d * oneHotDriftPot G μ π d = m := by
      intro d
      have hd := hEq d
      unfold oneHotSimplexFlow at hd
      have hdiff := (mul_eq_zero.mp hd).resolve_left (ne_of_gt (hπ.1 d))
      exact sub_eq_zero.mp hdiff
    -- Sum `π_d Φ_d = m` over all `d : Fin K` to prove `m = 0`!
    have hpi_ratio : ∀ d : Fin K,
        π d * (μ d / Real.sqrt (π d * (1 - π d))) = μ d * Real.sqrt (π d / (1 - π d)) := by
      intro d
      have hp_pos : 0 < π d := hπ.1 d
      have hq_pos : 0 < 1 - π d := by linarith [hπ_lt1 d]
      rw [Real.sqrt_mul (le_of_lt hp_pos), Real.sqrt_div (le_of_lt hp_pos)]
      have hsp : Real.sqrt (π d) * Real.sqrt (π d) = π d := Real.mul_self_sqrt (le_of_lt hp_pos)
      have hsp_ne : Real.sqrt (π d) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp_pos)
      have hsq_ne : Real.sqrt (1 - π d) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hq_pos)
      field_simp [hsp_ne, hsq_ne]
      rw [sq, hsp]; ring
    have hsum_πΦ : ∑ d : Fin K, π d * oneHotDriftPot G μ π d = 0 := by
      unfold oneHotDriftPot
      set S : ℝ := ∑ e : Fin K, μ e * Real.sqrt (π e / (1 - π e))
      have hterm : ∀ d : Fin K,
          π d * (kappaG G * (μ d / Real.sqrt (π d * (1 - π d)) - S)) =
            kappaG G * (μ d * Real.sqrt (π d / (1 - π d)) - π d * S) := by
        intro d
        calc
          π d * (kappaG G * (μ d / Real.sqrt (π d * (1 - π d)) - S))
              = kappaG G * (π d * (μ d / Real.sqrt (π d * (1 - π d))) - π d * S) := by ring
          _ = kappaG G * (μ d * Real.sqrt (π d / (1 - π d)) - π d * S) := by rw [hpi_ratio d]
      simp_rw [hterm]
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, hπ.2, one_mul]
      change kappaG G * (S - S) = 0
      ring
    have hm_zero : m = 0 := by
      have hKm : (K : ℝ) * m = 0 := by
        calc
          (K : ℝ) * m = ∑ _d : Fin K, m := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ = ∑ d : Fin K, π d * oneHotDriftPot G μ π d :=
            Finset.sum_congr rfl fun d _ => (hπΦ_eq d).symm
          _ = 0 := hsum_πΦ
      exact (mul_eq_zero.mp hKm).resolve_left (ne_of_gt hK_pos)
    set S : ℝ := ∑ e : Fin K, μ e * Real.sqrt (π e / (1 - π e))
    have hμ_prop : ∀ d : Fin K, μ d = S * Real.sqrt (π d * (1 - π d)) := by
      intro d
      have hd0 : π d * oneHotDriftPot G μ π d = 0 := (hπΦ_eq d).trans hm_zero
      have hΦ0 : oneHotDriftPot G μ π d = 0 :=
        (mul_eq_zero.mp hd0).resolve_left (ne_of_gt (hπ.1 d))
      unfold oneHotDriftPot at hΦ0
      have hdiff0 : μ d / Real.sqrt (π d * (1 - π d)) - S = 0 :=
        (mul_eq_zero.mp hΦ0).resolve_left (ne_of_gt hκ_pos)
      have hs_pos : 0 < Real.sqrt (π d * (1 - π d)) :=
        Real.sqrt_pos.mpr (mul_pos (hπ.1 d) (by linarith [hπ_lt1 d]))
      exact (div_eq_iff (ne_of_gt hs_pos)).mp (sub_eq_zero.mp hdiff0)
    have hS_pos : 0 < S := by
      have h0 := hμ_prop c
      have hs_pos : 0 < Real.sqrt (π c * (1 - π c)) :=
        Real.sqrt_pos.mpr (mul_pos (hπ.1 c) (by linarith [hπ_lt1 c]))
      exact pos_of_mul_pos_left (h0 ▸ hμ.1 c) (le_of_lt hs_pos)
    have hμ_sq : ∀ d : Fin K, (μ d) ^ 2 = S ^ 2 * (π d * (1 - π d)) := by
      intro d
      rw [hμ_prop d, mul_pow, Real.sq_sqrt (le_of_lt (mul_pos (hπ.1 d) (by linarith [hπ_lt1 d])))]
    -- Prove `2 π_c (1 - π_c) < ∑_d π_d (1 - π_d)` for `K ≥ 3`!
    have h1_sub_πc : 1 - π c = ∑ d ∈ Finset.univ.erase c, π d := by
      have := Finset.add_sum_erase Finset.univ π (Finset.mem_univ c)
      linarith [hπ.2]
    have hkey_id :
        (∑ d ∈ Finset.univ.erase c, π d * (1 - π d)) - π c * (1 - π c) =
          (∑ d ∈ Finset.univ.erase c, π d) ^ 2 - ∑ d ∈ Finset.univ.erase c, (π d) ^ 2 := by
      calc
        (∑ d ∈ Finset.univ.erase c, π d * (1 - π d)) - π c * (1 - π c)
            = (∑ d ∈ Finset.univ.erase c, (π d * π c + π d * ((1 - π c) - π d))) -
                π c * (1 - π c) := by
              congr 1; refine Finset.sum_congr rfl fun d _ => by ring
        _ = (∑ d ∈ Finset.univ.erase c, π d) * π c +
              (∑ d ∈ Finset.univ.erase c, π d) * (1 - π c) -
              (∑ d ∈ Finset.univ.erase c, (π d) ^ 2) - π c * (1 - π c) := by
              have hsplit :
                  (∑ d ∈ Finset.univ.erase c, (π d * π c + π d * ((1 - π c) - π d))) =
                    (∑ d ∈ Finset.univ.erase c, π d * π c) +
                      (∑ d ∈ Finset.univ.erase c, π d * (1 - π c)) -
                      ∑ d ∈ Finset.univ.erase c, (π d) ^ 2 := by
                rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
                refine Finset.sum_congr rfl fun d _ => by ring
              rw [hsplit, ← Finset.sum_mul, ← Finset.sum_mul]
        _ = (∑ d ∈ Finset.univ.erase c, π d) ^ 2 - ∑ d ∈ Finset.univ.erase c, (π d) ^ 2 := by
              rw [h1_sub_πc]; ring
    -- Off-diagonal sum `(∑_{d ≠ c} π_d)^2 - ∑_{d ≠ c} π_d^2 > 0` since `|(univ.erase c)| ≥ 2`!
    have hoff_pos :
        0 < (∑ d ∈ Finset.univ.erase c, π d) ^ 2 - ∑ d ∈ Finset.univ.erase c, (π d) ^ 2 := by
      have hcard : 2 ≤ (Finset.univ.erase c).card := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ c), Finset.card_univ, Fintype.card_fin]
        omega
      obtain ⟨d1, hd1⟩ := Finset.card_pos.mp (lt_of_lt_of_le Nat.zero_lt_two hcard)
      have hcard2 : 1 ≤ ((Finset.univ.erase c).erase d1).card := by
        rw [Finset.card_erase_of_mem hd1]; omega
      obtain ⟨d2, hd2⟩ := Finset.card_pos.mp (lt_of_lt_of_le Nat.zero_lt_one hcard2)
      rw [sq, Finset.sum_mul_sum]
      have hdiag :
          (∑ d ∈ Finset.univ.erase c, ∑ e ∈ Finset.univ.erase c, π d * π e) -
              (∑ d ∈ Finset.univ.erase c, (π d) ^ 2) =
            ∑ d ∈ Finset.univ.erase c, ∑ e ∈ (Finset.univ.erase c).erase d, π d * π e := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun d hd => ?_
        rw [← Finset.add_sum_erase (Finset.univ.erase c) _ hd]
        ring
      rw [hdiag]
      refine Finset.sum_pos' (fun d _ => Finset.sum_nonneg fun e _ =>
        mul_nonneg (le_of_lt (hπ.1 d)) (le_of_lt (hπ.1 e))) ⟨d1, hd1, ?_⟩
      exact Finset.sum_pos' (fun e _ => mul_nonneg (le_of_lt (hπ.1 d1)) (le_of_lt (hπ.1 e)))
        ⟨d2, hd2, mul_pos (hπ.1 d1) (hπ.1 d2)⟩
    rw [hμ_sq c]
    have hsum_μb :
        (∑ b ∈ Finset.univ.erase c, (μ b) ^ 2) =
          S ^ 2 * ∑ b ∈ Finset.univ.erase c, π b * (1 - π b) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => hμ_sq b
    rw [hsum_μb]
    exact mul_lt_mul_of_pos_left (by linarith) (sq_pos_of_pos hS_pos)
  refine ⟨hnec, ?_⟩
  rintro ⟨a, ha⟩ ⟨π, hπ, hEq⟩
  have hlt := hnec π hπ hEq a
  linarith

/-- Closed log-ratio cone `B̄_a = {π ∈ Δ_K° : ∀ b ≠ a, μ_a π_a ≥ μ_b π_b}` (Proposition 17.8-B). -/
def inLogRatioCone {K : ℕ} (μ π : Fin K → ℝ) (a : Fin K) : Prop :=
  ∀ b : Fin K, b ≠ a → μ b * π b ≤ μ a * π a

/-- **Proposition 17.8-B (Log-Ratio `π`-Cone Facet Positive Invariance & Persistence Lower Bound)**.
For `K ≥ 3`, `G ≥ 2`, `μ ∈ Δ_K°`, and fixed action `a : Fin K`:
1. **(Facet Invariance under `μ_a ≥ max_{b ≠ a} μ_b`)**: If `∀ b ≠ a, μ_b ≤ μ_a`, then at any
   interior point `π ∈ Δ_K°` lying on a cone facet `μ_a π_a = μ_b π_b` (`b ≠ a`), the inward
   normal velocity is nonnegative: `μ_a (dπ_a/dt) - μ_b (dπ_b/dt) ≥ 0`;
2. **(Persistence Lower Bound)**: Every `π ∈ Δ_K°` in `B̄_a` satisfies
   `π_a ≥ 1 / (1 + ∑_{b ≠ a} (μ_a / μ_b)) > 0`;
3. **(Exact Facet Exit Counterexample when `μ_a < μ_b`)**: For `K = 3, G = 3`,
   `μ = (7/20, 1/2, 3/20)` (`μ_0 < μ_1`) and facet point `π = (1/4, 7/40, 23/40) ∈ B̄_0`
   (`μ_0 π_0 = 7/80 = μ_1 π_1`), the flow strictly exits the cone:
   `μ_0 (dπ_0/dt) - μ_1 (dπ_1/dt) < 0`. -/
theorem prop17_8B_pi_cone_positive_invariance :
    (∀ {K G : ℕ}, 2 ≤ G →
      ∀ {μ π : Fin K → ℝ}, IsStrictProbVec μ → IsStrictProbVec π →
      ∀ (a b : Fin K), b ≠ a → μ b ≤ μ a →
        μ a * π a = μ b * π b →
        0 ≤ μ a * oneHotSimplexFlow G μ π a - μ b * oneHotSimplexFlow G μ π b) ∧
    (∀ {K : ℕ} {μ π : Fin K → ℝ}, IsStrictProbVec μ → IsProbVec π →
      ∀ a : Fin K, inLogRatioCone μ π a →
        1 / (1 + ∑ b ∈ Finset.univ.erase a, μ a / μ b) ≤ π a) ∧
    (let μ0 : Fin 3 → ℝ := ![7 / 20, 1 / 2, 3 / 20]
     let π0 : Fin 3 → ℝ := ![1 / 4, 7 / 40, 23 / 40]
     inLogRatioCone μ0 π0 0 ∧
     μ0 0 * π0 0 = μ0 1 * π0 1 ∧
     μ0 0 * oneHotSimplexFlow 3 μ0 π0 0 - μ0 1 * oneHotSimplexFlow 3 μ0 π0 1 < 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro K G hG μ π hμ hπ a b hba hμ_le hfacet
    have hκ_pos : 0 < kappaG G := kappaG_pos hG
    set c : ℝ := μ a * π a
    have hc_pos : 0 < c := mul_pos (hμ.1 a) (hπ.1 a)
    have hπ_sum_le1 : π a + π b ≤ 1 := by
      have ha_mem : a ∈ Finset.univ := Finset.mem_univ a
      have hb_mem : b ∈ Finset.univ.erase a := Finset.mem_erase.mpr ⟨hba, Finset.mem_univ b⟩
      have hrest : 0 ≤ ∑ d ∈ (Finset.univ.erase a).erase b, π d :=
        Finset.sum_nonneg fun d _ => le_of_lt (hπ.1 d)
      have h1 := Finset.add_sum_erase Finset.univ π ha_mem
      have h2 := Finset.add_sum_erase (Finset.univ.erase a) π hb_mem
      linarith [hπ.2]
    have hπa_le_πb : π a ≤ π b := by
      have h1 : μ b * π a ≤ μ b * π b := by
        calc
          μ b * π a ≤ μ a * π a := mul_le_mul_of_nonneg_right hμ_le (le_of_lt (hπ.1 a))
          _ = μ b * π b := hfacet
      exact le_of_mul_le_mul_left h1 (hμ.1 b)
    have hπb_lt1 : π b < 1 := by linarith [hπ.1 a]
    have hπa_lt1 : π a < 1 := lt_of_le_of_lt hπa_le_πb hπb_lt1
    -- Exact facet normal derivative formula (17.8.1):
    -- `μ_a dπ_a/dt - μ_b dπ_b/dt = c (π_a Φ_a - π_b Φ_b)`
    have hfacet_diff :
        μ a * oneHotSimplexFlow G μ π a - μ b * oneHotSimplexFlow G μ π b =
          c * (π a * oneHotDriftPot G μ π a - π b * oneHotDriftPot G μ π b) := by
      unfold oneHotSimplexFlow
      have hcb : μ b * π b = c := hfacet.symm
      calc
        μ a * (π a * (π a * oneHotDriftPot G μ π a - ∑ d, (π d) ^ 2 * oneHotDriftPot G μ π d)) -
            μ b * (π b * (π b * oneHotDriftPot G μ π b - ∑ d, (π d) ^ 2 * oneHotDriftPot G μ π d))
            = (μ a * π a) * (π a * oneHotDriftPot G μ π a - ∑ d, (π d) ^ 2 * oneHotDriftPot G μ π d) -
                (μ b * π b) * (π b * oneHotDriftPot G μ π b - ∑ d, (π d) ^ 2 * oneHotDriftPot G μ π d) := by
              ring
        _ = c * (π a * oneHotDriftPot G μ π a - π b * oneHotDriftPot G μ π b) := by
              rw [show μ a * π a = c from rfl, hcb]; ring
    rw [hfacet_diff]
    refine mul_nonneg (le_of_lt hc_pos) ?_
    -- Simplify `π_d * (μ_d / √(π_d (1 - π_d))) = μ_d * √(π_d / (1 - π_d))`
    let tRatio (d : Fin K) : ℝ := Real.sqrt (π d / (1 - π d))
    have hratio : ∀ d : Fin K, 0 < 1 - π d →
        π d * (μ d / Real.sqrt (π d * (1 - π d))) = μ d * tRatio d := by
      intro d hq_pos
      dsimp [tRatio]
      have hp_pos := hπ.1 d
      rw [Real.sqrt_mul (le_of_lt hp_pos), Real.sqrt_div (le_of_lt hp_pos)]
      have hsp : Real.sqrt (π d) * Real.sqrt (π d) = π d := Real.mul_self_sqrt (le_of_lt hp_pos)
      have hsp_ne : Real.sqrt (π d) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp_pos)
      have hsq_ne : Real.sqrt (1 - π d) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hq_pos)
      field_simp [hsp_ne, hsq_ne]
      rw [sq, hsp]; ring
    unfold oneHotDriftPot
    have ha_q : 0 < 1 - π a := by linarith
    have hb_q : 0 < 1 - π b := by linarith
    have hrew_ab :
        π a * (kappaG G * (μ a / Real.sqrt (π a * (1 - π a)) - ∑ d, μ d * tRatio d)) -
          π b * (kappaG G * (μ b / Real.sqrt (π b * (1 - π b)) - ∑ d, μ d * tRatio d)) =
        kappaG G *
          ((μ a * tRatio a - μ b * tRatio b) - (π a - π b) * ∑ d, μ d * tRatio d) := by
      have ha1 := hratio a ha_q
      have hb1 := hratio b hb_q
      calc
        π a * (kappaG G * (μ a / Real.sqrt (π a * (1 - π a)) - ∑ d, μ d * tRatio d)) -
            π b * (kappaG G * (μ b / Real.sqrt (π b * (1 - π b)) - ∑ d, μ d * tRatio d))
            = kappaG G *
                ((π a * (μ a / Real.sqrt (π a * (1 - π a))) -
                  π b * (μ b / Real.sqrt (π b * (1 - π b)))) -
                  (π a - π b) * ∑ d, μ d * tRatio d) := by ring
        _ = kappaG G *
              ((μ a * tRatio a - μ b * tRatio b) - (π a - π b) * ∑ d, μ d * tRatio d) := by
              rw [ha1, hb1]
    change 0 ≤
      π a * (kappaG G * (μ a / Real.sqrt (π a * (1 - π a)) - ∑ d, μ d * tRatio d)) -
        π b * (kappaG G * (μ b / Real.sqrt (π b * (1 - π b)) - ∑ d, μ d * tRatio d))
    rw [hrew_ab]
    refine mul_nonneg (le_of_lt hκ_pos) ?_
    -- Split `∑ d, μ_d t_d` into `a`, `b`, and `(univ.erase a).erase b`!
    have hb_in : b ∈ Finset.univ.erase a := Finset.mem_erase.mpr ⟨hba, Finset.mem_univ b⟩
    have hsum_split :
        (∑ d : Fin K, μ d * tRatio d) =
          μ a * tRatio a + μ b * tRatio b +
            ∑ d ∈ (Finset.univ.erase a).erase b, μ d * tRatio d := by
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ a),
        ← Finset.add_sum_erase (Finset.univ.erase a) _ hb_in]
      ring
    rw [hsum_split]
    -- Show `μ_b t_b ≤ μ_a t_a` by comparing squares!
    have htb_le_ta : μ b * tRatio b ≤ μ a * tRatio a := by
      have hsq_le : (μ b * tRatio b) ^ 2 ≤ (μ a * tRatio a) ^ 2 := by
        dsimp [tRatio]
        rw [mul_pow, mul_pow,
          Real.sq_sqrt (le_of_lt (div_pos (hπ.1 b) hb_q)),
          Real.sq_sqrt (le_of_lt (div_pos (hπ.1 a) ha_q))]
        rw [mul_div_assoc', mul_div_assoc', div_le_div_iff₀ hb_q ha_q]
        -- Goal: `(μ b)^2 * π b * (1 - π a) ≤ (μ a)^2 * π a * (1 - π b)`
        -- Using `μ b * π b = μ a * π a = c > 0`, this reduces to `μ b * (1 - π a) ≤ μ a * (1 - π b)`!
        have h1 : (μ b) ^ 2 * π b * (1 - π a) = c * (μ b * (1 - π a)) := by
          calc
            (μ b) ^ 2 * π b * (1 - π a) = (μ b * π b) * (μ b * (1 - π a)) := by ring
            _ = c * (μ b * (1 - π a)) := by rw [hfacet.symm]
        have h2 : (μ a) ^ 2 * π a * (1 - π b) = c * (μ a * (1 - π b)) := by
          dsimp [c]; ring
        rw [h1, h2]
        refine mul_le_mul_of_nonneg_left ?_ (le_of_lt hc_pos)
        -- Notice `μ a * (1 - π b) - μ b * (1 - π a) = (μ a - μ b) * (1 - π a - π b)`!
        have hdiff_id :
            μ a * (1 - π b) - μ b * (1 - π a) = (μ a - μ b) * (1 - π a - π b) := by
          have hfab : μ a * π a = μ b * π b := hfacet
          linear_combination hfab
        nlinarith
      have hnn_a : 0 ≤ μ a * tRatio a := mul_nonneg (le_of_lt (hμ.1 a)) (Real.sqrt_nonneg _)
      have hnn_b : 0 ≤ μ b * tRatio b := mul_nonneg (le_of_lt (hμ.1 b)) (Real.sqrt_nonneg _)
      nlinarith
    have hrest_nn : 0 ≤ ∑ d ∈ (Finset.univ.erase a).erase b, μ d * tRatio d :=
      Finset.sum_nonneg fun d _ => mul_nonneg (le_of_lt (hμ.1 d)) (Real.sqrt_nonneg _)
    have hidentity :
        (μ a * tRatio a - μ b * tRatio b) -
            (π a - π b) *
              (μ a * tRatio a + μ b * tRatio b +
                ∑ d ∈ (Finset.univ.erase a).erase b, μ d * tRatio d) =
          (μ a * tRatio a - μ b * tRatio b) * (1 - π a + π b) +
            (π b - π a) * (2 * (μ b * tRatio b) +
              ∑ d ∈ (Finset.univ.erase a).erase b, μ d * tRatio d) := by
      ring
    rw [hidentity]
    have htb_nn : 0 ≤ μ b * tRatio b := mul_nonneg (le_of_lt (hμ.1 b)) (Real.sqrt_nonneg _)
    have h1p : 0 ≤ 1 - π a + π b := by linarith [hπ.1 b]
    nlinarith
  · -- 2. Persistence lower bound inside `B̄_a`
    intro K μ π hμ hπ a hCone
    have hbound : ∀ b ∈ Finset.univ.erase a, π b ≤ (μ a / μ b) * π a := by
      intro b hb
      have hne : b ≠ a := Finset.ne_of_mem_erase hb
      have hle := hCone b hne
      rw [div_mul_eq_mul_div, le_div_iff₀ (hμ.1 b)]
      linarith
    have hsum_le :
        1 - π a ≤ (∑ b ∈ Finset.univ.erase a, μ a / μ b) * π a := by
      have h1 : 1 - π a = ∑ b ∈ Finset.univ.erase a, π b := by
        have := Finset.add_sum_erase Finset.univ π (Finset.mem_univ a)
        linarith [hπ.2]
      rw [h1, Finset.sum_mul]
      exact Finset.sum_le_sum hbound
    have hden_pos : 0 < 1 + ∑ b ∈ Finset.univ.erase a, μ a / μ b := by
      have hnn : 0 ≤ ∑ b ∈ Finset.univ.erase a, μ a / μ b :=
        Finset.sum_nonneg fun b _ => div_nonneg (le_of_lt (hμ.1 a)) (le_of_lt (hμ.1 b))
      linarith
    rw [div_le_iff₀ hden_pos]
    linarith
  · -- 3. Exact rational facet exit counterexample (`μ = (7/20, 1/2, 3/20)`, `π = (1/4, 7/40, 23/40)`)
    intro μ0 π0
    have hCone0 : inLogRatioCone μ0 π0 0 := by
      intro b hb
      fin_cases b
      · exact False.elim (hb rfl)
      · norm_num [μ0, π0]
      · norm_num [μ0, π0]
    have hFacet0 : μ0 0 * π0 0 = μ0 1 * π0 1 := by
      norm_num [μ0, π0]
    refine ⟨hCone0, hFacet0, ?_⟩
    -- Evaluate `μ_0 dπ_0/dt - μ_1 dπ_1/dt` cleanly by factoring out `μ_0 π_0 = μ_1 π_1 = 7/80`
    have hS_nn : 0 ≤ ∑ e : Fin 3, μ0 e * Real.sqrt (π0 e / (1 - π0 e)) := by
      refine Finset.sum_nonneg fun e _ => mul_nonneg ?_ (Real.sqrt_nonneg _)
      fin_cases e <;> norm_num [μ0]
    have hfac :
        μ0 0 * oneHotSimplexFlow 3 μ0 π0 0 - μ0 1 * oneHotSimplexFlow 3 μ0 π0 1 =
          (7 / 120 : ℝ) *
            (((7 / 80 : ℝ) / Real.sqrt (3 / 16) - (7 / 80 : ℝ) / Real.sqrt (231 / 1600)) -
              (3 / 40 : ℝ) * ∑ e : Fin 3, μ0 e * Real.sqrt (π0 e / (1 - π0 e))) := by
      unfold oneHotSimplexFlow oneHotDriftPot
      set S_sum := ∑ e : Fin 3, μ0 e * Real.sqrt (π0 e / (1 - π0 e))
      have h00 : μ0 0 = 7 / 20 := rfl
      have h01 : μ0 1 = 1 / 2 := rfl
      have hp0 : π0 0 = 1 / 4 := rfl
      have hp1 : π0 1 = 7 / 40 := rfl
      have hk : kappaG 3 = 2 / 3 := by unfold kappaG; norm_num
      rw [h00, h01, hp0, hp1, hk]
      have ha : (1 / 4 : ℝ) * (1 - 1 / 4) = 3 / 16 := by norm_num
      have hb : (7 / 40 : ℝ) * (1 - 7 / 40) = 231 / 1600 := by norm_num
      rw [ha, hb]
      ring
    rw [hfac]
    have hrad_lt : Real.sqrt (231 / 1600 : ℝ) < Real.sqrt (3 / 16) :=
      Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
    have hdiv_lt : (7 / 80 : ℝ) / Real.sqrt (3 / 16) < (7 / 80 : ℝ) / Real.sqrt (231 / 1600) :=
      div_lt_div_of_pos_left (by norm_num) (Real.sqrt_pos.mpr (by norm_num)) hrad_lt
    nlinarith

/-! ### Explicit Lyapunov Descent on `Δ_{K-1}` (Theorem 17.8-C) -/

/-- Explicit transverse blowup Lyapunov function
`𝓛(y) = ∑_b ((μ_a / 4) y_b^2 - (μ_b / 3) y_b^{3/2})` (Theorem 17.8-C). -/
noncomputable def oneHotLyapunov {m : ℕ} (μa : ℝ) (μComp y : Fin m → ℝ) : ℝ :=
  ∑ b : Fin m, ((μa / 4) * (y b) ^ 2 - (μComp b / 3) * (y b) ^ ((3 : ℝ) / 2))

/-- **Theorem 17.8-C (Explicit Lyapunov Variance Descent & Exact Equilibrium Equality Criterion)**.
For ANY probability vector `y ∈ Δ_{m-1}` (`IsProbVec y`), any `w : Fin m → ℝ`, and `G ≥ 2`:
1. **(Variance Identity)**:
   `∑_b y_b w_b^2 - (∑_b y_b w_b)^2 = ∑_b y_b (w_b - ∑_c y_c w_c)^2 ≥ 0`;
2. **(Lyapunov Nonpositivity)**:
   `- (κ_G / 2) [ ∑_b y_b w_b^2 - (∑_b y_b w_b)^2 ] ≤ 0`;
3. **(Exact Equality Characterization)**:
   `- (κ_G / 2) [ ∑_b y_b w_b^2 - (∑_b y_b w_b)^2 ] = 0` **if and only if** `w_b` is constant
   on `{b : y_b > 0}` (equivalently `∀ b, 0 < y_b → w_b = ∑_c y_c w_c`);
4. **(Directional Derivative of `𝓛`)**: Along the reduced one-hot flow `dy_b / dτ`,
   `∑_b ((μ_a / 2) y_b - (μ_b / 2) √y_b) (dy_b / dτ) = - (κ_G / 2) [ ∑_b y_b w_b(y)^2 - (∑_b y_b w_b(y))^2 ]`. -/
theorem thm17_8C_explicit_lyapunov_descent {m G : ℕ} (hG : 2 ≤ G)
    {y : Fin m → ℝ} (hy : IsProbVec y) (w : Fin m → ℝ) :
    let wBar : ℝ := ∑ c : Fin m, y c * w c
    let lyapDeriv : ℝ := -(kappaG G / 2) * ((∑ b : Fin m, y b * (w b) ^ 2) - wBar ^ 2)
    ((∑ b : Fin m, y b * (w b) ^ 2) - wBar ^ 2 = ∑ b : Fin m, y b * (w b - wBar) ^ 2) ∧
    lyapDeriv ≤ 0 ∧
    (lyapDeriv = 0 ↔ ∀ b : Fin m, 0 < y b → w b = wBar) ∧
    (lyapDeriv = 0 ↔ ∀ b₁ b₂ : Fin m, 0 < y b₁ → 0 < y b₂ → w b₁ = w b₂) ∧
    (∀ (μa : ℝ) (μComp : Fin m → ℝ),
      (∑ b : Fin m, ((μa / 2) * y b - (μComp b / 2) * Real.sqrt (y b)) *
        oneHotTransFlow G μa μComp y b) =
        -(kappaG G / 2) *
          ((∑ b : Fin m, y b * (oneHotW μa μComp y b) ^ 2) -
            (∑ b : Fin m, y b * oneHotW μa μComp y b) ^ 2)) := by
  intro wBar lyapDeriv
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hvar_id' :
      (∑ b : Fin m, y b * (w b) ^ 2) - wBar ^ 2 = ∑ b : Fin m, y b * (w b - wBar) ^ 2 := by
    have hexp :
        (∑ b : Fin m, y b * (w b - wBar) ^ 2) =
          (∑ b : Fin m, y b * (w b) ^ 2) -
            2 * wBar * (∑ b : Fin m, y b * w b) +
            (∑ b : Fin m, y b) * wBar ^ 2 := by
      rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun b _ => by ring
    rw [hexp, hy.2]
    change (∑ b, y b * (w b) ^ 2) - wBar ^ 2 =
      (∑ b, y b * (w b) ^ 2) - 2 * wBar * wBar + 1 * wBar ^ 2
    ring
  have hvar_nn : 0 ≤ ∑ b : Fin m, y b * (w b - wBar) ^ 2 :=
    Finset.sum_nonneg fun b _ => mul_nonneg (hy.1 b) (sq_nonneg _)
  have hle0 : lyapDeriv ≤ 0 := by
    dsimp [lyapDeriv]
    rw [hvar_id']
    have h1 : 0 ≤ (kappaG G / 2) * ∑ b : Fin m, y b * (w b - wBar) ^ 2 :=
      mul_nonneg (by positivity) hvar_nn
    linarith
  have heq_wBar : lyapDeriv = 0 ↔ ∀ b : Fin m, 0 < y b → w b = wBar := by
    dsimp [lyapDeriv]
    rw [hvar_id']
    have hfactor_ne : -(kappaG G / 2) ≠ 0 := neg_ne_zero.mpr (ne_of_gt (by positivity))
    rw [mul_eq_zero, or_iff_right hfactor_ne,
      Finset.sum_eq_zero_iff_of_nonneg (fun b _ => mul_nonneg (hy.1 b) (sq_nonneg _))]
    constructor
    · intro hall b hyb
      have hb := hall b (Finset.mem_univ b)
      have hsq0 : (w b - wBar) ^ 2 = 0 := (mul_eq_zero.mp hb).resolve_left (ne_of_gt hyb)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    · intro hconst b _
      rcases eq_or_lt_of_le (hy.1 b) with hy0 | hy_pos
      · rw [← hy0, zero_mul]
      · rw [hconst b hy_pos, sub_self, sq, zero_mul, mul_zero]
  have heq_pair : lyapDeriv = 0 ↔ ∀ b₁ b₂ : Fin m, 0 < y b₁ → 0 < y b₂ → w b₁ = w b₂ := by
    rw [heq_wBar]
    constructor
    · intro h b₁ b₂ hb₁ hb₂
      rw [h b₁ hb₁, h b₂ hb₂]
    · intro hpair b hb
      have hwBar_eq : wBar = w b := by
        dsimp [wBar]
        calc
          (∑ c : Fin m, y c * w c) = ∑ c : Fin m, y c * w b := by
            refine Finset.sum_congr rfl fun c _ => ?_
            rcases eq_or_lt_of_le (hy.1 c) with hc0 | hc_pos
            · rw [← hc0, zero_mul, zero_mul]
            · rw [hpair c b hc_pos hb]
          _ = (∑ c : Fin m, y c) * w b := (Finset.sum_mul ..).symm
          _ = w b := by rw [hy.2, one_mul]
      exact hwBar_eq.symm
  refine ⟨hvar_id', hle0, heq_wBar, heq_pair, ?_⟩
  intro μa μComp
  unfold oneHotTransFlow
  set wb := oneHotW μa μComp y
  set lam := oneHotTildeLambda μa μComp y
  have hgrad_w : ∀ b : Fin m, (μa / 2) * y b - (μComp b / 2) * Real.sqrt (y b) = wb b / 2 := by
    intro b; dsimp [wb, oneHotW]; ring
  simp_rw [hgrad_w]
  calc
    (∑ b : Fin m, (wb b / 2) * (-kappaG G * y b * (wb b - lam)))
        = -(kappaG G / 2) *
            ((∑ b : Fin m, y b * (wb b) ^ 2) - (∑ b : Fin m, y b * wb b) * lam) := by
          rw [Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
          refine Finset.sum_congr rfl fun b _ => by ring
    _ = -(kappaG G / 2) * ((∑ b : Fin m, y b * (wb b) ^ 2) - lam ^ 2) := by
          change -(kappaG G / 2) * ((∑ b, y b * (wb b) ^ 2) - lam * lam) = _
          ring

/-! ### Unbounded Measurable Scale Erasure Lemma (Lemma 31.7) -/

/-- Population-std (`δ = 0`) normalized single-context gradient `u_q = ∇_θ J_q / σ_q`. -/
noncomputable def popUnitGrad {A d : ℕ}
    (π r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → ℝ :=
  fun j => (∑ a : Fin A, π a * centeredReward π r a * S a j) / policyStd π r

/-- Sample-std (`δ = 0`) pathwise estimator `g_q^(S)(a_{1:G})` on `Fin G → Fin A`
(zero on degenerate `s = 0` groups). -/
noncomputable def sampleStdPathEstimator {A G d : ℕ}
    (r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) (path : Fin G → Fin A) : Fin d → ℝ :=
  let rBar := (∑ i : Fin G, r (path i)) / (G : ℝ)
  let s2 := (∑ i : Fin G, (r (path i) - rBar) ^ 2) / (G : ℝ)
  if s2 = 0 then 0
  else fun j => (1 / (Real.sqrt s2 * (G : ℝ))) * ∑ i : Fin G, (r (path i) - rBar) * S (path i) j

/-- **Lemma 31.7 (Pointwise Complete Erasure of Unbounded Context Scale `R(q) > 0` & Shift `r_0(q)`)**.
Let `𝒬` be ANY context space (including uncountable infinite spaces), `R : 𝒬 → ℝ` be any
positive scale function (`∀ q, 0 < R q`, possibly unbounded), and `r₀ : 𝒬 → ℝ` be any baseline
shift. For `rScaled q a := R q * rBase q a + r₀ q` with `δ = 0`:
1. **(Population-Std Exact Invariance)**: For every `q : 𝒬` and probability vector `π_q`,
   `popUnitGrad (π q) (rScaled q) (S q) = popUnitGrad (π q) (rBase q) (S q)`;
2. **(Finite-`G` Sample-Std Pathwise Exact Invariance)**: For every `q : 𝒬`, every `G ≥ 1`, and
   **every** sample path `path : Fin G → Fin A` (degenerate or non-degenerate),
   `sampleStdPathEstimator (rScaled q) (S q) path = sampleStdPathEstimator (rBase q) (S q) path`;
3. **(One-Hot Cluster Formula)**: When `rBase q a = (if a = c q then 1 else 0)` and
   `∑_a π_q(a) S_q(a) = 0` (`0 < π_q(c(q)) < 1`),
   `popUnitGrad (π q) (rScaled q) (S q) = √(π_q(c(q)) / (1 - π_q(c(q)))) • S_q(c(q))`. -/
theorem lemma31_7_unbounded_scale_erasure {𝒬 : Type*} {A d : ℕ}
    (R r₀ : 𝒬 → ℝ) (hR : ∀ q, 0 < R q)
    (rBase : 𝒬 → Fin A → ℝ)
    (π : 𝒬 → Fin A → ℝ) (hπ : ∀ q, IsProbVec (π q))
    (S : 𝒬 → Fin A → Fin d → ℝ) :
    let rScaled : 𝒬 → Fin A → ℝ := fun q a => R q * rBase q a + r₀ q
    (∀ q : 𝒬,
      popUnitGrad (π q) (rScaled q) (S q) = popUnitGrad (π q) (rBase q) (S q)) ∧
    (∀ {G : ℕ}, 1 ≤ G → ∀ (q : 𝒬) (path : Fin G → Fin A),
      sampleStdPathEstimator (rScaled q) (S q) path =
        sampleStdPathEstimator (rBase q) (S q) path) ∧
    (∀ (q : 𝒬) (cq : Fin A),
      (∀ a, rBase q a = if a = cq then 1 else 0) →
      (∀ j, ∑ a : Fin A, π q a * S q a j = 0) →
      0 < π q cq → π q cq < 1 →
      ∀ j : Fin d,
        popUnitGrad (π q) (rScaled q) (S q) j =
          Real.sqrt (π q cq / (1 - π q cq)) * S q cq j) := by
  intro rScaled
  have hcent_scale : ∀ q a,
      centeredReward (π q) (rScaled q) a = R q * centeredReward (π q) (rBase q) a := by
    intro q a
    unfold centeredReward policyMean
    dsimp [rScaled]
    have hmean :
        (∑ b : Fin A, π q b * (R q * rBase q b + r₀ q)) =
          R q * (∑ b : Fin A, π q b * rBase q b) + r₀ q := by
      calc
        (∑ b : Fin A, π q b * (R q * rBase q b + r₀ q))
            = (∑ b : Fin A, R q * (π q b * rBase q b)) + ∑ b : Fin A, π q b * r₀ q := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun b _ => by ring
        _ = R q * (∑ b : Fin A, π q b * rBase q b) + r₀ q := by
              rw [← Finset.mul_sum, ← Finset.sum_mul, (hπ q).2, one_mul]
    rw [hmean]
    ring
  have hstd_scale : ∀ q, policyStd (π q) (rScaled q) = R q * policyStd (π q) (rBase q) := by
    intro q
    unfold policyStd policyVar
    simp_rw [hcent_scale q]
    have hpull :
        (∑ a : Fin A, π q a * (R q * centeredReward (π q) (rBase q) a) ^ 2) =
          (R q) ^ 2 * ∑ a : Fin A, π q a * (centeredReward (π q) (rBase q) a) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hpull, Real.sqrt_mul (sq_nonneg (R q)), Real.sqrt_sq (le_of_lt (hR q))]
  have hpop_inv :
      ∀ q : 𝒬, popUnitGrad (π q) (rScaled q) (S q) = popUnitGrad (π q) (rBase q) (S q) := by
    intro q
    funext j
    unfold popUnitGrad
    simp_rw [hcent_scale q, hstd_scale q]
    have hnum :
        (∑ a : Fin A, π q a * (R q * centeredReward (π q) (rBase q) a) * S q a j) =
          R q * ∑ a : Fin A, π q a * centeredReward (π q) (rBase q) a * S q a j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hnum, mul_div_mul_left _ _ (ne_of_gt (hR q))]
  refine ⟨hpop_inv, ?_, ?_⟩
  · -- 2. Finite-G sample-std pathwise invariance
    intro G hG q path
    have hG0 : (G : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (lt_of_lt_of_le Nat.zero_lt_one hG))
    have hR_pos := hR q
    have hR_ne : R q ≠ 0 := ne_of_gt hR_pos
    unfold sampleStdPathEstimator
    dsimp [rScaled]
    set rBar0 : ℝ := (∑ i : Fin G, rBase q (path i)) / (G : ℝ)
    set s20 : ℝ := (∑ i : Fin G, (rBase q (path i) - rBar0) ^ 2) / (G : ℝ)
    have hmean_path :
        (∑ i : Fin G, (R q * rBase q (path i) + r₀ q)) / (G : ℝ) = R q * rBar0 + r₀ q := by
      dsimp [rBar0]
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, add_div,
        mul_div_cancel_left₀ _ hG0, mul_div_assoc]
    have hdiff_path : ∀ i : Fin G,
        (R q * rBase q (path i) + r₀ q) - (R q * rBar0 + r₀ q) =
          R q * (rBase q (path i) - rBar0) := by
      intro i; ring
    have hs2_path :
        (∑ i : Fin G, ((R q * rBase q (path i) + r₀ q) - (R q * rBar0 + r₀ q)) ^ 2) / (G : ℝ) =
          (R q) ^ 2 * s20 := by
      simp_rw [hdiff_path]
      dsimp [s20]
      have hpull :
          (∑ i : Fin G, (R q * (rBase q (path i) - rBar0)) ^ 2) =
            (R q) ^ 2 * ∑ i : Fin G, (rBase q (path i) - rBar0) ^ 2 := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
      rw [hpull, mul_div_assoc]
    simp_rw [hmean_path]
    rw [hs2_path]
    by_cases hs0 : s20 = 0
    · simp [hs0]
    · have hR2s : (R q) ^ 2 * s20 ≠ 0 := mul_ne_zero (pow_ne_zero 2 hR_ne) hs0
      simp only [hR2s, hs0, ↓reduceIte]
      funext j
      simp_rw [hdiff_path]
      rw [Real.sqrt_mul (sq_nonneg (R q)), Real.sqrt_sq (le_of_lt hR_pos)]
      have hnum :
          (∑ i : Fin G, (R q * (rBase q (path i) - rBar0)) * S q (path i) j) =
            R q * ∑ i : Fin G, (rBase q (path i) - rBar0) * S q (path i) j := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
      rw [hnum]
      field_simp [hR_ne, hG0]
  · -- 3. One-hot cluster formula `u_q = √(p / (1 - p)) S_q(c_q)`
    intro q cq hr_onehot hS_zero hp_pos hp_lt1 j
    rw [hpop_inv q]
    unfold popUnitGrad
    have hmean : policyMean (π q) (rBase q) = π q cq := by
      unfold policyMean
      simp_rw [hr_onehot]
      simp
    have hnum :
        (∑ a : Fin A, π q a * centeredReward (π q) (rBase q) a * S q a j) =
          π q cq * S q cq j := by
      unfold centeredReward
      rw [hmean]
      simp_rw [hr_onehot]
      have hsplit :
          (∑ a : Fin A, π q a * ((if a = cq then (1 : ℝ) else 0) - π q cq) * S q a j) =
            (∑ a : Fin A, if a = cq then π q a * S q a j else 0) -
              π q cq * ∑ a : Fin A, π q a * S q a j := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun a _ => by split_ifs <;> ring
      rw [hsplit, hS_zero j, mul_zero, sub_zero]
      simp
    have hvar : policyVar (π q) (rBase q) = π q cq * (1 - π q cq) := by
      unfold policyVar centeredReward
      rw [hmean]
      simp_rw [hr_onehot]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ cq)]
      simp only [↓reduceIte]
      have hrest :
          (∑ a ∈ Finset.univ.erase cq,
              π q a * ((if a = cq then (1 : ℝ) else 0) - π q cq) ^ 2) =
            (1 - π q cq) * (π q cq) ^ 2 := by
        have h1 :
            (∑ a ∈ Finset.univ.erase cq,
                π q a * ((if a = cq then (1 : ℝ) else 0) - π q cq) ^ 2) =
              (∑ a ∈ Finset.univ.erase cq, π q a) * (π q cq) ^ 2 := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun a ha => by
            simp [Finset.ne_of_mem_erase ha]
        have h2 : ∑ a ∈ Finset.univ.erase cq, π q a = 1 - π q cq := by
          have := Finset.add_sum_erase Finset.univ (π q) (Finset.mem_univ cq)
          linarith [(hπ q).2]
        rw [h1, h2]
      rw [hrest]
      ring
    unfold policyStd
    rw [hnum, hvar, Real.sqrt_mul (le_of_lt hp_pos), Real.sqrt_div (le_of_lt hp_pos)]
    have hsp : Real.sqrt (π q cq) * Real.sqrt (π q cq) = π q cq :=
      Real.mul_self_sqrt (le_of_lt hp_pos)
    have hsp_ne : Real.sqrt (π q cq) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hp_pos)
    have hsq_ne : Real.sqrt (1 - π q cq) ≠ 0 :=
      ne_of_gt (Real.sqrt_pos.mpr (by linarith))
    field_simp [hsp_ne, hsq_ne]
    rw [sq, hsp]; ring

/-! ## Section 3: SOS Cure of `√1.05` (`γ_∞`) & Feature-Preconditioned Whole-Chart Basins -/

/-- **Theorem 31.8(a) (Symmetric-Pool Exact Sum-of-Squares (SOS) Identity)**.
For ANY `m ≥ 1` and ANY probability vector `y ∈ Δ_{m-1}` (`y_c ≥ 0`, `∑_{c=1}^m y_c = 1`):
`√m (1 + ∑_c y_c^2) - ∑_c √y_c (1 + y_c) = (1 / (2 m^{3/2})) ∑_c (√(m y_c) - 1)^2 (2 m y_c + 2 √(m y_c) + m + 1) ≥ 0`,
with equality **if and only if** `y_c = 1 / m` for all `c`! -/
theorem thm31_8a_symmetric_pool_sos_identity {m : ℕ} (hm : 1 ≤ m)
    {y : Fin m → ℝ} (hy : IsProbVec y) :
    let sosSum : ℝ :=
      (1 / (2 * (m : ℝ) ^ ((3 : ℝ) / 2))) *
        ∑ c : Fin m,
          (Real.sqrt ((m : ℝ) * y c) - 1) ^ 2 *
            (2 * (m : ℝ) * y c + 2 * Real.sqrt ((m : ℝ) * y c) + (m : ℝ) + 1)
    Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) = sosSum ∧
    0 ≤ sosSum ∧
    (sosSum = 0 ↔ ∀ c : Fin m, y c = 1 / (m : ℝ)) := by
  intro sosSum
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hsm_pos : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr hm_pos
  have hsm_ne : Real.sqrt (m : ℝ) ≠ 0 := ne_of_gt hsm_pos
  have hsm_sq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = (m : ℝ) :=
    Real.mul_self_sqrt (le_of_lt hm_pos)
  have hrpow : (m : ℝ) ^ ((3 : ℝ) / 2) = (m : ℝ) * Real.sqrt (m : ℝ) :=
    rpow_three_halves (le_of_lt hm_pos)
  let s (c : Fin m) : ℝ := Real.sqrt ((m : ℝ) * y c)
  have hs_nn : ∀ c, 0 ≤ s c := fun c => Real.sqrt_nonneg _
  have hs_sq : ∀ c, (s c) ^ 2 = (m : ℝ) * y c := fun c =>
    Real.sq_sqrt (mul_nonneg (le_of_lt hm_pos) (hy.1 c))
  have hy_eq : ∀ c, y c = (s c) ^ 2 / (m : ℝ) := by
    intro c; rw [hs_sq c, mul_div_cancel_left₀ _ hm_ne]
  have hsqrt_y : ∀ c, Real.sqrt (y c) = s c / Real.sqrt (m : ℝ) := by
    intro c
    dsimp [s]
    rw [Real.sqrt_mul (le_of_lt hm_pos), mul_div_cancel_left₀ _ hsm_ne]
  have hsum_s2 : ∑ c : Fin m, (s c) ^ 2 = (m : ℝ) := by
    simp_rw [hs_sq]
    rw [← Finset.mul_sum, hy.2, mul_one]
  -- Pointwise polynomial factorization in `s_c`
  have hpoly : ∀ c : Fin m,
      (s c - 1) ^ 2 * (2 * (s c) ^ 2 + 2 * s c + (m : ℝ) + 1) =
        2 * (s c) ^ 4 - 2 * (s c) ^ 3 + ((m : ℝ) - 1) * (s c) ^ 2 -
          2 * (m : ℝ) * s c + ((m : ℝ) + 1) := by
    intro c; ring
  have hId :
      Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
          ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) = sosSum := by
    dsimp [sosSum]
    rw [hrpow]
    change Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) =
      (1 / (2 * ((m : ℝ) * Real.sqrt (m : ℝ)))) *
        ∑ c : Fin m, (s c - 1) ^ 2 * (2 * (m : ℝ) * y c + 2 * s c + (m : ℝ) + 1)
    have hrhs_sum :
        (∑ c : Fin m, (s c - 1) ^ 2 * (2 * (m : ℝ) * y c + 2 * s c + (m : ℝ) + 1)) =
          2 * (∑ c : Fin m, (s c) ^ 4) - 2 * (∑ c : Fin m, (s c) ^ 3) -
            2 * (m : ℝ) * (∑ c : Fin m, s c) + 2 * (m : ℝ) ^ 2 := by
      have h1 :
          (∑ c : Fin m, (s c - 1) ^ 2 * (2 * (m : ℝ) * y c + 2 * s c + (m : ℝ) + 1)) =
            ∑ c : Fin m,
              (2 * (s c) ^ 4 - 2 * (s c) ^ 3 + ((m : ℝ) - 1) * (s c) ^ 2 -
                2 * (m : ℝ) * s c + ((m : ℝ) + 1)) := by
        refine Finset.sum_congr rfl fun c _ => ?_
        have hmy : 2 * (m : ℝ) * y c = 2 * (s c) ^ 2 := by linear_combination -2 * hs_sq c
        rw [hmy, hpoly c]
      rw [h1]
      calc
        (∑ c : Fin m,
            (2 * (s c) ^ 4 - 2 * (s c) ^ 3 + ((m : ℝ) - 1) * (s c) ^ 2 -
              2 * (m : ℝ) * s c + ((m : ℝ) + 1)))
            = 2 * (∑ c : Fin m, (s c) ^ 4) - 2 * (∑ c : Fin m, (s c) ^ 3) +
                ((m : ℝ) - 1) * (∑ c : Fin m, (s c) ^ 2) -
                2 * (m : ℝ) * (∑ c : Fin m, s c) + ∑ _c : Fin m, ((m : ℝ) + 1) := by
              simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
        _ = 2 * (∑ c : Fin m, (s c) ^ 4) - 2 * (∑ c : Fin m, (s c) ^ 3) -
              2 * (m : ℝ) * (∑ c : Fin m, s c) + 2 * (m : ℝ) ^ 2 := by
              rw [hsum_s2, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              ring
    rw [hrhs_sum]
    have hlhs_y2 : (∑ c : Fin m, (y c) ^ 2) = (∑ c : Fin m, (s c) ^ 4) / (m : ℝ) ^ 2 := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [hy_eq c]; ring
    have hlhs_sy :
        (∑ c : Fin m, Real.sqrt (y c) * (1 + y c)) =
          (∑ c : Fin m, s c) / Real.sqrt (m : ℝ) +
            (∑ c : Fin m, (s c) ^ 3) / ((m : ℝ) * Real.sqrt (m : ℝ)) := by
      rw [Finset.sum_div, Finset.sum_div, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [hsqrt_y c, hy_eq c]
      field_simp [hm_ne, hsm_ne]
    rw [hlhs_y2, hlhs_sy]
    field_simp [hm_ne, hsm_ne]
    rw [Real.sq_sqrt (le_of_lt hm_pos)]
    ring
  have hquad_pos : ∀ c : Fin m,
      0 < 2 * (m : ℝ) * y c + 2 * Real.sqrt ((m : ℝ) * y c) + (m : ℝ) + 1 := by
    intro c
    have h1 : 0 ≤ 2 * (m : ℝ) * y c := by have := hy.1 c; positivity
    have h2 : 0 ≤ 2 * Real.sqrt ((m : ℝ) * y c) := by positivity
    linarith
  have hsos_nn : 0 ≤ sosSum := by
    dsimp [sosSum]
    rw [hrpow]
    refine mul_nonneg (by positivity) ?_
    exact Finset.sum_nonneg fun c _ => mul_nonneg (sq_nonneg _) (le_of_lt (hquad_pos c))
  refine ⟨hId, hsos_nn, ?_⟩
  dsimp [sosSum]
  rw [hrpow]
  have hpref_ne : 1 / (2 * ((m : ℝ) * Real.sqrt (m : ℝ))) ≠ 0 := ne_of_gt (by positivity)
  rw [mul_eq_zero, or_iff_right hpref_ne,
    Finset.sum_eq_zero_iff_of_nonneg
      (fun c _ => mul_nonneg (sq_nonneg _) (le_of_lt (hquad_pos c)))]
  constructor
  · intro hall c
    have hc := hall c (Finset.mem_univ c)
    have hsq0 : (Real.sqrt ((m : ℝ) * y c) - 1) ^ 2 = 0 :=
      (mul_eq_zero.mp hc).resolve_right (ne_of_gt (hquad_pos c))
    have hs1 : s c = 1 := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    rw [hy_eq c, hs1]
    ring
  · intro hconst c _
    rw [hconst c, mul_one_div_cancel hm_ne, Real.sqrt_one, sub_self]
    ring

/-- Exact 3-action worst-case ratio constant `γ*(2) = 7 / (4 √3)` (Theorem 31.8(b)(ii)). -/
noncomputable def gammaStar2 : ℝ :=
  7 / (4 * Real.sqrt 3)

/-- Exact all-dimension supremum ratio constant `γ_∞ = √((15 + 7 √7) / 32)` (Theorem 31.8(b)(iii)). -/
noncomputable def gammaInfty : ℝ :=
  Real.sqrt ((15 + 7 * Real.sqrt 7) / 32)

/-- **Corollary 31.8(a) (Symmetric Pool Zero Gap `(H_Λ) ↔ (H)` & Uniform-Weight `Λ` Nonpositivity/Negativity)**.
1. When competitor weights are symmetric (`μ_c ≡ μBar ≥ 0`), for all `y ∈ Δ_{m-1}`:
   `(∑_c μBar √y_c (1 + y_c)) / (1 + ∑_c y_c^2) ≤ √m · μBar` (attained at `y_c ≡ 1/m`);
2. When all `M = m + 1 ≥ 3` weights are uniform (`μ_0 = μ_c = 1 / (m + 1)`, `m ≥ 2`, `G ≥ 2`),
   `oneHotRadialLambda ≤ 0` on the entire closed simplex `Δ_{m-1}` and `< 0` at every interior
   point `y ∈ Δ_{m-1}°`! -/
theorem cor31_8a_symmetric_pool_zero_gap {m : ℕ} (hm : 1 ≤ m) :
    (∀ {μBar : ℝ}, 0 ≤ μBar → ∀ {y : Fin m → ℝ}, IsProbVec y →
      (∑ c : Fin m, μBar * Real.sqrt (y c) * (1 + y c)) / (1 + ∑ c : Fin m, (y c) ^ 2) ≤
        Real.sqrt (m : ℝ) * μBar) ∧
    (2 ≤ m → ∀ {G : ℕ}, 2 ≤ G →
      let μUnif : ℝ := 1 / ((m : ℝ) + 1)
      (∀ {y : Fin m → ℝ}, IsProbVec y → oneHotRadialLambda G μUnif (fun _ => μUnif) y ≤ 0) ∧
      (∀ {y : Fin m → ℝ}, IsStrictProbVec y → oneHotRadialLambda G μUnif (fun _ => μUnif) y < 0)) := by
  constructor
  · intro μBar hμBar y hy
    obtain ⟨hId, hsos_nn, _⟩ := thm31_8a_symmetric_pool_sos_identity hm hy
    have hden_pos : 0 < 1 + ∑ c : Fin m, (y c) ^ 2 := by
      have : 0 ≤ ∑ c : Fin m, (y c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
      linarith
    rw [div_le_iff₀ hden_pos]
    have hpull :
        (∑ c : Fin m, μBar * Real.sqrt (y c) * (1 + y c)) =
          μBar * ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun c _ => by ring
    rw [hpull]
    have hle : (∑ c : Fin m, Real.sqrt (y c) * (1 + y c)) ≤
        Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) := by linarith
    nlinarith
  · intro hm2 G hG μUnif
    have hκ_pos : 0 < kappaG G := kappaG_pos hG
    have hμ_pos : 0 < μUnif := by dsimp [μUnif]; positivity
    have hLam_sos : ∀ {y : Fin m → ℝ}, IsProbVec y →
        oneHotRadialLambda G μUnif (fun _ => μUnif) y =
          -(kappaG G * μUnif) *
            ∑ c : Fin m, Real.sqrt (y c) * (1 - Real.sqrt (y c)) * (1 + y c) := by
      intro y hy
      unfold oneHotRadialLambda oneHotW
      have hterm : ∀ c : Fin m,
          (1 + y c) * (μUnif * y c - μUnif * Real.sqrt (y c)) =
            -μUnif * (Real.sqrt (y c) * (1 - Real.sqrt (y c)) * (1 + y c)) := by
        intro c
        have hsq : Real.sqrt (y c) * Real.sqrt (y c) = y c := Real.mul_self_sqrt (hy.1 c)
        calc
          (1 + y c) * (μUnif * y c - μUnif * Real.sqrt (y c))
              = (1 + y c) * (μUnif * (Real.sqrt (y c) * Real.sqrt (y c)) -
                  μUnif * Real.sqrt (y c)) := by rw [hsq]
          _ = -μUnif * (Real.sqrt (y c) * (1 - Real.sqrt (y c)) * (1 + y c)) := by ring
      simp_rw [hterm]
      rw [← Finset.mul_sum]
      ring
    constructor
    · intro y hy
      rw [hLam_sos hy]
      have hy_le1 : ∀ c : Fin m, y c ≤ 1 := by
        intro c
        have hrest : 0 ≤ ∑ d ∈ Finset.univ.erase c, y d :=
          Finset.sum_nonneg fun d _ => hy.1 d
        have h1 := Finset.add_sum_erase Finset.univ y (Finset.mem_univ c)
        linarith [hy.2]
      have hsum_nn : 0 ≤ ∑ c : Fin m, Real.sqrt (y c) * (1 - Real.sqrt (y c)) * (1 + y c) := by
        refine Finset.sum_nonneg fun c _ => ?_
        have hs_le1 : Real.sqrt (y c) ≤ 1 := by simpa using Real.sqrt_le_sqrt (hy_le1 c)
        have h1 : 0 ≤ Real.sqrt (y c) := Real.sqrt_nonneg _
        have h2 : 0 ≤ 1 - Real.sqrt (y c) := by linarith
        have h3 : 0 ≤ 1 + y c := by linarith [hy.1 c]
        positivity
      have hpref : 0 ≤ kappaG G * μUnif := by positivity
      nlinarith
    · intro y hy
      rw [hLam_sos hy.isProbVec]
      have hy_lt1 : ∀ c : Fin m, y c < 1 := by
        intro c
        have hcard : 1 ≤ (Finset.univ.erase c).card := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ c), Finset.card_univ, Fintype.card_fin]
          omega
        obtain ⟨d, hd⟩ := Finset.card_pos.mp (lt_of_lt_of_le Nat.zero_lt_one hcard)
        have hrest : 0 < ∑ e ∈ Finset.univ.erase c, y e :=
          Finset.sum_pos' (fun e _ => le_of_lt (hy.1 e)) ⟨d, hd, hy.1 d⟩
        have h1 := Finset.add_sum_erase Finset.univ y (Finset.mem_univ c)
        linarith [hy.2]
      have hc0 : Fin m := ⟨0, lt_of_lt_of_le Nat.zero_lt_two hm2⟩
      have hsum_pos : 0 < ∑ c : Fin m, Real.sqrt (y c) * (1 - Real.sqrt (y c)) * (1 + y c) := by
        refine Finset.sum_pos' (fun c _ => ?_) ⟨hc0, Finset.mem_univ hc0, ?_⟩
        · have hs_lt1 : Real.sqrt (y c) < 1 := by
            simpa using Real.sqrt_lt_sqrt (le_of_lt (hy.1 c)) (hy_lt1 c)
          have h1 : 0 ≤ Real.sqrt (y c) := Real.sqrt_nonneg _
          have h2 : 0 ≤ 1 - Real.sqrt (y c) := by linarith
          have h3 : 0 ≤ 1 + y c := by linarith [hy.1 c]
          positivity
        · have hs_lt1 : Real.sqrt (y hc0) < 1 := by
            simpa using Real.sqrt_lt_sqrt (le_of_lt (hy.1 hc0)) (hy_lt1 hc0)
          have h1 : 0 < Real.sqrt (y hc0) := Real.sqrt_pos.mpr (hy.1 hc0)
          have h2 : 0 < 1 - Real.sqrt (y hc0) := by linarith
          have h3 : 0 < 1 + y hc0 := by linarith [hy.1 hc0]
          positivity
      have hpref : 0 < kappaG G * μUnif := mul_pos hκ_pos hμ_pos
      nlinarith

/-- **Theorem 31.8(b) (Exact Algebraic Constant Inequality Chain: `1 < γ*(2) < γ_∞ < √1.05`)**.
`1 < 7 / (4 √3) < √((15 + 7 √7) / 32) < √(21 / 20)`. -/
theorem thm31_8b_algebraic_constant_chain :
    (1 : ℝ) < 7 / (4 * Real.sqrt 3) ∧
    7 / (4 * Real.sqrt 3) < Real.sqrt ((15 + 7 * Real.sqrt 7) / 32) ∧
    Real.sqrt ((15 + 7 * Real.sqrt 7) / 32) < Real.sqrt (21 / 20) := by
  have hs3_pos : 0 < Real.sqrt 3 := Real.sqrt_pos.mpr (by norm_num)
  have hs7_pos : 0 < Real.sqrt 7 := Real.sqrt_pos.mpr (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · -- `1 < 7 / (4 √3) ↔ 4 √3 < 7 ↔ 48 < 49`
    rw [one_lt_div (by positivity)]
    have h : Real.sqrt 3 < 7 / 4 := by
      rw [Real.sqrt_lt' (by norm_num)]; norm_num
    linarith
  · -- `7 / (4 √3) < √((15 + 7 √7) / 32) ↔ 49 / 48 < (15 + 7 √7) / 32 ↔ 53 < 21 √7 ↔ 2809 < 3087`
    rw [Real.lt_sqrt (by positivity)]
    have hsq_lhs : (7 / (4 * Real.sqrt 3)) ^ 2 = 49 / 48 := by
      rw [div_pow, mul_pow, Real.sq_sqrt (by norm_num)]; norm_num
    rw [hsq_lhs]
    have hs7_lb : (53 / 21 : ℝ) < Real.sqrt 7 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    linarith
  · -- `√((15 + 7 √7) / 32) < √(21 / 20) ↔ 35 √7 < 93 ↔ 8575 < 8649`
    refine Real.sqrt_lt_sqrt (by positivity) ?_
    have hs7_ub : Real.sqrt 7 < 93 / 35 := by
      rw [Real.sqrt_lt' (by norm_num)]; norm_num
    linarith

/-- **Theorem 31.8(b-Universal) (Dimension-Free SOS Proof of `R_μ(y) ≤ γ_∞ ‖μ_{-a}‖_2 < √1.05 ‖μ_{-a}‖_2`)**.
For ANY `m ≥ 1`, ANY nonnegative weights `μComp : Fin m → ℝ`, and ANY probability vector
`y ∈ Δ_{m-1}`, the radial envelope ratio satisfies the exact `γ_∞` bound:
`(∑_c μ_c √y_c (1 + y_c)) / (1 + ∑_c y_c^2) ≤ γ_∞ √(∑_c μ_c^2) ≤ √(21 / 20) √(∑_c μ_c^2)`. -/
theorem thm31_8b_universal_gammaInfty_bound {m : ℕ} {μComp y : Fin m → ℝ}
    (_hμ : ∀ c, 0 ≤ μComp c) (hy : IsProbVec y) :
    (∑ c : Fin m, μComp c * Real.sqrt (y c) * (1 + y c)) / (1 + ∑ c : Fin m, (y c) ^ 2) ≤
      gammaInfty * Real.sqrt (∑ c : Fin m, (μComp c) ^ 2) := by
  set S2 : ℝ := ∑ c : Fin m, (y c) ^ 2
  set S3 : ℝ := ∑ c : Fin m, (y c) ^ 3
  have hS2_nn : 0 ≤ S2 := Finset.sum_nonneg fun c _ => sq_nonneg _
  have hden_pos : 0 < 1 + S2 := by linarith
  rw [div_le_iff₀ hden_pos]
  -- 1. Cauchy-Schwarz: `(∑ μ_c (√y_c (1 + y_c)))^2 ≤ (∑ μ_c^2) (∑ y_c (1 + y_c)^2)`
  have hCS :
      (∑ c : Fin m, μComp c * Real.sqrt (y c) * (1 + y c)) ^ 2 ≤
        (∑ c : Fin m, (μComp c) ^ 2) * (∑ c : Fin m, (Real.sqrt (y c) * (1 + y c)) ^ 2) := by
    have hrew :
        (∑ c : Fin m, μComp c * Real.sqrt (y c) * (1 + y c)) =
          ∑ c : Fin m, μComp c * (Real.sqrt (y c) * (1 + y c)) :=
      Finset.sum_congr rfl fun c _ => by ring
    rw [hrew]
    exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ μComp (fun c => Real.sqrt (y c) * (1 + y c))
  have hsum_y :
      (∑ c : Fin m, (Real.sqrt (y c) * (1 + y c)) ^ 2) = (1 + S2) ^ 2 + (S3 - S2 ^ 2) := by
    have h1 :
        (∑ c : Fin m, (Real.sqrt (y c) * (1 + y c)) ^ 2) =
          (∑ c : Fin m, y c) + 2 * S2 + S3 := by
      dsimp [S2, S3]
      calc
        (∑ c : Fin m, (Real.sqrt (y c) * (1 + y c)) ^ 2)
            = ∑ c : Fin m, (y c + 2 * (y c) ^ 2 + (y c) ^ 3) := by
              refine Finset.sum_congr rfl fun c _ => ?_
              rw [mul_pow, Real.sq_sqrt (hy.1 c)]; ring
        _ = (∑ c : Fin m, y c) + 2 * (∑ c : Fin m, (y c) ^ 2) + ∑ c : Fin m, (y c) ^ 3 := by
              simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [h1, hy.2]
    ring
  -- 2. `ℓ_3 ≤ ℓ_2`: `S_3 ≤ t^3` where `t = √S_2 ≥ 0`
  let t : ℝ := Real.sqrt S2
  have ht_nn : 0 ≤ t := Real.sqrt_nonneg _
  have ht_sq : t ^ 2 = S2 := Real.sq_sqrt hS2_nn
  have hS3_le : S3 ≤ t ^ 3 := by
    have hy_le_t : ∀ c : Fin m, y c ≤ t := by
      intro c
      have hy2_le : (y c) ^ 2 ≤ S2 := by
        dsimp [S2]
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ c)]
        have : 0 ≤ ∑ d ∈ Finset.univ.erase c, (y d) ^ 2 :=
          Finset.sum_nonneg fun d _ => sq_nonneg _
        linarith
      rw [← Real.sqrt_sq (hy.1 c)]
      exact Real.sqrt_le_sqrt hy2_le
    calc
      S3 = ∑ c : Fin m, (y c) ^ 2 * y c := Finset.sum_congr rfl fun c _ => by ring
      _ ≤ ∑ c : Fin m, (y c) ^ 2 * t :=
        Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hy_le_t c) (sq_nonneg _)
      _ = S2 * t := (Finset.sum_mul ..).symm
      _ = t ^ 3 := by rw [← ht_sq]; ring
  -- 3. Exact SOS quartic factorization at `t* = √7 - 2`:
  --    `(7 √7 - 17)(1 + t^2)^2 - 32 (t^3 - t^4) = (t - (√7 - 2))^2 ((15 + 7 √7) t^2 + 2(√7 + 3) t + (√7 + 1)) ≥ 0`!
  have hquartic_sos : 32 * (t ^ 3 - t ^ 4) ≤ (7 * Real.sqrt 7 - 17) * (1 + t ^ 2) ^ 2 := by
    set s7 := Real.sqrt 7
    have hs7_sq : s7 ^ 2 = 7 := Real.sq_sqrt (by norm_num)
    have hs7_pos : 0 < s7 := Real.sqrt_pos.mpr (by norm_num)
    have hfactor :
        (7 * s7 - 17) * (1 + t ^ 2) ^ 2 - 32 * (t ^ 3 - t ^ 4) =
          (t - (s7 - 2)) ^ 2 * ((15 + 7 * s7) * t ^ 2 + 2 * (s7 + 3) * t + (s7 + 1)) := by
      linear_combination
        (-(-14 * t ^ 3 + (7 * s7 - 17) * t ^ 2 + (2 * s7 - 4) * t + (s7 - 3))) * hs7_sq
    have hquad_nn : 0 ≤ (15 + 7 * s7) * t ^ 2 + 2 * (s7 + 3) * t + (s7 + 1) := by positivity
    have hprod_nn : 0 ≤ (t - (s7 - 2)) ^ 2 *
        ((15 + 7 * s7) * t ^ 2 + 2 * (s7 + 3) * t + (s7 + 1)) :=
      mul_nonneg (sq_nonneg _) hquad_nn
    linarith
  have hgamma_sq : gammaInfty ^ 2 = (15 + 7 * Real.sqrt 7) / 32 := by
    unfold gammaInfty
    exact Real.sq_sqrt (by positivity)
  have hy_bound :
      (∑ c : Fin m, (Real.sqrt (y c) * (1 + y c)) ^ 2) ≤ gammaInfty ^ 2 * (1 + S2) ^ 2 := by
    rw [hsum_y, hgamma_sq, ← ht_sq]
    have hS3_t : S3 - (t ^ 2) ^ 2 ≤ t ^ 3 - t ^ 4 := by
      have : (t ^ 2) ^ 2 = t ^ 4 := by ring
      linarith
    linarith
  -- Combine with Cauchy-Schwarz and take square roots!
  have hRHS_nn : 0 ≤ gammaInfty * Real.sqrt (∑ c : Fin m, (μComp c) ^ 2) * (1 + S2) := by
    unfold gammaInfty
    positivity
  have hsq_final :
      (∑ c : Fin m, μComp c * Real.sqrt (y c) * (1 + y c)) ^ 2 ≤
        (gammaInfty * Real.sqrt (∑ c : Fin m, (μComp c) ^ 2) * (1 + S2)) ^ 2 := by
    have hμ2_nn : 0 ≤ ∑ c : Fin m, (μComp c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
    calc
      (∑ c : Fin m, μComp c * Real.sqrt (y c) * (1 + y c)) ^ 2
          ≤ (∑ c : Fin m, (μComp c) ^ 2) * (gammaInfty ^ 2 * (1 + S2) ^ 2) :=
            le_trans hCS (mul_le_mul_of_nonneg_left hy_bound hμ2_nn)
      _ = (gammaInfty * Real.sqrt (∑ c : Fin m, (μComp c) ^ 2) * (1 + S2)) ^ 2 := by
            rw [mul_pow, mul_pow, Real.sq_sqrt hμ2_nn]; ring
  exact le_of_sq_le_sq hsq_final hRHS_nn

/-! ### Feature-Preconditioned Whole-Chart Basin of Attraction (Theorem 26.1 & Theorem 31.10(c)) -/

/-- Bilinear form `uᵀ M v = ∑_{i,j} u_i M_{ij} v_j` on `Fin n → ℝ`. -/
def quadForm {n : ℕ} (M : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, u i * M i j * v j

/-- Equicorrelated baseline Gram matrix `G_eq = α I_{m+1} + ρ 1 1ᵀ`. -/
def equicorrMat (m : ℕ) (α ρ : ℝ) : Fin (m + 1) → Fin (m + 1) → ℝ :=
  fun i j => (if i = j then α else 0) + ρ

/-- Whole-chart direction vector `u(y) = (1, -y₁, ..., -y_m)ᵀ ∈ ℝ^{m+1}` (Eq. 26.1). -/
def chartDirU {m : ℕ} (y : Fin m → ℝ) : Fin (m + 1) → ℝ :=
  Fin.cons 1 (fun b => -y b)

/-- Competitor square-root sum `T(ε, y) = ∑_{b ≠ 0} μ_b √(y_b / (1 - ε y_b))` (Eq. 26.1). -/
noncomputable def chartSumT {m : ℕ} (μComp : Fin m → ℝ) (ε : ℝ) (y : Fin m → ℝ) : ℝ :=
  ∑ b : Fin m, μComp b * Real.sqrt (y b / (1 - ε * y b))

/-- Normalized tabular velocity vector `v̂(ε, y) = F_tab(π) / (κ_G √ε) ∈ ℝ^{m+1}` (Eq. 26.1). -/
noncomputable def chartVelHat {m : ℕ} (μ₀ : ℝ) (μComp : Fin m → ℝ) (ε : ℝ) (y : Fin m → ℝ) :
    Fin (m + 1) → ℝ :=
  let T := chartSumT μComp ε y
  let C := μ₀ * Real.sqrt (1 - ε) + ε * T
  Fin.cons (μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T)
    (fun b => μComp b * Real.sqrt (y b / (1 - ε * y b)) - y b * C)

/-- Feature-preconditioned residual decay rate `g_G(ε, y) = κ_G (1 - ε) u(y)ᵀ G_Φ v̂(ε, y)` (Eq. 26.2). -/
noncomputable def precondRateG {m : ℕ} (G : ℕ) (GPhi : Fin (m + 1) → Fin (m + 1) → ℝ)
    (μ₀ : ℝ) (μComp : Fin m → ℝ) (ε : ℝ) (y : Fin m → ℝ) : ℝ :=
  kappaG G * (1 - ε) * quadForm GPhi (chartDirU y) (chartVelHat μ₀ μComp ε y)

/-- Tabular residual decay rate `g_tab(ε, y) = g_G(ε, y)` for `G_Φ = I_{m+1}`. -/
noncomputable def tabRateG {m : ℕ} (G : ℕ) (μ₀ : ℝ) (μComp : Fin m → ℝ)
    (ε : ℝ) (y : Fin m → ℝ) : ℝ :=
  precondRateG G (equicorrMat m 1 0) μ₀ μComp ε y

/-- Feature-preconditioned boundary damping exponent `Λ_G(y) = g_G(0, y)` (Eq. 26.2). -/
noncomputable def precondLambdaG {m : ℕ} (G : ℕ) (GPhi : Fin (m + 1) → Fin (m + 1) → ℝ)
    (μ₀ : ℝ) (μComp : Fin m → ℝ) (y : Fin m → ℝ) : ℝ :=
  precondRateG G GPhi μ₀ μComp 0 y

/-- Feature perturbation bound constant `B_Φ(μ) = √(μ_0^2 + (m / (m + 1)) μ_maxSq)` (Eq. 26.6). -/
noncomputable def pertConstBPhi (m : ℕ) (μ₀ μMaxSq : ℝ) : ℝ :=
  Real.sqrt (μ₀ ^ 2 + ((m : ℝ) / ((m : ℝ) + 1)) * μMaxSq)

/-- Critical whole-chart basin radius `ε_crit(μ, G_Φ) = (α(μ_0 - M_Λ) - ‖E‖_2 B_Φ) / (α(μ_0 - M_Λ / 2))`. -/
noncomputable def epsCritPrecond (m : ℕ) (α eNorm μ₀ mLambda μMaxSq : ℝ) : ℝ :=
  (α * (μ₀ - mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq) / (α * (μ₀ - mLambda / 2))

lemma chartDirU_sum_zero {m : ℕ} {y : Fin m → ℝ} (hsum : ∑ b : Fin m, y b = 1) :
    ∑ i : Fin (m + 1), chartDirU y i = 0 := by
  unfold chartDirU
  rw [Fin.sum_univ_succ]
  simp [Finset.sum_neg_distrib, hsum]

lemma chartDirU_norm_sq {m : ℕ} (y : Fin m → ℝ) :
    (∑ i : Fin (m + 1), (chartDirU y i) ^ 2) = 1 + ∑ b : Fin m, (y b) ^ 2 := by
  unfold chartDirU
  rw [Fin.sum_univ_succ]
  simp

/-- **Theorem 26.1(a) (Equicorrelated Invisibility Identity & `g_G` Perturbation Decomposition)**.
For any `y` with `∑_b y_b = 1` and ANY vector `v̂ ∈ ℝ^{m+1}`:
1. `u(y)ᵀ (α I + ρ 1 1ᵀ) v̂ = α · u(y)ᵀ v̂` (`ρ 1 1ᵀ` is completely invisible to the probability flow);
2. If `G_Φ = α I + ρ 1 1ᵀ + E`, then
   `g_G(ε, y) = α · g_tab(ε, y) + κ_G (1 - ε) u(y)ᵀ E v̂(ε, y)`. -/
theorem thm26_1a_equicorrelated_invisibility {m : ℕ} {y : Fin m → ℝ}
    (hsum : ∑ b : Fin m, y b = 1) (α ρ : ℝ) :
    (∀ v : Fin (m + 1) → ℝ,
      quadForm (equicorrMat m α ρ) (chartDirU y) v =
        α * ∑ i : Fin (m + 1), chartDirU y i * v i) ∧
    (∀ (G : ℕ) (E : Fin (m + 1) → Fin (m + 1) → ℝ) (μ₀ : ℝ) (μComp : Fin m → ℝ) (ε : ℝ),
      let GPhi : Fin (m + 1) → Fin (m + 1) → ℝ := fun i j => equicorrMat m α ρ i j + E i j
      precondRateG G GPhi μ₀ μComp ε y =
        α * tabRateG G μ₀ μComp ε y +
          kappaG G * (1 - ε) * quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y)) := by
  have hequi :
      ∀ v : Fin (m + 1) → ℝ,
        quadForm (equicorrMat m α ρ) (chartDirU y) v =
          α * ∑ i : Fin (m + 1), chartDirU y i * v i := by
    intro v
    unfold quadForm equicorrMat
    have hsplit :
        (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
            chartDirU y i * ((if i = j then α else 0) + ρ) * v j) =
          (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
              if i = j then α * (chartDirU y i * v j) else 0) +
            ρ * (∑ i : Fin (m + 1), chartDirU y i) * (∑ j : Fin (m + 1), v j) := by
      have h1 :
          (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
              chartDirU y i * ((if i = j then α else 0) + ρ) * v j) =
            (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
                if i = j then α * (chartDirU y i * v j) else 0) +
              ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), ρ * (chartDirU y i * v j) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
      rw [h1]
      congr 1
      calc
        (∑ i : Fin (m + 1), ∑ j : Fin (m + 1), ρ * (chartDirU y i * v j))
            = ∑ i : Fin (m + 1), (ρ * chartDirU y i) * (∑ j : Fin (m + 1), v j) := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => by ring
        _ = (ρ * ∑ i : Fin (m + 1), chartDirU y i) * ∑ j : Fin (m + 1), v j := by
              rw [← Finset.sum_mul, ← Finset.mul_sum]
    rw [hsplit, chartDirU_sum_zero hsum]
    simp only [mul_zero, zero_mul, add_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
    rw [Finset.mul_sum]
  refine ⟨hequi, ?_⟩
  intro G E μ₀ μComp ε GPhi
  unfold precondRateG tabRateG
  unfold precondRateG
  have hadd_quad :
      quadForm GPhi (chartDirU y) (chartVelHat μ₀ μComp ε y) =
        quadForm (equicorrMat m α ρ) (chartDirU y) (chartVelHat μ₀ μComp ε y) +
          quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y) := by
    unfold quadForm
    dsimp [GPhi]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hid_quad :
      quadForm (equicorrMat m 1 0) (chartDirU y) (chartVelHat μ₀ μComp ε y) =
        ∑ i : Fin (m + 1), chartDirU y i * chartVelHat μ₀ μComp ε y i := by
    unfold quadForm equicorrMat
    simp only [add_zero]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (∑ j : Fin (m + 1), chartDirU y i * (if i = j then (1 : ℝ) else 0) *
        chartVelHat μ₀ μComp ε y j) =
        ∑ j : Fin (m + 1), if i = j then chartDirU y i * chartVelHat μ₀ μComp ε y j else 0 :=
      Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
    simp only [this, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  rw [hadd_quad, hequi, hid_quad]
  ring

/-- **Theorem 26.1(b) (Feature-Invariant Universal `(H)` Barrier `Λ_G(y°)`)**.
For `μComp : Fin m → ℝ` (`μ_b ≥ 0`, `‖μ_{-0}‖_2 = √(∑_b μ_b^2) > 0`), define the canonical
direction `y°_b := μ_b^2 / ∑_c μ_c^2`. Then:
1. `y° ∈ Δ_{m-1}` (`IsProbVec y°`);
2. At `ε = 0`, `v̂(0, y°) = (μ_0 - ‖μ_{-0}‖_2) u(y°)`;
3. For **every** matrix `G_Φ ∈ ℝ^{(m+1) × (m+1)}`,
   `Λ_G(y°) = κ_G (μ_0 - ‖μ_{-0}‖_2) u(y°)ᵀ G_Φ u(y°)`;
4. In particular, whenever `G ≥ 2`, `u(y°)ᵀ G_Φ u(y°) > 0` (automatic for `G_Φ ≻ 0`), and `(H)`
   is violated (`μ_0 < ‖μ_{-0}‖_2`), we have `Λ_G(y°) < 0`! -/
theorem thm26_1b_universal_H_barrier {m : ℕ} (G : ℕ)
    (GPhi : Fin (m + 1) → Fin (m + 1) → ℝ)
    (μ₀ : ℝ) {μComp : Fin m → ℝ} (hμ_nn : ∀ b, 0 ≤ μComp b)
    (hNormPos : 0 < Real.sqrt (∑ b : Fin m, (μComp b) ^ 2)) :
    let normComp : ℝ := Real.sqrt (∑ b : Fin m, (μComp b) ^ 2)
    let yCirc : Fin m → ℝ := fun b => (μComp b) ^ 2 / (∑ c : Fin m, (μComp c) ^ 2)
    IsProbVec yCirc ∧
    chartVelHat μ₀ μComp 0 yCirc = (fun i => (μ₀ - normComp) * chartDirU yCirc i) ∧
    precondLambdaG G GPhi μ₀ μComp yCirc =
      kappaG G * (μ₀ - normComp) * quadForm GPhi (chartDirU yCirc) (chartDirU yCirc) ∧
    (2 ≤ G → 0 < quadForm GPhi (chartDirU yCirc) (chartDirU yCirc) → μ₀ < normComp →
      precondLambdaG G GPhi μ₀ μComp yCirc < 0) := by
  intro normComp yCirc
  have hsum_pos : 0 < ∑ b : Fin m, (μComp b) ^ 2 := by
    by_contra hle
    push Not at hle
    have hnn : 0 ≤ ∑ b : Fin m, (μComp b) ^ 2 := Finset.sum_nonneg fun b _ => sq_nonneg _
    have h0 : ∑ b : Fin m, (μComp b) ^ 2 = 0 := le_antisymm hle hnn
    rw [h0, Real.sqrt_zero] at hNormPos
    linarith
  have hnorm_sq : normComp ^ 2 = ∑ b : Fin m, (μComp b) ^ 2 :=
    Real.sq_sqrt (le_of_lt hsum_pos)
  have hyProb : IsProbVec yCirc := by
    refine ⟨fun b => div_nonneg (sq_nonneg _) (le_of_lt hsum_pos), ?_⟩
    dsimp [yCirc]
    rw [← Finset.sum_div, div_self (ne_of_gt hsum_pos)]
  have hsqrt_yCirc : ∀ b : Fin m, Real.sqrt (yCirc b) = μComp b / normComp := by
    intro b
    dsimp [yCirc, normComp]
    rw [Real.sqrt_div (sq_nonneg _), Real.sqrt_sq (hμ_nn b)]
  have hT0 : chartSumT μComp 0 yCirc = normComp := by
    unfold chartSumT
    simp only [zero_mul, sub_zero, div_one, hsqrt_yCirc]
    have h1 : (∑ b : Fin m, μComp b * (μComp b / normComp)) =
        (∑ b : Fin m, (μComp b) ^ 2) / normComp := by
      rw [Finset.sum_div]; refine Finset.sum_congr rfl fun b _ => by ring
    rw [h1, ← hnorm_sq, sq, mul_div_cancel_left₀ _ (ne_of_gt hNormPos)]
  have hVel0 :
      chartVelHat μ₀ μComp 0 yCirc = fun i => (μ₀ - normComp) * chartDirU yCirc i := by
    funext i
    unfold chartVelHat chartDirU
    rw [hT0]
    simp only [sub_zero, Real.sqrt_one, mul_one, zero_mul, add_zero]
    refine Fin.cases ?_ (fun b => ?_) i
    · simp
    · simp only [Fin.cons_succ, div_one, hsqrt_yCirc b]
      dsimp [yCirc]
      rw [← hnorm_sq]
      field_simp [ne_of_gt hNormPos]
      ring
  have hLambda_eq :
      precondLambdaG G GPhi μ₀ μComp yCirc =
        kappaG G * (μ₀ - normComp) * quadForm GPhi (chartDirU yCirc) (chartDirU yCirc) := by
    unfold precondLambdaG precondRateG
    rw [hVel0]
    simp only [sub_zero, mul_one]
    unfold quadForm
    have hpull :
        (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
            chartDirU yCirc i * GPhi i j * ((μ₀ - normComp) * chartDirU yCirc j)) =
          (μ₀ - normComp) *
            ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
              chartDirU yCirc i * GPhi i j * chartDirU yCirc j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hpull]
    ring
  refine ⟨hyProb, hVel0, hLambda_eq, ?_⟩
  intro hG hQuadPos hViol
  rw [hLambda_eq]
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hneg : kappaG G * (μ₀ - normComp) < 0 := mul_neg_of_pos_of_neg hκ_pos (by linarith)
  exact mul_neg_of_neg_of_pos hneg hQuadPos

/-- **Theorem 26.1(c) (Non-Orthogonal Perturbation Whole-Chart Upper Bound `B_Φ(μ)`)**.
Suppose `m ≥ 1`, `(H): √(∑_b μ_b^2) ≤ μ_0`, `μ_b ≥ 0`, `∀ b, μ_b^2 ≤ μ_maxSq` (`0 ≤ μ_maxSq`),
`ε ∈ [0, 1)`, `y ∈ Δ_{m-1}`, and `E` satisfies the Euclidean operator norm bound
`∑_i (∑_j E_{ij} v_j)^2 ≤ eNorm^2 ∑_i v_i^2` (`0 ≤ eNorm`). Then:
1. `(1 - ε) ‖v̂(ε, y)‖_2^2 ≤ (1 + ∑_b y_b^2) B_Φ(μ)^2`;
2. `(1 - ε) |u(y)ᵀ E v̂(ε, y)| / (1 + ∑_b y_b^2) ≤ eNorm · √(1 - ε) · B_Φ(μ)`. -/
theorem thm26_1c_perturbation_bound {m : ℕ} (hm : 1 ≤ m)
    {μ₀ μMaxSq eNorm ε : ℝ} {μComp y : Fin m → ℝ}
    (hμ_nn : ∀ b, 0 ≤ μComp b)
    (hH : Real.sqrt (∑ b : Fin m, (μComp b) ^ 2) ≤ μ₀)
    (hMaxSq : ∀ b, (μComp b) ^ 2 ≤ μMaxSq) (hMaxSq_nn : 0 ≤ μMaxSq)
    (heNorm : 0 ≤ eNorm)
    (hε0 : 0 ≤ ε) (hε1 : ε < 1) (hy : IsProbVec y)
    {E : Fin (m + 1) → Fin (m + 1) → ℝ}
    (hOpNorm : ∀ v : Fin (m + 1) → ℝ,
      (∑ i : Fin (m + 1), (∑ j : Fin (m + 1), E i j * v j) ^ 2) ≤
        eNorm ^ 2 * ∑ i : Fin (m + 1), (v i) ^ 2) :
    let S2 : ℝ := ∑ b : Fin m, (y b) ^ 2
    let vHat := chartVelHat μ₀ μComp ε y
    (1 - ε) * (∑ i : Fin (m + 1), (vHat i) ^ 2) ≤ (1 + S2) * (pertConstBPhi m μ₀ μMaxSq) ^ 2 ∧
    ((1 - ε) * |quadForm E (chartDirU y) vHat|) / (1 + S2) ≤
      eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq := by
  intro S2 vHat
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have h1_sub_pos : 0 < 1 - ε := by linarith
  have hμ₀_nn : 0 ≤ μ₀ := le_trans (Real.sqrt_nonneg _) hH
  have hS2_nn : 0 ≤ S2 := Finset.sum_nonneg fun b _ => sq_nonneg _
  have h1S2_pos : 0 < 1 + S2 := by linarith
  have hy_le1 : ∀ b : Fin m, y b ≤ 1 := by
    intro b
    have hrest : 0 ≤ ∑ c ∈ Finset.univ.erase b, y c := Finset.sum_nonneg fun c _ => hy.1 c
    have h1 := Finset.add_sum_erase Finset.univ y (Finset.mem_univ b)
    linarith [hy.2]
  have hden_yb : ∀ b : Fin m, 1 - ε ≤ 1 - ε * y b := fun b => by
    nlinarith [hy_le1 b, hε0]
  -- Step 1: Bound `0 ≤ T(ε, y) ≤ μ_0 / √(1 - ε)`
  set T : ℝ := chartSumT μComp ε y
  have hT_nn : 0 ≤ T :=
    Finset.sum_nonneg fun b _ => mul_nonneg (hμ_nn b) (Real.sqrt_nonneg _)
  have hT_ub : T ≤ μ₀ / Real.sqrt (1 - ε) := by
    have hterm_le : ∀ b : Fin m,
        μComp b * Real.sqrt (y b / (1 - ε * y b)) ≤
          (μComp b * Real.sqrt (y b)) / Real.sqrt (1 - ε) := by
      intro b
      rw [Real.sqrt_div (hy.1 b), mul_div_assoc']
      exact div_le_div_of_nonneg_left (mul_nonneg (hμ_nn b) (Real.sqrt_nonneg _))
        (Real.sqrt_pos.mpr h1_sub_pos) (Real.sqrt_le_sqrt (hden_yb b))
    have hsum_sy : ∑ b : Fin m, μComp b * Real.sqrt (y b) ≤ μ₀ := by
      have hCS := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ μComp (fun b => Real.sqrt (y b))
      have hsy2 : (∑ b : Fin m, (Real.sqrt (y b)) ^ 2) = 1 := by
        calc
          (∑ b : Fin m, (Real.sqrt (y b)) ^ 2) = ∑ b : Fin m, y b :=
            Finset.sum_congr rfl fun b _ => Real.sq_sqrt (hy.1 b)
          _ = 1 := hy.2
      rw [hsy2, mul_one] at hCS
      have hsq_μ₀ : (∑ b : Fin m, (μComp b) ^ 2) ≤ μ₀ ^ 2 := by
        have := Real.sq_sqrt (Finset.sum_nonneg fun b (_ : b ∈ Finset.univ) => sq_nonneg (μComp b))
        nlinarith [Real.sqrt_nonneg (∑ b : Fin m, (μComp b) ^ 2)]
      exact le_of_sq_le_sq (le_trans hCS hsq_μ₀) hμ₀_nn
    calc
      T ≤ ∑ b : Fin m, (μComp b * Real.sqrt (y b)) / Real.sqrt (1 - ε) :=
        Finset.sum_le_sum fun b _ => hterm_le b
      _ = (∑ b : Fin m, μComp b * Real.sqrt (y b)) / Real.sqrt (1 - ε) := (Finset.sum_div ..).symm
      _ ≤ μ₀ / Real.sqrt (1 - ε) :=
        div_le_div_of_nonneg_right hsum_sy (Real.sqrt_nonneg _)
  -- Step 2: Bound `vHat 0` and `C = μ_0 √(1 - ε) + ε T`
  have hs1_pos : 0 < Real.sqrt (1 - ε) := Real.sqrt_pos.mpr h1_sub_pos
  have hs1_sq : Real.sqrt (1 - ε) * Real.sqrt (1 - ε) = 1 - ε :=
    Real.mul_self_sqrt (le_of_lt h1_sub_pos)
  have h1eT_le : (1 - ε) * T ≤ μ₀ * Real.sqrt (1 - ε) := by
    have h := mul_le_mul_of_nonneg_left hT_ub (le_of_lt h1_sub_pos)
    have hrhs : (1 - ε) * (μ₀ / Real.sqrt (1 - ε)) = μ₀ * Real.sqrt (1 - ε) := by
      calc
        (1 - ε) * (μ₀ / Real.sqrt (1 - ε))
            = (Real.sqrt (1 - ε) * Real.sqrt (1 - ε)) * (μ₀ / Real.sqrt (1 - ε)) := by rw [hs1_sq]
        _ = μ₀ * Real.sqrt (1 - ε) := by field_simp [ne_of_gt hs1_pos]
    linarith
  have hv0_sq : (1 - ε) * (vHat 0) ^ 2 ≤ μ₀ ^ 2 := by
    have hv0_eq : vHat 0 = μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T := rfl
    rw [hv0_eq]
    have hv0_nn : 0 ≤ μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T := by linarith
    have hv0_ub : μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T ≤ μ₀ * Real.sqrt (1 - ε) := by
      have : 0 ≤ (1 - ε) * T := mul_nonneg (le_of_lt h1_sub_pos) hT_nn
      linarith
    have hsq1 : (μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T) ^ 2 ≤ (μ₀ * Real.sqrt (1 - ε)) ^ 2 := by
      nlinarith
    calc
      (1 - ε) * (μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T) ^ 2
          ≤ (1 - ε) * (μ₀ * Real.sqrt (1 - ε)) ^ 2 :=
            mul_le_mul_of_nonneg_left hsq1 (le_of_lt h1_sub_pos)
      _ = (1 - ε) ^ 2 * μ₀ ^ 2 := by rw [mul_pow, Real.sq_sqrt (le_of_lt h1_sub_pos)]; ring
      _ ≤ 1 * μ₀ ^ 2 := by
            refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
            nlinarith
      _ = μ₀ ^ 2 := one_mul _
  set C : ℝ := μ₀ * Real.sqrt (1 - ε) + ε * T
  have hC_nn : 0 ≤ C := by positivity
  have h1eC_sq : (1 - ε) * C ^ 2 ≤ μ₀ ^ 2 := by
    have hC_ub : C ≤ μ₀ / Real.sqrt (1 - ε) := by
      dsimp [C]
      have h1 : ε * T ≤ ε * (μ₀ / Real.sqrt (1 - ε)) := mul_le_mul_of_nonneg_left hT_ub hε0
      have h2 : μ₀ * Real.sqrt (1 - ε) + ε * (μ₀ / Real.sqrt (1 - ε)) = μ₀ / Real.sqrt (1 - ε) := by
        field_simp [ne_of_gt hs1_pos]
        rw [sq, hs1_sq]
        ring
      linarith
    have hC2 : C ^ 2 ≤ (μ₀ / Real.sqrt (1 - ε)) ^ 2 := by nlinarith
    calc
      (1 - ε) * C ^ 2 ≤ (1 - ε) * (μ₀ / Real.sqrt (1 - ε)) ^ 2 :=
        mul_le_mul_of_nonneg_left hC2 (le_of_lt h1_sub_pos)
      _ = μ₀ ^ 2 := by
        rw [div_pow, Real.sq_sqrt (le_of_lt h1_sub_pos), mul_div_cancel₀ _ (ne_of_gt h1_sub_pos)]
  -- Step 3: Bound `∑_b (1 - ε) vHat_{b+1}^2 ≤ μ_0^2 S_2 + μ_maxSq`
  have hvb_sum :
      (1 - ε) * (∑ b : Fin m, (vHat b.succ) ^ 2) ≤ μ₀ ^ 2 * S2 + μMaxSq := by
    have hvb_le : ∀ b : Fin m,
        (vHat b.succ) ^ 2 ≤
          (μComp b) ^ 2 * (y b / (1 - ε * y b)) + (y b) ^ 2 * C ^ 2 := by
      intro b
      let rb : ℝ := μComp b * Real.sqrt (y b / (1 - ε * y b))
      have hrb_nn : 0 ≤ rb := mul_nonneg (hμ_nn b) (Real.sqrt_nonneg _)
      have hyC_nn : 0 ≤ y b * C := mul_nonneg (hy.1 b) hC_nn
      have hvb_eq : vHat b.succ = rb - y b * C := rfl
      rw [hvb_eq]
      have hcross : (rb - y b * C) ^ 2 ≤ rb ^ 2 + (y b * C) ^ 2 := by nlinarith
      have hrb_sq : rb ^ 2 = (μComp b) ^ 2 * (y b / (1 - ε * y b)) := by
        dsimp [rb]
        rw [mul_pow, Real.sq_sqrt (div_nonneg (hy.1 b) (by linarith [hden_yb b]))]
      nlinarith
    have hsum1 :
        (1 - ε) * (∑ b : Fin m, (vHat b.succ) ^ 2) ≤
          (∑ b : Fin m, (μComp b) ^ 2 * ((1 - ε) * y b / (1 - ε * y b))) +
            ((1 - ε) * C ^ 2) * S2 := by
      calc
        (1 - ε) * (∑ b : Fin m, (vHat b.succ) ^ 2)
            ≤ (1 - ε) * ∑ b : Fin m,
                ((μComp b) ^ 2 * (y b / (1 - ε * y b)) + (y b) ^ 2 * C ^ 2) :=
              mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun b _ => hvb_le b)
                (le_of_lt h1_sub_pos)
        _ = (∑ b : Fin m, (μComp b) ^ 2 * ((1 - ε) * y b / (1 - ε * y b))) +
              ((1 - ε) * C ^ 2) * S2 := by
              dsimp [S2]
              rw [Finset.sum_add_distrib, mul_add, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
              congr 1
              · refine Finset.sum_congr rfl fun b _ => by ring
              · refine Finset.sum_congr rfl fun b _ => by ring
    have hfrac_le : ∀ b : Fin m, (1 - ε) * y b / (1 - ε * y b) ≤ y b := by
      intro b
      have hden_pos : 0 < 1 - ε * y b := lt_of_lt_of_le h1_sub_pos (hden_yb b)
      rw [div_le_iff₀ hden_pos]
      nlinarith [hden_yb b, hy.1 b]
    have hsum_r :
        (∑ b : Fin m, (μComp b) ^ 2 * ((1 - ε) * y b / (1 - ε * y b))) ≤ μMaxSq := by
      calc
        (∑ b : Fin m, (μComp b) ^ 2 * ((1 - ε) * y b / (1 - ε * y b)))
            ≤ ∑ b : Fin m, μMaxSq * y b := by
              refine Finset.sum_le_sum fun b _ => ?_
              have h1 := mul_le_mul_of_nonneg_left (hfrac_le b) (sq_nonneg (μComp b))
              have h2 := mul_le_mul_of_nonneg_right (hMaxSq b) (hy.1 b)
              exact le_trans h1 h2
        _ = μMaxSq * ∑ b : Fin m, y b := (Finset.mul_sum ..).symm
        _ = μMaxSq := by rw [hy.2, mul_one]
    have hC_S2 : ((1 - ε) * C ^ 2) * S2 ≤ μ₀ ^ 2 * S2 :=
      mul_le_mul_of_nonneg_right h1eC_sq hS2_nn
    linarith
  -- Step 4: `S_2 ≥ 1 / m` by Cauchy-Schwarz on `∑ y_b = 1`!
  have hm_S2 : 1 ≤ (m : ℝ) * S2 := by
    have hCS := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ y (fun _ => (1 : ℝ))
    simp only [mul_one, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, hy.2] at hCS
    dsimp [S2]
    linarith
  have hinv_S2 : 1 ≤ ((m : ℝ) / ((m : ℝ) + 1)) * (1 + S2) := by
    have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
    rw [div_mul_eq_mul_div, one_le_div hm1_pos]
    linarith
  have hBPhi_sq : (pertConstBPhi m μ₀ μMaxSq) ^ 2 =
      μ₀ ^ 2 + ((m : ℝ) / ((m : ℝ) + 1)) * μMaxSq := by
    unfold pertConstBPhi
    exact Real.sq_sqrt (by positivity)
  have hnorm_bound :
      (1 - ε) * (∑ i : Fin (m + 1), (vHat i) ^ 2) ≤ (1 + S2) * (pertConstBPhi m μ₀ μMaxSq) ^ 2 := by
    rw [Fin.sum_univ_succ, mul_add, hBPhi_sq]
    have hmax_le : μMaxSq ≤ ((m : ℝ) / ((m : ℝ) + 1)) * (1 + S2) * μMaxSq := by
      have := mul_le_mul_of_nonneg_right hinv_S2 hMaxSq_nn
      linarith
    linarith
  refine ⟨hnorm_bound, ?_⟩
  -- Step 5: Operator norm Cauchy-Schwarz `|uᵀ E v̂| ≤ ‖u‖_2 ‖E v̂‖_2 ≤ eNorm √(1 + S_2) ‖v̂‖_2`
  rw [div_le_iff₀ h1S2_pos]
  have hquad_sq :
      (quadForm E (chartDirU y) vHat) ^ 2 ≤
        (1 + S2) * (eNorm ^ 2 * ∑ i : Fin (m + 1), (vHat i) ^ 2) := by
    have hq_eq :
        quadForm E (chartDirU y) vHat =
          ∑ i : Fin (m + 1), chartDirU y i * (∑ j : Fin (m + 1), E i j * vHat j) := by
      unfold quadForm
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hq_eq]
    have hCS := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (chartDirU y)
      (fun i => ∑ j : Fin (m + 1), E i j * vHat j)
    rw [chartDirU_norm_sq] at hCS
    exact le_trans hCS (mul_le_mul_of_nonneg_left (hOpNorm vHat) (le_of_lt h1S2_pos))
  have hlhs_sq :
      ((1 - ε) * |quadForm E (chartDirU y) vHat|) ^ 2 ≤
        (eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2)) ^ 2 := by
    rw [mul_pow, sq_abs]
    calc
      (1 - ε) ^ 2 * (quadForm E (chartDirU y) vHat) ^ 2
          ≤ (1 - ε) ^ 2 * ((1 + S2) * (eNorm ^ 2 * ∑ i : Fin (m + 1), (vHat i) ^ 2)) :=
            mul_le_mul_of_nonneg_left hquad_sq (sq_nonneg _)
      _ = (1 - ε) * (1 + S2) * eNorm ^ 2 * ((1 - ε) * ∑ i : Fin (m + 1), (vHat i) ^ 2) := by ring
      _ ≤ (1 - ε) * (1 + S2) * eNorm ^ 2 * ((1 + S2) * (pertConstBPhi m μ₀ μMaxSq) ^ 2) :=
            mul_le_mul_of_nonneg_left hnorm_bound (by positivity)
      _ = (eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2)) ^ 2 := by
            have hs : (Real.sqrt (1 - ε)) ^ 2 = 1 - ε := Real.sq_sqrt (le_of_lt h1_sub_pos)
            calc
              (1 - ε) * (1 + S2) * eNorm ^ 2 * ((1 + S2) * (pertConstBPhi m μ₀ μMaxSq) ^ 2)
                  = eNorm ^ 2 * (Real.sqrt (1 - ε)) ^ 2 * (pertConstBPhi m μ₀ μMaxSq) ^ 2 *
                      (1 + S2) ^ 2 := by rw [hs]; ring
              _ = (eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2)) ^ 2 := by ring
  have hrhs_nn : 0 ≤ eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2) := by
    unfold pertConstBPhi; positivity
  exact le_of_sq_le_sq hlhs_sq hrhs_nn

/-- **Theorem 26.1(e) (Whole-Chart Linear Lower Bound & Strict Basin Positivity on `ε < ε_crit`)**.
Suppose `m ≥ 1`, `G ≥ 2`, `G_Φ = α I + ρ 1 1ᵀ + E` (`α > 0`), `E` has operator norm bound `eNorm ≥ 0`,
`μComp` satisfies `μ_b ≥ 0`, `(H): ‖μ_{-0}‖_2 ≤ μ_0`, `μ_b^2 ≤ μ_maxSq` (`0 ≤ μ_maxSq`), and let
`mLambda ≥ γ_∞ ‖μ_{-0}‖_2` (for instance the cured `mLambda = γ_∞ ‖μ_{-0}‖_2` or classical
`mLambda = √(21 / 20) ‖μ_{-0}‖_2`). Then for ALL `ε ∈ [0, 1)` and ALL `y ∈ Δ_{m-1}`:
1. **(Whole-Chart Linear Lower Bound, Eq. 26.7)**:
   `g_G(ε, y) / (κ_G (1 + ∑_b y_b^2) √(1 - ε)) ≥ α [ (1 - ε) μ_0 - (1 - ε / 2) mLambda ] - eNorm B_Φ(μ)`;
2. **(Whole-Chart Strict Positivity on `[0, ε_crit)`)**:
   Whenever `μ_0 > mLambda / 2` and `0 ≤ ε < epsCritPrecond m α eNorm μ_0 mLambda μ_maxSq`
   (with `ε < 1`), we have `g_G(ε, y) > 0` across the **entire** simplex `y ∈ Δ_{m-1}`! -/
theorem thm26_1e_whole_chart_basin_positivity {m : ℕ} (hm : 1 ≤ m) {G : ℕ} (hG : 2 ≤ G)
    {α ρ eNorm μ₀ mLambda μMaxSq ε : ℝ} (hα : 0 < α) (heNorm : 0 ≤ eNorm)
    {μComp y : Fin m → ℝ} (hμ_nn : ∀ b, 0 ≤ μComp b)
    (hH : Real.sqrt (∑ b : Fin m, (μComp b) ^ 2) ≤ μ₀)
    (hmLambda : gammaInfty * Real.sqrt (∑ b : Fin m, (μComp b) ^ 2) ≤ mLambda)
    (hMaxSq : ∀ b, (μComp b) ^ 2 ≤ μMaxSq) (hMaxSq_nn : 0 ≤ μMaxSq)
    (hε0 : 0 ≤ ε) (hε1 : ε < 1) (hy : IsProbVec y)
    {E : Fin (m + 1) → Fin (m + 1) → ℝ}
    (hOpNorm : ∀ v : Fin (m + 1) → ℝ,
      (∑ i : Fin (m + 1), (∑ j : Fin (m + 1), E i j * v j) ^ 2) ≤
        eNorm ^ 2 * ∑ i : Fin (m + 1), (v i) ^ 2) :
    let GPhi : Fin (m + 1) → Fin (m + 1) → ℝ := fun i j => equicorrMat m α ρ i j + E i j
    let S2 : ℝ := ∑ b : Fin m, (y b) ^ 2
    α * ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq ≤
      precondRateG G GPhi μ₀ μComp ε y / (kappaG G * (1 + S2) * Real.sqrt (1 - ε)) ∧
    (mLambda / 2 < μ₀ → ε < epsCritPrecond m α eNorm μ₀ mLambda μMaxSq →
      0 < precondRateG G GPhi μ₀ μComp ε y) := by
  intro GPhi S2
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have h1_sub_pos : 0 < 1 - ε := by linarith
  have hs1_pos : 0 < Real.sqrt (1 - ε) := Real.sqrt_pos.mpr h1_sub_pos
  have hS2_nn : 0 ≤ S2 := Finset.sum_nonneg fun b _ => sq_nonneg _
  have h1S2_pos : 0 < 1 + S2 := by linarith
  have hden_pos : 0 < kappaG G * (1 + S2) * Real.sqrt (1 - ε) := by positivity
  -- Decompose `g_G` via Theorem 26.1(a)
  have hdecomp := (thm26_1a_equicorrelated_invisibility hy.2 α ρ).2 G E μ₀ μComp ε
  -- Exact inner product `u(y)ᵀ v̂(ε, y)` for the tabular term
  have hy_le1 : ∀ b : Fin m, y b ≤ 1 := by
    intro b
    have hrest : 0 ≤ ∑ c ∈ Finset.univ.erase b, y c := Finset.sum_nonneg fun c _ => hy.1 c
    have h1 := Finset.add_sum_erase Finset.univ y (Finset.mem_univ b)
    linarith [hy.2]
  have htab_exact :
      tabRateG G μ₀ μComp ε y =
        kappaG G * Real.sqrt (1 - ε) *
          ((1 - ε) * (1 + S2) * μ₀ -
            ∑ b : Fin m,
              μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
                ((1 + y b) - ε * (1 + S2))) := by
    unfold tabRateG precondRateG
    rw [(thm26_1a_equicorrelated_invisibility hy.2 1 0).1, one_mul]
    rw [Fin.sum_univ_succ]
    unfold chartDirU chartVelHat
    simp only [Fin.cons_zero, Fin.cons_succ, one_mul, neg_mul]
    set T := chartSumT μComp ε y
    have hsum_neg :
        (∑ x : Fin m, -(y x * (μComp x * Real.sqrt (y x / (1 - ε * y x)) -
            y x * (μ₀ * Real.sqrt (1 - ε) + ε * T)))) =
          -(∑ b : Fin m, y b * (μComp b * Real.sqrt (y b / (1 - ε * y b)))) +
            S2 * (μ₀ * Real.sqrt (1 - ε) + ε * T) := by
      dsimp [S2]
      have h1 :
          (∑ x : Fin m, -(y x * (μComp x * Real.sqrt (y x / (1 - ε * y x)) -
              y x * (μ₀ * Real.sqrt (1 - ε) + ε * T)))) =
            ∑ x : Fin m, (-(y x * (μComp x * Real.sqrt (y x / (1 - ε * y x)))) +
              (y x) ^ 2 * (μ₀ * Real.sqrt (1 - ε) + ε * T)) :=
        Finset.sum_congr rfl fun x _ => by ring
      rw [h1, Finset.sum_add_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul]
    rw [hsum_neg]
    have hs1_sq : (1 - ε) = Real.sqrt (1 - ε) * Real.sqrt (1 - ε) :=
      (Real.mul_self_sqrt (le_of_lt h1_sub_pos)).symm
    have hT_combine :
        (1 - ε) * T + (∑ b : Fin m, y b * (μComp b * Real.sqrt (y b / (1 - ε * y b)))) -
            S2 * (ε * T) =
          ∑ b : Fin m,
            μComp b * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
              ((1 + y b) - ε * (1 + S2)) := by
      dsimp [T, chartSumT]
      rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib,
        ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [Real.sqrt_div (hy.1 b)]
      ring
    calc
      kappaG G * (1 - ε) *
          (μ₀ * Real.sqrt (1 - ε) - (1 - ε) * T +
            (-(∑ b : Fin m, y b * (μComp b * Real.sqrt (y b / (1 - ε * y b)))) +
              S2 * (μ₀ * Real.sqrt (1 - ε) + ε * T)))
          = kappaG G * (1 - ε) *
              ((1 + S2) * μ₀ * Real.sqrt (1 - ε) -
                ((1 - ε) * T +
                  (∑ b : Fin m, y b * (μComp b * Real.sqrt (y b / (1 - ε * y b)))) -
                  S2 * (ε * T))) := by ring
      _ = kappaG G * (1 - ε) *
            ((1 + S2) * μ₀ * Real.sqrt (1 - ε) -
              ∑ b : Fin m,
                μComp b * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
                  ((1 + y b) - ε * (1 + S2))) := by rw [hT_combine]
      _ = kappaG G * Real.sqrt (1 - ε) *
            ((1 - ε) * (1 + S2) * μ₀ -
              Real.sqrt (1 - ε) *
                ∑ b : Fin m,
                  μComp b * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
                    ((1 + y b) - ε * (1 + S2))) := by
            set s1 := Real.sqrt (1 - ε)
            set Bsum := ∑ b : Fin m,
              μComp b * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
                ((1 + y b) - ε * (1 + S2))
            have hs : s1 * s1 = 1 - ε := hs1_sq.symm
            linear_combination kappaG G * Bsum * hs
      _ = _ := by
            congr 2
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun b _ => by ring
  -- Coordinatewise upper bound on the subtracted sum in `htab_exact`!
  have hs1_linear : Real.sqrt (1 - ε) ≤ 1 - ε / 2 := by
    rw [Real.sqrt_le_iff]
    refine ⟨by linarith, by nlinarith [sq_nonneg ε]⟩
  have hcoord_ub : ∀ b : Fin m,
      μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
          ((1 + y b) - ε * (1 + S2)) ≤
        (1 - ε / 2) * (μComp b * Real.sqrt (y b) * (1 + y b)) := by
    intro b
    have hden_b : 0 < 1 - ε * y b := by nlinarith [hy_le1 b, hε0, hε1]
    have hsden_b : 0 < Real.sqrt (1 - ε * y b) := Real.sqrt_pos.mpr hden_b
    by_cases hqb : (1 + y b) - ε * (1 + S2) ≤ 0
    · have hlhs_np :
          μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
            ((1 + y b) - ε * (1 + S2)) ≤ 0 := by
        have hpref_nn : 0 ≤ μComp b * Real.sqrt (1 - ε) *
            (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) := by
          have := hμ_nn b; positivity
        exact mul_nonpos_of_nonneg_of_nonpos hpref_nn hqb
      have hrhs_nn : 0 ≤ (1 - ε / 2) * (μComp b * Real.sqrt (y b) * (1 + y b)) := by
        have h1 : 0 ≤ 1 - ε / 2 := by linarith
        have h2 : 0 ≤ μComp b := hμ_nn b
        have h3 : 0 ≤ 1 + y b := by linarith [hy.1 b]
        positivity
      exact le_trans hlhs_np hrhs_nn
    · push Not at hqb
      -- Key inequality: `((1 + y_b) - ε (1 + S_2)) / √(1 - ε y_b) ≤ 1 + y_b`!
      have hy2_le_S2 : (y b) ^ 2 ≤ S2 := by
        dsimp [S2]
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ b)]
        have : 0 ≤ ∑ c ∈ Finset.univ.erase b, (y c) ^ 2 :=
          Finset.sum_nonneg fun c _ => sq_nonneg _
        linarith
      have hS2_gap : y b * (1 + y b) ≤ 1 + S2 := by
        nlinarith [hy_le1 b, hy2_le_S2]
      have h1_ey_le_sqrt : 1 - ε * y b ≤ Real.sqrt (1 - ε * y b) := by
        rw [Real.le_sqrt (le_of_lt hden_b) (le_of_lt hden_b)]
        have hle1 : 1 - ε * y b ≤ 1 := by nlinarith [hε0, hy.1 b]
        nlinarith
      have hq_div_le : ((1 + y b) - ε * (1 + S2)) / Real.sqrt (1 - ε * y b) ≤ 1 + y b := by
        rw [div_le_iff₀ hsden_b]
        have h1 : (1 + y b) - ε * (1 + S2) ≤ (1 + y b) * (1 - ε * y b) := by
          nlinarith [hε0, hS2_gap]
        have h2 : (1 + y b) * (1 - ε * y b) ≤ (1 + y b) * Real.sqrt (1 - ε * y b) :=
          mul_le_mul_of_nonneg_left h1_ey_le_sqrt (by linarith [hy.1 b])
        linarith
      calc
        μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
            ((1 + y b) - ε * (1 + S2))
            = (μComp b * Real.sqrt (y b)) * Real.sqrt (1 - ε) *
                (((1 + y b) - ε * (1 + S2)) / Real.sqrt (1 - ε * y b)) := by ring
        _ ≤ (μComp b * Real.sqrt (y b)) * Real.sqrt (1 - ε) * (1 + y b) :=
              mul_le_mul_of_nonneg_left hq_div_le
                (mul_nonneg (mul_nonneg (hμ_nn b) (Real.sqrt_nonneg _)) (le_of_lt hs1_pos))
        _ = Real.sqrt (1 - ε) * (μComp b * Real.sqrt (y b) * (1 + y b)) := by ring
        _ ≤ (1 - ε / 2) * (μComp b * Real.sqrt (y b) * (1 + y b)) :=
              mul_le_mul_of_nonneg_right hs1_linear
                (mul_nonneg (mul_nonneg (hμ_nn b) (Real.sqrt_nonneg _)) (by linarith [hy.1 b]))
  have hsum_ub :
      (∑ b : Fin m,
          μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
            ((1 + y b) - ε * (1 + S2))) ≤
        (1 - ε / 2) * (1 + S2) * mLambda := by
    have hgamma := thm31_8b_universal_gammaInfty_bound hμ_nn hy
    have hR_le : (∑ b : Fin m, μComp b * Real.sqrt (y b) * (1 + y b)) ≤ (1 + S2) * mLambda := by
      have h1 := (div_le_iff₀ h1S2_pos).mp (le_trans hgamma hmLambda)
      linarith
    calc
      (∑ b : Fin m, _)
          ≤ ∑ b : Fin m, (1 - ε / 2) * (μComp b * Real.sqrt (y b) * (1 + y b)) :=
            Finset.sum_le_sum fun b _ => hcoord_ub b
      _ = (1 - ε / 2) * ∑ b : Fin m, μComp b * Real.sqrt (y b) * (1 + y b) :=
            (Finset.mul_sum ..).symm
      _ ≤ (1 - ε / 2) * ((1 + S2) * mLambda) :=
            mul_le_mul_of_nonneg_left hR_le (by linarith)
      _ = (1 - ε / 2) * (1 + S2) * mLambda := by ring
  have htab_lb :
      kappaG G * (1 + S2) * Real.sqrt (1 - ε) *
          ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) ≤
        tabRateG G μ₀ μComp ε y := by
    rw [htab_exact]
    have hpref : 0 < kappaG G * Real.sqrt (1 - ε) := mul_pos hκ_pos hs1_pos
    have hbr :
        (1 + S2) * ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) ≤
          (1 - ε) * (1 + S2) * μ₀ -
            ∑ b : Fin m,
              μComp b * Real.sqrt (1 - ε) * (Real.sqrt (y b) / Real.sqrt (1 - ε * y b)) *
                ((1 + y b) - ε * (1 + S2)) := by
      linarith
    have := mul_le_mul_of_nonneg_left hbr (le_of_lt hpref)
    linarith
  -- Perturbation term bound from Theorem 26.1(c)
  have hpert := (thm26_1c_perturbation_bound hm hμ_nn hH hMaxSq hMaxSq_nn heNorm hε0 hε1 hy
    hOpNorm).2
  have hpert_abs :
      -(kappaG G * (1 + S2) * Real.sqrt (1 - ε) * (eNorm * pertConstBPhi m μ₀ μMaxSq)) ≤
        kappaG G * (1 - ε) * quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y) := by
    have h1 :
        (1 - ε) * |quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y)| ≤
          eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2) :=
      (div_le_iff₀ h1S2_pos).mp hpert
    have h2 :
        -|quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y)| ≤
          quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y) := neg_abs_le _
    have h3 :
        -((1 - ε) * |quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y)|) ≤
          (1 - ε) * quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y) := by
      nlinarith
    have h4 :
        -(eNorm * Real.sqrt (1 - ε) * pertConstBPhi m μ₀ μMaxSq * (1 + S2)) ≤
          (1 - ε) * quadForm E (chartDirU y) (chartVelHat μ₀ μComp ε y) :=
      le_trans (neg_le_neg h1) h3
    have := mul_le_mul_of_nonneg_left h4 (le_of_lt hκ_pos)
    linarith
  have hlinear_lb :
      α * ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq ≤
        precondRateG G GPhi μ₀ μComp ε y / (kappaG G * (1 + S2) * Real.sqrt (1 - ε)) := by
    rw [le_div_iff₀ hden_pos]
    change (α * ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq) *
        (kappaG G * (1 + S2) * Real.sqrt (1 - ε)) ≤
      precondRateG G (fun i j => equicorrMat m α ρ i j + E i j) μ₀ μComp ε y
    rw [hdecomp]
    have hα_tab := mul_le_mul_of_nonneg_left htab_lb (le_of_lt hα)
    linarith
  refine ⟨hlinear_lb, ?_⟩
  intro hslope hε_crit
  unfold epsCritPrecond at hε_crit
  have hslope_pos : 0 < α * (μ₀ - mLambda / 2) := mul_pos hα (by linarith)
  have hε_mul : ε * (α * (μ₀ - mLambda / 2)) <
      α * (μ₀ - mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq :=
    (lt_div_iff₀ hslope_pos).mp hε_crit
  have hrhs_pos :
      0 < α * ((1 - ε) * μ₀ - (1 - ε / 2) * mLambda) - eNorm * pertConstBPhi m μ₀ μMaxSq := by
    linarith
  have hdiv_pos : 0 < precondRateG G GPhi μ₀ μComp ε y /
      (kappaG G * (1 + S2) * Real.sqrt (1 - ε)) :=
    lt_of_lt_of_le hrhs_pos hlinear_lb
  exact (div_pos_iff_of_pos_right hden_pos).mp hdiv_pos

/-- **Theorem 31.10(c) (Closed-Form Prior Thresholds for Standard Zero Initialization `θ(0) = 0`)**.
Exact closed-form equivalences and sufficient conditions for zero initialization `θ(0) = 0` to
fall directly inside the forward-invariant anti-learning basin (`ε̄(0) < ε_crit`):
1. **(Zero-Init + Zero-Bias Population Std, Symmetric Pool, `M ≥ 3`)**:
   With `M_Λ = (1 - μ_0) / √(M - 1)` and `μ_0 ∈ (0, 1]` satisfying `μ_0 > M_Λ / 2`:
   `(M - 1) / M < (μ_0 - M_Λ) / (μ_0 - M_Λ / 2) ↔ (M + 1) / (M + 1 + 2 √(M - 1)) < μ_0`;
2. **(Zero-Init + Zero-Bias Sample Std, `M ≥ 2, G ≥ 2`)**:
   For `μ_0 > 0, μ_max > 0`:
   `((M - 1) / M) / ((1 / M) ^ (G - 1)) < 2 (μ_0 - μ_max) / (G √(G - 1) μ_max) ↔ 1 + (1 / 2) G √(G - 1) (M - 1) M^{G - 2} < μ_0 / μ_max`;
3. **(Zero-Init + Shared Reference Prior Bias `b_0`, Eq. 2.15)**:
   For any `ε_crit ∈ (0, 1)` and prior bias `b_0(0), b_0(1..m)`:
   `(∑_b exp(b_0(b))) / (exp(b_0(0)) + ∑_b exp(b_0(b))) < ε_crit ↔ ∑_b exp(b_0(b) - b_0(0)) < ε_crit / (1 - ε_crit)`,
   and whenever `m ≥ 1` and `b_0(0) - b_max > log ((m (1 - ε_crit)) / ε_crit)` (`∀ b, b_0(b) ≤ b_max`),
   zero initialization falls strictly inside the anti-learning basin! -/
theorem thm31_10c_zero_init_closed_form_thresholds :
    -- (c)(i-pop): Population-std zero-bias symmetric threshold
    (∀ {M : ℕ}, 3 ≤ M → ∀ {μ₀ : ℝ},
      let mLam : ℝ := (1 - μ₀) / Real.sqrt ((M : ℝ) - 1)
      mLam / 2 < μ₀ →
        (((M : ℝ) - 1) / (M : ℝ) < (μ₀ - mLam) / (μ₀ - mLam / 2) ↔
          ((M : ℝ) + 1) / ((M : ℝ) + 1 + 2 * Real.sqrt ((M : ℝ) - 1)) < μ₀)) ∧
    -- (c)(i-samp): Sample-std zero-bias threshold
    (∀ {M G : ℕ}, 2 ≤ M → 2 ≤ G → ∀ {μ₀ μMax : ℝ}, 0 < μMax →
      ((((M : ℝ) - 1) / (M : ℝ)) / ((1 / (M : ℝ)) ^ (G - 1)) <
          (2 * (μ₀ - μMax)) / ((G : ℝ) * Real.sqrt ((G : ℝ) - 1) * μMax) ↔
        1 + (1 / 2) * (G : ℝ) * Real.sqrt ((G : ℝ) - 1) * ((M : ℝ) - 1) *
          (M : ℝ) ^ (G - 2) < μ₀ / μMax)) ∧
    -- (c)(ii): Reference prior bias `b_0` iff & logarithmic sufficient condition
    (∀ {m : ℕ} {εCrit b0 : ℝ} {bComp : Fin m → ℝ},
      0 < εCrit → εCrit < 1 →
        (((∑ b : Fin m, Real.exp (bComp b)) /
            (Real.exp b0 + ∑ b : Fin m, Real.exp (bComp b)) < εCrit ↔
          (∑ b : Fin m, Real.exp (bComp b - b0)) < εCrit / (1 - εCrit)) ∧
         (1 ≤ m → ∀ {bMax : ℝ}, (∀ b, bComp b ≤ bMax) →
           Real.log (((m : ℝ) * (1 - εCrit)) / εCrit) < b0 - bMax →
           (∑ b : Fin m, Real.exp (bComp b)) /
             (Real.exp b0 + ∑ b : Fin m, Real.exp (bComp b)) < εCrit))) := by
  refine ⟨?_, ?_, ?_⟩
  · -- 1. Population-std symmetric threshold equivalence
    intro M hM μ₀ mLam hden_lt
    have hM3 : (3 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
    have hM_pos : (0 : ℝ) < (M : ℝ) := by linarith
    have hM1_pos : (0 : ℝ) < (M : ℝ) - 1 := by linarith
    have hsM1_pos : 0 < Real.sqrt ((M : ℝ) - 1) := Real.sqrt_pos.mpr hM1_pos
    have hsM1_sq : Real.sqrt ((M : ℝ) - 1) * Real.sqrt ((M : ℝ) - 1) = (M : ℝ) - 1 :=
      Real.mul_self_sqrt (le_of_lt hM1_pos)
    have hden_pos : 0 < μ₀ - mLam / 2 := by linarith
    have hden2_pos : 0 < (M : ℝ) + 1 + 2 * Real.sqrt ((M : ℝ) - 1) := by positivity
    rw [div_lt_div_iff₀ hM_pos hden_pos, div_lt_iff₀ hden2_pos]
    -- Multiply the first inequality by `2 * √(M - 1) > 0`!
    have h2s_pos : 0 < 2 * Real.sqrt ((M : ℝ) - 1) := by positivity
    have hiff_scale :
        (((M : ℝ) - 1) * (μ₀ - mLam / 2) < (μ₀ - mLam) * (M : ℝ)) ↔
          (((M : ℝ) - 1) * (μ₀ - mLam / 2)) * (2 * Real.sqrt ((M : ℝ) - 1)) <
            ((μ₀ - mLam) * (M : ℝ)) * (2 * Real.sqrt ((M : ℝ) - 1)) :=
      (mul_lt_mul_iff_left₀ h2s_pos).symm
    rw [hiff_scale]
    have hlhs_simp :
        (((M : ℝ) - 1) * (μ₀ - mLam / 2)) * (2 * Real.sqrt ((M : ℝ) - 1)) =
          ((M : ℝ) - 1) * (2 * μ₀ * Real.sqrt ((M : ℝ) - 1) - (1 - μ₀)) := by
      dsimp [mLam]
      field_simp [ne_of_gt hsM1_pos]
    have hrhs_simp :
        ((μ₀ - mLam) * (M : ℝ)) * (2 * Real.sqrt ((M : ℝ) - 1)) =
          (M : ℝ) * (2 * μ₀ * Real.sqrt ((M : ℝ) - 1) - 2 * (1 - μ₀)) := by
      dsimp [mLam]
      field_simp [ne_of_gt hsM1_pos]
    rw [hlhs_simp, hrhs_simp]
    constructor <;> intro h <;> nlinarith
  · -- 2. Sample-std zero-bias threshold equivalence
    intro M G hM hG μ₀ μMax hμMax
    have hM2 : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    have hM_pos : (0 : ℝ) < (M : ℝ) := by linarith
    have hG_pos : (0 : ℝ) < (G : ℝ) := by linarith
    have hsG1_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr (by linarith)
    have hpow_split : (G - 1 : ℕ) = (G - 2) + 1 := by omega
    have hlhs_eq :
        (((M : ℝ) - 1) / (M : ℝ)) / ((1 / (M : ℝ)) ^ (G - 1)) =
          ((M : ℝ) - 1) * (M : ℝ) ^ (G - 2) := by
      rw [one_div_pow, hpow_split, pow_succ]
      field_simp [ne_of_gt hM_pos]
    rw [hlhs_eq]
    have hden_rhs_pos : 0 < (G : ℝ) * Real.sqrt ((G : ℝ) - 1) * μMax := by positivity
    rw [lt_div_iff₀ hden_rhs_pos, lt_div_iff₀ hμMax]
    constructor <;> intro h <;> linarith
  · -- 3. Shared prior bias `b_0` equivalence and logarithmic sufficient condition
    intro m εCrit b0 bComp hε0 hε1
    set S_exp : ℝ := ∑ b : Fin m, Real.exp (bComp b)
    have hS_nn : 0 ≤ S_exp := Finset.sum_nonneg fun b _ => le_of_lt (Real.exp_pos _)
    have hb0_pos : 0 < Real.exp b0 := Real.exp_pos b0
    have hZ_pos : 0 < Real.exp b0 + S_exp := by linarith
    have h1e_pos : 0 < 1 - εCrit := by linarith
    have hsum_shift :
        (∑ b : Fin m, Real.exp (bComp b - b0)) = S_exp / Real.exp b0 := by
      dsimp [S_exp]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun b _ => Real.exp_sub (bComp b) b0
    have hiff :
        S_exp / (Real.exp b0 + S_exp) < εCrit ↔
          (∑ b : Fin m, Real.exp (bComp b - b0)) < εCrit / (1 - εCrit) := by
      rw [hsum_shift, div_lt_iff₀ hZ_pos, div_lt_div_iff₀ hb0_pos h1e_pos]
      constructor <;> intro h <;> linarith
    refine ⟨hiff, ?_⟩
    intro hm1 bMax hbMax hlog_lt
    rw [hiff]
    have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm1)
    have harg_pos : 0 < ((m : ℝ) * (1 - εCrit)) / εCrit := by positivity
    have hexp_lt : ((m : ℝ) * (1 - εCrit)) / εCrit < Real.exp (b0 - bMax) := by
      rw [← Real.exp_log harg_pos]
      exact Real.exp_lt_exp.mpr hlog_lt
    have hm_exp_lt : (m : ℝ) * Real.exp (bMax - b0) < εCrit / (1 - εCrit) := by
      have hinv : Real.exp (bMax - b0) = 1 / Real.exp (b0 - bMax) := by
        rw [one_div, ← Real.exp_neg]; congr 1; ring
      rw [hinv]
      have h1 : ((m : ℝ) * (1 - εCrit)) / εCrit * (1 / Real.exp (b0 - bMax)) < 1 := by
        rw [mul_one_div, div_lt_one (Real.exp_pos _)]
        exact hexp_lt
      have h2 := mul_lt_mul_of_pos_left h1 (div_pos hε0 h1e_pos)
      have hlhs_cancel :
          (εCrit / (1 - εCrit)) * (((m : ℝ) * (1 - εCrit)) / εCrit * (1 / Real.exp (b0 - bMax))) =
            (m : ℝ) * (1 / Real.exp (b0 - bMax)) := by
        field_simp [ne_of_gt h1e_pos, ne_of_gt hε0, ne_of_gt (Real.exp_pos (b0 - bMax))]
      rw [hlhs_cancel, mul_one] at h2
      exact h2
    have hsum_le :
        (∑ b : Fin m, Real.exp (bComp b - b0)) ≤ (m : ℝ) * Real.exp (bMax - b0) := by
      calc
        (∑ b : Fin m, Real.exp (bComp b - b0))
            ≤ ∑ _b : Fin m, Real.exp (bMax - b0) :=
              Finset.sum_le_sum fun b _ => Real.exp_le_exp.mpr (by linarith [hbMax b])
        _ = (m : ℝ) * Real.exp (bMax - b0) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact lt_of_le_of_lt hsum_le hm_exp_lt

end GRPO.BoundaryBasins

end
