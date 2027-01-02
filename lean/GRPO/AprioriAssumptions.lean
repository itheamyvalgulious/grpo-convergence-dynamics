module

public import GRPO.Prelude
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Linear
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.Dual
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Matrix.Mul
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Topology.Order.Compact
public import Mathlib.Topology.Order.Monotone

/-!
# Pillar IV (Part 2): Comprehensive A Priori Reduction of Intermediate Assumptions, Infinite-Dimensional RKHS Sign Law, and `𝒰_col`-Free Continuous Binary Collapse

This module formalizes Pillar IV (second half) of `grpo-convergence-dynamics`
(`proof/29-infinite-sign-law-apriori-iff.md` Theorem 29.8 and
`proof/31-apriori-assumptions-infinite-basins-rkhs.md` Theorems 31.1–31.13):

1. **NPG Full-Space Ball-Free A Priori Gradient Correlation Master Theorem** (`proof/31` Theorem 31.1(b),
   eliminating Assumption A1):
   - Popoviciu / span variance upper bound `s^2 ≤ (1/4) R_span^2 ≤ R_span^2` (finite policy,
     empirical group sample, and general probability measure);
   - Linear-realizable NPG Fisher/gradient identities and unconditional infinite-context bounds
     `Q_pop^{F†} ≥ (κ_G / (R_span + δ)) ‖∇J‖_{F†}^2` and
     `Q_samp^{F†} ≥ (κ_G / (R_span + δ)) ‖∇J‖_{F†}^2` for all parameters `θ`, all infinite context
     spaces `(𝒬, μ)`, all `G ≥ 2`, and all `δ ≥ 0` (including `δ = 0`).
2. **A Priori Edge-Vector Cone Safety Law and Tight Necessary-and-Sufficient Threshold**
   (`proof/29` Theorem 29.8, `proof/31` Theorem 31.1(d)):
   - Double-sampling symmetrization identities for policy gradients and variances;
   - Acute cone (`cos² ϑ ≥ 1/2`, `ϑ ≤ π/4`) unconditional scale-free non-negativity `⟪u_q, u_{q'}⟫ ≥ 0`
     and infinite-context progress bound;
   - Wide cone (`ϑ ∈ (π/4, π/2)`) tight necessary-and-sufficient threshold `τ(κ) tan ϑ ≤ 1`:
     sufficiency over arbitrary infinite context spaces `(𝒬, μ)` and explicit two-point positive-scale
     cone counterexample achieving `Q < 0` whenever `τ(κ) tan ϑ > 1`.
3. **KL-Regularized Prior Compact Ball Radius, Compatible-Transfer PL Inequality, Lindeberg
   Harmonic-Series Divergence Lemmas, and Remaining Prior Audit Reductions (A2–A9)**
   (`proof/31` Lemma 31.2, Theorems 31.3, 31.4, 31.5, 31.6, 31.8, 31.10):
   - Softmax KL oscillation lower bound and KL-regularized compact sublevel ball radius `‖θ - θ₀‖ ≤ R_KL`;
   - Compatible-transfer Cauchy–Schwarz inequality and NPG gradient dominance
     `‖∇J‖_{F†}^2 ≥ 2 μ_gd^{NPG} (J⋆ - J)` (`μ_gd^{NPG} = π_min Δ_gap / 2`);
   - Lindeberg harmonic Cauchy–Schwarz lower bound
     `(∑_{i=0}^{n-1} 1/(i+1))^2 ≤ (∑_{i=0}^{n-1} ε_i)(∑_{i=0}^{n-1} 1/((i+1)^2 ε_i))`
     and harmonic divergence `∑_{i=0}^{n-1} ε_i → +∞` under `ε_i⁻¹ ≤ A + B i`;
   - Exact algebraic prior reductions for A3 (Theorem 31.8 SOS identity), A5 (zero-init bad-basin
     prior bias iff), A6/A8 (simplex blowup non-degeneracy iff prior reward isolation), and A9
     (two-point covariance lower bound).
4. **Infinite-Dimensional RKHS Kernel Bilinear Progress Identity, Cluster Phase-Transition Criteria,
   and `𝒰_col`-Free Continuous Binary Collapse Theorem** (`proof/31` Theorems 31.11–31.13):
   - RKHS coupled kernel quadratic-form non-negativity under equal scale `w_q ≡ w₀ > 0` and PSD
     context kernel, plus exact two-cluster phase-transition threshold and certified strict negativity
     `Q^{ℋ_k}(0) < 0` for both the Cosine/Sobolev Mercer kernel and the Gaussian RBF kernel;
   - Inverse-coupling coordinate velocity identity `ẇ_k = v_k(z) > 0` for `w = (κ_G G_Ψ)⁻¹ z`,
     and full-space `𝒰_col`-free global collapse `z_j(t) → +∞` from **arbitrary** initial conditions
     `z(0) ∈ ℝ^r` both when `(G_Ψ)_{jk} ≥ 0` (`(G_Ψ)_{jj} > 0`) and when `r = 2` with strict diagonal
     dominance `|(G_Ψ)_{0 1}| < min((G_Ψ)_{0 0}, (G_Ψ)_{1 1})`.
-/

@[expose] public section

namespace GRPO.AprioriAssumptions

open scoped BigOperators RealInnerProductSpace
open MeasureTheory

/-!
## 1. Popoviciu / Span Variance Upper Bound & NPG Full-Space Ball-Free A Priori Gradient Correlation
(`proof/31` Theorem 31.1(b) — Eliminating Assumption A1)
-/

section NPGMasterTheorem

/-- Mean minimizes quadratic MSE under any finite probability distribution `π`:
`∑_a π_a (r_a - c)^2 = Var_π(r) + (J(π) - c)^2 ≥ Var_π(r)`. -/
lemma policyVar_le_second_moment_sub {A : ℕ} {π : Fin A → ℝ} (hπ : IsProbVec π)
    (r : Fin A → ℝ) (c : ℝ) :
    policyVar π r ≤ ∑ a : Fin A, π a * (r a - c) ^ 2 := by
  have hident : (∑ a : Fin A, π a * (r a - c) ^ 2) =
      policyVar π r + (policyMean π r - c) ^ 2 := by
    unfold policyVar
    have hexp : ∀ a : Fin A,
        π a * (r a - c) ^ 2 =
          π a * (centeredReward π r a) ^ 2 +
            2 * (policyMean π r - c) * (π a * centeredReward π r a) +
            π a * (policyMean π r - c) ^ 2 := by
      intro a
      unfold centeredReward
      ring
    simp_rw [hexp]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      centeredReward_expectation_zero hπ.2 r, mul_zero, add_zero, ← Finset.sum_mul,
      hπ.2, one_mul]
  rw [hident]
  linarith [sq_nonneg (policyMean π r - c)]

/-- **Popoviciu / Span Upper Bound for Policy Variance**:
If `m ≤ r(a) ≤ M` for all `a` (so `R_span = M - m`), then
`Var_π(r) ≤ (1/4) (M - m)^2 ≤ (M - m)^2`. -/
theorem policyVar_le_quarter_span_sq {A : ℕ} {π : Fin A → ℝ} (hπ : IsProbVec π)
    (r : Fin A → ℝ) {m M : ℝ} (hr : ∀ a, m ≤ r a ∧ r a ≤ M) :
    policyVar π r ≤ (M - m) ^ 2 / 4 ∧ (M - m) ^ 2 / 4 ≤ (M - m) ^ 2 := by
  constructor
  · calc
      policyVar π r ≤ ∑ a : Fin A, π a * (r a - (m + M) / 2) ^ 2 :=
        policyVar_le_second_moment_sub hπ r ((m + M) / 2)
      _ ≤ ∑ a : Fin A, π a * ((M - m) ^ 2 / 4) := by
        refine Finset.sum_le_sum (fun a _ => mul_le_mul_of_nonneg_left ?_ (hπ.1 a))
        have ha := hr a
        nlinarith
      _ = (M - m) ^ 2 / 4 := by
        rw [← Finset.sum_mul, hπ.2, one_mul]
  · nlinarith [sq_nonneg (M - m)]

/-- Policy standard deviation is bounded by half the reward span and by `R_span = M - m`. -/
theorem policyStd_le_span {A : ℕ} {π : Fin A → ℝ} (hπ : IsProbVec π)
    (r : Fin A → ℝ) {m M : ℝ} (hmM : m ≤ M) (hr : ∀ a, m ≤ r a ∧ r a ≤ M) :
    policyStd π r ≤ (M - m) / 2 ∧ (M - m) / 2 ≤ M - m := by
  have hvar := (policyVar_le_quarter_span_sq hπ r hr).1
  constructor
  · unfold policyStd
    have h1 := Real.sqrt_le_sqrt hvar
    have h2 : Real.sqrt ((M - m) ^ 2 / 4) = (M - m) / 2 := by
      rw [show (M - m) ^ 2 / 4 = ((M - m) / 2) ^ 2 by ring,
        Real.sqrt_sq (by linarith)]
    rwa [h2] at h1
  · linarith

/-- Group empirical mean `R̄ = (1/G) ∑_{i=1}^G R_i`. -/
noncomputable def empMean {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, R i) / (G : ℝ)

/-- Group empirical variance `s^2 = (1/G) ∑_{i=1}^G (R_i - R̄)^2`. -/
noncomputable def empVar {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, (R i - empMean R) ^ 2) / (G : ℝ)

/-- Group empirical standard deviation `s = √(empVar R)`. -/
noncomputable def empStd {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  Real.sqrt (empVar R)

lemma empVar_nonneg {G : ℕ} (R : Fin G → ℝ) : 0 ≤ empVar R :=
  div_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (Nat.cast_nonneg G)

lemma empStd_nonneg {G : ℕ} (R : Fin G → ℝ) : 0 ≤ empStd R :=
  Real.sqrt_nonneg _

lemma sum_sub_empMean_zero {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ) :
    ∑ i : Fin G, (R i - empMean R) = 0 := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  unfold empMean
  rw [mul_div_cancel₀ _ (ne_of_gt hG_pos), sub_self]

lemma empVar_le_second_moment_sub {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ) (c : ℝ) :
    empVar R ≤ (∑ i : Fin G, (R i - c) ^ 2) / (G : ℝ) := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  unfold empVar
  refine div_le_div_of_nonneg_right ?_ (le_of_lt hG_pos)
  have hexp : ∀ i : Fin G,
      (R i - c) ^ 2 = (R i - empMean R) ^ 2 +
        2 * (empMean R - c) * (R i - empMean R) + (empMean R - c) ^ 2 := fun i => by ring
  simp_rw [hexp]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
    sum_sub_empMean_zero hG R, mul_zero, add_zero, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hnonneg : 0 ≤ (G : ℝ) * (empMean R - c) ^ 2 :=
    mul_nonneg (le_of_lt hG_pos) (sq_nonneg _)
  linarith

/-- **Popoviciu / Span Upper Bound for Group Empirical Variance & Sample Std**:
For `G ≥ 1` and `m ≤ R_i ≤ M` (`R_span = M - m`),
`s^2 ≤ (1/4) R_span^2 ≤ R_span^2` and `s ≤ (1/2) R_span ≤ R_span`. -/
theorem empVar_le_quarter_span_sq {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ)
    {m M : ℝ} (hR : ∀ i, m ≤ R i ∧ R i ≤ M) :
    empVar R ≤ (M - m) ^ 2 / 4 ∧ (M - m) ^ 2 / 4 ≤ (M - m) ^ 2 := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  constructor
  · calc
      empVar R ≤ (∑ i : Fin G, (R i - (m + M) / 2) ^ 2) / (G : ℝ) :=
        empVar_le_second_moment_sub hG R ((m + M) / 2)
      _ ≤ ((G : ℝ) * ((M - m) ^ 2 / 4)) / (G : ℝ) := by
        refine div_le_div_of_nonneg_right ?_ (le_of_lt hG_pos)
        calc
          ∑ i : Fin G, (R i - (m + M) / 2) ^ 2 ≤ ∑ _i : Fin G, ((M - m) ^ 2 / 4) := by
            refine Finset.sum_le_sum (fun i _ => ?_)
            have hi := hR i
            nlinarith
          _ = (G : ℝ) * ((M - m) ^ 2 / 4) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (M - m) ^ 2 / 4 := mul_div_cancel_left₀ _ (ne_of_gt hG_pos)
  · nlinarith [sq_nonneg (M - m)]

theorem empStd_le_span {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ)
    {m M : ℝ} (hmM : m ≤ M) (hR : ∀ i, m ≤ R i ∧ R i ≤ M) :
    empStd R ≤ (M - m) / 2 ∧ empStd R ≤ M - m := by
  have hvar := empVar_le_quarter_span_sq hG R hR
  have hhalf : empStd R ≤ (M - m) / 2 := by
    unfold empStd
    have h1 := Real.sqrt_le_sqrt hvar.1
    rw [show (M - m) ^ 2 / 4 = ((M - m) / 2) ^ 2 by ring,
      Real.sqrt_sq (by linarith)] at h1
    exact h1
  exact ⟨hhalf, by linarith⟩

/-- **Popoviciu / Span Upper Bound on an Arbitrary Probability Space `(Ω, ν)`**:
If `m ≤ r(ω) ≤ M` (`R_span = M - m`), then `∫ (r(ω) - ∫ r dν)^2 dν ≤ (M - m)^2 / 4 ≤ (M - m)^2`. -/
theorem measureVar_le_quarter_span_sq
    {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) [IsProbabilityMeasure ν]
    (r : Ω → ℝ) {m M : ℝ}
    (hr_int : Integrable r ν)
    (hr_sq_int : Integrable (fun ω => (r ω - ∫ x, r x ∂ν) ^ 2) ν)
    (hr_mid_int : Integrable (fun ω => (r ω - (m + M) / 2) ^ 2) ν)
    (hr_bounds : ∀ ω, m ≤ r ω ∧ r ω ≤ M) :
    (∫ ω, (r ω - ∫ x, r x ∂ν) ^ 2 ∂ν) ≤ (M - m) ^ 2 / 4 ∧
      (M - m) ^ 2 / 4 ≤ (M - m) ^ 2 := by
  let μ_r : ℝ := ∫ x, r x ∂ν
  let mid : ℝ := (m + M) / 2
  constructor
  · have hzero : ∫ ω, (r ω - μ_r) ∂ν = 0 := by
      have hsub : ∫ ω, (r ω - μ_r) ∂ν = (∫ ω, r ω ∂ν) - (∫ _ω, μ_r ∂ν) :=
        integral_sub hr_int (integrable_const μ_r)
      rw [hsub, integral_const, probReal_univ, one_smul]
      dsimp [μ_r]; ring
    have hlin_int : Integrable (fun ω => 2 * (μ_r - mid) * (r ω - μ_r)) ν :=
      (hr_int.sub (integrable_const μ_r)).const_mul (2 * (μ_r - mid))
    have hdecomp : (fun ω => (r ω - mid) ^ 2) =
        (fun ω => ((r ω - μ_r) ^ 2 + 2 * (μ_r - mid) * (r ω - μ_r)) + (μ_r - mid) ^ 2) := by
      ext ω; ring
    have hint_eq : ∫ ω, (r ω - mid) ^ 2 ∂ν =
        (∫ ω, (r ω - μ_r) ^ 2 ∂ν) + (μ_r - mid) ^ 2 := by
      have h1 : ∫ ω, (((r ω - μ_r) ^ 2 + 2 * (μ_r - mid) * (r ω - μ_r)) + (μ_r - mid) ^ 2) ∂ν =
          (∫ ω, ((r ω - μ_r) ^ 2 + 2 * (μ_r - mid) * (r ω - μ_r)) ∂ν) +
            ∫ _ω, (μ_r - mid) ^ 2 ∂ν :=
        integral_add (hr_sq_int.add hlin_int) (integrable_const _)
      have h2 : ∫ ω, ((r ω - μ_r) ^ 2 + 2 * (μ_r - mid) * (r ω - μ_r)) ∂ν =
          (∫ ω, (r ω - μ_r) ^ 2 ∂ν) + ∫ ω, 2 * (μ_r - mid) * (r ω - μ_r) ∂ν :=
        integral_add hr_sq_int hlin_int
      rw [hdecomp, h1, h2, integral_const_mul, hzero, mul_zero, add_zero,
        integral_const, probReal_univ, one_smul]
    have hmid_le : ∫ ω, (r ω - mid) ^ 2 ∂ν ≤ (M - m) ^ 2 / 4 := by
      calc
        ∫ ω, (r ω - mid) ^ 2 ∂ν ≤ ∫ _ω, ((M - m) ^ 2 / 4) ∂ν := by
          refine integral_mono hr_mid_int (integrable_const _) (fun ω => ?_)
          have hω := hr_bounds ω
          dsimp [mid]
          nlinarith
        _ = (M - m) ^ 2 / 4 := by rw [integral_const, probReal_univ, one_smul]
    dsimp [μ_r] at hint_eq
    nlinarith [sq_nonneg (μ_r - mid)]
  · nlinarith [sq_nonneg (M - m)]

/-- Under a linear-realizable reward `r_q(a) = ⟪ψ_star, φ_q(a)⟫ + c_q`, the centered reward equals
`⟪ψ_star, S_q(a)⟫` where `S_q(a) = φ_q(a) - ∑_{a'} π_q(a') φ_q(a')`. -/
lemma linear_centeredReward_eq_inner_score
    {A : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (ψ_star : E) (φ : Fin A → E) (c_q : ℝ) (a : Fin A) :
    centeredReward π (fun b => ⟪ψ_star, φ b⟫ + c_q) a =
      ⟪ψ_star, φ a - ∑ b : Fin A, π b • φ b⟫ := by
  unfold centeredReward policyMean
  rw [inner_sub_right, inner_sum]
  simp_rw [inner_smul_right]
  have hsum_c : (∑ b : Fin A, π b * (⟪ψ_star, φ b⟫ + c_q)) =
      (∑ b : Fin A, π b * ⟪ψ_star, φ b⟫) + c_q := by
    calc
      ∑ b : Fin A, π b * (⟪ψ_star, φ b⟫ + c_q)
        = (∑ b : Fin A, π b * ⟪ψ_star, φ b⟫) + (∑ b : Fin A, π b) * c_q := by
            simp_rw [mul_add]
            rw [Finset.sum_add_distrib, ← Finset.sum_mul]
      _ = (∑ b : Fin A, π b * ⟪ψ_star, φ b⟫) + c_q := by rw [hsum, one_mul]
  rw [hsum_c]
  ring

/-- Sample-path NPG inner product identity under linear-realizable reward (`proof/31` Thm 31.1(b)):
on any group sample `(a_1, ..., a_G)`, letting `R_i = ⟪ψ_star, φ(a_i)⟫ + c_q` and score
`S(a_i) = φ(a_i) - φ̄_π`, the inner product of `g_q^{(S)} = (w_q / G) ∑_i (R_i - R̄) S(a_i)`
with `ψ_star` equals `w_q * s_q^2` (`w_q * empVar R`), including when `s_q = 0` (`g_q^{(S)} = 0`). -/
theorem linear_sample_path_npg_inner_eq
    {G : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (hG : 1 ≤ G) (ψ_star mean_φ : E) (φ_samp : Fin G → E) (c_q w_q : ℝ) :
    let R : Fin G → ℝ := fun i => ⟪ψ_star, φ_samp i⟫ + c_q
    let g_samp : E :=
      if empStd R = 0 then 0
      else (w_q / (G : ℝ)) • ∑ i : Fin G, (R i - empMean R) • (φ_samp i - mean_φ)
    ⟪g_samp, ψ_star⟫ = w_q * empVar R := by
  intro R g_samp
  dsimp only [g_samp]
  split_ifs with hs0
  · rw [inner_zero_left]
    have hvar0 : empVar R = 0 := by
      have h := Real.sq_sqrt (empVar_nonneg R)
      unfold empStd at hs0
      rw [hs0, zero_pow two_ne_zero] at h
      exact h.symm
    rw [hvar0, mul_zero]
  · rw [inner_smul_left, RCLike.conj_to_real, sum_inner]
    have hterm : ∀ i : Fin G,
        ⟪(R i - empMean R) • (φ_samp i - mean_φ), ψ_star⟫ =
          (R i - empMean R) ^ 2 + (R i - empMean R) * (empMean R - c_q - ⟪mean_φ, ψ_star⟫) := by
      intro i
      rw [inner_smul_left, RCLike.conj_to_real, inner_sub_left, real_inner_comm ψ_star (φ_samp i)]
      have hRi : ⟪ψ_star, φ_samp i⟫ = R i - c_q := by dsimp [R]; ring
      rw [hRi]
      ring
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, sum_sub_empMean_zero hG R, zero_mul, add_zero]
    unfold empVar
    ring

/-- **Exact Finite-`G` Group Empirical Variance Expectation Identity**:
Over `G ≥ 1` i.i.d. draws `ω : Fin G → Fin A` from `π` (`IsProbVec π`),
`𝔼_{ω ~ π^{⊗ G}}[empVar (fun i => r (ω i))] = κ_G · Var_π(r) = (1 - 1/G) Var_π(r)`. -/
theorem expected_empVar_eq_kappaG_mul_policyVar
    {A G : ℕ} (hG : 1 ≤ G) {π : Fin A → ℝ} (hπ : IsProbVec π) (r : Fin A → ℝ) :
    (∑ ω : (Fin G → Fin A), (∏ i : Fin G, π (ω i)) * empVar (fun i => r (ω i))) =
      kappaG G * policyVar π r := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  let x : Fin A → ℝ := centeredReward π r
  have hx_mean : ∑ a : Fin A, π a * x a = 0 := centeredReward_expectation_zero hπ.2 r
  have hx_var : ∑ a : Fin A, π a * (x a) ^ 2 = policyVar π r := rfl
  have hemp_decomp : ∀ ω : (Fin G → Fin A),
      empVar (fun i => r (ω i)) =
        (1 / (G : ℝ)) * (∑ i : Fin G, (x (ω i)) ^ 2) -
          (1 / (G : ℝ) ^ 2) * ∑ i : Fin G, ∑ j : Fin G, x (ω i) * x (ω j) := by
    intro ω
    let X : Fin G → ℝ := fun i => x (ω i)
    let Xbar : ℝ := (∑ i : Fin G, X i) / (G : ℝ)
    have hshift : ∀ i : Fin G, r (ω i) - empMean (fun k => r (ω k)) = X i - Xbar := by
      intro i
      dsimp [X, Xbar, x]
      unfold centeredReward empMean
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, sub_div, mul_div_cancel_left₀ _ (ne_of_gt hG_pos)]
      ring
    unfold empVar
    simp_rw [hshift]
    have hsq_expand : (∑ i : Fin G, (X i - Xbar) ^ 2) =
        (∑ i : Fin G, (X i) ^ 2) - (G : ℝ) * Xbar ^ 2 := by
      have hexp : ∀ i : Fin G, (X i - Xbar) ^ 2 = (X i) ^ 2 - 2 * Xbar * X i + Xbar ^ 2 :=
        fun i => by ring
      simp_rw [hexp]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      dsimp [Xbar]
      field_simp [ne_of_gt hG_pos]
      ring
    have hdouble : Xbar ^ 2 = (1 / (G : ℝ) ^ 2) * ∑ i : Fin G, ∑ j : Fin G, X i * X j := by
      dsimp [Xbar]
      have : (∑ i : Fin G, X i) * (∑ j : Fin G, X j) =
          ∑ i : Fin G, ∑ j : Fin G, X i * X j := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun i _ => Finset.mul_sum _ _ _)
      rw [div_pow, sq (∑ i : Fin G, X i), this]
      ring
    rw [hsq_expand, hdouble]
    dsimp [X]
    field_simp [ne_of_gt hG_pos]
  simp_rw [hemp_decomp, mul_sub, Finset.sum_sub_distrib]
  have hsingle_slot : ∀ i₀ : Fin G,
      (∑ ω : (Fin G → Fin A), (∏ k : Fin G, π (ω k)) * (x (ω i₀)) ^ 2) = policyVar π r := by
    intro i₀
    let e : (Fin G → Fin A) ≃ Fin A × ({k : Fin G // k ≠ i₀} → Fin A) :=
      { toFun := fun ω => (ω i₀, fun k => ω k.1)
        invFun := fun ⟨a, y⟩ k => if h : k = i₀ then a else y ⟨k, h⟩
        left_inv := fun ω => by ext k; by_cases h : k = i₀ <;> simp [h]
        right_inv := fun ⟨a, y⟩ => by
          refine Prod.ext (by simp) ?_
          funext k
          simp [k.2] }
    rw [← Equiv.sum_comp e.symm, Fintype.sum_prod_type]
    have hinner : ∀ a : Fin A,
        (∑ y : ({k : Fin G // k ≠ i₀} → Fin A),
          (∏ k : Fin G, π (e.symm (a, y) k)) * (x (e.symm (a, y) i₀)) ^ 2) =
          π a * (x a) ^ 2 := by
      intro a
      have hterm : ∀ y : ({k : Fin G // k ≠ i₀} → Fin A),
          (∏ k : Fin G, π (e.symm (a, y) k)) * (x (e.symm (a, y) i₀)) ^ 2 =
            (π a * (x a) ^ 2) * ∏ k : {k : Fin G // k ≠ i₀}, π (y k) := by
        intro y
        have hi₀ : e.symm (a, y) i₀ = a := by simp [e]
        rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i₀), hi₀]
        let e_erase : {k : Fin G // k ∈ Finset.univ.erase i₀} ≃ {k : Fin G // k ≠ i₀} :=
          { toFun := fun k => ⟨k.1, (Finset.mem_erase.mp k.2).1⟩
            invFun := fun k => ⟨k.1, Finset.mem_erase.mpr ⟨k.2, Finset.mem_univ _⟩⟩
            left_inv := fun _ => rfl
            right_inv := fun _ => rfl }
        have hprod_eq : (∏ k ∈ Finset.univ.erase i₀, π (e.symm (a, y) k)) =
            ∏ k : {k : Fin G // k ≠ i₀}, π (y k) := by
          rw [← Finset.prod_coe_sort (Finset.univ.erase i₀), ← Equiv.prod_comp e_erase.symm]
          refine Finset.prod_congr rfl (fun k _ => ?_)
          simp [e, e_erase, k.2]
        rw [hprod_eq]
        ring
      simp_rw [hterm, ← Finset.mul_sum]
      have hrest : (∑ y : ({k : Fin G // k ≠ i₀} → Fin A),
          ∏ k : {k : Fin G // k ≠ i₀}, π (y k)) = 1 := by
        have h := (Fintype.prod_sum (fun (_ : {k : Fin G // k ≠ i₀}) (b : Fin A) => π b)).symm
        simpa [hπ.2] using h
      rw [hrest, mul_one]
    simp_rw [hinner]
    exact hx_var
  have hpair_slot : ∀ (i₀ j₀ : Fin G), i₀ ≠ j₀ →
      (∑ ω : (Fin G → Fin A), (∏ k : Fin G, π (ω k)) * (x (ω i₀) * x (ω j₀))) = 0 := by
    intro i₀ j₀ hij
    let e : (Fin G → Fin A) ≃ Fin A × ({k : Fin G // k ≠ i₀} → Fin A) :=
      { toFun := fun ω => (ω i₀, fun k => ω k.1)
        invFun := fun ⟨a, y⟩ k => if h : k = i₀ then a else y ⟨k, h⟩
        left_inv := fun ω => by ext k; by_cases h : k = i₀ <;> simp [h]
        right_inv := fun ⟨a, y⟩ => by
          refine Prod.ext (by simp) ?_
          funext k
          simp [k.2] }
    rw [← Equiv.sum_comp e.symm, Fintype.sum_prod_type, Finset.sum_comm]
    refine Finset.sum_eq_zero (fun y _ => ?_)
    have hterm : ∀ a : Fin A,
        (∏ k : Fin G, π (e.symm (a, y) k)) * (x (e.symm (a, y) i₀) * x (e.symm (a, y) j₀)) =
          (π a * x a) * ((∏ k : {k : Fin G // k ≠ i₀}, π (y k)) * x (y ⟨j₀, hij.symm⟩)) := by
      intro a
      have hi₀ : e.symm (a, y) i₀ = a := by simp [e]
      have hj₀ : e.symm (a, y) j₀ = y ⟨j₀, hij.symm⟩ := by simp [e, hij.symm]
      rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i₀), hi₀, hj₀]
      let e_erase : {k : Fin G // k ∈ Finset.univ.erase i₀} ≃ {k : Fin G // k ≠ i₀} :=
        { toFun := fun k => ⟨k.1, (Finset.mem_erase.mp k.2).1⟩
          invFun := fun k => ⟨k.1, Finset.mem_erase.mpr ⟨k.2, Finset.mem_univ _⟩⟩
          left_inv := fun _ => rfl
          right_inv := fun _ => rfl }
      have hprod_eq : (∏ k ∈ Finset.univ.erase i₀, π (e.symm (a, y) k)) =
          ∏ k : {k : Fin G // k ≠ i₀}, π (y k) := by
        rw [← Finset.prod_coe_sort (Finset.univ.erase i₀), ← Equiv.prod_comp e_erase.symm]
        refine Finset.prod_congr rfl (fun k _ => ?_)
        simp [e, e_erase, k.2]
      rw [hprod_eq]
      ring
    simp_rw [hterm, ← Finset.sum_mul, hx_mean, zero_mul]
  have hfirst : (∑ ω : (Fin G → Fin A),
      (∏ i : Fin G, π (ω i)) * ((1 / (G : ℝ)) * ∑ i : Fin G, (x (ω i)) ^ 2)) =
      policyVar π r := by
    have hrw : ∀ ω : (Fin G → Fin A),
        (∏ i : Fin G, π (ω i)) * ((1 / (G : ℝ)) * ∑ i : Fin G, (x (ω i)) ^ 2) =
          ∑ i : Fin G, (1 / (G : ℝ)) * ((∏ k : Fin G, π (ω k)) * (x (ω i)) ^ 2) := by
      intro ω
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    simp_rw [hrw]
    rw [Finset.sum_comm]
    simp_rw [← Finset.mul_sum, hsingle_slot]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hG_pos]
  have hsecond : (∑ ω : (Fin G → Fin A),
      (∏ i : Fin G, π (ω i)) * ((1 / (G : ℝ) ^ 2) * ∑ i : Fin G, ∑ j : Fin G, x (ω i) * x (ω j))) =
      (1 / (G : ℝ)) * policyVar π r := by
    have hrw : ∀ ω : (Fin G → Fin A),
        (∏ i : Fin G, π (ω i)) * ((1 / (G : ℝ) ^ 2) * ∑ i : Fin G, ∑ j : Fin G, x (ω i) * x (ω j)) =
          ∑ i : Fin G, (1 / (G : ℝ) ^ 2) * ∑ j : Fin G,
            (∏ k : Fin G, π (ω k)) * (x (ω i) * x (ω j)) := by
      intro ω
      simp_rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by ring))
    simp_rw [hrw]
    rw [Finset.sum_comm]
    have hsum_i : ∀ i : Fin G,
        (∑ ω : (Fin G → Fin A), (1 / (G : ℝ) ^ 2) * ∑ j : Fin G,
          (∏ k : Fin G, π (ω k)) * (x (ω i) * x (ω j))) =
          (1 / (G : ℝ) ^ 2) * policyVar π r := by
      intro i
      rw [← Finset.mul_sum, Finset.sum_comm]
      rw [Finset.sum_eq_single i (fun j _ hji => hpair_slot i j (Ne.symm hji))
        (fun hi => (hi (Finset.mem_univ i)).elim)]
      have hs := hsingle_slot i
      simp_rw [sq] at hs
      rw [hs]
    simp_rw [hsum_i]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hG_pos]
  rw [hfirst, hsecond]
  unfold kappaG
  ring

/-- Pointwise normalization-weight lower bound for both additive `(s + δ)⁻¹` and quadratic
`√(s^2 + δ^2)⁻¹` smoothing (with `0` at `s = 0`), valid for **all** `δ ≥ 0` including `δ = 0`:
if `0 ≤ s ≤ R_span`, then `w(s, δ) * s^2 ≥ s^2 / (R_span + δ)`. -/
lemma smooth_weight_mul_sq_ge {s R_span δ : ℝ}
    (hs0 : 0 ≤ s) (hsR : s ≤ R_span) (hδ : 0 ≤ δ) :
    (if s = 0 then 0 else 1 / (s + δ)) * s ^ 2 ≥ s ^ 2 / (R_span + δ) ∧
    (if s = 0 then 0 else 1 / Real.sqrt (s ^ 2 + δ ^ 2)) * s ^ 2 ≥ s ^ 2 / (R_span + δ) := by
  by_cases h0 : s = 0
  · subst h0
    simp
  · have hs_pos : 0 < s := lt_of_le_of_ne hs0 (Ne.symm h0)
    have hsδ_pos : 0 < s + δ := by linarith
    have hsδ_le : s + δ ≤ R_span + δ := by linarith
    simp only [h0, ↓reduceIte, one_div_mul_eq_div, ge_iff_le]
    constructor
    · exact div_le_div_of_nonneg_left (sq_nonneg s) hsδ_pos hsδ_le
    · have hsqrt_pos : 0 < Real.sqrt (s ^ 2 + δ ^ 2) :=
        Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg (sq_pos_of_pos hs_pos) (sq_nonneg δ))
      have hsqrt_le : Real.sqrt (s ^ 2 + δ ^ 2) ≤ R_span + δ := by
        calc
          Real.sqrt (s ^ 2 + δ ^ 2) ≤ Real.sqrt ((s + δ) ^ 2) :=
            Real.sqrt_le_sqrt (by nlinarith)
          _ = s + δ := Real.sqrt_sq (le_of_lt hsδ_pos)
          _ ≤ R_span + δ := hsδ_le
      exact div_le_div_of_nonneg_left (sq_nonneg s) hsqrt_pos hsqrt_le

/-- **Theorem 31.1(b) (NPG Full-Space Ball-Free A Priori Gradient Correlation Master Theorem)**:
Over any (possibly uncountable infinite) context measure space `(Q, μ)`, for all `G ≥ 2`,
all `δ ≥ 0` (including unsmoothed `δ = 0`), any bounded reward span `R_span ≥ 0`
where per-context rewards satisfy `m_q ≤ r_q(a) ≤ M_q` with `M_q - m_q ≤ R_span`, and
linear-realizable NPG Fisher norm `‖∇J‖_{F†}^2 = ∫ σ_q^2 dμ(q)`:
1. Population-std progress `Q_pop^{F†} = κ_G ∫ w_pop(q) σ_q^2 dμ(q)` satisfies
   `Q_pop^{F†} ≥ (κ_G / (R_span + δ)) ‖∇J‖_{F†}^2`;
2. Finite-`G` sample-std progress `Q_samp^{F†} = ∫ (∑_{ω ∈ A^G} π_q^{⊗ G}(ω) w_samp(q, ω) s_q(ω)^2) dμ(q)`
   simultaneously satisfies
   `Q_samp^{F†} ≥ (κ_G / (R_span + δ)) ‖∇J‖_{F†}^2`,
with zero parameter-ball radius assumption (`R_Θ = ∞`). -/
theorem npg_apriori_grad_corr_master
    {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    {A G : ℕ} (hG : 2 ≤ G) {R_span δ : ℝ} (hδ : 0 ≤ δ)
    (π : Q → Fin A → ℝ) (hπ : ∀ q, IsProbVec (π q))
    (r : Q → Fin A → ℝ) (m_bd M_bd : Q → ℝ)
    (hspan_le : ∀ q, m_bd q ≤ M_bd q ∧ M_bd q - m_bd q ≤ R_span)
    (hr_bd : ∀ q a, m_bd q ≤ r q a ∧ r q a ≤ M_bd q)
    (w_pop : Q → ℝ)
    (hw_pop : ∀ q, policyStd (π q) (r q) ≠ 0 → 1 / (policyStd (π q) (r q) + δ) ≤ w_pop q)
    (w_samp : Q → (Fin G → Fin A) → ℝ)
    (hw_samp : ∀ q ω, empStd (fun i => r q (ω i)) ≠ 0 →
      1 / (empStd (fun i => r q (ω i)) + δ) ≤ w_samp q ω)
    (hvar_int : Integrable (fun q => policyVar (π q) (r q)) μ)
    (hpop_int : Integrable (fun q => w_pop q * policyVar (π q) (r q)) μ)
    (hsamp_int : Integrable (fun q =>
      ∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) *
        (w_samp q ω * empVar (fun i => r q (ω i)))) μ) :
    (kappaG G / (R_span + δ)) * (∫ q, policyVar (π q) (r q) ∂μ) ≤
        kappaG G * (∫ q, w_pop q * policyVar (π q) (r q) ∂μ) ∧
      (kappaG G / (R_span + δ)) * (∫ q, policyVar (π q) (r q) ∂μ) ≤
        ∫ q, (∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) *
          (w_samp q ω * empVar (fun i => r q (ω i)))) ∂μ := by
  have hG1 : 1 ≤ G := le_trans (by norm_num) hG
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  constructor
  · have hpt_pop : ∀ q, policyVar (π q) (r q) / (R_span + δ) ≤
        w_pop q * policyVar (π q) (r q) := by
      intro q
      let σ_q := policyStd (π q) (r q)
      have hvar_eq : policyVar (π q) (r q) = σ_q ^ 2 :=
        (Real.sq_sqrt (policyVar_nonneg (hπ q).1 (r q))).symm
      rw [hvar_eq]
      by_cases hσ0 : σ_q = 0
      · simp [hσ0]
      · have hσ_nonneg : 0 ≤ σ_q := Real.sqrt_nonneg _
        have hσ_le : σ_q ≤ R_span := by
          have h1 := policyStd_le_span (hπ q) (r q) (hspan_le q).1 (hr_bd q)
          linarith [(hspan_le q).2]
        have h1 := (smooth_weight_mul_sq_ge hσ_nonneg hσ_le hδ).1
        simp only [hσ0, ↓reduceIte, ge_iff_le] at h1
        exact h1.trans (mul_le_mul_of_nonneg_right (hw_pop q hσ0) (sq_nonneg σ_q))
    have hint := integral_mono (hvar_int.div_const (R_span + δ)) hpop_int hpt_pop
    rw [integral_div] at hint
    have hmul := mul_le_mul_of_nonneg_left hint (le_of_lt hκ_pos)
    calc
      (kappaG G / (R_span + δ)) * (∫ q, policyVar (π q) (r q) ∂μ)
        = kappaG G * ((∫ q, policyVar (π q) (r q) ∂μ) / (R_span + δ)) := by ring
      _ ≤ kappaG G * (∫ q, w_pop q * policyVar (π q) (r q) ∂μ) := hmul
  · have hpt_samp : ∀ q, (kappaG G / (R_span + δ)) * policyVar (π q) (r q) ≤
        ∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) *
          (w_samp q ω * empVar (fun i => r q (ω i))) := by
      intro q
      have hpath : ∀ ω : (Fin G → Fin A),
          empVar (fun i => r q (ω i)) / (R_span + δ) ≤
            w_samp q ω * empVar (fun i => r q (ω i)) := by
        intro ω
        let s_ω := empStd (fun i => r q (ω i))
        have hs_eq : empVar (fun i => r q (ω i)) = s_ω ^ 2 :=
          (Real.sq_sqrt (empVar_nonneg _)).symm
        rw [hs_eq]
        by_cases hs0 : s_ω = 0
        · simp [hs0]
        · have hs_nonneg : 0 ≤ s_ω := empStd_nonneg _
          have hs_le : s_ω ≤ R_span := by
            have h1 := (empStd_le_span hG1 (fun i => r q (ω i)) (hspan_le q).1
              (fun i => hr_bd q (ω i))).2
            linarith [(hspan_le q).2]
          have h1 := (smooth_weight_mul_sq_ge hs_nonneg hs_le hδ).1
          simp only [hs0, ↓reduceIte, ge_iff_le] at h1
          exact h1.trans (mul_le_mul_of_nonneg_right (hw_samp q ω hs0) (sq_nonneg s_ω))
      calc
        (kappaG G / (R_span + δ)) * policyVar (π q) (r q)
          = (1 / (R_span + δ)) * (kappaG G * policyVar (π q) (r q)) := by ring
        _ = (1 / (R_span + δ)) *
              ∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) * empVar (fun i => r q (ω i)) := by
              rw [expected_empVar_eq_kappaG_mul_policyVar hG1 (hπ q) (r q)]
        _ = ∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) *
              (empVar (fun i => r q (ω i)) / (R_span + δ)) := by
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun ω _ => by ring)
        _ ≤ ∑ ω : (Fin G → Fin A), (∏ i : Fin G, π q (ω i)) *
              (w_samp q ω * empVar (fun i => r q (ω i))) := by
              refine Finset.sum_le_sum (fun ω _ => ?_)
              have hprob_nonneg : 0 ≤ ∏ i : Fin G, π q (ω i) :=
                Finset.prod_nonneg (fun i _ => (hπ q).1 (ω i))
              exact mul_le_mul_of_nonneg_left (hpath ω) hprob_nonneg
    have hint := integral_mono (hvar_int.const_mul (kappaG G / (R_span + δ))) hsamp_int hpt_samp
    rwa [integral_const_mul] at hint

end NPGMasterTheorem

/-!
## 2. A Priori Edge-Vector Cone Safety Law and Tight Necessary-and-Sufficient Threshold
(`proof/29` Theorem 29.8, `proof/31` Theorem 31.1(d) — Eliminating Assumption A1(iii))
-/

section EdgeConeSafetyLaw

/-- **Double-Sampling Symmetrization Identity for Policy Gradient**
(`proof/29` Theorem 29.8(a), `proof/31` Theorem 31.1(d)):
For any probability vector `π` (`∑_a π_a = 1`), reward `r`, and feature map `φ : Fin A → E`,
`∑_a (π_a (r_a - r̄)) • φ_a = (1/2) • ∑_a ∑_{a'} (π_a π_{a'} (r_a - r_{a'})) • (φ_a - φ_{a'})`. -/
theorem double_sampling_grad_symmetrization
    {A : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    {π : Fin A → ℝ} (hsum : ∑ a, π a = 1) (r : Fin A → ℝ) (φ : Fin A → E) :
    (∑ a : Fin A, (π a * centeredReward π r a) • φ a) =
      (1 / 2 : ℝ) • ∑ a : Fin A, ∑ a' : Fin A,
        (π a * π a' * (r a - r a')) • (φ a - φ a') := by
  have hexpand : ∀ a a' : Fin A,
      (π a * π a' * (r a - r a')) • (φ a - φ a') =
        (π a * π a' * r a) • φ a - (π a * π a' * r a') • φ a -
          (π a * π a' * r a) • φ a' + (π a * π a' * r a') • φ a' := by
    intro a a'
    rw [smul_sub]
    have h1 : (π a * π a' * (r a - r a')) • φ a =
        (π a * π a' * r a) • φ a - (π a * π a' * r a') • φ a := by
      rw [← sub_smul]; congr 1; ring
    have h2 : (π a * π a' * (r a - r a')) • φ a' =
        (π a * π a' * r a) • φ a' - (π a * π a' * r a') • φ a' := by
      rw [← sub_smul]; congr 1; ring
    rw [h1, h2]
    abel
  simp_rw [hexpand]
  have h1 : (∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * r a) • φ a) =
      ∑ a : Fin A, (π a * r a) • φ a := by
    refine Finset.sum_congr rfl (fun a _ => ?_)
    have : (∑ a' : Fin A, (π a * π a' * r a) • φ a) =
        (∑ a' : Fin A, π a') • ((π a * r a) • φ a) := by
      rw [Finset.sum_smul]
      refine Finset.sum_congr rfl (fun a' _ => by rw [smul_smul]; congr 1; ring)
    rw [this, hsum, one_smul]
  have h2 : (∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * r a') • φ a) =
      ∑ a : Fin A, (π a * policyMean π r) • φ a := by
    refine Finset.sum_congr rfl (fun a _ => ?_)
    rw [← Finset.sum_smul]
    congr 1
    unfold policyMean
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun a' _ => by ring)
  have h3 : (∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * r a) • φ a') =
      ∑ a' : Fin A, (π a' * policyMean π r) • φ a' := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun a' _ => ?_)
    rw [← Finset.sum_smul]
    congr 1
    unfold policyMean
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun a _ => by ring)
  have h4 : (∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * r a') • φ a') =
      ∑ a' : Fin A, (π a' * r a') • φ a' := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun a' _ => ?_)
    have : (∑ a : Fin A, (π a * π a' * r a') • φ a') =
        (∑ a : Fin A, π a) • ((π a' * r a') • φ a') := by
      rw [Finset.sum_smul]
      refine Finset.sum_congr rfl (fun a _ => by rw [smul_smul]; congr 1; ring)
    rw [this, hsum, one_smul]
  simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  rw [h1, h2, h3, h4]
  have hcomb : (∑ a : Fin A, (π a * r a) • φ a - ∑ a : Fin A, (π a * policyMean π r) • φ a -
      ∑ a : Fin A, (π a * policyMean π r) • φ a + ∑ a : Fin A, (π a * r a) • φ a) =
      (2 : ℝ) • ∑ a : Fin A, (π a * centeredReward π r a) • φ a := by
    rw [two_smul]
    have hsub : (∑ a : Fin A, (π a * centeredReward π r a) • φ a) =
        (∑ a : Fin A, (π a * r a) • φ a) - ∑ a : Fin A, (π a * policyMean π r) • φ a := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun a _ => ?_)
      rw [← sub_smul]
      unfold centeredReward
      congr 1
      ring
    rw [hsub]
    abel
  rw [hcomb, smul_smul]
  norm_num

/-- **Double-Sampling Symmetrization Identity for Policy Variance** (`proof/29` Theorem 29.8(a)):
`Var_π(r) = (1/2) ∑_a ∑_{a'} π_a π_{a'} (r_a - r_{a'})^2`. -/
theorem double_sampling_var_symmetrization
    {A : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1) (r : Fin A → ℝ) :
    policyVar π r =
      (1 / 2 : ℝ) * ∑ a : Fin A, ∑ a' : Fin A, π a * π a' * (r a - r a') ^ 2 := by
  have h := double_sampling_grad_symmetrization (E := ℝ) hsum r r
  simp only [smul_eq_mul] at h
  have hlhs : (∑ a : Fin A, π a * centeredReward π r a * r a) = policyVar π r := by
    unfold policyVar
    have hzero : (∑ a : Fin A, π a * centeredReward π r a * policyMean π r) = 0 := by
      rw [← Finset.sum_mul, centeredReward_expectation_zero hsum r, zero_mul]
    rw [← sub_zero (∑ a : Fin A, π a * centeredReward π r a * r a), ← hzero,
      ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    unfold centeredReward
    ring
  rw [← hlhs, h]
  congr 1
  refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun a' _ => by ring))

/-- Double-sampling cone invariance (`proof/29` Theorem 29.8(a), `proof/31` Theorem 31.1(d)):
if every oriented prior edge vector `ζ(a, a') = (r_a - r_{a'}) • (φ_a - φ_{a'})` lies in the cone
`⟪e, ζ(a, a')⟫ ≥ c_cone * ‖ζ(a, a')‖` (`c_cone ≥ 0`), then for **every** policy `π` (`IsProbVec π`),
the policy gradient `g = ∑_a (π_a (r_a - r̄)) • φ_a` lies in the same cone `⟪e, g⟫ ≥ c_cone * ‖g‖`. -/
theorem policyGrad_mem_prior_edge_cone
    {A : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {π : Fin A → ℝ} (hπ : IsProbVec π) (r : Fin A → ℝ) (φ : Fin A → E)
    (e : E) {c_cone : ℝ} (hc_nonneg : 0 ≤ c_cone)
    (hedge : ∀ a a' : Fin A,
      c_cone * ‖(r a - r a') • (φ a - φ a')‖ ≤ ⟪e, (r a - r a') • (φ a - φ a')⟫) :
    c_cone * ‖∑ a : Fin A, (π a * centeredReward π r a) • φ a‖ ≤
      ⟪e, ∑ a : Fin A, (π a * centeredReward π r a) • φ a⟫ := by
  rw [double_sampling_grad_symmetrization hπ.2 r φ, norm_smul, Real.norm_eq_abs,
    abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), inner_smul_right]
  have htri : ‖∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * (r a - r a')) • (φ a - φ a')‖ ≤
      ∑ a : Fin A, ∑ a' : Fin A, (π a * π a') * ‖(r a - r a') • (φ a - φ a')‖ := by
    calc
      ‖∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * (r a - r a')) • (φ a - φ a')‖
        ≤ ∑ a : Fin A, ‖∑ a' : Fin A, (π a * π a' * (r a - r a')) • (φ a - φ a')‖ :=
            norm_sum_le _ _
      _ ≤ ∑ a : Fin A, ∑ a' : Fin A, ‖(π a * π a' * (r a - r a')) • (φ a - φ a')‖ :=
            Finset.sum_le_sum (fun a _ => norm_sum_le _ _)
      _ = ∑ a : Fin A, ∑ a' : Fin A, (π a * π a') * ‖(r a - r a') • (φ a - φ a')‖ := by
            refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun a' _ => ?_))
            have hrew : (π a * π a' * (r a - r a')) • (φ a - φ a') =
                (π a * π a') • ((r a - r a') • (φ a - φ a')) := by
              rw [smul_smul]
            rw [hrew, norm_smul, Real.norm_eq_abs,
              abs_of_nonneg (mul_nonneg (hπ.1 a) (hπ.1 a'))]
  have hinner_eq : ⟪e, ∑ a : Fin A, ∑ a' : Fin A, (π a * π a' * (r a - r a')) • (φ a - φ a')⟫ =
      ∑ a : Fin A, ∑ a' : Fin A, (π a * π a') * ⟪e, (r a - r a') • (φ a - φ a')⟫ := by
    rw [inner_sum]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    rw [inner_sum]
    refine Finset.sum_congr rfl (fun a' _ => ?_)
    have hrew : (π a * π a' * (r a - r a')) • (φ a - φ a') =
        (π a * π a') • ((r a - r a') • (φ a - φ a')) := by
      rw [smul_smul]
    rw [hrew, inner_smul_right]
  rw [hinner_eq]
  have hsum_cone : c_cone *
      (∑ a : Fin A, ∑ a' : Fin A, (π a * π a') * ‖(r a - r a') • (φ a - φ a')‖) ≤
      ∑ a : Fin A, ∑ a' : Fin A, (π a * π a') * ⟪e, (r a - r a') • (φ a - φ a')⟫ := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun a _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun a' _ => ?_)
    have hprob : 0 ≤ π a * π a' := mul_nonneg (hπ.1 a) (hπ.1 a')
    calc
      c_cone * ((π a * π a') * ‖(r a - r a') • (φ a - φ a')‖)
        = (π a * π a') * (c_cone * ‖(r a - r a') • (φ a - φ a')‖) := by ring
      _ ≤ (π a * π a') * ⟪e, (r a - r a') • (φ a - φ a')⟫ :=
          mul_le_mul_of_nonneg_left (hedge a a') hprob
  have hstep := mul_le_mul_of_nonneg_left htri hc_nonneg
  linarith

/-- Orthogonal decomposition inside a cone `⟪e, u⟫ ≥ (cos ϑ) ‖u‖` (`‖e‖ = 1`):
the transverse component `u_perp = u - ⟪e, u⟫ • e` satisfies `⟪e, u_perp⟫ = 0` and
`‖u_perp‖ ≤ sin ϑ · ‖u‖`, `‖u_perp‖ ≤ tan ϑ · ⟪e, u⟫`. -/
lemma cone_orth_decomp_norm_le
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {e u : E} (he : ‖e‖ = 1) {ϑ : ℝ}
    (hcos_pos : 0 < Real.cos ϑ) (hsin_nonneg : 0 ≤ Real.sin ϑ)
    (hu : Real.cos ϑ * ‖u‖ ≤ ⟪e, u⟫) :
    ⟪e, u - ⟪e, u⟫ • e⟫ = 0 ∧
      ‖u - ⟪e, u⟫ • e‖ ≤ Real.sin ϑ * ‖u‖ ∧
      ‖u - ⟪e, u⟫ • e‖ ≤ Real.tan ϑ * ⟪e, u⟫ := by
  have he_self : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he, one_pow]
  have horth : ⟪e, u - ⟪e, u⟫ • e⟫ = 0 := by
    rw [inner_sub_right, inner_smul_right, he_self, mul_one, sub_self]
  have hnorm_sq : ‖u - ⟪e, u⟫ • e‖ ^ 2 = ‖u‖ ^ 2 - ⟪e, u⟫ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
      RCLike.conj_to_real, he_self, real_inner_comm u e, real_inner_self_eq_norm_sq]
    ring
  have hcos_sq : (Real.cos ϑ * ‖u‖) ^ 2 ≤ ⟪e, u⟫ ^ 2 :=
    pow_le_pow_left₀ (by positivity) hu 2
  have hperp_sq_sin : ‖u - ⟪e, u⟫ • e‖ ^ 2 ≤ (Real.sin ϑ * ‖u‖) ^ 2 := by
    rw [hnorm_sq]
    have htrig := Real.sin_sq_add_cos_sq ϑ
    nlinarith
  have hperp_sin : ‖u - ⟪e, u⟫ • e‖ ≤ Real.sin ϑ * ‖u‖ := by
    have h := Real.sqrt_le_sqrt hperp_sq_sin
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by positivity)] at h
  have hperp_tan : ‖u - ⟪e, u⟫ • e‖ ≤ Real.tan ϑ * ⟪e, u⟫ := by
    rw [Real.tan_eq_sin_div_cos]
    calc
      ‖u - ⟪e, u⟫ • e‖ ≤ Real.sin ϑ * ‖u‖ := hperp_sin
      _ = (Real.sin ϑ / Real.cos ϑ) * (Real.cos ϑ * ‖u‖) := by
          field_simp [ne_of_gt hcos_pos]
      _ ≤ (Real.sin ϑ / Real.cos ϑ) * ⟪e, u⟫ :=
          mul_le_mul_of_nonneg_left hu (by positivity)
  exact ⟨horth, hperp_sin, hperp_tan⟩

/-- **Theorem 29.8(c)(i) & Theorem 31.1(d)(i) (Acute Cone `cos² ϑ ≥ 1/2`, i.e., `ϑ ≤ π/4`)**:
If `‖e‖ = 1`, `cos ϑ ≥ 0`, `cos² ϑ ≥ 1/2`, and `u₁, u₂` satisfy `⟪e, u_i⟫ ≥ (cos ϑ) ‖u_i‖`,
then `⟪u₁, u₂⟫ ≥ (2 cos² ϑ - 1) ‖u₁‖ ‖u₂‖ ≥ 0` unconditionally (scale-free across the entire space!). -/
theorem cone_acute_pairwise_inner_nonneg
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {e u₁ u₂ : E} (he : ‖e‖ = 1) {ϑ : ℝ}
    (hcos0 : 0 ≤ Real.cos ϑ) (hsin0 : 0 ≤ Real.sin ϑ) (hcos_sq : 1 / 2 ≤ (Real.cos ϑ) ^ 2)
    (hu₁ : Real.cos ϑ * ‖u₁‖ ≤ ⟪e, u₁⟫) (hu₂ : Real.cos ϑ * ‖u₂‖ ≤ ⟪e, u₂⟫) :
    (2 * (Real.cos ϑ) ^ 2 - 1) * (‖u₁‖ * ‖u₂‖) ≤ ⟪u₁, u₂⟫ ∧ 0 ≤ ⟪u₁, u₂⟫ := by
  have hcos_pos : 0 < Real.cos ϑ := by nlinarith
  have hd₁ := cone_orth_decomp_norm_le he hcos_pos hsin0 hu₁
  have hd₂ := cone_orth_decomp_norm_le he hcos_pos hsin0 hu₂
  let p₁ := u₁ - ⟪e, u₁⟫ • e
  let p₂ := u₂ - ⟪e, u₂⟫ • e
  have he_self : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he, one_pow]
  have hu₁_eq : u₁ = ⟪e, u₁⟫ • e + p₁ := by simp [p₁]
  have hu₂_eq : u₂ = ⟪e, u₂⟫ • e + p₂ := by simp [p₂]
  have hp₁_e : ⟪p₁, e⟫ = 0 := by rw [real_inner_comm, hd₁.1]
  have hp₂_e : ⟪e, p₂⟫ = 0 := hd₂.1
  have hinner_decomp : ⟪u₁, u₂⟫ = ⟪e, u₁⟫ * ⟪e, u₂⟫ + ⟪p₁, p₂⟫ := by
    conv_lhs => rw [hu₁_eq, hu₂_eq]
    rw [inner_add_left, inner_add_right, inner_add_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
      RCLike.conj_to_real, he_self, hp₂_e, hp₁_e]
    ring
  have hp_cs : -(Real.sin ϑ * ‖u₁‖ * (Real.sin ϑ * ‖u₂‖)) ≤ ⟪p₁, p₂⟫ := by
    have h1 : |⟪p₁, p₂⟫| ≤ ‖p₁‖ * ‖p₂‖ := abs_real_inner_le_norm p₁ p₂
    have h2 : ‖p₁‖ * ‖p₂‖ ≤ (Real.sin ϑ * ‖u₁‖) * (Real.sin ϑ * ‖u₂‖) :=
      mul_le_mul hd₁.2.1 hd₂.2.1 (norm_nonneg _) (by positivity)
    linarith [(abs_le.mp (h1.trans h2)).1]
  have hmain : (Real.cos ϑ * ‖u₁‖) * (Real.cos ϑ * ‖u₂‖) ≤ ⟪e, u₁⟫ * ⟪e, u₂⟫ :=
    mul_le_mul hu₁ hu₂ (by positivity) (le_trans (by positivity) hu₁)
  have htrig_diff : (Real.cos ϑ * ‖u₁‖) * (Real.cos ϑ * ‖u₂‖) -
      (Real.sin ϑ * ‖u₁‖) * (Real.sin ϑ * ‖u₂‖) =
      (2 * (Real.cos ϑ) ^ 2 - 1) * (‖u₁‖ * ‖u₂‖) := by
    calc
      (Real.cos ϑ * ‖u₁‖) * (Real.cos ϑ * ‖u₂‖) -
          (Real.sin ϑ * ‖u₁‖) * (Real.sin ϑ * ‖u₂‖)
        = (2 * (Real.cos ϑ) ^ 2 - (Real.sin ϑ ^ 2 + Real.cos ϑ ^ 2)) * (‖u₁‖ * ‖u₂‖) := by ring
      _ = (2 * (Real.cos ϑ) ^ 2 - 1) * (‖u₁‖ * ‖u₂‖) := by rw [Real.sin_sq_add_cos_sq]
  have hlb : (2 * (Real.cos ϑ) ^ 2 - 1) * (‖u₁‖ * ‖u₂‖) ≤ ⟪u₁, u₂⟫ := by
    rw [hinner_decomp]
    linarith
  refine ⟨hlb, le_trans ?_ hlb⟩
  exact mul_nonneg (by linarith) (mul_nonneg (norm_nonneg _) (norm_nonneg _))

/-- Exact hyperbolic SOS identity underlying the tight wide-cone threshold (`proof/29` Eq. (512)):
`((u - 1)/(u + 1))^2 (u^2 (1 - s) + (1 + s)) - s (u^2 (1 - s) - (1 + s))`
`= (u^2 + 1)((u + 1) s - (u - 1))^2 / (u + 1)^2`. -/
lemma tau_hyperbolic_sos_identity (u s : ℝ) (hu : u + 1 ≠ 0) :
    ((u - 1) / (u + 1)) ^ 2 * (u ^ 2 * (1 - s) + (1 + s)) -
        s * (u ^ 2 * (1 - s) - (1 + s)) =
      (u ^ 2 + 1) * ((u + 1) * s - (u - 1)) ^ 2 / (u + 1) ^ 2 := by
  field_simp [hu]
  ring

/-- Pure real-algebraic Lagrange multiplier existence for the wide-cone threshold:
whenever `0 < r ≤ T`, `1 < r * T`, `σ_min > 0`, `κ ≥ 1`, and `tauScale κ * T ≤ 1`, there exists
`lam ≥ 0` such that for all `c ≥ 0`, `|y| ≤ T * c`, and `σ ∈ [σ_min, κ * σ_min]`,
`0 ≤ σ * (c + r * y) - lam * (y - r * c)`. -/
private lemma cone_pointwise_lagrange_multiplier
    {r T σ_min κ : ℝ}
    (hr_pos : 0 < r) (hr_le_T : r ≤ T) (hrT_gt : 1 < r * T)
    (hσ_min : 0 < σ_min) (hκ : 1 ≤ κ) (htau_tan : tauScale κ * T ≤ 1) :
    ∃ lam : ℝ, 0 ≤ lam ∧
      ∀ (σ c y : ℝ), 0 ≤ c → |y| ≤ T * c → σ_min ≤ σ → σ ≤ κ * σ_min →
        0 ≤ σ * (c + r * y) - lam * (y - r * c) := by
  have hT_gt1 : 1 < T := by nlinarith
  have hT_pos : 0 < T := lt_trans zero_lt_one hT_gt1
  have hT_nonneg : 0 ≤ T := le_of_lt hT_pos
  have hT2_pos : 0 < T ^ 2 - 1 := by nlinarith
  by_cases hr_eq_T : r = T
  · refine ⟨κ * σ_min * (T ^ 2 - 1) / (2 * T), by positivity, fun σ c y hc hy hσ1 hσ2 => ?_⟩
    rw [hr_eq_T]
    have hy_bd := abs_le.mp hy
    by_cases hc0 : c = 0
    · have hy0 : y = 0 := by
        rw [hc0, mul_zero] at hy
        exact abs_nonpos_iff.mp hy
      simp [hc0, hy0]
    · have hc_pos : 0 < c := lt_of_le_of_ne hc (Ne.symm hc0)
      let lam0 := κ * σ_min * (T ^ 2 - 1) / (2 * T)
      let L_pos := σ * (c + T * (T * c)) - lam0 * (T * c - T * c)
      let L_neg := σ * (c + T * (-(T * c))) - lam0 * (-(T * c) - T * c)
      have hL_pos : 0 ≤ L_pos := by
        dsimp [L_pos]
        have : c + T * (T * c) = (1 + T ^ 2) * c := by ring
        rw [sub_self, mul_zero, sub_zero, this]
        have hσ0 : 0 ≤ σ := le_trans (le_of_lt hσ_min) hσ1
        positivity
      have hL_neg : 0 ≤ L_neg := by
        dsimp [L_neg, lam0]
        have hsimp : σ * (c + T * -(T * c)) -
            (κ * σ_min * (T ^ 2 - 1) / (2 * T)) * (-(T * c) - T * c) =
            (κ * σ_min - σ) * (T ^ 2 - 1) * c := by
          field_simp [ne_of_gt hT_pos]
          ring
        rw [hsimp]
        have h1 : 0 ≤ κ * σ_min - σ := by linarith
        positivity
      have haff : σ * (c + T * y) - lam0 * (y - T * c) =
          ((T * c - y) / (2 * T * c)) * L_neg + ((T * c + y) / (2 * T * c)) * L_pos := by
        dsimp [L_neg, L_pos]
        have hden : 2 * T * c ≠ 0 := by positivity
        field_simp [hden]
        ring
      change 0 ≤ σ * (c + T * y) - lam0 * (y - T * c)
      rw [haff]
      have hw1 : 0 ≤ (T * c - y) / (2 * T * c) :=
        div_nonneg (by linarith [hy_bd.2]) (by positivity)
      have hw2 : 0 ≤ (T * c + y) / (2 * T * c) :=
        div_nonneg (by linarith [hy_bd.1]) (by positivity)
      exact add_nonneg (mul_nonneg hw1 hL_neg) (mul_nonneg hw2 hL_pos)
  · have hr_lt_T : r < T := lt_of_le_of_ne hr_le_T hr_eq_T
    have hTmr_pos : 0 < T - r := sub_pos.mpr hr_lt_T
    let lam0 : ℝ := σ_min * (1 + r * T) / (T - r)
    have hL_neg_coef : 0 ≤ (1 + r * T) * (T + r) / (T - r) - κ * (r * T - 1) := by
      let s : ℝ := r / T
      have hs_pos : 0 < s := div_pos hr_pos hT_pos
      have hs_lt1 : s < 1 := (div_lt_one hT_pos).mpr hr_lt_T
      have h1ms_pos : 0 < 1 - s := sub_pos.mpr hs_lt1
      have hr_eq : r = s * T := by dsimp [s]; exact (div_mul_cancel₀ r (ne_of_gt hT_pos)).symm
      have hfrac : (1 + r * T) * (T + r) / (T - r) - κ * (r * T - 1) =
          ((κ * (1 - s) + (1 + s)) - s * (κ * (1 - s) - (1 + s)) * T ^ 2) / (1 - s) := by
        rw [hr_eq]
        have hTmr_eq : T - s * T = (1 - s) * T := by ring
        rw [hTmr_eq]
        field_simp [ne_of_gt hT_pos, ne_of_gt h1ms_pos]
        ring
      rw [hfrac]
      refine div_nonneg ?_ (le_of_lt h1ms_pos)
      let u_sq := Real.sqrt κ
      have hu1 : 1 ≤ u_sq := Real.one_le_sqrt.mpr hκ
      have hu_pos : 0 < u_sq + 1 := by linarith
      have hu_sq_eq : u_sq ^ 2 = κ := Real.sq_sqrt (le_trans zero_le_one hκ)
      have hsos := tau_hyperbolic_sos_identity u_sq s (ne_of_gt hu_pos)
      have hsos_nonneg : 0 ≤ (u_sq ^ 2 + 1) * ((u_sq + 1) * s - (u_sq - 1)) ^ 2 / (u_sq + 1) ^ 2 :=
        by positivity
      rw [hu_sq_eq] at hsos hsos_nonneg
      have htau_eq : (u_sq - 1) / (u_sq + 1) = tauScale κ := rfl
      rw [htau_eq] at hsos
      have hprod_le : s * (κ * (1 - s) - (1 + s)) ≤
          (tauScale κ) ^ 2 * (κ * (1 - s) + (1 + s)) := by linarith
      have htauT_sq : (tauScale κ * T) ^ 2 ≤ 1 := by
        have h0 : 0 ≤ tauScale κ * T := mul_nonneg (tauScale_nonneg hκ) hT_nonneg
        have h1 : (tauScale κ * T) * (tauScale κ * T) ≤ 1 * 1 :=
          mul_le_mul htau_tan htau_tan h0 zero_le_one
        simpa [sq] using h1
      have hdenom_pos : 0 < κ * (1 - s) + (1 + s) := by
        have : 0 < κ * (1 - s) := mul_pos (lt_of_lt_of_le zero_lt_one hκ) h1ms_pos
        linarith
      have hmul_T : (s * (κ * (1 - s) - (1 + s))) * T ^ 2 ≤
          ((tauScale κ) ^ 2 * (κ * (1 - s) + (1 + s))) * T ^ 2 :=
        mul_le_mul_of_nonneg_right hprod_le (sq_nonneg T)
      have hstep_a : 0 ≤ (1 - (tauScale κ * T) ^ 2) * (κ * (1 - s) + (1 + s)) :=
        mul_nonneg (sub_nonneg.mpr htauT_sq) (le_of_lt hdenom_pos)
      have hstep_b : (1 - (tauScale κ * T) ^ 2) * (κ * (1 - s) + (1 + s)) =
          (κ * (1 - s) + (1 + s)) - ((tauScale κ) ^ 2 * (κ * (1 - s) + (1 + s))) * T ^ 2 := by ring
      rw [hstep_b] at hstep_a
      linarith
    refine ⟨lam0, by positivity, fun σ c y hc hy hσ1 hσ2 => ?_⟩
    have hy_bd := abs_le.mp hy
    by_cases hc0 : c = 0
    · have hy0 : y = 0 := by
        rw [hc0, mul_zero] at hy
        exact abs_nonpos_iff.mp hy
      simp [hc0, hy0]
    · have hc_pos : 0 < c := lt_of_le_of_ne hc (Ne.symm hc0)
      let L_pos := σ * (c + r * (T * c)) - lam0 * (T * c - r * c)
      let L_neg := σ * (c + r * (-(T * c))) - lam0 * (-(T * c) - r * c)
      have hL_pos : 0 ≤ L_pos := by
        dsimp [L_pos, lam0]
        have hsimp : σ * (c + r * (T * c)) -
            (σ_min * (1 + r * T) / (T - r)) * (T * c - r * c) =
            (σ - σ_min) * (1 + r * T) * c := by
          field_simp [ne_of_gt hTmr_pos]
        rw [hsimp]
        have : 0 ≤ σ - σ_min := sub_nonneg.mpr hσ1
        positivity
      have hL_neg : 0 ≤ L_neg := by
        dsimp [L_neg, lam0]
        have hrew : σ * (c + r * -(T * c)) -
            (σ_min * (1 + r * T) / (T - r)) * (-(T * c) - r * c) =
            ((σ_min * (1 + r * T) * (T + r) / (T - r)) - σ * (r * T - 1)) * c := by
          field_simp [ne_of_gt hTmr_pos]
          ring
        rw [hrew]
        refine mul_nonneg ?_ hc
        have hσ_mul : σ * (r * T - 1) ≤ (κ * σ_min) * (r * T - 1) :=
          mul_le_mul_of_nonneg_right hσ2 (by linarith)
        have hlb0 : 0 ≤ σ_min * ((1 + r * T) * (T + r) / (T - r) - κ * (r * T - 1)) :=
          mul_nonneg (le_of_lt hσ_min) hL_neg_coef
        have hdist : σ_min * ((1 + r * T) * (T + r) / (T - r) - κ * (r * T - 1)) =
            σ_min * (1 + r * T) * (T + r) / (T - r) - (κ * σ_min) * (r * T - 1) := by ring
        rw [hdist] at hlb0
        linarith
      have haff : σ * (c + r * y) - lam0 * (y - r * c) =
          ((T * c - y) / (2 * T * c)) * L_neg + ((T * c + y) / (2 * T * c)) * L_pos := by
        dsimp [L_neg, L_pos]
        have hden : 2 * T * c ≠ 0 := by positivity
        field_simp [hden]
        ring
      rw [haff]
      have hw1 : 0 ≤ (T * c - y) / (2 * T * c) :=
        div_nonneg (by linarith [hy_bd.2]) (by positivity)
      have hw2 : 0 ≤ (T * c + y) / (2 * T * c) :=
        div_nonneg (by linarith [hy_bd.1]) (by positivity)
      exact add_nonneg (mul_nonneg hw1 hL_neg) (mul_nonneg hw2 hL_pos)

/-- **Theorem 29.8(c)(i)–(ii) & Theorem 31.1(d) (Infinite-Context Cone Safety Sufficiency)**:
Over any context measure space `(Q, μ)` and any real Hilbert space `E`, suppose `‖e‖ = 1`,
`ϑ ∈ [0, π/2)` (`cos ϑ > 0`, `sin ϑ ≥ 0`), `u : Q → E` satisfies `⟪e, u(q)⟫ ≥ (cos ϑ) ‖u(q)‖`,
and `σ : Q → ℝ` satisfies `σ_min ≤ σ(q) ≤ κ σ_min` (`σ_min > 0`, `κ ≥ 1`, `G ≥ 2`).
If `tauScale κ * tan ϑ ≤ 1` (which holds automatically for all `κ ≥ 1` when `ϑ ≤ π/4` since
`tauScale κ < 1` and `tan ϑ ≤ 1`, and gives the tight threshold for `ϑ ∈ (π/4, π/2)`), then
`Q = κ_G ⟪∫ σ(q) • u(q) dμ(q), ∫ u(q') dμ(q')⟫ ≥ 0`. -/
theorem cone_infinite_context_safety_of_tauScale_mul_tan_le_one
    {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {G : ℕ} (hG : 2 ≤ G) {e : E} (he : ‖e‖ = 1) {ϑ σ_min κ : ℝ}
    (hcos_pos : 0 < Real.cos ϑ) (hsin_nonneg : 0 ≤ Real.sin ϑ)
    (hσ_min : 0 < σ_min) (hκ : 1 ≤ κ)
    (htau_tan : tauScale κ * Real.tan ϑ ≤ 1)
    (u : Q → E) (σ : Q → ℝ)
    (hu_cone : ∀ q, Real.cos ϑ * ‖u q‖ ≤ ⟪e, u q⟫)
    (hσ_bd : ∀ q, σ_min ≤ σ q ∧ σ q ≤ κ * σ_min)
    (hu_int : Integrable u μ)
    (hσu_int : Integrable (fun q => σ q • u q) μ) :
    0 ≤ kappaG G * ⟪∫ q, σ q • u q ∂μ, ∫ q', u q' ∂μ⟫ := by
  refine mul_nonneg (le_of_lt (kappaG_pos hG)) ?_
  let T : ℝ := Real.tan ϑ
  have hT_nonneg : 0 ≤ T := by
    dsimp [T]; rw [Real.tan_eq_sin_div_cos]; positivity
  let c_fn : Q → ℝ := fun q => ⟪e, u q⟫
  let u_perp : Q → E := fun q => u q - (c_fn q) • e
  have hc_nonneg : ∀ q, 0 ≤ c_fn q := fun q =>
    le_trans (mul_nonneg (le_of_lt hcos_pos) (norm_nonneg _)) (hu_cone q)
  have hdecomp_q : ∀ q, ⟪e, u_perp q⟫ = 0 ∧ ‖u_perp q‖ ≤ T * c_fn q := fun q => by
    have hd := cone_orth_decomp_norm_le he hcos_pos hsin_nonneg (hu_cone q)
    exact ⟨hd.1, hd.2.2⟩
  let u_bar : E := ∫ q, u q ∂μ
  let g_bar : E := ∫ q, σ q • u q ∂μ
  let c_bar : ℝ := ⟪e, u_bar⟫
  let u_bar_perp : E := u_bar - c_bar • e
  have he_self : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he, one_pow]
  have hc_int : Integrable c_fn μ := (innerSL ℝ e).integrable_comp hu_int
  have hc_bar_eq : c_bar = ∫ q, c_fn q ∂μ :=
    ((innerSL ℝ e).integral_comp_comm hu_int).symm
  have hc_bar_nonneg : 0 ≤ c_bar := by
    rw [hc_bar_eq]
    exact integral_nonneg hc_nonneg
  have hu_perp_int : Integrable u_perp μ :=
    hu_int.sub (hc_int.smul_const e)
  have hu_bar_perp_eq : u_bar_perp = ∫ q, u_perp q ∂μ := by
    dsimp [u_bar_perp, u_bar, u_perp]
    rw [integral_sub hu_int (hc_int.smul_const e), integral_smul_const, hc_bar_eq]
  have hR_le : ‖u_bar_perp‖ ≤ T * c_bar := by
    rw [hu_bar_perp_eq, hc_bar_eq, ← integral_const_mul]
    calc
      ‖∫ q, u_perp q ∂μ‖ ≤ ∫ q, ‖u_perp q‖ ∂μ := norm_integral_le_integral_norm _
      _ ≤ ∫ q, T * c_fn q ∂μ :=
          integral_mono hu_perp_int.norm (hc_int.const_mul T) (fun q => (hdecomp_q q).2)
  by_cases hc0 : c_bar = 0
  · have hubar0 : u_bar = 0 := by
      have hperp0 : u_bar_perp = 0 := by
        rw [hc0, mul_zero] at hR_le
        exact norm_le_zero_iff.mp hR_le
      dsimp [u_bar_perp] at hperp0
      rw [hc0, zero_smul, sub_zero] at hperp0
      exact hperp0
    change 0 ≤ ⟪g_bar, u_bar⟫
    rw [hubar0, inner_zero_right]
  · have hc_pos : 0 < c_bar := lt_of_le_of_ne hc_bar_nonneg (Ne.symm hc0)
    by_cases hR0 : ‖u_bar_perp‖ = 0
    · have hubar_e : u_bar = c_bar • e := by
        have h0 : u_bar_perp = 0 := norm_eq_zero.mp hR0
        dsimp [u_bar_perp] at h0
        exact sub_eq_zero.mp h0
      change 0 ≤ ⟪g_bar, u_bar⟫
      rw [hubar_e, inner_smul_right, real_inner_comm]
      refine mul_nonneg (le_of_lt hc_pos) ?_
      dsimp [g_bar]
      have hcomm := ((innerSL ℝ e).integral_comp_comm hσu_int).symm
      change 0 ≤ (innerSL ℝ e) (∫ q, σ q • u q ∂μ)
      rw [hcomm]
      refine integral_nonneg (fun q => ?_)
      change 0 ≤ ⟪e, σ q • u q⟫
      rw [inner_smul_right]
      exact mul_nonneg (le_trans (le_of_lt hσ_min) (hσ_bd q).1) (hc_nonneg q)
    · have hR_pos : 0 < ‖u_bar_perp‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hR0)
      let r : ℝ := ‖u_bar_perp‖ / c_bar
      have hr_pos : 0 < r := div_pos hR_pos hc_pos
      have hr_le_T : r ≤ T := (div_le_iff₀ hc_pos).mpr hR_le
      let e_hat : E := (1 / ‖u_bar_perp‖) • u_bar_perp
      have he_hat_norm : ‖e_hat‖ = 1 := by
        simp [e_hat, norm_smul, ne_of_gt hR_pos]
      have he_hat_orth : ⟪e, e_hat⟫ = 0 := by
        dsimp [e_hat, u_bar_perp]
        rw [inner_smul_right, inner_sub_right, inner_smul_right, he_self, mul_one]
        change (1 / ‖u_bar_perp‖) * (c_bar - c_bar) = 0
        ring
      have hubar_rep : u_bar = c_bar • (e + r • e_hat) := by
        have hcancel : c_bar * r * (1 / ‖u_bar_perp‖) = 1 := by
          dsimp [r]
          field_simp [ne_of_gt hc_pos, ne_of_gt hR_pos]
        dsimp only [e_hat]
        rw [smul_add, smul_smul, smul_smul, hcancel, one_smul]
        dsimp [u_bar_perp]
        abel
      let y_fn : Q → ℝ := fun q => ⟪e_hat, u_perp q⟫
      have hy_int : Integrable y_fn μ := (innerSL ℝ e_hat).integrable_comp hu_perp_int
      have hy_abs : ∀ q, |y_fn q| ≤ T * c_fn q := by
        intro q
        calc
          |y_fn q| ≤ ‖e_hat‖ * ‖u_perp q‖ := abs_real_inner_le_norm _ _
          _ = ‖u_perp q‖ := by rw [he_hat_norm, one_mul]
          _ ≤ T * c_fn q := (hdecomp_q q).2
      have hy_int_eq : ∫ q, (y_fn q - r * c_fn q) ∂μ = 0 := by
        rw [integral_sub hy_int (hc_int.const_mul r), integral_const_mul, ← hc_bar_eq]
        have hy_bar : ∫ q, y_fn q ∂μ = ‖u_bar_perp‖ := by
          dsimp [y_fn]
          have hcomm := (innerSL ℝ e_hat).integral_comp_comm hu_perp_int
          change ∫ q, (innerSL ℝ e_hat) (u_perp q) ∂μ = ‖u_bar_perp‖
          rw [hcomm, ← hu_bar_perp_eq]
          change ⟪e_hat, u_bar_perp⟫ = ‖u_bar_perp‖
          dsimp [e_hat]
          rw [inner_smul_left, RCLike.conj_to_real, real_inner_self_eq_norm_sq]
          field_simp [ne_of_gt hR_pos]
        rw [hy_bar]
        dsimp [r]
        rw [div_mul_cancel₀ _ (ne_of_gt hc_pos), sub_self]
      have he_hat_orth' : ⟪e_hat, e⟫ = 0 := by rw [real_inner_comm, he_hat_orth]
      have hpt_inner : ∀ q, ⟪e + r • e_hat, σ q • u q⟫ =
          σ q * (c_fn q + r * y_fn q) := by
        intro q
        rw [inner_smul_right]
        congr 1
        have huq_eq : u q = (c_fn q) • e + u_perp q := by simp [u_perp]
        have h1 : ⟪e, u q⟫ = c_fn q := rfl
        have h2 : ⟪e_hat, u q⟫ = y_fn q := by
          rw [huq_eq, inner_add_right, inner_smul_right, he_hat_orth', mul_zero, zero_add]
        rw [inner_add_left, inner_smul_left, RCLike.conj_to_real, h1, h2]
      have hg_inner : ⟪g_bar, u_bar⟫ =
          c_bar * ∫ q, σ q * (c_fn q + r * y_fn q) ∂μ := by
        rw [hubar_rep, inner_smul_right, real_inner_comm]
        congr 1
        dsimp [g_bar]
        have hcomm := ((innerSL ℝ (e + r • e_hat)).integral_comp_comm hσu_int).symm
        change (innerSL ℝ (e + r • e_hat)) (∫ q, σ q • u q ∂μ) = _
        rw [hcomm]
        refine integral_congr_ae (Filter.Eventually.of_forall (fun q => hpt_inner q))
      have hσc_int : Integrable (fun q => σ q * (c_fn q + r * y_fn q)) μ := by
        have hcongr : (fun q => σ q * (c_fn q + r * y_fn q)) =
            (fun q => (innerSL ℝ (e + r • e_hat)) (σ q • u q)) := by
          ext q
          exact (hpt_inner q).symm
        rw [hcongr]
        exact (innerSL ℝ (e + r • e_hat)).integrable_comp hσu_int
      change 0 ≤ ⟪g_bar, u_bar⟫
      rw [hg_inner]
      refine mul_nonneg (le_of_lt hc_pos) ?_
      by_cases hrT_le : r * T ≤ 1
      · refine integral_nonneg (fun q => ?_)
        have hσ_nonneg : 0 ≤ σ q := le_trans (le_of_lt hσ_min) (hσ_bd q).1
        have hy_lb : -(T * c_fn q) ≤ y_fn q := (abs_le.mp (hy_abs q)).1
        have hsum_nonneg : 0 ≤ c_fn q + r * y_fn q := by
          have : -(r * T * c_fn q) ≤ r * y_fn q := by
            have := mul_le_mul_of_nonneg_left hy_lb (le_of_lt hr_pos)
            linarith
          have hc_q := hc_nonneg q
          nlinarith
        exact mul_nonneg hσ_nonneg hsum_nonneg
      · have hrT_gt : 1 < r * T := lt_of_not_ge hrT_le
        obtain ⟨lam, _hlam0, hlam_all⟩ :=
          cone_pointwise_lagrange_multiplier hr_pos hr_le_T hrT_gt hσ_min hκ htau_tan
        have hlam_pt : ∀ q,
            0 ≤ σ q * (c_fn q + r * y_fn q) - lam * (y_fn q - r * c_fn q) := fun q =>
          hlam_all (σ q) (c_fn q) (y_fn q) (hc_nonneg q) (hy_abs q) (hσ_bd q).1 (hσ_bd q).2
        have hzero_term : ∫ q, lam * (y_fn q - r * c_fn q) ∂μ = 0 := by
          rw [integral_const_mul, hy_int_eq, mul_zero]
        have hint_ge : (∫ q, lam * (y_fn q - r * c_fn q) ∂μ) ≤
            ∫ q, σ q * (c_fn q + r * y_fn q) ∂μ :=
          integral_mono ((hy_int.sub (hc_int.const_mul r)).const_mul lam) hσc_int
            (fun q => sub_nonneg.mp (hlam_pt q))
        rw [hzero_term] at hint_ge
        exact hint_ge

/-- **Theorem 29.8(c)(ii) & Theorem 31.1(d)(ii) (Explicit Two-Point Counterexample & Tightness)**:
Whenever `ϑ ∈ (π/4, π/2)` (`cos ϑ > 0`, `sin ϑ ≥ 0`) and `1 < tauScale κ * tan ϑ` (`κ ≥ 1`, `G ≥ 2`,
`σ_min > 0`), for **any** orthonormal pair `(e, e_perp)` (`‖e‖ = 1`, `‖e_perp‖ = 1`, `⟪e, e_perp⟫ = 0`),
there exist explicit unit vectors `u_+, u_-` in the cone `⟪e, u_±⟫ ≥ (cos ϑ) ‖u_±‖`, strictly
positive probability weights `μ_+, μ_- > 0` (`μ_+ + μ_- = 1`), and positive scales
`σ_+, σ_- ∈ [σ_min, κ σ_min]` such that
`Q = κ_G ⟪μ_+ σ_+ • u_+ + μ_- σ_- • u_-, μ_+ • u_+ + μ_- • u_-⟫ < 0`. -/
theorem cone_wide_two_point_counterexample_of_one_lt_tauScale_mul_tan
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {G : ℕ} (hG : 2 ≤ G) {e e_perp : E}
    (he : ‖e‖ = 1) (he_perp : ‖e_perp‖ = 1) (horth : ⟪e, e_perp⟫ = 0)
    {ϑ σ_min κ : ℝ} (hcos_pos : 0 < Real.cos ϑ) (_hsin_nonneg : 0 ≤ Real.sin ϑ)
    (hσ_min : 0 < σ_min) (hκ : 1 ≤ κ)
    (hviol : 1 < tauScale κ * Real.tan ϑ) :
    ∃ (u_pos u_neg : E) (μ_pos μ_neg σ_pos σ_neg : ℝ),
      0 < μ_pos ∧ 0 < μ_neg ∧ μ_pos + μ_neg = 1 ∧
      σ_min ≤ σ_pos ∧ σ_pos ≤ κ * σ_min ∧
      σ_min ≤ σ_neg ∧ σ_neg ≤ κ * σ_min ∧
      Real.cos ϑ * ‖u_pos‖ ≤ ⟪e, u_pos⟫ ∧
      Real.cos ϑ * ‖u_neg‖ ≤ ⟪e, u_neg⟫ ∧
      kappaG G * ⟪(μ_pos * σ_pos) • u_pos + (μ_neg * σ_neg) • u_neg,
        μ_pos • u_pos + μ_neg • u_neg⟫ < 0 := by
  let u_sq : ℝ := Real.sqrt κ
  have hu1 : 1 ≤ u_sq := Real.one_le_sqrt.mpr hκ
  have hu_pos : 0 < u_sq := lt_of_lt_of_le zero_lt_one hu1
  have hu_den : 0 < u_sq + 1 := by linarith
  have hu_sq_eq : u_sq ^ 2 = κ := Real.sq_sqrt (le_trans zero_le_one hκ)
  let u_pos : E := (Real.cos ϑ) • e + (Real.sin ϑ) • e_perp
  let u_neg : E := (Real.cos ϑ) • e - (Real.sin ϑ) • e_perp
  let μ_pos : ℝ := u_sq / (u_sq + 1)
  let μ_neg : ℝ := 1 / (u_sq + 1)
  let σ_pos : ℝ := σ_min
  let σ_neg : ℝ := κ * σ_min
  have he_self : ⟪e, e⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he, one_pow]
  have hp_self : ⟪e_perp, e_perp⟫ = 1 := by rw [real_inner_self_eq_norm_sq, he_perp, one_pow]
  have horth' : ⟪e_perp, e⟫ = 0 := by rw [real_inner_comm, horth]
  have htrig := Real.sin_sq_add_cos_sq ϑ
  have hu_pos_norm : ‖u_pos‖ = 1 := by
    have hsq : ‖u_pos‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq]
      dsimp [u_pos]
      simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
        RCLike.conj_to_real, he_self, hp_self, horth, horth']
      nlinarith
    have := Real.sqrt_sq (norm_nonneg u_pos)
    rw [hsq, Real.sqrt_one] at this
    exact this.symm
  have hu_neg_norm : ‖u_neg‖ = 1 := by
    have hsq : ‖u_neg‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq]
      dsimp [u_neg]
      simp only [inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
        RCLike.conj_to_real, he_self, hp_self, horth, horth']
      nlinarith
    have := Real.sqrt_sq (norm_nonneg u_neg)
    rw [hsq, Real.sqrt_one] at this
    exact this.symm
  refine ⟨u_pos, u_neg, μ_pos, μ_neg, σ_pos, σ_neg,
    by positivity, by positivity, ?_,
    le_rfl, by nlinarith, by nlinarith, le_rfl, ?_, ?_, ?_⟩
  · dsimp [μ_pos, μ_neg]
    field_simp [ne_of_gt hu_den]
  · rw [hu_pos_norm, mul_one]
    dsimp [u_pos]
    rw [inner_add_right, inner_smul_right, inner_smul_right, he_self, horth]
    linarith
  · rw [hu_neg_norm, mul_one]
    dsimp [u_neg]
    rw [inner_sub_right, inner_smul_right, inner_smul_right, he_self, horth]
    linarith
  · have hQ_eq : ⟪(μ_pos * σ_pos) • u_pos + (μ_neg * σ_neg) • u_neg,
        μ_pos • u_pos + μ_neg • u_neg⟫ =
        σ_min * u_sq * (Real.cos ϑ) ^ 2 * (1 - (tauScale κ * Real.tan ϑ) ^ 2) := by
      have hvec1 : (μ_pos * σ_pos) • u_pos + (μ_neg * σ_neg) • u_neg =
          ((μ_pos * σ_pos + μ_neg * σ_neg) * Real.cos ϑ) • e +
            ((μ_pos * σ_pos - μ_neg * σ_neg) * Real.sin ϑ) • e_perp := by
        dsimp [u_pos, u_neg]
        rw [smul_add, smul_sub, smul_smul, smul_smul, smul_smul, smul_smul,
          add_mul, sub_mul, add_smul, sub_smul]
        abel
      have hvec2 : μ_pos • u_pos + μ_neg • u_neg =
          ((μ_pos + μ_neg) * Real.cos ϑ) • e + ((μ_pos - μ_neg) * Real.sin ϑ) • e_perp := by
        dsimp [u_pos, u_neg]
        rw [smul_add, smul_sub, smul_smul, smul_smul, smul_smul, smul_smul,
          add_mul, sub_mul, add_smul, sub_smul]
        abel
      rw [hvec1, hvec2]
      simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
        RCLike.conj_to_real, he_self, hp_self, horth, horth']
      dsimp [μ_pos, μ_neg, σ_pos, σ_neg]
      unfold tauScale
      change _ = σ_min * u_sq * Real.cos ϑ ^ 2 *
        (1 - ((u_sq - 1) / (u_sq + 1) * Real.tan ϑ) ^ 2)
      rw [← hu_sq_eq, Real.tan_eq_sin_div_cos]
      field_simp [ne_of_gt hu_den, ne_of_gt hcos_pos]
      ring
    rw [hQ_eq]
    have hκG : 0 < kappaG G := kappaG_pos hG
    have hcoef : 0 < kappaG G * (σ_min * u_sq * (Real.cos ϑ) ^ 2) := by positivity
    have hneg : 1 - (tauScale κ * Real.tan ϑ) ^ 2 < 0 := by nlinarith
    calc
      kappaG G * (σ_min * u_sq * Real.cos ϑ ^ 2 * (1 - (tauScale κ * Real.tan ϑ) ^ 2))
        = (kappaG G * (σ_min * u_sq * Real.cos ϑ ^ 2)) *
            (1 - (tauScale κ * Real.tan ϑ) ^ 2) := by ring
      _ < 0 := mul_neg_of_pos_of_neg hcoef hneg

/-- **Tight Necessary-and-Sufficient Cone-Scale Safety Equivalence**
(`proof/29` Theorem 29.8(c)(ii), `proof/31` Theorem 31.1(d)(ii)):
In any real Hilbert space containing an orthonormal pair `(e, e_perp)` (`dim E ≥ 2`),
for `ϑ ∈ (π/4, π/2)`, `κ ≥ 1`, `σ_min > 0`, and `G ≥ 2`, two-point (and arbitrary measure-space)
instances in the `(ϑ, κ)` cone-scale class satisfy `Q ≥ 0` **if and only if**
`tauScale κ * tan ϑ ≤ 1`. -/
theorem cone_wide_two_point_safety_iff
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {G : ℕ} (hG : 2 ≤ G) {e e_perp : E}
    (he : ‖e‖ = 1) (he_perp : ‖e_perp‖ = 1) (horth : ⟪e, e_perp⟫ = 0)
    {ϑ σ_min κ : ℝ} (hcos_pos : 0 < Real.cos ϑ) (hsin_nonneg : 0 ≤ Real.sin ϑ)
    (hσ_min : 0 < σ_min) (hκ : 1 ≤ κ) :
    (∀ (u_pos u_neg : E) (μ_pos μ_neg σ_pos σ_neg : ℝ),
      0 < μ_pos → 0 < μ_neg → μ_pos + μ_neg = 1 →
      σ_min ≤ σ_pos → σ_pos ≤ κ * σ_min →
      σ_min ≤ σ_neg → σ_neg ≤ κ * σ_min →
      Real.cos ϑ * ‖u_pos‖ ≤ ⟪e, u_pos⟫ →
      Real.cos ϑ * ‖u_neg‖ ≤ ⟪e, u_neg⟫ →
      0 ≤ kappaG G * ⟪(μ_pos * σ_pos) • u_pos + (μ_neg * σ_neg) • u_neg,
        μ_pos • u_pos + μ_neg • u_neg⟫) ↔
      tauScale κ * Real.tan ϑ ≤ 1 := by
  constructor
  · intro hall
    by_contra hnot
    have hgt : 1 < tauScale κ * Real.tan ϑ := lt_of_not_ge hnot
    obtain ⟨u_pos, u_neg, μ_pos, μ_neg, σ_pos, σ_neg,
      hμp, hμn, hμsum, hσp1, hσp2, hσn1, hσn2, hup, hun, hlt⟩ :=
      cone_wide_two_point_counterexample_of_one_lt_tauScale_mul_tan hG he he_perp horth
        hcos_pos hsin_nonneg hσ_min hκ hgt
    have hge := hall u_pos u_neg μ_pos μ_neg σ_pos σ_neg
      hμp hμn hμsum hσp1 hσp2 hσn1 hσn2 hup hun
    linarith
  · intro hle u_pos u_neg μ_pos μ_neg σ_pos σ_neg
      hμp hμn _hμsum hσp1 hσp2 hσn1 hσn2 hup hun
    let u_fn : Bool → E := fun b => if b then (μ_pos • u_pos) else (μ_neg • u_neg)
    let σ_fn : Bool → ℝ := fun b => if b then σ_pos else σ_neg
    let μ_count : Measure Bool := Measure.count
    have hu_cone : ∀ b : Bool, Real.cos ϑ * ‖u_fn b‖ ≤ ⟪e, u_fn b⟫ := by
      intro b
      cases b
      · dsimp [u_fn]
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hμn, inner_smul_right]
        nlinarith
      · dsimp [u_fn]
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hμp, inner_smul_right]
        nlinarith
    have hσ_bd : ∀ b : Bool, σ_min ≤ σ_fn b ∧ σ_fn b ≤ κ * σ_min := by
      intro b; cases b <;> dsimp [σ_fn] <;> exact ⟨‹_›, ‹_›⟩
    have hu_int : Integrable u_fn μ_count := Integrable.of_finite
    have hσu_int : Integrable (fun b => σ_fn b • u_fn b) μ_count := Integrable.of_finite
    have hsafety := cone_infinite_context_safety_of_tauScale_mul_tan_le_one
      μ_count hG he hcos_pos hsin_nonneg hσ_min hκ hle u_fn σ_fn hu_cone hσ_bd hu_int hσu_int
    have hint_u : (∫ b, u_fn b ∂μ_count) = μ_pos • u_pos + μ_neg • u_neg := by
      rw [integral_fintype hu_int, Fintype.sum_bool]
      dsimp [u_fn, μ_count]
      simp [Measure.real]
    have hint_σu : (∫ b, σ_fn b • u_fn b ∂μ_count) =
        (μ_pos * σ_pos) • u_pos + (μ_neg * σ_neg) • u_neg := by
      rw [integral_fintype hσu_int, Fintype.sum_bool]
      dsimp [u_fn, σ_fn, μ_count]
      simp only [Measure.real, Measure.count_singleton, ENNReal.toReal_one, smul_smul]
      congr 2 <;> ring
    rwa [hint_σu, hint_u] at hsafety

end EdgeConeSafetyLaw

/-!
## 3. KL-Regularized Compact Sublevel Prior Ball, Compatible-Transfer PL Inequality,
Lindeberg Harmonic Divergence, and Remaining Audit Reductions (A2–A9)
(`proof/31` Lemma 31.2, Theorems 31.3, 31.4, 31.5, 31.6, 31.8, 31.10)
-/

section KLPLAndLindeberg

/-- **Lemma 31.2 (Pointwise Softmax Tilted-KL Oscillation Lower Bound)**:
For any reference distribution `p_ref` (`IsProbVec p_ref`) with probability floor `p_ref(a) ≥ p_min > 0`
and any logit difference `h : Fin A → ℝ`, for every pair `a_max, a_min : Fin A` with
`∀ a, h a_min ≤ h a ∧ h a ≤ h a_max`,
`log(∑_a p_ref(a) e^{h(a)}) - ∑_a p_ref(a) h(a) ≥ p_min (h(a_max) - h(a_min)) - log(1 / p_min)`. -/
lemma softmax_kl_oscillation_lb
    {A : ℕ} {p_ref : Fin A → ℝ} (hp : IsProbVec p_ref)
    {p_min : ℝ} (hp_min_pos : 0 < p_min) (hp_floor : ∀ a, p_min ≤ p_ref a)
    (h : Fin A → ℝ) (a_max a_min : Fin A)
    (h_range : ∀ a, h a_min ≤ h a ∧ h a ≤ h a_max) :
    p_min * (h a_max - h a_min) - Real.log (1 / p_min) ≤
      Real.log (∑ a : Fin A, p_ref a * Real.exp (h a)) - ∑ a : Fin A, p_ref a * h a := by
  have hZ_lb : p_min * Real.exp (h a_max) ≤ ∑ a : Fin A, p_ref a * Real.exp (h a) := by
    calc
      p_min * Real.exp (h a_max) ≤ p_ref a_max * Real.exp (h a_max) :=
        mul_le_mul_of_nonneg_right (hp_floor a_max) (le_of_lt (Real.exp_pos _))
      _ ≤ ∑ a : Fin A, p_ref a * Real.exp (h a) :=
        Finset.single_le_sum (fun a _ => mul_nonneg (hp.1 a) (le_of_lt (Real.exp_pos _)))
          (Finset.mem_univ a_max)
  have hlog_lb : Real.log p_min + h a_max ≤ Real.log (∑ a : Fin A, p_ref a * Real.exp (h a)) := by
    calc
      Real.log p_min + h a_max = Real.log (p_min * Real.exp (h a_max)) := by
        rw [Real.log_mul (ne_of_gt hp_min_pos) (ne_of_gt (Real.exp_pos _)), Real.log_exp]
      _ ≤ Real.log (∑ a : Fin A, p_ref a * Real.exp (h a)) :=
        Real.log_le_log (mul_pos hp_min_pos (Real.exp_pos _)) hZ_lb
  have hmean_ub : ∑ a : Fin A, p_ref a * h a ≤
      h a_max - p_min * (h a_max - h a_min) := by
    have hdiff_lb : p_min * (h a_max - h a_min) ≤ ∑ a : Fin A, p_ref a * (h a_max - h a) := by
      calc
        p_min * (h a_max - h a_min) ≤ p_ref a_min * (h a_max - h a_min) :=
          mul_le_mul_of_nonneg_right (hp_floor a_min) (by linarith [(h_range a_min).2])
        _ ≤ ∑ a : Fin A, p_ref a * (h a_max - h a) :=
          Finset.single_le_sum (f := fun a => p_ref a * (h a_max - h a))
            (fun a _ => mul_nonneg (hp.1 a) (by linarith [(h_range a).2]))
            (Finset.mem_univ a_min)
    have hsum_eq : (∑ a : Fin A, p_ref a * (h a_max - h a)) =
        h a_max - ∑ a : Fin A, p_ref a * h a := by
      simp_rw [mul_sub]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp.2, one_mul]
    linarith
  have hlog_inv : Real.log (1 / p_min) = -Real.log p_min := by
    rw [one_div, Real.log_inv]
  rw [hlog_inv]
  linarith

/-- **Lemma 31.2 (KL-Regularized Compact Sublevel Set Prior Ball Radius — Softmax Feature Form)**:
If `J(θ) - β · KL_μ(θ) ≥ J(θ₀)` (`β > 0`), `J(θ) - J(θ₀) ≤ ΔJ_max` (e.g., `2 R_half` or `R_span`),
`KL_μ(θ) ≥ p_min · osc_μ(θ) - log(1 / p_min)` (`p_min > 0`), and uniform feature covariance coercion
satisfies `λ_min_pos ‖θ - θ₀‖^2 ≤ (B_φ / 2) ‖θ - θ₀‖ · osc_μ(θ)` (`λ_min_pos > 0`, `B_φ ≥ 0`),
then `‖θ - θ₀‖ ≤ R_KL := (B_φ / (2 p_min λ_min_pos)) (ΔJ_max / β + log(1 / p_min))`. -/
theorem kl_regularized_softmax_prior_ball_radius
    {E : Type*} [SeminormedAddCommGroup E]
    (θ θ₀ : E) {J_θ J_θ₀ KL_θ β ΔJ_max p_min osc_μ B_φ lam_min_pos : ℝ}
    (hβ : 0 < β) (hp_min : 0 < p_min) (hp_le1 : p_min ≤ 1)
    (hB_φ : 0 ≤ B_φ) (hlam : 0 < lam_min_pos)
    (hΔJ_nonneg : 0 ≤ ΔJ_max)
    (hsublevel : J_θ₀ ≤ J_θ - β * KL_θ)
    (hJ_diff : J_θ - J_θ₀ ≤ ΔJ_max)
    (hKL_osc : p_min * osc_μ - Real.log (1 / p_min) ≤ KL_θ)
    (hcoercive : lam_min_pos * ‖θ - θ₀‖ ^ 2 ≤ (B_φ / 2) * ‖θ - θ₀‖ * osc_μ) :
    ‖θ - θ₀‖ ≤
      (B_φ / (2 * p_min * lam_min_pos)) * (ΔJ_max / β + Real.log (1 / p_min)) := by
  have hlog_nonneg : 0 ≤ Real.log (1 / p_min) :=
    Real.log_nonneg ((one_le_div hp_min).mpr hp_le1)
  by_cases hnorm0 : ‖θ - θ₀‖ = 0
  · rw [hnorm0]
    positivity
  · have hnorm_pos : 0 < ‖θ - θ₀‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hnorm0)
    have hKL_ub : KL_θ ≤ ΔJ_max / β := by
      rw [le_div_iff₀ hβ]
      linarith
    have hosc_ub : osc_μ ≤ (ΔJ_max / β + Real.log (1 / p_min)) / p_min := by
      rw [le_div_iff₀ hp_min]
      linarith
    have hsq_cancel : lam_min_pos * ‖θ - θ₀‖ ≤ (B_φ / 2) * osc_μ := by
      have : (lam_min_pos * ‖θ - θ₀‖) * ‖θ - θ₀‖ ≤ ((B_φ / 2) * osc_μ) * ‖θ - θ₀‖ := by
        linarith
      exact le_of_mul_le_mul_right this hnorm_pos
    rw [← le_div_iff₀' hlam] at hsq_cancel
    calc
      ‖θ - θ₀‖ ≤ ((B_φ / 2) * osc_μ) / lam_min_pos := hsq_cancel
      _ ≤ ((B_φ / 2) * ((ΔJ_max / β + Real.log (1 / p_min)) / p_min)) / lam_min_pos := by
          refine div_le_div_of_nonneg_right ?_ (le_of_lt hlam)
          exact mul_le_mul_of_nonneg_left hosc_ub (by positivity)
      _ = (B_φ / (2 * p_min * lam_min_pos)) * (ΔJ_max / β + Real.log (1 / p_min)) := by
          field_simp [ne_of_gt hp_min, ne_of_gt hlam]

/-- **Lemma 31.2 (Strong-Convexity KL Sublevel Prior Ball Radius)**:
If `J(θ) - β · KL(θ) ≥ J(θ₀)` (`β > 0`), `J(θ) - J(θ₀) ≤ ΔJ_max`, and `KL(θ) ≥ (μ_KL / 2) ‖θ - θ₀‖^2`
(`μ_KL > 0`), then `‖θ - θ₀‖ ≤ √(2 ΔJ_max / (β μ_KL))`. -/
theorem kl_regularized_strong_convex_ball_radius
    {E : Type*} [SeminormedAddCommGroup E]
    (θ θ₀ : E) {J_θ J_θ₀ KL_θ β ΔJ_max μ_KL : ℝ}
    (hβ : 0 < β) (hμ : 0 < μ_KL)
    (hsublevel : J_θ₀ ≤ J_θ - β * KL_θ)
    (hJ_diff : J_θ - J_θ₀ ≤ ΔJ_max)
    (hKL_sc : (μ_KL / 2) * ‖θ - θ₀‖ ^ 2 ≤ KL_θ) :
    ‖θ - θ₀‖ ≤ Real.sqrt (2 * ΔJ_max / (β * μ_KL)) := by
  have h1 : β * ((μ_KL / 2) * ‖θ - θ₀‖ ^ 2) ≤ ΔJ_max := by
    have := mul_le_mul_of_nonneg_left hKL_sc (le_of_lt hβ)
    linarith
  have hsq : ‖θ - θ₀‖ ^ 2 ≤ 2 * ΔJ_max / (β * μ_KL) := by
    rw [le_div_iff₀ (mul_pos hβ hμ)]
    linarith
  rw [← Real.sqrt_sq (norm_nonneg _)]
  exact Real.sqrt_le_sqrt hsq

/-- Single-context compatible-transfer Cauchy–Schwarz inequality (`proof/31` Eq. (1.12) at `ε_mis = 0`):
for strictly positive policy `π` (`∑_a π_a = 1`), any target policy `π_star`, and linear centered
reward `x_a = ⟪w, S_a⟫` (so `‖F_q† ∇J_q‖_{F_q}^2 = ∑_a π_a x_a^2`),
`(∑_a (π_star(a) - π(a)) x_a)^2 ≤ (∑_a (π_star(a) - π(a))^2 / π(a)) · (∑_a π(a) x_a^2)`. -/
lemma single_context_compatible_transfer_cs
    {A : ℕ} {π : Fin A → ℝ} (hπ_pos : ∀ a, 0 < π a)
    (π_star x : Fin A → ℝ) :
    (∑ a : Fin A, (π_star a - π a) * x a) ^ 2 ≤
      (∑ a : Fin A, (π_star a - π a) ^ 2 / π a) * (∑ a : Fin A, π a * (x a) ^ 2) := by
  let f : Fin A → ℝ := fun a => (π_star a - π a) / Real.sqrt (π a)
  let g : Fin A → ℝ := fun a => Real.sqrt (π a) * x a
  have hfg : ∀ a : Fin A, f a * g a = (π_star a - π a) * x a := by
    intro a
    dsimp [f, g]
    have hsqrt_ne : Real.sqrt (π a) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hπ_pos a))
    field_simp [hsqrt_ne]
  have hf_sq : ∀ a : Fin A, (f a) ^ 2 = (π_star a - π a) ^ 2 / π a := by
    intro a
    dsimp [f]
    rw [div_pow, Real.sq_sqrt (le_of_lt (hπ_pos a))]
  have hg_sq : ∀ a : Fin A, (g a) ^ 2 = π a * (x a) ^ 2 := by
    intro a
    dsimp [g]
    rw [mul_pow, Real.sq_sqrt (le_of_lt (hπ_pos a))]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ f g
  simpa only [hfg, hf_sq, hg_sq] using hcs

/-- Deterministic-optimal `χ²` and suboptimality-gap lemma (`proof/31` Theorem 31.3(a)):
when optimal action `a_star` has suboptimality gap `r(a_star) - r(a) ≥ Δ_gap > 0` for all `a ≠ a_star`
and prior probability floor `π(a_star) ≥ π_min > 0`,
1. `J_q⋆ - J_q = r(a_star) - policyMean π r ≥ Δ_gap * (1 - π(a_star))`;
2. `χ²(δ_{a_star} ‖ π) = ∑_a (1[a = a_star] - π(a))^2 / π(a) = (1 - π(a_star)) / π(a_star) ≤ (J_q⋆ - J_q) / (π_min Δ_gap)`. -/
lemma deterministic_opt_chi_sq_le_valueGap
    {A : ℕ} {π : Fin A → ℝ} (hπ_pos : ∀ a, 0 < π a) (hπ_sum : ∑ a, π a = 1)
    (r : Fin A → ℝ) (a_star : Fin A) {Δ_gap π_min : ℝ}
    (hΔ : 0 < Δ_gap) (hπ_min : 0 < π_min) (hfloor : π_min ≤ π a_star)
    (hgap : ∀ a, a ≠ a_star → Δ_gap ≤ r a_star - r a) :
    Δ_gap * (1 - π a_star) ≤ r a_star - policyMean π r ∧
      (∑ a : Fin A, ((if a = a_star then (1 : ℝ) else 0) - π a) ^ 2 / π a) ≤
        (r a_star - policyMean π r) / (π_min * Δ_gap) := by
  have herase_sum : ∑ a ∈ Finset.univ.erase a_star, π a = 1 - π a_star := by
    have := Finset.add_sum_erase Finset.univ π (Finset.mem_univ a_star)
    linarith
  have hval_diff : r a_star - policyMean π r =
      ∑ a ∈ Finset.univ.erase a_star, π a * (r a_star - r a) := by
    unfold policyMean
    have h1 : r a_star = ∑ a : Fin A, π a * r a_star := by
      rw [← Finset.sum_mul, hπ_sum, one_mul]
    conv_lhs => rw [h1]
    rw [← Finset.sum_sub_distrib, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ a_star)]
    have h0 : π a_star * r a_star - π a_star * r a_star = 0 := sub_self _
    rw [h0, zero_add]
    refine Finset.sum_congr rfl (fun a _ => by ring)
  have hgap_lb : Δ_gap * (1 - π a_star) ≤ r a_star - policyMean π r := by
    rw [hval_diff, ← herase_sum, Finset.mul_sum]
    refine Finset.sum_le_sum (fun a ha => ?_)
    have hne : a ≠ a_star := (Finset.mem_erase.mp ha).1
    calc
      Δ_gap * π a = π a * Δ_gap := mul_comm _ _
      _ ≤ π a * (r a_star - r a) := mul_le_mul_of_nonneg_left (hgap a hne) (le_of_lt (hπ_pos a))
  refine ⟨hgap_lb, ?_⟩
  have hchi_eq : (∑ a : Fin A, ((if a = a_star then (1 : ℝ) else 0) - π a) ^ 2 / π a) =
      (1 - π a_star) / π a_star := by
    rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ a_star)]
    simp only [↓reduceIte]
    have herase : (∑ a ∈ Finset.univ.erase a_star,
        ((if a = a_star then (1 : ℝ) else 0) - π a) ^ 2 / π a) = 1 - π a_star := by
      calc
        (∑ a ∈ Finset.univ.erase a_star,
            ((if a = a_star then (1 : ℝ) else 0) - π a) ^ 2 / π a)
          = ∑ a ∈ Finset.univ.erase a_star, π a := by
              refine Finset.sum_congr rfl (fun a ha => ?_)
              have hne : a ≠ a_star := (Finset.mem_erase.mp ha).1
              simp only [hne, ↓reduceIte, zero_sub, neg_sq]
              rw [sq, mul_div_cancel_right₀ _ (ne_of_gt (hπ_pos a))]
        _ = 1 - π a_star := herase_sum
    rw [herase]
    field_simp [ne_of_gt (hπ_pos a_star)]
    ring
  rw [hchi_eq]
  have h1m_nonneg : 0 ≤ 1 - π a_star := by
    rw [← herase_sum]
    exact Finset.sum_nonneg (fun a _ => le_of_lt (hπ_pos a))
  calc
    (1 - π a_star) / π a_star
      ≤ (1 - π a_star) / π_min := div_le_div_of_nonneg_left h1m_nonneg hπ_min hfloor
    _ = (Δ_gap * (1 - π a_star)) / (π_min * Δ_gap) := by
        field_simp [ne_of_gt hπ_min, ne_of_gt hΔ]
    _ ≤ (r a_star - policyMean π r) / (π_min * Δ_gap) :=
        div_le_div_of_nonneg_right hgap_lb (le_of_lt (mul_pos hπ_min hΔ))

/-- **Theorem 31.3(a) (Infinite-Context A Priori Compatible-Transfer NPG Gradient Dominance / PL Theorem)**:
Over any context probability space `(Q, μ)`, under linear-realizable reward with deterministic
optimal actions `a_star q`, uniform suboptimality gap `Δ_gap > 0`, and prior probability floor
`π_q(a_star q) ≥ π_min > 0`, setting `μ_gd^{NPG} := π_min Δ_gap / 2`, we have
`‖∇J‖_{F†}^2 = ∫ Var_{π_q}(r_q) dμ(q) ≥ 2 μ_gd^{NPG} (J⋆ - J) = π_min Δ_gap (J⋆ - J)`. -/
theorem compatible_transfer_npg_gradient_dominance
    {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    {A : ℕ} (π : Q → Fin A → ℝ)
    (hπ_pos : ∀ q a, 0 < π q a) (hπ_sum : ∀ q, ∑ a, π q a = 1)
    (r : Q → Fin A → ℝ) (a_star : Q → Fin A)
    {Δ_gap π_min : ℝ} (hΔ : 0 < Δ_gap) (hπ_min : 0 < π_min)
    (hfloor : ∀ q, π_min ≤ π q (a_star q))
    (hgap : ∀ q a, a ≠ a_star q → Δ_gap ≤ r q (a_star q) - r q a)
    (hgap_int : Integrable (fun q => r q (a_star q) - policyMean (π q) (r q)) μ)
    (hvar_int : Integrable (fun q => policyVar (π q) (r q)) μ) :
    2 * ((π_min * Δ_gap) / 2) * (∫ q, (r q (a_star q) - policyMean (π q) (r q)) ∂μ) ≤
      ∫ q, policyVar (π q) (r q) ∂μ := by
  have hpt : ∀ q,
      (π_min * Δ_gap) * (r q (a_star q) - policyMean (π q) (r q)) ≤
        policyVar (π q) (r q) := by
    intro q
    let π_opt : Fin A → ℝ := fun a => if a = a_star q then 1 else 0
    let x_q : Fin A → ℝ := centeredReward (π q) (r q)
    have hdiff_eq : (∑ a : Fin A, (π_opt a - π q a) * x_q a) =
        r q (a_star q) - policyMean (π q) (r q) := by
      simp_rw [sub_mul]
      rw [Finset.sum_sub_distrib, centeredReward_expectation_zero (hπ_sum q) (r q), sub_zero]
      dsimp [π_opt, x_q]
      simp [centeredReward]
    have hcs := single_context_compatible_transfer_cs (hπ_pos q) π_opt x_q
    rw [hdiff_eq] at hcs
    have hchi := (deterministic_opt_chi_sq_le_valueGap (hπ_pos q) (hπ_sum q)
      (r q) (a_star q) hΔ hπ_min (hfloor q) (hgap q)).2
    have hgap_nonneg : 0 ≤ r q (a_star q) - policyMean (π q) (r q) :=
      le_trans (mul_nonneg (le_of_lt hΔ)
        (by
          have hle1 : π q (a_star q) ≤ 1 := by
            rw [← hπ_sum q]
            exact Finset.single_le_sum (fun a _ => le_of_lt (hπ_pos q a)) (Finset.mem_univ _)
          linarith))
        (deterministic_opt_chi_sq_le_valueGap (hπ_pos q) (hπ_sum q)
          (r q) (a_star q) hΔ hπ_min (hfloor q) (hgap q)).1
    have hvar_nonneg : 0 ≤ policyVar (π q) (r q) :=
      policyVar_nonneg (fun a => le_of_lt (hπ_pos q a)) (r q)
    have hvar_def : (∑ a : Fin A, π q a * (x_q a) ^ 2) = policyVar (π q) (r q) := rfl
    rw [hvar_def] at hcs
    have hstep : (r q (a_star q) - policyMean (π q) (r q)) ^ 2 ≤
        ((r q (a_star q) - policyMean (π q) (r q)) / (π_min * Δ_gap)) *
          policyVar (π q) (r q) :=
      hcs.trans (mul_le_mul_of_nonneg_right hchi hvar_nonneg)
    by_cases hg0 : r q (a_star q) - policyMean (π q) (r q) = 0
    · rw [hg0, mul_zero]; exact hvar_nonneg
    · have hg_pos : 0 < r q (a_star q) - policyMean (π q) (r q) :=
        lt_of_le_of_ne hgap_nonneg (Ne.symm hg0)
      have h1 : (r q (a_star q) - policyMean (π q) (r q)) *
          ((π_min * Δ_gap) * (r q (a_star q) - policyMean (π q) (r q))) ≤
          (r q (a_star q) - policyMean (π q) (r q)) * policyVar (π q) (r q) := by
        have := mul_le_mul_of_nonneg_left hstep (le_of_lt (mul_pos hπ_min hΔ))
        have hcancel : (π_min * Δ_gap) *
            (((r q (a_star q) - policyMean (π q) (r q)) / (π_min * Δ_gap)) *
              policyVar (π q) (r q)) =
            (r q (a_star q) - policyMean (π q) (r q)) * policyVar (π q) (r q) := by
          field_simp [ne_of_gt hπ_min, ne_of_gt hΔ]
        rw [hcancel] at this
        nlinarith
      exact le_of_mul_le_mul_left h1 hg_pos
  have hint := integral_mono (hgap_int.const_mul (π_min * Δ_gap)) hvar_int hpt
  rw [integral_const_mul] at hint
  linarith

/-- Key reciprocal quadratic upper bound of Theorem 31.5(a):
`1 / (1 + u) ≤ 1 - u + 2 u^2` for all `u ≥ -1/2`. -/
lemma inv_one_add_le_quadratic {u : ℝ} (hu : -(1 / 2 : ℝ) ≤ u) :
    1 / (1 + u) ≤ 1 - u + 2 * u ^ 2 := by
  have hpos : 0 < 1 + u := by linarith
  rw [div_le_iff₀ hpos]
  have : (1 - u + 2 * u ^ 2) * (1 + u) - 1 = u ^ 2 * (1 + 2 * u) := by ring
  nlinarith [sq_nonneg u]

/-- **Theorem 31.5 (Cauchy–Schwarz Harmonic Lower Bound)**:
For any `n : ℕ` and positive sequence `ε : ℕ → ℝ` (`∀ i < n, 0 < ε i`),
`(∑_{i=0}^{n-1} 1/(i+1))^2 ≤ (∑_{i=0}^{n-1} ε_i) (∑_{i=0}^{n-1} 1 / ((i+1)^2 ε_i))`. -/
theorem harmonic_cauchy_schwarz_lb (n : ℕ) (ε : ℕ → ℝ) (hε : ∀ i < n, 0 < ε i) :
    (∑ i ∈ Finset.range n, (1 : ℝ) / ((i : ℝ) + 1)) ^ 2 ≤
      (∑ i ∈ Finset.range n, ε i) *
        (∑ i ∈ Finset.range n, (1 : ℝ) / (((i : ℝ) + 1) ^ 2 * ε i)) := by
  let f : ℕ → ℝ := fun i => Real.sqrt (ε i)
  let g : ℕ → ℝ := fun i => 1 / (((i : ℝ) + 1) * Real.sqrt (ε i))
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range n) f g
  have hlhs : (∑ i ∈ Finset.range n, f i * g i) =
      ∑ i ∈ Finset.range n, (1 : ℝ) / ((i : ℝ) + 1) := by
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hi_pos : 0 < ε i := hε i (Finset.mem_range.mp hi)
    have hsqrt_ne : Real.sqrt (ε i) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hi_pos)
    have hi1_ne : (i : ℝ) + 1 ≠ 0 := by positivity
    dsimp [f, g]
    field_simp [hsqrt_ne, hi1_ne]
  have hf_sq : (∑ i ∈ Finset.range n, (f i) ^ 2) = ∑ i ∈ Finset.range n, ε i := by
    refine Finset.sum_congr rfl (fun i hi => ?_)
    exact Real.sq_sqrt (le_of_lt (hε i (Finset.mem_range.mp hi)))
  have hg_sq : (∑ i ∈ Finset.range n, (g i) ^ 2) =
      ∑ i ∈ Finset.range n, (1 : ℝ) / (((i : ℝ) + 1) ^ 2 * ε i) := by
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hi_pos : 0 < ε i := hε i (Finset.mem_range.mp hi)
    dsimp [g]
    rw [div_pow, one_pow, mul_pow, Real.sq_sqrt (le_of_lt hi_pos)]
  rwa [hlhs, hf_sq, hg_sq] at hcs

/-- Oresme dyadic harmonic-series lower bound: `∑_{i=0}^{2^k - 1} 1/(i+1) ≥ 1 + k/2`. -/
lemma harmonic_two_pow_ge (k : ℕ) :
    1 + (k : ℝ) / 2 ≤ ∑ i ∈ Finset.range (2 ^ k), (1 : ℝ) / ((i : ℝ) + 1) := by
  induction k with
  | zero => simp
  | succ k ih =>
      let N₀ : ℕ := 2 ^ k
      let N₁ : ℕ := 2 ^ (k + 1)
      have hN₁_eq : N₁ = 2 * N₀ := by dsimp [N₀, N₁]; rw [Nat.pow_succ]; ring
      have hsplit : Finset.range N₁ = Finset.range N₀ ∪ Finset.Ico N₀ N₁ := by
        ext i
        simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]
        omega
      have hdisj : Disjoint (Finset.range N₀) (Finset.Ico N₀ N₁) := by
        rw [Finset.disjoint_left]
        intro i hi1 hi2
        simp only [Finset.mem_range, Finset.mem_Ico] at hi1 hi2
        omega
      change 1 + ((k + 1 : ℕ) : ℝ) / 2 ≤ ∑ i ∈ Finset.range N₁, (1 : ℝ) / ((i : ℝ) + 1)
      rw [hsplit, Finset.sum_union hdisj]
      have hblock : (1 / 2 : ℝ) ≤
          ∑ i ∈ Finset.Ico N₀ N₁, (1 : ℝ) / ((i : ℝ) + 1) := by
        have hterm : ∀ i ∈ Finset.Ico N₀ N₁,
            (1 : ℝ) / (N₁ : ℝ) ≤ (1 : ℝ) / ((i : ℝ) + 1) := by
          intro i hi
          have hi_lt : i < N₁ := (Finset.mem_Ico.mp hi).2
          have hi_le : i + 1 ≤ N₁ := Nat.succ_le_of_lt hi_lt
          have hi_real : (i : ℝ) + 1 ≤ (N₁ : ℝ) := by exact_mod_cast hi_le
          have hN₁_pos : (0 : ℝ) < (N₁ : ℝ) := by
            dsimp [N₁]; positivity
          exact div_le_div_of_nonneg_left zero_le_one (by positivity) hi_real
        have hcard_Ico : (Finset.Ico N₀ N₁).card = N₀ := by
          rw [Nat.card_Ico]; omega
        have hN₀_pos : (0 : ℝ) < (N₀ : ℝ) := by dsimp [N₀]; positivity
        calc
          (1 / 2 : ℝ) = (N₀ : ℝ) * ((1 : ℝ) / (N₁ : ℝ)) := by
            rw [hN₁_eq]
            push_cast
            field_simp [ne_of_gt hN₀_pos]
          _ = ∑ _i ∈ Finset.Ico N₀ N₁, (1 : ℝ) / (N₁ : ℝ) := by
            rw [Finset.sum_const, hcard_Ico, nsmul_eq_mul]
          _ ≤ ∑ i ∈ Finset.Ico N₀ N₁, (1 : ℝ) / ((i : ℝ) + 1) :=
            Finset.sum_le_sum hterm
      push_cast
      dsimp [N₀] at hblock ⊢
      linarith

/-- **Theorem 31.5 (Linear Reciprocal Growth Pointwise Sum Bound & Divergence to `+∞`)**:
If `0 < ε_i` and `ε_i⁻¹ ≤ A + B i` for all `i : ℕ` (`A > 0`, `B ≥ 0`), then:
1. `∀ n, ∑_{i=0}^{n-1} 1 / (A + B i) ≤ ∑_{i=0}^{n-1} ε_i`;
2. `Filter.Tendsto (fun n => ∑_{i=0}^{n-1} ε_i) Filter.atTop Filter.atTop` (diverges to `+∞`). -/
theorem sum_eps_diverges_of_inv_le_linear
    (ε : ℕ → ℝ) {A B : ℝ} (hA : 0 < A) (hB : 0 ≤ B)
    (hε_pos : ∀ i, 0 < ε i) (hinv : ∀ i : ℕ, (ε i)⁻¹ ≤ A + B * (i : ℝ)) :
    (∀ n : ℕ, ∑ i ∈ Finset.range n, (1 : ℝ) / (A + B * (i : ℝ)) ≤
      ∑ i ∈ Finset.range n, ε i) ∧
      Filter.Tendsto (fun n : ℕ => ∑ i ∈ Finset.range n, ε i) Filter.atTop Filter.atTop := by
  have hpt : ∀ i : ℕ, (1 : ℝ) / (A + B * (i : ℝ)) ≤ ε i := by
    intro i
    have hAB_pos : 0 < A + B * (i : ℝ) := by positivity
    rw [div_le_iff₀ hAB_pos]
    have hmul := mul_le_mul_of_nonneg_left (hinv i) (le_of_lt (hε_pos i))
    rwa [mul_inv_cancel₀ (ne_of_gt (hε_pos i))] at hmul
  have hsum_le : ∀ n : ℕ, ∑ i ∈ Finset.range n, (1 : ℝ) / (A + B * (i : ℝ)) ≤
      ∑ i ∈ Finset.range n, ε i :=
    fun n => Finset.sum_le_sum (fun i _ => hpt i)
  refine ⟨hsum_le, Filter.tendsto_atTop_atTop.mpr (fun M_target => ?_)⟩
  let C : ℝ := max A B
  have hC_pos : 0 < C := lt_of_lt_of_le hA (le_max_left A B)
  have hharm_cmp : ∀ n : ℕ,
      (1 / C) * (∑ i ∈ Finset.range n, (1 : ℝ) / ((i : ℝ) + 1)) ≤
        ∑ i ∈ Finset.range n, ε i := by
    intro n
    refine le_trans ?_ (hsum_le n)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    have hAB_pos : 0 < A + B * (i : ℝ) := by positivity
    have hAB_le : A + B * (i : ℝ) ≤ C * ((i : ℝ) + 1) := by
      have hAC : A ≤ C := le_max_left A B
      have hBC : B ≤ C := le_max_right A B
      have hi0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg i
      nlinarith
    have hi1_pos : (0 : ℝ) < (i : ℝ) + 1 := by positivity
    calc
      (1 / C) * (1 / ((i : ℝ) + 1)) = 1 / (C * ((i : ℝ) + 1)) := by
        field_simp [ne_of_gt hC_pos, ne_of_gt hi1_pos]
      _ ≤ 1 / (A + B * (i : ℝ)) := div_le_div_of_nonneg_left zero_le_one hAB_pos hAB_le
  obtain ⟨k, hk⟩ := exists_nat_gt (2 * C * max M_target 0)
  refine ⟨2 ^ k, fun n hn => ?_⟩
  have hmono_n : (∑ i ∈ Finset.range (2 ^ k), (1 : ℝ) / ((i : ℝ) + 1)) ≤
      ∑ i ∈ Finset.range n, (1 : ℝ) / ((i : ℝ) + 1) :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hn) (fun _ _ _ => by positivity)
  have hdyad := harmonic_two_pow_ge k
  have hk_bound : M_target ≤ (1 / C) * (1 + (k : ℝ) / 2) := by
    have hM_le : M_target ≤ max M_target 0 := le_max_left _ _
    have h1 : C * M_target ≤ 1 + (k : ℝ) / 2 := by
      have : C * M_target ≤ C * max M_target 0 :=
        mul_le_mul_of_nonneg_left hM_le (le_of_lt hC_pos)
      linarith
    rw [one_div_mul_eq_div, le_div_iff₀ hC_pos]
    linarith
  calc
    M_target ≤ (1 / C) * (1 + (k : ℝ) / 2) := hk_bound
    _ ≤ (1 / C) * ∑ i ∈ Finset.range (2 ^ k), (1 : ℝ) / ((i : ℝ) + 1) :=
        mul_le_mul_of_nonneg_left hdyad (by positivity)
    _ ≤ (1 / C) * ∑ i ∈ Finset.range n, (1 : ℝ) / ((i : ℝ) + 1) :=
        mul_le_mul_of_nonneg_left hmono_n (by positivity)
    _ ≤ ∑ i ∈ Finset.range n, ε i := hharm_cmp n

/-! ### 3.4 Remaining Prior Audit Reductions (A3, A5, A6/A8, A9 from `proof/31` Table §1.1) -/

/-- **Theorem 31.8(a) (Assumption A3 Reduction — Exact Radial Envelope Sum-of-Squares Identity)**:
For any `m ≥ 1` (`m ≥ 2` in competitor pools) and any simplex point `y : Fin m → ℝ` (`y_c ≥ 0`,
`∑_c y_c = 1`),
`√m (1 + ∑_c y_c^2) - ∑_c √y_c (1 + y_c) = (1 / (2 m^{3/2})) ∑_c (√(m y_c) - 1)^2 (2 m y_c + 2 √(m y_c) + m + 1) ≥ 0`,
closing the symmetric-pool `√1.05` gap with zero slack (`M_Λ(μ) ≡ ‖μ_{-0}‖_2`). -/
theorem radial_envelope_sos_identity
    {m : ℕ} (hm : 1 ≤ m) {y : Fin m → ℝ} (hy : IsProbVec y) :
    Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) =
      (1 / (2 * (m : ℝ) * Real.sqrt (m : ℝ))) *
        ∑ c : Fin m, (Real.sqrt ((m : ℝ) * y c) - 1) ^ 2 *
          (2 * (m : ℝ) * y c + 2 * Real.sqrt ((m : ℝ) * y c) + (m : ℝ) + 1) ∧
      0 ≤ Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hsqrt_m_pos : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr hm_pos
  have hsqrt_m_sq : Real.sqrt (m : ℝ) ^ 2 = (m : ℝ) := Real.sq_sqrt (le_of_lt hm_pos)
  let s : Fin m → ℝ := fun c => Real.sqrt ((m : ℝ) * y c)
  have hs_sq : ∀ c : Fin m, (s c) ^ 2 = (m : ℝ) * y c := fun c =>
    Real.sq_sqrt (mul_nonneg (le_of_lt hm_pos) (hy.1 c))
  have hy_eq : ∀ c : Fin m, y c = (s c) ^ 2 / (m : ℝ) := fun c => by
    rw [hs_sq c, mul_div_cancel_left₀ _ (ne_of_gt hm_pos)]
  have hsqrt_y : ∀ c : Fin m, Real.sqrt (y c) = s c / Real.sqrt (m : ℝ) := fun c => by
    dsimp [s]
    rw [Real.sqrt_mul (le_of_lt hm_pos)]
    field_simp [ne_of_gt hsqrt_m_pos]
  have hsum_s_sq : ∑ c : Fin m, (s c) ^ 2 = (m : ℝ) := by
    simp_rw [hs_sq, ← Finset.mul_sum, hy.2, mul_one]
  have hid : Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) =
      (1 / (2 * (m : ℝ) * Real.sqrt (m : ℝ))) *
        ∑ c : Fin m, (s c - 1) ^ 2 * (2 * (s c) ^ 2 + 2 * s c + (m : ℝ) + 1) := by
    have hpoly : ∀ c : Fin m,
        (s c - 1) ^ 2 * (2 * (s c) ^ 2 + 2 * s c + (m : ℝ) + 1) =
          (2 * (s c) ^ 4 - 2 * (s c) ^ 3) + ((m : ℝ) - 1) * (s c) ^ 2 -
            2 * (m : ℝ) * s c + ((m : ℝ) + 1) := fun c => by ring
    simp_rw [hpoly]
    have hlhs_rw : Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) =
        Real.sqrt (m : ℝ) +
          (Real.sqrt (m : ℝ) / (m : ℝ) ^ 2) * (∑ c : Fin m, (s c) ^ 4) -
          (1 / Real.sqrt (m : ℝ)) * (∑ c : Fin m, s c) -
          (1 / ((m : ℝ) * Real.sqrt (m : ℝ))) * (∑ c : Fin m, (s c) ^ 3) := by
      have hsum_y2 : (∑ c : Fin m, (y c) ^ 2) =
          (1 / (m : ℝ) ^ 2) * ∑ c : Fin m, (s c) ^ 4 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [hy_eq c]
        ring
      have hsum_ry : (∑ c : Fin m, Real.sqrt (y c) * (1 + y c)) =
          (1 / Real.sqrt (m : ℝ)) * (∑ c : Fin m, s c) +
            (1 / ((m : ℝ) * Real.sqrt (m : ℝ))) * (∑ c : Fin m, (s c) ^ 3) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun c _ => ?_)
        rw [hsqrt_y c, hy_eq c]
        field_simp [ne_of_gt hm_pos, ne_of_gt hsqrt_m_pos]
      rw [hsum_y2, hsum_ry]
      ring
    rw [hlhs_rw]
    have hrhs_sum : (∑ c : Fin m, ((2 * (s c) ^ 4 - 2 * (s c) ^ 3) +
          ((m : ℝ) - 1) * (s c) ^ 2 - 2 * (m : ℝ) * s c + ((m : ℝ) + 1))) =
        2 * (∑ c : Fin m, (s c) ^ 4) - 2 * (∑ c : Fin m, (s c) ^ 3) -
          2 * (m : ℝ) * (∑ c : Fin m, s c) + 2 * (m : ℝ) ^ 2 := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        hsum_s_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring
    rw [hrhs_sum]
    field_simp [ne_of_gt hm_pos, ne_of_gt hsqrt_m_pos]
    rw [hsqrt_m_sq]
    ring
  have hid' : Real.sqrt (m : ℝ) * (1 + ∑ c : Fin m, (y c) ^ 2) -
        ∑ c : Fin m, Real.sqrt (y c) * (1 + y c) =
      (1 / (2 * (m : ℝ) * Real.sqrt (m : ℝ))) *
        ∑ c : Fin m, (Real.sqrt ((m : ℝ) * y c) - 1) ^ 2 *
          (2 * (m : ℝ) * y c + 2 * Real.sqrt ((m : ℝ) * y c) + (m : ℝ) + 1) := by
    rw [hid]
    congr 1
    refine Finset.sum_congr rfl (fun c _ => ?_)
    have := hs_sq c
    dsimp [s] at this ⊢
    rw [this]
    ring
  refine ⟨hid', ?_⟩
  rw [hid']
  refine mul_nonneg (by positivity) (Finset.sum_nonneg (fun c _ => ?_))
  have h1 : 0 ≤ (m : ℝ) * y c := mul_nonneg (le_of_lt hm_pos) (hy.1 c)
  have h2 : 0 ≤ Real.sqrt ((m : ℝ) * y c) := Real.sqrt_nonneg _
  have hfactor : 0 < 2 * (m : ℝ) * y c + 2 * Real.sqrt ((m : ℝ) * y c) + (m : ℝ) + 1 := by
    linarith
  exact mul_nonneg (sq_nonneg _) (le_of_lt hfactor)

/-- **Theorem 31.10(c)(ii) (Assumption A5 Reduction — Standard Zero Initialization `θ(0) = 0`
in Bad Basin via Prior Reference Bias)**:
For `ε_crit ∈ (0, 1)` and prior bias `b₀ : Fin (m + 1) → ℝ`, the zero-init residual probability
`ε̄(0) = 1 - exp(b₀(0)) / ∑_a exp(b₀(a))` satisfies `ε̄(0) < ε_crit` **if and only if**
`∑_{c : Fin m} exp(b₀(c.succ) - b₀(0)) < ε_crit / (1 - ε_crit)`. -/
theorem zero_init_bad_basin_prior_bias_iff
    {m : ℕ} (b₀ : Fin (m + 1) → ℝ) {ε_crit : ℝ} (hε0 : 0 < ε_crit) (hε1 : ε_crit < 1) :
    1 - Real.exp (b₀ 0) / (∑ a : Fin (m + 1), Real.exp (b₀ a)) < ε_crit ↔
      (∑ c : Fin m, Real.exp (b₀ c.succ - b₀ 0)) < ε_crit / (1 - ε_crit) := by
  let S_comp : ℝ := ∑ c : Fin m, Real.exp (b₀ c.succ - b₀ 0)
  have hS_nonneg : 0 ≤ S_comp :=
    Finset.sum_nonneg (fun _ _ => le_of_lt (Real.exp_pos _))
  have hsum_split : (∑ a : Fin (m + 1), Real.exp (b₀ a)) =
      Real.exp (b₀ 0) * (1 + S_comp) := by
    rw [Fin.sum_univ_succ]
    dsimp [S_comp]
    rw [mul_add, mul_one, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl (fun c _ => ?_)
    rw [Real.exp_sub]
    field_simp [ne_of_gt (Real.exp_pos (b₀ 0))]
  have hexp0_pos : 0 < Real.exp (b₀ 0) := Real.exp_pos _
  have h1pS_pos : 0 < 1 + S_comp := by linarith
  have h1mε_pos : 0 < 1 - ε_crit := by linarith
  rw [hsum_split]
  have hfrac : 1 - Real.exp (b₀ 0) / (Real.exp (b₀ 0) * (1 + S_comp)) =
      S_comp / (1 + S_comp) := by
    field_simp [ne_of_gt hexp0_pos, ne_of_gt h1pS_pos]
    ring
  rw [hfrac, div_lt_iff₀ h1pS_pos, lt_div_iff₀ h1mε_pos]
  constructor <;> intro h <;> linarith

/-- **Theorem 31.4(b) & Proposition 31.6(a) (Assumptions A6 & A8 Reduction — Blowup Non-Degeneracy
`(H0)` Iff Prior Reward Isolation)**:
For `k ≥ 1` and reward gaps `Δ : Fin k → ℝ`, there exists `c_δ > 0` such that
`∀ y : Fin k → ℝ, IsProbVec y → c_δ ≤ √(∑_b y_b Δ_b^2)` **if and only if** `∀ b, Δ_b ≠ 0`. -/
theorem blowup_nondegeneracy_iff_prior_reward_isolation
    {k : ℕ} (hk : 1 ≤ k) (Δ : Fin k → ℝ) :
    (∃ c_δ : ℝ, 0 < c_δ ∧ ∀ y : Fin k → ℝ, IsProbVec y →
      c_δ ≤ Real.sqrt (∑ b : Fin k, y b * (Δ b) ^ 2)) ↔
      (∀ b : Fin k, Δ b ≠ 0) := by
  constructor
  · rintro ⟨c_δ, hc_pos, hall⟩ b
    let e_b : Fin k → ℝ := fun i => if i = b then 1 else 0
    have heb_prob : IsProbVec e_b := by
      refine ⟨fun i => by dsimp [e_b]; split_ifs <;> norm_num, ?_⟩
      dsimp [e_b]; simp
    have hval := hall e_b heb_prob
    have hsum_eb : (∑ i : Fin k, e_b i * (Δ i) ^ 2) = (Δ b) ^ 2 := by
      dsimp [e_b]; simp
    rw [hsum_eb, Real.sqrt_sq_eq_abs] at hval
    intro hΔ0
    rw [hΔ0, abs_zero] at hval
    linarith
  · intro hne
    have hne_univ : (Finset.univ : Finset (Fin k)).Nonempty :=
      Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (lt_of_lt_of_le Nat.zero_lt_one hk))
    let c_min : ℝ := Finset.univ.inf' hne_univ (fun b => |Δ b|)
    have hc_pos : 0 < c_min := by
      dsimp [c_min]
      rw [Finset.lt_inf'_iff]
      exact fun b _ => abs_pos.mpr (hne b)
    refine ⟨c_min, hc_pos, fun y hy => ?_⟩
    have hsq_le : c_min ^ 2 ≤ ∑ b : Fin k, y b * (Δ b) ^ 2 := by
      calc
        c_min ^ 2 = (∑ b : Fin k, y b) * c_min ^ 2 := by rw [hy.2, one_mul]
        _ = ∑ b : Fin k, y b * c_min ^ 2 := Finset.sum_mul _ _ _
        _ ≤ ∑ b : Fin k, y b * (Δ b) ^ 2 := by
            refine Finset.sum_le_sum (fun b _ => mul_le_mul_of_nonneg_left ?_ (hy.1 b))
            have hb : c_min ≤ |Δ b| := Finset.inf'_le _ (Finset.mem_univ b)
            have := pow_le_pow_left₀ (le_of_lt hc_pos) hb 2
            simpa only [sq_abs] using this
    rw [← Real.sqrt_sq (le_of_lt hc_pos)]
    exact Real.sqrt_le_sqrt hsq_le

/-- **Proposition 31.6(c) (Assumption A9 Reduction — Two-Point Disjoint-Event Variance Lower Bound)**:
If a finite random variable `Z : Fin M → ℝ` under `IsProbVec p` takes constant values `z₁` on `E₁`
and `z₂` on `E₂` for disjoint events `E₁, E₂` with `P(E₁) ≥ p_floor > 0` and `P(E₂) ≥ p_floor > 0`,
then `Var_p(Z) ≥ (p_floor^2 / 2) (z₁ - z₂)^2`. -/
theorem two_event_variance_prior_lb
    {M : ℕ} {p : Fin M → ℝ} (hp : IsProbVec p) (Z : Fin M → ℝ)
    (E₁ E₂ : Finset (Fin M)) (hdisj : Disjoint E₁ E₂)
    {z₁ z₂ p_floor : ℝ} (hp_floor : 0 < p_floor)
    (hZ₁ : ∀ ω ∈ E₁, Z ω = z₁) (hZ₂ : ∀ ω ∈ E₂, Z ω = z₂)
    (hP₁ : p_floor ≤ ∑ ω ∈ E₁, p ω) (hP₂ : p_floor ≤ ∑ ω ∈ E₂, p ω) :
    (p_floor ^ 2 / 2) * (z₁ - z₂) ^ 2 ≤ policyVar p Z := by
  let P₁ := ∑ ω ∈ E₁, p ω
  let P₂ := ∑ ω ∈ E₂, p ω
  let μ_Z := policyMean p Z
  have hP₁_pos : 0 < P₁ := lt_of_lt_of_le hp_floor hP₁
  have hP₂_pos : 0 < P₂ := lt_of_lt_of_le hp_floor hP₂
  have hP_sum_le1 : P₁ + P₂ ≤ 1 := by
    dsimp [P₁, P₂]
    rw [← Finset.sum_union hdisj, ← hp.2]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun ω _ _ => hp.1 ω)
  have hvar_sub : P₁ * (z₁ - μ_Z) ^ 2 + P₂ * (z₂ - μ_Z) ^ 2 ≤ policyVar p Z := by
    unfold policyVar
    calc
      P₁ * (z₁ - μ_Z) ^ 2 + P₂ * (z₂ - μ_Z) ^ 2
        = (∑ ω ∈ E₁, p ω * (Z ω - μ_Z) ^ 2) + (∑ ω ∈ E₂, p ω * (Z ω - μ_Z) ^ 2) := by
            dsimp [P₁, P₂, μ_Z]
            rw [Finset.sum_mul, Finset.sum_mul]
            congr 1
            · refine Finset.sum_congr rfl (fun ω hω => by rw [hZ₁ ω hω])
            · refine Finset.sum_congr rfl (fun ω hω => by rw [hZ₂ ω hω])
      _ = ∑ ω ∈ E₁ ∪ E₂, p ω * (centeredReward p Z ω) ^ 2 := by
            rw [← Finset.sum_union hdisj]
            rfl
      _ ≤ ∑ ω : Fin M, p ω * (centeredReward p Z ω) ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
              (fun ω _ _ => mul_nonneg (hp.1 ω) (sq_nonneg _))
  have hquad_min : (P₁ * P₂ / (P₁ + P₂)) * (z₁ - z₂) ^ 2 ≤
      P₁ * (z₁ - μ_Z) ^ 2 + P₂ * (z₂ - μ_Z) ^ 2 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (add_pos hP₁_pos hP₂_pos)]
    have hid : (P₁ * (z₁ - μ_Z) ^ 2 + P₂ * (z₂ - μ_Z) ^ 2) * (P₁ + P₂) -
        P₁ * P₂ * (z₁ - z₂) ^ 2 =
        (P₁ * (z₁ - μ_Z) + P₂ * (z₂ - μ_Z)) ^ 2 := by ring
    nlinarith [sq_nonneg (P₁ * (z₁ - μ_Z) + P₂ * (z₂ - μ_Z))]
  have hfloor_le : p_floor ^ 2 / 2 ≤ P₁ * P₂ / (P₁ + P₂) := by
    calc
      p_floor ^ 2 / 2 ≤ (P₁ * P₂) / 1 := by
        have h1 : p_floor ^ 2 ≤ P₁ * P₂ := by
          rw [sq]
          exact mul_le_mul hP₁ hP₂ (le_of_lt hp_floor) (le_of_lt hP₁_pos)
        linarith [sq_nonneg p_floor]
      _ = P₁ * P₂ := div_one _
      _ ≤ P₁ * P₂ / (P₁ + P₂) := by
        rw [le_div_iff₀ (add_pos hP₁_pos hP₂_pos)]
        have : P₁ * P₂ * (P₁ + P₂) ≤ P₁ * P₂ * 1 :=
          mul_le_mul_of_nonneg_left hP_sum_le1 (by positivity)
        linarith
  exact (mul_le_mul_of_nonneg_right hfloor_le (sq_nonneg _)).trans (hquad_min.trans hvar_sub)

end KLPLAndLindeberg

/-!
## 4. Infinite-Dimensional RKHS Kernel Bilinear Progress Identity, Cluster Phase Transitions,
and `𝒰_col`-Free Continuous Binary Collapse Theorem (`proof/31` Theorems 31.11–31.13)
-/

section RKHSAndBinaryCollapse

/-! ### 4.1 Infinite-Dimensional RKHS Coupled Kernel Progress & Certified Anti-Learning Witnesses -/

/-- **Theorem 31.11(b)(i) (RKHS Equal-Scale Kernel-Coupled Quadratic Form Non-Negativity)**:
For any (possibly infinite-dimensional) real Hilbert space `H_A` representing the action RKHS
`ℋ_{k_𝒜}`, whenever all contexts share equal positive scale `w q = w₀ > 0` and the context-action
product kernel is positive-semidefinite (`∑_{i,j} c_i c_j k_Q(q_i, q_j) ⟪g_i, g_j⟫_{H_A} ≥ 0`),
the RKHS GRPO progress quadratic form is identically `κ_G w₀ ∑_{i,j} μ_i μ_j k_Q(q_i, q_j) ⟪g_i, g_j⟫ ≥ 0`. -/
theorem rkhs_coupled_quad_equal_scale_nonneg
    {Q H_A : Type*} [NormedAddCommGroup H_A] [InnerProductSpace ℝ H_A]
    {n G : ℕ} (hG : 2 ≤ G)
    (k_Q : Q → Q → ℝ) (q : Fin n → Q) (μ : Fin n → ℝ)
    {w₀ : ℝ} (hw₀ : 0 < w₀) (w : Fin n → ℝ) (hw_eq : ∀ i, w i = w₀)
    (g : Fin n → H_A)
    (hpsd : ∀ c : Fin n → ℝ,
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, c i * c j * k_Q (q i) (q j) * ⟪g i, g j⟫) :
    kappaG G * (∑ i : Fin n, ∑ j : Fin n, μ i * μ j * w j * k_Q (q i) (q j) * ⟪g i, g j⟫) =
      kappaG G * w₀ * (∑ i : Fin n, ∑ j : Fin n, μ i * μ j * k_Q (q i) (q j) * ⟪g i, g j⟫) ∧
    0 ≤ kappaG G * (∑ i : Fin n, ∑ j : Fin n, μ i * μ j * w j * k_Q (q i) (q j) * ⟪g i, g j⟫) := by
  have hid : kappaG G *
      (∑ i : Fin n, ∑ j : Fin n, μ i * μ j * w j * k_Q (q i) (q j) * ⟪g i, g j⟫) =
      kappaG G * w₀ *
        (∑ i : Fin n, ∑ j : Fin n, μ i * μ j * k_Q (q i) (q j) * ⟪g i, g j⟫) := by
    simp_rw [hw_eq]
    rw [mul_assoc]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => by ring)
  refine ⟨hid, ?_⟩
  rw [hid]
  exact mul_nonneg (mul_nonneg (le_of_lt (kappaG_pos hG)) (le_of_lt hw₀)) (hpsd μ)

/-- **Theorem 31.11(b)(i) (Infinite-Measure Bochner RKHS Equal-Scale Non-Negativity)**:
Over any context measure space `(Q, μ)` and any infinite-dimensional Hilbert space `H_k`,
if `σ_f(q) ≡ σ₀ ≥ 0`, then `Q^{H_k} = κ_G ⟪∫ σ₀ • u_f(q) dμ, ∫ u_f(q') dμ⟫ = κ_G σ₀ ‖∫ u_f dμ‖^2 ≥ 0`. -/
theorem rkhs_infinite_measure_equal_scale_nonneg
    {Q H_k : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup H_k] [InnerProductSpace ℝ H_k] [CompleteSpace H_k]
    {G : ℕ} (hG : 2 ≤ G) {σ₀ : ℝ} (hσ₀ : 0 ≤ σ₀)
    (u_f : Q → H_k) :
    kappaG G * ⟪∫ q, σ₀ • u_f q ∂μ, ∫ q', u_f q' ∂μ⟫ =
      kappaG G * σ₀ * ‖∫ q, u_f q ∂μ‖ ^ 2 ∧
    0 ≤ kappaG G * ⟪∫ q, σ₀ • u_f q ∂μ, ∫ q', u_f q' ∂μ⟫ := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hid : kappaG G * ⟪∫ q, σ₀ • u_f q ∂μ, ∫ q', u_f q' ∂μ⟫ =
      kappaG G * σ₀ * ‖∫ q, u_f q ∂μ‖ ^ 2 := by
    rw [integral_smul σ₀ u_f, inner_smul_left, RCLike.conj_to_real, real_inner_self_eq_norm_sq]
    ring
  refine ⟨hid, ?_⟩
  rw [hid]
  positivity

/-- Two-cluster RKHS zero-initialization progress functional (`proof/31` Theorem 31.12, Eq. (3.6)):
`Q^{ℋ_k}(0) = κ_G σ_⋆ γ_𝒜 [R_+ (I_{++} - I_{+-}) + R_- (I_{--} - I_{+-})]`. -/
noncomputable def rkhsClusterIntegralProgress
    (G : ℕ) (σ_star γ_A R_pos R_neg I_pp I_mm I_pm : ℝ) : ℝ :=
  kappaG G * σ_star * γ_A * (R_pos * (I_pp - I_pm) + R_neg * (I_mm - I_pm))

/-- Piecewise-density block-integral specialization (`proof/31` Eq. (3.10)):
`I_{++} = μ_+^2 I_1`, `I_{--} = μ_-^2 I_1`, `I_{+-} = μ_+ μ_- I_cross`. -/
noncomputable def rkhsBlockProgress
    (G : ℕ) (σ_star γ_A μ_pos μ_neg R_pos R_neg I_1 I_cross : ℝ) : ℝ :=
  rkhsClusterIntegralProgress G σ_star γ_A R_pos R_neg
    (μ_pos ^ 2 * I_1) (μ_neg ^ 2 * I_1) (μ_pos * μ_neg * I_cross)

/-- **Theorem 31.12(b) (Exact Two-Cluster RKHS Anti-Learning Phase-Transition Equivalence)**:
Assuming `G ≥ 2`, `σ_⋆ > 0`, `γ_𝒜 > 0`, `0 < μ_- ≤ μ_+` (majority `+` cluster),
`0 < I_cross < I_1`, and `R_+ > 0`:
1. There exists `R_- > 0` such that `Q^{ℋ_k}(0) < 0` **if and only if** `I_1 / I_cross < μ_+ / μ_-`;
2. Under `I_1 / I_cross < μ_+ / μ_-`, for any `R_- > 0`, `Q^{ℋ_k}(0) < 0` **if and only if**
   `R_- / R_+ > μ_+ (μ_+ I_1 - μ_- I_cross) / (μ_- (μ_+ I_cross - μ_- I_1))`. -/
theorem rkhsBlockProgress_phase_transition_iff
    {G : ℕ} (hG : 2 ≤ G) {σ_star γ_A μ_pos μ_neg R_pos I_1 I_cross : ℝ}
    (hσ : 0 < σ_star) (hγ : 0 < γ_A)
    (hμn : 0 < μ_neg) (hμ_maj : μ_neg ≤ μ_pos) (hRp : 0 < R_pos)
    (hIc_pos : 0 < I_cross) (hI_lt : I_cross < I_1) :
    ((∃ R_neg : ℝ, 0 < R_neg ∧
        rkhsBlockProgress G σ_star γ_A μ_pos μ_neg R_pos R_neg I_1 I_cross < 0) ↔
      I_1 / I_cross < μ_pos / μ_neg) ∧
    (I_1 / I_cross < μ_pos / μ_neg → ∀ R_neg : ℝ, 0 < R_neg →
      (rkhsBlockProgress G σ_star γ_A μ_pos μ_neg R_pos R_neg I_1 I_cross < 0 ↔
        (μ_pos * (μ_pos * I_1 - μ_neg * I_cross)) /
          (μ_neg * (μ_pos * I_cross - μ_neg * I_1)) < R_neg / R_pos)) := by
  have hμp : 0 < μ_pos := lt_of_lt_of_le hμn hμ_maj
  have hκ : 0 < kappaG G := kappaG_pos hG
  have hpref : 0 < kappaG G * σ_star * γ_A := by positivity
  have hexpand : ∀ R_neg : ℝ,
      rkhsBlockProgress G σ_star γ_A μ_pos μ_neg R_pos R_neg I_1 I_cross =
        (kappaG G * σ_star * γ_A) *
          (R_pos * μ_pos * (μ_pos * I_1 - μ_neg * I_cross) -
            R_neg * μ_neg * (μ_pos * I_cross - μ_neg * I_1)) := by
    intro R_neg
    unfold rkhsBlockProgress rkhsClusterIntegralProgress
    ring
  have hmaj_pos : 0 < μ_pos * I_1 - μ_neg * I_cross := by
    have h1 : μ_neg * I_cross < μ_neg * I_1 := mul_lt_mul_of_pos_left hI_lt hμn
    have h2 : μ_neg * I_1 ≤ μ_pos * I_1 :=
      mul_le_mul_of_nonneg_right hμ_maj (le_of_lt (lt_trans hIc_pos hI_lt))
    linarith
  constructor
  · constructor
    · rintro ⟨R_neg, hRn_pos, hneg⟩
      rw [hexpand R_neg] at hneg
      have hinner_neg : R_pos * μ_pos * (μ_pos * I_1 - μ_neg * I_cross) -
          R_neg * μ_neg * (μ_pos * I_cross - μ_neg * I_1) < 0 := by
        by_contra hge
        have : 0 ≤ (kappaG G * σ_star * γ_A) *
            (R_pos * μ_pos * (μ_pos * I_1 - μ_neg * I_cross) -
              R_neg * μ_neg * (μ_pos * I_cross - μ_neg * I_1)) :=
          mul_nonneg (le_of_lt hpref) (le_of_not_gt hge)
        linarith
      rw [div_lt_div_iff₀ hIc_pos hμn]
      by_contra hnot
      have hle : μ_pos * I_cross ≤ I_1 * μ_neg := le_of_not_gt hnot
      have h2 : R_neg * μ_neg * (μ_pos * I_cross - μ_neg * I_1) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
      have h3 : 0 < R_pos * μ_pos * (μ_pos * I_1 - μ_neg * I_cross) := by positivity
      linarith
    · intro hratio
      rw [div_lt_div_iff₀ hIc_pos hμn] at hratio
      have hden_pos : 0 < μ_neg * (μ_pos * I_cross - μ_neg * I_1) :=
        mul_pos hμn (by linarith)
      let R_thresh : ℝ :=
        R_pos * (μ_pos * (μ_pos * I_1 - μ_neg * I_cross)) /
          (μ_neg * (μ_pos * I_cross - μ_neg * I_1))
      let R_neg : ℝ := max 0 R_thresh + 1
      have hRn_pos : 0 < R_neg := by
        dsimp [R_neg]
        linarith [le_max_left (0 : ℝ) R_thresh]
      refine ⟨R_neg, hRn_pos, ?_⟩
      rw [hexpand R_neg]
      refine mul_neg_of_pos_of_neg hpref ?_
      have hgt : R_thresh < R_neg := by
        dsimp [R_neg]
        linarith [le_max_right (0 : ℝ) R_thresh]
      dsimp [R_thresh] at hgt
      rw [div_lt_iff₀ hden_pos] at hgt
      linarith
  · intro hratio R_neg _hRn
    rw [div_lt_div_iff₀ hIc_pos hμn] at hratio
    have hden_pos : 0 < μ_neg * (μ_pos * I_cross - μ_neg * I_1) :=
      mul_pos hμn (by linarith)
    rw [hexpand R_neg, div_lt_div_iff₀ hden_pos hRp]
    constructor
    · intro hneg
      have hinner : R_pos * μ_pos * (μ_pos * I_1 - μ_neg * I_cross) -
          R_neg * μ_neg * (μ_pos * I_cross - μ_neg * I_1) < 0 := by
        by_contra hge
        have := mul_nonneg (le_of_lt hpref) (le_of_not_gt hge)
        linarith
      linarith
    · intro hlt
      exact mul_neg_of_pos_of_neg hpref (by linarith)

/-- Closed-form block integrals `I_1^{cos}(α_c) = 1 + α_c π^2 / 24` and
`I_{cross}^{cos}(α_c) = 1 - α_c π^2 / 24` of the infinite-series Cosine / Sobolev Mercer kernel
(`proof/31` Theorem 31.12(c), Eq. (3.12)). -/
noncomputable def cosineMercerIntra (α_c : ℝ) : ℝ :=
  1 + α_c * Real.pi ^ 2 / 24

noncomputable def cosineMercerCross (α_c : ℝ) : ℝ :=
  1 - α_c * Real.pi ^ 2 / 24

/-- **Theorem 31.12(c) (Certified Strict Negativity of Infinite-Dimensional Cosine Mercer RKHS Witness)**:
1. For all `α_c ∈ (0, 24 / π^2)`, `0 < I_{cross}^{cos}(α_c) < I_1^{cos}(α_c)`;
2. At the exact paper parameters `α_c = 1/2`, `G = 4`, `μ = (3/4, 1/4)`, `R = (1, 20)` (for any
   `σ_⋆ > 0, γ_𝒜 > 0`), `α_c ∈ (0, 24 / π^2)` and `Q^{ℋ_k}(0) < 0`. -/
theorem rkhs_cosine_mercer_strict_neg_witness
    {σ_star γ_A : ℝ} (hσ : 0 < σ_star) (hγ : 0 < γ_A) :
    (∀ α_c : ℝ, 0 < α_c → α_c < 24 / Real.pi ^ 2 →
      0 < cosineMercerCross α_c ∧ cosineMercerCross α_c < cosineMercerIntra α_c) ∧
    (0 < (1 / 2 : ℝ) ∧ (1 / 2 : ℝ) < 24 / Real.pi ^ 2) ∧
    rkhsBlockProgress 4 σ_star γ_A (3 / 4) (1 / 4) 1 20
      (cosineMercerIntra (1 / 2)) (cosineMercerCross (1 / 2)) < 0 := by
  have hpi_pos : 0 < Real.pi := Real.pi_pos
  have hpi_lt4 : Real.pi < 4 := Real.pi_lt_four
  have hpi_sq_lt16 : Real.pi ^ 2 < 16 := by nlinarith
  refine ⟨fun α_c hα0 hα_ub => ?_, ⟨by norm_num, ?_⟩, ?_⟩
  · unfold cosineMercerCross cosineMercerIntra
    have h1 : α_c * Real.pi ^ 2 < 24 := (lt_div_iff₀ (sq_pos_of_pos hpi_pos)).mp hα_ub
    have h2 : 0 < α_c * Real.pi ^ 2 := by positivity
    constructor <;> linarith
  · rw [lt_div_iff₀ (sq_pos_of_pos hpi_pos)]
    linarith
  · unfold rkhsBlockProgress rkhsClusterIntegralProgress cosineMercerIntra cosineMercerCross
    have hκ4 : 0 < kappaG 4 := kappaG_pos (by norm_num)
    have hpref : 0 < kappaG 4 * σ_star * γ_A := by positivity
    have hsimp : (1 : ℝ) * ((3 / 4 : ℝ) ^ 2 * (1 + 1 / 2 * Real.pi ^ 2 / 24) -
          3 / 4 * (1 / 4) * (1 - 1 / 2 * Real.pi ^ 2 / 24)) +
        20 * ((1 / 4 : ℝ) ^ 2 * (1 + 1 / 2 * Real.pi ^ 2 / 24) -
          3 / 4 * (1 / 4) * (1 - 1 / 2 * Real.pi ^ 2 / 24)) =
        (-1632 + 92 * Real.pi ^ 2) / 768 := by ring
    rw [hsimp]
    exact mul_neg_of_pos_of_neg hpref (by linarith)

/-- Pointwise strict kernel dominance of the Gaussian RBF kernel on `(0, 1)^2` (`proof/31` Thm 31.12(b)):
for all `ℓ > 0` and `x, y ∈ (0, 1)`, `0 < e^{-(x+y)^2 / (2 ℓ^2)} < e^{-(x-y)^2 / (2 ℓ^2)}`. -/
theorem gaussian_rbf_pointwise_strict_dominance
    {ℓ x y : ℝ} (hℓ : 0 < ℓ) (hx : 0 < x) (hy : 0 < y) :
    0 < Real.exp (-(x + y) ^ 2 / (2 * ℓ ^ 2)) ∧
      Real.exp (-(x + y) ^ 2 / (2 * ℓ ^ 2)) < Real.exp (-(x - y) ^ 2 / (2 * ℓ ^ 2)) := by
  refine ⟨Real.exp_pos _, Real.exp_lt_exp.mpr ?_⟩
  have hden : 0 < 2 * ℓ ^ 2 := by positivity
  rw [div_lt_div_iff_of_pos_right hden]
  nlinarith

/-- Elementary cubic lower bound `(1 - t / 3)^3 ≤ e^{-t}` for all `t ∈ ℝ` (zero derivatives!)
and quadratic upper bound `e^{-t} ≤ 1 - t + t^2 / 2` for all `t ≥ 0`. -/
private lemma exp_neg_cubic_lb_and_quad_ub {t : ℝ} (ht : 0 ≤ t) :
    (1 - t / 3) ^ 3 ≤ Real.exp (-t) ∧ Real.exp (-t) ≤ 1 - t + t ^ 2 / 2 := by
  constructor
  · by_cases ht3 : t ≤ 3
    · have hbase_nonneg : 0 ≤ 1 - t / 3 := by linarith
      have hbase_le : 1 - t / 3 ≤ Real.exp (-t / 3) := by
        have := Real.add_one_le_exp (-t / 3)
        linarith
      calc
        (1 - t / 3) ^ 3 ≤ (Real.exp (-t / 3)) ^ 3 :=
          pow_le_pow_left₀ hbase_nonneg hbase_le 3
        _ = Real.exp ((3 : ℕ) * (-t / 3)) := (Real.exp_nat_mul (-t / 3) 3).symm
        _ = Real.exp (-t) := by push_cast; ring_nf
    · have hneg : 1 - t / 3 < 0 := by linarith
      have hcube_neg : (1 - t / 3) ^ 3 < 0 := Odd.pow_neg (by decide) hneg
      exact le_of_lt (lt_trans hcube_neg (Real.exp_pos (-t)))
  · let f₂ : ℝ → ℝ := fun y => 1 - y + y ^ 2 / 2 - Real.exp (-y)
    have hf₂_d : ∀ y : ℝ, HasDerivAt f₂ (Real.exp (-y) - (1 - y)) y := fun y => by
      have h_a : HasDerivAt (fun z : ℝ => (1 : ℝ) - z) (-1) y := by
        convert (hasDerivAt_const y (1 : ℝ)).sub (hasDerivAt_id y) using 1
        · ext z; rfl
        · ring
      have h_b : HasDerivAt (fun z : ℝ => z ^ 2 / 2) y y := by
        convert (hasDerivAt_pow 2 y).div_const 2 using 1
        ring
      have hp : HasDerivAt (fun z : ℝ => 1 - z + z ^ 2 / 2) (-1 + y) y := h_a.add h_b
      have hexp : HasDerivAt (fun z : ℝ => Real.exp (-z)) (-Real.exp (-y)) y := by
        convert (hasDerivAt_neg y).exp using 1
        ring
      convert hp.sub hexp using 1
      ring
    have hmono := monotoneOn_of_hasDerivWithinAt_nonneg
      (f' := fun y => Real.exp (-y) - (1 - y)) (convex_Ici 0)
      (fun y _ => (hf₂_d y).continuousAt.continuousWithinAt)
      (fun y _ => (hf₂_d y).hasDerivWithinAt)
      (fun y hy => by
        rw [interior_Ici] at hy
        have := Real.add_one_le_exp (-y)
        linarith)
    have h0t := hmono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr ht) ht
    dsimp [f₂] at h0t
    simp only [sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div,
      add_zero, neg_zero, Real.exp_zero] at h0t
    linarith

/-- Double Lebesgue integral `I_1(ℓ) = ∫_0^1 ∫_0^1 exp(-(x - y)^2 / (2 ℓ^2)) dy dx` of the
infinite-dimensional Gaussian RBF context kernel (`proof/31` Theorem 31.12(b), Eq. (3.8)). -/
noncomputable def gaussianRbfIntra (ℓ : ℝ) : ℝ :=
  ∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1, Real.exp (-(x - y) ^ 2 / (2 * ℓ ^ 2))

/-- Double Lebesgue integral `I_cross(ℓ) = ∫_0^1 ∫_0^1 exp(-(x + y)^2 / (2 ℓ^2)) dy dx`. -/
noncomputable def gaussianRbfCross (ℓ : ℝ) : ℝ :=
  ∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1, Real.exp (-(x + y) ^ 2 / (2 * ℓ ^ 2))

private lemma hasDerivAt_add_pow (x : ℝ) (n : ℕ) (y : ℝ) :
    HasDerivAt (fun z : ℝ => (x + z) ^ (n + 1) / ((n : ℝ) + 1)) ((x + y) ^ n) y := by
  have h1 : HasDerivAt (fun z : ℝ => x + z) 1 y := by
    simpa using (hasDerivAt_id y).const_add x
  have h2 : HasDerivAt (fun z : ℝ => (x + z) ^ (n + 1)) (((n + 1 : ℕ) : ℝ) * (x + y) ^ n * 1) y :=
    HasDerivAt.pow (n := n + 1) h1
  refine (h2.div_const ((n : ℝ) + 1)).congr_deriv ?_
  have hne : (n : ℝ) + 1 ≠ 0 := by positivity
  push_cast
  field_simp [hne]

private lemma hasDerivAt_sub_pow (x : ℝ) (n : ℕ) (y : ℝ) :
    HasDerivAt (fun z : ℝ => -((x - z) ^ (n + 1) / ((n : ℝ) + 1))) ((x - y) ^ n) y := by
  have h1 : HasDerivAt (fun z : ℝ => x - z) (-1) y := by
    convert (hasDerivAt_const y x).sub (hasDerivAt_id y) using 1
    · ext z; rfl
    · ring
  have h2 : HasDerivAt (fun z : ℝ => (x - z) ^ (n + 1)) (((n + 1 : ℕ) : ℝ) * (x - y) ^ n * (-1)) y :=
    HasDerivAt.pow (n := n + 1) h1
  refine (h2.div_const ((n : ℝ) + 1)).neg.congr_deriv ?_
  have hne : (n : ℝ) + 1 ≠ 0 := by positivity
  push_cast
  field_simp [hne]

private lemma double_integral_quad_ub_eval (c : ℝ) :
    (∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
      (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4)) =
      1 - c / 6 + c ^ 2 / 30 := by
  have hinner : ∀ x : ℝ,
      (∫ y in (0 : ℝ)..1, (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4)) =
        1 - (c / 3) * (x ^ 3 - (-1 + x) ^ 3) + (c ^ 2 / 10) * (x ^ 5 - (-1 + x) ^ 5) := by
    intro x
    let F : ℝ → ℝ := fun y =>
      (1 * y - c * (-((x - y) ^ 3 / (2 + 1)))) + (c ^ 2 / 2) * (-((x - y) ^ 5 / (4 + 1)))
    have hd : ∀ y ∈ Set.uIcc (0 : ℝ) 1,
        HasDerivAt F (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4) y := by
      intro y _
      have h1 : HasDerivAt (fun z : ℝ => (1 : ℝ) * z) (1 * 1) y :=
        (hasDerivAt_id y).const_mul 1
      have h2 := (hasDerivAt_sub_pow x 2 y).const_mul c
      have h3 := (hasDerivAt_sub_pow x 4 y).const_mul (c ^ 2 / 2)
      exact ((h1.sub h2).add h3).congr_deriv (by ring)
    have hcont : Continuous (fun y : ℝ => 1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4) :=
      (continuous_const.sub (continuous_const.mul ((continuous_const.sub continuous_id).pow 2))).add
        (continuous_const.mul ((continuous_const.sub continuous_id).pow 4))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hcont.intervalIntegrable 0 1)]
    dsimp [F]
    ring
  simp_rw [hinner]
  let G : ℝ → ℝ := fun x =>
    (1 * x - (c / 3) * (x ^ 4 / 4 - (-1 + x) ^ 4 / (3 + 1))) +
      (c ^ 2 / 10) * (x ^ 6 / 6 - (-1 + x) ^ 6 / (5 + 1))
  have hd_out : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt G
        (1 - (c / 3) * (x ^ 3 - (-1 + x) ^ 3) + (c ^ 2 / 10) * (x ^ 5 - (-1 + x) ^ 5)) x := by
    intro x _
    have hx : HasDerivAt (fun z : ℝ => (1 : ℝ) * z) (1 * 1) x := (hasDerivAt_id x).const_mul 1
    have hp3 := ((hasDerivAt_pow 4 x).div_const 4).sub (hasDerivAt_add_pow (-1) 3 x)
    have hp5 := ((hasDerivAt_pow 6 x).div_const 6).sub (hasDerivAt_add_pow (-1) 5 x)
    exact ((hx.sub (hp3.const_mul (c / 3))).add (hp5.const_mul (c ^ 2 / 10))).congr_deriv (by ring)
  have hcont_out : Continuous (fun x : ℝ =>
      1 - (c / 3) * (x ^ 3 - (-1 + x) ^ 3) + (c ^ 2 / 10) * (x ^ 5 - (-1 + x) ^ 5)) :=
    (continuous_const.sub
      (continuous_const.mul ((continuous_id.pow 3).sub ((continuous_const.add continuous_id).pow 3)))).add
      (continuous_const.mul ((continuous_id.pow 5).sub ((continuous_const.add continuous_id).pow 5)))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd_out (hcont_out.intervalIntegrable 0 1)]
  dsimp [G]
  ring

private lemma double_integral_cubic_lb_eval (c : ℝ) :
    (∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
      (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) =
      1 - (7 / 6) * c + (31 / 45) * c ^ 2 - (127 / 756) * c ^ 3 := by
  have hinner : ∀ x : ℝ,
      (∫ y in (0 : ℝ)..1,
        (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) =
        1 - (c / 3) * ((1 + x) ^ 3 - x ^ 3) + (c ^ 2 / 15) * ((1 + x) ^ 5 - x ^ 5) -
          (c ^ 3 / 189) * ((1 + x) ^ 7 - x ^ 7) := by
    intro x
    let F : ℝ → ℝ := fun y =>
      ((1 * y - c * ((x + y) ^ 3 / (2 + 1))) + (c ^ 2 / 3) * ((x + y) ^ 5 / (4 + 1))) -
        (c ^ 3 / 27) * ((x + y) ^ 7 / (6 + 1))
    have hd : ∀ y ∈ Set.uIcc (0 : ℝ) 1,
        HasDerivAt F
          (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6) y := by
      intro y _
      have h1 : HasDerivAt (fun z : ℝ => (1 : ℝ) * z) (1 * 1) y := (hasDerivAt_id y).const_mul 1
      have h2 := (hasDerivAt_add_pow x 2 y).const_mul c
      have h3 := (hasDerivAt_add_pow x 4 y).const_mul (c ^ 2 / 3)
      have h4 := (hasDerivAt_add_pow x 6 y).const_mul (c ^ 3 / 27)
      exact (((h1.sub h2).add h3).sub h4).congr_deriv (by ring)
    have hcont : Continuous (fun y : ℝ =>
        1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6) :=
      ((continuous_const.sub (continuous_const.mul ((continuous_const.add continuous_id).pow 2))).add
        (continuous_const.mul ((continuous_const.add continuous_id).pow 4))).sub
        (continuous_const.mul ((continuous_const.add continuous_id).pow 6))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hcont.intervalIntegrable 0 1)]
    dsimp [F]
    ring
  simp_rw [hinner]
  let G : ℝ → ℝ := fun x =>
    ((1 * x - (c / 3) * ((1 + x) ^ 4 / (3 + 1) - x ^ 4 / 4)) +
      (c ^ 2 / 15) * ((1 + x) ^ 6 / (5 + 1) - x ^ 6 / 6)) -
      (c ^ 3 / 189) * ((1 + x) ^ 8 / (7 + 1) - x ^ 8 / 8)
  have hd_out : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt G
        (1 - (c / 3) * ((1 + x) ^ 3 - x ^ 3) + (c ^ 2 / 15) * ((1 + x) ^ 5 - x ^ 5) -
          (c ^ 3 / 189) * ((1 + x) ^ 7 - x ^ 7)) x := by
    intro x _
    have hx : HasDerivAt (fun z : ℝ => (1 : ℝ) * z) (1 * 1) x := (hasDerivAt_id x).const_mul 1
    have hp3 := (hasDerivAt_add_pow 1 3 x).sub ((hasDerivAt_pow 4 x).div_const 4)
    have hp5 := (hasDerivAt_add_pow 1 5 x).sub ((hasDerivAt_pow 6 x).div_const 6)
    have hp7 := (hasDerivAt_add_pow 1 7 x).sub ((hasDerivAt_pow 8 x).div_const 8)
    exact (((hx.sub (hp3.const_mul (c / 3))).add (hp5.const_mul (c ^ 2 / 15))).sub
      (hp7.const_mul (c ^ 3 / 189))).congr_deriv (by ring)
  have hcont_out : Continuous (fun x : ℝ =>
      1 - (c / 3) * ((1 + x) ^ 3 - x ^ 3) + (c ^ 2 / 15) * ((1 + x) ^ 5 - x ^ 5) -
        (c ^ 3 / 189) * ((1 + x) ^ 7 - x ^ 7)) :=
    ((continuous_const.sub
      (continuous_const.mul (((continuous_const.add continuous_id).pow 3).sub (continuous_id.pow 3)))).add
      (continuous_const.mul (((continuous_const.add continuous_id).pow 5).sub (continuous_id.pow 5)))).sub
      (continuous_const.mul (((continuous_const.add continuous_id).pow 7).sub (continuous_id.pow 7)))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd_out (hcont_out.intervalIntegrable 0 1)]
  dsimp [G]
  ring

private lemma gaussianRbfIntra_four_fifths_le :
    gaussianRbfIntra (4 / 5) ≤ 27345 / 30720 := by
  unfold gaussianRbfIntra
  let c : ℝ := 25 / 32
  have h2l : (2 : ℝ) * (4 / 5 : ℝ) ^ 2 = 32 / 25 := by norm_num
  have hinner_le : ∀ x ∈ Set.Icc (0 : ℝ) 1,
      (∫ y in (0 : ℝ)..1, Real.exp (-(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) ≤
        ∫ y in (0 : ℝ)..1, (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4) := by
    intro x _hx
    have hcont_exp : Continuous (fun y : ℝ => Real.exp (-(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) :=
      Real.continuous_exp.comp
        ((((continuous_const.sub continuous_id).pow 2).neg).div_const (2 * (4 / 5 : ℝ) ^ 2))
    have hcont_P : Continuous (fun y : ℝ => 1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4) :=
      (continuous_const.sub (continuous_const.mul ((continuous_const.sub continuous_id).pow 2))).add
        (continuous_const.mul ((continuous_const.sub continuous_id).pow 4))
    refine intervalIntegral.integral_mono_on (by norm_num)
      (hcont_exp.intervalIntegrable 0 1) (hcont_P.intervalIntegrable 0 1) (fun y _hy => ?_)
    have ht_eq : -(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2) = -(c * (x - y) ^ 2) := by
      rw [h2l]; dsimp [c]; ring
    rw [ht_eq]
    have ht_nonneg : 0 ≤ c * (x - y) ^ 2 := by dsimp [c]; positivity
    have htb := (exp_neg_cubic_lb_and_quad_ub ht_nonneg).2
    linarith [show (c * (x - y) ^ 2) ^ 2 / 2 = (c ^ 2 / 2) * (x - y) ^ 4 by ring]
  have hcont_uncurry1 : Continuous (Function.uncurry
      (fun x y : ℝ => Real.exp (-(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2)))) :=
    Real.continuous_exp.comp
      ((((continuous_fst.sub continuous_snd).pow 2).neg).div_const (2 * (4 / 5 : ℝ) ^ 2))
  have hcont_uncurry2 : Continuous (Function.uncurry
      (fun x y : ℝ => 1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4)) :=
    (continuous_const.sub (continuous_const.mul ((continuous_fst.sub continuous_snd).pow 2))).add
      (continuous_const.mul ((continuous_fst.sub continuous_snd).pow 4))
  have houter1 : Continuous (fun x : ℝ =>
      ∫ y in (0 : ℝ)..1, Real.exp (-(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hcont_uncurry1 0 1
  have houter2 : Continuous (fun x : ℝ =>
      ∫ y in (0 : ℝ)..1, (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hcont_uncurry2 0 1
  have hle : (∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
        Real.exp (-(x - y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) ≤
      ∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
        (1 - c * (x - y) ^ 2 + (c ^ 2 / 2) * (x - y) ^ 4) :=
    intervalIntegral.integral_mono_on (by norm_num)
      (houter1.intervalIntegrable 0 1) (houter2.intervalIntegrable 0 1) hinner_le
  rw [double_integral_quad_ub_eval c] at hle
  have hnum : 1 - c / 6 + c ^ 2 / 30 = 27345 / 30720 := by dsimp [c]; norm_num
  linarith

private lemma gaussianRbfCross_four_fifths_ge :
    (115 / 270 : ℝ) ≤ gaussianRbfCross (4 / 5) := by
  unfold gaussianRbfCross
  let c : ℝ := 25 / 32
  have h2l : (2 : ℝ) * (4 / 5 : ℝ) ^ 2 = 32 / 25 := by norm_num
  have hinner_ge : ∀ x ∈ Set.Icc (0 : ℝ) 1,
      (∫ y in (0 : ℝ)..1,
        (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) ≤
        ∫ y in (0 : ℝ)..1, Real.exp (-(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2)) := by
    intro x _hx
    have hcont_P : Continuous (fun y : ℝ =>
        1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6) :=
      ((continuous_const.sub (continuous_const.mul ((continuous_const.add continuous_id).pow 2))).add
        (continuous_const.mul ((continuous_const.add continuous_id).pow 4))).sub
        (continuous_const.mul ((continuous_const.add continuous_id).pow 6))
    have hcont_exp : Continuous (fun y : ℝ => Real.exp (-(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) :=
      Real.continuous_exp.comp
        ((((continuous_const.add continuous_id).pow 2).neg).div_const (2 * (4 / 5 : ℝ) ^ 2))
    refine intervalIntegral.integral_mono_on (by norm_num)
      (hcont_P.intervalIntegrable 0 1) (hcont_exp.intervalIntegrable 0 1) (fun y _hy => ?_)
    have ht_eq : -(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2) = -(c * (x + y) ^ 2) := by
      rw [h2l]; dsimp [c]; ring
    rw [ht_eq]
    have ht_nonneg : 0 ≤ c * (x + y) ^ 2 := by dsimp [c]; positivity
    have htb := (exp_neg_cubic_lb_and_quad_ub ht_nonneg).1
    linarith [show (1 - (c * (x + y) ^ 2) / 3) ^ 3 =
      1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6 by ring]
  have hcont_uncurry1 : Continuous (Function.uncurry
      (fun x y : ℝ =>
        1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) :=
    ((continuous_const.sub (continuous_const.mul ((continuous_fst.add continuous_snd).pow 2))).add
      (continuous_const.mul ((continuous_fst.add continuous_snd).pow 4))).sub
      (continuous_const.mul ((continuous_fst.add continuous_snd).pow 6))
  have hcont_uncurry2 : Continuous (Function.uncurry
      (fun x y : ℝ => Real.exp (-(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2)))) :=
    Real.continuous_exp.comp
      ((((continuous_fst.add continuous_snd).pow 2).neg).div_const (2 * (4 / 5 : ℝ) ^ 2))
  have houter1 : Continuous (fun x : ℝ =>
      ∫ y in (0 : ℝ)..1,
        (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hcont_uncurry1 0 1
  have houter2 : Continuous (fun x : ℝ =>
      ∫ y in (0 : ℝ)..1, Real.exp (-(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2))) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' hcont_uncurry2 0 1
  have hge : (∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
        (1 - c * (x + y) ^ 2 + (c ^ 2 / 3) * (x + y) ^ 4 - (c ^ 3 / 27) * (x + y) ^ 6)) ≤
      ∫ x in (0 : ℝ)..1, ∫ y in (0 : ℝ)..1,
        Real.exp (-(x + y) ^ 2 / (2 * (4 / 5 : ℝ) ^ 2)) :=
    intervalIntegral.integral_mono_on (by norm_num)
      (houter1.intervalIntegrable 0 1) (houter2.intervalIntegrable 0 1) hinner_ge
  rw [double_integral_cubic_lb_eval c] at hge
  have hnum : (115 / 270 : ℝ) ≤ 1 - (7 / 6) * c + (31 / 45) * c ^ 2 - (127 / 756) * c ^ 3 := by
    dsimp [c]; norm_num
  linarith

/-- **Theorem 31.12(b) (Certified Strict Negativity of the True Double Lebesgue Integral for the
Gaussian RBF RKHS Witness at `ℓ = 0.8, G = 4, μ = (0.75, 0.25), R = (1, 20)`)**:
For any `σ_⋆ > 0` and `γ_𝒜 > 0`, the infinite-dimensional Gaussian RBF RKHS GRPO flow at the
exact paper witness (`ℓ = 4/5 = 0.8`, `G = 4`, `μ = (3/4, 1/4)`, `R = (1, 20)`) satisfies
`Q^{ℋ_k}(0) < 0`. -/
theorem rkhs_gaussian_rbf_strict_neg_witness
    {σ_star γ_A : ℝ} (hσ : 0 < σ_star) (hγ : 0 < γ_A) :
    rkhsBlockProgress 4 σ_star γ_A (3 / 4) (1 / 4) 1 20
      (gaussianRbfIntra (4 / 5)) (gaussianRbfCross (4 / 5)) < 0 := by
  have hκ4 : 0 < kappaG 4 := kappaG_pos (by norm_num)
  have hpref : 0 < kappaG 4 * σ_star * γ_A := by positivity
  have hintra_ub := gaussianRbfIntra_four_fifths_le
  have hcross_lb := gaussianRbfCross_four_fifths_ge
  unfold rkhsBlockProgress rkhsClusterIntegralProgress
  have hcomb : (1 : ℝ) * ((3 / 4 : ℝ) ^ 2 * gaussianRbfIntra (4 / 5) -
        3 / 4 * (1 / 4) * gaussianRbfCross (4 / 5)) +
      20 * ((1 / 4 : ℝ) ^ 2 * gaussianRbfIntra (4 / 5) -
        3 / 4 * (1 / 4) * gaussianRbfCross (4 / 5)) =
      (29 / 16) * gaussianRbfIntra (4 / 5) - (63 / 16) * gaussianRbfCross (4 / 5) := by ring
  rw [hcomb]
  refine mul_neg_of_pos_of_neg hpref ?_
  linarith

/-! ### 4.2 Inverse-Coupling Coordinate Velocity Identity & `𝒰_col`-Free Continuous Binary Collapse
(`proof/31` Theorem 31.13 — Eliminating Assumption A4) -/

private lemma matrix_mulVec_apply {m n : Type*} [Fintype n]
    (M : Matrix m n ℝ) (v : n → ℝ) (i : m) :
    M.mulVec v i = ∑ j : n, M i j * v j := rfl

/-- Decoupled inverse-coupling coordinates `w(t) = (κ_G)⁻¹ G_inv z(t)` (`proof/31` Eq. (3.16)). -/
noncomputable def decoupledCoord {r : ℕ} (G : ℕ)
    (G_inv : Matrix (Fin r) (Fin r) ℝ) (z : ℝ → Fin r → ℝ) (t : ℝ) : Fin r → ℝ :=
  fun k => (1 / kappaG G) * G_inv.mulVec (z t) k

/-- **Theorem 31.13(b) (Inverse-Coupling Coordinate Velocity Identity `ẇ_k(t) = v_k(z(t)) > 0`)**:
If `z : ℝ → (Fin r → ℝ)` satisfies the coupled binary-verifier ODE
`ż_j(t) = κ_G (G_Ψ v(z(t)))_j` (`G ≥ 2`, `G_inv * G_Ψ = 1`, `G_Ψ * G_inv = 1`, and `v_k(z) > 0`
everywhere), then `w(t) = (κ_G G_Ψ)⁻¹ z(t)` satisfies:
1. Exact reconstruction `z(t) = κ_G G_Ψ w(t)`;
2. Exact decoupled positive velocity `HasDerivAt (fun s => w s k) (v (z t) k) t` (`ẇ_k(t) = v_k(z(t)) > 0`);
3. Strict monotonicity `StrictMono (fun t => w t k)` (in particular `w 0 k ≤ w t k` for all `t ≥ 0`). -/
theorem inv_coupled_coord_velocity
    {r G : ℕ} (hG : 2 ≤ G)
    (G_Ψ G_inv : Matrix (Fin r) (Fin r) ℝ)
    (hleft_inv : G_inv * G_Ψ = 1) (hright_inv : G_Ψ * G_inv = 1)
    (v : (Fin r → ℝ) → (Fin r → ℝ)) (hv_pos : ∀ ζ k, 0 < v ζ k)
    (z : ℝ → (Fin r → ℝ))
    (hz_ode : ∀ t j, HasDerivAt (fun s => z s j) (kappaG G * G_Ψ.mulVec (v (z t)) j) t) :
    (∀ t j, z t j = kappaG G * G_Ψ.mulVec (decoupledCoord G G_inv z t) j) ∧
    (∀ t k, HasDerivAt (fun s => decoupledCoord G G_inv z s k) (v (z t) k) t) ∧
    (∀ k, StrictMono (fun t => decoupledCoord G G_inv z t k)) := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hκ_ne : kappaG G ≠ 0 := ne_of_gt hκ_pos
  have hrecon : ∀ t j, z t j = kappaG G * G_Ψ.mulVec (decoupledCoord G G_inv z t) j := by
    intro t j
    have hsmul : decoupledCoord G G_inv z t = (1 / kappaG G) • G_inv.mulVec (z t) := by
      ext k; rfl
    rw [hsmul, Matrix.mulVec_smul, Pi.smul_apply, smul_eq_mul,
      Matrix.mulVec_mulVec, hright_inv, Matrix.one_mulVec]
    field_simp [hκ_ne]
  have hw_deriv : ∀ t k, HasDerivAt (fun s => decoupledCoord G G_inv z s k) (v (z t) k) t := by
    intro t k
    have hsum_d : HasDerivAt (fun s => ∑ m : Fin r, G_inv k m * z s m)
        (∑ m : Fin r, G_inv k m * (kappaG G * G_Ψ.mulVec (v (z t)) m)) t := by
      have hd := HasDerivAt.sum (u := (Finset.univ : Finset (Fin r)))
        (A := fun (m : Fin r) (s : ℝ) => G_inv k m * z s m)
        (fun m _ => (hz_ode t m).const_mul (G_inv k m))
      convert hd using 1
      ext s
      simp
    have hmul_d : HasDerivAt (fun s => (1 / kappaG G) * ∑ m : Fin r, G_inv k m * z s m)
        ((1 / kappaG G) * ∑ m : Fin r, G_inv k m * (kappaG G * G_Ψ.mulVec (v (z t)) m)) t :=
      hsum_d.const_mul (1 / kappaG G)
    have hfun_eq : (fun s => decoupledCoord G G_inv z s k) =
        (fun s => (1 / kappaG G) * ∑ m : Fin r, G_inv k m * z s m) := by
      ext s
      unfold decoupledCoord
      rw [matrix_mulVec_apply]
    rw [hfun_eq]
    convert hmul_d using 1
    have hcancel : (1 / kappaG G) *
        (∑ m : Fin r, G_inv k m * (kappaG G * G_Ψ.mulVec (v (z t)) m)) =
        G_inv.mulVec (G_Ψ.mulVec (v (z t))) k := by
      rw [matrix_mulVec_apply, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun m _ => ?_)
      field_simp [hκ_ne]
    rw [hcancel, Matrix.mulVec_mulVec, hleft_inv, Matrix.one_mulVec]
  have hw_mono : ∀ k, StrictMono (fun t => decoupledCoord G G_inv z t k) := by
    intro k
    refine strictMono_of_deriv_pos (fun t => ?_)
    rw [(hw_deriv t k).deriv]
    exact hv_pos (z t) k
  exact ⟨hrecon, hw_deriv, hw_mono⟩

/-- Universal ODE barrier lemma: if `f` is differentiable everywhere with `f(T) ≥ B` and
`f'(t) > 0` whenever `t ≥ T` and `f(t) ≤ B`, then `f(t) ≥ B` for all `t ≥ T`. -/
private lemma barrier_ge_of_deriv_pos_below {f f' : ℝ → ℝ} {T B : ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t)
    (hT : B ≤ f T)
    (hpos : ∀ t, T ≤ t → f t ≤ B → 0 < f' t) :
    ∀ t, T ≤ t → B ≤ f t := by
  intro t₁ ht₁
  by_contra hlt
  have hft₁ : f t₁ < B := lt_of_not_ge hlt
  have hcont : Continuous f := continuous_iff_continuousAt.mpr (fun t => (hf t).continuousAt)
  let S : Set ℝ := Set.Icc T t₁ ∩ {s | B ≤ f s}
  have hS_ne : S.Nonempty := ⟨T, ⟨le_rfl, ht₁⟩, hT⟩
  have hS_bdd : BddAbove S := ⟨t₁, fun s hs => hs.1.2⟩
  have hS_closed : IsClosed S := isClosed_Icc.inter (isClosed_Ici.preimage hcont)
  have hmem : sSup S ∈ S := hS_closed.csSup_mem hS_ne hS_bdd
  have hs_lt : sSup S < t₁ := lt_of_le_of_ne hmem.1.2 (fun heq => by
    have : B ≤ f t₁ := heq ▸ hmem.2
    linarith)
  obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope f f' hs_lt
    hcont.continuousOn (fun x _hx => hf x)
  have hc_not_S : c ∉ S := fun hcS => not_le_of_gt hc_mem.1 (le_csSup hS_bdd hcS)
  have hfc_lt : f c < B := by
    by_contra hge
    exact hc_not_S ⟨⟨le_trans hmem.1.1 (le_of_lt hc_mem.1), le_of_lt hc_mem.2⟩, le_of_not_gt hge⟩
  have hfc'_pos : 0 < f' c :=
    hpos c (le_trans hmem.1.1 (le_of_lt hc_mem.1)) (le_of_lt hfc_lt)
  have hfsSup : B ≤ f (sSup S) := hmem.2
  have hslope_neg : (f t₁ - f (sSup S)) / (t₁ - sSup S) < 0 :=
    div_neg_of_neg_of_pos (by linarith) (sub_pos.mpr hs_lt)
  linarith

/-- Universal ODE crossing-and-trapping lemma: if `f` is differentiable everywhere, `δ > 0`, and
`f'(t) ≥ δ` whenever `t ≥ T` and `f(t) ≤ B`, then `∃ T' ≥ T, ∀ t ≥ T', f(t) ≥ B`. -/
private lemma eventually_ge_of_deriv_ge_below {f f' : ℝ → ℝ} {T B δ : ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t)
    (hδ : 0 < δ)
    (hge : ∀ t, T ≤ t → f t ≤ B → δ ≤ f' t) :
    ∃ T' : ℝ, T ≤ T' ∧ ∀ t, T' ≤ t → B ≤ f t := by
  by_cases hTB : B ≤ f T
  · exact ⟨T, le_rfl, barrier_ge_of_deriv_pos_below hf hTB
      (fun t ht hft => lt_of_lt_of_le hδ (hge t ht hft))⟩
  · have hfT_lt : f T < B := lt_of_not_ge hTB
    have hcont : Continuous f := continuous_iff_continuousAt.mpr (fun t => (hf t).continuousAt)
    let T₁ : ℝ := T + (B - f T + 1) / δ
    have hT_lt : T < T₁ := by
      dsimp [T₁]
      have : 0 < (B - f T + 1) / δ := div_pos (by linarith) hδ
      linarith
    have hexists : ∃ s ∈ Set.Icc T T₁, B ≤ f s := by
      by_contra hnot
      push Not at hnot
      obtain ⟨c, hc_mem, hc_eq⟩ := exists_hasDerivAt_eq_slope f f' hT_lt
        hcont.continuousOn (fun x _hx => hf x)
      have hfc_le : f c ≤ B := le_of_lt (hnot c ⟨le_of_lt hc_mem.1, le_of_lt hc_mem.2⟩)
      have hfc'_ge : δ ≤ f' c := hge c (le_of_lt hc_mem.1) hfc_le
      have hfT₁_lt : f T₁ < B := hnot T₁ ⟨le_of_lt hT_lt, le_rfl⟩
      have hslope_lt : (f T₁ - f T) / (T₁ - T) < δ := by
        have hdiff : T₁ - T = (B - f T + 1) / δ := by dsimp [T₁]; ring
        rw [hdiff, div_lt_iff₀ (div_pos (by linarith) hδ), mul_div_cancel₀ _ (ne_of_gt hδ)]
        linarith
      linarith
    obtain ⟨T', hT'_mem, hfT'⟩ := hexists
    exact ⟨T', hT'_mem.1, barrier_ge_of_deriv_pos_below hf hfT'
      (fun t ht hft => lt_of_lt_of_le hδ (hge t (le_trans hT'_mem.1 ht) hft))⟩

/-- **Theorem 31.13(b)(i) (`𝒰_col`-Free Global Collapse under Non-Negative Coupling `(G_Ψ)_{jk} ≥ 0`,
Both via `w_k(t) → +∞` and Unconditionally via Positive Velocity on Compact Intervals)**:
For any dimension `r ≥ 1`, any `G ≥ 2`, and any invertible matrix `G_Ψ` with `(G_Ψ)_{jk} ≥ 0` and
`(G_Ψ)_{jj} > 0`, starting from **any** initial state `z(0) ∈ ℝ^r` (requiring zero `θ(0) ∈ 𝒰_col`
assumption):
1. Uniform lower bound: `∀ t ≥ 0, ∀ j, z(0)_j ≤ z(t)_j`;
2. Divergence from `w_j(t) → +∞`: if `Filter.Tendsto (fun t => decoupledCoord G G_inv z t j) atTop atTop`,
   then `Filter.Tendsto (fun t => z t j) atTop atTop`;
3. Unconditional divergence: if `v_j(ζ)` has a positive lower bound whenever `z(0)_j ≤ ζ_j ≤ B`
   (e.g., any continuous `v_j(ζ_j) > 0`), then `∀ j, Filter.Tendsto (fun t => z t j) atTop atTop`. -/
theorem ucol_free_nonneg_coupling_global_collapse
    {r G : ℕ} (hG : 2 ≤ G)
    (G_Ψ G_inv : Matrix (Fin r) (Fin r) ℝ)
    (hleft_inv : G_inv * G_Ψ = 1) (hright_inv : G_Ψ * G_inv = 1)
    (hG_nonneg : ∀ j k, 0 ≤ G_Ψ j k) (hG_diag : ∀ j, 0 < G_Ψ j j)
    (v : (Fin r → ℝ) → (Fin r → ℝ)) (hv_pos : ∀ ζ k, 0 < v ζ k)
    (z : ℝ → (Fin r → ℝ))
    (hz_ode : ∀ t j, HasDerivAt (fun s => z s j) (kappaG G * G_Ψ.mulVec (v (z t)) j) t) :
    (∀ t : ℝ, 0 ≤ t → ∀ j : Fin r,
      z 0 j + kappaG G * G_Ψ j j *
        (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) ≤ z t j ∧
      z 0 j ≤ z t j) ∧
    (∀ j : Fin r,
      Filter.Tendsto (fun t => decoupledCoord G G_inv z t j) Filter.atTop Filter.atTop →
        Filter.Tendsto (fun t => z t j) Filter.atTop Filter.atTop) ∧
    ((∀ (j : Fin r) (B : ℝ), ∃ δ_B : ℝ, 0 < δ_B ∧
        ∀ ζ : Fin r → ℝ, z 0 j ≤ ζ j → ζ j ≤ B → δ_B ≤ v ζ j) →
      ∀ j : Fin r, Filter.Tendsto (fun t => z t j) Filter.atTop Filter.atTop) := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  obtain ⟨hrecon, _hw_deriv, hw_mono⟩ :=
    inv_coupled_coord_velocity hG G_Ψ G_inv hleft_inv hright_inv v hv_pos z hz_ode
  have hlb : ∀ t : ℝ, 0 ≤ t → ∀ j : Fin r,
      z 0 j + kappaG G * G_Ψ j j *
        (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) ≤ z t j ∧
      z 0 j ≤ z t j := by
    intro t ht j
    have hw_ge : ∀ k : Fin r, 0 ≤ decoupledCoord G G_inv z t k - decoupledCoord G G_inv z 0 k := by
      intro k
      rcases eq_or_lt_of_le ht with rfl | ht_pos
      · simp
      · linarith [hw_mono k ht_pos]
    have hdiff : z t j - z 0 j =
        kappaG G * ∑ k : Fin r, G_Ψ j k *
          (decoupledCoord G G_inv z t k - decoupledCoord G G_inv z 0 k) := by
      rw [hrecon t j, hrecon 0 j, matrix_mulVec_apply, matrix_mulVec_apply,
        ← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      refine Finset.sum_congr rfl (fun k _ => by ring)
    have hsingle : G_Ψ j j * (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) ≤
        ∑ k : Fin r, G_Ψ j k *
          (decoupledCoord G G_inv z t k - decoupledCoord G G_inv z 0 k) :=
      Finset.single_le_sum (fun k _ => mul_nonneg (hG_nonneg j k) (hw_ge k)) (Finset.mem_univ j)
    have hstep1 : z 0 j + kappaG G * G_Ψ j j *
        (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) ≤ z t j := by
      have := mul_le_mul_of_nonneg_left hsingle (le_of_lt hκ_pos)
      linarith
    have hstep2 : 0 ≤ kappaG G * G_Ψ j j *
        (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) :=
      mul_nonneg (mul_nonneg (le_of_lt hκ_pos) (le_of_lt (hG_diag j))) (hw_ge j)
    exact ⟨hstep1, by linarith⟩
  refine ⟨hlb, fun j hw_tend => ?_, fun hv_box j => ?_⟩
  · rw [Filter.tendsto_atTop_atTop] at hw_tend ⊢
    intro M
    let c_j := kappaG G * G_Ψ j j
    have hc_j : 0 < c_j := mul_pos hκ_pos (hG_diag j)
    obtain ⟨T₀, hT₀⟩ := hw_tend (decoupledCoord G G_inv z 0 j + (M - z 0 j) / c_j)
    refine ⟨max 0 T₀, fun t ht => ?_⟩
    have ht0 : 0 ≤ t := le_trans (le_max_left 0 T₀) ht
    have htT : T₀ ≤ t := le_trans (le_max_right 0 T₀) ht
    have h1 := (hlb t ht0 j).1
    have h2 := hT₀ t htT
    have h3 : M - z 0 j ≤ c_j * (decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j) := by
      have hsub : (M - z 0 j) / c_j ≤
          decoupledCoord G G_inv z t j - decoupledCoord G G_inv z 0 j := by linarith
      rwa [div_le_iff₀ hc_j, mul_comm] at hsub
    dsimp [c_j] at h3
    linarith
  · rw [Filter.tendsto_atTop_atTop]
    intro B
    obtain ⟨δ_B, hδ_pos, hδ_B⟩ := hv_box j B
    let δ_z := kappaG G * G_Ψ j j * δ_B
    have hδz_pos : 0 < δ_z := mul_pos (mul_pos hκ_pos (hG_diag j)) hδ_pos
    obtain ⟨T', _hT'0, hT'⟩ := eventually_ge_of_deriv_ge_below (T := 0) (B := B) (δ := δ_z)
      (fun t => hz_ode t j) hδz_pos (fun t ht hzt_le => by
        have hzt_ge := (hlb t ht j).2
        have hvj_ge : δ_B ≤ v (z t) j := hδ_B (z t) hzt_ge hzt_le
        have hsingle : G_Ψ j j * v (z t) j ≤ G_Ψ.mulVec (v (z t)) j := by
          rw [matrix_mulVec_apply]
          exact Finset.single_le_sum
            (fun k _ => mul_nonneg (hG_nonneg j k) (le_of_lt (hv_pos (z t) k)))
            (Finset.mem_univ j)
        calc
          δ_z = kappaG G * (G_Ψ j j * δ_B) := by dsimp [δ_z]; ring
          _ ≤ kappaG G * (G_Ψ j j * v (z t) j) :=
              mul_le_mul_of_nonneg_left
                (mul_le_mul_of_nonneg_left hvj_ge (le_of_lt (hG_diag j))) (le_of_lt hκ_pos)
          _ ≤ kappaG G * G_Ψ.mulVec (v (z t)) j :=
              mul_le_mul_of_nonneg_left hsingle (le_of_lt hκ_pos))
    exact ⟨T', hT'⟩

/-- Explicit `2 × 2` inverse matrix of `M` when `M 0 0 * M 1 1 - M 0 1 * M 1 0 ≠ 0`. -/
noncomputable def inv2x2 (M : Matrix (Fin 2) (Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  let det := M 0 0 * M 1 1 - M 0 1 * M 1 0
  fun i j =>
    (1 / det) *
      (if i = 0 then (if j = 0 then M 1 1 else -M 0 1)
       else (if j = 0 then -M 1 0 else M 0 0))

lemma inv2x2_mul_self (M : Matrix (Fin 2) (Fin 2) ℝ)
    (hdet : M 0 0 * M 1 1 - M 0 1 * M 1 0 ≠ 0) :
    inv2x2 M * M = 1 ∧ M * inv2x2 M = 1 := by
  have h01 : (0 : Fin 2) ≠ 1 := by decide
  have h10 : (1 : Fin 2) ≠ 0 := by decide
  have hcancel : (1 / (M 0 0 * M 1 1 - M 0 1 * M 1 0)) *
      (M 0 0 * M 1 1 - M 0 1 * M 1 0) = 1 := one_div_mul_cancel hdet
  constructor
  · ext i j
    rw [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]
    fin_cases i <;> fin_cases j <;>
      simp only [inv2x2, Fin.zero_eta, Fin.mk_one, Fin.isValue, ↓reduceIte, h01, h10]
    · exact Eq.trans (by ring) hcancel
    · ring
    · ring
    · exact Eq.trans (by ring) hcancel
  · ext i j
    rw [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]
    fin_cases i <;> fin_cases j <;>
      simp only [inv2x2, Fin.zero_eta, Fin.mk_one, Fin.isValue, ↓reduceIte, h01, h10]
    · exact Eq.trans (by ring) hcancel
    · ring
    · ring
    · exact Eq.trans (by ring) hcancel

/-- **Theorem 31.13(b)(ii) (`r = 2` Strict Diagonal Dominance `|(G_Ψ)_{0 1}| < min((G_Ψ)_{0 0}, (G_Ψ)_{1 1})`
Full-Space `𝒰_col`-Free Global Collapse Theorem)**:
Suppose `r = 2`, `G ≥ 2`, `G_Ψ` is symmetric (`G_Ψ 1 0 = G_Ψ 0 1`) and strictly diagonally dominant
`|G_Ψ 0 1| < min (G_Ψ 0 0) (G_Ψ 1 1)` (allowing negative feature correlation `G_Ψ 0 1 < 0`!),
and the decoupled surrogate potential derivatives `v_0, v_1` satisfy the two-sided hyperbolic decay
bounds `c_- e^{-|u|/2} ≤ v_k(ζ) ≤ C_+ e^{-|u|/2}` (`u = ζ_k`, `0 < c_- ≤ C_+`).
Then starting from **every** initial condition `z(0) ∈ ℝ^2` (even when `θ(0) ∉ 𝒰_col`!):
1. `G_Ψ` is automatically invertible and decoupled coordinates `w(t) = (κ_G G_Ψ)⁻¹ z(t)` satisfy
   `ẇ_k(t) = v_k(z(t)) > 0`;
2. Both coordinates possess global uniform lower bounds `∃ B₀ B₁, ∀ t ≥ 0, B₀ ≤ z(t)_0 ∧ B₁ ≤ z(t)_1`;
3. Both coordinates diverge unconditionally to `+∞`:
   `Filter.Tendsto (fun t => z t 0) Filter.atTop Filter.atTop ∧ Filter.Tendsto (fun t => z t 1) Filter.atTop Filter.atTop`. -/
theorem ucol_free_dim2_diag_dominant_global_collapse
    {G : ℕ} (hG : 2 ≤ G)
    (G_Ψ : Matrix (Fin 2) (Fin 2) ℝ)
    (hsym : G_Ψ 1 0 = G_Ψ 0 1)
    (hdom : |G_Ψ 0 1| < min (G_Ψ 0 0) (G_Ψ 1 1))
    (v : (Fin 2 → ℝ) → (Fin 2 → ℝ))
    {c_minus C_plus : ℝ} (hc_pos : 0 < c_minus) (hC_ge : c_minus ≤ C_plus)
    (hv_bounds : ∀ (ζ : Fin 2 → ℝ) (k : Fin 2),
      c_minus * Real.exp (-|ζ k| / 2) ≤ v ζ k ∧
        v ζ k ≤ C_plus * Real.exp (-|ζ k| / 2))
    (z : ℝ → (Fin 2 → ℝ))
    (hz_ode : ∀ t j, HasDerivAt (fun s => z s j) (kappaG G * G_Ψ.mulVec (v (z t)) j) t) :
    (∀ t k, HasDerivAt (fun s => decoupledCoord G (inv2x2 G_Ψ) z s k) (v (z t) k) t) ∧
    (∃ B₀ B₁ : ℝ, ∀ t : ℝ, 0 ≤ t → B₀ ≤ z t 0 ∧ B₁ ≤ z t 1) ∧
    Filter.Tendsto (fun t => z t 0) Filter.atTop Filter.atTop ∧
    Filter.Tendsto (fun t => z t 1) Filter.atTop Filter.atTop := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hC_pos : 0 < C_plus := lt_of_lt_of_le hc_pos hC_ge
  let g00 := G_Ψ 0 0
  let g11 := G_Ψ 1 1
  let g01 := G_Ψ 0 1
  have habs_lt0 : |g01| < g00 := lt_of_lt_of_le hdom (min_le_left _ _)
  have habs_lt1 : |g01| < g11 := lt_of_lt_of_le hdom (min_le_right _ _)
  have hg00_pos : 0 < g00 := lt_of_le_of_lt (abs_nonneg g01) habs_lt0
  have hg11_pos : 0 < g11 := lt_of_le_of_lt (abs_nonneg g01) habs_lt1
  have hg01_bounds := abs_lt.mp habs_lt0
  have hg11_bounds := abs_lt.mp habs_lt1
  have hsum0_pos : 0 < g00 + g01 := by linarith
  have hsum1_pos : 0 < g11 + g01 := by linarith
  have hdet_pos : 0 < G_Ψ 0 0 * G_Ψ 1 1 - G_Ψ 0 1 * G_Ψ 1 0 := by
    rw [hsym]
    have hmul : |g01| * |g01| < g00 * g11 :=
      mul_lt_mul'' habs_lt0 habs_lt1 (abs_nonneg _) (abs_nonneg _)
    have hsq_eq : |g01| * |g01| = g01 * g01 := by
      have := sq_abs g01
      linarith [sq (|g01|), sq g01]
    dsimp [g00, g11, g01] at hmul hsq_eq
    linarith
  have hinv := inv2x2_mul_self G_Ψ (ne_of_gt hdet_pos)
  have hv_pos : ∀ ζ k, 0 < v ζ k := fun ζ k =>
    lt_of_lt_of_le (mul_pos hc_pos (Real.exp_pos _)) (hv_bounds ζ k).1
  obtain ⟨hrecon, hw_deriv, hw_mono⟩ :=
    inv_coupled_coord_velocity hG G_Ψ (inv2x2 G_Ψ) hinv.1 hinv.2 v hv_pos z hz_ode
  let w := decoupledCoord G (inv2x2 G_Ψ) z
  have hw_ge0 : ∀ t : ℝ, 0 ≤ t → ∀ k : Fin 2, 0 ≤ w t k - w 0 k := by
    intro t ht k
    rcases eq_or_lt_of_le ht with rfl | ht_pos
    · simp
    · linarith [hw_mono k ht_pos]
  -- Step 1: Sum coordinate `S(t) = z_0(t) + z_1(t)` satisfies `S(t) → +∞` unconditionally
  let S : ℝ → ℝ := fun t => z t 0 + z t 1
  let S' : ℝ → ℝ := fun t =>
    kappaG G * ((g00 + g01) * v (z t) 0 + (g11 + g01) * v (z t) 1)
  have hS_deriv : ∀ t : ℝ, HasDerivAt S (S' t) t := by
    intro t
    have hd := (hz_ode t 0).add (hz_ode t 1)
    convert hd using 1
    dsimp [S', g00, g11, g01]
    rw [matrix_mulVec_apply, matrix_mulVec_apply, Fin.sum_univ_two, Fin.sum_univ_two, hsym]
    ring
  have hS_recon_diff : ∀ t : ℝ,
      S t - S 0 = kappaG G * (g00 + g01) * (w t 0 - w 0 0) +
        kappaG G * (g11 + g01) * (w t 1 - w 0 1) := by
    intro t
    dsimp [S, w]
    rw [hrecon t 0, hrecon t 1, hrecon 0 0, hrecon 0 1,
      matrix_mulVec_apply, matrix_mulVec_apply, matrix_mulVec_apply, matrix_mulVec_apply,
      Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two, hsym]
    dsimp [g00, g11, g01]
    ring
  have hS_tendsto : Filter.Tendsto S Filter.atTop Filter.atTop := by
    rw [Filter.tendsto_atTop_atTop]
    intro M
    let γ0 := kappaG G * (g00 + g01)
    let γ1 := kappaG G * (g11 + g01)
    have hγ0 : 0 < γ0 := mul_pos hκ_pos hsum0_pos
    have hγ1 : 0 < γ1 := mul_pos hκ_pos hsum1_pos
    let ΔM := max 0 (M - S 0)
    let R_box := |z 0 0| + kappaG G * g00 * (ΔM / γ0) + kappaG G * |g01| * (ΔM / γ1)
    let δ_S := γ0 * c_minus * Real.exp (-R_box / 2)
    have hδS_pos : 0 < δ_S := by positivity
    obtain ⟨T', _hT'0, hT'⟩ := eventually_ge_of_deriv_ge_below (T := 0) (B := M) (δ := δ_S)
      hS_deriv hδS_pos (fun t ht hSt_le => by
        have hw0_diff := hw_ge0 t ht 0
        have hw1_diff := hw_ge0 t ht 1
        have hS_diff := hS_recon_diff t
        have hSt_sub : S t - S 0 ≤ ΔM := le_trans (by linarith) (le_max_right 0 (M - S 0))
        have hw0_ub : w t 0 - w 0 0 ≤ ΔM / γ0 := by
          rw [le_div_iff₀ hγ0]
          have hterm1 : 0 ≤ γ1 * (w t 1 - w 0 1) := mul_nonneg (le_of_lt hγ1) hw1_diff
          dsimp [γ0, γ1] at hterm1 ⊢
          linarith
        have hw1_ub : w t 1 - w 0 1 ≤ ΔM / γ1 := by
          rw [le_div_iff₀ hγ1]
          have hterm0 : 0 ≤ γ0 * (w t 0 - w 0 0) := mul_nonneg (le_of_lt hγ0) hw0_diff
          dsimp [γ0, γ1] at hterm0 ⊢
          linarith
        have hz0_abs : |z t 0| ≤ R_box := by
          have hz0_diff : z t 0 = z 0 0 + kappaG G * g00 * (w t 0 - w 0 0) +
              kappaG G * g01 * (w t 1 - w 0 1) := by
            dsimp [w]
            rw [hrecon t 0, hrecon 0 0, matrix_mulVec_apply, matrix_mulVec_apply,
              Fin.sum_univ_two, Fin.sum_univ_two]
            dsimp [g00, g01]
            ring
          rw [hz0_diff]
          have htri1 := abs_add_le (z 0 0 + kappaG G * g00 * (w t 0 - w 0 0))
            (kappaG G * g01 * (w t 1 - w 0 1))
          have htri2 := abs_add_le (z 0 0) (kappaG G * g00 * (w t 0 - w 0 0))
          have ha1 : |kappaG G * g00 * (w t 0 - w 0 0)| ≤ kappaG G * g00 * (ΔM / γ0) := by
            rw [abs_of_nonneg (by positivity)]
            exact mul_le_mul_of_nonneg_left hw0_ub (by positivity)
          have ha2 : |kappaG G * g01 * (w t 1 - w 0 1)| ≤ kappaG G * |g01| * (ΔM / γ1) := by
            rw [abs_mul, abs_mul, abs_of_pos hκ_pos, abs_of_nonneg hw1_diff]
            exact mul_le_mul_of_nonneg_left hw1_ub (by positivity)
          dsimp [R_box]
          linarith
        have hv0_lb : c_minus * Real.exp (-R_box / 2) ≤ v (z t) 0 := by
          refine le_trans ?_ (hv_bounds (z t) 0).1
          refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (le_of_lt hc_pos)
          linarith
        have hv1_pos : 0 < (g11 + g01) * v (z t) 1 := mul_pos hsum1_pos (hv_pos (z t) 1)
        dsimp [S', δ_S, γ0]
        nlinarith)
    exact ⟨T', hT'⟩
  -- Step 2: Symmetric single-coordinate lower-bound & divergence proof
  have hcoord_div_and_lb : ∀ (idx other : Fin 2),
      0 < G_Ψ idx idx →
      (∀ t : ℝ, z t idx + z t other = S t) →
      (∀ t : ℝ, HasDerivAt (fun s => z s idx)
        (kappaG G * (G_Ψ idx idx * v (z t) idx + g01 * v (z t) other)) t) →
      (∃ B_idx : ℝ, ∀ t : ℝ, 0 ≤ t → B_idx ≤ z t idx) ∧
        Filter.Tendsto (fun t => z t idx) Filter.atTop Filter.atTop := by
    intro idx other hG_ii_pos hS_split hz_idx_deriv
    have hvel_dom : ∀ H : ℝ, 0 ≤ H →
        ∃ S_thresh : ℝ, ∀ t : ℝ, S_thresh ≤ S t → z t idx ≤ H →
          (1 / 2 : ℝ) * kappaG G * G_Ψ idx idx * v (z t) idx ≤
            kappaG G * (G_Ψ idx idx * v (z t) idx + g01 * v (z t) other) := by
      intro H _hH0
      let K_ratio : ℝ := 2 * (|g01| + 1) * C_plus / (G_Ψ idx idx * c_minus)
      have hK_pos : 0 < K_ratio := by positivity
      refine ⟨max (2 * H + 1) (2 * H + 2 * Real.log K_ratio), fun t hSt hz_le => ?_⟩
      have hSt1 : 2 * H + 1 ≤ S t := le_trans (le_max_left _ _) hSt
      have hSt2 : 2 * H + 2 * Real.log K_ratio ≤ S t := le_trans (le_max_right _ _) hSt
      have hother_pos : 0 < z t other := by
        have := hS_split t
        linarith
      have habs_diff : |z t idx| - |z t other| ≤ -(S t - 2 * H) := by
        rw [abs_of_pos hother_pos]
        have hsplit := hS_split t
        by_cases hz_nonneg : 0 ≤ z t idx
        · rw [abs_of_nonneg hz_nonneg]
          linarith
        · rw [abs_of_neg (lt_of_not_ge hz_nonneg)]
          linarith
      have hexp_decay : Real.exp ((|z t idx| - |z t other|) / 2) ≤ 1 / K_ratio := by
        have h1 : (|z t idx| - |z t other|) / 2 ≤ -Real.log K_ratio := by linarith
        have h2 : -Real.log K_ratio = Real.log (1 / K_ratio) := by
          rw [one_div, Real.log_inv]
        rw [h2] at h1
        calc
          Real.exp ((|z t idx| - |z t other|) / 2) ≤ Real.exp (Real.log (1 / K_ratio)) :=
            Real.exp_le_exp.mpr h1
          _ = 1 / K_ratio := Real.exp_log (div_pos zero_lt_one hK_pos)
      have hoff_ub : |g01| * v (z t) other ≤ (1 / 2 : ℝ) * G_Ψ idx idx * v (z t) idx := by
        have hv_other_ub := (hv_bounds (z t) other).2
        have hv_idx_lb := (hv_bounds (z t) idx).1
        have hexp_split : Real.exp (-|z t other| / 2) =
            Real.exp (-|z t idx| / 2) * Real.exp ((|z t idx| - |z t other|) / 2) := by
          rw [← Real.exp_add]
          congr 1
          ring
        calc
          |g01| * v (z t) other
            ≤ |g01| * (C_plus * Real.exp (-|z t other| / 2)) :=
                mul_le_mul_of_nonneg_left hv_other_ub (abs_nonneg _)
          _ = (|g01| * C_plus * Real.exp ((|z t idx| - |z t other|) / 2)) *
                Real.exp (-|z t idx| / 2) := by
                rw [hexp_split]; ring
          _ ≤ (|g01| * C_plus * (1 / K_ratio)) * Real.exp (-|z t idx| / 2) :=
                mul_le_mul_of_nonneg_right
                  (mul_le_mul_of_nonneg_left hexp_decay (by positivity))
                  (le_of_lt (Real.exp_pos _))
          _ ≤ ((1 / 2 : ℝ) * G_Ψ idx idx * c_minus) * Real.exp (-|z t idx| / 2) := by
                refine mul_le_mul_of_nonneg_right ?_ (le_of_lt (Real.exp_pos _))
                dsimp [K_ratio]
                have hg1_pos : 0 < |g01| + 1 := by positivity
                have hfrac : |g01| * C_plus *
                    (1 / (2 * (|g01| + 1) * C_plus / (G_Ψ idx idx * c_minus))) =
                    ((1 / 2 : ℝ) * G_Ψ idx idx * c_minus) * (|g01| / (|g01| + 1)) := by
                  field_simp [ne_of_gt hg1_pos, ne_of_gt hC_pos,
                    ne_of_gt hG_ii_pos, ne_of_gt hc_pos]
                rw [hfrac]
                have hle1 : |g01| / (|g01| + 1) ≤ 1 :=
                  (div_le_one hg1_pos).mpr (by linarith)
                nlinarith [mul_pos hG_ii_pos hc_pos]
          _ = (1 / 2 : ℝ) * G_Ψ idx idx * (c_minus * Real.exp (-|z t idx| / 2)) := by ring
          _ ≤ (1 / 2 : ℝ) * G_Ψ idx idx * v (z t) idx :=
                mul_le_mul_of_nonneg_left hv_idx_lb (by positivity)
      have hg_neg : -(|g01| * v (z t) other) ≤ g01 * v (z t) other := by
        have := neg_abs_le g01
        have hm := mul_le_mul_of_nonneg_right this (le_of_lt (hv_pos (z t) other))
        linarith
      nlinarith
    obtain ⟨S_thresh0, hdom0⟩ := hvel_dom 0 le_rfl
    obtain ⟨T₀_raw, hT₀_raw⟩ := (Filter.tendsto_atTop_atTop.mp hS_tendsto) S_thresh0
    let T₀ : ℝ := max 0 T₀_raw
    have hT₀_nonneg : 0 ≤ T₀ := le_max_left _ _
    have hS_ge_T₀ : ∀ t : ℝ, T₀ ≤ t → S_thresh0 ≤ S t :=
      fun t ht => hT₀_raw t (le_trans (le_max_right 0 T₀_raw) ht)
    let B_tail : ℝ := min 0 (z T₀ idx)
    have htail_lb : ∀ t : ℝ, T₀ ≤ t → B_tail ≤ z t idx := by
      refine barrier_ge_of_deriv_pos_below hz_idx_deriv (min_le_right 0 (z T₀ idx))
        (fun t ht hz_le => ?_)
      have hz_le0 : z t idx ≤ 0 := le_trans hz_le (min_le_left 0 (z T₀ idx))
      have hdom_t := hdom0 t (hS_ge_T₀ t ht) hz_le0
      have hpos_lhs : 0 < (1 / 2 : ℝ) * kappaG G * G_Ψ idx idx * v (z t) idx := by
        have := hv_pos (z t) idx
        positivity
      linarith
    have hcont_idx : Continuous (fun s => z s idx) :=
      continuous_iff_continuousAt.mpr (fun t => (hz_idx_deriv t).continuousAt)
    obtain ⟨t_min, _ht_min_mem, ht_min⟩ :=
      isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr hT₀_nonneg) hcont_idx.continuousOn
    let B_idx : ℝ := min (z t_min idx) B_tail
    have hglobal_lb : ∀ t : ℝ, 0 ≤ t → B_idx ≤ z t idx := by
      intro t ht0
      by_cases htT : t ≤ T₀
      · exact le_trans (min_le_left _ _) (ht_min ⟨ht0, htT⟩)
      · exact le_trans (min_le_right _ _) (htail_lb t (le_of_not_ge htT))
    refine ⟨⟨B_idx, hglobal_lb⟩, ?_⟩
    rw [Filter.tendsto_atTop_atTop]
    intro M_target
    let H : ℝ := max 0 M_target
    have hH0 : 0 ≤ H := le_max_left _ _
    obtain ⟨S_threshH, hdomH⟩ := hvel_dom H hH0
    obtain ⟨TH_raw, hTH_raw⟩ := (Filter.tendsto_atTop_atTop.mp hS_tendsto) S_threshH
    let TH : ℝ := max 0 TH_raw
    have hTH_nonneg : 0 ≤ TH := le_max_left _ _
    let R_idx : ℝ := max (|B_idx|) H
    let δ_H : ℝ := (1 / 2 : ℝ) * kappaG G * G_Ψ idx idx * (c_minus * Real.exp (-R_idx / 2))
    have hδH_pos : 0 < δ_H := by positivity
    obtain ⟨T', _hT', hge_H⟩ := eventually_ge_of_deriv_ge_below (T := TH) (B := H) (δ := δ_H)
      hz_idx_deriv hδH_pos (fun t ht hz_le => by
        have ht0 : 0 ≤ t := le_trans hTH_nonneg ht
        have hS_ge : S_threshH ≤ S t := hTH_raw t (le_trans (le_max_right 0 TH_raw) ht)
        have hdom_t := hdomH t hS_ge hz_le
        have hz_ge : B_idx ≤ z t idx := hglobal_lb t ht0
        have habs_le : |z t idx| ≤ R_idx := by
          rw [abs_le]
          refine ⟨?_, le_trans hz_le (le_max_right _ _)⟩
          have : -|B_idx| ≤ B_idx := neg_abs_le B_idx
          have : -R_idx ≤ -|B_idx| := neg_le_neg (le_max_left _ _)
          linarith
        have hv_lb : c_minus * Real.exp (-R_idx / 2) ≤ v (z t) idx := by
          refine le_trans ?_ (hv_bounds (z t) idx).1
          refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (le_of_lt hc_pos)
          linarith
        have hstep : δ_H ≤ (1 / 2 : ℝ) * kappaG G * G_Ψ idx idx * v (z t) idx := by
          dsimp [δ_H]
          have := mul_le_mul_of_nonneg_left hv_lb
            (by positivity : 0 ≤ (1 / 2 : ℝ) * kappaG G * G_Ψ idx idx)
          linarith
        exact le_trans hstep hdom_t)
    exact ⟨T', fun t ht => le_trans (le_max_right 0 M_target) (hge_H t ht)⟩
  have hd0 : ∀ t : ℝ, HasDerivAt (fun s => z s 0)
      (kappaG G * (G_Ψ 0 0 * v (z t) 0 + g01 * v (z t) 1)) t := by
    intro t
    convert hz_ode t 0 using 1
    rw [matrix_mulVec_apply, Fin.sum_univ_two]
  have hd1 : ∀ t : ℝ, HasDerivAt (fun s => z s 1)
      (kappaG G * (G_Ψ 1 1 * v (z t) 1 + g01 * v (z t) 0)) t := by
    intro t
    convert hz_ode t 1 using 1
    rw [matrix_mulVec_apply, Fin.sum_univ_two, hsym]
    ring
  obtain ⟨⟨B₀, hB₀⟩, htend0⟩ :=
    hcoord_div_and_lb 0 1 hg00_pos (fun _ => rfl) hd0
  obtain ⟨⟨B₁, hB₁⟩, htend1⟩ :=
    hcoord_div_and_lb 1 0 hg11_pos (fun t => add_comm (z t 1) (z t 0)) hd1
  exact ⟨hw_deriv, ⟨B₀, B₁, fun t ht => ⟨hB₀ t ht, hB₁ t ht⟩⟩, htend0, htend1⟩

end RKHSAndBinaryCollapse

end GRPO.AprioriAssumptions

end
