module

public import GRPO.Prelude
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.InnerProductSpace.LinearMap
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
public import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-!
# Pillar 1A: The GRPO Sign Law, Dynamical Trichotomy, and Measure-Operator MDP Reductions

This module provides a 100% machine-checked, `sorry`-free formalization of Pillar 1A of
`grpo-convergence-dynamics`:
1. Group-baseline centering and drift identities (`proof/11` Lemma 11.1, `proof/21` Theorem 21.1(1));
2. Tabular and general PSD-preconditioned sign-law quadratic forms: equal-scale safety,
   `K = 2` exact threshold and `|A| = 2` mirror defect law, `K = 3, |A| = 3` `120°` exact
   anti-learning certificate, and the general equiangular pool closed-form formula
   (`proof/11` Lemma 11.2, Theorems 11.3 & 11.5, Corollary 11.6; `proof/21` Theorem 21.1);
3. Dynamical trichotomy, discrete two-term Euler bounds, noise-floor absorption, PL / gradient
   domination upgrade, and strict non-stagnation separation `Q^P = 0` with `F ≠ 0` and `∇J ≠ 0`
   (`proof/11` Theorem 11.4, `proof/24` Theorem 24.1);
4. Measure-operator sign law on general probability spaces `(Q, μ)` with universal Bochner
   covariance decomposition, outcome-reward MDP transition-kernel log-derivative cancellation,
   martingale-difference score orthogonality, and bounded-reward (`|r| ≤ 1`) discounted MDP
   long-horizon value-amplification anti-learning certificate (`proof/29` Theorems 29.1–29.4).
-/

@[expose] public section

namespace GRPO.SignLaw

open scoped BigOperators
open MeasureTheory

/-! ## Section 1: Group-Baseline Centering and Expectation Drift Identities -/

/-- Sample group mean `R̄ = (1 / G) ∑_j R_j`. -/
noncomputable def groupMean {G : ℕ} (R : Fin G → ℝ) : ℝ :=
  (∑ j : Fin G, R j) / (G : ℝ)

/-- Leave-one-out sample mean `R̄_{-i} = (1 / (G - 1)) ∑_{j ≠ i} R_j`. -/
noncomputable def leaveOneOutMean {G : ℕ} (R : Fin G → ℝ) (i : Fin G) : ℝ :=
  (∑ j ∈ Finset.univ.erase i, R j) / ((G : ℝ) - 1)

/-- Exact leave-one-out baseline centering identity (`proof/11` Lemma 11.1):
`R_i - R̄ = (1 - 1/G) (R_i - R̄_{-i})` for all `G ≥ 2`. -/
theorem group_baseline_centering_identity {G : ℕ} (hG : 2 ≤ G) (R : Fin G → ℝ) (i : Fin G) :
    R i - groupMean R = kappaG G * (R i - leaveOneOutMean R i) := by
  unfold groupMean leaveOneOutMean kappaG
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hG1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt hG_pos
  have hG1_ne : (G : ℝ) - 1 ≠ 0 := ne_of_gt hG1_pos
  have hsum : ∑ j : Fin G, R j = R i + ∑ j ∈ Finset.univ.erase i, R j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  rw [hsum]
  field_simp [hG_ne, hG1_ne]
  ring

/-- Pairwise difference expansion of group centering:
`R_i - R̄ = (1 / G) ∑_{j ≠ i} (R_i - R_j)`. -/
theorem group_centered_eq_sum_erase {G : ℕ} (hG : 1 ≤ G) (R : Fin G → ℝ) (i : Fin G) :
    R i - groupMean R =
      (1 / (G : ℝ)) * ∑ j ∈ Finset.univ.erase i, (R i - R j) := by
  unfold groupMean
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt hG_pos
  have hcard : ((Finset.univ.erase i).card : ℝ) = (G : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
    rw [Nat.cast_sub hG, Nat.cast_one]
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, hcard]
  have hsum : ∑ j : Fin G, R j = R i + ∑ j ∈ Finset.univ.erase i, R j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  rw [hsum]
  field_simp [hG_ne]
  ring

/-- Abstract bilinear/linear expectation version of the group-baseline drift identity
(`proof/11` Lemma 11.1, `proof/21` Theorem 21.1(1)): for any linear expectation operator `E_op`
on group sample functions `(Ω → E)` under which each sample satisfies the REINFORCE identity
`E_op (R_i • S_i) = gradJq` and leave-one-out independence with zero-mean score
`E_op (R̄_{-i} • S_i) = 0`, the group gradient estimator has exact drift `(κ_G * w_q) • gradJq`. -/
theorem abstract_group_drift_identity
    {Ω E : Type*} [AddCommGroup E] [Module ℝ E]
    {G : ℕ} (hG : 2 ≤ G) (wq : ℝ)
    (E_op : (Ω → E) →ₗ[ℝ] E)
    (R : Ω → Fin G → ℝ) (S : Ω → Fin G → E) (gradJq : E)
    (h_reinforce : ∀ i : Fin G, E_op (fun ω => (R ω i) • (S ω i)) = gradJq)
    (h_loo_zero : ∀ i : Fin G, E_op (fun ω => (leaveOneOutMean (R ω) i) • (S ω i)) = 0) :
    E_op (fun ω => (wq / (G : ℝ)) • ∑ i : Fin G, (R ω i - groupMean (R ω)) • S ω i) =
      (kappaG G * wq) • gradJq := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt hG_pos
  have hfun :
      (fun ω => (wq / (G : ℝ)) • ∑ i : Fin G, (R ω i - groupMean (R ω)) • S ω i) =
      (wq / (G : ℝ)) • ∑ i : Fin G, kappaG G •
        ((fun ω => (R ω i) • (S ω i)) - (fun ω => (leaveOneOutMean (R ω) i) • (S ω i))) := by
    funext ω
    simp only [Pi.smul_apply, Finset.sum_apply, Pi.sub_apply]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [group_baseline_centering_identity hG (R ω) i, mul_smul, sub_smul]
  rw [hfun, map_smul, map_sum]
  simp_rw [map_smul, map_sub, h_reinforce, h_loo_zero, sub_zero]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, smul_smul]
  congr 1
  field_simp [hG_ne]

/-- Concrete group gradient estimator `g_q(ω) = (w_q / G) ∑_{i=1}^G (R_i - R̄) S(ω_i)` on
`G`-tuples `ω : Fin G → Fin A`. -/
noncomputable def groupEstimator {A G : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    (wq : ℝ) (r : Fin A → ℝ) (S : Fin A → E) (ω : Fin G → Fin A) : E :=
  (wq / (G : ℝ)) • ∑ i : Fin G, (r (ω i) - groupMean (fun j => r (ω j))) • S (ω i)

/-- Equivalence splitting `Fin G → Fin A` into coordinate `i` and `{j // j ≠ i} → Fin A`. -/
def splitCoordEquiv {A G : ℕ} (i : Fin G) :
    (Fin G → Fin A) ≃ Fin A × ({j : Fin G // j ≠ i} → Fin A) where
  toFun ω := (ω i, fun j => ω j.1)
  invFun p j := if h : j = i then p.1 else p.2 ⟨j, h⟩
  left_inv ω := by
    funext j
    dsimp only
    by_cases h : j = i
    · subst h; simp
    · simp [h]
  right_inv := fun ⟨a, g⟩ => by
    apply Prod.ext
    · simp
    · funext j; simp [j.2]

/-- Product factorization along coordinate `i`. -/
lemma prod_splitCoord {A G : ℕ} (π : Fin A → ℝ) (i : Fin G) (ω : Fin G → Fin A) :
    ∏ j : Fin G, π (ω j) = π (ω i) * ∏ j : {j : Fin G // j ≠ i}, π (ω j.1) := by
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  congr 1
  refine Finset.prod_bij (fun j hj => ⟨j, (Finset.mem_erase.mp hj).1⟩) ?_ ?_ ?_ ?_
  · intro j _; exact Finset.mem_univ _
  · intro j₁ _ j₂ _ h; exact congrArg Subtype.val h
  · intro j _; exact ⟨j.1, Finset.mem_erase.mpr ⟨j.2, Finset.mem_univ _⟩, rfl⟩
  · intro _ _; rfl

/-- Helper marginalization lemma on `Fin G → Fin A`: summing `(∏_j π(ω_j)) • f(ω_i)` over all
tuples `ω` isolates coordinate `i` when `∑_a π_a = 1`. -/
lemma iid_marginal_single {A G : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    {π : Fin A → ℝ} (hπ : ∑ a : Fin A, π a = 1) (f : Fin A → E) (i : Fin G) :
    ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • f (ω i) = ∑ a : Fin A, π a • f a := by
  have heq :
      ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • f (ω i) =
        ∑ p : Fin A × ({j : Fin G // j ≠ i} → Fin A),
          (π p.1 * ∏ j : {j : Fin G // j ≠ i}, π (p.2 j)) • f p.1 := by
    refine Fintype.sum_equiv (splitCoordEquiv i)
      (fun ω => (∏ j : Fin G, π (ω j)) • f (ω i))
      (fun p => (π p.1 * ∏ j : {j : Fin G // j ≠ i}, π (p.2 j)) • f p.1) fun ω => ?_
    rw [prod_splitCoord π i ω]
    rfl
  rw [heq, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  have hrest : ∑ rest : {j : Fin G // j ≠ i} → Fin A,
      (∏ j : {j : Fin G // j ≠ i}, π (rest j)) = 1 := by
    rw [← Fintype.prod_sum]
    simp [hπ]
  calc
    ∑ rest : {j : Fin G // j ≠ i} → Fin A,
        (π a * ∏ j : {j : Fin G // j ≠ i}, π (rest j)) • f a
      = (∑ rest : {j : Fin G // j ≠ i} → Fin A,
          (π a * ∏ j : {j : Fin G // j ≠ i}, π (rest j))) • f a := by
          rw [← Finset.sum_smul]
    _ = (π a * ∑ rest : {j : Fin G // j ≠ i} → Fin A,
          ∏ j : {j : Fin G // j ≠ i}, π (rest j)) • f a := by
          rw [← Finset.mul_sum]
    _ = π a • f a := by rw [hrest, mul_one]

/-- Helper cross-marginalization lemma on `Fin G → Fin A`: for `k ≠ i`, if `∑_a π_a • S a = 0`,
then `∑_ω (∏_j π(ω_j)) • (r(ω_k) • S(ω_i)) = 0`. -/
lemma iid_marginal_cross_zero {A G : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    {π : Fin A → ℝ} {S : Fin A → E} (hS : ∑ a : Fin A, π a • S a = 0)
    (r : Fin A → ℝ) {i k : Fin G} (hik : k ≠ i) :
    ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i)) = 0 := by
  have heq :
      ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i)) =
        ∑ p : Fin A × ({j : Fin G // j ≠ i} → Fin A),
          (π p.1 * ∏ j : {j : Fin G // j ≠ i}, π (p.2 j)) • (r (p.2 ⟨k, hik⟩) • S p.1) := by
    refine Fintype.sum_equiv (splitCoordEquiv i)
      (fun ω => (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i)))
      (fun p => (π p.1 * ∏ j : {j : Fin G // j ≠ i}, π (p.2 j)) •
        (r (p.2 ⟨k, hik⟩) • S p.1)) fun ω => ?_
    rw [prod_splitCoord π i ω]
    rfl
  rw [heq, Fintype.sum_prod_type, Finset.sum_comm]
  refine Finset.sum_eq_zero fun rest _ => ?_
  calc
    ∑ a : Fin A,
        (π a * ∏ j : {j : Fin G // j ≠ i}, π (rest j)) • (r (rest ⟨k, hik⟩) • S a)
      = ((∏ j : {j : Fin G // j ≠ i}, π (rest j)) * r (rest ⟨k, hik⟩)) •
          ∑ a : Fin A, π a • S a := by
          rw [Finset.smul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [smul_smul, smul_smul]
          congr 1
          ring
    _ = 0 := by rw [hS, smul_zero]

/-- Exact i.i.d. discrete expectation of the GRPO group gradient estimator
(`proof/11` Lemma 11.1, `proof/21` Theorem 21.1(1)):
under `∑_a π_a = 1`, `𝔼[S] = 0`, and `𝔼[r • S] = ∇J_q`, the exact product-measure expectation of
`groupEstimator w_q r S` equals `(κ_G * w_q) • ∇J_q`. -/
theorem iid_group_estimator_drift_identity
    {A G : ℕ} {E : Type*} [AddCommGroup E] [Module ℝ E]
    (hG : 2 ≤ G) (wq : ℝ) {π : Fin A → ℝ} (hπ : ∑ a : Fin A, π a = 1)
    (r : Fin A → ℝ) (S : Fin A → E) (gradJq : E)
    (hS_zero : ∑ a : Fin A, π a • S a = 0)
    (h_reinforce : ∑ a : Fin A, (π a * r a) • S a = gradJq) :
    ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • groupEstimator wq r S ω =
      (kappaG G * wq) • gradJq := by
  have hG1 : 1 ≤ G := le_trans (by norm_num) hG
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hG_ne : (G : ℝ) ≠ 0 := ne_of_gt hG_pos
  unfold groupEstimator
  have hrewrite :
      ∀ ω : Fin G → Fin A,
        (∏ j : Fin G, π (ω j)) •
            ((wq / (G : ℝ)) • ∑ i : Fin G, (r (ω i) - groupMean (fun j => r (ω j))) • S (ω i)) =
          (wq / ((G : ℝ) ^ 2)) • ∑ i : Fin G, ∑ k ∈ Finset.univ.erase i,
            ((∏ j : Fin G, π (ω j)) • ((r (ω i)) • S (ω i)) -
             (∏ j : Fin G, π (ω j)) • ((r (ω k)) • S (ω i))) := by
    intro ω
    simp_rw [group_centered_eq_sum_erase hG1 (fun j => r (ω j))]
    simp only [Finset.smul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [mul_smul, Finset.sum_smul, Finset.smul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [sub_smul, smul_sub, smul_smul]
    congr 1
    · congr 1; field_simp [hG_ne]
    · congr 1; field_simp [hG_ne]
  simp_rw [hrewrite, ← Finset.smul_sum]
  rw [Finset.sum_comm]
  have hinner :
      ∑ i : Fin G, ∑ ω : Fin G → Fin A, ∑ k ∈ Finset.univ.erase i,
          ((∏ j : Fin G, π (ω j)) • (r (ω i) • S (ω i)) -
           (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i))) =
        ((G : ℝ) * ((G : ℝ) - 1)) • gradJq := by
    have hi : ∀ i : Fin G,
        ∑ ω : Fin G → Fin A, ∑ k ∈ Finset.univ.erase i,
            ((∏ j : Fin G, π (ω j)) • (r (ω i) • S (ω i)) -
             (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i))) =
          ((G : ℝ) - 1) • gradJq := by
      intro i
      rw [Finset.sum_comm]
      have hk : ∀ k ∈ Finset.univ.erase i,
          ∑ ω : Fin G → Fin A,
            ((∏ j : Fin G, π (ω j)) • (r (ω i) • S (ω i)) -
             (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i))) = gradJq := by
        intro k hk_mem
        have hik : k ≠ i := (Finset.mem_erase.mp hk_mem).1
        rw [Finset.sum_sub_distrib]
        have h1 : ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • (r (ω i) • S (ω i)) = gradJq := by
          rw [iid_marginal_single hπ (fun a => r a • S a) i]
          simpa [mul_smul] using h_reinforce
        have h2 : ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • (r (ω k) • S (ω i)) = 0 :=
          iid_marginal_cross_zero hS_zero r hik
        rw [h1, h2, sub_zero]
      rw [Finset.sum_congr rfl hk, Finset.sum_const,
          Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin,
          ← Nat.cast_smul_eq_nsmul ℝ, Nat.cast_sub hG1, Nat.cast_one]
    simp_rw [hi]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  rw [hinner, smul_smul]
  congr 1
  unfold kappaG
  field_simp [hG_ne]

/-- Tabular softmax score function `S(a)_b = 1_{a = b} - π_b`. -/
def tabularScore {A : ℕ} (π : Fin A → ℝ) (a : Fin A) : Fin A → ℝ :=
  fun b => (if a = b then 1 else 0) - π b

/-- Tabular softmax score has zero expectation under `π` when `∑_a π_a = 1`. -/
lemma tabular_score_zero_mean {A : ℕ} {π : Fin A → ℝ} (hπ : ∑ a : Fin A, π a = 1) :
    ∑ a : Fin A, π a • tabularScore π a = 0 := by
  funext b
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, tabularScore]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hπ, one_mul]
  have hdelta : ∑ a : Fin A, π a * (if a = b then (1 : ℝ) else 0) = π b := by
    simp
  rw [hdelta, sub_self]

/-- Tabular softmax REINFORCE identity: `∑_a (π_a r_a) S(a) = Π r = D r̃ = tabularGrad π r`. -/
lemma tabular_reinforce_grad_eq {A : ℕ} (π r : Fin A → ℝ) :
    ∑ a : Fin A, (π a * r a) • tabularScore π a = tabularGrad π r := by
  funext b
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, tabularScore, tabularGrad,
    centeredReward, policyMean]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
  have hdelta : ∑ a : Fin A, π a * r a * (if a = b then (1 : ℝ) else 0) = π b * r b := by
    simp
  rw [hdelta]
  ring

/-- Tabular group estimator drift identity (`proof/11` Lemma 11.1):
`𝔼[g_q | θ] = κ_G w_q (Π r_q)`. -/
theorem tabular_group_estimator_drift {A G : ℕ} (hG : 2 ≤ G) (wq : ℝ)
    {π : Fin A → ℝ} (hπ : ∑ a : Fin A, π a = 1) (r : Fin A → ℝ) :
    ∑ ω : Fin G → Fin A, (∏ j : Fin G, π (ω j)) • groupEstimator wq r (tabularScore π) ω =
      (kappaG G * wq) • tabularGrad π r :=
  iid_group_estimator_drift_identity hG wq hπ r (tabularScore π) (tabularGrad π r)
    (tabular_score_zero_mean hπ) (tabular_reinforce_grad_eq π r)

/-! ## Section 2: Tabular and General PSD-Preconditioned Sign-Law Quadratic Forms -/

/-- Tabular diagonal dot-product identity (`proof/11` Lemma 11.2):
`(D x) · (D y) = ∑_a (π_a x_a)(π_a y_a) = ⟨x, y⟩_{π^2}`. -/
lemma tabular_diag_dot_eq_piSqInner {A : ℕ} (π x y : Fin A → ℝ) :
    ∑ a : Fin A, (π a * x a) * (π a * y a) = piSqInner π x y := by
  unfold piSqInner
  refine Finset.sum_congr rfl fun a _ => ?_
  ring

/-- Tabular progress quadratic form identity (`proof/11` Lemma 11.2):
for `∇J = ∑_q μ_q σ_q D v_q` and `F = κ_G ∑_r μ_r D v_r`,
`∇J · F = κ_G ∑_{q,r} μ_q μ_r σ_q ⟨v_q, v_r⟩_{π^2}`. -/
theorem tabular_progress_quadratic_identity {A K : ℕ} (G : ℕ)
    (π : Fin A → ℝ) (μ σ : Fin K → ℝ) (v : Fin K → Fin A → ℝ) :
    ∑ a : Fin A,
        (∑ q : Fin K, μ q * σ q * (π a * v q a)) *
        (kappaG G * ∑ r : Fin K, μ r * (π a * v r a)) =
      kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * piSqInner π (v q) (v r) := by
  calc
    ∑ a : Fin A,
        (∑ q : Fin K, μ q * σ q * (π a * v q a)) *
        (kappaG G * ∑ r : Fin K, μ r * (π a * v r a))
      = kappaG G * ∑ a : Fin A,
          (∑ q : Fin K, μ q * σ q * (π a * v q a)) *
          (∑ r : Fin K, μ r * (π a * v r a)) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          ring
    _ = kappaG G * ∑ a : Fin A, ∑ q : Fin K, ∑ r : Fin K,
          μ q * μ r * σ q * ((π a * v q a) * (π a * v r a)) := by
          congr 1
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun q _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun r _ => ?_
          ring
    _ = kappaG G * ∑ q : Fin K, ∑ r : Fin K,
          μ q * μ r * σ q * piSqInner π (v q) (v r) := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun q _ => ?_
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun r _ => ?_
          rw [← Finset.mul_sum, tabular_diag_dot_eq_piSqInner]

/-- Predicate for a symmetric positive semidefinite linear preconditioner `P : E →ₗ[ℝ] E` on a
real inner product space `E` (`proof/21` §21.1). -/
def IsSymmPSD {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (P : E →ₗ[ℝ] E) : Prop :=
  (∀ x y : E, inner ℝ x (P y) = inner ℝ (P x) y) ∧ (∀ x : E, 0 ≤ inner ℝ x (P x))

/-- Preconditioned semi-inner product `⟨x, y⟩_P := ⟨x, P y⟩`. -/
def pInner {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (P : E →ₗ[ℝ] E) (x y : E) : ℝ :=
  inner ℝ x (P y)

lemma isSymmPSD_id {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] :
    IsSymmPSD (LinearMap.id : E →ₗ[ℝ] E) :=
  ⟨fun _ _ => rfl, fun x => real_inner_self_nonneg (x := x)⟩

lemma pInner_symm {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {P : E →ₗ[ℝ] E} (hP : IsSymmPSD P) (x y : E) :
    pInner P x y = pInner P y x := by
  unfold pInner
  rw [hP.1 x y, real_inner_comm]

lemma pInner_self_nonneg {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {P : E →ₗ[ℝ] E} (hP : IsSymmPSD P) (x : E) :
    0 ≤ pInner P x x :=
  hP.2 x

/-- Cauchy–Schwarz inequality for any symmetric PSD semi-inner product `⟨·, ·⟩_P`:
`⟨x, y⟩_P^2 ≤ ⟨x, x⟩_P ⟨y, y⟩_P`. -/
lemma pInner_cauchy_schwarz_sq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {P : E →ₗ[ℝ] E} (hP : IsSymmPSD P) (x y : E) :
    (pInner P x y) ^ 2 ≤ pInner P x x * pInner P y y := by
  have hquad : ∀ t : ℝ, 0 ≤ pInner P x x + 2 * t * pInner P x y + t ^ 2 * pInner P y y := by
    intro t
    have h0 := hP.2 (x + t • y)
    have hexp : inner ℝ (x + t • y) (P (x + t • y)) =
        pInner P x x + 2 * t * pInner P x y + t ^ 2 * pInner P y y := by
      unfold pInner
      rw [map_add, map_smul, inner_add_left, inner_add_right, inner_add_right,
          inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right]
      have hsym : inner ℝ y (P x) = inner ℝ x (P y) := pInner_symm hP y x
      simp only [conj_trivial]
      rw [hsym]
      ring
    linarith
  by_cases hy : pInner P y y = 0
  · by_cases hxy : pInner P x y = 0
    · simp [hy, hxy]
    · exfalso
      have ht := hquad (-(pInner P x x + 1) / (2 * pInner P x y))
      rw [hy, mul_zero, add_zero] at ht
      have hmul : 2 * (-(pInner P x x + 1) / (2 * pInner P x y)) * pInner P x y =
          -(pInner P x x + 1) := by
        field_simp [hxy]
      linarith
  · have hy_pos : 0 < pInner P y y := lt_of_le_of_ne (hP.2 y) (Ne.symm hy)
    have ht := hquad (-pInner P x y / pInner P y y)
    have hmul : 0 ≤ (pInner P x x + 2 * (-pInner P x y / pInner P y y) * pInner P x y +
        (-pInner P x y / pInner P y y) ^ 2 * pInner P y y) * pInner P y y :=
      mul_nonneg ht (le_of_lt hy_pos)
    have hsimp : (pInner P x x + 2 * (-pInner P x y / pInner P y y) * pInner P x y +
        (-pInner P x y / pInner P y y) ^ 2 * pInner P y y) * pInner P y y =
        pInner P x x * pInner P y y - (pInner P x y) ^ 2 := by
      field_simp [ne_of_gt hy_pos]
      ring
    linarith

/-- Absolute-value Cauchy–Schwarz bound `|⟨x, y⟩_P| ≤ √(⟨x, x⟩_P ⟨y, y⟩_P)`. -/
lemma pInner_abs_le_sqrt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {P : E →ₗ[ℝ] E} (hP : IsSymmPSD P) (x y : E) :
    |pInner P x y| ≤ Real.sqrt (pInner P x x * pInner P y y) := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (pInner_cauchy_schwarz_sq hP x y)

/-- General PSD-preconditioned sign-law quadratic form identity (`proof/21` Theorem 21.1(1)):
`Q^P = ⟨∇J, P F⟩ = κ_G ∑_{q,r} μ_q μ_r σ_q ⟨u_q, u_r⟩_P`. -/
theorem preconditioned_progress_quadratic_identity
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K : ℕ} (G : ℕ) (P : E →ₗ[ℝ] E) (μ σ : Fin K → ℝ) (u : Fin K → E) :
    inner ℝ (∑ q : Fin K, (μ q * σ q) • u q) (P (kappaG G • ∑ r : Fin K, μ r • u r)) =
      kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * pInner P (u q) (u r) := by
  rw [map_smul, inner_smul_right, map_sum, sum_inner]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [inner_smul_left, inner_sum]
  simp only [conj_trivial, map_smul, inner_smul_right]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  unfold pInner
  ring

/-- **Sign Law (i): Equal-scale exact factorization** (`proof/11` Theorem 11.3(i),
`proof/21` Theorem 21.1(i)): when `σ_q ≡ σ₀`, `Q^P = κ_G σ₀ ‖∑_q μ_q u_q‖_P^2`. -/
theorem equal_scale_progress_eq
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K : ℕ} (G : ℕ) (P : E →ₗ[ℝ] E) (μ σ : Fin K → ℝ) (u : Fin K → E)
    (σ₀ : ℝ) (hσ : ∀ q, σ q = σ₀) :
    kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * pInner P (u q) (u r) =
      kappaG G * σ₀ * pInner P (∑ q : Fin K, μ q • u q) (∑ q : Fin K, μ q • u q) := by
  simp_rw [hσ]
  have hinner_eq :
      pInner P (∑ q : Fin K, μ q • u q) (∑ r : Fin K, μ r • u r) =
        ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * pInner P (u q) (u r) := by
    unfold pInner
    rw [map_sum, sum_inner]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [inner_smul_left, inner_sum]
    simp only [conj_trivial, map_smul, inner_smul_right]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    ring
  rw [hinner_eq]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun q _ => ?_
  refine Finset.sum_congr rfl fun r _ => ?_
  ring

/-- **Sign Law (i): Equal-scale nonnegativity** (`proof/11` Theorem 11.3(i)):
if `σ_q ≡ σ₀ > 0` and `G ≥ 2`, then `Q^P ≥ 0`. -/
theorem equal_scale_progress_nonneg
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K G : ℕ} (hG : 2 ≤ G) {P : E →ₗ[ℝ] E} (hP : IsSymmPSD P)
    (μ σ : Fin K → ℝ) (u : Fin K → E) {σ₀ : ℝ} (hσ₀ : 0 < σ₀) (hσ : ∀ q, σ q = σ₀) :
    0 ≤ kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * pInner P (u q) (u r) := by
  rw [equal_scale_progress_eq G P μ σ u σ₀ hσ]
  exact mul_nonneg (mul_nonneg (le_of_lt (kappaG_pos hG)) (le_of_lt hσ₀))
    (pInner_self_nonneg hP (∑ q : Fin K, μ q • u q))

/-- **Sign Law (i): Equality criterion under positive-definite preconditioner `P`**
(including Euclidean `P = id`): under `σ_q ≡ σ₀ > 0` and `G ≥ 2`,
`Q^P = 0 ↔ ∑_q μ_q u_q = 0`. -/
theorem equal_scale_progress_eq_zero_iff
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K G : ℕ} (hG : 2 ≤ G) {P : E →ₗ[ℝ] E}
    (hP_pd : ∀ x : E, pInner P x x = 0 → x = 0)
    (μ σ : Fin K → ℝ) (u : Fin K → E) {σ₀ : ℝ} (hσ₀ : 0 < σ₀) (hσ : ∀ q, σ q = σ₀) :
    kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * pInner P (u q) (u r) = 0 ↔
      ∑ q : Fin K, μ q • u q = 0 := by
  rw [equal_scale_progress_eq G P μ σ u σ₀ hσ]
  have hc : 0 < kappaG G * σ₀ := mul_pos (kappaG_pos hG) hσ₀
  constructor
  · intro h
    have hp : pInner P (∑ q : Fin K, μ q • u q) (∑ q : Fin K, μ q • u q) = 0 :=
      (mul_eq_zero.mp h).resolve_left (ne_of_gt hc)
    exact hP_pd _ hp
  · intro h
    rw [h]
    unfold pInner
    simp

/-- `K = 2` progress quadratic form
`Q^P = κ_G [μ_1^2 σ_1 m_1 + μ_2^2 σ_2 m_2 + μ_1 μ_2 (σ_1 + σ_2) M_{12}]`. -/
noncomputable def progressK2 (G : ℕ) (μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ : ℝ) : ℝ :=
  kappaG G * (μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂ + μ₁ * μ₂ * (σ₁ + σ₂) * M₁₂)

/-- `K = 2` anti-learning correlation threshold
`T^P = (μ_1^2 σ_1 m_1 + μ_2^2 σ_2 m_2) / (μ_1 μ_2 (σ_1 + σ_2))`. -/
noncomputable def thresholdK2 (μ₁ μ₂ σ₁ σ₂ m₁ m₂ : ℝ) : ℝ :=
  (μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂) / (μ₁ * μ₂ * (σ₁ + σ₂))

/-- Connection between `Fin 2` sum quadratic form and `progressK2` when `M_{12} = M_{21}`. -/
lemma sum_fin2_eq_progressK2 (G : ℕ) (μ σ : Fin 2 → ℝ) (M : Fin 2 → Fin 2 → ℝ)
    (hMsym : M 0 1 = M 1 0) :
    kappaG G * ∑ q : Fin 2, ∑ r : Fin 2, μ q * μ r * σ q * M q r =
      progressK2 G (μ 0) (μ 1) (σ 0) (σ 1) (M 0 0) (M 1 1) (M 0 1) := by
  unfold progressK2
  simp only [Fin.sum_univ_two, ← hMsym]
  ring

/-- Core algebraic identity for `K = 2` antipodal completion of the square. -/
lemma k2_antipodal_factor_identity
    {μ₁ μ₂ σ₁ σ₂ m₁ m₂ : ℝ} (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) :
    let A₁ := μ₁ * σ₁ * Real.sqrt m₁
    let A₂ := μ₂ * σ₂ * Real.sqrt m₂
    (A₁ - A₂) * (A₁ * σ₂ - A₂ * σ₁) =
      (σ₁ * σ₂) * (μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂ -
        μ₁ * μ₂ * (σ₁ + σ₂) * Real.sqrt (m₁ * m₂)) := by
  intro A₁ A₂
  dsimp [A₁, A₂]
  have hpoly :
      (μ₁ * σ₁ * Real.sqrt m₁ - μ₂ * σ₂ * Real.sqrt m₂) *
          (μ₁ * σ₁ * Real.sqrt m₁ * σ₂ - μ₂ * σ₂ * Real.sqrt m₂ * σ₁) =
        (σ₁ * σ₂) * (μ₁ ^ 2 * σ₁ * (Real.sqrt m₁) ^ 2 + μ₂ ^ 2 * σ₂ * (Real.sqrt m₂) ^ 2 -
          μ₁ * μ₂ * (σ₁ + σ₂) * (Real.sqrt m₁ * Real.sqrt m₂)) := by
    ring
  rw [hpoly, Real.sq_sqrt hm₁, Real.sq_sqrt hm₂, ← Real.sqrt_mul hm₁ m₂]

/-- **Sign Law (ii): `K = 2` exact antipodal lower bound** (`proof/11` Theorem 11.3(ii),
`proof/21` Theorem 21.1(ii)): under `|M_{12}| ≤ √(m_1 m_2)` and `A_q = μ_q σ_q √m_q`,
`Q^P ≥ κ_G (A_1 - A_2)(A_1 σ_2 - A_2 σ_1) / (σ_1 σ_2)`. -/
theorem sign_law_K2_lower_bound {G : ℕ} (hG : 2 ≤ G)
    {μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ : ℝ}
    (hμ₁ : 0 ≤ μ₁) (hμ₂ : 0 ≤ μ₂) (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂)
    (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) (hCS : |M₁₂| ≤ Real.sqrt (m₁ * m₂)) :
    let A₁ := μ₁ * σ₁ * Real.sqrt m₁
    let A₂ := μ₂ * σ₂ * Real.sqrt m₂
    kappaG G * ((A₁ - A₂) * (A₁ * σ₂ - A₂ * σ₁) / (σ₁ * σ₂)) ≤
      progressK2 G μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ := by
  intro A₁ A₂
  unfold progressK2
  have hk : 0 < kappaG G := kappaG_pos hG
  have hM_ge : -Real.sqrt (m₁ * m₂) ≤ M₁₂ := (abs_le.mp hCS).1
  have hσ₁₂_ne : σ₁ * σ₂ ≠ 0 := ne_of_gt (mul_pos hσ₁ hσ₂)
  have hfac := k2_antipodal_factor_identity (μ₁ := μ₁) (μ₂ := μ₂) (σ₁ := σ₁) (σ₂ := σ₂) hm₁ hm₂
  dsimp at hfac
  have halg : (A₁ - A₂) * (A₁ * σ₂ - A₂ * σ₁) / (σ₁ * σ₂) =
      μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂ -
        μ₁ * μ₂ * (σ₁ + σ₂) * Real.sqrt (m₁ * m₂) := by
    dsimp [A₁, A₂]
    rw [hfac, mul_div_cancel_left₀ _ hσ₁₂_ne]
  rw [halg]
  have hcoeff : 0 ≤ μ₁ * μ₂ * (σ₁ + σ₂) := by positivity
  have hstep : -Real.sqrt (m₁ * m₂) * (μ₁ * μ₂ * (σ₁ + σ₂)) ≤
      M₁₂ * (μ₁ * μ₂ * (σ₁ + σ₂)) :=
    mul_le_mul_of_nonneg_right hM_ge hcoeff
  nlinarith

/-- **Sign Law (ii): Same-order unconditional nonnegativity** (`proof/11` Theorem 11.3(ii)):
whenever `(A_1 - A_2)(A_1 σ_2 - A_2 σ_1) ≥ 0`, `Q^P ≥ 0` regardless of gradient correlation. -/
theorem sign_law_K2_same_order_nonneg {G : ℕ} (hG : 2 ≤ G)
    {μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ : ℝ}
    (hμ₁ : 0 ≤ μ₁) (hμ₂ : 0 ≤ μ₂) (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂)
    (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) (hCS : |M₁₂| ≤ Real.sqrt (m₁ * m₂))
    (h_same_order :
      0 ≤ (μ₁ * σ₁ * Real.sqrt m₁ - μ₂ * σ₂ * Real.sqrt m₂) *
          (μ₁ * σ₁ * Real.sqrt m₁ * σ₂ - μ₂ * σ₂ * Real.sqrt m₂ * σ₁)) :
    0 ≤ progressK2 G μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ := by
  have hlb := sign_law_K2_lower_bound hG hμ₁ hμ₂ hσ₁ hσ₂ hm₁ hm₂ hCS
  have hk : 0 ≤ kappaG G := le_of_lt (kappaG_pos hG)
  have hdiv : 0 ≤ (μ₁ * σ₁ * Real.sqrt m₁ - μ₂ * σ₂ * Real.sqrt m₂) *
      (μ₁ * σ₁ * Real.sqrt m₁ * σ₂ - μ₂ * σ₂ * Real.sqrt m₂ * σ₁) / (σ₁ * σ₂) :=
    div_nonneg h_same_order (le_of_lt (mul_pos hσ₁ hσ₂))
  exact le_trans (mul_nonneg hk hdiv) hlb

/-- **Sign Law (ii): Necessary and sufficient threshold condition for `Q^P < 0`**
(`proof/11` Theorem 11.3(ii), `proof/21` Theorem 21.1(ii)):
`Q^P < 0 ↔ M_{12} < -T^P`. -/
theorem sign_law_K2_anti_learning_iff {G : ℕ} (hG : 2 ≤ G)
    {μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ : ℝ}
    (hμ₁ : 0 < μ₁) (hμ₂ : 0 < μ₂) (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂) :
    progressK2 G μ₁ μ₂ σ₁ σ₂ m₁ m₂ M₁₂ < 0 ↔
      M₁₂ < -thresholdK2 μ₁ μ₂ σ₁ σ₂ m₁ m₂ := by
  unfold progressK2 thresholdK2
  have hk : 0 < kappaG G := kappaG_pos hG
  have hden : 0 < μ₁ * μ₂ * (σ₁ + σ₂) := by positivity
  constructor
  · intro h
    have hinner : μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂ + μ₁ * μ₂ * (σ₁ + σ₂) * M₁₂ < 0 := by
      nlinarith
    rw [lt_neg, div_lt_iff₀ hden]
    linarith
  · intro h
    rw [lt_neg, div_lt_iff₀ hden] at h
    have hinner : μ₁ ^ 2 * σ₁ * m₁ + μ₂ ^ 2 * σ₂ * m₂ + μ₁ * μ₂ * (σ₁ + σ₂) * M₁₂ < 0 := by
      linarith
    exact mul_neg_of_pos_of_neg hk hinner

/-- **Sign Law (ii): Nonemptiness of the anti-learning range** (`T^P < √(m_1 m_2)` iff scales and
effective weights are anti-ordered `(A_1 - A_2)(A_1 σ_2 - A_2 σ_1) < 0`). -/
theorem sign_law_K2_threshold_lt_sqrt_iff
    {μ₁ μ₂ σ₁ σ₂ m₁ m₂ : ℝ}
    (hμ₁ : 0 < μ₁) (hμ₂ : 0 < μ₂) (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂)
    (hm₁ : 0 ≤ m₁) (hm₂ : 0 ≤ m₂) :
    let A₁ := μ₁ * σ₁ * Real.sqrt m₁
    let A₂ := μ₂ * σ₂ * Real.sqrt m₂
    thresholdK2 μ₁ μ₂ σ₁ σ₂ m₁ m₂ < Real.sqrt (m₁ * m₂) ↔
      (A₁ - A₂) * (A₁ * σ₂ - A₂ * σ₁) < 0 := by
  intro A₁ A₂
  unfold thresholdK2
  have hden : 0 < μ₁ * μ₂ * (σ₁ + σ₂) := by positivity
  have hσ₁₂ : 0 < σ₁ * σ₂ := mul_pos hσ₁ hσ₂
  rw [div_lt_iff₀ hden]
  have hid := k2_antipodal_factor_identity (μ₁ := μ₁) (μ₂ := μ₂) (σ₁ := σ₁) (σ₂ := σ₂) hm₁ hm₂
  dsimp at hid
  dsimp [A₁, A₂]
  rw [hid]
  constructor
  · intro h
    exact mul_neg_of_pos_of_neg hσ₁₂ (by linarith)
  · intro h
    nlinarith

/-- **`|A| = 2` Mirror Defect Law** (`report.md` Corollary 1.4, `proof/11` Corollary 11.6):
when `m_1 = m_2 = m` and `M_{12} = ε m` with `ε^2 = 1`,
`Q = κ_G m (μ_1 σ_1 + ε μ_2 σ_2)(μ_1 + ε μ_2)`. -/
theorem mirror_defect_law_A2_factorization (G : ℕ) (μ₁ μ₂ σ₁ σ₂ m ε : ℝ) (hε : ε ^ 2 = 1) :
    progressK2 G μ₁ μ₂ σ₁ σ₂ m m (ε * m) =
      kappaG G * m * (μ₁ * σ₁ + ε * μ₂ * σ₂) * (μ₁ + ε * μ₂) := by
  unfold progressK2
  calc
    kappaG G * (μ₁ ^ 2 * σ₁ * m + μ₂ ^ 2 * σ₂ * m + μ₁ * μ₂ * (σ₁ + σ₂) * (ε * m))
      = kappaG G * m * (μ₁ ^ 2 * σ₁ + ε ^ 2 * (μ₂ ^ 2 * σ₂) + μ₁ * μ₂ * (σ₁ + σ₂) * ε) := by
        rw [hε]; ring
    _ = kappaG G * m * (μ₁ * σ₁ + ε * μ₂ * σ₂) * (μ₁ + ε * μ₂) := by ring

/-- Anti-aligned mirror pair (`ε = -1`, `M_{12} = -m`):
`Q < 0 ↔ (μ_1 - μ_2)(μ_1 σ_1 - μ_2 σ_2) < 0` (`proof/11` Corollary 11.6). -/
theorem mirror_defect_law_A2_anti_aligned {G : ℕ} (hG : 2 ≤ G)
    {μ₁ μ₂ σ₁ σ₂ m : ℝ} (hm : 0 < m) :
    progressK2 G μ₁ μ₂ σ₁ σ₂ m m (-m) < 0 ↔
      (μ₁ - μ₂) * (μ₁ * σ₁ - μ₂ * σ₂) < 0 := by
  have hfac := mirror_defect_law_A2_factorization G μ₁ μ₂ σ₁ σ₂ m (-1) (by norm_num)
  have h1 : (-1 : ℝ) * m = -m := by ring
  rw [h1] at hfac
  rw [hfac]
  have hkm : 0 < kappaG G * m := mul_pos (kappaG_pos hG) hm
  have hrw : kappaG G * m * (μ₁ * σ₁ + -1 * μ₂ * σ₂) * (μ₁ + -1 * μ₂) =
      (kappaG G * m) * ((μ₁ - μ₂) * (μ₁ * σ₁ - μ₂ * σ₂)) := by ring
  rw [hrw]
  exact ⟨fun h => by nlinarith, fun h => mul_neg_of_pos_of_neg hkm h⟩

/-- Aligned pair (`ε = +1`, `M_{12} = +m`): strictly positive progress `Q > 0`. -/
theorem mirror_defect_law_A2_aligned_pos {G : ℕ} (hG : 2 ≤ G)
    {μ₁ μ₂ σ₁ σ₂ m : ℝ} (hμ₁ : 0 < μ₁) (hμ₂ : 0 < μ₂)
    (hσ₁ : 0 < σ₁) (hσ₂ : 0 < σ₂) (hm : 0 < m) :
    0 < progressK2 G μ₁ μ₂ σ₁ σ₂ m m m := by
  have hfac := mirror_defect_law_A2_factorization G μ₁ μ₂ σ₁ σ₂ m 1 (by norm_num)
  have h1 : (1 : ℝ) * m = m := one_mul m
  rw [h1] at hfac
  rw [hfac]
  have hk : 0 < kappaG G := kappaG_pos hG
  positivity

/-! ### Sign Law (iii): Explicit `K = 3, |A| = 3` `120°` Anti-Learning Certificate -/

/-- Uniform policy `π = (1/3, 1/3, 1/3)` on `Fin 3`. -/
noncomputable def cert120Pi : Fin 3 → ℝ := fun _ => 1 / 3

/-- Prompt weights `μ = (1/2, 3/10, 1/5)` on `Fin 3`. -/
noncomputable def cert120Mu : Fin 3 → ℝ := ![1 / 2, 3 / 10, 1 / 5]

/-- Explicit `120°` reward vectors on `Fin 3` (`proof/11` §11.5.1):
`r_1 = (3√6/2)(1, -1, 0)`, `r_2 = (3√6/2)(0, 1, -1)`, `r_3 = 15√6 (-1, 0, 1)`. -/
noncomputable def cert120Reward : Fin 3 → Fin 3 → ℝ
  | 0 => ![(3 * Real.sqrt 6 / 2), -(3 * Real.sqrt 6 / 2), 0]
  | 1 => ![0, (3 * Real.sqrt 6 / 2), -(3 * Real.sqrt 6 / 2)]
  | 2 => ![-(15 * Real.sqrt 6), 0, 15 * Real.sqrt 6]

lemma cert120Pi_isStrictProbVec : IsStrictProbVec cert120Pi := by
  refine ⟨fun _ => by unfold cert120Pi; norm_num, ?_⟩
  simp [cert120Pi]

lemma cert120Mu_isStrictProbVec : IsStrictProbVec cert120Mu := by
  refine ⟨?_, ?_⟩
  · intro i
    fin_cases i <;> simp [cert120Mu]
  · simp [cert120Mu, Fin.sum_univ_three]
    norm_num

/-- Exact population standard deviations `σ = (3, 3, 30)` of `cert120Reward` under `cert120Pi`. -/
lemma cert120_policyStd_eq :
    policyStd cert120Pi (cert120Reward 0) = 3 ∧
    policyStd cert120Pi (cert120Reward 1) = 3 ∧
    policyStd cert120Pi (cert120Reward 2) = 30 := by
  have hsq6 : (Real.sqrt 6) ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have h0 : policyVar cert120Pi (cert120Reward 0) = 9 := by
    unfold policyVar centeredReward policyMean cert120Pi cert120Reward
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    ring_nf
    rw [hsq6]
    norm_num
  have h1 : policyVar cert120Pi (cert120Reward 1) = 9 := by
    unfold policyVar centeredReward policyMean cert120Pi cert120Reward
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    ring_nf
    rw [hsq6]
    norm_num
  have h2 : policyVar cert120Pi (cert120Reward 2) = 900 := by
    unfold policyVar centeredReward policyMean cert120Pi cert120Reward
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    ring_nf
    rw [hsq6]
    norm_num
  unfold policyStd
  rw [h0, h1, h2]
  refine ⟨?_, ?_, ?_⟩
  · rw [show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  · rw [show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  · rw [show (900 : ℝ) = 30 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-- **Sign Law (iii): `K = 3, |A| = 3` `120°` exact anti-learning certificate**
(`proof/11` Theorem 11.3(iii) & Theorem 11.5):
at `π = (1/3, 1/3, 1/3)`, `μ = (1/2, 3/10, 1/5)`, `σ = (3, 3, 30)`, the true policy gradient is
non-stationary (`∇J ≠ 0`) while the population-std GRPO progress equals
`Q = -(29/100) (1 - 1/G) < 0` for every `G ≥ 2`. -/
theorem sign_law_K3_120deg_certificate {G : ℕ} (hG : 2 ≤ G) :
    let gradJ : Fin 3 → ℝ := fun a =>
      ∑ q : Fin 3, cert120Mu q * tabularGrad cert120Pi (cert120Reward q) a
    let driftF : Fin 3 → ℝ := fun a =>
      kappaG G * ∑ q : Fin 3,
        cert120Mu q * (1 / policyStd cert120Pi (cert120Reward q)) *
          tabularGrad cert120Pi (cert120Reward q) a
    (∑ a : Fin 3, gradJ a * driftF a = -(29 / 100 : ℝ) * kappaG G) ∧
    (∑ a : Fin 3, gradJ a * driftF a < 0) ∧
    (gradJ ≠ 0) := by
  intro gradJ driftF
  obtain ⟨hs0, hs1, hs2⟩ := cert120_policyStd_eq
  have hsq6 : (Real.sqrt 6) ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hQ : ∑ a : Fin 3, gradJ a * driftF a = -(29 / 100 : ℝ) * kappaG G := by
    dsimp [gradJ, driftF]
    simp only [Fin.sum_univ_three, hs0, hs1, hs2]
    unfold cert120Mu tabularGrad centeredReward policyMean cert120Pi cert120Reward
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    ring_nf
    rw [hsq6]
    ring
  have hQ_neg : ∑ a : Fin 3, gradJ a * driftF a < 0 := by
    rw [hQ]
    have hk : 0 < kappaG G := kappaG_pos hG
    linarith
  have hgrad_ne : gradJ ≠ 0 := by
    intro hzero
    have h0 : gradJ 0 = 0 := congrFun hzero 0
    dsimp [gradJ] at h0
    simp only [Fin.sum_univ_three] at h0
    unfold cert120Mu tabularGrad centeredReward policyMean cert120Pi cert120Reward at h0
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at h0
    have hrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
    linarith
  exact ⟨hQ, hQ_neg, hgrad_ne⟩

/-! ### Sign Law (iv): General Closed-Form Criterion for Equiangular Pools -/

/-- **Sign Law (iv): Equiangular pool general closed-form criterion** (`proof/11` Theorem 11.3(iv)):
for any `K ≥ 2` and `A ≥ 1`, if `M_{qq} = 1/A`, `M_{qr} = -1/((K-1)A)` for `q ≠ r`, and
`∑_q μ_q = 1`, then `Q = κ_G * (K / ((K - 1) A)) * ∑_q μ_q σ_q (μ_q - 1/K)`. -/
theorem equiangular_pool_closed_form {K A : ℕ} (G : ℕ) (hK : 2 ≤ K) (hA : 1 ≤ A)
    (μ σ : Fin K → ℝ) (M : Fin K → Fin K → ℝ)
    (hμ_sum : ∑ q : Fin K, μ q = 1)
    (hM_diag : ∀ q : Fin K, M q q = 1 / (A : ℝ))
    (hM_off : ∀ q r : Fin K, q ≠ r → M q r = -1 / (((K : ℝ) - 1) * (A : ℝ))) :
    kappaG G * ∑ q : Fin K, ∑ r : Fin K, μ q * μ r * σ q * M q r =
      kappaG G * ((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) *
        ∑ q : Fin K, μ q * σ q * (μ q - 1 / (K : ℝ)) := by
  have hK_pos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hK)
  have hK1_pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have h2 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  have hA_pos : (0 : ℝ) < (A : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hA)
  have hK_ne : (K : ℝ) ≠ 0 := ne_of_gt hK_pos
  have hK1_ne : (K : ℝ) - 1 ≠ 0 := ne_of_gt hK1_pos
  have hA_ne : (A : ℝ) ≠ 0 := ne_of_gt hA_pos
  have hM_unified : ∀ q r : Fin K,
      M q r = ((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * (if q = r then 1 else 0) -
        1 / (((K : ℝ) - 1) * (A : ℝ)) := by
    intro q r
    by_cases hqr : q = r
    · subst hqr
      simp only [↓reduceIte, hM_diag]
      field_simp [hK1_ne, hA_ne]
    · simp only [hqr, ↓reduceIte, hM_off q r hqr]
      ring
  rw [mul_assoc]
  congr 1
  have hrow : ∀ q : Fin K,
      ∑ r : Fin K, μ q * μ r * σ q * M q r =
        ((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * (μ q * σ q * (μ q - 1 / (K : ℝ))) := by
    intro q
    simp_rw [hM_unified q]
    have hsplit : ∀ r : Fin K,
        μ q * μ r * σ q *
          (((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * (if q = r then 1 else 0) -
            1 / (((K : ℝ) - 1) * (A : ℝ))) =
        (((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * μ q * σ q) * (if q = r then μ r else 0) -
          (μ q * σ q / (((K : ℝ) - 1) * (A : ℝ))) * μ r := by
      intro r
      split_ifs <;> ring
    simp_rw [hsplit]
    rw [Finset.sum_sub_distrib]
    have hsum1 : ∑ r : Fin K,
        (((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * μ q * σ q) * (if q = r then μ r else 0) =
        (((K : ℝ) / (((K : ℝ) - 1) * (A : ℝ))) * μ q * σ q) * μ q := by
      rw [← Finset.mul_sum]
      simp
    have hsum2 : ∑ r : Fin K, (μ q * σ q / (((K : ℝ) - 1) * (A : ℝ))) * μ r =
        (μ q * σ q / (((K : ℝ) - 1) * (A : ℝ))) * 1 := by
      rw [← Finset.mul_sum, hμ_sum]
    rw [hsum1, hsum2]
    field_simp [hK_ne, hK1_ne, hA_ne]
  simp_rw [hrow, ← Finset.mul_sum]

/-- **Sign Law (iv): Perturbation expansion around uniform weights** (`proof/11` Theorem 11.3(iv)):
writing `μ_q = 1/K + δ_q` (`δ_q = μ_q - 1/K`) gives
`∑_q μ_q σ_q (μ_q - 1/K) = (1/K) ∑_q σ_q δ_q + ∑_q σ_q δ_q^2`. -/
theorem equiangular_pool_perturbation_expansion {K : ℕ} (μ σ δ : Fin K → ℝ)
    (hδ : ∀ q : Fin K, μ q = 1 / (K : ℝ) + δ q) :
    ∑ q : Fin K, μ q * σ q * (μ q - 1 / (K : ℝ)) =
      (1 / (K : ℝ)) * (∑ q : Fin K, σ q * δ q) + ∑ q : Fin K, σ q * (δ q) ^ 2 := by
  simp_rw [hδ, add_sub_cancel_left]
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun q _ => ?_
  ring

/-! ## Section 3: Dynamical Trichotomy, Two-Term Euler Bounds, PL Upgrade, and Non-Stagnation -/

/-- Exact sign trichotomy for instantaneous progress `Q^P(θ)` (`proof/11` Theorem 11.4(c),
`proof/24` Theorem 24.1): `Q > 0`, `Q = 0`, and `Q < 0` are exhaustive and mutually exclusive. -/
theorem sign_law_pointwise_trichotomy (Q : ℝ) :
    (0 < Q ∧ ¬ Q = 0 ∧ ¬ Q < 0) ∨
    (Q = 0 ∧ ¬ 0 < Q ∧ ¬ Q < 0) ∨
    (Q < 0 ∧ ¬ 0 < Q ∧ ¬ Q = 0) := by
  rcases lt_trichotomy 0 Q with hpos | hzero | hneg
  · exact Or.inl ⟨hpos, ne_of_gt hpos, not_lt_of_gt hpos⟩
  · exact Or.inr (Or.inl ⟨hzero.symm, by linarith, by linarith⟩)
  · exact Or.inr (Or.inr ⟨hneg, not_lt_of_gt hneg, ne_of_lt hneg⟩)

/-- Open-neighborhood persistence of anti-learning (`proof/11` Theorem 11.4(b),
`proof/24` Theorem 24.1(b)): if `Q` is continuous and `Q(θ₀) < 0`, there exists an open
neighborhood `U` of `θ₀` on which `Q(θ) < 0` holds everywhere. -/
theorem anti_learning_open_neighborhood {Θ : Type*} [TopologicalSpace Θ]
    {Q : Θ → ℝ} (hcont : Continuous Q) {θ₀ : Θ} (hneg : Q θ₀ < 0) :
    ∃ U : Set Θ, IsOpen U ∧ θ₀ ∈ U ∧ ∀ θ ∈ U, Q θ < 0 :=
  ⟨{θ | Q θ < 0}, isOpen_lt hcont continuous_const, hneg, fun _ h => h⟩

/-- Telescoping sum helper `∑_{n < N} (J(n+1) - J(n)) = J(N) - J(0)`. -/
lemma sum_range_sub_telescope (J : ℕ → ℝ) (N : ℕ) :
    ∑ n ∈ Finset.range N, (J (n + 1) - J n) = J N - J 0 := by
  induction N with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih]
    ring

/-- **Discrete Two-Term Euler Bound (Average Squared Gradient)**
(`proof/11` Theorem 11.4(a4), `proof/24` Theorem 24.1(a)(ii)):
if `J_{n+1} - J_n ≥ c η g_n^2 - (L η^2 / 2) B^2` for all `n < N` and `J_N ≤ J⋆`, then
`(1 / N) ∑_{n < N} g_n^2 ≤ (J⋆ - J_0) / (c N η) + η L B^2 / (2 c)`. -/
theorem euler_avg_grad_sq_two_term_bound
    (J g : ℕ → ℝ) {N : ℕ} (hN : 0 < N) {c η L B Jstar : ℝ}
    (hc : 0 < c) (hη : 0 < η)
    (hstep : ∀ n < N, c * η * (g n) ^ 2 - (L * η ^ 2 / 2) * B ^ 2 ≤ J (n + 1) - J n)
    (hJstar : J N ≤ Jstar) :
    (∑ n ∈ Finset.range N, (g n) ^ 2) / (N : ℝ) ≤
      (Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  have hc_ne : c ≠ 0 := ne_of_gt hc
  have hη_ne : η ≠ 0 := ne_of_gt hη
  have hsum :
      ∑ n ∈ Finset.range N, (c * η * (g n) ^ 2 - (L * η ^ 2 / 2) * B ^ 2) ≤
        ∑ n ∈ Finset.range N, (J (n + 1) - J n) := by
    refine Finset.sum_le_sum fun n hn => hstep n (Finset.mem_range.mp hn)
  rw [sum_range_sub_telescope, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_range, nsmul_eq_mul] at hsum
  have hbound : c * η * (∑ n ∈ Finset.range N, (g n) ^ 2) ≤
      (Jstar - J 0) + (N : ℝ) * ((L * η ^ 2 / 2) * B ^ 2) := by
    linarith
  rw [div_le_iff₀ hN_pos]
  have hdiv : c * η * (∑ n ∈ Finset.range N, (g n) ^ 2) / (c * η) ≤
      ((Jstar - J 0) + (N : ℝ) * ((L * η ^ 2 / 2) * B ^ 2)) / (c * η) :=
    div_le_div_of_nonneg_right hbound (by positivity)
  have hlhs : c * η * (∑ n ∈ Finset.range N, (g n) ^ 2) / (c * η) =
      ∑ n ∈ Finset.range N, (g n) ^ 2 := by
    field_simp [hc_ne, hη_ne]
  have hrhs : ((Jstar - J 0) + (N : ℝ) * ((L * η ^ 2 / 2) * B ^ 2)) / (c * η) =
      ((Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c)) * (N : ℝ) := by
    field_simp [hc_ne, hη_ne, hN_ne]
  linarith

/-- Minimum-is-at-most-average lemma on any nonempty finite set `s`. -/
lemma finset_inf'_le_avg {α : Type*} (s : Finset α) (hs : s.Nonempty) (f : α → ℝ) :
    s.inf' hs f ≤ (∑ x ∈ s, f x) / (s.card : ℝ) := by
  have hcard_pos : (0 : ℝ) < (s.card : ℝ) := by exact_mod_cast hs.card_pos
  rw [le_div_iff₀ hcard_pos]
  have hsum : ∑ _x ∈ s, s.inf' hs f ≤ ∑ x ∈ s, f x :=
    Finset.sum_le_sum fun x hx => Finset.inf'_le f hx
  rw [Finset.sum_const, nsmul_eq_mul, mul_comm] at hsum
  exact hsum

/-- **Discrete Two-Term Euler Bound (Minimum Squared Gradient)**
(`proof/11` Theorem 11.4(a4), `proof/24` Theorem 24.1(a)(ii)):
`min_{0 ≤ n < N} g_n^2 ≤ (J⋆ - J_0) / (c N η) + η L B^2 / (2 c)`. -/
theorem euler_min_grad_sq_two_term_bound
    (J g : ℕ → ℝ) {N : ℕ} (hN : 0 < N) {c η L B Jstar : ℝ}
    (hc : 0 < c) (hη : 0 < η)
    (hstep : ∀ n < N, c * η * (g n) ^ 2 - (L * η ^ 2 / 2) * B ^ 2 ≤ J (n + 1) - J n)
    (hJstar : J N ≤ Jstar) :
    (Finset.range N).inf' (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hN))
        (fun n => (g n) ^ 2) ≤
      (Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c) := by
  have hinf := finset_inf'_le_avg (Finset.range N)
    (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hN)) (fun n => (g n) ^ 2)
  rw [Finset.card_range] at hinf
  exact le_trans hinf (euler_avg_grad_sq_two_term_bound J g hN hc hη hstep hJstar)

/-- **Noise-Floor Absorption Theorem** (`proof/11` Theorem 11.4(a4),
`proof/24` Theorem 24.1(a)(ii)):
if `J_{n+1} - J_n ≥ c η g_n^2 - (L η^2 / 2) stepSq_n` with `stepSq_n ≤ C^2 g_n^2`
(i.e. `‖P F_n‖ ≤ C ‖∇J_n‖_P`), `0 ≤ L`, and `η L C^2 < 2 c`, then the `O(η)` floor is completely
absorbed into `c' = c - η L C^2 / 2 > 0`:
`min_{0 ≤ n < N} g_n^2 ≤ (J⋆ - J_0) / ((c - η L C^2 / 2) N η)`. -/
theorem euler_noise_floor_absorption
    (J g stepSq : ℕ → ℝ) {N : ℕ} (hN : 0 < N) {c η L C Jstar : ℝ}
    (hη : 0 < η) (hL : 0 ≤ L) (hη_small : η * L * C ^ 2 < 2 * c)
    (hstep : ∀ n < N, c * η * (g n) ^ 2 - (L * η ^ 2 / 2) * stepSq n ≤ J (n + 1) - J n)
    (hdom : ∀ n < N, stepSq n ≤ C ^ 2 * (g n) ^ 2)
    (hJstar : J N ≤ Jstar) :
    (Finset.range N).inf' (Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hN))
        (fun n => (g n) ^ 2) ≤
      (Jstar - J 0) / ((c - η * L * C ^ 2 / 2) * (N : ℝ) * η) := by
  have hc' : 0 < c - η * L * C ^ 2 / 2 := by linarith
  have hstep' : ∀ n < N,
      (c - η * L * C ^ 2 / 2) * η * (g n) ^ 2 - (L * η ^ 2 / 2) * (0 : ℝ) ^ 2 ≤
        J (n + 1) - J n := by
    intro n hn
    have hs := hstep n hn
    have hd := hdom n hn
    have hLη : 0 ≤ L * η ^ 2 / 2 := by positivity
    have hmul : (L * η ^ 2 / 2) * stepSq n ≤ (L * η ^ 2 / 2) * (C ^ 2 * (g n) ^ 2) :=
      mul_le_mul_of_nonneg_left hd hLη
    linarith
  have hres := euler_min_grad_sq_two_term_bound J g hN hc' hη hstep' hJstar
  simpa using hres

/-- **Discrete PL / Gradient-Domination Suboptimality Upgrade** (`proof/24` Theorem 24.1(a)(iii)):
under general exponent `α > 0` gradient domination
`g_n ≥ μ_gd * max 0 (J⋆ - J_n - ε_approx)^α` along `n < N`, the discrete two-term bound upgrades
directly to a suboptimality bound `∃ n < N, J⋆ - J_n ≤ ε_approx + μ_gd^{-1/α} * RHS^{1/(2α)}`. -/
theorem euler_pl_suboptimality_upgrade
    (J g : ℕ → ℝ) {N : ℕ} (hN : 0 < N)
    {c η L B Jstar ε_approx μ_gd α : ℝ}
    (hc : 0 < c) (hη : 0 < η) (hμ : 0 < μ_gd) (hα : 0 < α)
    (hg_nonneg : ∀ n < N, 0 ≤ g n)
    (hstep : ∀ n < N, c * η * (g n) ^ 2 - (L * η ^ 2 / 2) * B ^ 2 ≤ J (n + 1) - J n)
    (hJstar : J N ≤ Jstar)
    (hgd : ∀ n < N, μ_gd * (max 0 (Jstar - J n - ε_approx)) ^ α ≤ g n) :
    ∃ n < N,
      Jstar - J n ≤ ε_approx +
        (Real.sqrt ((Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c)) / μ_gd) ^
          (1 / α) := by
  have hne : (Finset.range N).Nonempty :=
    Finset.nonempty_range_iff.mpr (Nat.pos_iff_ne_zero.mp hN)
  have hmin := euler_min_grad_sq_two_term_bound J g hN hc hη hstep hJstar
  obtain ⟨n₀, hn₀_mem, hn₀_eq⟩ := Finset.exists_mem_eq_inf' hne (fun n => (g n) ^ 2)
  have hn₀ : n₀ < N := Finset.mem_range.mp hn₀_mem
  refine ⟨n₀, hn₀, ?_⟩
  rw [hn₀_eq] at hmin
  have hgn₀ : g n₀ ≤ Real.sqrt ((Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c)) := by
    rw [← Real.sqrt_sq (hg_nonneg n₀ hn₀)]
    exact Real.sqrt_le_sqrt hmin
  have hpow_le : (max 0 (Jstar - J n₀ - ε_approx)) ^ α ≤
      Real.sqrt ((Jstar - J 0) / (c * (N : ℝ) * η) + (η * L * B ^ 2) / (2 * c)) / μ_gd := by
    rw [le_div_iff₀ hμ, mul_comm]
    exact le_trans (hgd n₀ hn₀) hgn₀
  have hmax_nonneg : 0 ≤ max 0 (Jstar - J n₀ - ε_approx) := le_max_left 0 _
  have hrpow := Real.rpow_le_rpow (Real.rpow_nonneg hmax_nonneg α) hpow_le
    (le_of_lt (one_div_pos.mpr hα))
  rw [← Real.rpow_mul hmax_nonneg, mul_one_div_cancel (ne_of_gt hα), Real.rpow_one] at hrpow
  have hsub : Jstar - J n₀ - ε_approx ≤ max 0 (Jstar - J n₀ - ε_approx) := le_max_right 0 _
  linarith

/-- **Tabular Bandit Interior Gradient Domination** (`proof/11` Theorem 11.4(a3)):
if `π_a ≥ ε₀ > 0` for all actions `a`, then for every action `a⋆`,
`r(a⋆) - J(π) ≤ ‖∇_θ J(π)‖_2 / ε₀`. -/
theorem tabular_bandit_gradient_domination {A : ℕ}
    {π r : Fin A → ℝ} {ε₀ : ℝ} (hε₀ : 0 < ε₀) (hπ_lb : ∀ a : Fin A, ε₀ ≤ π a) (astar : Fin A) :
    r astar - policyMean π r ≤
      Real.sqrt (∑ a : Fin A, (tabularGrad π r a) ^ 2) / ε₀ := by
  by_cases hpos : 0 ≤ r astar - policyMean π r
  · rw [le_div_iff₀ hε₀, mul_comm]
    have hterm : (ε₀ * (r astar - policyMean π r)) ^ 2 ≤ (tabularGrad π r astar) ^ 2 := by
      unfold tabularGrad centeredReward
      have h1 : ε₀ * (r astar - policyMean π r) ≤ π astar * (r astar - policyMean π r) :=
        mul_le_mul_of_nonneg_right (hπ_lb astar) hpos
      exact sq_le_sq' (by nlinarith) h1
    have hsum : (tabularGrad π r astar) ^ 2 ≤ ∑ a : Fin A, (tabularGrad π r a) ^ 2 :=
      Finset.single_le_sum (fun a _ => sq_nonneg (tabularGrad π r a)) (Finset.mem_univ astar)
    have hle := le_trans hterm hsum
    rw [← Real.sqrt_sq (mul_nonneg (le_of_lt hε₀) hpos)]
    exact Real.sqrt_le_sqrt hle
  · have hrhs : 0 ≤ Real.sqrt (∑ a : Fin A, (tabularGrad π r a) ^ 2) / ε₀ :=
      div_nonneg (Real.sqrt_nonneg _) (le_of_lt hε₀)
    linarith

/-- **Strict Non-Stagnation Separation Witness (Function Approximation / Euclidean `ℝ²`)**
(`proof/24` Theorem 24.1(c)(i)):
there exist valid strict prompt weights `μ ∈ Δ_2°`, positive scales `σ > 0`, and prompt directions
`u_1, u_2 ∈ ℝ^2` such that `Q^P = ⟨∇J, F⟩ = 0` while BOTH `F ≠ 0` and `∇J ≠ 0`
(zero instantaneous progress is strictly weaker than exact drift stagnation). -/
theorem zero_progress_non_stagnation_witness {G : ℕ} (hG : 2 ≤ G) :
    ∃ (μ σ : Fin 2 → ℝ) (u : Fin 2 → Fin 2 → ℝ),
      IsStrictProbVec μ ∧
      (∀ q, 0 < σ q) ∧
      (let gradJ : Fin 2 → ℝ := fun i => ∑ q : Fin 2, μ q * σ q * u q i
       let driftF : Fin 2 → ℝ := fun i => kappaG G * ∑ q : Fin 2, μ q * u q i
       (∑ i : Fin 2, gradJ i * driftF i = 0) ∧ driftF ≠ 0 ∧ gradJ ≠ 0) := by
  refine ⟨![1 / 2, 1 / 2], ![1, 3], ![![3, 0], ![-2, 1]], ?_, ?_, ?_⟩
  · refine ⟨fun q => by fin_cases q <;> simp, ?_⟩
    simp [Fin.sum_univ_two]
    norm_num
  · intro q; fin_cases q <;> simp
  · dsimp
    refine ⟨?_, ?_, ?_⟩
    · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      ring
    · intro hF
      have h0 : (kappaG G * ∑ q : Fin 2, (![1 / 2, 1 / 2] : Fin 2 → ℝ) q *
          (![![3, 0], ![-2, 1]] : Fin 2 → Fin 2 → ℝ) q 0) = 0 := congrFun hF 0
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at h0
      have hk : 0 < kappaG G := kappaG_pos hG
      linarith
    · intro hJ
      have h0 : (∑ q : Fin 2, (![1 / 2, 1 / 2] : Fin 2 → ℝ) q *
          (![1, 3] : Fin 2 → ℝ) q * (![![3, 0], ![-2, 1]] : Fin 2 → Fin 2 → ℝ) q 0) = 0 :=
        congrFun hJ 0
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at h0
      norm_num at h0

/-- **Strict Non-Stagnation Separation Witness (Tabular Softmax `|A| = 3, K = 3`)**
(`proof/11` Corollary 11.7 remark, `proof/24` Theorem 24.1(c)(i)):
even in shared tabular softmax at `π = (1/3, 1/3, 1/3)`, taking `μ = (1/2, 1/3, 1/6)` and
`120°` rewards with scales `σ = (1, 1, 3)` yields `Q = 0` while `F ≠ 0` and `∇J ≠ 0`. -/
theorem tabular_zero_progress_non_stagnation_witness {G : ℕ} (hG : 2 ≤ G) :
    ∃ (π : Fin 3 → ℝ) (μ : Fin 3 → ℝ) (r : Fin 3 → Fin 3 → ℝ),
      IsStrictProbVec π ∧
      IsStrictProbVec μ ∧
      (∀ q, 0 < policyStd π (r q)) ∧
      (let gradJ : Fin 3 → ℝ := fun a => ∑ q : Fin 3, μ q * tabularGrad π (r q) a
       let driftF : Fin 3 → ℝ := fun a =>
         kappaG G * ∑ q : Fin 3, μ q * (1 / policyStd π (r q)) * tabularGrad π (r q) a
       (∑ a : Fin 3, gradJ a * driftF a = 0) ∧ driftF ≠ 0 ∧ gradJ ≠ 0) := by
  let r : Fin 3 → Fin 3 → ℝ
    | 0 => ![(Real.sqrt 6 / 2), -(Real.sqrt 6 / 2), 0]
    | 1 => ![0, (Real.sqrt 6 / 2), -(Real.sqrt 6 / 2)]
    | 2 => ![-((3 * Real.sqrt 6) / 2), 0, (3 * Real.sqrt 6) / 2]
  let μ : Fin 3 → ℝ := ![1 / 2, 1 / 3, 1 / 6]
  have hsq6 : (Real.sqrt 6) ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hrt6_pos : 0 < Real.sqrt 6 := Real.sqrt_pos.mpr (by norm_num)
  have hs0 : policyStd cert120Pi (r 0) = 1 := by
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) * (r 0 a - ∑ b : Fin 3, (1 / 3 : ℝ) * r 0 b) ^ 2 = 1 := by
      simp only [r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring_nf
      rw [hsq6]
      norm_num
    rw [hv, Real.sqrt_one]
  have hs1 : policyStd cert120Pi (r 1) = 1 := by
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) * (r 1 a - ∑ b : Fin 3, (1 / 3 : ℝ) * r 1 b) ^ 2 = 1 := by
      simp only [r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring_nf
      rw [hsq6]
      norm_num
    rw [hv, Real.sqrt_one]
  have hs2 : policyStd cert120Pi (r 2) = 3 := by
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) * (r 2 a - ∑ b : Fin 3, (1 / 3 : ℝ) * r 2 b) ^ 2 = 9 := by
      simp only [r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring_nf
      rw [hsq6]
      norm_num
    rw [hv, show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  refine ⟨cert120Pi, μ, r, cert120Pi_isStrictProbVec, ?_, ?_, ?_⟩
  · refine ⟨fun q => by fin_cases q <;> simp [μ], ?_⟩
    simp [μ, Fin.sum_univ_three]
    norm_num
  · intro q
    fin_cases q <;> simp [hs0, hs1, hs2]
  · dsimp
    refine ⟨?_, ?_, ?_⟩
    · simp only [Fin.sum_univ_three, hs0, hs1, hs2]
      unfold tabularGrad centeredReward policyMean cert120Pi
      simp only [μ, r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val]
      ring
    · intro hF
      have h0 := congrFun hF 0
      simp only [Fin.sum_univ_three, hs0, hs1, hs2, Pi.zero_apply] at h0
      unfold tabularGrad centeredReward policyMean cert120Pi at h0
      simp only [μ, r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val] at h0
      have hk : 0 < kappaG G := kappaG_pos hG
      nlinarith
    · intro hJ
      have h1 := congrFun hJ 1
      simp only [Fin.sum_univ_three, Pi.zero_apply] at h1
      unfold tabularGrad centeredReward policyMean cert120Pi at h1
      simp only [μ, r, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val] at h1
      linarith

/-! ## Section 4: General Probability Space `(Q, μ)` Measure-Operator Sign Law and MDP Reductions -/

/-- Inner product commutes with Bochner integration on a real Hilbert space:
`⟪∫ q, f q ∂μ, y⟫_ℝ = ∫ q, ⟪f q, y⟫_ℝ ∂μ`. -/
lemma inner_bochner_integral_left
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {f : Q → E} (hf : Integrable f μ) (y : E) :
    inner ℝ (∫ q, f q ∂μ) y = ∫ q, inner ℝ (f q) y ∂μ := by
  rw [real_inner_comm]
  have h := (innerSL ℝ y).integral_comp_comm hf
  simpa [innerSL_apply_apply, real_inner_comm] using h.symm

/-- Integrability of `q ↦ ⟪f q, y⟫_ℝ` from Bochner integrability of `f`. -/
lemma integrable_inner_right
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {f : Q → E} (hf : Integrable f μ) (y : E) :
    Integrable (fun q => inner ℝ (f q) y) μ := by
  have h := (innerSL ℝ y).integrable_comp hf
  simpa [Function.comp_def, innerSL_apply_apply, real_inner_comm] using h

/-- **Measure-Operator Sign Law Integral Identity** (`proof/29` Theorem 29.1(2)):
on any measurable space `(Q, μ)` and real Hilbert space `E`,
`⟪∫ σ(q) u(q) dμ, κ_G ∫ u dμ⟫ = κ_G ∫ σ(q) ⟪u(q), ∫ u dμ⟫ dμ`. -/
theorem bochner_progress_integral_eq
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (G : ℕ) {σ : Q → ℝ} {u : Q → E}
    (hσu : Integrable (fun q => σ q • u q) μ) :
    inner ℝ (∫ q, σ q • u q ∂μ) (kappaG G • ∫ r, u r ∂μ) =
      kappaG G * ∫ q, σ q * inner ℝ (u q) (∫ r, u r ∂μ) ∂μ := by
  rw [inner_smul_right, inner_bochner_integral_left μ hσu (∫ r, u r ∂μ)]
  congr 1
  refine integral_congr_ae (Filter.Eventually.of_forall fun q => ?_)
  dsimp only
  rw [inner_smul_left]
  simp

/-- **Measure-Operator Equal-Scale Nonnegativity** (`proof/29` Theorem 29.1(3)):
if `σ(q) = σ₀ > 0` `μ`-a.e. and `u` is Bochner integrable, then
`Q(μ) = κ_G σ₀ ‖∫ u dμ‖^2 ≥ 0`. -/
theorem bochner_equal_scale_nonneg
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {G : ℕ} (hG : 2 ≤ G) {σ : Q → ℝ} {u : Q → E} {σ₀ : ℝ}
    (hσ₀ : 0 < σ₀) (hu : Integrable u μ) (hσ_ae : σ =ᵐ[μ] fun _ => σ₀) :
    inner ℝ (∫ q, σ q • u q ∂μ) (kappaG G • ∫ r, u r ∂μ) =
      kappaG G * σ₀ * ‖∫ q, u q ∂μ‖ ^ 2 ∧
    0 ≤ inner ℝ (∫ q, σ q • u q ∂μ) (kappaG G • ∫ r, u r ∂μ) := by
  have _ := hu
  have hcongr : ∫ q, σ q • u q ∂μ = ∫ q, σ₀ • u q ∂μ :=
    integral_congr_ae (hσ_ae.mono fun q hq => by dsimp only at hq ⊢; rw [hq])
  have heq : inner ℝ (∫ q, σ q • u q ∂μ) (kappaG G • ∫ r, u r ∂μ) =
      kappaG G * σ₀ * ‖∫ q, u q ∂μ‖ ^ 2 := by
    rw [hcongr, integral_smul, inner_smul_left, inner_smul_right, real_inner_self_eq_norm_sq]
    simp only [conj_trivial]
    ring
  refine ⟨heq, ?_⟩
  rw [heq]
  exact mul_nonneg (mul_nonneg (le_of_lt (kappaG_pos hG)) (le_of_lt hσ₀)) (sq_nonneg _)

/-- Bochner covariance identity on a probability space `(Q, μ)`:
`∫ (σ(q) - σ̄) • (u(q) - ū) dμ = ∫ σ(q) • u(q) dμ - σ̄ • ū`. -/
lemma bochner_cov_eq_sub
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q) [IsProbabilityMeasure μ]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {σ : Q → ℝ} {u : Q → E}
    (hσ : Integrable σ μ) (hu : Integrable u μ)
    (hσu : Integrable (fun q => σ q • u q) μ) :
    let σbar := ∫ q, σ q ∂μ
    let ubar := ∫ q, u q ∂μ
    ∫ q, (σ q - σbar) • (u q - ubar) ∂μ = (∫ q, σ q • u q ∂μ) - σbar • ubar := by
  intro σbar ubar
  have h1 : Integrable (fun q => σ q • ubar) μ := hσ.smul_const ubar
  have h2 : Integrable (fun q => σbar • u q) μ := hu.smul σbar
  have h3 : Integrable (fun _ : Q => σbar • ubar) μ := integrable_const (σbar • ubar)
  have hdiff1 : Integrable (fun q => σ q • u q - σ q • ubar) μ := hσu.sub h1
  have hdiff2 : Integrable (fun q => (σ q • u q - σ q • ubar) - σbar • u q) μ := hdiff1.sub h2
  have hexp : (fun q => (σ q - σbar) • (u q - ubar)) =
      (fun q => ((σ q • u q - σ q • ubar) - σbar • u q) + σbar • ubar) := by
    funext q
    rw [sub_smul, smul_sub, smul_sub]
    abel
  rw [hexp, integral_add hdiff2 h3, integral_sub hdiff1 h2, integral_sub hσu h1]
  have hi1 : ∫ q, σ q • ubar ∂μ = σbar • ubar := by
    simpa [σbar] using integral_smul_const σ ubar
  have hi2 : ∫ q, σbar • u q ∂μ = σbar • ubar := integral_smul σbar u
  have hi3 : ∫ _ : Q, σbar • ubar ∂μ = σbar • ubar := by
    simp [integral_const]
  rw [hi1, hi2, hi3]
  abel

/-- **Universal Bochner Covariance Decomposition** (`proof/29` Proposition 29.4(1)):
on any probability space `(Q, μ)` and complete real inner product space `E`,
`∫ σ(q) ⟪u(q), ∫ u dμ⟫ dμ = (∫ σ dμ) ‖∫ u dμ‖^2 + ⟪∫ (σ(q) - σ̄)(u(q) - ū) dμ, ∫ u dμ⟫`. -/
theorem bochner_covariance_decomposition
    {Q E : Type*} [MeasurableSpace Q] (μ : Measure Q) [IsProbabilityMeasure μ]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    {σ : Q → ℝ} {u : Q → E}
    (hσ : Integrable σ μ) (hu : Integrable u μ)
    (hσu : Integrable (fun q => σ q • u q) μ) :
    let σbar := ∫ q, σ q ∂μ
    let ubar := ∫ q, u q ∂μ
    ∫ q, σ q * inner ℝ (u q) ubar ∂μ =
      σbar * ‖ubar‖ ^ 2 + inner ℝ (∫ q, (σ q - σbar) • (u q - ubar) ∂μ) ubar := by
  intro σbar ubar
  rw [bochner_cov_eq_sub μ hσ hu hσu, inner_sub_left, inner_smul_left,
      real_inner_self_eq_norm_sq, inner_bochner_integral_left μ hσu ubar]
  simp only [conj_trivial]
  have hlhs : ∫ q, inner ℝ (σ q • u q) ubar ∂μ = ∫ q, σ q * inner ℝ (u q) ubar ∂μ := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun q => ?_)
    dsimp only
    rw [inner_smul_left]
    simp
  rw [hlhs]
  ring

/-! ### Outcome-Reward MDP Trajectory Log-Derivative Cancellation & Martingale Score Orthogonality -/

/-- `H`-step MDP trajectory density/probability `ρ₀(s₀) ∏_{t=0}^{H-1} π(a_t | h_t) P(s_{t+1} | h_t, a_t)`. -/
def mdpTrajectoryProb {H : ℕ} (ρ₀ : ℝ) (π Ptrans : Fin H → ℝ) : ℝ :=
  ρ₀ * ∏ t : Fin H, (π t * Ptrans t)

/-- **Outcome-Reward MDP Log-Ratio Transition-Kernel Cancellation** (`proof/29` Theorem 29.2(1)):
the log-probability difference of any trajectory between two policy parameterizations cancels both
the initial distribution `ρ₀` and the unknown environment transition kernel `Ptrans`. -/
theorem mdp_trajectory_log_ratio_cancellation {H : ℕ}
    {ρ₀ : ℝ} {π₁ π₂ Ptrans : Fin H → ℝ}
    (hρ : ρ₀ ≠ 0) (hπ₁ : ∀ t, π₁ t ≠ 0) (hπ₂ : ∀ t, π₂ t ≠ 0) (hP : ∀ t, Ptrans t ≠ 0) :
    Real.log (mdpTrajectoryProb ρ₀ π₁ Ptrans) - Real.log (mdpTrajectoryProb ρ₀ π₂ Ptrans) =
      ∑ t : Fin H, (Real.log (π₁ t) - Real.log (π₂ t)) := by
  unfold mdpTrajectoryProb
  have hprod₁ : ∏ t : Fin H, (π₁ t * Ptrans t) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun t _ => mul_ne_zero (hπ₁ t) (hP t)
  have hprod₂ : ∏ t : Fin H, (π₂ t * Ptrans t) ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr fun t _ => mul_ne_zero (hπ₂ t) (hP t)
  rw [Real.log_mul hρ hprod₁, Real.log_mul hρ hprod₂,
      Real.log_prod fun t _ => mul_ne_zero (hπ₁ t) (hP t),
      Real.log_prod fun t _ => mul_ne_zero (hπ₂ t) (hP t)]
  have hsum₁ : ∑ t : Fin H, Real.log (π₁ t * Ptrans t) =
      (∑ t : Fin H, Real.log (π₁ t)) + ∑ t : Fin H, Real.log (Ptrans t) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => Real.log_mul (hπ₁ t) (hP t)
  have hsum₂ : ∑ t : Fin H, Real.log (π₂ t * Ptrans t) =
      (∑ t : Fin H, Real.log (π₂ t)) + ∑ t : Fin H, Real.log (Ptrans t) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => Real.log_mul (hπ₂ t) (hP t)
  rw [hsum₁, hsum₂, Finset.sum_sub_distrib]
  ring

/-- **Outcome-Reward MDP Fréchet Log-Derivative Transition-Kernel Cancellation**
(`proof/29` Theorem 29.2(1)):
the Fréchet derivative of the trajectory log-density `θ ↦ log(ρ₀ ∏_t π_θ(a_t | h_t) P(s_{t+1} | h_t, a_t))`
at `θ₀` equals `∑_{t=0}^{H-1} (π_{θ₀}(a_t | h_t))⁻¹ • Dπ_t(θ₀)`, completely independent of `ρ₀`
and the unknown environment transition kernel `Ptrans`. -/
theorem mdp_trajectory_fderiv_log_cancellation
    {Θ : Type*} [NormedAddCommGroup Θ] [NormedSpace ℝ Θ] {H : ℕ}
    {ρ₀ : ℝ} {π : Fin H → Θ → ℝ} {dπ : Fin H → Θ →L[ℝ] ℝ} {Ptrans : Fin H → ℝ} {θ₀ : Θ}
    (hρ : ρ₀ ≠ 0) (hP : ∀ t, Ptrans t ≠ 0)
    (hπ_ne : ∀ t, π t θ₀ ≠ 0)
    (hπ_deriv : ∀ t, HasFDerivAt (π t) (dπ t) θ₀) :
    HasFDerivAt (fun θ => Real.log (mdpTrajectoryProb ρ₀ (fun t => π t θ) Ptrans))
      (∑ t : Fin H, (π t θ₀)⁻¹ • dπ t) θ₀ := by
  have hev_all : ∀ᶠ θ in nhds θ₀, ∀ t : Fin H, π t θ ≠ 0 := by
    rw [Filter.eventually_all]
    intro t
    exact (hπ_deriv t).continuousAt.eventually_ne (hπ_ne t)
  have hev_eq :
      (fun θ => Real.log (mdpTrajectoryProb ρ₀ (fun t => π t θ) Ptrans)) =ᶠ[nhds θ₀]
      (fun θ => (Real.log ρ₀ + ∑ t : Fin H, Real.log (Ptrans t)) +
        ∑ t : Fin H, Real.log (π t θ)) := by
    refine hev_all.mono fun θ hθ => ?_
    dsimp only [mdpTrajectoryProb]
    have hprod : ∏ t : Fin H, (π t θ * Ptrans t) ≠ 0 :=
      Finset.prod_ne_zero_iff.mpr fun t _ => mul_ne_zero (hθ t) (hP t)
    rw [Real.log_mul hρ hprod, Real.log_prod fun t _ => mul_ne_zero (hθ t) (hP t)]
    have hsum : ∑ t : Fin H, Real.log (π t θ * Ptrans t) =
        (∑ t : Fin H, Real.log (π t θ)) + ∑ t : Fin H, Real.log (Ptrans t) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => Real.log_mul (hθ t) (hP t)
    rw [hsum]
    ring
  have hsum_deriv : HasFDerivAt (fun θ => ∑ t : Fin H, Real.log (π t θ))
      (∑ t : Fin H, (π t θ₀)⁻¹ • dπ t) θ₀ := by
    have hterm : ∀ t ∈ (Finset.univ : Finset (Fin H)),
        HasFDerivAt (fun θ => Real.log (π t θ)) ((π t θ₀)⁻¹ • dπ t) θ₀ :=
      fun t _ => (hπ_deriv t).log (hπ_ne t)
    have hraw := HasFDerivAt.sum hterm
    have hfn : (∑ i ∈ (Finset.univ : Finset (Fin H)), fun θ => Real.log (π i θ)) =
        (fun θ => ∑ t : Fin H, Real.log (π t θ)) := by
      funext θ
      simp
    rwa [hfn] at hraw
  have hconst_add := (hasFDerivAt_const (Real.log ρ₀ + ∑ t : Fin H, Real.log (Ptrans t)) θ₀).add
    hsum_deriv
  rw [zero_add] at hconst_add
  exact hconst_add.congr_of_eventuallyEq hev_eq

/-- **Two-Step Martingale-Difference Score Orthogonality** (`proof/29` Theorem 29.2(2)):
when the second-step score satisfies conditional zero-mean `∑_{a₂} π₂(a₂ | h₁) • S₂(h₁, a₂) = 0`
for every history `h₁`, the cross term vanishes and
`𝔼[⟪S₁ + S₂, v⟫^2] = 𝔼[⟪S₁, v⟫^2] + 𝔼[⟪S₂, v⟫^2]`. -/
theorem two_step_martingale_score_orthogonality
    {H₁ A₂ E : Type*} [Fintype H₁] [Fintype A₂]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (p₁ : H₁ → ℝ) (π₂ : H₁ → A₂ → ℝ) (S₁ : H₁ → E) (S₂ : H₁ → A₂ → E) (v : E)
    (h_cond_zero : ∀ h₁ : H₁, ∑ a₂ : A₂, π₂ h₁ a₂ • S₂ h₁ a₂ = 0) :
    ∑ h₁ : H₁, ∑ a₂ : A₂, (p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₁ h₁ + S₂ h₁ a₂) v) ^ 2 =
      (∑ h₁ : H₁, ∑ a₂ : A₂, (p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₁ h₁) v) ^ 2) +
      (∑ h₁ : H₁, ∑ a₂ : A₂, (p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₂ h₁ a₂) v) ^ 2) := by
  have hcross :
      ∑ h₁ : H₁, ∑ a₂ : A₂,
          (p₁ h₁ * π₂ h₁ a₂) * (2 * inner ℝ (S₁ h₁) v * inner ℝ (S₂ h₁ a₂) v) = 0 := by
    refine Finset.sum_eq_zero fun h₁ _ => ?_
    have hrow :
        ∑ a₂ : A₂, (p₁ h₁ * π₂ h₁ a₂) * (2 * inner ℝ (S₁ h₁) v * inner ℝ (S₂ h₁ a₂) v) =
          (2 * p₁ h₁ * inner ℝ (S₁ h₁) v) * inner ℝ (∑ a₂ : A₂, π₂ h₁ a₂ • S₂ h₁ a₂) v := by
      rw [sum_inner, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a₂ _ => ?_
      rw [inner_smul_left]
      simp only [conj_trivial]
      ring
    rw [hrow, h_cond_zero h₁, inner_zero_left, mul_zero]
  have hexpand : ∀ h₁ : H₁, ∀ a₂ : A₂,
      (p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₁ h₁ + S₂ h₁ a₂) v) ^ 2 =
        ((p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₁ h₁) v) ^ 2 +
         (p₁ h₁ * π₂ h₁ a₂) * (inner ℝ (S₂ h₁ a₂) v) ^ 2) +
        (p₁ h₁ * π₂ h₁ a₂) * (2 * inner ℝ (S₁ h₁) v * inner ℝ (S₂ h₁ a₂) v) := by
    intro h₁ a₂
    rw [inner_add_left]
    ring
  simp_rw [hexpand, Finset.sum_add_distrib]
  rw [hcross, add_zero]

/-- **Multi-Step (`H`-Step) Martingale-Difference Score Variance Additivity on Measure Spaces**
(`proof/29` Theorem 29.2(2)):
on any measure space `(Ω, P)`, if step scores `S_0, …, S_{H-1} : Ω → E` satisfy pairwise
martingale orthogonality `∫ ⟪S_t(ω), v⟫ ⟪S_{t'}(ω), v⟫ dP = 0` for all `t ≠ t'`, then
`∫ ⟪∑_t S_t(ω), v⟫^2 dP = ∑_t ∫ ⟪S_t(ω), v⟫^2 dP`. -/
theorem multistep_martingale_score_orthogonality
    {Ω E : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {H : ℕ} (S : Fin H → Ω → E) (v : E)
    (hint_prod : ∀ t t' : Fin H,
      Integrable (fun ω => inner ℝ (S t ω) v * inner ℝ (S t' ω) v) P)
    (horth : ∀ t t' : Fin H, t ≠ t' →
      ∫ ω, inner ℝ (S t ω) v * inner ℝ (S t' ω) v ∂P = 0) :
    ∫ ω, (inner ℝ (∑ t : Fin H, S t ω) v) ^ 2 ∂P =
      ∑ t : Fin H, ∫ ω, (inner ℝ (S t ω) v) ^ 2 ∂P := by
  have hpoint : (fun ω => (inner ℝ (∑ t : Fin H, S t ω) v) ^ 2) =
      fun ω => ∑ t : Fin H, ∑ t' : Fin H, inner ℝ (S t ω) v * inner ℝ (S t' ω) v := by
    funext ω
    rw [sum_inner, sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [Finset.mul_sum]
  rw [hpoint, integral_finsetSum _ fun t _ =>
      integrable_finsetSum _ fun t' _ => hint_prod t t']
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [integral_finsetSum _ fun t' _ => hint_prod t t']
  rw [Finset.sum_eq_single t]
  · simp [sq]
  · intro t' _ htt'
    exact horth t t' (Ne.symm htt')
  · intro ht
    exact False.elim (ht (Finset.mem_univ t))

/-! ### Bounded Step-Reward (`|r| ≤ 1`) Discounted MDP Value-Amplification Anti-Learning Certificate -/

/-- Immediate step rewards `r : Fin 5 → Fin 3 → ℝ` bounded by `|r(s, a)| ≤ 1`
(`proof/29` Theorem 29.3(2)). -/
def dmdpReward : Fin 5 → Fin 3 → ℝ
  | 0 => ![1, -1, 0]
  | 1 => ![0, 1, -1]
  | 2 => ![-1, 0, 1]
  | 3 => ![1, 1, 1]
  | 4 => ![-1, -1, -1]

/-- Initial state distribution `ρ₀ = (1/2, 3/10, 1/5, 0, 0)` on `Fin 5`. -/
noncomputable def dmdpRho0 : Fin 5 → ℝ := ![1 / 2, 3 / 10, 1 / 5, 0, 0]

/-- Transition kernel `P(s' | s, a)` on `Fin 5`: states `0, 1` reset to `ρ₀`; state `2` routes to
absorbing states `4` (`r = -1`) and `3` (`r = +1`). -/
noncomputable def dmdpTrans : Fin 5 → Fin 3 → Fin 5 → ℝ
  | 0, _ => dmdpRho0
  | 1, _ => dmdpRho0
  | 2, 0 => ![0, 0, 0, 0, 1]
  | 2, 1 => ![0, 0, 0, 1 / 2, 1 / 2]
  | 2, 2 => ![0, 0, 0, 1, 0]
  | 3, _ => ![0, 0, 0, 1, 0]
  | 4, _ => ![0, 0, 0, 0, 1]

/-- Exact Bellman state-value function `V^π = (0, 0, 0, 10, -10)` at `γ = 9/10` and uniform `π`. -/
noncomputable def dmdpV : Fin 5 → ℝ := ![0, 0, 0, 10, -10]

/-- Exact Bellman action-value function `Q^π(s, a) = r(s, a) + γ ∑_{s'} P(s' | s, a) V^π(s')`. -/
noncomputable def dmdpQ (s : Fin 5) (a : Fin 3) : ℝ :=
  dmdpReward s a + (9 / 10 : ℝ) * ∑ s' : Fin 5, dmdpTrans s a s' * dmdpV s'

/-- Exact normalized discounted state visitation measure `d_π^γ = (5/28, 3/28, 2/28, 9/28, 9/28)`. -/
noncomputable def dmdpVisitation : Fin 5 → ℝ := ![5 / 28, 3 / 28, 2 / 28, 9 / 28, 9 / 28]

/-- Local normalized advantage gradient direction `u_s(0) ∈ ℝ^3` for shared state-tied softmax
policy `π_θ(a | s) = softmax(θ)_a` at `θ = 0` (`u_s = 0` when `σ_s = 0`). -/
noncomputable def dmdpUnitDir (s : Fin 5) : Fin 3 → ℝ :=
  if policyStd cert120Pi (dmdpQ s) = 0 then 0
  else fun a => tabularGrad cert120Pi (dmdpQ s) a / policyStd cert120Pi (dmdpQ s)

/-- **Bounded-Reward Discounted MDP Value-Amplification Anti-Learning Certificate**
(`proof/29` Theorem 29.3(2)):
for the 5-state, 3-action discounted MDP (`γ = 9/10`),
1. Every immediate reward satisfies `|r(s, a)| ≤ 1`, and all three active decision states `s = 0,1,2`
   have identical single-step reward standard deviation (`√(2/3)`);
2. Every transition row is a valid probability vector, `V^π` satisfies the exact Bellman equation,
   and `d_π^γ` satisfies the exact stationary discounted visitation equation;
3. Long-horizon Bellman propagation amplifies state `2`'s advantage scale by `1/(1 - γ) = 10`
   (`σ_2 = 10 σ_0`), causing strict anti-learning on `J_γ`:
   `dJ_γ/dt = -(145 / 1176) * √(2/3) * κ_G < 0` for all `G ≥ 2`. -/
theorem discounted_mdp_value_amplification_anti_learning {G : ℕ} (hG : 2 ≤ G) :
    (∀ s : Fin 5, ∀ a : Fin 3, |dmdpReward s a| ≤ 1) ∧
    (policyStd cert120Pi (dmdpReward 0) = policyStd cert120Pi (dmdpReward 1) ∧
     policyStd cert120Pi (dmdpReward 1) = policyStd cert120Pi (dmdpReward 2)) ∧
    (∀ s : Fin 5, ∀ a : Fin 3, IsProbVec (dmdpTrans s a)) ∧
    (∀ s : Fin 5, dmdpV s = policyMean cert120Pi (dmdpQ s)) ∧
    IsProbVec dmdpVisitation ∧
    (∀ s' : Fin 5,
      dmdpVisitation s' = (1 - (9 / 10 : ℝ)) * dmdpRho0 s' +
        (9 / 10 : ℝ) * ∑ s : Fin 5, dmdpVisitation s *
          ∑ a : Fin 3, cert120Pi a * dmdpTrans s a s') ∧
    (policyStd cert120Pi (dmdpQ 2) = 10 * policyStd cert120Pi (dmdpQ 0)) ∧
    ((kappaG G / (1 - (9 / 10 : ℝ))) *
      ∑ s : Fin 5, ∑ s' : Fin 5,
        dmdpVisitation s * dmdpVisitation s' * policyStd cert120Pi (dmdpQ s) *
          (∑ a : Fin 3, dmdpUnitDir s a * dmdpUnitDir s' a) =
      -(145 / 1176 : ℝ) * Real.sqrt (2 / 3 : ℝ) * kappaG G) ∧
    ((kappaG G / (1 - (9 / 10 : ℝ))) *
      ∑ s : Fin 5, ∑ s' : Fin 5,
        dmdpVisitation s * dmdpVisitation s' * policyStd cert120Pi (dmdpQ s) *
          (∑ a : Fin 3, dmdpUnitDir s a * dmdpUnitDir s' a) < 0) := by
  have hQ0 : dmdpQ 0 = ![1, -1, 0] := by
    funext a
    fin_cases a <;>
      (simp only [dmdpQ, dmdpReward, dmdpTrans, dmdpRho0, dmdpV, Fin.sum_univ_five,
         Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num)
  have hQ1 : dmdpQ 1 = ![0, 1, -1] := by
    funext a
    fin_cases a <;>
      (simp only [dmdpQ, dmdpReward, dmdpTrans, dmdpRho0, dmdpV, Fin.sum_univ_five,
         Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num)
  have hQ2 : dmdpQ 2 = ![-10, 0, 10] := by
    funext a
    fin_cases a <;>
      (simp only [dmdpQ, dmdpReward, dmdpTrans, dmdpV, Fin.sum_univ_five,
         Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num)
  have hQ3 : dmdpQ 3 = ![10, 10, 10] := by
    funext a
    fin_cases a <;>
      (simp only [dmdpQ, dmdpReward, dmdpTrans, dmdpV, Fin.sum_univ_five,
         Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num)
  have hQ4 : dmdpQ 4 = ![-10, -10, -10] := by
    funext a
    fin_cases a <;>
      (simp only [dmdpQ, dmdpReward, dmdpTrans, dmdpV, Fin.sum_univ_five,
         Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; norm_num)
  have hstd0 : policyStd cert120Pi (dmdpQ 0) = Real.sqrt (2 / 3 : ℝ) := by
    rw [hQ0]
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    congr 1
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num
  have hstd1 : policyStd cert120Pi (dmdpQ 1) = Real.sqrt (2 / 3 : ℝ) := by
    rw [hQ1]
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    congr 1
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num
  have hstd2 : policyStd cert120Pi (dmdpQ 2) = 10 * Real.sqrt (2 / 3 : ℝ) := by
    rw [hQ2]
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) *
        ((![-10, 0, 10] : Fin 3 → ℝ) a -
          ∑ b : Fin 3, (1 / 3 : ℝ) * (![-10, 0, 10] : Fin 3 → ℝ) b) ^ 2 =
        10 ^ 2 * (2 / 3 : ℝ) := by
      simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      norm_num
    rw [hv, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  have hstd3 : policyStd cert120Pi (dmdpQ 3) = 0 := by
    rw [hQ3]
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) *
        ((![10, 10, 10] : Fin 3 → ℝ) a -
          ∑ b : Fin 3, (1 / 3 : ℝ) * (![10, 10, 10] : Fin 3 → ℝ) b) ^ 2 = 0 := by
      simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      norm_num
    rw [hv, Real.sqrt_zero]
  have hstd4 : policyStd cert120Pi (dmdpQ 4) = 0 := by
    rw [hQ4]
    unfold policyStd policyVar centeredReward policyMean cert120Pi
    have hv : ∑ a : Fin 3, (1 / 3 : ℝ) *
        ((![-10, -10, -10] : Fin 3 → ℝ) a -
          ∑ b : Fin 3, (1 / 3 : ℝ) * (![-10, -10, -10] : Fin 3 → ℝ) b) ^ 2 = 0 := by
      simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      norm_num
    rw [hv, Real.sqrt_zero]
  have hrt_pos : 0 < Real.sqrt (2 / 3 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  have hrt_ne : Real.sqrt (2 / 3 : ℝ) ≠ 0 := ne_of_gt hrt_pos
  have hrt_sq : (Real.sqrt (2 / 3 : ℝ)) ^ 2 = 2 / 3 := Real.sq_sqrt (by norm_num)
  have hu0 : dmdpUnitDir 0 = fun a => (![1, -1, 0] : Fin 3 → ℝ) a / (3 * Real.sqrt (2 / 3 : ℝ)) := by
    unfold dmdpUnitDir
    rw [hstd0]
    simp only [hrt_ne, ↓reduceIte]
    rw [hQ0]
    funext a
    unfold tabularGrad centeredReward policyMean cert120Pi
    fin_cases a
    · simp [Fin.sum_univ_three]; field_simp
    · simp [Fin.sum_univ_three]; ring
    · simp [Fin.sum_univ_three]
  have hu1 : dmdpUnitDir 1 = fun a => (![0, 1, -1] : Fin 3 → ℝ) a / (3 * Real.sqrt (2 / 3 : ℝ)) := by
    unfold dmdpUnitDir
    rw [hstd1]
    simp only [hrt_ne, ↓reduceIte]
    rw [hQ1]
    funext a
    unfold tabularGrad centeredReward policyMean cert120Pi
    fin_cases a
    · simp [Fin.sum_univ_three]
    · simp [Fin.sum_univ_three]; field_simp
    · simp [Fin.sum_univ_three]; ring
  have hu2 : dmdpUnitDir 2 = fun a => (![-1, 0, 1] : Fin 3 → ℝ) a / (3 * Real.sqrt (2 / 3 : ℝ)) := by
    unfold dmdpUnitDir
    have h10ne : 10 * Real.sqrt (2 / 3 : ℝ) ≠ 0 := mul_ne_zero (by norm_num) hrt_ne
    rw [hstd2]
    simp only [h10ne, ↓reduceIte]
    rw [hQ2]
    funext a
    unfold tabularGrad centeredReward policyMean cert120Pi
    fin_cases a
    · simp [Fin.sum_univ_three]; field_simp [hrt_ne]
    · simp [Fin.sum_univ_three]
    · simp [Fin.sum_univ_three]; field_simp [hrt_ne]
  have hu3 : dmdpUnitDir 3 = 0 := by
    unfold dmdpUnitDir
    simp only [hstd3, ↓reduceIte]
  have hu4 : dmdpUnitDir 4 = 0 := by
    unfold dmdpUnitDir
    simp only [hstd4, ↓reduceIte]
  have hrate :
      (kappaG G / (1 - (9 / 10 : ℝ))) *
        ∑ s : Fin 5, ∑ s' : Fin 5,
          dmdpVisitation s * dmdpVisitation s' * policyStd cert120Pi (dmdpQ s) *
            (∑ a : Fin 3, dmdpUnitDir s a * dmdpUnitDir s' a) =
        -(145 / 1176 : ℝ) * Real.sqrt (2 / 3 : ℝ) * kappaG G := by
    simp only [Fin.sum_univ_five, hstd0, hstd1, hstd2, hstd3, hstd4,
      hu0, hu1, hu2, hu3, hu4, dmdpVisitation]
    simp only [Pi.zero_apply, Fin.sum_univ_three]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    field_simp [hrt_ne]
    rw [hrt_sq]
    ring
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, hrate, ?_⟩
  · intro s a
    fin_cases s <;> fin_cases a <;> simp [dmdpReward]
  · have hr0 : dmdpReward 0 = dmdpQ 0 := hQ0.symm
    have hr1 : dmdpReward 1 = dmdpQ 1 := hQ1.symm
    have hr2 : policyStd cert120Pi (dmdpReward 2) = Real.sqrt (2 / 3 : ℝ) := by
      unfold policyStd policyVar centeredReward policyMean cert120Pi dmdpReward
      congr 1
      simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      norm_num
    rw [hr0, hr1, hstd0, hstd1, hr2]
    exact ⟨rfl, rfl⟩
  · intro s a
    fin_cases s <;> fin_cases a <;>
      (refine ⟨fun s' => by fin_cases s' <;> norm_num [dmdpTrans, dmdpRho0],
       by
         simp only [dmdpTrans, dmdpRho0, Fin.sum_univ_five, Matrix.cons_val_zero,
           Matrix.cons_val_one, Matrix.cons_val]; norm_num⟩)
  · intro s
    fin_cases s <;>
      (simp only [dmdpV, policyMean, cert120Pi, dmdpQ, dmdpReward, dmdpTrans, dmdpRho0,
         Fin.sum_univ_three, Fin.sum_univ_five, Matrix.cons_val_zero, Matrix.cons_val_one,
         Matrix.cons_val]; norm_num)
  · refine ⟨fun s => by fin_cases s <;> norm_num [dmdpVisitation], ?_⟩
    simp only [dmdpVisitation, Fin.sum_univ_five, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val]
    norm_num
  · intro s'
    fin_cases s' <;>
      (simp only [dmdpVisitation, dmdpRho0, cert120Pi, dmdpTrans, Fin.sum_univ_five,
         Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val];
       norm_num)
  · rw [hstd2, hstd0]
  · rw [hrate]
    have hk : 0 < kappaG G := kappaG_pos hG
    nlinarith

end GRPO.SignLaw

end
