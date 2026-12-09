module

public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic

/-!
# GRPO Formalization Prelude

Shared foundational definitions and algebraic lemmas for the Lean 4 formalization of
`grpo-convergence-dynamics` (covering Tabular Softmax, Function Approximation,
Infinite Context/State Spaces, A Priori Anti-Learning Criteria, and Positive Stochastic Rates).
-/

@[expose] public section

namespace GRPO

open scoped BigOperators

/-- Group-size baseline contraction factor `κ_G = 1 - 1/G`. -/
noncomputable def kappaG (G : ℕ) : ℝ :=
  1 - 1 / (G : ℝ)

lemma kappaG_pos {G : ℕ} (hG : 2 ≤ G) : 0 < kappaG G := by
  unfold kappaG
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hG_gt1 : (1 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hdiv : 1 / (G : ℝ) < 1 := by
    rw [div_lt_one hG_pos]
    exact hG_gt1
  linarith

lemma kappaG_le_one (G : ℕ) : kappaG G ≤ 1 := by
  unfold kappaG
  have hnonneg : (0 : ℝ) ≤ 1 / (G : ℝ) := by positivity
  linarith

/-- Probability vector on `Fin n` (simplex `Δ_n`). -/
def IsProbVec {n : ℕ} (p : Fin n → ℝ) : Prop :=
  (∀ i, 0 ≤ p i) ∧ (∑ i, p i = 1)

/-- Strictly positive interior probability vector on `Fin n` (`Δ_n°`). -/
def IsStrictProbVec {n : ℕ} (p : Fin n → ℝ) : Prop :=
  (∀ i, 0 < p i) ∧ (∑ i, p i = 1)

lemma IsStrictProbVec.isProbVec {n : ℕ} {p : Fin n → ℝ} (hp : IsStrictProbVec p) :
    IsProbVec p :=
  ⟨fun i => le_of_lt (hp.1 i), hp.2⟩

/-- Expected reward `J_q(π) = ∑_a π_a r_a` under a finite distribution `π`. -/
def policyMean {A : ℕ} (π r : Fin A → ℝ) : ℝ :=
  ∑ a, π a * r a

/-- Centered reward `r̃(a) = r(a) - J(π)`. -/
def centeredReward {A : ℕ} (π r : Fin A → ℝ) : Fin A → ℝ :=
  fun a => r a - policyMean π r

/-- Policy reward variance `Var_π(r) = ∑_a π_a (r_a - r̄)^2`. -/
def policyVar {A : ℕ} (π r : Fin A → ℝ) : ℝ :=
  ∑ a, π a * (centeredReward π r a) ^ 2

/-- Policy reward standard deviation `σ_π(r) = √(Var_π(r))`. -/
noncomputable def policyStd {A : ℕ} (π r : Fin A → ℝ) : ℝ :=
  Real.sqrt (policyVar π r)

lemma policyVar_nonneg {A : ℕ} {π : Fin A → ℝ} (hπ : ∀ a, 0 ≤ π a) (r : Fin A → ℝ) :
    0 ≤ policyVar π r := by
  unfold policyVar
  exact Finset.sum_nonneg (fun a _ => mul_nonneg (hπ a) (sq_nonneg _))

lemma centeredReward_expectation_zero {A : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (r : Fin A → ℝ) :
    ∑ a, π a * centeredReward π r a = 0 := by
  unfold centeredReward policyMean
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul, sub_self]

/-- Tabular softmax gradient `(Π r)_a = π_a (r_a - r̄)`. -/
def tabularGrad {A : ℕ} (π r : Fin A → ℝ) : Fin A → ℝ :=
  fun a => π a * centeredReward π r a

lemma tabularGrad_sum_zero {A : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1) (r : Fin A → ℝ) :
    ∑ a, tabularGrad π r a = 0 :=
  centeredReward_expectation_zero hsum r

/-- Weighted `π^2`-inner product `⟨x, y⟩_{π^2} = ∑_a π_a^2 x_a y_a`. -/
def piSqInner {A : ℕ} (π x y : Fin A → ℝ) : ℝ :=
  ∑ a, (π a) ^ 2 * x a * y a

/-- Hyperbolic scale-heterogeneity scalar `τ(κ) = (√κ - 1)/(√κ + 1) ∈ [0, 1)` for `κ ≥ 1`. -/
noncomputable def tauScale (κ : ℝ) : ℝ :=
  (Real.sqrt κ - 1) / (Real.sqrt κ + 1)

lemma tauScale_nonneg {κ : ℝ} (hκ : 1 ≤ κ) : 0 ≤ tauScale κ := by
  unfold tauScale
  have h1 : (1 : ℝ) ≤ Real.sqrt κ := by
    simpa using Real.sqrt_le_sqrt hκ
  have hden : 0 < Real.sqrt κ + 1 := by linarith
  exact div_nonneg (by linarith) (le_of_lt hden)

lemma tauScale_lt_one {κ : ℝ} (hκ : 1 ≤ κ) : tauScale κ < 1 := by
  unfold tauScale
  have h1 : (1 : ℝ) ≤ Real.sqrt κ := by
    simpa using Real.sqrt_le_sqrt hκ
  have hden : 0 < Real.sqrt κ + 1 := by linarith
  rw [div_lt_one hden]
  linarith

end GRPO

end
