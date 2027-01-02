module

public import GRPO.Prelude
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.Complex.Trigonometric
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.Data.Fin.VecNotation

/-!
# GRPO Pillar II (Part A): Sample-Std Pathwise Identities, Finite-G Bias & Binary RLVR Phase Transition

This module provides a 100% `sorry`-free Lean 4 (`v4.35.0` + Mathlib4) formalization of the first half
of Pillar II of `grpo-convergence-dynamics`:

1. **Universal FA Pathwise Covariance Identity, NPG Realizable Nonnegativity & Rational Certificates**
   (`proof/15-sample-bias.md` Props 15.1–15.3, `proof/24-fa-trichotomy-sample-bias.md` Theorem 24.2):
   - Pathwise covariance identity `⟨g^(S), ∇J⟩_P = w · Cov̂_G(x, ⟨S, ∇J⟩_P)` for all `G ≥ 1`;
   - Tabular specialization and uniform-policy nonnegativity `⟨g, Πr⟩ = w s^2 / |A| ≥ 0`;
   - `L^2_0(π)` orthogonal decomposition `x = x_∥ + x_⊥` and NPG pathwise nonnegativity
     `⟨g^(S), ∇J⟩_{F^†} = w s^2 ≥ 0` whenever `x_⊥ = 0`;
   - Exact rational separation certificates:
     (a) Non-uniform tabular Euclidean `-597 / 722 < 0` (Prop 15.3);
     (b) Realizable feature linear softmax Euclidean `-16 / 529 < 0` vs NPG `+1 / 2 > 0` (Thm 24.2(c)(i));
     (c) Unrealizable reward NPG `-3 < 0` (Thm 24.2(c)(ii)).

2. **Exact Finite-G Four-Index Covariance Identity, Group-Equivariant Sign Migration & G=3 Sign Reversal**
   (`proof/15` Theorems 15.5–15.8, `proof/24` Theorems 24.3(a),(c) & 24.4):
   - Four-index decomposition and exact finite-`G` covariance identity
     `Cov(N_q, δ_{q,G}) = ((G - 1) / G^3) [G w_{3,q} - J_q^(3) + 3 σ_q^2 ∇J_q]`;
   - Group-equivariant + involution-odd + Score-compatible positive-scaling sign migration
     `Q_samp^P = (c_G / κ_G) Q_pop^P` with prompt-independent `c_G > 0` for all `G ≥ 2`;
   - Exact `G = 3` finite-sample sign-reversal certificates (`Q_pop(G=3) > 0` while `Q_samp(G=3) < 0`)
     for both tabular softmax (Thm 15.8) and heterogeneous-policy linear-softmax FA (Thm 24.3(c)).

3. **Pure Binary `{0,1}` RLVR `G ∈ {2,3}` Global Immunity Phase Transition, `G = 4` Distortion & `K = 2` Collapse**
   (`proof/21-general-param.md` Theorem 21.2, `proof/26-fa-basins-cones.md` Theorem 26.2,
    `proof/29-infinite-sign-law-apriori-iff.md` Theorem 29.10):
   - Exact binomial weight identities: `w_{2,0}(p) = p(1-p)`, `w_{3,0}(p) = √2 p(1-p)` (giving global
     `Q_samp^P ≥ 0` immunity for arbitrary architectures & context distributions), and
     `w_{4,0}(p) = √3 p(1-p) - (2√3 - 3)(p(1-p))^2` with `2√3 - 3 > 0`;
   - `K = 2, d = 1` binary logistic std-ratio `γ(θ) = cosh((b-θ)/2) / cosh(θ/2)` (`b > 0`) strict
     monotonicity, exact range `(e^{-b/2}, e^{b/2})`, unique true optimum `θ*_J` (`J(θ*_J) > μ₁`)
     in the exponential collapse band `μ₂ / μ₁ ∈ (e^{-b}, e^{-b/2}]`, global surrogate positivity
     `J̃'(θ) > 0` on all of `ℝ`, and anti-learning `Q(θ) < 0` on `(θ*_J, ∞)` (and along trajectories
     starting at `θ(0) ≥ θ*_J`).
-/

@[expose] public section

namespace GRPO.SampleBias

open scoped BigOperators

/-! ## Section 1: Universal FA Pathwise Covariance Identity & NPG Realizable Nonnegativity -/

/-- Matrix-vector product `(P v)_i = ∑_j P_{ij} v_j` on `Fin d → ℝ`. -/
def matVec {d : ℕ} (P : Fin d → Fin d → ℝ) (v : Fin d → ℝ) : Fin d → ℝ :=
  fun i => ∑ j, P i j * v j

/-- Bilinear inner product `⟨u, v⟩_P = uᵀ P v = ∑_{i,j} u_i P_{ij} v_j`. -/
def matInner {d : ℕ} (P : Fin d → Fin d → ℝ) (u v : Fin d → ℝ) : ℝ :=
  ∑ i, ∑ j, u i * P i j * v j

/-- Standard Euclidean inner product `⟨u, v⟩_2 = ∑_i u_i v_i`. -/
def eucInner {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i, u i * v i

/-- Identity matrix on `Fin d`. -/
def idMat (d : ℕ) : Fin d → Fin d → ℝ :=
  fun i j => if i = j then 1 else 0

lemma matInner_eq_sum_matVec {d : ℕ} (P : Fin d → Fin d → ℝ) (u v : Fin d → ℝ) :
    matInner P u v = ∑ i, u i * matVec P v i := by
  unfold matInner matVec
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => by ring

lemma matInner_idMat {d : ℕ} (u v : Fin d → ℝ) :
    matInner (idMat d) u v = eucInner u v := by
  unfold matInner idMat eucInner
  refine Finset.sum_congr rfl fun i _ => ?_
  simp

lemma matInner_symm {d : ℕ} {P : Fin d → Fin d → ℝ} (hP : ∀ i j, P i j = P j i)
    (u v : Fin d → ℝ) :
    matInner P u v = matInner P v u := by
  unfold matInner
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hP j i]
  ring

/-- Empirical mean `f̄_G = (1/G) ∑_{i=1}^G f_i` over a group of size `G`. -/
noncomputable def empMean {G : ℕ} (f : Fin G → ℝ) : ℝ :=
  (∑ i, f i) / (G : ℝ)

/-- Empirical covariance `Cov̂_G(f, h) = (1/G) ∑_{i=1}^G (f_i - f̄_G)(h_i - h̄_G)`. -/
noncomputable def empCov {G : ℕ} (f h : Fin G → ℝ) : ℝ :=
  (∑ i, (f i - empMean f) * (h i - empMean h)) / (G : ℝ)

/-- Empirical variance `Var̂_G(f) = Cov̂_G(f, f)`. -/
noncomputable def empVar {G : ℕ} (f : Fin G → ℝ) : ℝ :=
  empCov f f

lemma empVar_nonneg {G : ℕ} (f : Fin G → ℝ) : 0 ≤ empVar f := by
  unfold empVar empCov
  refine div_nonneg ?_ (Nat.cast_nonneg G)
  refine Finset.sum_nonneg fun i _ => mul_self_nonneg _

lemma sum_sub_empMean_eq_zero {G : ℕ} (hG : 1 ≤ G) (f : Fin G → ℝ) :
    ∑ i, (f i - empMean f) = 0 := by
  have hG0 : (G : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (lt_of_lt_of_le Nat.zero_lt_one hG))
  unfold empMean
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_div_cancel₀ _ hG0, sub_self]

lemma sub_empMean_shift {G : ℕ} (hG : 1 ≤ G) (f : Fin G → ℝ) (c : ℝ) (i : Fin G) :
    (f i - c) - empMean (fun k => f k - c) = f i - empMean f := by
  have hG0 : (G : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (lt_of_lt_of_le Nat.zero_lt_one hG))
  unfold empMean
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [sub_div, mul_div_cancel_left₀ c hG0]
  ring

lemma empCov_eq_left_centered {G : ℕ} (hG : 1 ≤ G) (f h : Fin G → ℝ) :
    empCov f h = (∑ i, (f i - empMean f) * h i) / (G : ℝ) := by
  unfold empCov
  congr 1
  have hzero : ∑ i, (f i - empMean f) * empMean h = 0 := by
    rw [← Finset.sum_mul, sum_sub_empMean_eq_zero hG f, zero_mul]
  have hsplit :
      ∑ i, (f i - empMean f) * (h i - empMean h) =
        (∑ i, (f i - empMean f) * h i) - ∑ i, (f i - empMean f) * empMean h := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hsplit, hzero, sub_zero]

lemma empCov_add_right {G : ℕ} (f h₁ h₂ : Fin G → ℝ) :
    empCov f (fun i => h₁ i + h₂ i) = empCov f h₁ + empCov f h₂ := by
  unfold empCov empMean
  rw [← add_div]
  congr 1
  rw [Finset.sum_add_distrib, add_div, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => by ring

lemma empVar_shift_sub {G : ℕ} (hG : 1 ≤ G) (f : Fin G → ℝ) (c : ℝ) :
    empVar (fun i => f i - c) = empVar f := by
  unfold empVar empCov
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sub_empMean_shift hG f c i]

/-- General Function-Approximation sample-std GRPO update vector along a sample path `path`:
`g^(S)_j = (w / G) ∑_{i=1}^G (r(a_i) - R̄) S_j(a_i)`. -/
noncomputable def faSampleGrad {α : Type*} {G d : ℕ}
    (r : α → ℝ) (S : α → Fin d → ℝ) (w : ℝ) (path : Fin G → α) : Fin d → ℝ :=
  fun j =>
    (w / (G : ℝ)) *
      ∑ i : Fin G, (r (path i) - empMean (fun k => r (path k))) * S (path i) j

/-- **Theorem 24.2(a) (Universal FA Pathwise Covariance Identity)**.
For any `G ≥ 1`, any weight `w` (in particular `w ≥ 0`), any baseline `rbar` (`x(a) = r(a) - rbar`),
any matrix `P`, any vector `gradJ`, and every sample path `path : Fin G → α`:
`⟨g^(S), gradJ⟩_P = w · Cov̂_G(x, ⟨S, gradJ⟩_P)`. -/
theorem thm24_2a_fa_pathwise_cov_identity {α : Type*} {G d : ℕ} (hG : 1 ≤ G)
    (r : α → ℝ) (rbar : ℝ) (S : α → Fin d → ℝ) (P : Fin d → Fin d → ℝ)
    (gradJ : Fin d → ℝ) (w : ℝ) (path : Fin G → α) :
    matInner P (faSampleGrad r S w path) gradJ =
      w * empCov (fun i => r (path i) - rbar) (fun i => matInner P (S (path i)) gradJ) := by
  rw [empCov_eq_left_centered hG]
  rw [matInner_eq_sum_matVec]
  unfold faSampleGrad
  have hshift :
      ∀ i : Fin G,
        (r (path i) - rbar) - empMean (fun k => r (path k) - rbar) =
          r (path i) - empMean (fun k => r (path k)) :=
    fun i => sub_empMean_shift hG (fun k => r (path k)) rbar i
  simp_rw [hshift]
  have hswap :
      (∑ j : Fin d,
          ((w / (G : ℝ)) *
              ∑ i : Fin G, (r (path i) - empMean (fun k => r (path k))) * S (path i) j) *
            matVec P gradJ j) =
        (w / (G : ℝ)) *
          ∑ i : Fin G,
            (r (path i) - empMean (fun k => r (path k))) * matInner P (S (path i)) gradJ := by
    simp_rw [matInner_eq_sum_matVec]
    calc
      (∑ j : Fin d,
          ((w / (G : ℝ)) *
              ∑ i : Fin G, (r (path i) - empMean (fun k => r (path k))) * S (path i) j) *
            matVec P gradJ j)
          = (w / (G : ℝ)) *
              ∑ j : Fin d,
                (∑ i : Fin G, (r (path i) - empMean (fun k => r (path k))) * S (path i) j) *
                  matVec P gradJ j := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
      _ = (w / (G : ℝ)) *
            ∑ j : Fin d, ∑ i : Fin G,
              (r (path i) - empMean (fun k => r (path k))) *
                (S (path i) j * matVec P gradJ j) := by
            congr 1
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun i _ => by ring
      _ = (w / (G : ℝ)) *
            ∑ i : Fin G,
              (r (path i) - empMean (fun k => r (path k))) *
                (∑ j : Fin d, S (path i) j * matVec P gradJ j) := by
            congr 1
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [← Finset.mul_sum]
  rw [hswap]
  ring

/-- Tabular softmax score `S_a(b) = 1_{a=b} - π_b`. -/
def tabularScore {A : ℕ} (π : Fin A → ℝ) (a : Fin A) : Fin A → ℝ :=
  fun b => (if a = b then 1 else 0) - π b

/-- Tabular sample-std update vector `g = (w / G) ∑_{i=1}^G (R_i - R̄) (e_{a_i} - π)`. -/
noncomputable def tabularSampleGrad {A G : ℕ}
    (π r : Fin A → ℝ) (w : ℝ) (path : Fin G → Fin A) : Fin A → ℝ :=
  faSampleGrad r (tabularScore π) w path

/-- **Theorem 15.1 (Tabular Pathwise Progress Identity)**.
For any policy `π`, any `G ≥ 1`, any weight `w`, and any sample path `path`:
`⟨g, Πr⟩ = (w / G) [ ∑_i π_{a_i} x_i^2 - (1 / G)(∑_i x_i)(∑_i π_{a_i} x_i) ]`,
where `x_i = r(a_i) - r̄`. -/
theorem thm15_1_tabular_pathwise_identity {A G : ℕ} (hG : 1 ≤ G)
    (π r : Fin A → ℝ) (w : ℝ) (path : Fin G → Fin A) :
    let x := centeredReward π r
    eucInner (tabularSampleGrad π r w path) (tabularGrad π r) =
      (w / (G : ℝ)) *
        ((∑ i : Fin G, π (path i) * (x (path i)) ^ 2) -
          (1 / (G : ℝ)) * (∑ i : Fin G, x (path i)) *
            (∑ i : Fin G, π (path i) * x (path i))) := by
  intro x
  rw [← matInner_idMat]
  unfold tabularSampleGrad
  rw [thm24_2a_fa_pathwise_cov_identity hG r (policyMean π r) (tabularScore π) (idMat A)
    (tabularGrad π r) w path]
  have hscore_inner :
      ∀ a : Fin A,
        matInner (idMat A) (tabularScore π a) (tabularGrad π r) =
          π a * x a - ∑ b : Fin A, (π b) ^ 2 * x b := by
    intro a
    rw [matInner_idMat]
    unfold eucInner tabularScore tabularGrad
    simp_rw [sub_mul]
    rw [Finset.sum_sub_distrib]
    congr 1
    · simp [x, centeredReward]
    · refine Finset.sum_congr rfl fun b _ => ?_
      dsimp [x]
      ring
  simp_rw [hscore_inner]
  rw [empCov_eq_left_centered hG]
  have hxdef : ∀ i : Fin G, r (path i) - policyMean π r = x (path i) := fun _ => rfl
  simp_rw [hxdef]
  set κ : ℝ := ∑ b : Fin A, (π b) ^ 2 * x b
  have hkill :
      ∑ i : Fin G, (x (path i) - empMean (fun k => x (path k))) * (π (path i) * x (path i) - κ) =
        ∑ i : Fin G, (x (path i) - empMean (fun k => x (path k))) * (π (path i) * x (path i)) := by
    have h1 :
        ∑ i : Fin G, (x (path i) - empMean (fun k => x (path k))) * (π (path i) * x (path i) - κ) =
          (∑ i : Fin G, (x (path i) - empMean (fun k => x (path k))) * (π (path i) * x (path i))) -
            (∑ i : Fin G, (x (path i) - empMean (fun k => x (path k)))) * κ := by
      rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [h1, sum_sub_empMean_eq_zero hG (fun k => x (path k)), zero_mul, sub_zero]
  rw [hkill]
  unfold empMean
  have h2 :
      ∑ i : Fin G,
          (x (path i) - (∑ k : Fin G, x (path k)) / (G : ℝ)) * (π (path i) * x (path i)) =
        (∑ i : Fin G, π (path i) * (x (path i)) ^ 2) -
          ((∑ k : Fin G, x (path k)) / (G : ℝ)) * (∑ i : Fin G, π (path i) * x (path i)) := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [h2]
  ring

/-- **Corollary 15.2 (Uniform Tabular Policy Pathwise Nonnegativity)**.
If `π_a ≡ 1 / A` (`A ≥ 1`, `G ≥ 1`, `w ≥ 0`), then on every sample path
`⟨g, Πr⟩ = w s^2 / A ≥ 0`, where `s^2 = Var̂_G(r)`. -/
theorem cor15_2_uniform_tabular_pathwise_nonneg {A G : ℕ} (hA : 1 ≤ A) (hG : 1 ≤ G)
    {π : Fin A → ℝ} (hπ : ∀ a, π a = 1 / (A : ℝ)) (r : Fin A → ℝ)
    {w : ℝ} (hw : 0 ≤ w) (path : Fin G → Fin A) :
    eucInner (tabularSampleGrad π r w path) (tabularGrad π r) =
      w * empVar (fun i => r (path i)) / (A : ℝ) ∧
    0 ≤ eucInner (tabularSampleGrad π r w path) (tabularGrad π r) := by
  have hA_pos : (0 : ℝ) < (A : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hA)
  have hEq :
      eucInner (tabularSampleGrad π r w path) (tabularGrad π r) =
        w * empVar (fun i => r (path i)) / (A : ℝ) := by
    rw [thm15_1_tabular_pathwise_identity hG π r w path]
    simp_rw [hπ]
    rw [← empVar_shift_sub hG (fun i => r (path i)) (policyMean π r)]
    set x : Fin A → ℝ := centeredReward π r
    have hvar :
        empVar (fun i => x (path i)) =
          ((∑ i : Fin G, (x (path i)) ^ 2) -
            (1 / (G : ℝ)) * (∑ i : Fin G, x (path i)) ^ 2) / (G : ℝ) := by
      unfold empVar
      rw [empCov_eq_left_centered hG]
      congr 1
      unfold empMean
      have hsub :
          ∑ i : Fin G, (x (path i) - (∑ k : Fin G, x (path k)) / (G : ℝ)) * x (path i) =
            (∑ i : Fin G, (x (path i)) ^ 2) -
              ((∑ k : Fin G, x (path k)) / (G : ℝ)) * (∑ i : Fin G, x (path i)) := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hsub]
      ring
    change (w / (G : ℝ)) *
        ((∑ i : Fin G, 1 / (A : ℝ) * (x (path i)) ^ 2) -
          (1 / (G : ℝ)) * (∑ i : Fin G, x (path i)) *
            (∑ i : Fin G, 1 / (A : ℝ) * x (path i))) =
      w * empVar (fun i => x (path i)) / (A : ℝ)
    rw [hvar, ← Finset.mul_sum, ← Finset.mul_sum]
    ring
  refine ⟨hEq, ?_⟩
  rw [hEq]
  exact div_nonneg (mul_nonneg hw (empVar_nonneg _)) (le_of_lt hA_pos)

/-- Fisher information matrix `F_{ij} = ∑_a π_a S_i(a) S_j(a)`. -/
def fisherMat {A d : ℕ} (π : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → Fin d → ℝ :=
  fun i j => ∑ a : Fin A, π a * S a i * S a j

/-- Function-approximation policy gradient `(∇J)_j = ∑_a π_a x(a) S_j(a)`. -/
def faGradJ {A d : ℕ} (π x : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → ℝ :=
  fun j => ∑ a : Fin A, π a * x a * S a j

/-- Score-subspace orthogonal projection `x_∥(a) = ⟨S(a), ∇J⟩_{F^†}`. -/
def npgProjPar {A d : ℕ} (π x : Fin A → ℝ) (S : Fin A → Fin d → ℝ)
    (Fpinv : Fin d → Fin d → ℝ) : Fin A → ℝ :=
  fun a => matInner Fpinv (S a) (faGradJ π x S)

/-- Orthogonal residual `x_⊥(a) = x(a) - x_∥(a)`. -/
def npgProjPerp {A d : ℕ} (π x : Fin A → ℝ) (S : Fin A → Fin d → ℝ)
    (Fpinv : Fin d → Fin d → ℝ) : Fin A → ℝ :=
  fun a => x a - npgProjPar π x S Fpinv a

/-- **Theorem 24.2(b) (NPG `L^2_0(π)` Orthogonal Decomposition & Pathwise Identity)**.
Given a generalized inverse `Fpinv` satisfying `F (Fpinv ∇J) = ∇J`:
1. `x_⊥` is `L^2(π)`-orthogonal to every score coordinate: `∑_a π_a x_⊥(a) S_j(a) = 0`;
2. On every sample path (`G ≥ 1`):
   `⟨g^(S), ∇J⟩_{F^†} = w · Var̂_G(x_∥) + w · Cov̂_G(x_∥, x_⊥)`. -/
theorem thm24_2b_npg_orthogonal_decomposition {A G d : ℕ} (hG : 1 ≤ G)
    (π r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) (Fpinv : Fin d → Fin d → ℝ)
    (hFpinv :
      matVec (fisherMat π S) (matVec Fpinv (faGradJ π (centeredReward π r) S)) =
        faGradJ π (centeredReward π r) S)
    (w : ℝ) (path : Fin G → Fin A) :
    let x := centeredReward π r
    let xPar := npgProjPar π x S Fpinv
    let xPerp := npgProjPerp π x S Fpinv
    (∀ j : Fin d, ∑ a : Fin A, π a * xPerp a * S a j = 0) ∧
    (matInner Fpinv (faSampleGrad r S w path) (faGradJ π x S) =
      w * empVar (fun i => xPar (path i)) +
        w * empCov (fun i => xPar (path i)) (fun i => xPerp (path i))) := by
  intro x xPar xPerp
  constructor
  · intro j
    have hj :
        ∑ k : Fin d,
          (∑ a : Fin A, π a * S a j * S a k) * matVec Fpinv (faGradJ π x S) k =
        faGradJ π x S j := congr_fun hFpinv j
    have hexp :
        (∑ a : Fin A, π a * xPar a * S a j) =
          ∑ k : Fin d,
            (∑ a : Fin A, π a * S a j * S a k) * matVec Fpinv (faGradJ π x S) k := by
      unfold xPar npgProjPar
      simp_rw [matInner_eq_sum_matVec]
      calc
        (∑ a : Fin A, π a * (∑ k : Fin d, S a k * matVec Fpinv (faGradJ π x S) k) * S a j)
            = ∑ a : Fin A, ∑ k : Fin d,
                (π a * S a j * S a k) * matVec Fpinv (faGradJ π x S) k := by
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.mul_sum, Finset.sum_mul]
              refine Finset.sum_congr rfl fun k _ => by ring
        _ = ∑ k : Fin d,
              (∑ a : Fin A, π a * S a j * S a k) * matVec Fpinv (faGradJ π x S) k := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [← Finset.sum_mul]
    have hdiff :
        (∑ a : Fin A, π a * xPerp a * S a j) =
          faGradJ π x S j - ∑ a : Fin A, π a * xPar a * S a j := by
      unfold xPerp npgProjPerp faGradJ
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => by ring
    rw [hdiff, hexp, hj, sub_self]
  · rw [thm24_2a_fa_pathwise_cov_identity hG r (policyMean π r) S Fpinv (faGradJ π x S) w path]
    have hdecomp : ∀ i : Fin G, r (path i) - policyMean π r = xPar (path i) + xPerp (path i) := by
      intro i
      change x (path i) = xPar (path i) + (x (path i) - xPar (path i))
      ring
    have hpar : ∀ i : Fin G, matInner Fpinv (S (path i)) (faGradJ π x S) = xPar (path i) :=
      fun _ => rfl
    simp_rw [hdecomp, hpar]
    have hcov_symm : ∀ f h : Fin G → ℝ, empCov f h = empCov h f := by
      intro f h
      unfold empCov
      congr 1
      refine Finset.sum_congr rfl fun i _ => by ring
    rw [hcov_symm, empCov_add_right]
    unfold empVar
    ring

/-- **Theorem 24.2(b) (Score-Compatible / Realizable NPG Pathwise Nonnegativity)**.
Whenever `x_⊥ = 0` (`∀ a, npgProjPerp π x S Fpinv a = 0`, which holds for ALL policies on tabular
softmax and ALL realizable linear-softmax rewards `r = Φ ψ + c`) and `w ≥ 0`, on EVERY sample path:
`⟨g^(S), ∇J⟩_{F^†} = w · s^2 ≥ 0`, where `s^2 = Var̂_G(r)`. -/
theorem thm24_2b_npg_realizable_pathwise_nonneg {A G d : ℕ} (hG : 1 ≤ G)
    (π r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) (Fpinv : Fin d → Fin d → ℝ)
    (hRealizable : ∀ a : Fin A, npgProjPerp π (centeredReward π r) S Fpinv a = 0)
    {w : ℝ} (hw : 0 ≤ w) (path : Fin G → Fin A) :
    matInner Fpinv (faSampleGrad r S w path) (faGradJ π (centeredReward π r) S) =
      w * empVar (fun i => r (path i)) ∧
    0 ≤ matInner Fpinv (faSampleGrad r S w path) (faGradJ π (centeredReward π r) S) := by
  have hxEq :
      ∀ a : Fin A,
        matInner Fpinv (S a) (faGradJ π (centeredReward π r) S) = centeredReward π r a := by
    intro a
    have h0 := hRealizable a
    unfold npgProjPerp npgProjPar at h0
    linarith
  have hId :
      matInner Fpinv (faSampleGrad r S w path) (faGradJ π (centeredReward π r) S) =
        w * empVar (fun i => r (path i)) := by
    rw [thm24_2a_fa_pathwise_cov_identity hG r (policyMean π r) S Fpinv
      (faGradJ π (centeredReward π r) S) w path]
    simp_rw [hxEq]
    change w * empVar (fun i => r (path i) - policyMean π r) = w * empVar (fun i => r (path i))
    rw [empVar_shift_sub hG]
  refine ⟨hId, ?_⟩
  rw [hId]
  exact mul_nonneg hw (empVar_nonneg _)

/-! ### Exact Rational Separation Certificates (Prop 15.3 & Theorem 24.2(c)(i)-(ii)) -/

/-- Policy `π = (8/19, 9/19, 1/19, 1/19)` from Proposition 15.3. -/
noncomputable def pi15_3 : Fin 4 → ℝ := ![8 / 19, 9 / 19, 1 / 19, 1 / 19]

/-- Reward `r = (-4, 5, 4, -5)` from Proposition 15.3 & Theorem 24.2(c)(ii). -/
def r15_3 : Fin 4 → ℝ := ![-4, 5, 4, -5]

/-- Sample path `(3, 0)` (`G = 2`) from Proposition 15.3. -/
def path15_3 : Fin 2 → Fin 4 := ![3, 0]

/-- **Proposition 15.3 (Non-Uniform Tabular Euclidean Negative Pathwise Certificate)**.
With `A = 4`, `π = (8/19, 9/19, 1/19, 1/19)`, `r = (-4, 5, 4, -5)`, `G = 2`, `path = (3, 0)`,
and `δ = 0` (`s = 1/2`, `w = 2`):
`π` is a valid interior probability vector, `s^2 = 1/4`, `∇J = Πr ≠ 0`, and
`⟨g, Πr⟩ = -597 / 722 < 0`. -/
theorem prop15_3_nonuniform_tabular_negative_cert :
    IsStrictProbVec pi15_3 ∧
    empVar (fun i => r15_3 (path15_3 i)) = 1 / 4 ∧
    tabularGrad pi15_3 r15_3 0 ≠ 0 ∧
    eucInner (tabularSampleGrad pi15_3 r15_3 2 path15_3) (tabularGrad pi15_3 r15_3) =
      -597 / 722 ∧
    (-597 / 722 : ℝ) < 0 := by
  refine ⟨?_, ?_, ?_, ?_, by norm_num⟩
  · refine ⟨?_, ?_⟩
    · intro i; fin_cases i <;> norm_num [pi15_3]
    · simp [pi15_3, Fin.sum_univ_four]; norm_num
  · simp [empVar, empCov, empMean, r15_3, path15_3, Fin.sum_univ_two]
    norm_num
  · simp [tabularGrad, centeredReward, policyMean, pi15_3, r15_3, Fin.sum_univ_four]
    norm_num
  · simp [eucInner, tabularSampleGrad, faSampleGrad, tabularScore, tabularGrad, centeredReward,
      policyMean, empMean, pi15_3, r15_3, path15_3, Fin.sum_univ_four, Fin.sum_univ_two]
    norm_num

/-- Non-product integer feature matrix `Φ = [(0,0), (2,0), (1,1), (2,1)]` (`A = 4, d = 2`)
from Theorem 24.2(c). -/
def phi24_2 : Fin 4 → Fin 2 → ℝ :=
  ![![0, 0], ![2, 0], ![1, 1], ![2, 1]]

/-- Exact linear-softmax policy `π = (1/23, 4/23, 6/23, 12/23)` at `θ = (log 2, log 3)`. -/
noncomputable def pi24_2 : Fin 4 → ℝ := ![1 / 23, 4 / 23, 6 / 23, 12 / 23]

/-- Score function `S(a) = ϕ(a) - ∑_{a'} π_{a'} ϕ(a')` for the linear-softmax model `phi24_2`. -/
noncomputable def score24_2 (a : Fin 4) : Fin 2 → ℝ :=
  fun j => phi24_2 a j - ∑ b : Fin 4, pi24_2 b * phi24_2 b j

/-- Exact inverse Fisher matrix `F^{-1} = [[115/36, -23/108], [-23/108, 1909/324]]`. -/
noncomputable def finv24_2 : Fin 2 → Fin 2 → ℝ :=
  ![![115 / 36, -23 / 108], ![-23 / 108, 1909 / 324]]

/-- Realizable reward `r = Φ ψ_true` with `ψ_true = (1, -3)` (`r = (0, 2, -2, -1)`). -/
def rReal24_2 : Fin 4 → ℝ :=
  fun a => ∑ j : Fin 2, phi24_2 a j * (![1, -3] : Fin 2 → ℝ) j

/-- Sample path `(0, 3)` (`G = 2`) for Theorem 24.2(c)(i). -/
def path24_2_i : Fin 2 → Fin 4 := ![0, 3]

/-- Sample path `(0, 1)` (`G = 2`) for Theorem 24.2(c)(ii). -/
def path24_2_ii : Fin 2 → Fin 4 := ![0, 1]

lemma finv24_2_is_exact_inverse :
    ∀ i k : Fin 2,
      (∑ j : Fin 2, fisherMat pi24_2 score24_2 i j * finv24_2 j k) = idMat 2 i k := by
  intro i k
  fin_cases i <;> fin_cases k <;>
    simp [fisherMat, score24_2, phi24_2, pi24_2, finv24_2, idMat,
      Fin.sum_univ_four, Fin.sum_univ_two] <;>
    norm_num

/-- **Theorem 24.2(c)(i) (Realizable Feature Linear-Softmax Rational Separation Certificate)**.
On `Φ = [(0,0), (2,0), (1,1), (2,1)]`, `π = (1/23, 4/23, 6/23, 12/23)`, realizable reward
`r = Φ (1, -3)ᵀ`, path `(0, 3)` (`s = 1/2`, `w = 2`, `δ = 0`):
- `x_⊥ ≡ 0` (exact score compatibility);
- Euclidean inner product `⟨g^(S), ∇J⟩_2 = -16 / 529 < 0`;
- NPG inner product `⟨g^(S), ∇J⟩_{F^{-1}} = 1 / 2 > 0`. -/
theorem thm24_2c_i_realizable_fa_separation_cert :
    let x := centeredReward pi24_2 rReal24_2
    let gJ := faGradJ pi24_2 x score24_2
    let gS := faSampleGrad rReal24_2 score24_2 2 path24_2_i
    IsStrictProbVec pi24_2 ∧
    empVar (fun i => rReal24_2 (path24_2_i i)) = 1 / 4 ∧
    (∀ a : Fin 4, npgProjPerp pi24_2 x score24_2 finv24_2 a = 0) ∧
    eucInner gS gJ = -16 / 529 ∧
    (-16 / 529 : ℝ) < 0 ∧
    matInner finv24_2 gS gJ = 1 / 2 ∧
    (0 : ℝ) < 1 / 2 := by
  intro x gJ gS
  refine ⟨?_, ?_, ?_, ?_, by norm_num, ?_, by norm_num⟩
  · refine ⟨?_, ?_⟩
    · intro a; fin_cases a <;> norm_num [pi24_2]
    · simp [pi24_2, Fin.sum_univ_four]; norm_num
  · simp [empVar, empCov, empMean, rReal24_2, phi24_2, path24_2_i, Fin.sum_univ_two]
    norm_num
  · intro a
    fin_cases a <;>
      simp [npgProjPerp, npgProjPar, x, centeredReward, policyMean, faGradJ, matInner,
        rReal24_2, score24_2, phi24_2, pi24_2, finv24_2, Fin.sum_univ_four, Fin.sum_univ_two] <;>
      norm_num
  · simp [gS, gJ, x, eucInner, faSampleGrad, faGradJ, centeredReward, policyMean, empMean,
      rReal24_2, score24_2, phi24_2, pi24_2, path24_2_i, Fin.sum_univ_four, Fin.sum_univ_two]
    norm_num
  · simp [gS, gJ, x, matInner, faSampleGrad, faGradJ, centeredReward, policyMean, empMean,
      rReal24_2, score24_2, phi24_2, pi24_2, finv24_2, path24_2_i,
      Fin.sum_univ_four, Fin.sum_univ_two]
    norm_num

/-- **Theorem 24.2(c)(ii) (Unrealizable Reward Negative NPG Pathwise Certificate)**.
On the same linear-softmax model `Φ, π, F^{-1}`, with unrealizable reward `r = (-4, 5, 4, -5)`
and path `(0, 1)` (`s^2 = 81/4`, `s = 9/2`, `w = 2/9`, `δ = 0`):
`x_⊥ ≠ 0`, and even the NPG inner product is strictly negative:
`⟨g^(S), ∇J⟩_{F^{-1}} = -3 < 0`. -/
theorem thm24_2c_ii_unrealizable_fa_npg_negative_cert :
    let x := centeredReward pi24_2 r15_3
    let gJ := faGradJ pi24_2 x score24_2
    let gS := faSampleGrad r15_3 score24_2 (2 / 9) path24_2_ii
    empVar (fun i => r15_3 (path24_2_ii i)) = 81 / 4 ∧
    npgProjPerp pi24_2 x score24_2 finv24_2 0 ≠ 0 ∧
    matInner finv24_2 gS gJ = -3 ∧
    (-3 : ℝ) < 0 := by
  intro x gJ gS
  refine ⟨?_, ?_, ?_, by norm_num⟩
  · simp [empVar, empCov, empMean, r15_3, path24_2_ii, Fin.sum_univ_two]
    norm_num
  · simp [npgProjPerp, npgProjPar, x, centeredReward, policyMean, faGradJ, matInner,
      r15_3, score24_2, phi24_2, pi24_2, finv24_2, Fin.sum_univ_four, Fin.sum_univ_two]
    norm_num
  · simp [gS, gJ, x, matInner, faSampleGrad, faGradJ, centeredReward, policyMean, empMean,
      r15_3, score24_2, phi24_2, pi24_2, finv24_2, path24_2_ii,
      Fin.sum_univ_four, Fin.sum_univ_two]
    norm_num

/-! ## Section 2: Exact Finite-G Covariance Identity, Equivariant Sign Migration & G=3 Reversal -/

/-- Product probability `∏_{i=1}^G π(a_i)` of a `G`-sample path `tup : Fin G → Fin A`. -/
def prodProb {A G : ℕ} (π : Fin A → ℝ) (tup : Fin G → Fin A) : ℝ :=
  ∏ i : Fin G, π (tup i)

/-- Finite-`G` expectation `𝔼_{a_{1:G} ~ π^{⊗G}}[F(a_{1:G})]` of a scalar observable. -/
def prodExpect {A G : ℕ} (π : Fin A → ℝ) (F : (Fin G → Fin A) → ℝ) : ℝ :=
  ∑ tup : Fin G → Fin A, prodProb π tup * F tup

/-- Finite-`G` expectation of a `d`-dimensional vector observable. -/
def prodExpectVec {A G d : ℕ} (π : Fin A → ℝ) (F : (Fin G → Fin A) → Fin d → ℝ) : Fin d → ℝ :=
  fun l => prodExpect π (fun tup => F tup l)

lemma prodProb_sum_one {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1) :
    ∑ tup : Fin G → Fin A, prodProb π tup = 1 := by
  unfold prodProb
  rw [← Fintype.prod_sum (fun (_ : Fin G) (a : Fin A) => π a)]
  simp [hsum]

/-- Master factorized expectation identity on `Fin G → Fin A`:
`𝔼[∏_{r=1}^G φ_r(a_r)] = ∏_{r=1}^G (∑_a π_a φ_r(a))`. -/
lemma prodExpect_factor {A G : ℕ} (π : Fin A → ℝ) (φ : Fin G → Fin A → ℝ) :
    prodExpect π (fun tup => ∏ r : Fin G, φ r (tup r)) =
      ∏ r : Fin G, ∑ a : Fin A, π a * φ r a := by
  unfold prodExpect prodProb
  calc
    (∑ tup : Fin G → Fin A, (∏ r : Fin G, π (tup r)) * (∏ r : Fin G, φ r (tup r)))
        = ∑ tup : Fin G → Fin A, ∏ r : Fin G, (π (tup r) * φ r (tup r)) := by
          refine Finset.sum_congr rfl fun tup _ => (Finset.prod_mul_distrib).symm
    _ = ∏ r : Fin G, ∑ a : Fin A, π a * φ r a :=
          (Fintype.prod_sum (fun (r : Fin G) (a : Fin A) => π a * φ r a)).symm

/-- Single-index marginal expectation `𝔼[f(a_i)] = ∑_a π_a f(a)`. -/
lemma prodExpect_single {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (f : Fin A → ℝ) (i : Fin G) :
    prodExpect π (fun tup => f (tup i)) = ∑ a : Fin A, π a * f a := by
  let φ : Fin G → Fin A → ℝ := fun r a => if r = i then f a else 1
  have hrew :
      (fun tup : Fin G → Fin A => f (tup i)) = fun tup => ∏ r : Fin G, φ r (tup r) := by
    funext tup
    dsimp [φ]
    symm
    simp
  rw [hrew, prodExpect_factor π φ]
  dsimp [φ]
  rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
  simp only [↓reduceIte]
  have herase :
      ∏ r ∈ Finset.univ.erase i, (∑ a : Fin A, π a * if r = i then f a else 1) = 1 := by
    refine Finset.prod_eq_one fun r hr => ?_
    have hne : r ≠ i := Finset.ne_of_mem_erase hr
    simp [hne, hsum]
  rw [herase, mul_one]

/-- Two-index expectation `𝔼[f(a_i) g(a_j)]` for same vs distinct indices. -/
lemma prodExpect_pair {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (f g : Fin A → ℝ) (i j : Fin G) :
    prodExpect π (fun tup => f (tup i) * g (tup j)) =
      if i = j then ∑ a : Fin A, π a * (f a * g a)
      else (∑ a : Fin A, π a * f a) * (∑ a : Fin A, π a * g a) := by
  split_ifs with hij
  · subst hij
    exact prodExpect_single hsum (fun a => f a * g a) i
  · let φ : Fin G → Fin A → ℝ :=
      fun r a => (if r = i then f a else 1) * (if r = j then g a else 1)
    have hrew :
        (fun tup : Fin G → Fin A => f (tup i) * g (tup j)) =
          fun tup => ∏ r : Fin G, φ r (tup r) := by
      funext tup
      dsimp [φ]
      rw [Finset.prod_mul_distrib]
      simp
    rw [hrew, prodExpect_factor π φ]
    dsimp [φ]
    rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
    have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨Ne.symm hij, Finset.mem_univ j⟩
    rw [← Finset.mul_prod_erase (Finset.univ.erase i) _ hj_mem]
    have hi_term :
        (∑ a : Fin A, π a * ((if i = i then f a else 1) * (if i = j then g a else 1))) =
          ∑ a : Fin A, π a * f a := by
      simp [hij]
    have hj_term :
        (∑ a : Fin A, π a * ((if j = i then f a else 1) * (if j = j then g a else 1))) =
          ∑ a : Fin A, π a * g a := by
      simp [Ne.symm hij]
    have hrest :
        ∏ r ∈ (Finset.univ.erase i).erase j,
            (∑ a : Fin A, π a * ((if r = i then f a else 1) * (if r = j then g a else 1))) = 1 := by
      refine Finset.prod_eq_one fun r hr => ?_
      have hrj : r ≠ j := (Finset.mem_erase.mp hr).1
      have hri : r ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hr).2).1
      simp [hri, hrj, hsum]
    rw [hi_term, hj_term, hrest, mul_one]

/-- Three-index expectation `𝔼[f₁(a_i) f₂(a_j) f₃(a_k)]` when all three factors have zero mean:
only `i = j = k` can be nonzero! -/
lemma prodExpect_triple_zero_mean {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    {f₁ f₂ f₃ : Fin A → ℝ}
    (hf₁ : ∑ a, π a * f₁ a = 0) (hf₂ : ∑ a, π a * f₂ a = 0) (hf₃ : ∑ a, π a * f₃ a = 0)
    (i j k : Fin G) :
    prodExpect π (fun tup => f₁ (tup i) * f₂ (tup j) * f₃ (tup k)) =
      if i = j ∧ j = k then ∑ a : Fin A, π a * (f₁ a * f₂ a * f₃ a) else 0 := by
  split_ifs with h
  · obtain ⟨hij, hjk⟩ := h
    subst hij; subst hjk
    exact prodExpect_single hsum (fun a => f₁ a * f₂ a * f₃ a) i
  · let φ : Fin G → Fin A → ℝ :=
      fun r a =>
        (if r = i then f₁ a else 1) * (if r = j then f₂ a else 1) * (if r = k then f₃ a else 1)
    have hrew :
        (fun tup : Fin G → Fin A => f₁ (tup i) * f₂ (tup j) * f₃ (tup k)) =
          fun tup => ∏ r : Fin G, φ r (tup r) := by
      funext tup
      dsimp [φ]
      rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib]
      simp
    rw [hrew, prodExpect_factor π φ]
    dsimp [φ]
    by_cases hij : i = j
    · subst hij
      have hik : i ≠ k := fun heq => h ⟨rfl, heq⟩
      refine Finset.prod_eq_zero (Finset.mem_univ k) ?_
      simp [Ne.symm hik, hf₃]
    · by_cases hik : i = k
      · subst hik
        refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
        simp [Ne.symm hij, hf₂]
      · refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
        simp [hij, hik, hf₁]

/-- Three-index expectation `𝔼[g(a_i) f(a_j) f(a_k)]` where `f` has zero mean (`𝔼[f] = 0`):
vanishes when `j ≠ k`, equals `𝔼[g f^2]` when `i = j = k`, and `𝔼[g] · 𝔼[f^2]` when `i ≠ j = k`. -/
lemma prodExpect_one_two_zero_mean {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    (g : Fin A → ℝ) {f : Fin A → ℝ} (hf : ∑ a, π a * f a = 0)
    (i j k : Fin G) :
    prodExpect π (fun tup => g (tup i) * (f (tup j) * f (tup k))) =
      if j = k then
        (if i = j then ∑ a : Fin A, π a * (g a * (f a) ^ 2)
         else (∑ a : Fin A, π a * g a) * (∑ a : Fin A, π a * (f a) ^ 2))
      else 0 := by
  split_ifs with hjk hij
  · subst hjk; subst hij
    have hfun :
        (fun tup : Fin G → Fin A => g (tup i) * (f (tup i) * f (tup i))) =
          fun tup => g (tup i) * (f (tup i)) ^ 2 := by
      funext tup; ring
    rw [hfun]
    exact prodExpect_single hsum (fun a => g a * (f a) ^ 2) i
  · subst hjk
    have hfun :
        (fun tup : Fin G → Fin A => g (tup i) * (f (tup j) * f (tup j))) =
          fun tup => g (tup i) * (f (tup j)) ^ 2 := by
      funext tup; ring
    rw [hfun]
    have hp := prodExpect_pair hsum g (fun a => (f a) ^ 2) i j
    simp only [hij, ↓reduceIte] at hp
    exact hp
  · let φ : Fin G → Fin A → ℝ :=
      fun r a =>
        (if r = i then g a else 1) * (if r = j then f a else 1) * (if r = k then f a else 1)
    have hrew :
        (fun tup : Fin G → Fin A => g (tup i) * (f (tup j) * f (tup k))) =
          fun tup => ∏ r : Fin G, φ r (tup r) := by
      funext tup
      dsimp [φ]
      rw [← mul_assoc, Finset.prod_mul_distrib, Finset.prod_mul_distrib]
      simp
    rw [hrew, prodExpect_factor π φ]
    dsimp [φ]
    by_cases hij' : j = i
    · subst hij'
      refine Finset.prod_eq_zero (Finset.mem_univ k) ?_
      simp [Ne.symm hjk, hf]
    · refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
      simp [hij', hjk, hf]

/-- Four-index expectation `𝔼[x(a_i) s(a_j) x(a_k) x(a_m)]` when `𝔼[x] = 0` and `𝔼[s] = 0`:
survives ONLY on `i = j = k = m` (`𝔼[x^3 s]`) and the three pairings
`(i = j ≠ k = m)`, `(i = k ≠ j = m)`, `(i = m ≠ j = k)` (each giving `𝔼[x s] · 𝔼[x^2]`). -/
lemma prodExpect_four_zero_mean {A G : ℕ} {π : Fin A → ℝ} (hsum : ∑ a, π a = 1)
    {x s : Fin A → ℝ} (hx : ∑ a, π a * x a = 0) (hs : ∑ a, π a * s a = 0)
    (i j k m : Fin G) :
    prodExpect π (fun tup => x (tup i) * s (tup j) * x (tup k) * x (tup m)) =
      if i = j ∧ j = k ∧ k = m then ∑ a : Fin A, π a * ((x a) ^ 3 * s a)
      else if (i = j ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ j = m ∧ i ≠ j) ∨ (i = m ∧ j = k ∧ i ≠ j) then
        (∑ a : Fin A, π a * (x a * s a)) * (∑ a : Fin A, π a * (x a) ^ 2)
      else 0 := by
  split_ifs with hall hpair
  · obtain ⟨hij, hjk, hkm⟩ := hall
    subst hij; subst hjk; subst hkm
    have hfun :
        (fun tup : Fin G → Fin A => x (tup i) * s (tup i) * x (tup i) * x (tup i)) =
          fun tup => (x (tup i)) ^ 3 * s (tup i) := by
      funext tup; ring
    rw [hfun]
    exact prodExpect_single hsum (fun a => (x a) ^ 3 * s a) i
  · rcases hpair with ⟨hij, hkm, hne⟩ | ⟨hik, hjm, hne⟩ | ⟨him, hjk, hne⟩
    · subst hij; subst hkm
      have hfun :
          (fun tup : Fin G → Fin A => x (tup i) * s (tup i) * x (tup k) * x (tup k)) =
            fun tup => (x (tup i) * s (tup i)) * ((x (tup k)) ^ 2) := by
        funext tup; ring
      rw [hfun, prodExpect_pair hsum (fun a => x a * s a) (fun a => (x a) ^ 2) i k]
      simp [hne]
    · subst hik; subst hjm
      have hfun :
          (fun tup : Fin G → Fin A => x (tup i) * s (tup j) * x (tup i) * x (tup j)) =
            fun tup => (x (tup j) * s (tup j)) * ((x (tup i)) ^ 2) := by
        funext tup; ring
      rw [hfun, prodExpect_pair hsum (fun a => x a * s a) (fun a => (x a) ^ 2) j i]
      simp [Ne.symm hne]
    · subst him; subst hjk
      have hfun :
          (fun tup : Fin G → Fin A => x (tup i) * s (tup j) * x (tup j) * x (tup i)) =
            fun tup => (x (tup j) * s (tup j)) * ((x (tup i)) ^ 2) := by
        funext tup; ring
      rw [hfun, prodExpect_pair hsum (fun a => x a * s a) (fun a => (x a) ^ 2) j i]
      simp [Ne.symm hne]
  · let φ : Fin G → Fin A → ℝ :=
      fun r a =>
        (if r = i then x a else 1) *
        (if r = j then s a else 1) *
        (if r = k then x a else 1) *
        (if r = m then x a else 1)
    have hrew :
        (fun tup : Fin G → Fin A => x (tup i) * s (tup j) * x (tup k) * x (tup m)) =
          fun tup => ∏ r : Fin G, φ r (tup r) := by
      funext tup
      dsimp [φ]
      rw [Finset.prod_mul_distrib, Finset.prod_mul_distrib, Finset.prod_mul_distrib]
      simp
    rw [hrew, prodExpect_factor π φ]
    dsimp [φ]
    by_cases hij : i = j
    · by_cases hik : i = k
      · by_cases him : i = m
        · exact False.elim (hall ⟨hij, hij.symm.trans hik, hik.symm.trans him⟩)
        · refine Finset.prod_eq_zero (Finset.mem_univ m) ?_
          have hmj : m ≠ j := fun h => him (hij.trans h.symm)
          have hmk : m ≠ k := fun h => him (hik.trans h.symm)
          simp [Ne.symm him, hmj, hmk, hx]
      · by_cases hkm : k = m
        · exact False.elim (hpair (Or.inl ⟨hij, hkm, hik⟩))
        · refine Finset.prod_eq_zero (Finset.mem_univ k) ?_
          have hkj : k ≠ j := fun h => hik (hij.trans h.symm)
          simp [Ne.symm hik, hkj, hkm, hx]
    · by_cases hik : i = k
      · by_cases hjm : j = m
        · exact False.elim (hpair (Or.inr (Or.inl ⟨hik, hjm, hij⟩)))
        · by_cases him : i = m
          · refine Finset.prod_eq_zero (Finset.mem_univ j) ?_
            have hjk : j ≠ k := fun h => hij (hik.trans h.symm)
            simp [Ne.symm hij, hjk, hjm, hs]
          · refine Finset.prod_eq_zero (Finset.mem_univ m) ?_
            have hmk : m ≠ k := fun h => him (hik.trans h.symm)
            simp [Ne.symm him, Ne.symm hjm, hmk, hx]
      · by_cases him : i = m
        · by_cases hjk : j = k
          · exact False.elim (hpair (Or.inr (Or.inr ⟨him, hjk, hij⟩)))
          · refine Finset.prod_eq_zero (Finset.mem_univ k) ?_
            have hkm : k ≠ m := fun h => hik (him.trans h.symm)
            simp [Ne.symm hik, Ne.symm hjk, hkm, hx]
        · refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
          simp [hij, hik, him, hx]

lemma prodExpect_sum {A G : ℕ} {ι : Type*} (π : Fin A → ℝ) (s : Finset ι)
    (F : ι → (Fin G → Fin A) → ℝ) :
    prodExpect π (fun tup => ∑ idx ∈ s, F idx tup) =
      ∑ idx ∈ s, prodExpect π (F idx) := by
  unfold prodExpect
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]

lemma card_offDiag_fin (G : ℕ) :
    ∀ i : Fin G, ((Finset.univ.erase i : Finset (Fin G)).card : ℝ) = (G : ℝ) - 1 := by
  intro i
  have hcard : (Finset.univ.erase i : Finset (Fin G)).card = G - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
  have h1 : 1 ≤ G := Nat.succ_le_of_lt (lt_of_le_of_lt (Nat.zero_le _) i.isLt)
  rw [hcard, Nat.cast_sub h1, Nat.cast_one]

/-- Unnormalized numerator vector `N_q = (1/G) ∑_{i=1}^G (X_i - X̄) S(a_i)` of `g_q^(S)`. -/
noncomputable def sampleNumVec {A G d : ℕ}
    (x : Fin A → ℝ) (S : Fin A → Fin d → ℝ) (tup : Fin G → Fin A) : Fin d → ℝ :=
  faSampleGrad x S 1 tup

/-- Variance fluctuation `δ_{q,G} = ŝ^2 - σ^2`. -/
noncomputable def sampleVarFluct {A G : ℕ} (π r : Fin A → ℝ) (tup : Fin G → Fin A) : ℝ :=
  empVar (fun i => centeredReward π r (tup i)) - policyVar π r

/-- Third-moment score vector `J_q^(3) = 𝔼_{a~π}[x(a)^3 S(a)]`. -/
def thirdMomentGrad {A d : ℕ} (π x : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → ℝ :=
  fun l => ∑ a : Fin A, π a * (x a) ^ 3 * S a l

/-- Aux third-moment shift vector `w_{3,q} = J_q^(3) - σ_q^2 ∇J_q`. -/
def w3Vec {A d : ℕ} (π r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → ℝ :=
  fun l =>
    thirdMomentGrad π (centeredReward π r) S l -
      policyVar π r * faGradJ π (centeredReward π r) S l

/-- **Theorem 24.3(a) & Theorem 15.6(3) (Exact Finite-G Four-Index Covariance Identity)**.
For ANY finite action space `Fin A`, any probability distribution `π`, any zero-mean score `S`,
any reward `r`, and ANY group size `G ≥ 1` (in particular all `G ≥ 2`), the exact finite-`G`
covariance between the group-centered score numerator `N_q` and `δ_{q,G} = ŝ_q^2 - σ_q^2` is:
`Cov(N_q, δ_{q,G}) = ((G - 1) / G^3) [G w_{3,q} - J_q^(3) + 3 σ_q^2 ∇J_q]`. -/
theorem thm24_3a_exact_finite_G_covariance {A G d : ℕ} (hG : 1 ≤ G)
    {π : Fin A → ℝ} (hsum : ∑ a, π a = 1) (r : Fin A → ℝ)
    {S : Fin A → Fin d → ℝ} (hS : ∀ l, ∑ a, π a * S a l = 0) (l : Fin d) :
    let x := centeredReward π r
    let N : (Fin G → Fin A) → ℝ := fun tup => sampleNumVec x S tup l
    let δG : (Fin G → Fin A) → ℝ := sampleVarFluct π r
    prodExpect π (fun tup => N tup * δG tup) - prodExpect π N * prodExpect π δG =
      (((G : ℝ) - 1) / (G : ℝ) ^ 3) *
        ((G : ℝ) * w3Vec π r S l - thirdMomentGrad π x S l +
          3 * policyVar π r * faGradJ π x S l) := by
  intro x N δG
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hG)
  have hG0 : (G : ℝ) ≠ 0 := ne_of_gt hG_pos
  have hx0 : ∑ a : Fin A, π a * x a = 0 := centeredReward_expectation_zero hsum r
  set σ2 : ℝ := policyVar π r
  set u : ℝ := faGradJ π x S l
  set j3 : ℝ := thirdMomentGrad π x S l
  set w3 : ℝ := w3Vec π r S l
  have hw3_def : w3 = j3 - σ2 * u := rfl
  have hvar_zero : ∑ a : Fin A, π a * ((x a) ^ 2 - σ2) = 0 := by
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, one_mul]
    exact sub_self σ2
  have hw3_exp : ∑ a : Fin A, π a * ((x a * S a l) * ((x a) ^ 2 - σ2)) = w3 := by
    rw [hw3_def]
    unfold j3 thirdMomentGrad u faGradJ
    calc
      (∑ a : Fin A, π a * ((x a * S a l) * ((x a) ^ 2 - σ2)))
          = (∑ a : Fin A, π a * (x a) ^ 3 * S a l) -
              ∑ a : Fin A, σ2 * (π a * x a * S a l) := by
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl fun a _ => by ring
      _ = (∑ a : Fin A, π a * (x a) ^ 3 * S a l) - σ2 * ∑ a : Fin A, π a * x a * S a l := by
            rw [← Finset.mul_sum]
  let A1 : (Fin G → Fin A) → ℝ := fun tup => (∑ i : Fin G, x (tup i) * S (tup i) l) / (G : ℝ)
  let B1 : (Fin G → Fin A) → ℝ :=
    fun tup => ((∑ i : Fin G, x (tup i)) * (∑ j : Fin G, S (tup j) l)) / ((G : ℝ) ^ 2)
  let A2 : (Fin G → Fin A) → ℝ := fun tup => (∑ k : Fin G, ((x (tup k)) ^ 2 - σ2)) / (G : ℝ)
  let B2 : (Fin G → Fin A) → ℝ := fun tup => ((∑ k : Fin G, x (tup k)) ^ 2) / ((G : ℝ) ^ 2)
  have hN_eq : ∀ tup, N tup = A1 tup - B1 tup := by
    intro tup
    dsimp [N, sampleNumVec, faSampleGrad, A1, B1, empMean]
    simp_rw [sub_mul]
    rw [Finset.sum_sub_distrib]
    have hpull :
        (∑ i : Fin G, ((∑ k : Fin G, x (tup k)) / (G : ℝ)) * S (tup i) l) =
          ((∑ k : Fin G, x (tup k)) / (G : ℝ)) * (∑ i : Fin G, S (tup i) l) := by
      rw [← Finset.mul_sum]
    rw [hpull]
    field_simp [hG0]
  have hδ_eq : ∀ tup, δG tup = A2 tup - B2 tup := by
    intro tup
    change empVar (fun i => x (tup i)) - σ2 = A2 tup - B2 tup
    dsimp [A2, B2]
    unfold empVar
    rw [empCov_eq_left_centered hG]
    unfold empMean
    have hsub :
        (∑ i : Fin G, (x (tup i) - (∑ k : Fin G, x (tup k)) / (G : ℝ)) * x (tup i)) =
          (∑ i : Fin G, (x (tup i)) ^ 2) - ((∑ k : Fin G, x (tup k)) ^ 2) / (G : ℝ) := by
      calc
        (∑ i : Fin G, (x (tup i) - (∑ k : Fin G, x (tup k)) / (G : ℝ)) * x (tup i))
            = (∑ i : Fin G, (x (tup i)) ^ 2) -
                ∑ i : Fin G, ((∑ k : Fin G, x (tup k)) / (G : ℝ)) * x (tup i) := by
              rw [← Finset.sum_sub_distrib]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = (∑ i : Fin G, (x (tup i)) ^ 2) - ((∑ k : Fin G, x (tup k)) ^ 2) / (G : ℝ) := by
              rw [← Finset.mul_sum]; ring
    rw [hsub]
    have hsum_σ2 :
        (∑ k : Fin G, ((x (tup k)) ^ 2 - σ2)) = (∑ k : Fin G, (x (tup k)) ^ 2) - (G : ℝ) * σ2 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum_σ2]
    field_simp [hG0]
    ring
  have hscale : ∀ c : ℝ, ∀ F : (Fin G → Fin A) → ℝ,
      prodExpect π (fun tup => F tup / c) = prodExpect π F / c := by
    intro c F; unfold prodExpect; rw [Finset.sum_div]; refine Finset.sum_congr rfl fun t _ => by ring
  have hsub_exp : ∀ F₁ F₂ : (Fin G → Fin A) → ℝ,
      prodExpect π (fun tup => F₁ tup - F₂ tup) = prodExpect π F₁ - prodExpect π F₂ := by
    intro F₁ F₂; unfold prodExpect; simp_rw [mul_sub]; rw [Finset.sum_sub_distrib]
  have hadd_exp : ∀ F₁ F₂ : (Fin G → Fin A) → ℝ,
      prodExpect π (fun tup => F₁ tup + F₂ tup) = prodExpect π F₁ + prodExpect π F₂ := by
    intro F₁ F₂; unfold prodExpect; simp_rw [mul_add]; rw [Finset.sum_add_distrib]
  have hEA1 : prodExpect π A1 = u := by
    dsimp [A1]
    rw [hscale, prodExpect_sum]
    have hterm : ∀ i : Fin G, prodExpect π (fun tup => x (tup i) * S (tup i) l) = u := by
      intro i
      rw [prodExpect_single hsum (fun a => x a * S a l) i]
      unfold u faGradJ
      refine Finset.sum_congr rfl fun a _ => by ring
    simp_rw [hterm]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_div_cancel_left₀ _ hG0]
  have hEB1 : prodExpect π B1 = u / (G : ℝ) := by
    dsimp [B1]
    rw [hscale]
    have hexp2 :
        (fun tup : Fin G → Fin A => (∑ i : Fin G, x (tup i)) * (∑ j : Fin G, S (tup j) l)) =
          fun tup => ∑ i : Fin G, ∑ j : Fin G, x (tup i) * S (tup j) l := by
      funext tup; rw [Finset.sum_mul_sum]
    rw [hexp2, prodExpect_sum]
    simp_rw [prodExpect_sum, prodExpect_pair hsum x (fun a => S a l), hx0, zero_mul]
    have hinner : ∀ i : Fin G,
        (∑ x_1 : Fin G, if i = x_1 then ∑ a : Fin A, π a * (x a * S a l) else 0) = u := by
      intro i
      simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      unfold u faGradJ; refine Finset.sum_congr rfl fun a _ => by ring
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hG0]
  have hEA2 : prodExpect π A2 = 0 := by
    dsimp [A2]
    rw [hscale, prodExpect_sum]
    simp_rw [prodExpect_single hsum (fun a => (x a) ^ 2 - σ2), hvar_zero]
    simp
  have hEB2 : prodExpect π B2 = σ2 / (G : ℝ) := by
    dsimp [B2]
    rw [hscale]
    have hexp2 :
        (fun tup : Fin G → Fin A => (∑ k : Fin G, x (tup k)) ^ 2) =
          fun tup => ∑ i : Fin G, ∑ j : Fin G, x (tup i) * x (tup j) := by
      funext tup; rw [sq, Finset.sum_mul_sum]
    rw [hexp2, prodExpect_sum]
    simp_rw [prodExpect_sum, prodExpect_pair hsum x x, hx0, zero_mul]
    have hinner : ∀ i : Fin G,
        (∑ x_1 : Fin G, if i = x_1 then ∑ a : Fin A, π a * (x a * x a) else 0) = σ2 := by
      intro i
      simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      unfold σ2 policyVar; refine Finset.sum_congr rfl fun a _ => by ring
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hG0]
  have hEA1A2 : prodExpect π (fun tup => A1 tup * A2 tup) = w3 / (G : ℝ) := by
    have hrew :
        (fun tup : Fin G → Fin A => A1 tup * A2 tup) =
          fun tup =>
            (∑ i : Fin G, ∑ k : Fin G,
              (x (tup i) * S (tup i) l) * ((x (tup k)) ^ 2 - σ2)) / ((G : ℝ) ^ 2) := by
      funext tup
      dsimp [A1, A2]
      rw [div_mul_div_comm, Finset.sum_mul_sum]
      ring
    rw [hrew, hscale, prodExpect_sum]
    simp_rw [prodExpect_sum,
      prodExpect_pair hsum (fun a => x a * S a l) (fun a => (x a) ^ 2 - σ2),
      hvar_zero, mul_zero, hw3_exp]
    simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hG0]
  have hEA1B2 :
      prodExpect π (fun tup => A1 tup * B2 tup) = (j3 + ((G : ℝ) - 1) * σ2 * u) / ((G : ℝ) ^ 2) := by
    have hrew :
        (fun tup : Fin G → Fin A => A1 tup * B2 tup) =
          fun tup =>
            (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G,
              (x (tup i) * S (tup i) l) * (x (tup j) * x (tup k))) / ((G : ℝ) ^ 3) := by
      funext tup
      dsimp [A1, B2]
      rw [div_mul_div_comm]
      have hsq : (∑ k : Fin G, x (tup k)) ^ 2 = ∑ j : Fin G, ∑ k : Fin G, x (tup j) * x (tup k) := by
        rw [sq, Finset.sum_mul_sum]
      rw [hsq, Finset.sum_mul]
      simp_rw [Finset.mul_sum]
      ring
    rw [hrew, hscale, prodExpect_sum]
    simp_rw [prodExpect_sum, prodExpect_one_two_zero_mean hsum (fun a => x a * S a l) hx0]
    have hj3_eq : ∑ a : Fin A, π a * ((x a * S a l) * (x a) ^ 2) = j3 := by
      unfold j3 thirdMomentGrad; refine Finset.sum_congr rfl fun a _ => by ring
    have hu_eq : ∑ a : Fin A, π a * (x a * S a l) = u := by
      unfold u faGradJ; refine Finset.sum_congr rfl fun a _ => by ring
    have hσ2_eq : ∑ a : Fin A, π a * (x a) ^ 2 = σ2 := rfl
    simp_rw [hj3_eq, hu_eq, hσ2_eq]
    have hsum_i :
        ∀ i : Fin G,
          (∑ j : Fin G, ∑ k : Fin G,
              if j = k then if i = j then j3 else u * σ2 else 0) =
            j3 + ((G : ℝ) - 1) * (u * σ2) := by
      intro i
      have hjk :
          ∀ j : Fin G,
            (∑ k : Fin G, if j = k then if i = j then j3 else u * σ2 else 0) =
              if j = i then j3 else u * σ2 := by
        intro j
        rw [Finset.sum_ite_eq]
        simp [eq_comm]
      simp_rw [hjk]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      simp only [↓reduceIte]
      have her :
          ∑ j ∈ Finset.univ.erase i, (if j = i then j3 else u * σ2) =
            ((G : ℝ) - 1) * (u * σ2) := by
        calc
          ∑ j ∈ Finset.univ.erase i, (if j = i then j3 else u * σ2)
              = ∑ _j ∈ Finset.univ.erase i, (u * σ2) := by
                refine Finset.sum_congr rfl fun j hj => by simp [Finset.ne_of_mem_erase hj]
          _ = ((G : ℝ) - 1) * (u * σ2) := by
                rw [Finset.sum_const, nsmul_eq_mul, card_offDiag_fin G i]
      rw [her]
    simp_rw [hsum_i, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hpow3 : (G : ℝ) ^ 3 = (G : ℝ) * (G : ℝ) ^ 2 := by ring
    rw [hpow3, mul_div_mul_left _ _ hG0]
    ring
  have hEB1A2 : prodExpect π (fun tup => B1 tup * A2 tup) = w3 / ((G : ℝ) ^ 2) := by
    have hrew :
        (fun tup : Fin G → Fin A => B1 tup * A2 tup) =
          fun tup =>
            (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G,
              x (tup i) * S (tup j) l * ((x (tup k)) ^ 2 - σ2)) / ((G : ℝ) ^ 3) := by
      funext tup
      dsimp [B1, A2]
      rw [div_mul_div_comm, Finset.sum_mul_sum]
      simp_rw [Finset.sum_mul, Finset.mul_sum]
      ring
    rw [hrew, hscale, prodExpect_sum]
    simp_rw [prodExpect_sum, prodExpect_triple_zero_mean hsum hx0 (hS l) hvar_zero]
    have hw3' : ∑ a : Fin A, π a * (x a * S a l * ((x a) ^ 2 - σ2)) = w3 := hw3_exp
    simp_rw [hw3']
    have hsum_i :
        ∀ i : Fin G,
          (∑ j : Fin G, ∑ k : Fin G, if i = j ∧ j = k then w3 else 0) = w3 := by
      intro i
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      have hrest_j :
          ∑ j ∈ Finset.univ.erase i, ∑ k : Fin G, (if i = j ∧ j = k then w3 else 0) = 0 := by
        refine Finset.sum_eq_zero fun j hj => Finset.sum_eq_zero fun k _ => ?_
        have hne : i ≠ j := Ne.symm (Finset.ne_of_mem_erase hj)
        simp [hne]
      rw [hrest_j, add_zero]
      simp [Finset.sum_ite_eq]
    simp_rw [hsum_i, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hG0]
  have hEB1B2 :
      prodExpect π (fun tup => B1 tup * B2 tup) =
        (j3 + 3 * ((G : ℝ) - 1) * σ2 * u) / ((G : ℝ) ^ 3) := by
    have hrew :
        (fun tup : Fin G → Fin A => B1 tup * B2 tup) =
          fun tup =>
            (∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G, ∑ m : Fin G,
              x (tup i) * S (tup j) l * x (tup k) * x (tup m)) / ((G : ℝ) ^ 4) := by
      funext tup
      dsimp [B1, B2]
      rw [div_mul_div_comm]
      have hsq : (∑ k : Fin G, x (tup k)) ^ 2 = ∑ k : Fin G, ∑ m : Fin G, x (tup k) * x (tup m) := by
        rw [sq, Finset.sum_mul_sum]
      rw [hsq, Finset.sum_mul_sum]
      have hmul :
          (∑ i : Fin G, ∑ j : Fin G, x (tup i) * S (tup j) l) *
              (∑ k : Fin G, ∑ m : Fin G, x (tup k) * x (tup m)) =
            ∑ i : Fin G, ∑ j : Fin G, ∑ k : Fin G, ∑ m : Fin G,
              x (tup i) * S (tup j) l * x (tup k) * x (tup m) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun m _ => by ring
      rw [hmul]
      ring
    rw [hrew, hscale, prodExpect_sum]
    simp_rw [prodExpect_sum, prodExpect_four_zero_mean hsum hx0 (hS l)]
    have hj3_eq : ∑ a : Fin A, π a * ((x a) ^ 3 * S a l) = j3 := by
      unfold j3 thirdMomentGrad; refine Finset.sum_congr rfl fun a _ => by ring
    have hu_eq : ∑ a : Fin A, π a * (x a * S a l) = u := by
      unfold u faGradJ; refine Finset.sum_congr rfl fun a _ => by ring
    have hσ2_eq : ∑ a : Fin A, π a * (x a) ^ 2 = σ2 := rfl
    simp_rw [hj3_eq, hu_eq, hσ2_eq]
    have hsum_i :
        ∀ i : Fin G,
          (∑ j : Fin G, ∑ k : Fin G, ∑ m : Fin G,
              if i = j ∧ j = k ∧ k = m then j3
              else if (i = j ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ j = m ∧ i ≠ j) ∨
                      (i = m ∧ j = k ∧ i ≠ j) then u * σ2
              else 0) =
            j3 + 3 * ((G : ℝ) - 1) * (u * σ2) := by
      intro i
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      have h_ji :
          (∑ k : Fin G, ∑ m : Fin G,
              if i = i ∧ i = k ∧ k = m then j3
              else if (i = i ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ i = m ∧ i ≠ i) ∨
                      (i = m ∧ i = k ∧ i ≠ i) then u * σ2
              else 0) =
            j3 + ((G : ℝ) - 1) * (u * σ2) := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
        have hk_eq :
            (∑ m : Fin G,
                if i = i ∧ i = i ∧ i = m then j3
                else if (i = i ∧ i = m ∧ i ≠ i) ∨ (i = i ∧ i = m ∧ i ≠ i) ∨
                        (i = m ∧ i = i ∧ i ≠ i) then u * σ2
                else 0) = j3 := by
          simp [Finset.sum_ite_eq]
        have hk_ne :
            ∑ k ∈ Finset.univ.erase i,
              (∑ m : Fin G,
                  if i = i ∧ i = k ∧ k = m then j3
                  else if (i = i ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ i = m ∧ i ≠ i) ∨
                          (i = m ∧ i = k ∧ i ≠ i) then u * σ2
                  else 0) = ((G : ℝ) - 1) * (u * σ2) := by
          calc
            ∑ k ∈ Finset.univ.erase i, _
                = ∑ _k ∈ Finset.univ.erase i, (u * σ2) := by
                  refine Finset.sum_congr rfl fun k hk => ?_
                  have hne : i ≠ k := Ne.symm (Finset.ne_of_mem_erase hk)
                  simp [hne, Finset.sum_ite_eq]
            _ = ((G : ℝ) - 1) * (u * σ2) := by
                  rw [Finset.sum_const, nsmul_eq_mul, card_offDiag_fin G i]
        rw [hk_eq, hk_ne]
      have h_jne :
          ∑ j ∈ Finset.univ.erase i,
            (∑ k : Fin G, ∑ m : Fin G,
                if i = j ∧ j = k ∧ k = m then j3
                else if (i = j ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ j = m ∧ i ≠ j) ∨
                        (i = m ∧ j = k ∧ i ≠ j) then u * σ2
                else 0) = 2 * ((G : ℝ) - 1) * (u * σ2) := by
        calc
          ∑ j ∈ Finset.univ.erase i, _
              = ∑ _j ∈ Finset.univ.erase i, (2 * (u * σ2)) := by
                refine Finset.sum_congr rfl fun j hj => ?_
                have hji : j ≠ i := Finset.ne_of_mem_erase hj
                have hij : i ≠ j := Ne.symm hji
                rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
                have hj_in : j ∈ Finset.univ.erase i := hj
                rw [← Finset.add_sum_erase (Finset.univ.erase i) _ hj_in]
                have hk_i :
                    (∑ m : Fin G,
                        if i = j ∧ j = i ∧ i = m then j3
                        else if (i = j ∧ i = m ∧ i ≠ i) ∨ (i = i ∧ j = m ∧ i ≠ j) ∨
                                (i = m ∧ j = i ∧ i ≠ j) then u * σ2
                        else 0) = u * σ2 := by
                  simp [hij, hji, Finset.sum_ite_eq]
                have hk_j :
                    (∑ m : Fin G,
                        if i = j ∧ j = j ∧ j = m then j3
                        else if (i = j ∧ j = m ∧ i ≠ j) ∨ (i = j ∧ j = m ∧ i ≠ j) ∨
                                (i = m ∧ j = j ∧ i ≠ j) then u * σ2
                        else 0) = u * σ2 := by
                  simp [hij, Finset.sum_ite_eq]
                have hk_other :
                    ∑ k ∈ (Finset.univ.erase i).erase j,
                      (∑ m : Fin G,
                          if i = j ∧ j = k ∧ k = m then j3
                          else if (i = j ∧ k = m ∧ i ≠ k) ∨ (i = k ∧ j = m ∧ i ≠ j) ∨
                                  (i = m ∧ j = k ∧ i ≠ j) then u * σ2
                          else 0) = 0 := by
                  refine Finset.sum_eq_zero fun k hk => Finset.sum_eq_zero fun m _ => ?_
                  have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
                  have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
                  simp [hij, Ne.symm hki, Ne.symm hkj]
                rw [hk_i, hk_j, hk_other]
                ring
          _ = 2 * ((G : ℝ) - 1) * (u * σ2) := by
                rw [Finset.sum_const, nsmul_eq_mul, card_offDiag_fin G i]
                ring
      rw [h_ji, h_jne]
      ring
    simp_rw [hsum_i, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hpow4 : (G : ℝ) ^ 4 = (G : ℝ) * (G : ℝ) ^ 3 := by ring
    rw [hpow4, mul_div_mul_left _ _ hG0]
    ring
  have hEN : prodExpect π N = u - u / (G : ℝ) := by
    have hf : N = fun tup => A1 tup - B1 tup := funext hN_eq
    rw [hf, hsub_exp, hEA1, hEB1]
  have hEδ : prodExpect π δG = - (σ2 / (G : ℝ)) := by
    have hf : δG = fun tup => A2 tup - B2 tup := funext hδ_eq
    rw [hf, hsub_exp, hEA2, hEB2, zero_sub]
  have hENδ :
      prodExpect π (fun tup => N tup * δG tup) =
        prodExpect π (fun tup => A1 tup * A2 tup) -
        prodExpect π (fun tup => A1 tup * B2 tup) -
        prodExpect π (fun tup => B1 tup * A2 tup) +
        prodExpect π (fun tup => B1 tup * B2 tup) := by
    have hprod_eq :
        (fun tup => N tup * δG tup) =
          fun tup =>
            ((A1 tup * A2 tup - A1 tup * B2 tup) - B1 tup * A2 tup) + B1 tup * B2 tup := by
      funext tup; rw [hN_eq, hδ_eq]; ring
    rw [hprod_eq, hadd_exp, hsub_exp, hsub_exp]
  rw [hENδ, hEA1A2, hEA1B2, hEB1A2, hEB1B2, hEN, hEδ, hw3_def]
  field_simp [hG0]
  ring

/-! ### Group-Equivariant Sign Migration Theorem (Theorem 15.5 & Theorem 24.4) -/

/-- Exact `δ = 0` sample-std pathwise estimator `g_q^(S)(a_{1:G})` (zero on degenerate `s = 0` groups). -/
noncomputable def exactSampleStdPathGrad {α : Type*} {G d : ℕ}
    (r : α → ℝ) (S : α → Fin d → ℝ) (tup : Fin G → α) : Fin d → ℝ :=
  let s2 := empVar (fun i => r (tup i))
  if s2 = 0 then 0 else faSampleGrad r S (1 / Real.sqrt s2) tup

/-- Expected `δ = 0` sample-std drift vector `𝔼_{a_{1:G} ~ π_q^{⊗G}}[g_q^(S)]`. -/
noncomputable def expectedSampleStdGrad {A G d : ℕ}
    (π r : Fin A → ℝ) (S : Fin A → Fin d → ℝ) : Fin d → ℝ :=
  prodExpectVec π (exactSampleStdPathGrad (G := G) r S)

/-- Multi-prompt population-std progress `Q_pop^P = κ_G ⟨∇J, ∑_q μ_q (∇J_q / σ_q)⟩_P`. -/
noncomputable def multiPromptPopQ {K A d : ℕ} (G : ℕ)
    (P : Fin d → Fin d → ℝ) (μ : Fin K → ℝ)
    (π r : Fin K → Fin A → ℝ) (S : Fin K → Fin A → Fin d → ℝ) : ℝ :=
  let gradJ : Fin d → ℝ :=
    fun j => ∑ q : Fin K, μ q * faGradJ (π q) (centeredReward (π q) (r q)) (S q) j
  let popDrift : Fin d → ℝ :=
    fun j =>
      kappaG G *
        ∑ q : Fin K,
          μ q * (faGradJ (π q) (centeredReward (π q) (r q)) (S q) j / policyStd (π q) (r q))
  matInner P gradJ popDrift

/-- Multi-prompt sample-std (`δ = 0`) progress `Q_samp^P = ⟨∇J, ∑_q μ_q 𝔼[g_q^(S)]⟩_P`. -/
noncomputable def multiPromptSampleQ {K A d : ℕ} (G : ℕ)
    (P : Fin d → Fin d → ℝ) (μ : Fin K → ℝ)
    (π r : Fin K → Fin A → ℝ) (S : Fin K → Fin A → Fin d → ℝ) : ℝ :=
  let gradJ : Fin d → ℝ :=
    fun j => ∑ q : Fin K, μ q * faGradJ (π q) (centeredReward (π q) (r q)) (S q) j
  let sampDrift : Fin d → ℝ :=
    fun j => ∑ q : Fin K, μ q * expectedSampleStdGrad (G := G) (π q) (r q) (S q) j
  matInner P gradJ sampDrift

lemma empVar_scale_shift {G : ℕ} (hG : 1 ≤ G) (f : Fin G → ℝ) (lam c : ℝ) :
    empVar (fun i => lam * f i + c) = lam ^ 2 * empVar f := by
  have hshift : (fun i => lam * f i + c) = fun i => (lam * f i) - (-c) := by
    funext i; ring
  rw [hshift, empVar_shift_sub hG]
  unfold empVar empCov empMean
  have hpull : (∑ k : Fin G, lam * f k) = lam * ∑ k : Fin G, f k :=
    (Finset.mul_sum Finset.univ f lam).symm
  rw [hpull]
  have hsum :
      (∑ i : Fin G,
          (lam * f i - (lam * ∑ k : Fin G, f k) / (G : ℝ)) *
            (lam * f i - (lam * ∑ k : Fin G, f k) / (G : ℝ))) =
        lam ^ 2 *
          ∑ i : Fin G,
            (f i - (∑ k : Fin G, f k) / (G : ℝ)) * (f i - (∑ k : Fin G, f k) / (G : ℝ)) := by
    symm
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hsum, mul_div_assoc]

lemma linearMap_weighted_sum_apply {ι : Type*} {d : ℕ}
    (L : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (s : Finset ι)
    (c : ι → ℝ) (v : ι → Fin d → ℝ) (j : Fin d) :
    L (fun k => ∑ i ∈ s, c i * v i k) j = ∑ i ∈ s, c i * L (v i) j := by
  have hfn : (fun k => ∑ i ∈ s, c i * v i k) = ∑ i ∈ s, c i • v i := by
    funext k; simp [smul_eq_mul]
  rw [hfn, map_sum, Finset.sum_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [L.map_smul, Pi.smul_apply, smul_eq_mul]

lemma linearMap_smul_apply {d : ℕ}
    (L : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)) (c : ℝ) (v : Fin d → ℝ) (j : Fin d) :
    L (fun k => c * v k) j = c * L v j := by
  have hfn : (fun k => c * v k) = c • v := rfl
  rw [hfn, L.map_smul, Pi.smul_apply, smul_eq_mul]

/-- **Theorem 24.4 & Theorem 15.5 (Group-Equivariant + Involution-Odd + Score-Compatible Sign Migration)**.
Suppose at a parameter point `θ₀`:
- **(a) Cross-prompt equivariance**: For each prompt `q : Fin K`, there exist an action bijection
  `bij q : Fin A ≃ Fin A`, a linear map `T q : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)`, and scale `λ q > 0`
  such that `π_q(bij_q(a)) = π_1(a)`, `S_q(bij_q(a)) = T_q(S_1(a))`, and
  `r_q(bij_q(a)) - r̄_q = λ_q (r_1(a) - r̄_1)`;
- **(b) Base prompt involution oddness**: There exist a `π_1`-preserving bijection `τ : Fin A ≃ Fin A`
  and linear map `Tτ : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ)` such that `S_1(τ(a)) = Tτ(S_1(a))`,
  `r_1(τ(a)) - r̄_1 = -(r_1(a) - r̄_1)`, and the `(-1)`-eigenspace of `Tτ` is spanned by `∇J_1`;
- **(c) Score-compatibility of base prompt**: `x_{1,⊥} ≡ 0` with respect to `Fpinv₁`
  satisfying `⟨∇J_1, ∇J_1⟩_{Fpinv₁} = σ_1^2 > 0`, and there exists a positive-probability
  non-degenerate group path (`s_1 > 0`, automatic whenever `G ≥ 2` and `σ_1 > 0`).

Then for every `G ≥ 2`, there exists a **strictly positive, prompt-independent** constant `c_G > 0`
such that `𝔼[g_q^(S)] = c_G · (∇J_q / σ_q)` for all `q`, and hence for ANY preconditioner `P` and
ANY prompt weights `μ`:
`Q_samp^P = (c_G / κ_G) Q_pop^P`, so `sgn(Q_samp^P) = sgn(Q_pop^P)`. -/
theorem thm24_4_equivariant_sign_migration {K A G d : ℕ} (hG : 2 ≤ G)
    (π₁ r₁ : Fin A → ℝ) (hπ₁ : IsProbVec π₁)
    (S₁ : Fin A → Fin d → ℝ)
    -- (a) Cross-prompt equivariance
    (π r : Fin K → Fin A → ℝ) (S : Fin K → Fin A → Fin d → ℝ)
    (bij : Fin K → (Fin A ≃ Fin A))
    (T : Fin K → (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (lam : Fin K → ℝ) (hlam : ∀ q, 0 < lam q)
    (hπ_eq : ∀ q a, π q (bij q a) = π₁ a)
    (hS_eq : ∀ q a, S q (bij q a) = T q (S₁ a))
    (hx_eq : ∀ q a, centeredReward (π q) (r q) (bij q a) = lam q * centeredReward π₁ r₁ a)
    -- (b) Base involution oddness
    (τ : Fin A ≃ Fin A) (Tτ : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ))
    (hτ_π : ∀ a, π₁ (τ a) = π₁ a)
    (hτ_S : ∀ a, S₁ (τ a) = Tτ (S₁ a))
    (hτ_x : ∀ a, centeredReward π₁ r₁ (τ a) = -centeredReward π₁ r₁ a)
    (hEigenspace :
      ∀ v : Fin d → ℝ, Tτ v = -v →
        ∃ α : ℝ, v = fun j => α * faGradJ π₁ (centeredReward π₁ r₁) S₁ j)
    -- (c) Base Score-compatibility & non-degeneracy
    (Fpinv₁ : Fin d → Fin d → ℝ)
    (hReal₁ : ∀ a, npgProjPerp π₁ (centeredReward π₁ r₁) S₁ Fpinv₁ a = 0)
    (hσ₁_pos : 0 < policyStd π₁ r₁)
    (hNorm₁ :
      matInner Fpinv₁ (faGradJ π₁ (centeredReward π₁ r₁) S₁)
        (faGradJ π₁ (centeredReward π₁ r₁) S₁) = (policyStd π₁ r₁) ^ 2)
    (hNondegPath :
      ∃ path₀ : Fin G → Fin A, 0 < prodProb π₁ path₀ ∧ 0 < empVar (fun i => r₁ (path₀ i))) :
    ∃ cG : ℝ, 0 < cG ∧
      (∀ q : Fin K, ∀ j : Fin d,
        expectedSampleStdGrad (G := G) (π q) (r q) (S q) j =
          cG * (faGradJ (π q) (centeredReward (π q) (r q)) (S q) j / policyStd (π q) (r q))) ∧
      (∀ (P : Fin d → Fin d → ℝ) (μ : Fin K → ℝ),
        multiPromptSampleQ G P μ π r S = (cG / kappaG G) * multiPromptPopQ G P μ π r S ∧
        (0 < multiPromptSampleQ G P μ π r S ↔ 0 < multiPromptPopQ G P μ π r S) ∧
        (multiPromptSampleQ G P μ π r S < 0 ↔ multiPromptPopQ G P μ π r S < 0) ∧
        (multiPromptSampleQ G P μ π r S = 0 ↔ multiPromptPopQ G P μ π r S = 0)) := by
  have hG1 : 1 ≤ G := le_trans (by norm_num) hG
  have hπ₁_nonneg : ∀ a, 0 ≤ π₁ a := hπ₁.1
  set x₁ := centeredReward π₁ r₁
  set gJ₁ := faGradJ π₁ x₁ S₁
  set σ₁ := policyStd π₁ r₁
  set Eg₁ := expectedSampleStdGrad (G := G) π₁ r₁ S₁
  let τG : (Fin G → Fin A) ≃ (Fin G → Fin A) := Equiv.piCongrRight (fun _ => τ)
  have hprob_τ : ∀ tup : Fin G → Fin A, prodProb π₁ (τG tup) = prodProb π₁ tup := by
    intro tup; unfold prodProb τG; simp [hτ_π]
  have hr_τ : ∀ a : Fin A, r₁ (τ a) = (-1) * r₁ a + 2 * policyMean π₁ r₁ := by
    intro a
    have h := hτ_x a
    dsimp [x₁, centeredReward] at h
    linarith
  have hs2_τ : ∀ tup : Fin G → Fin A,
      empVar (fun i => r₁ (τG tup i)) = empVar (fun i => r₁ (tup i)) := by
    intro tup
    have hfn : (fun i => r₁ (τG tup i)) = fun i => (-1) * r₁ (tup i) + 2 * policyMean π₁ r₁ := by
      funext i; exact hr_τ (tup i)
    rw [hfn, empVar_scale_shift hG1]
    ring
  have hpath_τ : ∀ tup : Fin G → Fin A,
      exactSampleStdPathGrad r₁ S₁ (τG tup) = - Tτ (exactSampleStdPathGrad r₁ S₁ tup) := by
    intro tup
    unfold exactSampleStdPathGrad
    dsimp only
    rw [hs2_τ]
    split_ifs with hs0
    · simp
    · funext j
      simp only [Pi.neg_apply]
      have hdiff_τ : ∀ i : Fin G,
          r₁ (τG tup i) - empMean (fun k => r₁ (τG tup k)) =
            -(r₁ (tup i) - empMean (fun k => r₁ (tup k))) := by
        intro i
        have h1 := sub_empMean_shift hG1 (fun k => r₁ (τG tup k)) (policyMean π₁ r₁) i
        have h2 := sub_empMean_shift hG1 (fun k => r₁ (tup k)) (policyMean π₁ r₁) i
        rw [← h1, ← h2]
        have hx_fn :
            (fun k => r₁ (τG tup k) - policyMean π₁ r₁) =
              fun k => -(r₁ (tup k) - policyMean π₁ r₁) := by
          funext k; exact hτ_x (tup k)
        have hi : r₁ (τG tup i) - policyMean π₁ r₁ = -(r₁ (tup i) - policyMean π₁ r₁) :=
          hτ_x (tup i)
        rw [hi, hx_fn]
        unfold empMean
        rw [Finset.sum_neg_distrib, neg_div]
        ring
      have hT_rhs :
          Tτ (faSampleGrad r₁ S₁ (1 / Real.sqrt (empVar (fun i => r₁ (tup i)))) tup) j =
            (1 / Real.sqrt (empVar (fun i => r₁ (tup i))) / (G : ℝ)) *
              ∑ i : Fin G,
                (r₁ (tup i) - empMean (fun k => r₁ (tup k))) * Tτ (S₁ (tup i)) j := by
        unfold faSampleGrad
        rw [linearMap_smul_apply]
        congr 1
        exact linearMap_weighted_sum_apply Tτ Finset.univ
          (fun i => r₁ (tup i) - empMean (fun k => r₁ (tup k))) (fun i => S₁ (tup i)) j
      change (1 / Real.sqrt (empVar (fun i => r₁ (tup i))) / (G : ℝ)) *
          (∑ i : Fin G, (r₁ (τG tup i) - empMean (fun k => r₁ (τG tup k))) * S₁ (τG tup i) j) =
        - Tτ (faSampleGrad r₁ S₁ (1 / Real.sqrt (empVar (fun i => r₁ (tup i)))) tup) j
      rw [hT_rhs]
      have hS_fn : ∀ i : Fin G, S₁ (τG tup i) j = Tτ (S₁ (tup i)) j := fun i =>
        congr_fun (hτ_S (tup i)) j
      simp_rw [hdiff_τ, hS_fn, neg_mul]
      rw [Finset.sum_neg_distrib]
      ring
  have hEg₁_odd : Tτ Eg₁ = -Eg₁ := by
    funext j
    simp only [Pi.neg_apply]
    have hsum_eq :
        Eg₁ j = ∑ tup : Fin G → Fin A,
          prodProb π₁ (τG tup) * exactSampleStdPathGrad r₁ S₁ (τG tup) j := by
      unfold Eg₁ expectedSampleStdGrad prodExpectVec prodExpect
      exact (Equiv.sum_comp τG
        (fun tup => prodProb π₁ tup * exactSampleStdPathGrad r₁ S₁ tup j)).symm
    have hTEg :
        Tτ Eg₁ j = ∑ tup : Fin G → Fin A,
          prodProb π₁ tup * Tτ (exactSampleStdPathGrad r₁ S₁ tup) j := by
      unfold Eg₁ expectedSampleStdGrad prodExpectVec prodExpect
      exact linearMap_weighted_sum_apply Tτ Finset.univ
        (prodProb π₁) (exactSampleStdPathGrad r₁ S₁) j
    have hneg : Eg₁ j = - Tτ Eg₁ j := by
      rw [hsum_eq, hTEg, ← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun tup _ => ?_
      rw [hprob_τ, hpath_τ]
      simp [mul_neg]
    linarith
  obtain ⟨α, hα⟩ := hEigenspace Eg₁ hEg₁_odd
  let cG : ℝ := α * σ₁
  have hEg₁_cG : ∀ j, Eg₁ j = cG * (gJ₁ j / σ₁) := by
    intro j
    rw [congr_fun hα j]
    dsimp [cG]
    field_simp [ne_of_gt hσ₁_pos]
  have hcG_pos : 0 < cG := by
    have hexp_inner :
        matInner Fpinv₁ Eg₁ gJ₁ =
          ∑ tup : Fin G → Fin A,
            prodProb π₁ tup * matInner Fpinv₁ (exactSampleStdPathGrad r₁ S₁ tup) gJ₁ := by
      rw [matInner_eq_sum_matVec]
      unfold Eg₁ expectedSampleStdGrad prodExpectVec prodExpect
      simp_rw [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun tup _ => ?_
      simp_rw [mul_assoc, ← Finset.mul_sum, ← matInner_eq_sum_matVec]
    have hpath_nonneg :
        ∀ tup : Fin G → Fin A,
          0 ≤ prodProb π₁ tup * matInner Fpinv₁ (exactSampleStdPathGrad r₁ S₁ tup) gJ₁ := by
      intro tup
      have hp_nonneg : 0 ≤ prodProb π₁ tup :=
        Finset.prod_nonneg fun i _ => hπ₁_nonneg (tup i)
      refine mul_nonneg hp_nonneg ?_
      unfold exactSampleStdPathGrad
      dsimp only
      split_ifs with hs0
      · simp [matInner]
      · have hw_nonneg : 0 ≤ 1 / Real.sqrt (empVar (fun i => r₁ (tup i))) := by positivity
        exact (thm24_2b_npg_realizable_pathwise_nonneg hG1 π₁ r₁ S₁ Fpinv₁ hReal₁ hw_nonneg tup).2
    obtain ⟨path₀, hp₀_pos, hs₀_pos⟩ := hNondegPath
    have hpath₀_pos :
        0 < prodProb π₁ path₀ * matInner Fpinv₁ (exactSampleStdPathGrad r₁ S₁ path₀) gJ₁ := by
      refine mul_pos hp₀_pos ?_
      unfold exactSampleStdPathGrad
      dsimp only
      have hs0_ne : empVar (fun i => r₁ (path₀ i)) ≠ 0 := ne_of_gt hs₀_pos
      simp only [hs0_ne, ↓reduceIte]
      have hw_nonneg : 0 ≤ 1 / Real.sqrt (empVar (fun i => r₁ (path₀ i))) := by positivity
      rw [(thm24_2b_npg_realizable_pathwise_nonneg hG1 π₁ r₁ S₁ Fpinv₁ hReal₁ hw_nonneg path₀).1]
      have hsqrt_pos : 0 < Real.sqrt (empVar (fun i => r₁ (path₀ i))) := Real.sqrt_pos.mpr hs₀_pos
      positivity
    have hinner_pos : 0 < matInner Fpinv₁ Eg₁ gJ₁ := by
      rw [hexp_inner]
      exact Finset.sum_pos' (fun tup _ => hpath_nonneg tup) ⟨path₀, Finset.mem_univ path₀, hpath₀_pos⟩
    have hinner_eq : matInner Fpinv₁ Eg₁ gJ₁ = α * σ₁ ^ 2 := by
      have hEg_α : Eg₁ = fun j => α * gJ₁ j := hα
      rw [hEg_α, matInner_eq_sum_matVec]
      have hpull :
          (∑ i : Fin d, (α * gJ₁ i) * matVec Fpinv₁ gJ₁ i) =
            α * matInner Fpinv₁ gJ₁ gJ₁ := by
        rw [matInner_eq_sum_matVec, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hpull, hNorm₁]
    rw [hinner_eq] at hinner_pos
    have hα_pos : 0 < α := pos_of_mul_pos_left hinner_pos (sq_nonneg σ₁)
    exact mul_pos hα_pos hσ₁_pos
  have hPrompt_eq :
      ∀ q : Fin K, ∀ j : Fin d,
        expectedSampleStdGrad (G := G) (π q) (r q) (S q) j =
          cG * (faGradJ (π q) (centeredReward (π q) (r q)) (S q) j / policyStd (π q) (r q)) := by
    intro q j
    have hlam_pos := hlam q
    have hvar_q : policyVar (π q) (r q) = (lam q) ^ 2 * policyVar π₁ r₁ := by
      unfold policyVar
      rw [← Equiv.sum_comp (bij q) (fun b => π q b * (centeredReward (π q) (r q) b) ^ 2)]
      simp_rw [hπ_eq q, hx_eq q]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    have hσ_q : policyStd (π q) (r q) = lam q * σ₁ := by
      dsimp [σ₁, policyStd]
      rw [hvar_q, Real.sqrt_mul (sq_nonneg (lam q)), Real.sqrt_sq (le_of_lt hlam_pos)]
    have hgJ_q :
        faGradJ (π q) (centeredReward (π q) (r q)) (S q) j = lam q * (T q gJ₁ j) := by
      unfold faGradJ
      rw [← Equiv.sum_comp (bij q)
        (fun b => π q b * centeredReward (π q) (r q) b * S q b j)]
      have hS_coord : ∀ a, S q (bij q a) j = T q (S₁ a) j := fun a => congr_fun (hS_eq q a) j
      simp_rw [hπ_eq q, hx_eq q, hS_coord]
      have hTrhs :
          T q gJ₁ j = ∑ a : Fin A, (π₁ a * x₁ a) * T q (S₁ a) j := by
        unfold gJ₁ faGradJ
        exact linearMap_weighted_sum_apply (T q) Finset.univ (fun a => π₁ a * x₁ a) S₁ j
      rw [hTrhs, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => by ring
    let bijG : (Fin G → Fin A) ≃ (Fin G → Fin A) := Equiv.piCongrRight (fun _ => bij q)
    have hprob_q : ∀ tup : Fin G → Fin A, prodProb (π q) (bijG tup) = prodProb π₁ tup := by
      intro tup; unfold prodProb bijG; simp [hπ_eq q]
    have hr_q : ∀ a : Fin A,
        r q (bij q a) = lam q * r₁ a + (policyMean (π q) (r q) - lam q * policyMean π₁ r₁) := by
      intro a
      have h := hx_eq q a
      dsimp [x₁, centeredReward] at h
      linarith
    have hs2_q : ∀ tup : Fin G → Fin A,
        empVar (fun i => r q (bijG tup i)) = (lam q) ^ 2 * empVar (fun i => r₁ (tup i)) := by
      intro tup
      have hfn :
          (fun i => r q (bijG tup i)) =
            fun i => lam q * r₁ (tup i) + (policyMean (π q) (r q) - lam q * policyMean π₁ r₁) := by
        funext i; exact hr_q (tup i)
      rw [hfn, empVar_scale_shift hG1]
    have hpath_q : ∀ tup : Fin G → Fin A,
        exactSampleStdPathGrad (r q) (S q) (bijG tup) =
          T q (exactSampleStdPathGrad r₁ S₁ tup) := by
      intro tup
      unfold exactSampleStdPathGrad
      dsimp only
      rw [hs2_q]
      have hlam2_ne : (lam q) ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hlam_pos)
      by_cases hs0 : empVar (fun i => r₁ (tup i)) = 0
      · simp [hs0]
      · have hs_mul_ne : (lam q) ^ 2 * empVar (fun i => r₁ (tup i)) ≠ 0 := mul_ne_zero hlam2_ne hs0
        simp only [hs_mul_ne, hs0, ↓reduceIte]
        funext k
        rw [Real.sqrt_mul (sq_nonneg (lam q)), Real.sqrt_sq (le_of_lt hlam_pos)]
        have hdiff_q : ∀ i : Fin G,
            r q (bijG tup i) - empMean (fun m => r q (bijG tup m)) =
              lam q * (r₁ (tup i) - empMean (fun m => r₁ (tup m))) := by
          intro i
          have h1 := sub_empMean_shift hG1 (fun m => r q (bijG tup m)) (policyMean (π q) (r q)) i
          have h2 := sub_empMean_shift hG1 (fun m => r₁ (tup m)) (policyMean π₁ r₁) i
          rw [← h1, ← h2]
          have hxfn :
              (fun m => r q (bijG tup m) - policyMean (π q) (r q)) =
                fun m => lam q * (r₁ (tup m) - policyMean π₁ r₁) := by
            funext m; exact hx_eq q (tup m)
          have hi :
              r q (bijG tup i) - policyMean (π q) (r q) =
                lam q * (r₁ (tup i) - policyMean π₁ r₁) := hx_eq q (tup i)
          rw [hi, hxfn]
          unfold empMean
          rw [← Finset.mul_sum]
          ring
        have hT_rhs :
            T q (faSampleGrad r₁ S₁ (1 / Real.sqrt (empVar (fun i => r₁ (tup i)))) tup) k =
              (1 / Real.sqrt (empVar (fun i => r₁ (tup i))) / (G : ℝ)) *
                ∑ i : Fin G,
                  (r₁ (tup i) - empMean (fun m => r₁ (tup m))) * T q (S₁ (tup i)) k := by
          unfold faSampleGrad
          rw [linearMap_smul_apply]
          congr 1
          exact linearMap_weighted_sum_apply (T q) Finset.univ
            (fun i => r₁ (tup i) - empMean (fun m => r₁ (tup m))) (fun i => S₁ (tup i)) k
        change (1 / (lam q * Real.sqrt (empVar (fun i => r₁ (tup i)))) / (G : ℝ)) *
            (∑ i : Fin G, (r q (bijG tup i) - empMean (fun m => r q (bijG tup m))) *
              S q (bijG tup i) k) =
          T q (faSampleGrad r₁ S₁ (1 / Real.sqrt (empVar (fun i => r₁ (tup i)))) tup) k
        rw [hT_rhs]
        have hS_fn : ∀ i : Fin G, S q (bijG tup i) k = T q (S₁ (tup i)) k := fun i =>
          congr_fun (hS_eq q (tup i)) k
        simp_rw [hdiff_q, hS_fn]
        have hpull_lam :
            (∑ i : Fin G,
                (lam q * (r₁ (tup i) - empMean (fun m => r₁ (tup m)))) * T q (S₁ (tup i)) k) =
              lam q * ∑ i : Fin G,
                (r₁ (tup i) - empMean (fun m => r₁ (tup m))) * T q (S₁ (tup i)) k := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
        rw [hpull_lam]
        have hlam_ne : lam q ≠ 0 := ne_of_gt hlam_pos
        field_simp [hlam_ne]
    have hEg_q : expectedSampleStdGrad (G := G) (π q) (r q) (S q) j = T q Eg₁ j := by
      unfold expectedSampleStdGrad prodExpectVec prodExpect
      rw [← Equiv.sum_comp bijG
        (fun tup => prodProb (π q) tup * exactSampleStdPathGrad (r q) (S q) tup j)]
      have hTEg₁ :
          T q Eg₁ j = ∑ tup : Fin G → Fin A,
            prodProb π₁ tup * T q (exactSampleStdPathGrad r₁ S₁ tup) j := by
        unfold Eg₁ expectedSampleStdGrad prodExpectVec prodExpect
        exact linearMap_weighted_sum_apply (T q) Finset.univ
          (prodProb π₁) (exactSampleStdPathGrad r₁ S₁) j
      rw [hTEg₁]
      refine Finset.sum_congr rfl fun tup _ => ?_
      rw [hprob_q, hpath_q]
    have hTEg_cG : T q Eg₁ j = cG * (T q gJ₁ j / σ₁) := by
      have hfn : Eg₁ = fun k => (cG / σ₁) * gJ₁ k := by
        funext k; rw [hEg₁_cG k]; ring
      rw [hfn, linearMap_smul_apply]
      ring
    rw [hEg_q, hTEg_cG, hgJ_q, hσ_q]
    have hlam_ne : lam q ≠ 0 := ne_of_gt hlam_pos
    field_simp [hlam_ne, ne_of_gt hσ₁_pos]
  refine ⟨cG, hcG_pos, hPrompt_eq, ?_⟩
  intro P μ
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hratio_pos : 0 < cG / kappaG G := div_pos hcG_pos hκ_pos
  have hQ_scale :
      multiPromptSampleQ G P μ π r S = (cG / kappaG G) * multiPromptPopQ G P μ π r S := by
    unfold multiPromptSampleQ multiPromptPopQ
    simp_rw [hPrompt_eq, matInner_eq_sum_matVec]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold matVec
    have hrhs :
        (∑ k : Fin d,
            P i k *
              (kappaG G *
                ∑ q : Fin K,
                  μ q *
                    (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                      policyStd (π q) (r q)))) =
          kappaG G *
            ∑ k : Fin d,
              P i k *
                ∑ q : Fin K,
                  μ q *
                    (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                      policyStd (π q) (r q)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => by ring
    have hlhs :
        (∑ k : Fin d,
            P i k *
              ∑ q : Fin K,
                μ q *
                  (cG *
                    (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                      policyStd (π q) (r q)))) =
          cG *
            ∑ k : Fin d,
              P i k *
                ∑ q : Fin K,
                  μ q *
                    (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                      policyStd (π q) (r q)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      have hq :
          (∑ q : Fin K,
              μ q *
                (cG *
                  (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                    policyStd (π q) (r q)))) =
            cG *
              ∑ q : Fin K,
                μ q *
                  (faGradJ (π q) (centeredReward (π q) (r q)) (S q) k /
                    policyStd (π q) (r q)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun q _ => by ring
      rw [hq]
      ring
    rw [hlhs, hrhs]
    field_simp [ne_of_gt hκ_pos]
  refine ⟨hQ_scale, ?_, ?_, ?_⟩
  · rw [hQ_scale]; exact mul_pos_iff_of_pos_left hratio_pos
  · rw [hQ_scale]
    constructor <;> intro h
    · exact neg_of_mul_neg_right h (le_of_lt hratio_pos)
    · exact mul_neg_of_pos_of_neg hratio_pos h
  · rw [hQ_scale]; exact mul_eq_zero_iff_left (ne_of_gt hratio_pos)

/-! ### Exact `G = 3` Finite-Sample Sign-Reversal Certificates (Theorem 15.8 & Theorem 24.3(c)) -/

/-- Policy `π = (2/3, 1/6, 1/6)` for the `G = 3` sign-reversal instance (Theorem 15.8). -/
noncomputable def piG3Tab : Fin 3 → ℝ := ![2 / 3, 1 / 6, 1 / 6]

/-- Two-prompt reward family `r₁ = (-2, 0, -3)`, `r₂ = (-3, -5, 4)` (Theorems 15.8 & 24.3(c)). -/
def rG3 : Fin 2 → Fin 3 → ℝ := ![![-2, 0, -3], ![-3, -5, 4]]

/-- Prompt weights `μ = (13/20, 7/20)` for Tabular Theorem 15.8. -/
noncomputable def muG3Tab : Fin 2 → ℝ := ![13 / 20, 7 / 20]

/-- Heterogeneous linear-softmax policies `π₁ = (20/31, 5/31, 6/31)` and `π₂ = (5/8, 3/16, 3/16)`
for Theorem 24.3(c). -/
noncomputable def piG3FA : Fin 2 → Fin 3 → ℝ :=
  ![![20 / 31, 5 / 31, 6 / 31], ![5 / 8, 3 / 16, 3 / 16]]

/-- Full-rank distinct feature matrices `Φ₁ = I₃` and `Φ₂ = [[1,0,0],[0,1,1],[0,0,1]]`
for Theorem 24.3(c). -/
def phiG3FA : Fin 2 → Fin 3 → Fin 3 → ℝ :=
  ![![![1, 0, 0], ![0, 1, 0], ![0, 0, 1]],
    ![![1, 0, 0], ![0, 1, 1], ![0, 0, 1]]]

/-- Score function `S_q(a) = Φ_q(a) - ∑_{a'} π_q(a') Φ_q(a')` for Theorem 24.3(c). -/
noncomputable def scoreG3FA (q : Fin 2) (a : Fin 3) : Fin 3 → ℝ :=
  fun j => phiG3FA q a j - ∑ b : Fin 3, piG3FA q b * phiG3FA q b j

/-- Prompt weights `μ = (13/25, 12/25)` for Theorem 24.3(c). -/
noncomputable def muG3FA : Fin 2 → ℝ := ![13 / 25, 12 / 25]

lemma sqrt_bounds_for_G3_certs :
    Real.sqrt 2 < 3 / 2 ∧
    Real.sqrt 14 < 4 ∧
    (23 / 2 : ℝ) < Real.sqrt 134 ∧
    (5 : ℝ) < Real.sqrt 29 ∧
    Real.sqrt 293 < 18 ∧
    (28 : ℝ) < Real.sqrt 790 ∧
    Real.sqrt 2319 < 49 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num
  · rw [Real.lt_sqrt (by norm_num)]; norm_num
  · rw [Real.sqrt_lt' (by norm_num)]; norm_num

lemma sqrt_div_nine (n : ℝ) (hn : 0 ≤ n) : Real.sqrt (n / 9) = Real.sqrt n / 3 := by
  rw [Real.sqrt_div hn]
  norm_num

lemma sqrt_eight : Real.sqrt 8 = 2 * Real.sqrt 2 := by
  have h : (8 : ℝ) = 2 ^ 2 * 2 := by norm_num
  rw [h, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

lemma sqrt_ninety_eight : Real.sqrt 98 = 7 * Real.sqrt 2 := by
  have h : (98 : ℝ) = 7 ^ 2 * 2 := by norm_num
  rw [h, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

lemma sqrt_eighteen : Real.sqrt 18 = 3 * Real.sqrt 2 := by
  have h : (18 : ℝ) = 3 ^ 2 * 2 := by norm_num
  rw [h, Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]

/-- Explicit enumeration of `∑ tup : Fin 3 → Fin 3` into `3 × 3 × 3 = 27` terms. -/
lemma sum_fin3_arrow {M : Type*} [AddCommMonoid M] (f : (Fin 3 → Fin 3) → M) :
    (∑ tup : Fin 3 → Fin 3, f tup) =
      ∑ a : Fin 3, ∑ b : Fin 3, ∑ c : Fin 3, f ![a, b, c] := by
  let e : (Fin 3 × Fin 3 × Fin 3) ≃ (Fin 3 → Fin 3) :=
    { toFun := fun ⟨a, b, c⟩ => ![a, b, c]
      invFun := fun t => (t 0, t 1, t 2)
      left_inv := fun ⟨a, b, c⟩ => by simp
      right_inv := fun t => by
        funext i; fin_cases i <;> rfl }
  rw [← Equiv.sum_comp e f]
  erw [Fintype.sum_prod_type, Finset.sum_congr rfl fun a _ => Fintype.sum_prod_type _]
  rfl

/-- **Theorem 15.8 (`G = 3` Tabular Finite-Sample Sign-Reversal Certificate)**.
In the `|A| = 3, K = 2` tabular instance `π = (2/3, 1/6, 1/6)`, `r₁ = (-2, 0, -3)`,
`r₂ = (-3, -5, 4)`, `μ = (13/20, 7/20)` at `G = 3, δ = 0`:
`Q_pop(G = 3) > 0` while `Q_samp(G = 3) < 0`! -/
theorem thm15_8_tabular_G3_sign_reversal_cert :
    let πFam : Fin 2 → Fin 3 → ℝ := fun _ => piG3Tab
    let SFam : Fin 2 → Fin 3 → Fin 3 → ℝ := fun _ => tabularScore piG3Tab
    0 < multiPromptPopQ 3 (idMat 3) muG3Tab πFam rG3 SFam ∧
    multiPromptSampleQ 3 (idMat 3) muG3Tab πFam rG3 SFam < 0 := by
  intro πFam SFam
  obtain ⟨hs2, hs14, hs134, hs29, hs293, _, _⟩ := sqrt_bounds_for_G3_certs
  have hs2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hs14_pos : 0 < Real.sqrt 14 := Real.sqrt_pos.mpr (by norm_num)
  have hs293_pos : 0 < Real.sqrt 293 := Real.sqrt_pos.mpr (by norm_num)
  constructor
  · have hpop_eq :
        multiPromptPopQ 3 (idMat 3) muG3Tab πFam rG3 SFam =
          (-13 / 900) / Real.sqrt 29 + (469 / 900) / Real.sqrt 293 := by
      unfold multiPromptPopQ
      rw [matInner_idMat]
      simp only [πFam, SFam, eucInner, kappaG, muG3Tab, piG3Tab, rG3, tabularScore,
        faGradJ, centeredReward, policyMean, policyStd, policyVar,
        Fin.sum_univ_two, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two]
      norm_num
      ring
    rw [hpop_eq]
    have h1 : (-13 / 900 : ℝ) / Real.sqrt 29 > (-13 / 900 : ℝ) / 5 := by
      have hdiv : 1 / Real.sqrt 29 < 1 / (5 : ℝ) := one_div_lt_one_div_of_lt (by norm_num) hs29
      exact (div_eq_mul_one_div (-13 / 900 : ℝ) (Real.sqrt 29)) ▸
        (div_eq_mul_one_div (-13 / 900 : ℝ) 5) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    have h2 : (469 / 900 : ℝ) / Real.sqrt 293 > (469 / 900 : ℝ) / 18 := by
      have hdiv : 1 / (18 : ℝ) < 1 / Real.sqrt 293 := one_div_lt_one_div_of_lt hs293_pos hs293
      exact (div_eq_mul_one_div (469 / 900 : ℝ) 18) ▸
        (div_eq_mul_one_div (469 / 900 : ℝ) (Real.sqrt 293)) ▸
        mul_lt_mul_of_pos_left hdiv (by norm_num)
    linarith
  · have hsamp_eq :
        multiPromptSampleQ 3 (idMat 3) muG3Tab πFam rG3 SFam =
          (-11 / 900) / Real.sqrt 2 + (-13 / 1080) / Real.sqrt 14 +
            (329 / 5400) / Real.sqrt 134 := by
      unfold multiPromptSampleQ
      rw [matInner_idMat]
      unfold eucInner expectedSampleStdGrad prodExpectVec prodExpect
      simp_rw [sum_fin3_arrow]
      unfold exactSampleStdPathGrad faSampleGrad
      simp only [πFam, SFam, prodProb, empVar, empCov,
        empMean, muG3Tab, piG3Tab, rG3, tabularScore, faGradJ, centeredReward, policyMean,
        Fin.prod_univ_three, Fin.sum_univ_two, Fin.sum_univ_three,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
      norm_num [sqrt_div_nine, sqrt_eight, sqrt_ninety_eight, sqrt_eighteen]
      ring
    rw [hsamp_eq]
    have hb2 : (-11 / 900 : ℝ) / Real.sqrt 2 < (-11 / 900 : ℝ) / (3 / 2) := by
      have hdiv : 1 / (3 / 2 : ℝ) < 1 / Real.sqrt 2 := one_div_lt_one_div_of_lt hs2_pos hs2
      exact (div_eq_mul_one_div (-11 / 900 : ℝ) (Real.sqrt 2)) ▸
        (div_eq_mul_one_div (-11 / 900 : ℝ) (3 / 2)) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    have hb14 : (-13 / 1080 : ℝ) / Real.sqrt 14 < (-13 / 1080 : ℝ) / 4 := by
      have hdiv : 1 / (4 : ℝ) < 1 / Real.sqrt 14 := one_div_lt_one_div_of_lt hs14_pos hs14
      exact (div_eq_mul_one_div (-13 / 1080 : ℝ) (Real.sqrt 14)) ▸
        (div_eq_mul_one_div (-13 / 1080 : ℝ) 4) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    have hb134 : (329 / 5400 : ℝ) / Real.sqrt 134 < (329 / 5400 : ℝ) / (23 / 2) := by
      have hdiv : 1 / Real.sqrt 134 < 1 / (23 / 2 : ℝ) :=
        one_div_lt_one_div_of_lt (by norm_num) hs134
      exact (div_eq_mul_one_div (329 / 5400 : ℝ) (Real.sqrt 134)) ▸
        (div_eq_mul_one_div (329 / 5400 : ℝ) (23 / 2)) ▸
        mul_lt_mul_of_pos_left hdiv (by norm_num)
    linarith

/-- **Theorem 24.3(c) (`G = 3` Heterogeneous-Policy Linear-Softmax FA Sign-Reversal Certificate)**.
With distinct full-rank feature matrices `Φ₁ ≠ Φ₂`, distinct policies
`π₁ = (20/31, 5/31, 6/31) ≠ π₂ = (5/8, 3/16, 3/16)`, rewards `r₁ = (-2, 0, -3)`,
`r₂ = (-3, -5, 4)`, `μ = (13/25, 12/25)`, `P = I₃`, `G = 3, δ = 0`:
`Q_pop^P(G = 3) > 0` while `Q_samp^P(G = 3) < 0`! -/
theorem thm24_3c_hetero_fa_G3_sign_reversal_cert :
    piG3FA 0 ≠ piG3FA 1 ∧
    0 < multiPromptPopQ 3 (idMat 3) muG3FA piG3FA rG3 scoreG3FA ∧
    multiPromptSampleQ 3 (idMat 3) muG3FA piG3FA rG3 scoreG3FA < 0 := by
  obtain ⟨hs2, hs14, hs134, _, _, hs790, hs2319⟩ := sqrt_bounds_for_G3_certs
  have hs2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hs14_pos : 0 < Real.sqrt 14 := Real.sqrt_pos.mpr (by norm_num)
  have hs2319_pos : 0 < Real.sqrt 2319 := Real.sqrt_pos.mpr (by norm_num)
  refine ⟨?_, ?_, ?_⟩
  · intro hEq
    have h0 := congr_fun hEq 0
    simp [piG3FA] at h0
    norm_num at h0
  · have hpop_eq :
        multiPromptPopQ 3 (idMat 3) muG3FA piG3FA rG3 scoreG3FA =
          (-2503321951 / 5541126000) / Real.sqrt 790 +
            (2188919088 / 1230080000) / Real.sqrt 2319 := by
      unfold multiPromptPopQ
      rw [matInner_idMat]
      simp only [eucInner, kappaG, muG3FA, piG3FA, rG3, scoreG3FA, phiG3FA,
        faGradJ, centeredReward, policyMean, policyStd, policyVar,
        Fin.sum_univ_two, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_two]
      norm_num
      ring
    rw [hpop_eq]
    have h1 : (-2503321951 / 5541126000 : ℝ) / Real.sqrt 790 >
        (-2503321951 / 5541126000 : ℝ) / 28 := by
      have hdiv : 1 / Real.sqrt 790 < 1 / (28 : ℝ) :=
        one_div_lt_one_div_of_lt (by norm_num) hs790
      exact (div_eq_mul_one_div (-2503321951 / 5541126000 : ℝ) (Real.sqrt 790)) ▸
        (div_eq_mul_one_div (-2503321951 / 5541126000 : ℝ) 28) ▸
        mul_lt_mul_of_neg_left hdiv (by norm_num)
    have h2 : (2188919088 / 1230080000 : ℝ) / Real.sqrt 2319 >
        (2188919088 / 1230080000 : ℝ) / 49 := by
      have hdiv : 1 / (49 : ℝ) < 1 / Real.sqrt 2319 :=
        one_div_lt_one_div_of_lt hs2319_pos hs2319
      exact (div_eq_mul_one_div (2188919088 / 1230080000 : ℝ) 49) ▸
        (div_eq_mul_one_div (2188919088 / 1230080000 : ℝ) (Real.sqrt 2319)) ▸
        mul_lt_mul_of_pos_left hdiv (by norm_num)
    linarith
  · set c2 : ℝ :=
      (-12788906 / 715728775) * 3 +
      (-950917168799 / 87948751872000) * (3 / 2) +
      (-181446837 / 57258302000) +
      (10329501 / 98406400) * (3 / 7) +
      (40149189 / 9840640000) * (1 / 3)
    set c14 : ℝ := (-706173 / 114516604) * 3
    set c134 : ℝ := (50410377 / 1968128000) * 3
    have hsamp_eq :
        multiPromptSampleQ 3 (idMat 3) muG3FA piG3FA rG3 scoreG3FA =
          c2 / Real.sqrt 2 + c14 / Real.sqrt 14 + c134 / Real.sqrt 134 := by
      unfold multiPromptSampleQ
      rw [matInner_idMat]
      unfold eucInner expectedSampleStdGrad prodExpectVec prodExpect
      simp_rw [sum_fin3_arrow]
      unfold exactSampleStdPathGrad faSampleGrad
      simp only [c2, c14, c134, prodProb, empVar, empCov,
        empMean, muG3FA, piG3FA, rG3, scoreG3FA, phiG3FA, faGradJ, centeredReward, policyMean,
        Fin.prod_univ_three, Fin.sum_univ_two, Fin.sum_univ_three,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
      norm_num [sqrt_div_nine, sqrt_eight, sqrt_ninety_eight, sqrt_eighteen]
      ring
    rw [hsamp_eq]
    have hc2_neg : c2 < 0 := by norm_num [c2]
    have hc14_neg : c14 < 0 := by norm_num [c14]
    have hc134_pos : 0 < c134 := by norm_num [c134]
    have hb2 : c2 / Real.sqrt 2 < c2 / (3 / 2) := by
      have hdiv : 1 / (3 / 2 : ℝ) < 1 / Real.sqrt 2 := one_div_lt_one_div_of_lt hs2_pos hs2
      exact (div_eq_mul_one_div c2 (Real.sqrt 2)) ▸ (div_eq_mul_one_div c2 (3 / 2)) ▸
        mul_lt_mul_of_neg_left hdiv hc2_neg
    have hb14 : c14 / Real.sqrt 14 < c14 / 4 := by
      have hdiv : 1 / (4 : ℝ) < 1 / Real.sqrt 14 := one_div_lt_one_div_of_lt hs14_pos hs14
      exact (div_eq_mul_one_div c14 (Real.sqrt 14)) ▸ (div_eq_mul_one_div c14 4) ▸
        mul_lt_mul_of_neg_left hdiv hc14_neg
    have hb134 : c134 / Real.sqrt 134 < c134 / (23 / 2) := by
      have hdiv : 1 / Real.sqrt 134 < 1 / (23 / 2 : ℝ) :=
        one_div_lt_one_div_of_lt (by norm_num) hs134
      exact (div_eq_mul_one_div c134 (Real.sqrt 134)) ▸ (div_eq_mul_one_div c134 (23 / 2)) ▸
        mul_lt_mul_of_pos_left hdiv hc134_pos
    have hsum_neg : c2 / (3 / 2) + c14 / 4 + c134 / (23 / 2) < 0 := by
      norm_num [c2, c14, c134]
    linarith

/-! ## Section 3: Pure Binary `{0,1}` RLVR `G ∈ {2,3}` Immunity, `G = 4` Distortion & `K = 2` Collapse -/

/-- Pure binary `{0,1}` sample-std binomial weight function (`δ = 0`, Theorem 26.2 & Theorem 29.10):
`w_{G,0}(p) = ∑_{m=1}^{G-1} C(G, m) p^m (1 - p)^{G - m} √((m/G)(1 - m/G))`. -/
noncomputable def binomSampleWeight (G : ℕ) (p : ℝ) : ℝ :=
  ∑ m ∈ Finset.Ico 1 G,
    (Nat.choose G m : ℝ) * p ^ m * (1 - p) ^ (G - m) *
      Real.sqrt (((m : ℝ) / (G : ℝ)) * (1 - (m : ℝ) / (G : ℝ)))

/-- **Theorem 29.10(a-1) (`G = 2` Exact Binomial Weight Identity)**.
`w_{2,0}(p) = p (1 - p)`. -/
theorem thm29_10_w2_exact (p : ℝ) :
    binomSampleWeight 2 p = p * (1 - p) := by
  unfold binomSampleWeight
  have hIco : Finset.Ico 1 2 = {1} := by decide
  rw [hIco, Finset.sum_singleton]
  norm_num
  ring

/-- **Theorem 29.10(a-2) (`G = 3` Exact Binomial Weight Identity)**.
`w_{3,0}(p) = √2 · p (1 - p)`. -/
theorem thm29_10_w3_exact (p : ℝ) :
    binomSampleWeight 3 p = Real.sqrt 2 * (p * (1 - p)) := by
  unfold binomSampleWeight
  have hIco : Finset.Ico 1 3 = {1, 2} := by decide
  rw [hIco, Finset.sum_pair (by decide)]
  norm_num
  ring

/-- **Theorem 29.10(a-3) (`G = 4` Exact Binomial Weight Identity & Distortion Onset)**.
`w_{4,0}(p) = √3 · p(1-p) - (2√3 - 3) · (p(1-p))^2`. -/
theorem thm29_10_w4_exact (p : ℝ) :
    binomSampleWeight 4 p =
      Real.sqrt 3 * (p * (1 - p)) - (2 * Real.sqrt 3 - 3) * (p * (1 - p)) ^ 2 := by
  unfold binomSampleWeight
  have hIco : Finset.Ico 1 4 = {1, 2, 3} := by decide
  rw [hIco]
  simp only [Finset.mem_insert, Finset.mem_singleton, OfNat.one_ne_ofNat, Nat.reduceEqDiff,
    or_self, not_false_eq_true, Finset.sum_insert, Finset.sum_singleton]
  have hc42 : Nat.choose 4 2 = 6 := by decide
  rw [hc42]
  norm_num
  ring

/-- **Theorem 29.10(a-4) (Strict Positivity of the `G = 4` Distortion Coefficient)**.
`2 √3 - 3 > 0`. -/
theorem thm29_10_w4_distortion_coeff_pos :
    (0 : ℝ) < 2 * Real.sqrt 3 - 3 := by
  have h : (3 : ℝ) < 2 * Real.sqrt 3 := by
    have h1 : (3 / 2 : ℝ) < Real.sqrt 3 := by
      rw [Real.lt_sqrt (by norm_num)]; norm_num
    linarith
  linarith

/-- Logistic sigmoid `σ_log(z) = 1 / (1 + e^{-z})`. -/
noncomputable def logistic (z : ℝ) : ℝ :=
  1 / (1 + Real.exp (-z))

lemma logistic_pos (z : ℝ) : 0 < logistic z := by
  unfold logistic
  have h : 0 < 1 + Real.exp (-z) := by linarith [Real.exp_pos (-z)]
  exact div_pos zero_lt_one h

lemma logistic_lt_one (z : ℝ) : logistic z < 1 := by
  unfold logistic
  have hexp : 0 < Real.exp (-z) := Real.exp_pos (-z)
  rw [div_lt_one (by linarith)]
  linarith

lemma one_sub_logistic (z : ℝ) : 1 - logistic z = Real.exp (-z) / (1 + Real.exp (-z)) := by
  unfold logistic
  have hne : 1 + Real.exp (-z) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
  field_simp [hne]
  ring

lemma logistic_neg (z : ℝ) : logistic (-z) = 1 - logistic z := by
  rw [one_sub_logistic]
  unfold logistic
  have hexp : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hpos1 : 1 + Real.exp z ≠ 0 := ne_of_gt (by linarith [Real.exp_pos z])
  have hpos2 : 1 + Real.exp (-z) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
  rw [neg_neg]
  field_simp [hpos1, hpos2]
  linarith

lemma hasDerivAt_logistic (z : ℝ) :
    HasDerivAt logistic (logistic z * (1 - logistic z)) z := by
  unfold logistic
  have hd_inner : HasDerivAt (fun x : ℝ => 1 + Real.exp (-x)) (-Real.exp (-z)) z := by
    have hneg : HasDerivAt (fun x : ℝ => -x) (-1) z := (hasDerivAt_id z).neg
    have hexp : HasDerivAt (fun x : ℝ => Real.exp (-x)) (Real.exp (-z) * (-1)) z :=
      (Real.hasDerivAt_exp (-z)).comp z hneg
    simpa using hexp.const_add 1
  have hden_ne : 1 + Real.exp (-z) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
  have hd := hd_inner.inv hden_ne
  convert hd using 1
  · funext x; simp [one_div]
  · field_simp [hden_ne]
    ring

/-- **Theorem 29.10(a) (`G ∈ {2, 3}` Global Exact Immunity for Arbitrary Network Architectures)**.
For ANY arbitrary context space `𝒬`, linear expectation/integral operator `E_μ : (𝒬 → ℝ) → ℝ`
(or finite mixture), arbitrary smooth network logit `f_θ : 𝒬 → ℝ` with parameter gradient
`grad_f : 𝒬 → Fin d → ℝ` (`p_q(θ) = σ_log(f_θ(q))`), true objective gradient
`(∇_θ J)_j = E_μ[p_q(1 - p_q) (∇_θ f_θ(q))_j]`, sample-std expected drift
`(F_G^(S))_j = E_μ[w_{G,0}(p_q) (∇_θ f_θ(q))_j]`, and ANY PSD preconditioner `P`:
- When `G = 2`: `F_2^(S) = 1 · ∇_θ J` and `Q_samp^P = ‖∇_θ J‖_P^2 ≥ 0` (zero anti-learning);
- When `G = 3`: `F_3^(S) = √2 · ∇_θ J` and `Q_samp^P = √2 · ‖∇_θ J‖_P^2 ≥ 0` (zero anti-learning). -/
theorem thm29_10_G2_G3_global_immunity {𝒬 : Type*} {d : ℕ}
    (E_μ : (𝒬 → ℝ) → ℝ)
    (hE_smul : ∀ (c : ℝ) (g : 𝒬 → ℝ), E_μ (fun q => c * g q) = c * E_μ g)
    (f_θ : 𝒬 → ℝ) (grad_f : 𝒬 → Fin d → ℝ)
    {P : Fin d → Fin d → ℝ} (hPSD : ∀ v : Fin d → ℝ, 0 ≤ matInner P v v) :
    let p : 𝒬 → ℝ := fun q => logistic (f_θ q)
    let gradJ : Fin d → ℝ := fun j => E_μ (fun q => p q * (1 - p q) * grad_f q j)
    let driftG : ℕ → Fin d → ℝ := fun G j => E_μ (fun q => binomSampleWeight G (p q) * grad_f q j)
    (driftG 2 = gradJ ∧ 0 ≤ matInner P gradJ (driftG 2)) ∧
    (driftG 3 = (fun j => Real.sqrt 2 * gradJ j) ∧
      matInner P gradJ (driftG 3) = Real.sqrt 2 * matInner P gradJ gradJ ∧
      0 ≤ matInner P gradJ (driftG 3)) := by
  intro p gradJ driftG
  constructor
  · have hd2 : driftG 2 = gradJ := by
      funext j
      dsimp [driftG, gradJ]
      congr 1
      funext q
      rw [thm29_10_w2_exact]
    refine ⟨hd2, ?_⟩
    rw [hd2]
    exact hPSD gradJ
  · have hd3 : driftG 3 = fun j => Real.sqrt 2 * gradJ j := by
      funext j
      dsimp [driftG, gradJ]
      have hfn :
          (fun q => binomSampleWeight 3 (p q) * grad_f q j) =
            fun q => Real.sqrt 2 * (p q * (1 - p q) * grad_f q j) := by
        funext q
        rw [thm29_10_w3_exact]
        ring
      rw [hfn, hE_smul]
    have hQ3 : matInner P gradJ (driftG 3) = Real.sqrt 2 * matInner P gradJ gradJ := by
      rw [hd3]
      unfold matInner
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    refine ⟨hd3, hQ3, ?_⟩
    rw [hQ3]
    exact mul_nonneg (Real.sqrt_nonneg 2) (hPSD gradJ)

/-! ### `K = 2, d = 1` Binary Logistic Std Ratio `γ(θ)` & Exponential Collapse Band (Theorem 21.2(b)) -/

/-- Binary Bernoulli policy standard deviation `σ(z) = √(σ_log(z) (1 - σ_log(z)))`. -/
noncomputable def binaryLogisticStd (z : ℝ) : ℝ :=
  Real.sqrt (logistic z * (1 - logistic z))

/-- `K = 2, d = 1` standard-deviation ratio `γ_b(θ) = cosh((b - θ)/2) / cosh(θ/2)`. -/
noncomputable def binaryStdRatio (b θ : ℝ) : ℝ :=
  Real.cosh ((b - θ) / 2) / Real.cosh (θ / 2)

lemma cosh_pos_all (x : ℝ) : 0 < Real.cosh x := by
  rw [Real.cosh_eq]
  linarith [Real.exp_pos x, Real.exp_pos (-x)]

lemma binaryLogisticStd_eq_inv_two_cosh (z : ℝ) :
    binaryLogisticStd z = 1 / (2 * Real.cosh (z / 2)) := by
  unfold binaryLogisticStd
  have hcosh_pos : 0 < 2 * Real.cosh (z / 2) := mul_pos (by norm_num) (cosh_pos_all (z / 2))
  have hprod : logistic z * (1 - logistic z) = (1 / (2 * Real.cosh (z / 2))) ^ 2 := by
    rw [one_sub_logistic, Real.cosh_eq]
    unfold logistic
    have he1 : Real.exp (z / 2) * Real.exp (z / 2) = Real.exp z := by
      rw [← Real.exp_add]; ring_nf
    have he2 : Real.exp (-(z / 2)) * Real.exp (-(z / 2)) = Real.exp (-z) := by
      rw [← Real.exp_add]; ring_nf
    have he3 : Real.exp (z / 2) * Real.exp (-(z / 2)) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have he4 : Real.exp z * Real.exp (-z) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hden1 : 1 + Real.exp (-z) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-z)])
    have hden2 : Real.exp (z / 2) + Real.exp (-(z / 2)) ≠ 0 :=
      ne_of_gt (by linarith [Real.exp_pos (z / 2), Real.exp_pos (-(z / 2))])
    field_simp [hden1, hden2]
    calc
      Real.exp (-z) * (Real.exp (z / 2) + Real.exp (-(z / 2))) ^ 2
          = Real.exp (-z) *
              (Real.exp (z / 2) * Real.exp (z / 2) +
                2 * (Real.exp (z / 2) * Real.exp (-(z / 2))) +
                Real.exp (-(z / 2)) * Real.exp (-(z / 2))) := by ring
      _ = Real.exp (-z) * (Real.exp z + 2 + Real.exp (-z)) := by rw [he1, he2, he3]; ring
      _ = (Real.exp z * Real.exp (-z)) + 2 * Real.exp (-z) + Real.exp (-z) ^ 2 := by ring
      _ = (1 + Real.exp (-z)) ^ 2 := by rw [he4]; ring
  rw [hprod, Real.sqrt_sq (le_of_lt (div_pos zero_lt_one hcosh_pos))]

lemma binaryLogisticStd_ratio_eq (b θ : ℝ) :
    binaryLogisticStd θ / binaryLogisticStd (b - θ) = binaryStdRatio b θ := by
  rw [binaryLogisticStd_eq_inv_two_cosh θ, binaryLogisticStd_eq_inv_two_cosh (b - θ)]
  unfold binaryStdRatio
  have h1 : 0 < Real.cosh (θ / 2) := cosh_pos_all _
  have h2 : 0 < Real.cosh ((b - θ) / 2) := cosh_pos_all _
  field_simp [ne_of_gt h1, ne_of_gt h2]

/-- Exact rational-exponential representation:
`γ_b(θ) = e^{-b/2} + (e^{b/2} - e^{-b/2}) / (e^θ + 1)`. -/
lemma binaryStdRatio_eq_exp_form (b θ : ℝ) :
    binaryStdRatio b θ =
      Real.exp (-b / 2) + (Real.exp (b / 2) - Real.exp (-b / 2)) / (Real.exp θ + 1) := by
  unfold binaryStdRatio
  rw [Real.cosh_eq, Real.cosh_eq]
  have hden1 : Real.exp (θ / 2) + Real.exp (-(θ / 2)) ≠ 0 :=
    ne_of_gt (by linarith [Real.exp_pos (θ / 2), Real.exp_pos (-(θ / 2))])
  have hden2 : Real.exp θ + 1 ≠ 0 := ne_of_gt (by linarith [Real.exp_pos θ])
  have he_p : Real.exp ((b - θ) / 2) * Real.exp (θ / 2) = Real.exp (b / 2) := by
    rw [← Real.exp_add]; congr 1; ring
  have he_m : Real.exp (-((b - θ) / 2)) * Real.exp (θ / 2) = Real.exp (-b / 2) * Real.exp θ := by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
  have he_t1 : Real.exp (θ / 2) * Real.exp (θ / 2) = Real.exp θ := by
    rw [← Real.exp_add]; congr 1; ring
  have he_t2 : Real.exp (-(θ / 2)) * Real.exp (θ / 2) = 1 := by
    rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
  have hnum :
      (Real.exp ((b - θ) / 2) + Real.exp (-((b - θ) / 2))) * Real.exp (θ / 2) =
        Real.exp (b / 2) + Real.exp (-b / 2) * Real.exp θ := by
    calc
      (Real.exp ((b - θ) / 2) + Real.exp (-((b - θ) / 2))) * Real.exp (θ / 2)
          = Real.exp ((b - θ) / 2) * Real.exp (θ / 2) +
              Real.exp (-((b - θ) / 2)) * Real.exp (θ / 2) := by ring
      _ = Real.exp (b / 2) + Real.exp (-b / 2) * Real.exp θ := by rw [he_p, he_m]
  have hden :
      (Real.exp (θ / 2) + Real.exp (-(θ / 2))) * Real.exp (θ / 2) = Real.exp θ + 1 := by
    calc
      (Real.exp (θ / 2) + Real.exp (-(θ / 2))) * Real.exp (θ / 2)
          = Real.exp (θ / 2) * Real.exp (θ / 2) + Real.exp (-(θ / 2)) * Real.exp (θ / 2) := by ring
      _ = Real.exp θ + 1 := by rw [he_t1, he_t2]
  have hfrac :
      ((Real.exp ((b - θ) / 2) + Real.exp (-((b - θ) / 2))) / 2) /
          ((Real.exp (θ / 2) + Real.exp (-(θ / 2))) / 2) =
        (Real.exp (b / 2) + Real.exp (-b / 2) * Real.exp θ) / (Real.exp θ + 1) := by
    have hehalf : Real.exp (θ / 2) ≠ 0 := ne_of_gt (Real.exp_pos _)
    calc
      ((Real.exp ((b - θ) / 2) + Real.exp (-((b - θ) / 2))) / 2) /
            ((Real.exp (θ / 2) + Real.exp (-(θ / 2))) / 2)
          = ((Real.exp ((b - θ) / 2) + Real.exp (-((b - θ) / 2))) * Real.exp (θ / 2)) /
              ((Real.exp (θ / 2) + Real.exp (-(θ / 2))) * Real.exp (θ / 2)) := by
            field_simp [hden1, hehalf]
      _ = (Real.exp (b / 2) + Real.exp (-b / 2) * Real.exp θ) / (Real.exp θ + 1) := by
            rw [hnum, hden]
  rw [hfrac]
  set eb := Real.exp (b / 2)
  set emb := Real.exp (-b / 2)
  set et := Real.exp θ
  field_simp [hden2]
  ring

/-- **Theorem 21.2(b-1) (Strict Monotonicity & Exact Range of `γ_b(θ)`)**.
For `b > 0`:
1. `γ_b(θ) = cosh((b - θ)/2) / cosh(θ/2)` is strictly decreasing (`StrictAnti`) on `ℝ`;
2. `range(γ_b) = (e^{-b/2}, e^{b/2})`. -/
theorem thm21_2b_stdRatio_strictAnti_and_range {b : ℝ} (hb : 0 < b) :
    StrictAnti (binaryStdRatio b) ∧
    Set.range (binaryStdRatio b) = Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
  have hdiff_pos : 0 < Real.exp (b / 2) - Real.exp (-b / 2) := by
    have hlt : -b / 2 < b / 2 := by linarith
    linarith [Real.exp_lt_exp.mpr hlt]
  constructor
  · intro θ₁ θ₂ hlt
    rw [binaryStdRatio_eq_exp_form b θ₁, binaryStdRatio_eq_exp_form b θ₂]
    have hd1 : 0 < Real.exp θ₁ + 1 := by linarith [Real.exp_pos θ₁]
    have hd2 : Real.exp θ₁ + 1 < Real.exp θ₂ + 1 := by linarith [Real.exp_lt_exp.mpr hlt]
    have hdiv :
        (Real.exp (b / 2) - Real.exp (-b / 2)) / (Real.exp θ₂ + 1) <
          (Real.exp (b / 2) - Real.exp (-b / 2)) / (Real.exp θ₁ + 1) :=
      div_lt_div_of_pos_left hdiff_pos hd1 hd2
    linarith
  · ext y
    simp only [Set.mem_range, Set.mem_Ioo]
    constructor
    · rintro ⟨θ, rfl⟩
      rw [binaryStdRatio_eq_exp_form b θ]
      have hexp : 0 < Real.exp θ := Real.exp_pos θ
      have hden : 1 < Real.exp θ + 1 := by linarith
      have hpos : 0 < (Real.exp (b / 2) - Real.exp (-b / 2)) / (Real.exp θ + 1) :=
        div_pos hdiff_pos (by linarith)
      have hlt1 :
          (Real.exp (b / 2) - Real.exp (-b / 2)) / (Real.exp θ + 1) <
            Real.exp (b / 2) - Real.exp (-b / 2) :=
        div_lt_self hdiff_pos hden
      exact ⟨by linarith, by linarith⟩
    · rintro ⟨hlo, hhi⟩
      let ratio := (Real.exp (b / 2) - y) / (y - Real.exp (-b / 2))
      have hratio_pos : 0 < ratio := div_pos (by linarith) (by linarith)
      refine ⟨Real.log ratio, ?_⟩
      rw [binaryStdRatio_eq_exp_form b (Real.log ratio), Real.exp_log hratio_pos]
      dsimp [ratio]
      set eb := Real.exp (b / 2)
      set emb := Real.exp (-b / 2)
      have hne1 : y - emb ≠ 0 := ne_of_gt (by linarith)
      have hne2 : eb - emb ≠ 0 := ne_of_gt hdiff_pos
      have hden_eq : (eb - y) / (y - emb) + 1 = (eb - emb) / (y - emb) := by
        rw [div_add_one hne1]; ring
      rw [hden_eq]
      field_simp [hne1, hne2]
      ring

/-- True accuracy objective `J(θ) = μ₁ σ_log(θ) + μ₂ σ_log(b - θ)` for `K = 2, d = 1` binary RLVR. -/
noncomputable def binaryTrueJ (b μ₁ μ₂ θ : ℝ) : ℝ :=
  μ₁ * logistic θ + μ₂ * logistic (b - θ)

/-- True objective derivative `J'(θ) = μ₁ σ_1(θ)^2 - μ₂ σ_2(θ)^2`. -/
noncomputable def binaryTrueJDeriv (b μ₁ μ₂ θ : ℝ) : ℝ :=
  μ₁ * (logistic θ * (1 - logistic θ)) - μ₂ * (logistic (b - θ) * (1 - logistic (b - θ)))

/-- Population-std GRPO surrogate derivative `J̃'(θ) = μ₁ σ_1(θ) - μ₂ σ_2(θ)`. -/
noncomputable def binaryPopGRPODeriv (b μ₁ μ₂ θ : ℝ) : ℝ :=
  μ₁ * binaryLogisticStd θ - μ₂ * binaryLogisticStd (b - θ)

/-- Instantaneous progress `Q(θ) = κ_G J'(θ) J̃'(θ)` for `K = 2, d = 1` population-std GRPO. -/
noncomputable def binaryPopQ (G : ℕ) (b μ₁ μ₂ θ : ℝ) : ℝ :=
  kappaG G * binaryTrueJDeriv b μ₁ μ₂ θ * binaryPopGRPODeriv b μ₁ μ₂ θ

lemma hasDerivAt_binaryTrueJ (b μ₁ μ₂ θ : ℝ) :
    HasDerivAt (binaryTrueJ b μ₁ μ₂) (binaryTrueJDeriv b μ₁ μ₂ θ) θ := by
  unfold binaryTrueJ binaryTrueJDeriv
  have h1 : HasDerivAt (fun x => μ₁ * logistic x) (μ₁ * (logistic θ * (1 - logistic θ))) θ :=
    (hasDerivAt_logistic θ).const_mul μ₁
  have hsub : HasDerivAt (fun x => b - x) (-1) θ := by
    simpa using (hasDerivAt_id θ).const_sub b
  have h2_raw :
      HasDerivAt (fun x => logistic (b - x))
        (logistic (b - θ) * (1 - logistic (b - θ)) * (-1)) θ :=
    (hasDerivAt_logistic (b - θ)).comp θ hsub
  have h2 :
      HasDerivAt (fun x => μ₂ * logistic (b - x))
        (-(μ₂ * (logistic (b - θ) * (1 - logistic (b - θ))))) θ := by
    convert h2_raw.const_mul μ₂ using 1
    ring
  have h12 :
      HasDerivAt (fun x => μ₁ * logistic x + μ₂ * logistic (b - x))
        (μ₁ * (logistic θ * (1 - logistic θ)) +
          -(μ₂ * (logistic (b - θ) * (1 - logistic (b - θ))))) θ :=
    HasDerivAt.add h1 h2
  convert h12 using 1

lemma binaryTrueJDeriv_eq_stdRatio (b μ₁ μ₂ θ : ℝ) :
    binaryTrueJDeriv b μ₁ μ₂ θ =
      (binaryLogisticStd (b - θ)) ^ 2 * (μ₁ * (binaryStdRatio b θ) ^ 2 - μ₂) := by
  have hσ1 : (binaryLogisticStd θ) ^ 2 = logistic θ * (1 - logistic θ) := by
    unfold binaryLogisticStd
    exact Real.sq_sqrt (mul_nonneg (le_of_lt (logistic_pos θ))
      (by linarith [logistic_lt_one θ]))
  have hσ2 : (binaryLogisticStd (b - θ)) ^ 2 = logistic (b - θ) * (1 - logistic (b - θ)) := by
    unfold binaryLogisticStd
    exact Real.sq_sqrt (mul_nonneg (le_of_lt (logistic_pos (b - θ)))
      (by linarith [logistic_lt_one (b - θ)]))
  have hσ2_pos : 0 < binaryLogisticStd (b - θ) := by
    rw [binaryLogisticStd_eq_inv_two_cosh]
    exact div_pos zero_lt_one (mul_pos (by norm_num) (cosh_pos_all _))
  rw [← binaryLogisticStd_ratio_eq b θ]
  unfold binaryTrueJDeriv
  rw [← hσ1, ← hσ2]
  field_simp [ne_of_gt hσ2_pos]

lemma binaryPopGRPODeriv_eq_stdRatio (b μ₁ μ₂ θ : ℝ) :
    binaryPopGRPODeriv b μ₁ μ₂ θ =
      binaryLogisticStd (b - θ) * (μ₁ * binaryStdRatio b θ - μ₂) := by
  have hσ2_pos : 0 < binaryLogisticStd (b - θ) := by
    rw [binaryLogisticStd_eq_inv_two_cosh]
    exact div_pos zero_lt_one (mul_pos (by norm_num) (cosh_pos_all _))
  rw [← binaryLogisticStd_ratio_eq b θ]
  unfold binaryPopGRPODeriv
  field_simp [ne_of_gt hσ2_pos]

/-- Helper pure-algebra identity for `J(θ*_J) - μ₁ > 0` in Theorem 21.2(b). -/
private lemma collapse_band_J_gap_algebra {μ₁ r eb emb : ℝ}
    (hprod : eb * emb = 1) (hr : emb < r) (hb : emb < eb) (hr_pos : 0 < r) (heb_pos : 0 < eb) :
    let et := (eb - r) / (r - emb)
    μ₁ * (et / (et + 1)) + (μ₁ * r ^ 2) * (eb ^ 2 / (et + eb ^ 2)) - μ₁ =
      μ₁ * eb * (r - emb) ^ 2 / (eb - emb) := by
  intro et
  have hne_r : r - emb ≠ 0 := ne_of_gt (by linarith)
  have hne_b : eb - emb ≠ 0 := ne_of_gt (by linarith)
  have hne_r0 : r ≠ 0 := ne_of_gt hr_pos
  have hne_eb0 : eb ≠ 0 := ne_of_gt heb_pos
  have hden1 : et + 1 = (eb - emb) / (r - emb) := by
    dsimp [et]; rw [div_add_one hne_r]; ring
  have hden2 : et + eb ^ 2 = r * eb * (eb - emb) / (r - emb) := by
    dsimp [et]
    rw [div_add' _ _ _ hne_r]
    congr 1
    calc
      eb - r + eb ^ 2 * (r - emb) = eb * (1 - eb * emb) + r * eb ^ 2 - r := by ring
      _ = r * eb ^ 2 - r * (eb * emb) := by rw [hprod]; ring
      _ = r * eb * (eb - emb) := by ring
  have hterm1 : et / (et + 1) = (eb - r) / (eb - emb) := by
    rw [hden1]; dsimp [et]; field_simp [hne_r, hne_b]
  have hterm2 : eb ^ 2 / (et + eb ^ 2) = eb * (r - emb) / (r * (eb - emb)) := by
    rw [hden2]; field_simp [hne_r, hne_b, hne_r0, hne_eb0]
  rw [hterm1, hterm2]
  have hterm2' : (μ₁ * r ^ 2) * (eb * (r - emb) / (r * (eb - emb))) =
      μ₁ * r * eb * (r - emb) / (eb - emb) := by
    field_simp [hne_b, hne_r0]
  rw [hterm2', eq_div_iff hne_b]
  have h1 : (μ₁ * ((eb - r) / (eb - emb)) + μ₁ * r * eb * (r - emb) / (eb - emb) - μ₁) * (eb - emb) =
      μ₁ * (eb - r) + μ₁ * r * eb * (r - emb) - μ₁ * (eb - emb) := by
    field_simp [hne_b]
  rw [h1]
  calc
    μ₁ * (eb - r) + μ₁ * r * eb * (r - emb) - μ₁ * (eb - emb)
        = μ₁ * (r ^ 2 * eb - r * (eb * emb) - r + emb) := by ring
    _ = μ₁ * (r ^ 2 * eb - 2 * r * (eb * emb) + (eb * emb) * emb) := by rw [hprod]; ring
    _ = μ₁ * eb * (r - emb) ^ 2 := by ring

/-- **Theorem 21.2(b) (`K = 2, d = 1` Binary Logistic Exponential Collapse Band)**.
Suppose `b > 0`, `μ₁ > 0, μ₂ > 0`, `G ≥ 2`, and `μ₂ / μ₁ ∈ (e^{-b}, e^{-b/2}]`. Then:
1. The true derivative `J'(θ)` has a **unique** interior zero `θ*_J ∈ ℝ`, `θ*_J` is the strict
   global maximizer of `J` on `ℝ`, and `J(θ*_J) > μ₁` (with `p_1(θ*_J) > 0` and `p_2(θ*_J) > 0`);
2. The population-std GRPO surrogate derivative satisfies `J̃'(θ) > 0` for **every** `θ ∈ ℝ`;
3. For all `θ > θ*_J`, `Q(θ) < 0` (`Q(θ) ≤ 0` on `[θ*_J, ∞)` with `Q(θ) = 0 ↔ θ = θ*_J`),
   `J` is strictly decreasing on `[θ*_J, ∞)`, and along any differentiable GRPO ODE trajectory
   `θ(t)` starting at `θ(0) ≥ θ*_J` with `θ'(t) = κ_G J̃'(θ(t))`, `Q(θ(t)) < 0` for all `t > 0`! -/
theorem thm21_2b_K2_exponential_collapse_band {G : ℕ} (hG : 2 ≤ G)
    {b μ₁ μ₂ : ℝ} (hb : 0 < b) (hμ₁ : 0 < μ₁) (hμ₂ : 0 < μ₂)
    (hBandLo : Real.exp (-b) < μ₂ / μ₁) (hBandHi : μ₂ / μ₁ ≤ Real.exp (-b / 2)) :
    (∃! θStar : ℝ, binaryTrueJDeriv b μ₁ μ₂ θStar = 0) ∧
    (∃ θStar : ℝ,
      binaryTrueJDeriv b μ₁ μ₂ θStar = 0 ∧
      μ₁ < binaryTrueJ b μ₁ μ₂ θStar ∧
      (∀ θ : ℝ, θ ≠ θStar → binaryTrueJ b μ₁ μ₂ θ < binaryTrueJ b μ₁ μ₂ θStar) ∧
      (∀ θ : ℝ, 0 < binaryPopGRPODeriv b μ₁ μ₂ θ) ∧
      (∀ θ : ℝ, θStar < θ → binaryPopQ G b μ₁ μ₂ θ < 0) ∧
      (∀ θ : ℝ, θStar ≤ θ → binaryPopQ G b μ₁ μ₂ θ ≤ 0) ∧
      StrictAntiOn (binaryTrueJ b μ₁ μ₂) (Set.Ici θStar) ∧
      (∀ traj : ℝ → ℝ,
        traj 0 ≥ θStar →
        (∀ t : ℝ, HasDerivAt traj (kappaG G * binaryPopGRPODeriv b μ₁ μ₂ (traj t)) t) →
        ∀ t : ℝ, 0 < t → binaryPopQ G b μ₁ μ₂ (traj t) < 0)) := by
  obtain ⟨hAnti, hRange⟩ := thm21_2b_stdRatio_strictAnti_and_range hb
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hσ2_pos : ∀ θ : ℝ, 0 < binaryLogisticStd (b - θ) := by
    intro θ
    rw [binaryLogisticStd_eq_inv_two_cosh]
    exact div_pos zero_lt_one (mul_pos (by norm_num) (cosh_pos_all _))
  let r : ℝ := Real.sqrt (μ₂ / μ₁)
  have hr_pos : 0 < r := Real.sqrt_pos.mpr (div_pos hμ₂ hμ₁)
  have hr_sq : r ^ 2 = μ₂ / μ₁ := Real.sq_sqrt (le_of_lt (div_pos hμ₂ hμ₁))
  have hr_lo : Real.exp (-b / 2) < r := by
    have he_sq : (Real.exp (-b / 2)) ^ 2 = Real.exp (-b) := by
      rw [sq, ← Real.exp_add]; congr 1; ring
    rw [← Real.sqrt_sq (le_of_lt (Real.exp_pos (-b / 2))), he_sq]
    exact Real.sqrt_lt_sqrt (le_of_lt (Real.exp_pos (-b))) hBandLo
  have hr_hi : r < Real.exp (b / 2) := by
    have h1 : r ≤ Real.sqrt (Real.exp (-b / 2)) := Real.sqrt_le_sqrt hBandHi
    have h2 : Real.sqrt (Real.exp (-b / 2)) < Real.exp (b / 2) := by
      rw [Real.sqrt_lt' (Real.exp_pos (b / 2))]
      have hexp_sq : (Real.exp (b / 2)) ^ 2 = Real.exp b := by
        rw [sq, ← Real.exp_add]; congr 1; ring
      rw [hexp_sq]
      exact Real.exp_lt_exp.mpr (by linarith)
    exact lt_of_le_of_lt h1 h2
  have hr_mem : r ∈ Set.range (binaryStdRatio b) := by
    rw [hRange]; exact ⟨hr_lo, hr_hi⟩
  obtain ⟨θStar, hγStar⟩ := hr_mem
  have hγ_pos : ∀ θ : ℝ, 0 < binaryStdRatio b θ := by
    intro θ
    have hm : binaryStdRatio b θ ∈ Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
      rw [← hRange]; exact ⟨θ, rfl⟩
    exact lt_trans (Real.exp_pos (-b / 2)) hm.1
  have hzero_iff : ∀ θ : ℝ, binaryTrueJDeriv b μ₁ μ₂ θ = 0 ↔ θ = θStar := by
    intro θ
    rw [binaryTrueJDeriv_eq_stdRatio]
    have hs2_ne : (binaryLogisticStd (b - θ)) ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt (hσ2_pos θ))
    rw [mul_eq_zero, or_iff_right hs2_ne]
    constructor
    · intro h
      have hsq_eq : (binaryStdRatio b θ) ^ 2 = r ^ 2 := by
        rw [hr_sq]
        have hμ1_ne : μ₁ ≠ 0 := ne_of_gt hμ₁
        field_simp [hμ1_ne]
        linarith
      have hγ_eq : binaryStdRatio b θ = r := by
        nlinarith [hγ_pos θ, hr_pos]
      exact hAnti.injective (hγ_eq.trans hγStar.symm)
    · rintro rfl
      rw [hγStar, hr_sq]
      field_simp [ne_of_gt hμ₁]
      ring
  refine ⟨⟨θStar, (hzero_iff θStar).mpr rfl, fun θ h => (hzero_iff θ).mp h⟩, θStar,
    (hzero_iff θStar).mpr rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · set eb := Real.exp (b / 2)
    set emb := Real.exp (-b / 2)
    have heb_lt : emb < eb := lt_trans hr_lo hr_hi
    have hexp_Star : Real.exp θStar = (eb - r) / (r - emb) := by
      have h := hγStar
      rw [binaryStdRatio_eq_exp_form b θStar] at h
      change emb + (eb - emb) / (Real.exp θStar + 1) = r at h
      set et := Real.exp θStar
      have hd1 : et + 1 ≠ 0 := ne_of_gt (by linarith [Real.exp_pos θStar])
      have hd2 : r - emb ≠ 0 := ne_of_gt (by linarith)
      have hsub : (eb - emb) / (et + 1) = r - emb := by linarith
      have hmul : eb - emb = (r - emb) * (et + 1) := (div_eq_iff hd1).mp hsub
      rw [eq_div_iff hd2]
      linarith
    have hμ₂_eq : μ₂ = μ₁ * r ^ 2 := by
      rw [hr_sq]; field_simp [ne_of_gt hμ₁]
    have hlog1 : logistic θStar = Real.exp θStar / (Real.exp θStar + 1) := by
      unfold logistic
      have he : Real.exp θStar * Real.exp (-θStar) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hd1 : 1 + Real.exp (-θStar) ≠ 0 := ne_of_gt (by linarith [Real.exp_pos (-θStar)])
      have hd2 : Real.exp θStar + 1 ≠ 0 := ne_of_gt (by linarith [Real.exp_pos θStar])
      rw [div_eq_div_iff hd1 hd2]
      linarith
    have hlog2 : logistic (b - θStar) = Real.exp b / (Real.exp θStar + Real.exp b) := by
      unfold logistic
      have heb : Real.exp b * Real.exp (-(b - θStar)) = Real.exp θStar := by
        rw [← Real.exp_add]; congr 1; ring
      have hd1 : 1 + Real.exp (-(b - θStar)) ≠ 0 :=
        ne_of_gt (by linarith [Real.exp_pos (-(b - θStar))])
      have hd2 : Real.exp θStar + Real.exp b ≠ 0 :=
        ne_of_gt (by linarith [Real.exp_pos θStar, Real.exp_pos b])
      rw [div_eq_div_iff hd1 hd2]
      linarith
    have heb_half : Real.exp b = eb ^ 2 := by
      dsimp [eb]; rw [sq, ← Real.exp_add]; congr 1; ring
    have heb_prod : eb * emb = 1 := by
      dsimp [eb, emb]; rw [← Real.exp_add]; ring_nf; exact Real.exp_zero
    unfold binaryTrueJ
    rw [hlog1, hlog2, hμ₂_eq, hexp_Star, heb_half]
    have hgap := collapse_band_J_gap_algebra (μ₁ := μ₁) heb_prod hr_lo heb_lt hr_pos
      (Real.exp_pos (b / 2))
    have hgap_pos : 0 < μ₁ * eb * (r - emb) ^ 2 / (eb - emb) := by
      have hd_r : 0 < r - emb := by linarith
      have hd_b : 0 < eb - emb := by linarith
      have hsq_pos : 0 < (r - emb) ^ 2 := sq_pos_of_pos hd_r
      have heb_pos : 0 < eb := Real.exp_pos (b / 2)
      positivity
    linarith
  · have hJ'_pos : ∀ θ < θStar, 0 < binaryTrueJDeriv b μ₁ μ₂ θ := by
      intro θ hlt
      rw [binaryTrueJDeriv_eq_stdRatio]
      refine mul_pos (sq_pos_of_pos (hσ2_pos θ)) ?_
      have hγ_gt : r < binaryStdRatio b θ := by rw [← hγStar]; exact hAnti hlt
      have hsq_gt : r ^ 2 < (binaryStdRatio b θ) ^ 2 := by nlinarith [hr_pos, hγ_pos θ]
      rw [hr_sq] at hsq_gt
      have := (div_lt_iff₀ hμ₁).mp hsq_gt
      linarith
    have hJ'_neg : ∀ θ > θStar, binaryTrueJDeriv b μ₁ μ₂ θ < 0 := by
      intro θ hgt
      rw [binaryTrueJDeriv_eq_stdRatio]
      refine mul_neg_of_pos_of_neg (sq_pos_of_pos (hσ2_pos θ)) ?_
      have hγ_lt : binaryStdRatio b θ < r := by rw [← hγStar]; exact hAnti hgt
      have hsq_lt : (binaryStdRatio b θ) ^ 2 < r ^ 2 := by nlinarith [hr_pos, hγ_pos θ]
      rw [hr_sq] at hsq_lt
      have := (lt_div_iff₀ hμ₁).mp hsq_lt
      linarith
    have hDiffJ : Differentiable ℝ (binaryTrueJ b μ₁ μ₂) :=
      fun x => (hasDerivAt_binaryTrueJ b μ₁ μ₂ x).differentiableAt
    have hderivJ : ∀ x, deriv (binaryTrueJ b μ₁ μ₂) x = binaryTrueJDeriv b μ₁ μ₂ x :=
      fun x => (hasDerivAt_binaryTrueJ b μ₁ μ₂ x).deriv
    have hMonoLeft : StrictMonoOn (binaryTrueJ b μ₁ μ₂) (Set.Iic θStar) := by
      refine strictMonoOn_of_deriv_pos (convex_Iic θStar) hDiffJ.continuous.continuousOn ?_
      intro x hx
      rw [interior_Iic] at hx
      rw [hderivJ]
      exact hJ'_pos x hx
    have hAntiRight : StrictAntiOn (binaryTrueJ b μ₁ μ₂) (Set.Ici θStar) := by
      refine strictAntiOn_of_deriv_neg (convex_Ici θStar) hDiffJ.continuous.continuousOn ?_
      intro x hx
      rw [interior_Ici] at hx
      rw [hderivJ]
      exact hJ'_neg x hx
    intro θ hne
    rcases lt_trichotomy θ θStar with hlt | rfl | hgt
    · exact hMonoLeft (Set.mem_Iic.mpr (le_of_lt hlt)) (Set.mem_Iic.mpr (le_refl θStar)) hlt
    · exact False.elim (hne rfl)
    · exact hAntiRight (Set.mem_Ici.mpr (le_refl θStar)) (Set.mem_Ici.mpr (le_of_lt hgt)) hgt
  · intro θ
    rw [binaryPopGRPODeriv_eq_stdRatio]
    refine mul_pos (hσ2_pos θ) ?_
    have hm : binaryStdRatio b θ ∈ Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
      rw [← hRange]; exact ⟨θ, rfl⟩
    have hgt : μ₂ / μ₁ < binaryStdRatio b θ := lt_of_le_of_lt hBandHi hm.1
    have := (div_lt_iff₀ hμ₁).mp hgt
    linarith
  · intro θ hgt
    unfold binaryPopQ
    have hJ'_neg : binaryTrueJDeriv b μ₁ μ₂ θ < 0 := by
      rw [binaryTrueJDeriv_eq_stdRatio]
      refine mul_neg_of_pos_of_neg (sq_pos_of_pos (hσ2_pos θ)) ?_
      have hγ_lt : binaryStdRatio b θ < r := by rw [← hγStar]; exact hAnti hgt
      have hsq_lt : (binaryStdRatio b θ) ^ 2 < r ^ 2 := by nlinarith [hr_pos, hγ_pos θ]
      rw [hr_sq] at hsq_lt
      have := (lt_div_iff₀ hμ₁).mp hsq_lt
      linarith
    have htilde_pos : 0 < binaryPopGRPODeriv b μ₁ μ₂ θ := by
      rw [binaryPopGRPODeriv_eq_stdRatio]
      refine mul_pos (hσ2_pos θ) ?_
      have hm : binaryStdRatio b θ ∈ Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
        rw [← hRange]; exact ⟨θ, rfl⟩
      have := (div_lt_iff₀ hμ₁).mp (lt_of_le_of_lt hBandHi hm.1)
      linarith
    exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hκ_pos hJ'_neg) htilde_pos
  · intro θ hge
    rcases eq_or_lt_of_le hge with rfl | hgt
    · unfold binaryPopQ
      rw [(hzero_iff θStar).mpr rfl]
      simp
    · unfold binaryPopQ
      have hJ'_neg : binaryTrueJDeriv b μ₁ μ₂ θ < 0 := by
        rw [binaryTrueJDeriv_eq_stdRatio]
        refine mul_neg_of_pos_of_neg (sq_pos_of_pos (hσ2_pos θ)) ?_
        have hγ_lt : binaryStdRatio b θ < r := by rw [← hγStar]; exact hAnti hgt
        have hsq_lt : (binaryStdRatio b θ) ^ 2 < r ^ 2 := by nlinarith [hr_pos, hγ_pos θ]
        rw [hr_sq] at hsq_lt
        have := (lt_div_iff₀ hμ₁).mp hsq_lt
        linarith
      have htilde_pos : 0 < binaryPopGRPODeriv b μ₁ μ₂ θ := by
        rw [binaryPopGRPODeriv_eq_stdRatio]
        refine mul_pos (hσ2_pos θ) ?_
        have hm : binaryStdRatio b θ ∈ Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
          rw [← hRange]; exact ⟨θ, rfl⟩
        have := (div_lt_iff₀ hμ₁).mp (lt_of_le_of_lt hBandHi hm.1)
        linarith
      exact le_of_lt (mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hκ_pos hJ'_neg) htilde_pos)
  · have hDiffJ : Differentiable ℝ (binaryTrueJ b μ₁ μ₂) :=
      fun x => (hasDerivAt_binaryTrueJ b μ₁ μ₂ x).differentiableAt
    refine strictAntiOn_of_deriv_neg (convex_Ici θStar) hDiffJ.continuous.continuousOn ?_
    intro x hx
    rw [interior_Ici] at hx
    rw [(hasDerivAt_binaryTrueJ b μ₁ μ₂ x).deriv, binaryTrueJDeriv_eq_stdRatio]
    refine mul_neg_of_pos_of_neg (sq_pos_of_pos (hσ2_pos x)) ?_
    have hγ_lt : binaryStdRatio b x < r := by rw [← hγStar]; exact hAnti hx
    have hsq_lt : (binaryStdRatio b x) ^ 2 < r ^ 2 := by nlinarith [hr_pos, hγ_pos x]
    rw [hr_sq] at hsq_lt
    have := (lt_div_iff₀ hμ₁).mp hsq_lt
    linarith
  · intro traj h0 hderiv t ht
    have htilde_all : ∀ θ : ℝ, 0 < binaryPopGRPODeriv b μ₁ μ₂ θ := by
      intro θ
      rw [binaryPopGRPODeriv_eq_stdRatio]
      refine mul_pos (hσ2_pos θ) ?_
      have hm : binaryStdRatio b θ ∈ Set.Ioo (Real.exp (-b / 2)) (Real.exp (b / 2)) := by
        rw [← hRange]; exact ⟨θ, rfl⟩
      have := (div_lt_iff₀ hμ₁).mp (lt_of_le_of_lt hBandHi hm.1)
      linarith
    have htraj_mono : StrictMono traj := by
      refine strictMono_of_deriv_pos ?_
      intro s
      rw [(hderiv s).deriv]
      exact mul_pos hκ_pos (htilde_all (traj s))
    have hgt : θStar < traj t := lt_of_le_of_lt h0 (htraj_mono ht)
    unfold binaryPopQ
    have hJ'_neg : binaryTrueJDeriv b μ₁ μ₂ (traj t) < 0 := by
      rw [binaryTrueJDeriv_eq_stdRatio]
      refine mul_neg_of_pos_of_neg (sq_pos_of_pos (hσ2_pos (traj t))) ?_
      have hγ_lt : binaryStdRatio b (traj t) < r := by rw [← hγStar]; exact hAnti hgt
      have hsq_lt : (binaryStdRatio b (traj t)) ^ 2 < r ^ 2 := by
        nlinarith [hr_pos, hγ_pos (traj t)]
      rw [hr_sq] at hsq_lt
      have := (lt_div_iff₀ hμ₁).mp hsq_lt
      linarith
    exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hκ_pos hJ'_neg) (htilde_all (traj t))

end GRPO.SampleBias

end
