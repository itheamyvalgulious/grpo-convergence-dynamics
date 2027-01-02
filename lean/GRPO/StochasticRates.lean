module

public import GRPO.Prelude
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.Exp
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.MeasureTheory.Function.L1Space.Integrable
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.Set
public import Mathlib.MeasureTheory.Measure.Continuity
public import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

/-!
# Pillar III: Finite-`G` Sample-Std Stochastic Dynamics & Infinite-Context Positive Convergence Rates

Complete zero-`sorry` Lean 4 (`v4.35.0` + Mathlib4) formalization of Pillar III of
`grpo-convergence-dynamics` (`goal/proof/w2.md`, `goal/proof/w3.md`,
`goal/proof/w4-c2-extensions.md`, `proof/27-fa-finite-g-stochastic.md`, and
`proof/30-positive-stochastic-rates-infinite-context.md`):

1. **Infinite-Context Minibatch Jensen–Bernoulli Identical-Group Freeze Bound & Universal
   `α > 1` Impossibility** (`goal/w4` Theorem W4.1, `proof/30` Lemma 30.1 & Theorem 30.2).
2. **Sample-Std Boundary Order Degeneracy (`3/2 → 2`), Beyond-`(H)` `K`-Independent Basin,
   Contextual Softmax Log-Increment / Hessian Operator Bounds & `(P)` vs `(S)` Noise-Floor
   Reversal** (`goal/w4` Theorem W4.2, `proof/27` Theorems 27.1–27.3,
   `proof/30` Lemma 30.3 & Theorem 30.4).
3. **Core Positive Master Theorem I: Sample-Std Fixed-Step Zero Noise Floor Supermartingale
   Recursion & Non-Asymptotic Two-Sided `Θ(1 / (η √(G - 1) n))` Stochastic Expectation Sandwich**
   (`proof/30` Lemmas 30.5–30.6 & Theorem 30.7).
4. **Core Positive Master Theorem II: Decaying Step-Size `(P)` `β★ = 1/2` Rate Unification,
   Infinite Continuous-Context Tsybakov Margin Tail `O(n^{-ν/(ν+2)})` Power-Law Spectrum &
   Global `σ_min`-Free `O(1/G)` Bias / Non-Asymptotic Sample-Std SGD Stationary Convergence**
   (`proof/30` Theorems 30.8–30.11).
-/

@[expose] public section

namespace GRPO.StochasticRates

open scoped BigOperators
open MeasureTheory Filter

/-!
## Part 1: Infinite-Context Jensen–Bernoulli Freeze Lower Bound & `α > 1` Self-Similar Impossibility
(`goal/w4` Theorem W4.1, `proof/30` Lemma 30.1 & Theorem 30.2)
-/

/-- Bernoulli inequality on `[0, 1]`: `(1 - x)^n ≥ 1 - n x` for `x ∈ [0, 1]` and `n ∈ ℕ`. -/
lemma bernoulli_one_sub_pow {x : ℝ} (_hx0 : 0 ≤ x) (hx1 : x ≤ 1) (n : ℕ) :
    1 - (n : ℝ) * x ≤ (1 - x) ^ n := by
  induction n with
  | zero => simp
  | succ k ih =>
    have h1x : 0 ≤ 1 - x := by linarith
    calc
      1 - ((k + 1 : ℕ) : ℝ) * x
          = (1 - (k : ℝ) * x) * (1 - x) - (k : ℝ) * x ^ 2 := by push_cast; ring
      _ ≤ (1 - (k : ℝ) * x) * (1 - x) := by
          have hk : (0 : ℝ) ≤ (k : ℝ) * x ^ 2 := by positivity
          linarith
      _ ≤ (1 - x) ^ k * (1 - x) := mul_le_mul_of_nonneg_right ih h1x
      _ = (1 - x) ^ (k + 1) := by rw [pow_succ]

/-- Tangent-line convexity inequality for `u ↦ u^G` on `[0, ∞)` (`G ≥ 1`):
`u^G ≥ m^G + G m^{G-1} (u - m)`. -/
lemma pow_tangent_nonneg {u m : ℝ} (hu : 0 ≤ u) (hm : 0 ≤ m) {G : ℕ} (hG : 1 ≤ G) :
    m ^ G + (G : ℝ) * m ^ (G - 1) * (u - m) ≤ u ^ G := by
  rcases eq_or_lt_of_le hm with rfl | hm_pos
  · have hG0 : G ≠ 0 := Nat.one_le_iff_ne_zero.mp hG
    rw [zero_pow hG0, zero_add]
    rcases Nat.eq_or_lt_of_le hG with hG1 | hG2
    · subst hG1
      simp only [Nat.sub_self, pow_zero, Nat.cast_one, one_mul, sub_zero, pow_one, le_refl]
    · have hG1_ne : G - 1 ≠ 0 := Nat.sub_ne_zero_of_lt hG2
      rw [zero_pow hG1_ne, mul_zero, zero_mul]
      exact pow_nonneg hu G
  · have h_ind : ∀ k : ℕ, 1 ≤ k → m ^ k + (k : ℝ) * m ^ (k - 1) * (u - m) ≤ u ^ k := by
      intro k hk
      induction k with
      | zero => omega
      | succ j ih =>
        rcases j with _ | j
        · simp only [Nat.zero_add, Nat.sub_self, pow_zero, Nat.cast_one, one_mul, pow_one]
          linarith
        · have hj1 : 1 ≤ j + 1 := Nat.succ_le_succ (Nat.zero_le j)
          have ih' := ih hj1
          simp only [Nat.add_sub_cancel] at ih' ⊢
          have h_step :
              m ^ (j + 1 + 1) + ((j + 1 + 1 : ℕ) : ℝ) * m ^ (j + 1) * (u - m)
                = u * (m ^ (j + 1) + ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m))
                  - ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m) ^ 2 := by
            push_cast
            rw [pow_succ m (j + 1), pow_succ m j]
            ring
          rw [h_step]
          have h_sq : 0 ≤ ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m) ^ 2 := by positivity
          have h_mul :
              u * (m ^ (j + 1) + ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m))
                ≤ u * u ^ (j + 1) := mul_le_mul_of_nonneg_left ih' hu
          calc
            u * (m ^ (j + 1) + ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m))
                - ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m) ^ 2
                ≤ u * (m ^ (j + 1) + ((j + 1 : ℕ) : ℝ) * m ^ j * (u - m)) := by linarith
            _ ≤ u * u ^ (j + 1) := h_mul
            _ = u ^ (j + 1 + 1) := by rw [← pow_succ' u (j + 1)]
    exact h_ind G hG

/-- Bounded `[0, 1]` measurable function is integrable under any finite measure. -/
lemma integrable_of_unit_interval {Q : Type*} [MeasurableSpace Q] {μ : Measure Q}
    [IsFiniteMeasure μ] {f : Q → ℝ} (hf : AEMeasurable f μ)
    (hf0 : ∀ q, 0 ≤ f q) (hf1 : ∀ q, f q ≤ 1) :
    Integrable f μ :=
  Integrable.of_mem_Icc 0 1 hf (Eventually.of_forall (fun q => ⟨hf0 q, hf1 q⟩))

/-- Jensen inequality for `(1 - ε(q))^G` on an arbitrary probability space `(Q, μ)`:
`(1 - ∫ q, ε q ∂μ)^G ≤ ∫ q, (1 - ε q)^G ∂μ`. -/
theorem jensen_one_sub_pow_integral {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [IsProbabilityMeasure μ] {ε : Q → ℝ} (hε : Measurable ε)
    (hε0 : ∀ q, 0 ≤ ε q) (hε1 : ∀ q, ε q ≤ 1) {G : ℕ} (hG : 1 ≤ G) :
    (1 - ∫ q, ε q ∂μ) ^ G ≤ ∫ q, (1 - ε q) ^ G ∂μ := by
  have hint_ε : Integrable ε μ := integrable_of_unit_interval hε.aemeasurable hε0 hε1
  have hu0 : ∀ q, 0 ≤ 1 - ε q := fun q => by linarith [hε1 q]
  have hu1 : ∀ q, 1 - ε q ≤ 1 := fun q => by linarith [hε0 q]
  have hint_u : Integrable (fun q => 1 - ε q) μ :=
    (integrable_const (1 : ℝ)).sub hint_ε
  have hint_uG : Integrable (fun q => (1 - ε q) ^ G) μ := by
    refine integrable_of_unit_interval ((measurable_const.sub hε).pow_const G).aemeasurable
      (fun q => pow_nonneg (hu0 q) G) (fun q => ?_)
    exact pow_le_one₀ (hu0 q) (hu1 q)
  set m : ℝ := 1 - ∫ q, ε q ∂μ
  have hm_eq : ∫ q, (1 - ε q) ∂μ = m := by
    rw [integral_sub (integrable_const (1 : ℝ)) hint_ε, integral_const, probReal_univ, one_smul]
  have hm0 : 0 ≤ m := by
    rw [← hm_eq]
    exact integral_nonneg hu0
  have h_pt : ∀ q, m ^ G + (G : ℝ) * m ^ (G - 1) * ((1 - ε q) - m) ≤ (1 - ε q) ^ G :=
    fun q => pow_tangent_nonneg (hu0 q) hm0 hG
  have hint_um : Integrable (fun q => (1 - ε q) - m) μ := hint_u.sub (integrable_const m)
  have hint_lin : Integrable (fun q => (G : ℝ) * m ^ (G - 1) * ((1 - ε q) - m)) μ :=
    hint_um.const_mul ((G : ℝ) * m ^ (G - 1))
  have hint_lhs : Integrable (fun q => m ^ G + (G : ℝ) * m ^ (G - 1) * ((1 - ε q) - m)) μ :=
    (integrable_const (m ^ G)).add hint_lin
  have h_int_le := integral_mono hint_lhs hint_uG h_pt
  have h_eval :
      ∫ q, (m ^ G + (G : ℝ) * m ^ (G - 1) * ((1 - ε q) - m)) ∂μ = m ^ G := by
    rw [integral_add (f := fun _ => m ^ G)
      (g := fun q => (G : ℝ) * m ^ (G - 1) * ((1 - ε q) - m))
      (integrable_const (m ^ G)) hint_lin]
    rw [integral_const_mul,
      integral_sub (f := fun q => 1 - ε q) (g := fun _ => m) hint_u (integrable_const m)]
    rw [integral_const, integral_const, probReal_univ, one_smul, one_smul, hm_eq, sub_self,
      mul_zero, add_zero]
  rwa [h_eval] at h_int_le

/-- **Lemma 30.1 (Infinite-Context Minibatch Jensen–Bernoulli Identical-Group Freeze Lower Bound)**:
On an arbitrary probability space `(Q, μ)` (including uncountable or heavy-tailed context spaces
with `|Q| = ∞`), for any measurable residual `ε : Q → ℝ` taking values in `[0, 1]` and any
minibatch size `B ≥ 1` and group size `G ≥ 1`:
`(∫ q, (1 - ε q)^G ∂μ)^B ≥ (1 - ∫ q, ε q ∂μ)^{B G} ≥ 1 - (B * G : ℝ) * ∫ q, ε q ∂μ`. -/
theorem jensen_bernoulli_freeze_lower_bound {Q : Type*} [MeasurableSpace Q] (μ : Measure Q)
    [IsProbabilityMeasure μ] {ε : Q → ℝ} (hε : Measurable ε)
    (hε0 : ∀ q, 0 ≤ ε q) (hε1 : ∀ q, ε q ≤ 1)
    {B G : ℕ} (_hB : 1 ≤ B) (hG : 1 ≤ G) :
    (1 - ∫ q, ε q ∂μ) ^ (B * G) ≤ (∫ q, (1 - ε q) ^ G ∂μ) ^ B ∧
      1 - ((B * G : ℕ) : ℝ) * (∫ q, ε q ∂μ) ≤ (1 - ∫ q, ε q ∂μ) ^ (B * G) ∧
      1 - (B : ℝ) * (G : ℝ) * (∫ q, ε q ∂μ) ≤ (∫ q, (1 - ε q) ^ G ∂μ) ^ B := by
  have hint_ε : Integrable ε μ := integrable_of_unit_interval hε.aemeasurable hε0 hε1
  have hbar0 : 0 ≤ ∫ q, ε q ∂μ := integral_nonneg hε0
  have hbar1 : ∫ q, ε q ∂μ ≤ 1 := by
    calc
      ∫ q, ε q ∂μ ≤ ∫ _ : Q, (1 : ℝ) ∂μ := integral_mono hint_ε (integrable_const 1) hε1
      _ = 1 := by rw [integral_const, probReal_univ, one_smul]
  have hjensen : (1 - ∫ q, ε q ∂μ) ^ G ≤ ∫ q, (1 - ε q) ^ G ∂μ :=
    jensen_one_sub_pow_integral μ hε hε0 hε1 hG
  have hbase0 : 0 ≤ (1 - ∫ q, ε q ∂μ) ^ G := pow_nonneg (by linarith) G
  have hpart1 : (1 - ∫ q, ε q ∂μ) ^ (B * G) ≤ (∫ q, (1 - ε q) ^ G ∂μ) ^ B := by
    calc
      (1 - ∫ q, ε q ∂μ) ^ (B * G)
          = ((1 - ∫ q, ε q ∂μ) ^ G) ^ B := by rw [mul_comm B G, pow_mul]
      _ ≤ (∫ q, (1 - ε q) ^ G ∂μ) ^ B := pow_le_pow_left₀ hbase0 hjensen B
  have hpart2 : 1 - ((B * G : ℕ) : ℝ) * (∫ q, ε q ∂μ) ≤ (1 - ∫ q, ε q ∂μ) ^ (B * G) :=
    bernoulli_one_sub_pow hbar0 hbar1 (B * G)
  have hpart3 : 1 - (B : ℝ) * (G : ℝ) * (∫ q, ε q ∂μ) ≤ (∫ q, (1 - ε q) ^ G ∂μ) ^ B := by
    have hcast : ((B * G : ℕ) : ℝ) * (∫ q, ε q ∂μ) = (B : ℝ) * (G : ℝ) * (∫ q, ε q ∂μ) := by
      push_cast; ring
    linarith
  exact ⟨hpart1, hpart2, hpart3⟩

/-- Doubling-window `[n, 2n)` freeze escape union bound (`Theorem 30.2` Step 2):
if `ε̄_n ≤ M n^{-α}`, then `n B G ε̄_n ≤ B G M n^{1 - α}` (independent of `|Q|`). -/
lemma freeze_window_escape_bound {B G n : ℕ} (hn : 1 ≤ n) {M α ε_bar : ℝ}
    (hε_le : ε_bar ≤ M * (n : ℝ) ^ (-α)) :
    (n : ℝ) * ((B : ℝ) * (G : ℝ) * ε_bar) ≤ (B : ℝ) * (G : ℝ) * M * (n : ℝ) ^ (1 - α) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hBG_nonneg : (0 : ℝ) ≤ (n : ℝ) * ((B : ℝ) * (G : ℝ)) := by positivity
  calc
    (n : ℝ) * ((B : ℝ) * (G : ℝ) * ε_bar)
        = ((n : ℝ) * ((B : ℝ) * (G : ℝ))) * ε_bar := by ring
    _ ≤ ((n : ℝ) * ((B : ℝ) * (G : ℝ))) * (M * (n : ℝ) ^ (-α)) :=
        mul_le_mul_of_nonneg_left hε_le hBG_nonneg
    _ = (B : ℝ) * (G : ℝ) * M * ((n : ℝ) ^ (1 : ℝ) * (n : ℝ) ^ (-α)) := by
        rw [Real.rpow_one]
        ring
    _ = (B : ℝ) * (G : ℝ) * M * (n : ℝ) ^ (1 - α) := by
        rw [← Real.rpow_add hn_pos, sub_eq_add_neg]

/-- **Theorem W4.1 / Theorem 30.2 (Universal Self-Similar Distribution Impossibility)**:
On any probability space `(Ω, ℙ)`, there does not exist a real-valued random variable `Z : Ω → ℝ`
with `ℙ({ω | 0 < Z ω}) = 1` and a constant `c > 1` satisfying scale-invariant tail probability
`ℙ({ω | z < Z ω}) = ℙ({ω | z < c * Z ω})` for all `z > 0`. -/
theorem no_self_similar_pos_random_variable {Ω : Type*} [MeasurableSpace Ω]
    (ℙ : Measure Ω) [IsProbabilityMeasure ℙ] {Z : Ω → ℝ} (hZ : Measurable Z)
    {c : ℝ} (hc : 1 < c) (hpos : ℙ {ω | 0 < Z ω} = 1)
    (hscale : ∀ z : ℝ, 0 < z → ℙ {ω | z < Z ω} = ℙ {ω | z < c * Z ω}) :
    False := by
  have hc_pos : 0 < c := lt_trans zero_lt_one hc
  -- Step 1: Inductive iteration `ℙ{Z > z} = ℙ{Z > z / c^k}` for all `k ∈ ℕ` and `z > 0`.
  have h_iter : ∀ (z : ℝ), 0 < z → ∀ k : ℕ,
      ℙ {ω | z < Z ω} = ℙ {ω | z / c ^ k < Z ω} := by
    intro z hz k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [ih]
      have hzk_pos : 0 < z / c ^ k := div_pos hz (pow_pos hc_pos k)
      rw [hscale (z / c ^ k) hzk_pos]
      congr 1
      ext ω
      simp only [Set.mem_ofPred_eq, pow_succ]
      rw [← div_div, div_lt_iff₀ hc_pos, mul_comm]
  -- Step 2: Continuity from below along `⋃_k {Z > z / c^k} = {Z > 0}` implies `ℙ{Z > z} = 1`.
  have h_all_one : ∀ z : ℝ, 0 < z → ℙ {ω | z < Z ω} = 1 := by
    intro z hz
    let A : ℕ → Set Ω := fun k => {ω | z / c ^ k < Z ω}
    have hA_mono : Monotone A := by
      intro i j hij ω hω
      simp only [A, Set.mem_ofPred_eq] at hω ⊢
      have hpow : c ^ i ≤ c ^ j := pow_le_pow_right₀ (le_of_lt hc) hij
      have hdiv : z / c ^ j ≤ z / c ^ i :=
        div_le_div_of_nonneg_left (le_of_lt hz) (pow_pos hc_pos i) hpow
      exact lt_of_le_of_lt hdiv hω
    have hA_union : (⋃ k : ℕ, A k) = {ω | 0 < Z ω} := by
      ext ω
      simp only [Set.mem_iUnion, A, Set.mem_ofPred_eq]
      constructor
      · rintro ⟨k, hk⟩
        exact lt_trans (div_pos hz (pow_pos hc_pos k)) hk
      · intro hZω
        have hδ : 0 < c - 1 := sub_pos.mpr hc
        obtain ⟨k, hk⟩ := exists_nat_gt (z / ((c - 1) * Z ω))
        refine ⟨k, ?_⟩
        have h_bern : 1 + (k : ℝ) * (c - 1) ≤ c ^ k := by
          have h_ind : ∀ m : ℕ, 1 + (m : ℝ) * (c - 1) ≤ c ^ m := by
            intro m
            induction m with
            | zero => simp
            | succ m ihm =>
              calc
                1 + ((m + 1 : ℕ) : ℝ) * (c - 1)
                    ≤ (1 + (m : ℝ) * (c - 1)) * c := by
                      push_cast
                      nlinarith [sq_nonneg (c - 1), Nat.cast_nonneg (α := ℝ) m]
                _ ≤ c ^ m * c := mul_le_mul_of_nonneg_right ihm (le_of_lt hc_pos)
                _ = c ^ (m + 1) := by rw [pow_succ]
          exact h_ind k
        have h_ck_gt : z / Z ω < c ^ k := by
          have hk' : z / Z ω < (k : ℝ) * (c - 1) := by
            have hmul : (z / ((c - 1) * Z ω)) * (c - 1) < (k : ℝ) * (c - 1) :=
              mul_lt_mul_of_pos_right hk hδ
            have hsimp : (z / ((c - 1) * Z ω)) * (c - 1) = z / Z ω := by
              field_simp [ne_of_gt hδ, ne_of_gt hZω]
            rwa [hsimp] at hmul
          linarith
        rw [div_lt_iff₀ (pow_pos hc_pos k)]
        have hmul : z < c ^ k * Z ω := (div_lt_iff₀ hZω).mp h_ck_gt
        linarith
    have h_tendsto := tendsto_measure_iUnion_atTop (μ := ℙ) hA_mono
    rw [hA_union, hpos] at h_tendsto
    have h_const : (ℙ ∘ A) = fun _ : ℕ => ℙ {ω | z < Z ω} := by
      funext k
      exact (h_iter z hz k).symm
    rw [h_const] at h_tendsto
    exact tendsto_nhds_unique tendsto_const_nhds h_tendsto
  -- Step 3: Continuity from above along `⋂_k {Z > k + 1} = ∅` forces `1 = 0`.
  let B : ℕ → Set Ω := fun k => {ω | (k : ℝ) + 1 < Z ω}
  have hB_meas : ∀ k : ℕ, NullMeasurableSet (B k) ℙ := fun k =>
    (measurableSet_lt measurable_const hZ).nullMeasurableSet
  have hB_anti : Antitone B := by
    intro i j hij ω hω
    simp only [B, Set.mem_ofPred_eq] at hω ⊢
    have hij_r : (i : ℝ) ≤ (j : ℝ) := Nat.cast_le.mpr hij
    linarith
  have hB_fin : ∃ k : ℕ, ℙ (B k) ≠ ⊤ := ⟨0, measure_ne_top ℙ (B 0)⟩
  have hB_inter : (⋂ k : ℕ, B k) = ∅ := by
    ext ω
    simp only [Set.mem_iInter, B, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_forall]
    obtain ⟨k, hk⟩ := exists_nat_gt (Z ω)
    refine ⟨k, ?_⟩
    linarith
  have h_tendsto_inter := tendsto_measure_iInter_atTop (μ := ℙ) hB_meas hB_anti hB_fin
  rw [hB_inter, measure_empty] at h_tendsto_inter
  have hB_const : (ℙ ∘ B) = fun _ : ℕ => (1 : ENNReal) := by
    funext k
    exact h_all_one ((k : ℝ) + 1) (by positivity)
  rw [hB_const] at h_tendsto_inter
  have h10 : (1 : ENNReal) = 0 := tendsto_nhds_unique tendsto_const_nhds h_tendsto_inter
  exact one_ne_zero h10

/-- **Corollary to Theorem 30.2 / W4.1 (`α > 1` Scaling Law Impossibility)**:
For any exponent `α > 1` (in particular `α = 2`, the continuous-time `t^{-2}` law),
`c = 2^α > 1` admits no finite strictly positive random variable `Z` satisfying `Z =^d 2^α Z`
in tail distribution. -/
theorem no_alpha_gt_one_self_similar_limit {Ω : Type*} [MeasurableSpace Ω]
    (ℙ : Measure Ω) [IsProbabilityMeasure ℙ] {α : ℝ} (hα : 1 < α) :
    ¬ ∃ Z : Ω → ℝ, Measurable Z ∧ ℙ {ω | 0 < Z ω} = 1 ∧
      ∀ z : ℝ, 0 < z → ℙ {ω | z < Z ω} = ℙ {ω | z < (2 : ℝ) ^ α * Z ω} := by
  rintro ⟨Z, hZ, hpos, hscale⟩
  have hc : (1 : ℝ) < (2 : ℝ) ^ α := by
    calc
      (1 : ℝ) < (2 : ℝ) ^ (1 : ℝ) := by norm_num
      _ < (2 : ℝ) ^ α := Real.rpow_lt_rpow_of_exponent_lt (by norm_num) hα
  exact no_self_similar_pos_random_variable ℙ hZ hc hpos hscale


/-!
## Part 2: Sample-Std Boundary Degeneracy (`3/2 → 2`), Beyond-`(H)` `K`-Independent Basin,
Contextual Softmax Log / Hessian Bounds & `(P)` vs `(S)` Noise-Floor Reversal
(`goal/w4` Theorem W4.2, `proof/27` Theorems 27.1–27.3, `proof/30` Lemma 30.3 & Theorem 30.4)
-/

/-- **Theorem 27.1(a)–(b) (Sample-Std `k = 1` Reward Magnitude Cancellation)**:
On any single-non-target group realization (`k = 1`, empirical std `s = (√(G - 1) / G) |Δ|`),
the sample-std normalized advantage `(1 / (G s)) * ((G - 1) * (Δ / G))` simplifies identically
to `(√(G - 1) / G) * sgn(Δ)`, forgetting `|Δ|` completely and shifting boundary drift from
`O(√ε)` to `O(ε)` (ODE exponent `3/2 → 2`). -/
lemma sample_std_k1_magnitude_cancellation {G : ℕ} (hG : 2 ≤ G) {Δ : ℝ} (hΔ : Δ ≠ 0) :
    let s := (Real.sqrt ((G : ℝ) - 1) / (G : ℝ)) * |Δ|
    (1 / ((G : ℝ) * s)) * (((G : ℝ) - 1) * (Δ / (G : ℝ)))
      = (Real.sqrt ((G : ℝ) - 1) / (G : ℝ)) * (if 0 < Δ then 1 else -1) := by
  intro s
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hGm1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsqrt_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr hGm1_pos
  have hsq : Real.sqrt ((G : ℝ) - 1) * Real.sqrt ((G : ℝ) - 1) = (G : ℝ) - 1 :=
    Real.mul_self_sqrt (le_of_lt hGm1_pos)
  by_cases hpos : 0 < Δ
  · simp only [hpos, ↓reduceIte]
    have habs : |Δ| = Δ := abs_of_pos hpos
    dsimp only [s]
    rw [habs]
    field_simp [ne_of_gt hG_pos, ne_of_gt hsqrt_pos, hΔ]
    linarith [hsq]
  · simp only [hpos, ↓reduceIte]
    have hneg : Δ < 0 := lt_of_le_of_ne (le_of_not_gt hpos) hΔ
    have habs : |Δ| = -Δ := abs_of_neg hneg
    dsimp only [s]
    rw [habs]
    field_simp [ne_of_gt hG_pos, ne_of_gt hsqrt_pos, hΔ]
    nlinarith [hsq]

/-- Cauchy–Schwarz on `Fin m` (`m ≥ 1`): if `∑ c, y c = 1`, then `∑ c, (y c)^2 ≥ 1 / m`. -/
lemma simplex_sum_sq_ge {m : ℕ} (hm : 1 ≤ m) {y : Fin m → ℝ} (hy_sum : ∑ c, y c = 1) :
    1 / (m : ℝ) ≤ ∑ c, (y c) ^ 2 := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have h_nonneg : (0 : ℝ) ≤ ∑ c : Fin m, (y c - 1 / (m : ℝ)) ^ 2 :=
    Finset.sum_nonneg (fun c _ => sq_nonneg _)
  have h_expand :
      ∑ c : Fin m, (y c - 1 / (m : ℝ)) ^ 2
        = (∑ c : Fin m, (y c) ^ 2) - 1 / (m : ℝ) := by
    have h1 :
        ∑ c : Fin m, (y c - 1 / (m : ℝ)) ^ 2
          = (∑ c : Fin m, (y c) ^ 2) - (2 / (m : ℝ)) * (∑ c : Fin m, y c)
            + ∑ _c : Fin m, (1 / (m : ℝ)) ^ 2 := by
      calc
        ∑ c : Fin m, (y c - 1 / (m : ℝ)) ^ 2
            = ∑ c : Fin m, ((y c) ^ 2 - (2 / (m : ℝ)) * y c + (1 / (m : ℝ)) ^ 2) := by
                refine Finset.sum_congr rfl (fun c _ => ?_)
                ring
        _ = (∑ c : Fin m, (y c) ^ 2) - (2 / (m : ℝ)) * (∑ c : Fin m, y c)
            + ∑ _c : Fin m, (1 / (m : ℝ)) ^ 2 := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [h1, hy_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hm_ne]
    ring
  linarith

/-- Sample-std leading `k = 1` radial chart coefficient (`goal/w4` Theorem W4.2(1)):
`c_G(y) = √(G - 1) ∑_{c=1}^{K-1} (μ_0 - μ_c) y_c (1 + y_c)` where `m = K - 1`. -/
noncomputable def sampleRadialCoeff (G : ℕ) {m : ℕ} (μ0 : ℝ) (μ y : Fin m → ℝ) : ℝ :=
  Real.sqrt ((G : ℝ) - 1) * ∑ c : Fin m, (μ0 - μ c) * y c * (1 + y c)

/-- **Theorem W4.2(1) Lower Bound**:
For `G ≥ 2`, `m = K - 1 ≥ 1`, any probability vector `y ∈ Δ_m`, and `μ_c ≤ μ_max < μ_0`,
`c_G(y) ≥ √(G - 1) (μ_0 - μ_max) (1 + 1 / (K - 1)) > 0`. -/
theorem sampleRadialCoeff_lower_bound {G m : ℕ} (hG : 2 ≤ G) (hm : 1 ≤ m)
    {μ0 μ_max : ℝ} {μ y : Fin m → ℝ} (hy : IsProbVec y)
    (hμ_le : ∀ c, μ c ≤ μ_max) (hgap : μ_max < μ0) :
    Real.sqrt ((G : ℝ) - 1) * (μ0 - μ_max) * (1 + 1 / (m : ℝ))
      ≤ sampleRadialCoeff G μ0 μ y ∧
      0 < sampleRadialCoeff G μ0 μ y := by
  have hGm1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsqrt_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr hGm1_pos
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
  have h_sum_y : 1 + 1 / (m : ℝ) ≤ ∑ c : Fin m, y c * (1 + y c) := by
    have hsq := simplex_sum_sq_ge hm hy.2
    have hsplit : ∑ c : Fin m, y c * (1 + y c) = (∑ c, y c) + ∑ c, (y c) ^ 2 := by
      calc
        ∑ c : Fin m, y c * (1 + y c) = ∑ c : Fin m, (y c + (y c) ^ 2) := by
          refine Finset.sum_congr rfl (fun c _ => by ring)
        _ = (∑ c, y c) + ∑ c, (y c) ^ 2 := Finset.sum_add_distrib
    rw [hsplit, hy.2]
    linarith
  have h_term :
      (μ0 - μ_max) * ∑ c : Fin m, y c * (1 + y c)
        ≤ ∑ c : Fin m, (μ0 - μ c) * y c * (1 + y c) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun c _ => ?_)
    have hyc : 0 ≤ y c * (1 + y c) := mul_nonneg (hy.1 c) (by linarith [hy.1 c])
    have hdiff : μ0 - μ_max ≤ μ0 - μ c := by linarith [hμ_le c]
    calc
      (μ0 - μ_max) * (y c * (1 + y c))
          ≤ (μ0 - μ c) * (y c * (1 + y c)) := mul_le_mul_of_nonneg_right hdiff hyc
      _ = (μ0 - μ c) * y c * (1 + y c) := by ring
  have h_main :
      Real.sqrt ((G : ℝ) - 1) * (μ0 - μ_max) * (1 + 1 / (m : ℝ))
        ≤ sampleRadialCoeff G μ0 μ y := by
    unfold sampleRadialCoeff
    have h1 :
        (μ0 - μ_max) * (1 + 1 / (m : ℝ)) ≤ ∑ c : Fin m, (μ0 - μ c) * y c * (1 + y c) :=
      le_trans (mul_le_mul_of_nonneg_left h_sum_y (by linarith)) h_term
    calc
      Real.sqrt ((G : ℝ) - 1) * (μ0 - μ_max) * (1 + 1 / (m : ℝ))
          = Real.sqrt ((G : ℝ) - 1) * ((μ0 - μ_max) * (1 + 1 / (m : ℝ))) := by ring
      _ ≤ Real.sqrt ((G : ℝ) - 1) * ∑ c : Fin m, (μ0 - μ c) * y c * (1 + y c) :=
          mul_le_mul_of_nonneg_left h1 (le_of_lt hsqrt_pos)
  have h_pos : 0 < Real.sqrt ((G : ℝ) - 1) * (μ0 - μ_max) * (1 + 1 / (m : ℝ)) := by
    have hgap_pos : 0 < μ0 - μ_max := sub_pos.mpr hgap
    have hfac_pos : 0 < 1 + 1 / (m : ℝ) := by positivity
    positivity
  exact ⟨h_main, lt_of_lt_of_le h_pos h_main⟩

/-- **Theorem W4.2(1) Necessary & Sufficient Chart Positivity**:
For `G ≥ 2` and `m = K - 1 ≥ 1`, `c_G(y) > 0` for all `y ∈ Δ_m` if and only if `μ_0 > μ_c` for
every competing component `c`. -/
theorem sampleRadialCoeff_pos_iff {G m : ℕ} (hG : 2 ≤ G) (hm : 1 ≤ m)
    (μ0 : ℝ) (μ : Fin m → ℝ) :
    (∀ y : Fin m → ℝ, IsProbVec y → 0 < sampleRadialCoeff G μ0 μ y) ↔
      (∀ c : Fin m, μ c < μ0) := by
  have hGm1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsqrt_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr hGm1_pos
  constructor
  · intro h_all c
    let e_c : Fin m → ℝ := fun i => if i = c then 1 else 0
    have he_prob : IsProbVec e_c := by
      refine ⟨fun i => ?_, ?_⟩
      · dsimp only [e_c]
        split_ifs <;> norm_num
      · dsimp only [e_c]
        simp
    have hpos := h_all e_c he_prob
    unfold sampleRadialCoeff at hpos
    have hsum : ∑ i : Fin m, (μ0 - μ i) * e_c i * (1 + e_c i) = 2 * (μ0 - μ c) := by
      have hcongr :
          ∀ i ∈ (Finset.univ : Finset (Fin m)),
            (μ0 - μ i) * e_c i * (1 + e_c i) = if i = c then 2 * (μ0 - μ c) else 0 := by
        intro i _
        dsimp only [e_c]
        split_ifs with h
        · subst h; ring
        · ring
      rw [Finset.sum_congr rfl hcongr]
      simp
    rw [hsum] at hpos
    have h2 : 0 < 2 * (μ0 - μ c) := pos_of_mul_pos_right hpos (le_of_lt hsqrt_pos)
    linarith
  · intro h_lt y hy
    have hne : (Finset.univ : Finset (Fin m)).Nonempty := by
      have : Nonempty (Fin m) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le Nat.zero_lt_one hm)
      exact Finset.univ_nonempty
    obtain ⟨c_max, _, hc_max⟩ := Finset.exists_max_image Finset.univ μ hne
    exact (sampleRadialCoeff_lower_bound hG hm hy (fun c => hc_max c (Finset.mem_univ c))
      (h_lt c_max)).2

/-- Population-std `(H)` condition `μ_0^2 > ∑_{c ≥ 1} μ_c^2` always implies the sample-std cone
`∀ c, μ_0 > μ_c` (`μ_0 ≥ 0`, `μ_c ≥ 0`). -/
lemma H_implies_sample_cone {m : ℕ} {μ0 : ℝ} (hμ0 : 0 ≤ μ0) {μ : Fin m → ℝ}
    (_hμ : ∀ c, 0 ≤ μ c) (hH : ∑ c : Fin m, (μ c) ^ 2 < μ0 ^ 2) :
    ∀ c : Fin m, μ c < μ0 := by
  intro c
  have hc_le : (μ c) ^ 2 ≤ ∑ i : Fin m, (μ i) ^ 2 :=
    Finset.single_le_sum (fun i _ => sq_nonneg (μ i)) (Finset.mem_univ c)
  have hsq_lt : (μ c) ^ 2 < μ0 ^ 2 := lt_of_le_of_lt hc_le hH
  nlinarith [hμ0]

/-- **Theorem W4.2(1) (Strict Inclusion Beyond `(H)` for All `K ≥ 3`)**:
Whenever `m = K - 1 ≥ 2` and at least two competing components `c₁ ≠ c₂` satisfy `μ_{c₁} > 0`
and `μ_{c₂} > 0` (with `μ_c ≥ 0`), `max_c μ_c^2 < ∑_c μ_c^2`, so there always exists `μ_0 > 0`
such that the sample-std anti-learning basin condition `∀ c, μ_0 > μ_c` holds (hence
`c_G(y) > 0` uniformly on `Δ_m`), while the population-std `(H)` condition `μ_0^2 > ∑_c μ_c^2`
strictly fails (`μ_0^2 < ∑_c μ_c^2`). -/
theorem beyond_H_strict_cone_extension {G m : ℕ} (hG : 2 ≤ G) (hm : 2 ≤ m)
    {μ : Fin m → ℝ} (_hμ_nonneg : ∀ c, 0 ≤ μ c)
    {c₁ c₂ : Fin m} (hne : c₁ ≠ c₂) (hc₁ : 0 < μ c₁) (hc₂ : 0 < μ c₂) :
    ∃ μ0 : ℝ, (∀ c : Fin m, μ c < μ0) ∧ (μ0 ^ 2 < ∑ c : Fin m, (μ c) ^ 2) ∧
      (∀ y : Fin m → ℝ, IsProbVec y → 0 < sampleRadialCoeff G μ0 μ y) := by
  have hm1 : 1 ≤ m := le_trans (by norm_num) hm
  have huniv_ne : (Finset.univ : Finset (Fin m)).Nonempty := by
    have : Nonempty (Fin m) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le Nat.zero_lt_one hm1)
    exact Finset.univ_nonempty
  obtain ⟨c_max, _, hc_max⟩ := Finset.exists_max_image Finset.univ μ huniv_ne
  let μ_max := μ c_max
  have hμ_max_pos : 0 < μ_max := lt_of_lt_of_le hc₁ (hc_max c₁ (Finset.mem_univ c₁))
  have h_other : ∃ d : Fin m, d ≠ c_max ∧ 0 < μ d := by
    by_cases h1 : c₁ = c_max
    · exact ⟨c₂, fun h2 => hne (h1.trans h2.symm), hc₂⟩
    · exact ⟨c₁, h1, hc₁⟩
  obtain ⟨d, hd_ne, hd_pos⟩ := h_other
  have h_sum_two : μ_max ^ 2 + (μ d) ^ 2 ≤ ∑ c : Fin m, (μ c) ^ 2 := by
    have hpair_sub : ({c_max, d} : Finset (Fin m)) ⊆ Finset.univ := Finset.subset_univ _
    have hle := Finset.sum_le_sum_of_subset_of_nonneg hpair_sub (fun i _ _ => sq_nonneg (μ i))
    rw [Finset.sum_pair hd_ne.symm] at hle
    exact hle
  set S := ∑ c : Fin m, (μ c) ^ 2
  have h_strict : μ_max ^ 2 < S := by
    have hd_sq : 0 < (μ d) ^ 2 := sq_pos_of_pos hd_pos
    linarith
  have hS_pos : 0 < S := lt_trans (sq_pos_of_pos hμ_max_pos) h_strict
  have h_lt_sqrt : μ_max < Real.sqrt S := by
    calc
      μ_max = Real.sqrt (μ_max ^ 2) := (Real.sqrt_sq (le_of_lt hμ_max_pos)).symm
      _ < Real.sqrt S := Real.sqrt_lt_sqrt (sq_nonneg μ_max) h_strict
  let μ0 := (μ_max + Real.sqrt S) / 2
  have hμ0_gt : μ_max < μ0 := by dsimp only [μ0]; linarith
  have hμ0_lt : μ0 < Real.sqrt S := by dsimp only [μ0]; linarith
  have hμ0_pos : 0 < μ0 := lt_trans hμ_max_pos hμ0_gt
  have hμ0_sq_lt : μ0 ^ 2 < S := by
    have hsq_S : (Real.sqrt S) ^ 2 = S := Real.sq_sqrt (le_of_lt hS_pos)
    nlinarith
  have h_all_c : ∀ c : Fin m, μ c < μ0 := fun c =>
    lt_of_le_of_lt (hc_max c (Finset.mem_univ c)) hμ0_gt
  refine ⟨μ0, h_all_c, hμ0_sq_lt, ?_⟩
  exact (sampleRadialCoeff_pos_iff hG hm1 μ0 μ).mpr h_all_c

/-- Normalized probability-simplex witness for `K = 4` (`goal/w4` §S2:
`μ = (0.34, 0.22, 0.22, 0.22)`): `μ_0 + ∑_{c=1}^3 μ_c = 1`, `μ_0 > μ_c`, yet `(H)` fails
(`0.34^2 = 0.1156 < 3 * 0.22^2 = 0.1452`). -/
lemma beyond_H_K4_simplex_witness :
    let μ0 : ℝ := 34 / 100
    let μ : Fin 3 → ℝ := fun _ => 22 / 100
    (μ0 + ∑ c : Fin 3, μ c = 1) ∧
      (∀ c : Fin 3, μ c < μ0) ∧
      (μ0 ^ 2 < ∑ c : Fin 3, (μ c) ^ 2) := by
  refine ⟨?_, ?_, ?_⟩
  · simp [Finset.sum_const, nsmul_eq_mul]; norm_num
  · intro _; norm_num
  · simp [Finset.sum_const, nsmul_eq_mul]; norm_num

/-- **Theorem W4.2(2) (`k ≥ 2` Multinomial Trigger Probability Bound)**:
For `ε ∈ [0, 1]`, `y_c ∈ [0, 1]`, and `G ≥ 1`:
`1 - (1 - ε y_c)^G - G ε y_c (1 - ε)^{G-1} ≤ G (G - 1) ε^2 y_c`. -/
lemma prob_k_ge_two_bound {ε y : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1)
    (hy0 : 0 ≤ y) (hy1 : y ≤ 1) {G : ℕ} (hG : 1 ≤ G) :
    1 - (1 - ε * y) ^ G - (G : ℝ) * ε * y * (1 - ε) ^ (G - 1) ≤
      (G : ℝ) * ((G : ℝ) - 1) * ε ^ 2 * y := by
  have ht0 : 0 ≤ ε * y := mul_nonneg hε0 hy0
  have ht_le_ε : ε * y ≤ ε := mul_le_of_le_one_right hε0 hy1
  have ht1 : ε * y ≤ 1 := le_trans ht_le_ε hε1
  have h1ε : 0 ≤ 1 - ε := by linarith
  have h1t : 0 ≤ 1 - ε * y := by linarith
  have h_ind : ∀ m : ℕ, 1 ≤ m →
      1 - (1 - ε * y) ^ m - (m : ℝ) * ε * y * (1 - ε) ^ (m - 1) ≤
        (m : ℝ) * ((m : ℝ) - 1) * ε ^ 2 * y := by
    intro m hm
    induction m with
    | zero => omega
    | succ k ih =>
      rcases k with _ | k
      · simp
      · have hk1 : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
        have ih' := ih hk1
        simp only [Nat.add_sub_cancel] at ih' ⊢
        have h_decomp :
            1 - (1 - ε * y) ^ (k + 2) - ((k + 2 : ℕ) : ℝ) * ε * y * (1 - ε) ^ (k + 1)
              = (1 - (1 - ε * y) ^ (k + 1) - ((k + 1 : ℕ) : ℝ) * ε * y * (1 - ε) ^ k)
                + ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y * (1 - ε) ^ k
                + (ε * y) * ((1 - ε * y) ^ (k + 1) - (1 - ε) ^ (k + 1)) := by
          push_cast
          rw [pow_succ (1 - ε * y) (k + 1), pow_succ (1 - ε) k]
          ring
        rw [h_decomp]
        have h_term2 : ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y * (1 - ε) ^ k ≤
            ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y := by
          have hpow1 : (1 - ε) ^ k ≤ 1 := pow_le_one₀ h1ε (by linarith)
          exact mul_le_of_le_one_right (by positivity) hpow1
        have h_term3 : (ε * y) * ((1 - ε * y) ^ (k + 1) - (1 - ε) ^ (k + 1)) ≤
            ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y := by
          have hpow_t1 : (1 - ε * y) ^ (k + 1) ≤ 1 := pow_le_one₀ h1t (by linarith)
          have hbern : 1 - ((k + 1 : ℕ) : ℝ) * ε ≤ (1 - ε) ^ (k + 1) :=
            bernoulli_one_sub_pow hε0 hε1 (k + 1)
          have hdiff : (1 - ε * y) ^ (k + 1) - (1 - ε) ^ (k + 1) ≤ ((k + 1 : ℕ) : ℝ) * ε := by
            linarith
          calc
            (ε * y) * ((1 - ε * y) ^ (k + 1) - (1 - ε) ^ (k + 1))
                ≤ (ε * y) * (((k + 1 : ℕ) : ℝ) * ε) := mul_le_mul_of_nonneg_left hdiff ht0
            _ = ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y := by ring
        have h_sum :
            ((k + 1 : ℕ) : ℝ) * (((k + 1 : ℕ) : ℝ) - 1) * ε ^ 2 * y
              + ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y + ((k + 1 : ℕ) : ℝ) * ε ^ 2 * y
              = ((k + 2 : ℕ) : ℝ) * (((k + 2 : ℕ) : ℝ) - 1) * ε ^ 2 * y := by
          push_cast; ring
        linarith
  exact h_ind G hG

/-- **Theorem W4.2(3) & Theorem 27.2(c) (`K`-Independent Closed-Form Sample-Std Basin)**:
For `G ≥ 2`, `A_samp > 0`, `B_samp > 0`, any `ε ∈ (0, A_samp / (B_samp + (G - 1) A_samp))`
satisfies `ε ∈ (0, 1)` and `B_samp * ε < A_samp * (1 - ε)^{G-1}`. -/
lemma sample_std_explicit_basin_lower_bound {G : ℕ} (hG : 2 ≤ G) {A_samp B_samp ε : ℝ}
    (hA : 0 < A_samp) (hB : 0 < B_samp) (hε0 : 0 < ε)
    (hε_lt : ε < A_samp / (B_samp + ((G : ℝ) - 1) * A_samp)) :
    ε < 1 ∧ B_samp * ε < A_samp * (1 - ε) ^ (G - 1) := by
  have hGm1 : (1 : ℝ) ≤ (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hden_pos : 0 < B_samp + ((G : ℝ) - 1) * A_samp := by nlinarith
  have hε_lt1 : ε < 1 := by
    have hfrac_lt1 : A_samp / (B_samp + ((G : ℝ) - 1) * A_samp) < 1 := by
      rw [div_lt_one hden_pos]
      nlinarith
    exact lt_trans hε_lt hfrac_lt1
  have hbern : 1 - ((G - 1 : ℕ) : ℝ) * ε ≤ (1 - ε) ^ (G - 1) :=
    bernoulli_one_sub_pow (le_of_lt hε0) (le_of_lt hε_lt1) (G - 1)
  have hcast : ((G - 1 : ℕ) : ℝ) = (G : ℝ) - 1 := by
    rw [Nat.cast_sub (le_trans (by norm_num) hG), Nat.cast_one]
  rw [hcast] at hbern
  have hmul : ε * (B_samp + ((G : ℝ) - 1) * A_samp) < A_samp :=
    (lt_div_iff₀ hden_pos).mp hε_lt
  have hlin : B_samp * ε < A_samp * (1 - ((G : ℝ) - 1) * ε) := by linarith
  exact ⟨hε_lt1, lt_of_lt_of_le hlin (mul_le_mul_of_nonneg_left hbern (le_of_lt hA))⟩

/-- Convex combination of bounded-norm features in any normed space satisfies `‖∑ y_i φ_i‖ ≤ B_φ`. -/
lemma norm_prob_convex_comb_le {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} {p : Fin n → ℝ} (hp : IsProbVec p) {φ : Fin n → E} {B_φ : ℝ}
    (hφ : ∀ i, ‖φ i‖ ≤ B_φ) :
    ‖∑ i : Fin n, p i • φ i‖ ≤ B_φ := by
  calc
    ‖∑ i : Fin n, p i • φ i‖ ≤ ∑ i : Fin n, ‖p i • φ i‖ := norm_sum_le _ _
    _ = ∑ i : Fin n, p i * ‖φ i‖ := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [norm_smul, Real.norm_of_nonneg (hp.1 i)]
    _ ≤ ∑ i : Fin n, p i * B_φ :=
        Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hφ i) (hp.1 i))
    _ = (∑ i : Fin n, p i) * B_φ := (Finset.sum_mul _ _ _).symm
    _ = B_φ := by rw [hp.2, one_mul]

/-- **Theorem 27.3(a) Part 1 (Global Log-Residual Gradient Bound)**:
For any non-target conditional distribution `y ∈ Δ_m` and full policy distribution `π ∈ Δ_A`
over features bounded by `‖φ‖ ≤ B_φ`, the log-residual gradient
`∇_θ log ε_q(θ) = ∑_{b ≠ a★} y_{q,b} φ(q,b) - ∑_a π_θ(a|q) φ(q,a)` satisfies `‖∇_θ log ε_q‖ ≤ 2 B_φ`
globally without truncation. -/
theorem contextual_softmax_log_grad_bound {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    {m A : ℕ} {y : Fin m → ℝ} (hy : IsProbVec y) {π : Fin A → ℝ} (hπ : IsProbVec π)
    {φ_sub : Fin m → E} {φ_all : Fin A → E} {B_φ : ℝ}
    (hsub : ∀ b, ‖φ_sub b‖ ≤ B_φ) (hall : ∀ a, ‖φ_all a‖ ≤ B_φ) :
    ‖(∑ b : Fin m, y b • φ_sub b) - (∑ a : Fin A, π a • φ_all a)‖ ≤ 2 * B_φ := by
  calc
    ‖(∑ b : Fin m, y b • φ_sub b) - (∑ a : Fin A, π a • φ_all a)‖
        ≤ ‖∑ b : Fin m, y b • φ_sub b‖ + ‖∑ a : Fin A, π a • φ_all a‖ := norm_sub_le _ _
    _ ≤ B_φ + B_φ := add_le_add (norm_prob_convex_comb_le hy hsub)
        (norm_prob_convex_comb_le hπ hall)
    _ = 2 * B_φ := by ring

/-- Contextual linear softmax residual `ε_q(θ) = 1 - π_θ(a_q★ | q)`:
`∑_{b ∈ B_q} exp(⟨θ, φ_b⟩ + b_b) / (exp(⟨θ, φ_★⟩ + b_★) + ∑_{b ∈ B_q} exp(⟨θ, φ_b⟩ + b_b))`. -/
noncomputable def contextualSoftmaxResidual {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {m : ℕ} (φ_star : E) (b_star : ℝ)
    (φ_sub : Fin m → E) (b_sub : Fin m → ℝ) (θ : E) : ℝ :=
  (∑ b : Fin m, Real.exp (@inner ℝ E _ θ (φ_sub b) + b_sub b)) /
    (Real.exp (@inner ℝ E _ θ φ_star + b_star) +
      ∑ b : Fin m, Real.exp (@inner ℝ E _ θ (φ_sub b) + b_sub b))

/-- **Theorem 27.3(a) Part 2 (Exact Non-Asymptotic Pathwise Log-Residual Increment Bound)**:
For any contextual linear softmax policy with bounded features `‖φ(q, a)‖ ≤ B_φ` and any
single-step update `θ' = θ + η d` (`d = P_n ĝ_n`, `η ≥ 0`), the exact pathwise log-increment
satisfies `|log ε_q(θ') - log ε_q(θ)| ≤ 2 B_φ η ‖d‖` with zero truncation error. -/
theorem contextual_softmax_pathwise_log_increment_bound {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {m : ℕ} (hm : 1 ≤ m)
    (φ_star : E) (b_star : ℝ) (φ_sub : Fin m → E) (b_sub : Fin m → ℝ)
    {B_φ η : ℝ} (hB : 0 ≤ B_φ) (hη : 0 ≤ η)
    (hφ_star : ‖φ_star‖ ≤ B_φ) (hφ_sub : ∀ b, ‖φ_sub b‖ ≤ B_φ)
    (θ d : E) :
    |Real.log (contextualSoftmaxResidual φ_star b_star φ_sub b_sub (θ + η • d)) -
      Real.log (contextualSoftmaxResidual φ_star b_star φ_sub b_sub θ)| ≤
        2 * B_φ * η * ‖d‖ := by
  set M := B_φ * η * ‖d‖
  have hM_nonneg : 0 ≤ M := by positivity
  have h_shift : ∀ φ : E, ‖φ‖ ≤ B_φ →
      |@inner ℝ E _ (θ + η • d) φ - @inner ℝ E _ θ φ| ≤ M := by
    intro φ hφ
    rw [inner_add_left, add_sub_cancel_left, real_inner_smul_left]
    calc
      |η * @inner ℝ E _ d φ| = η * |@inner ℝ E _ d φ| := by
        rw [abs_mul, abs_of_nonneg hη]
      _ ≤ η * (‖d‖ * ‖φ‖) :=
        mul_le_mul_of_nonneg_left (abs_real_inner_le_norm d φ) hη
      _ ≤ η * (‖d‖ * B_φ) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hφ (norm_nonneg d)) hη
      _ = M := by dsimp only [M]; ring
  set N0 := ∑ b : Fin m, Real.exp (@inner ℝ E _ θ (φ_sub b) + b_sub b)
  set N1 := ∑ b : Fin m, Real.exp (@inner ℝ E _ (θ + η • d) (φ_sub b) + b_sub b)
  set D0 := Real.exp (@inner ℝ E _ θ φ_star + b_star) + N0
  set D1 := Real.exp (@inner ℝ E _ (θ + η • d) φ_star + b_star) + N1
  have h_nonempty : (Finset.univ : Finset (Fin m)).Nonempty := by
    have : Nonempty (Fin m) := Fin.pos_iff_nonempty.mp (lt_of_lt_of_le Nat.zero_lt_one hm)
    exact Finset.univ_nonempty
  have hN0_pos : 0 < N0 :=
    Finset.sum_pos (fun b _ => Real.exp_pos _) h_nonempty
  have hN1_pos : 0 < N1 :=
    Finset.sum_pos (fun b _ => Real.exp_pos _) h_nonempty
  have hD0_pos : 0 < D0 := add_pos (Real.exp_pos _) hN0_pos
  have hD1_pos : 0 < D1 := add_pos (Real.exp_pos _) hN1_pos
  have hN_upper : N1 ≤ Real.exp M * N0 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun b _ => ?_)
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have hb := (abs_le.mp (h_shift (φ_sub b) (hφ_sub b))).2
    linarith
  have hN_lower : Real.exp (-M) * N0 ≤ N1 := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun b _ => ?_)
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have hb := (abs_le.mp (h_shift (φ_sub b) (hφ_sub b))).1
    linarith
  have hstar_upper :
      Real.exp (@inner ℝ E _ (θ + η • d) φ_star + b_star) ≤
        Real.exp M * Real.exp (@inner ℝ E _ θ φ_star + b_star) := by
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have hs := (abs_le.mp (h_shift φ_star hφ_star)).2
    linarith
  have hstar_lower :
      Real.exp (-M) * Real.exp (@inner ℝ E _ θ φ_star + b_star) ≤
        Real.exp (@inner ℝ E _ (θ + η • d) φ_star + b_star) := by
    rw [← Real.exp_add]
    refine Real.exp_le_exp.mpr ?_
    have hs := (abs_le.mp (h_shift φ_star hφ_star)).1
    linarith
  have hD_upper : D1 ≤ Real.exp M * D0 := by
    dsimp only [D1, D0]
    linarith
  have hD_lower : Real.exp (-M) * D0 ≤ D1 := by
    dsimp only [D1, D0]
    linarith
  set ε0 := contextualSoftmaxResidual φ_star b_star φ_sub b_sub θ
  set ε1 := contextualSoftmaxResidual φ_star b_star φ_sub b_sub (θ + η • d)
  have hε0_pos : 0 < ε0 := div_pos hN0_pos hD0_pos
  have hε1_pos : 0 < ε1 := div_pos hN1_pos hD1_pos
  have hε_upper : ε1 ≤ Real.exp (2 * M) * ε0 := by
    dsimp only [ε1, ε0, contextualSoftmaxResidual]
    change N1 / D1 ≤ Real.exp (2 * M) * (N0 / D0)
    rw [div_le_iff₀ hD1_pos]
    calc
      N1 ≤ Real.exp M * N0 := hN_upper
      _ = (Real.exp M * Real.exp M) * (N0 / D0) * (Real.exp (-M) * D0) := by
          have hexp : Real.exp M * Real.exp (-M) = 1 := by
            rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
          field_simp [ne_of_gt hD0_pos]
          exact hexp.symm
      _ = Real.exp (2 * M) * (N0 / D0) * (Real.exp (-M) * D0) := by
          rw [← Real.exp_add]
          ring_nf
      _ ≤ Real.exp (2 * M) * (N0 / D0) * D1 := by
          refine mul_le_mul_of_nonneg_left hD_lower ?_
          positivity
  have hε_lower : Real.exp (-(2 * M)) * ε0 ≤ ε1 := by
    dsimp only [ε1, ε0, contextualSoftmaxResidual]
    change Real.exp (-(2 * M)) * (N0 / D0) ≤ N1 / D1
    rw [le_div_iff₀ hD1_pos]
    calc
      Real.exp (-(2 * M)) * (N0 / D0) * D1
          ≤ Real.exp (-(2 * M)) * (N0 / D0) * (Real.exp M * D0) := by
            refine mul_le_mul_of_nonneg_left hD_upper ?_
            positivity
      _ = (Real.exp (-M) * Real.exp (-M)) * (N0 / D0) * (Real.exp M * D0) := by
            have h2 : -(2 * M) = -M + -M := by ring
            rw [h2, Real.exp_add]
      _ = Real.exp (-M) * N0 := by
            have hexp : Real.exp (-M) * Real.exp M = 1 := by
              rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
            field_simp [ne_of_gt hD0_pos]
            exact hexp
      _ ≤ N1 := hN_lower
  rw [abs_le]
  constructor
  · have hlog := Real.log_le_log (mul_pos (Real.exp_pos _) hε0_pos) hε_lower
    rw [Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hε0_pos), Real.log_exp] at hlog
    dsimp only [M] at hlog
    linarith
  · have hlog := Real.log_le_log hε1_pos hε_upper
    rw [Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt hε0_pos), Real.log_exp] at hlog
    dsimp only [M] at hlog
    linarith

/-- **Lemma 30.3(2) (Exact Second-Order Hessian Quadratic-Form Operator Bound)**:
In any real inner product space `E`, for `ε ∈ [0, 1]`, probability weights `y ∈ Δ_m`, and bounded
feature differences `‖ψ_b‖ ≤ D_ψ`, the contextual softmax residual Hessian quadratic form satisfies
`|(1 - ε) ε (∑_b y_b ⟨v, ψ_b⟩^2 - 2 ε (∑_b y_b ⟨v, ψ_b⟩)^2)| ≤ D_ψ^2 ε ‖v‖^2` for all `v ∈ E`. -/
theorem hessian_quadratic_form_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {m : ℕ} {ε D_ψ : ℝ} (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) (_hD : 0 ≤ D_ψ)
    {y : Fin m → ℝ} (hy : IsProbVec y) {ψ : Fin m → E} (hψ : ∀ b, ‖ψ b‖ ≤ D_ψ) (v : E) :
    |(1 - ε) * ε * ((∑ b : Fin m, y b * (@inner ℝ E _ v (ψ b)) ^ 2) -
      2 * ε * (∑ b : Fin m, y b * @inner ℝ E _ v (ψ b)) ^ 2)| ≤
        D_ψ ^ 2 * ε * ‖v‖ ^ 2 := by
  set A := ∑ b : Fin m, y b * (@inner ℝ E _ v (ψ b)) ^ 2
  set μv := ∑ b : Fin m, y b * @inner ℝ E _ v (ψ b)
  set B := μv ^ 2
  have hA_nonneg : 0 ≤ A :=
    Finset.sum_nonneg (fun b _ => mul_nonneg (hy.1 b) (sq_nonneg _))
  have hB_nonneg : 0 ≤ B := sq_nonneg μv
  have hB_le_A : B ≤ A := by
    have hvar_nonneg : 0 ≤ ∑ b : Fin m, y b * (@inner ℝ E _ v (ψ b) - μv) ^ 2 :=
      Finset.sum_nonneg (fun b _ => mul_nonneg (hy.1 b) (sq_nonneg _))
    have hvar_eq :
        ∑ b : Fin m, y b * (@inner ℝ E _ v (ψ b) - μv) ^ 2 = A - B := by
      calc
        ∑ b : Fin m, y b * (@inner ℝ E _ v (ψ b) - μv) ^ 2
            = ∑ b : Fin m, (y b * (@inner ℝ E _ v (ψ b)) ^ 2 -
                2 * μv * (y b * @inner ℝ E _ v (ψ b)) + μv ^ 2 * y b) := by
                refine Finset.sum_congr rfl (fun b _ => by ring)
        _ = A - 2 * μv * μv + μv ^ 2 * (∑ b : Fin m, y b) := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                  ← Finset.mul_sum, ← Finset.mul_sum]
        _ = A - B := by
                rw [hy.2]
                dsimp only [B]
                ring
    linarith
  have hA_le : A ≤ D_ψ ^ 2 * ‖v‖ ^ 2 := by
    calc
      A ≤ ∑ b : Fin m, y b * (D_ψ ^ 2 * ‖v‖ ^ 2) := by
        refine Finset.sum_le_sum (fun b _ => ?_)
        refine mul_le_mul_of_nonneg_left ?_ (hy.1 b)
        have hcs : |@inner ℝ E _ v (ψ b)| ≤ ‖v‖ * ‖ψ b‖ := abs_real_inner_le_norm v (ψ b)
        have hle : |@inner ℝ E _ v (ψ b)| ≤ D_ψ * ‖v‖ := by
          calc
            |@inner ℝ E _ v (ψ b)| ≤ ‖v‖ * ‖ψ b‖ := hcs
            _ ≤ ‖v‖ * D_ψ := mul_le_mul_of_nonneg_left (hψ b) (norm_nonneg v)
            _ = D_ψ * ‖v‖ := mul_comm _ _
        have hsq : |@inner ℝ E _ v (ψ b)| ^ 2 ≤ (D_ψ * ‖v‖) ^ 2 :=
          pow_le_pow_left₀ (abs_nonneg _) hle 2
        rw [sq_abs] at hsq
        linarith [show (D_ψ * ‖v‖) ^ 2 = D_ψ ^ 2 * ‖v‖ ^ 2 by ring]
      _ = (∑ b : Fin m, y b) * (D_ψ ^ 2 * ‖v‖ ^ 2) := (Finset.sum_mul _ _ _).symm
      _ = D_ψ ^ 2 * ‖v‖ ^ 2 := by rw [hy.2, one_mul]
  have habs_inner : |A - 2 * ε * B| ≤ A := by
    rw [abs_le]
    constructor
    · have h1 : 2 * ε * B ≤ 2 * ε * A :=
        mul_le_mul_of_nonneg_left hB_le_A (by positivity)
      have h2 : 2 * ε * A ≤ 2 * 1 * A :=
        mul_le_mul_of_nonneg_right (by linarith) hA_nonneg
      linarith
    · have h1 : 0 ≤ 2 * ε * B := by positivity
      linarith
  have h1ε : 0 ≤ 1 - ε := by linarith
  have hfac_nonneg : 0 ≤ (1 - ε) * ε := mul_nonneg h1ε hε0
  have hfac_le : (1 - ε) * ε ≤ ε := mul_le_of_le_one_left hε0 (by linarith)
  rw [abs_mul, abs_of_nonneg hfac_nonneg]
  calc
    (1 - ε) * ε * |A - 2 * ε * B|
        ≤ (1 - ε) * ε * A := mul_le_mul_of_nonneg_left habs_inner hfac_nonneg
    _ ≤ (1 - ε) * ε * (D_ψ ^ 2 * ‖v‖ ^ 2) := mul_le_mul_of_nonneg_left hA_le hfac_nonneg
    _ ≤ ε * (D_ψ ^ 2 * ‖v‖ ^ 2) := mul_le_mul_of_nonneg_right hfac_le (by positivity)
    _ = D_ψ ^ 2 * ε * ‖v‖ ^ 2 := by ring

/-- **Theorem 30.4(2)(ii) Part 1 (Population-Std `(P)` Single-Step Bounce Infimum)**:
For any `α > 0` and any `ε > 0` (in particular all `ε ∈ (0, 1)`),
`ε exp(2 α / √ε) ≥ e^2 α^2`. -/
theorem pop_std_bounce_infimum {α ε : ℝ} (hα : 0 < α) (hε : 0 < ε) :
    Real.exp 2 * α ^ 2 ≤ ε * Real.exp (2 * α / Real.sqrt ε) := by
  have hsqrt_pos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
  set u := α / Real.sqrt ε
  have hu_pos : 0 < u := div_pos hα hsqrt_pos
  have hu_le : u ≤ Real.exp (u - 1) := by
    have h := Real.add_one_le_exp (u - 1)
    linarith
  have heu : Real.exp 1 * u ≤ Real.exp u := by
    calc
      Real.exp 1 * u ≤ Real.exp 1 * Real.exp (u - 1) :=
        mul_le_mul_of_nonneg_left hu_le (le_of_lt (Real.exp_pos 1))
      _ = Real.exp u := by
        rw [← Real.exp_add]
        ring_nf
  have heu_sq : (Real.exp 1 * u) ^ 2 ≤ (Real.exp u) ^ 2 :=
    pow_le_pow_left₀ (by positivity) heu 2
  have hexp2 : (Real.exp 1) ^ 2 = Real.exp 2 := by
    rw [sq, ← Real.exp_add]
    norm_num
  have hexp2u : (Real.exp u) ^ 2 = Real.exp (2 * u) := by
    rw [sq, ← Real.exp_add]
    ring_nf
  have hu2 : u ^ 2 = α ^ 2 / ε := by
    dsimp only [u]
    rw [div_pow, Real.sq_sqrt (le_of_lt hε)]
  have h_ineq : Real.exp 2 * (α ^ 2 / ε) ≤ Real.exp (2 * u) := by
    calc
      Real.exp 2 * (α ^ 2 / ε) = (Real.exp 1) ^ 2 * u ^ 2 := by rw [hexp2, hu2]
      _ = (Real.exp 1 * u) ^ 2 := by ring
      _ ≤ (Real.exp u) ^ 2 := heu_sq
      _ = Real.exp (2 * u) := hexp2u
  have h_mul := mul_le_mul_of_nonneg_left h_ineq (le_of_lt hε)
  have h_lhs : ε * (Real.exp 2 * (α ^ 2 / ε)) = Real.exp 2 * α ^ 2 := by
    field_simp [ne_of_gt hε]
  rw [h_lhs] at h_mul
  have h2u : 2 * u = 2 * α / Real.sqrt ε := by dsimp only [u]; ring
  rwa [h2u] at h_mul

/-- **Theorem 30.4(2)(ii) Part 2 (Population-Std `(P)` Strict Positive Noise Floor)**:
For any `α > 0` and every `ε ∈ (0, 1)`, one-step population-std bounce on a conflicting sample
forces `(ε exp(2 α / √ε)) / (1 + ε exp(2 α / √ε)) ≥ (e^2 α^2) / (1 + e^2 α^2) > 0`. -/
theorem pop_std_noise_floor_step {α ε : ℝ} (hα : 0 < α) (hε0 : 0 < ε) (_hε1 : ε < 1) :
    0 < (Real.exp 2 * α ^ 2) / (1 + Real.exp 2 * α ^ 2) ∧
      (Real.exp 2 * α ^ 2) / (1 + Real.exp 2 * α ^ 2) ≤
        (ε * Real.exp (2 * α / Real.sqrt ε)) / (1 + ε * Real.exp (2 * α / Real.sqrt ε)) := by
  set a := Real.exp 2 * α ^ 2
  set b := ε * Real.exp (2 * α / Real.sqrt ε)
  have ha_pos : 0 < a := by dsimp only [a]; positivity
  have hab : a ≤ b := pop_std_bounce_infimum hα hε0
  have hb_pos : 0 < b := lt_of_lt_of_le ha_pos hab
  have h1a : 0 < 1 + a := by linarith
  have h1b : 0 < 1 + b := by linarith
  refine ⟨div_pos ha_pos h1a, ?_⟩
  rw [div_le_div_iff₀ h1a h1b]
  linarith


/-!
## Part 3: Core Positive Master Theorem I — Sample-Std Fixed-Step Zero Noise Floor &
Non-Asymptotic Two-Sided `Θ(1 / (η √(G - 1) n))` Stochastic Expectation Sandwich
(`proof/30` Lemmas 30.5–30.6 & Theorem 30.7)
-/

/-- Practical `δ`-regularization discount factor (`proof/30` Lemma 30.5):
`ρ_min(δ) = (√(G - 1) Δ_min) / (√(G - 1) Δ_min + G δ)`. -/
noncomputable def rhoMinDelta (G : ℕ) (Δ_min δ : ℝ) : ℝ :=
  (Real.sqrt ((G : ℝ) - 1) * Δ_min) / (Real.sqrt ((G : ℝ) - 1) * Δ_min + (G : ℝ) * δ)

/-- **Lemma 30.5 Regularization Stability**:
Whenever `G ≥ 2`, `Δ_min > 0`, and `0 ≤ δ < (√(G - 1) / G) Δ_min`,
the smoothing discount factor satisfies `1 / 2 < ρ_min(δ) ≤ 1`. -/
theorem rhoMinDelta_gt_half_and_le_one {G : ℕ} (hG : 2 ≤ G) {Δ_min δ : ℝ}
    (hΔ : 0 < Δ_min) (hδ0 : 0 ≤ δ)
    (hδ_lt : δ < (Real.sqrt ((G : ℝ) - 1) / (G : ℝ)) * Δ_min) :
    1 / 2 < rhoMinDelta G Δ_min δ ∧ rhoMinDelta G Δ_min δ ≤ 1 := by
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  have hGm1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsqrt_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr hGm1_pos
  have hnum_pos : 0 < Real.sqrt ((G : ℝ) - 1) * Δ_min := mul_pos hsqrt_pos hΔ
  have hGδ_nonneg : 0 ≤ (G : ℝ) * δ := by positivity
  have hGδ_lt : (G : ℝ) * δ < Real.sqrt ((G : ℝ) - 1) * Δ_min := by
    have hmul := mul_lt_mul_of_pos_left hδ_lt hG_pos
    have hsimp : (G : ℝ) * ((Real.sqrt ((G : ℝ) - 1) / (G : ℝ)) * Δ_min) =
        Real.sqrt ((G : ℝ) - 1) * Δ_min := by
      field_simp [ne_of_gt hG_pos]
    rwa [hsimp] at hmul
  have hden_pos : 0 < Real.sqrt ((G : ℝ) - 1) * Δ_min + (G : ℝ) * δ := by linarith
  unfold rhoMinDelta
  constructor
  · rw [div_lt_div_iff₀ (by norm_num) hden_pos]
    linarith
  · rw [div_le_one hden_pos]
    linarith

/-- **Theorem 30.7 Zero-Noise-Floor Net Rate Positivity (Including `δ`-Regularization)**:
Because Sample-Std `(S)` second-order Taylor shift scales as `O(η^2 ε̄^2)` — matching the
`ε̄^2` order of the `ρ_min(δ)`-discounted first-order negative drift — any fixed step size
`η ∈ (0, η_max)` guarantees strictly positive net contraction rate
`α_{η,G,B} ≥ (1/2) c_1 η √(G - 1) > 0` down to `ε̄ → 0` with zero noise floor. -/
lemma sample_std_zero_floor_rate_pos {G B : ℕ} (hG : 2 ≤ G) (hB : 1 ≤ B)
    {c_1 D_ψ u_0 ε_basin η : ℝ} (hc1 : 0 < c_1) (hD : 0 < D_ψ) (hu0 : 0 < u_0)
    (hεb : 0 ≤ ε_basin) (hη0 : 0 < η)
    (hη1 : η ≤ 1 / (2 * u_0))
    (hη2 : η ≤ (c_1 * Real.sqrt ((G : ℝ) - 1)) /
      (2 * Real.exp (1 / 2) * D_ψ ^ 4 * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin))) :
    let κ_η := Real.exp (u_0 * η)
    let α_rate := η * (c_1 * Real.sqrt ((G : ℝ) - 1) -
      (1 / 2) * D_ψ ^ 4 * κ_η * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η)
    (1 / 2) * c_1 * η * Real.sqrt ((G : ℝ) - 1) ≤ α_rate ∧ 0 < α_rate := by
  intro κ_η α_rate
  have hGm1_pos : (0 : ℝ) < (G : ℝ) - 1 := by
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    linarith
  have hsqrt_pos : 0 < Real.sqrt ((G : ℝ) - 1) := Real.sqrt_pos.mpr hGm1_pos
  have hB_pos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hB)
  have hfac_pos : 0 < (B : ℝ)⁻¹ + (G : ℝ) * ε_basin := by positivity
  have huη : u_0 * η ≤ 1 / 2 := by
    have hmul := mul_le_mul_of_nonneg_left hη1 (le_of_lt hu0)
    have hsimp : u_0 * (1 / (2 * u_0)) = 1 / 2 := by field_simp [ne_of_gt hu0]
    rwa [hsimp] at hmul
  have hκ_le : κ_η ≤ Real.exp (1 / 2) := Real.exp_le_exp.mpr huη
  have hden_pos : 0 < 2 * Real.exp (1 / 2) * D_ψ ^ 4 * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) := by
    positivity
  have h2nd :
      (1 / 2) * D_ψ ^ 4 * κ_η * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η ≤
        (1 / 2) * c_1 * Real.sqrt ((G : ℝ) - 1) := by
    calc
      (1 / 2) * D_ψ ^ 4 * κ_η * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η
          ≤ (1 / 2) * D_ψ ^ 4 * Real.exp (1 / 2) * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η := by
            have hnonneg : 0 ≤ (1 / 2) * D_ψ ^ 4 * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η := by
              positivity
            nlinarith
      _ ≤ (1 / 2) * c_1 * Real.sqrt ((G : ℝ) - 1) := by
            have hmul := (le_div_iff₀ hden_pos).mp hη2
            have heq :
                (1 / 2) * D_ψ ^ 4 * Real.exp (1 / 2) * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin) * η =
                  (1 / 4 : ℝ) *
                    (η * (2 * Real.exp (1 / 2) * D_ψ ^ 4 * ((B : ℝ)⁻¹ + (G : ℝ) * ε_basin))) := by
              ring
            have hc1_sqrt : 0 < c_1 * Real.sqrt ((G : ℝ) - 1) := mul_pos hc1 hsqrt_pos
            rw [heq]
            linarith only [hmul, hc1_sqrt]
  have h_ge : (1 / 2) * c_1 * η * Real.sqrt ((G : ℝ) - 1) ≤ α_rate := by
    dsimp only [α_rate]
    nlinarith
  have h_pos : 0 < (1 / 2) * c_1 * η * Real.sqrt ((G : ℝ) - 1) := by positivity
  exact ⟨h_ge, lt_of_lt_of_le h_pos h_ge⟩

/-- **Lemma 30.6 (Discrete Riccati Reciprocal Growth Lemma)**:
If a non-negative sequence `z : ℕ → ℝ` satisfies `z 0 > 0`, `α > 0`, and
`∀ n, 0 ≤ z (n + 1) ∧ z (n + 1) ≤ z n - α * (z n)^2`, then for every `n ∈ ℕ`:
`z n ≤ 1 / ((z 0)⁻¹ + α * n)`. -/
theorem discrete_riccati_upper_bound {z : ℕ → ℝ} {α : ℝ}
    (hz0 : 0 < z 0) (hα : 0 < α)
    (hstep : ∀ n : ℕ, 0 ≤ z (n + 1) ∧ z (n + 1) ≤ z n - α * (z n) ^ 2) :
    ∀ n : ℕ, z n ≤ 1 / ((z 0)⁻¹ + α * (n : ℝ)) := by
  have hz_nonneg : ∀ n : ℕ, 0 ≤ z n := by
    intro n
    cases n with
    | zero => exact le_of_lt hz0
    | succ k => exact (hstep k).1
  intro n
  induction n with
  | zero =>
    simp only [Nat.cast_zero, mul_zero, add_zero, one_div, inv_inv, le_refl]
  | succ n ih =>
    set dn := (z 0)⁻¹ + α * (n : ℝ)
    have hdn_pos : 0 < dn := by
      have hz0_inv : 0 < (z 0)⁻¹ := inv_pos.mpr hz0
      have hαn : 0 ≤ α * (n : ℝ) := by positivity
      dsimp only [dn]; linarith
    have hd_succ_pos : 0 < (z 0)⁻¹ + α * ((n + 1 : ℕ) : ℝ) := by
      push_cast; dsimp only [dn] at hdn_pos; linarith
    rcases eq_or_lt_of_le (hstep n).1 with hz_succ_zero | hz_succ_pos
    · rw [← hz_succ_zero]
      exact div_nonneg zero_le_one (le_of_lt hd_succ_pos)
    · have hzn_pos : 0 < z n := by
        rcases eq_or_lt_of_le (hz_nonneg n) with h0 | hpos
        · exfalso
          have hle := (hstep n).2
          rw [← h0] at hle
          norm_num at hle
          linarith
        · exact hpos
      have hdn_le : dn ≤ (z n)⁻¹ := by
        have hmul : z n * dn ≤ 1 := (le_div_iff₀ hdn_pos).mp ih
        rw [← one_div, le_div_iff₀ hzn_pos, mul_comm]
        exact hmul
      have h_prod : z (n + 1) * ((z n)⁻¹ + α) ≤ 1 := by
        have h1α_pos : 0 < (z n)⁻¹ + α := add_pos (inv_pos.mpr hzn_pos) hα
        calc
          z (n + 1) * ((z n)⁻¹ + α)
              ≤ (z n - α * (z n) ^ 2) * ((z n)⁻¹ + α) :=
                mul_le_mul_of_nonneg_right (hstep n).2 (le_of_lt h1α_pos)
          _ = 1 - (α * z n) ^ 2 := by
                field_simp [ne_of_gt hzn_pos]
                ring
          _ ≤ 1 := by nlinarith [sq_nonneg (α * z n)]
      have h_succ_eq : (z 0)⁻¹ + α * ((n + 1 : ℕ) : ℝ) = dn + α := by
        dsimp only [dn]; push_cast; ring
      rw [h_succ_eq, le_div_iff₀ (by linarith)]
      calc
        z (n + 1) * (dn + α) ≤ z (n + 1) * ((z n)⁻¹ + α) :=
          mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hz_succ_pos)
        _ ≤ 1 := h_prod

/-- Elementary discriminant integral Cauchy–Schwarz inequality on any measure space `(Ω, μ)`:
`(∫ f g ∂μ)^2 ≤ (∫ f^2 ∂μ) * (∫ g^2 ∂μ)` assuming only integrability of `f^2`, `g^2`, and `f * g`. -/
lemma integral_cauchy_schwarz_sq {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {f g : Ω → ℝ} (hf2 : Integrable (fun ω => (f ω) ^ 2) μ)
    (hg2 : Integrable (fun ω => (g ω) ^ 2) μ)
    (hfg : Integrable (fun ω => f ω * g ω) μ) :
    (∫ ω, f ω * g ω ∂μ) ^ 2 ≤ (∫ ω, (f ω) ^ 2 ∂μ) * (∫ ω, (g ω) ^ 2 ∂μ) := by
  set a := ∫ ω, (f ω) ^ 2 ∂μ
  set b := ∫ ω, f ω * g ω ∂μ
  set c := ∫ ω, (g ω) ^ 2 ∂μ
  have ha_nonneg : 0 ≤ a := integral_nonneg (fun ω => sq_nonneg (f ω))
  have hc_nonneg : 0 ≤ c := integral_nonneg (fun ω => sq_nonneg (g ω))
  have h_quad : ∀ t : ℝ, 0 ≤ a * t ^ 2 - 2 * b * t + c := by
    intro t
    have h_int_nonneg : 0 ≤ ∫ ω, (t * f ω - g ω) ^ 2 ∂μ :=
      integral_nonneg (fun ω => sq_nonneg _)
    have ht1 : Integrable (fun ω => t ^ 2 * (f ω) ^ 2) μ := hf2.const_mul (t ^ 2)
    have ht2 : Integrable (fun ω => (2 * t) * (f ω * g ω)) μ := hfg.const_mul (2 * t)
    have h_eval :
        ∫ ω, (t * f ω - g ω) ^ 2 ∂μ = a * t ^ 2 - 2 * b * t + c := by
      have h_eq :
          (fun ω => (t * f ω - g ω) ^ 2) =
            fun ω => (t ^ 2 * (f ω) ^ 2 - (2 * t) * (f ω * g ω)) + (g ω) ^ 2 := by
        funext ω; ring
      rw [h_eq]
      rw [integral_add (f := fun ω => t ^ 2 * (f ω) ^ 2 - (2 * t) * (f ω * g ω))
        (g := fun ω => (g ω) ^ 2) (ht1.sub ht2) hg2]
      rw [integral_sub (f := fun ω => t ^ 2 * (f ω) ^ 2)
        (g := fun ω => (2 * t) * (f ω * g ω)) ht1 ht2]
      rw [integral_const_mul, integral_const_mul]
      dsimp only [a, b, c]
      ring
    linarith
  rcases eq_or_lt_of_le ha_nonneg with ha_zero | ha_pos
  · rw [← ha_zero, zero_mul]
    by_contra hb_pos
    have hb_ne : b ≠ 0 := by intro hb0; rw [hb0] at hb_pos; norm_num at hb_pos
    have hq := h_quad ((c + 1) / (2 * b))
    rw [← ha_zero, zero_mul, zero_sub] at hq
    have hsimp : -(2 * b) * ((c + 1) / (2 * b)) + c = -1 := by
      field_simp [hb_ne]
      ring
    linarith
  · have hq := h_quad (b / a)
    have hmul := mul_le_mul_of_nonneg_left hq (le_of_lt ha_pos)
    have hsimp : a * (a * (b / a) ^ 2 - 2 * b * (b / a) + c) = a * c - b ^ 2 := by
      field_simp [ne_of_gt ha_pos]
      ring
    linarith

/-- Probability-space `L^1`–`L^2` Cauchy–Schwarz / Jensen inequality: `(∫ Z ∂μ)^2 ≤ ∫ Z^2 ∂μ`. -/
lemma sq_integral_le_integral_sq {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {Z : Ω → ℝ} (hZ : Integrable Z μ)
    (hZ2 : Integrable (fun ω => (Z ω) ^ 2) μ) :
    (∫ ω, Z ω ∂μ) ^ 2 ≤ ∫ ω, (Z ω) ^ 2 ∂μ := by
  have h1 : Integrable (fun _ : Ω => (1 : ℝ) ^ 2) μ := integrable_const _
  have hZ1 : Integrable (fun ω => Z ω * 1) μ := by simpa using hZ
  have hcs := integral_cauchy_schwarz_sq μ hZ2 h1 hZ1
  have hint1 : ∫ _ : Ω, (1 : ℝ) ^ 2 ∂μ = 1 := by
    simp [integral_const, probReal_univ]
  simpa [hint1] using hcs

/-- **Theorem 30.7(ii) Upper Bound (Stopped Stochastic Riccati Expectation Bound)**:
On any probability space `(Ω, μ)`, for a non-negative process `ε : ℕ → Ω → ℝ`, an antitone event
sequence `A_{n+1} ⊆ A_n` (`{τ > n}`), and non-escape event `A_∞ ⊆ ⋂_n A_n`, if
`∫ (ε_{n+1} 1_{A_{n+1}}) dμ ≤ ∫ ((ε_n - α ε_n^2) 1_{A_n}) dμ` (`α > 0`), then for all `n ∈ ℕ`:
`∫ ε_n 1_{A_∞} dμ ≤ ∫ ε_n 1_{A_n} dμ ≤ 1 / (ε_0⁻¹ + α n)`. -/
theorem stochastic_riccati_stopped_upper_bound {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {ε : ℕ → Ω → ℝ} (hε_nonneg : ∀ n ω, 0 ≤ ε n ω)
    {A : ℕ → Set Ω} (_hA_anti : ∀ n, A (n + 1) ⊆ A n)
    {A_inf : Set Ω} (hA_inf_sub : ∀ n, A_inf ⊆ A n)
    {ε0 α : ℝ} (hε0_pos : 0 < ε0) (hα : 0 < α)
    (h_init : ∫ ω, (A 0).indicator (ε 0) ω ∂μ ≤ ε0)
    (hint_A : ∀ n, Integrable ((A n).indicator (ε n)) μ)
    (hint_A2 : ∀ n, Integrable ((A n).indicator (fun ω => (ε n ω) ^ 2)) μ)
    (hint_inf : ∀ n, Integrable (A_inf.indicator (ε n)) μ)
    (h_rec : ∀ n,
      ∫ ω, (A (n + 1)).indicator (ε (n + 1)) ω ∂μ ≤
        ∫ ω, (A n).indicator (fun ω => ε n ω - α * (ε n ω) ^ 2) ω ∂μ) :
    ∀ n : ℕ,
      ∫ ω, A_inf.indicator (ε n) ω ∂μ ≤ ∫ ω, (A n).indicator (ε n) ω ∂μ ∧
        ∫ ω, (A n).indicator (ε n) ω ∂μ ≤ 1 / (ε0⁻¹ + α * (n : ℝ)) := by
  let Z : ℕ → Ω → ℝ := fun n ω => (A n).indicator (ε n) ω
  let z : ℕ → ℝ := fun n => ∫ ω, Z n ω ∂μ
  have hZ_nonneg : ∀ n ω, 0 ≤ Z n ω := fun n ω =>
    Set.indicator_nonneg (fun ω' _ => hε_nonneg n ω') ω
  have hz_nonneg : ∀ n, 0 ≤ z n := fun n => integral_nonneg (hZ_nonneg n)
  have hZ_sq : ∀ n ω, (Z n ω) ^ 2 = (A n).indicator (fun ω' => (ε n ω') ^ 2) ω := by
    intro n ω
    dsimp only [Z]
    by_cases hω : ω ∈ A n
    · simp [Set.indicator_of_mem hω]
    · simp [Set.indicator_of_notMem hω]
  have h_ind_split : ∀ n,
      (A n).indicator (fun ω => ε n ω - α * (ε n ω) ^ 2) =
        fun ω => Z n ω - α * (Z n ω) ^ 2 := by
    intro n
    funext ω
    rw [hZ_sq n ω]
    dsimp only [Z]
    by_cases hω : ω ∈ A n
    · simp [Set.indicator_of_mem hω]
    · simp [Set.indicator_of_notMem hω]
  have hz_step : ∀ n, z (n + 1) ≤ z n - α * (z n) ^ 2 := by
    intro n
    have hZ2_int : Integrable (fun ω => (Z n ω) ^ 2) μ := by
      have heq : (fun ω => (Z n ω) ^ 2) = (A n).indicator (fun ω => (ε n ω) ^ 2) := by
        funext ω; exact hZ_sq n ω
      rw [heq]
      exact hint_A2 n
    have hcs : (z n) ^ 2 ≤ ∫ ω, (Z n ω) ^ 2 ∂μ :=
      sq_integral_le_integral_sq μ (hint_A n) hZ2_int
    have hr := h_rec n
    rw [h_ind_split n, integral_sub (hint_A n) (hZ2_int.const_mul α),
      integral_const_mul] at hr
    dsimp only [z, Z] at hr hcs ⊢
    nlinarith [hα, hcs, hr]
  have hz_bound : ∀ n, z n ≤ 1 / (ε0⁻¹ + α * (n : ℝ)) := by
    rcases eq_or_lt_of_le (hz_nonneg 0) with hz0_eq | hz0_pos
    · have hz_all_zero : ∀ n, z n = 0 := by
        intro n
        induction n with
        | zero => exact hz0_eq.symm
        | succ k ih =>
          have hle := hz_step k
          rw [ih] at hle
          have hge := hz_nonneg (k + 1)
          nlinarith
      intro n
      rw [hz_all_zero n]
      have hden : 0 < ε0⁻¹ + α * (n : ℝ) := by
        have h1 : 0 < ε0⁻¹ := inv_pos.mpr hε0_pos
        have h2 : 0 ≤ α * (n : ℝ) := by positivity
        linarith
      exact div_nonneg zero_le_one (le_of_lt hden)
    · have h_ric := discrete_riccati_upper_bound hz0_pos hα
        (fun n => ⟨hz_nonneg (n + 1), hz_step n⟩)
      intro n
      have h_inv_le : ε0⁻¹ ≤ (z 0)⁻¹ :=
        (inv_le_inv₀ hε0_pos hz0_pos).mpr h_init
      have hden_pos : 0 < ε0⁻¹ + α * (n : ℝ) := by
        have h1 : 0 < ε0⁻¹ := inv_pos.mpr hε0_pos
        have h2 : 0 ≤ α * (n : ℝ) := by positivity
        linarith
      exact le_trans (h_ric n)
        (one_div_le_one_div_of_le hden_pos (by linarith))
  intro n
  refine ⟨?_, hz_bound n⟩
  refine integral_mono (hint_inf n) (hint_A n) (fun ω => ?_)
  exact Set.indicator_le_indicator_of_subset (hA_inf_sub n) (fun ω' => hε_nonneg n ω') ω

/-- **Theorem 30.7(ii) Matching Lower Bound (Reciprocal Expectation + Cauchy–Schwarz)**:
On `[IsProbabilityMeasure μ]`, if `ε_n > 0` on `A_∞` and `∫_{A_∞} ε_n⁻¹ dμ ≤ ε_0⁻¹ + β n`, then
`((μ A_∞).toReal)^2 / (ε_0⁻¹ + β n) ≤ ∫ ε_n 1_{A_∞} dμ`. -/
theorem stochastic_reciprocal_matching_lower_bound {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {ε_n : Ω → ℝ} {A_inf : Set Ω} (hA_inf_meas : MeasurableSet A_inf)
    (hε_pos : ∀ ω ∈ A_inf, 0 < ε_n ω)
    {ε0 β : ℝ} {n : ℕ} (hden_pos : 0 < ε0⁻¹ + β * (n : ℝ))
    (hint_ε : Integrable (A_inf.indicator ε_n) μ)
    (hint_inv : IntegrableOn (fun ω => (ε_n ω)⁻¹) A_inf μ)
    (h_rec_inv : ∫ ω in A_inf, (ε_n ω)⁻¹ ∂μ ≤ ε0⁻¹ + β * (n : ℝ)) :
    ((μ A_inf).toReal) ^ 2 / (ε0⁻¹ + β * (n : ℝ)) ≤ ∫ ω, A_inf.indicator ε_n ω ∂μ := by
  let f : Ω → ℝ := A_inf.indicator (fun ω => Real.sqrt (ε_n ω))
  let g : Ω → ℝ := A_inf.indicator (fun ω => (Real.sqrt (ε_n ω))⁻¹)
  have hf2_eq : (fun ω => (f ω) ^ 2) = A_inf.indicator ε_n := by
    funext ω
    dsimp only [f]
    by_cases hω : ω ∈ A_inf
    · simp only [Set.indicator_of_mem hω]
      exact Real.sq_sqrt (le_of_lt (hε_pos ω hω))
    · simp [Set.indicator_of_notMem hω]
  have hg2_eq : (fun ω => (g ω) ^ 2) = A_inf.indicator (fun ω => (ε_n ω)⁻¹) := by
    funext ω
    dsimp only [g]
    by_cases hω : ω ∈ A_inf
    · simp only [Set.indicator_of_mem hω, inv_pow]
      rw [Real.sq_sqrt (le_of_lt (hε_pos ω hω))]
    · simp [Set.indicator_of_notMem hω]
  have hfg_eq : (fun ω => f ω * g ω) = A_inf.indicator (fun _ => (1 : ℝ)) := by
    funext ω
    dsimp only [f, g]
    by_cases hω : ω ∈ A_inf
    · simp only [Set.indicator_of_mem hω]
      have hs_ne : Real.sqrt (ε_n ω) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hε_pos ω hω))
      exact mul_inv_cancel₀ hs_ne
    · simp [Set.indicator_of_notMem hω]
  have hf2_int : Integrable (fun ω => (f ω) ^ 2) μ := by
    rw [hf2_eq]; exact hint_ε
  have hg2_int : Integrable (fun ω => (g ω) ^ 2) μ := by
    rw [hg2_eq]
    exact (integrable_indicator_iff hA_inf_meas).mpr hint_inv
  have hfg_int : Integrable (fun ω => f ω * g ω) μ := by
    rw [hfg_eq]
    exact (integrable_const (1 : ℝ)).indicator hA_inf_meas
  have hcs := integral_cauchy_schwarz_sq μ hf2_int hg2_int hfg_int
  rw [hf2_eq, hg2_eq, hfg_eq] at hcs
  rw [integral_indicator_const (1 : ℝ) hA_inf_meas, smul_eq_mul, mul_one, measureReal_def] at hcs
  rw [integral_indicator (f := fun ω => (ε_n ω)⁻¹) hA_inf_meas] at hcs
  have hε_int_nonneg : 0 ≤ ∫ ω, A_inf.indicator ε_n ω ∂μ :=
    integral_nonneg (fun ω => Set.indicator_nonneg (fun ω' hω' => le_of_lt (hε_pos ω' hω')) ω)
  rw [div_le_iff₀ hden_pos]
  calc
    ((μ A_inf).toReal) ^ 2
        ≤ (∫ ω, A_inf.indicator ε_n ω ∂μ) * (∫ ω in A_inf, (ε_n ω)⁻¹ ∂μ) := hcs
    _ ≤ (∫ ω, A_inf.indicator ε_n ω ∂μ) * (ε0⁻¹ + β * (n : ℝ)) :=
        mul_le_mul_of_nonneg_left h_rec_inv hε_int_nonneg

/-- **Theorem 30.7 (Core Positive Master Theorem I: Sample-Std Non-Asymptotic Two-Sided
`Θ(1 / (η √(G - 1) n))` Stochastic Expectation Sandwich)**:
Combines the stopped supermartingale-Riccati upper bound and the reciprocal Cauchy–Schwarz lower
bound into the full non-asymptotic two-sided envelope:
`((μ A_∞).toReal)^2 / (ε_0⁻¹ + β n) ≤ ∫ ε_n 1_{A_∞} dμ ≤ ∫ ε_n 1_{A_n} dμ ≤ 1 / (ε_0⁻¹ + α n)`. -/
theorem sample_std_two_sided_stochastic_envelope {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    {ε : ℕ → Ω → ℝ} (hε_nonneg : ∀ n ω, 0 ≤ ε n ω)
    {A : ℕ → Set Ω} (hA_anti : ∀ n, A (n + 1) ⊆ A n)
    {A_inf : Set Ω} (hA_inf_meas : MeasurableSet A_inf) (hA_inf_sub : ∀ n, A_inf ⊆ A n)
    (hε_pos_inf : ∀ n, ∀ ω ∈ A_inf, 0 < ε n ω)
    {ε0 α β : ℝ} (hε0_pos : 0 < ε0) (hα : 0 < α) (hβ : 0 ≤ β)
    (h_init : ∫ ω, (A 0).indicator (ε 0) ω ∂μ ≤ ε0)
    (hint_A : ∀ n, Integrable ((A n).indicator (ε n)) μ)
    (hint_A2 : ∀ n, Integrable ((A n).indicator (fun ω => (ε n ω) ^ 2)) μ)
    (hint_inf : ∀ n, Integrable (A_inf.indicator (ε n)) μ)
    (hint_inv : ∀ n, IntegrableOn (fun ω => (ε n ω)⁻¹) A_inf μ)
    (h_rec_upper : ∀ n,
      ∫ ω, (A (n + 1)).indicator (ε (n + 1)) ω ∂μ ≤
        ∫ ω, (A n).indicator (fun ω => ε n ω - α * (ε n ω) ^ 2) ω ∂μ)
    (h_rec_lower : ∀ n, ∫ ω in A_inf, (ε n ω)⁻¹ ∂μ ≤ ε0⁻¹ + β * (n : ℝ)) :
    ∀ n : ℕ,
      ((μ A_inf).toReal) ^ 2 / (ε0⁻¹ + β * (n : ℝ)) ≤ ∫ ω, A_inf.indicator (ε n) ω ∂μ ∧
        ∫ ω, A_inf.indicator (ε n) ω ∂μ ≤ ∫ ω, (A n).indicator (ε n) ω ∂μ ∧
        ∫ ω, (A n).indicator (ε n) ω ∂μ ≤ 1 / (ε0⁻¹ + α * (n : ℝ)) := by
  have h_up := stochastic_riccati_stopped_upper_bound μ hε_nonneg hA_anti hA_inf_sub
    hε0_pos hα h_init hint_A hint_A2 hint_inf h_rec_upper
  intro n
  have hden_β : 0 < ε0⁻¹ + β * (n : ℝ) := by
    have h1 : 0 < ε0⁻¹ := inv_pos.mpr hε0_pos
    have h2 : 0 ≤ β * (n : ℝ) := by positivity
    linarith
  have h_low := stochastic_reciprocal_matching_lower_bound μ hA_inf_meas (hε_pos_inf n)
    hden_β (hint_inf n) (hint_inv n) (h_rec_lower n)
  exact ⟨h_low, (h_up n).1, (h_up n).2⟩


/-!
## Part 4: Core Positive Master Theorem II — Decaying Step-Size `(P)` `β★ = 1/2` Unification,
Tsybakov Sublinear Power-Law Spectrum & Global Sample-Std SGD Stationary Convergence
(`proof/30` Theorems 30.8–30.11)
-/

/-- Antitone property of `x ↦ x^z` on `(0, ∞)` for non-positive real exponent `z ≤ 0`. -/
lemma rpow_le_rpow_of_nonpos_exp {x y z : ℝ} (hx : 0 < x) (hxy : x ≤ y) (hz : z ≤ 0) :
    y ^ z ≤ x ^ z := by
  have hy : 0 < y := lt_of_lt_of_le hx hxy
  have h_pos_pow : x ^ (-z) ≤ y ^ (-z) :=
    Real.rpow_le_rpow (le_of_lt hx) hxy (by linarith)
  have h_inv : (y ^ (-z))⁻¹ ≤ (x ^ (-z))⁻¹ :=
    (inv_le_inv₀ (Real.rpow_pos_of_pos hy (-z)) (Real.rpow_pos_of_pos hx (-z))).mpr h_pos_pow
  rw [← Real.rpow_neg (le_of_lt hy), ← Real.rpow_neg (le_of_lt hx), neg_neg] at h_inv
  exact h_inv

/-- Elementary convexity tangent inequality for `t ↦ t^{-r}` (`r ≥ 0`, `t > 0`):
`1 - r (t - 1) ≤ t^{-r}`, proved directly from `log t ≤ t - 1` and `1 + x ≤ exp x`. -/
lemma rpow_neg_ge_one_sub_mul {r t : ℝ} (hr : 0 ≤ r) (ht : 0 < t) :
    1 - r * (t - 1) ≤ t ^ (-r) := by
  have hlog_le : Real.log t ≤ t - 1 := by
    have h := Real.add_one_le_exp (Real.log t)
    rw [Real.exp_log ht] at h
    linarith
  have hmul : -r * (t - 1) ≤ -r * Real.log t := by nlinarith
  have hexp := Real.add_one_le_exp (-r * Real.log t)
  rw [Real.rpow_def_of_pos ht (-r)]
  have hcomm : Real.log t * (-r) = -r * Real.log t := by ring
  rw [hcomm]
  linarith

/-- Two-point tangent inequality for `x ↦ x^{-r}` (`r ≥ 0`, `x, y > 0`):
`x^{-r} - r x^{-(r + 1)} (y - x) ≤ y^{-r}`. -/
lemma rpow_neg_tangent {r x y : ℝ} (hr : 0 ≤ r) (hx : 0 < x) (hy : 0 < y) :
    x ^ (-r) - r * x ^ (-(r + 1)) * (y - x) ≤ y ^ (-r) := by
  have h_ratio := rpow_neg_ge_one_sub_mul hr (div_pos hy hx)
  have h_rpow_div : (y / x) ^ (-r) = y ^ (-r) / x ^ (-r) :=
    Real.div_rpow (le_of_lt hy) (le_of_lt hx) (-r)
  rw [h_rpow_div] at h_ratio
  have hxr_pos : 0 < x ^ (-r) := Real.rpow_pos_of_pos hx (-r)
  have hmul := mul_le_mul_of_nonneg_left h_ratio (le_of_lt hxr_pos)
  have hrhs : x ^ (-r) * (y ^ (-r) / x ^ (-r)) = y ^ (-r) :=
    mul_div_cancel₀ _ (ne_of_gt hxr_pos)
  have hlhs :
      x ^ (-r) * (1 - r * (y / x - 1)) = x ^ (-r) - r * x ^ (-(r + 1)) * (y - x) := by
    have hx_split : x ^ (-(r + 1)) = x ^ (-r) * x⁻¹ := by
      have hexp : -(r + 1) = -r + (-1 : ℝ) := by ring
      rw [hexp, Real.rpow_add hx, Real.rpow_neg_one]
    rw [hx_split]
    field_simp [ne_of_gt hx]
  rwa [hlhs, hrhs] at hmul

/-- Two-point concavity tangent / weighted AM-GM inequality for `t ↦ t^s` (`s ∈ [0, 1]`, `t > 0`):
`t^s ≤ 1 + s (t - 1)`, proved strictly via `log u ≤ u - 1`. -/
lemma rpow_le_one_add_mul {s t : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (ht : 0 < t) :
    t ^ s ≤ 1 + s * (t - 1) := by
  set z := (1 - s) + s * t
  have hz_pos : 0 < z := by
    rcases eq_or_lt_of_le hs0 with rfl | hs_pos
    · dsimp only [z]; norm_num
    · have h1 : 0 ≤ 1 - s := by linarith
      have h2 : 0 < s * t := mul_pos hs_pos ht
      dsimp only [z]; linarith
  have hu1 : Real.log (1 / z) ≤ 1 / z - 1 := by
    have h := Real.add_one_le_exp (Real.log (1 / z))
    rw [Real.exp_log (div_pos zero_lt_one hz_pos)] at h
    linarith
  have hu2 : Real.log (t / z) ≤ t / z - 1 := by
    have h := Real.add_one_le_exp (Real.log (t / z))
    rw [Real.exp_log (div_pos ht hz_pos)] at h
    linarith
  rw [Real.log_div one_ne_zero (ne_of_gt hz_pos), Real.log_one, zero_sub] at hu1
  rw [Real.log_div (ne_of_gt ht) (ne_of_gt hz_pos)] at hu2
  have hm1 : (1 - s) * (-Real.log z) ≤ (1 - s) * (1 / z - 1) :=
    mul_le_mul_of_nonneg_left hu1 (by linarith)
  have hm2 : s * (Real.log t - Real.log z) ≤ s * (t / z - 1) :=
    mul_le_mul_of_nonneg_left hu2 hs0
  have hsum : s * Real.log t - Real.log z ≤ 0 := by
    have h_rhs : (1 - s) * (1 / z - 1) + s * (t / z - 1) = 0 := by
      have hz_def : (1 - s) + s * t = z := rfl
      field_simp [ne_of_gt hz_pos]
      linarith
    linarith
  have hexp : Real.exp (Real.log t * s) ≤ Real.exp (Real.log z) := by
    refine Real.exp_le_exp.mpr ?_
    linarith
  rw [← Real.rpow_def_of_pos ht s, Real.exp_log hz_pos] at hexp
  have hz_eq : z = 1 + s * (t - 1) := by dsimp only [z]; ring
  rwa [hz_eq] at hexp

/-- **Theorem 30.8 Exponent Extremum Theorem**:
For all `β ∈ (0, 1)`, `0 < min(2 β, 2(1 - β)) ≤ 1`, and equality `min(2 β, 2(1 - β)) = 1`
holds **if and only if** `β = 1 / 2` (establishing `Θ(n^{-1})` as the optimal decaying-step `(P)`
convergence rate, matching constant-step Sample-Std `(S)`). -/
theorem decay_exponent_le_one_and_eq_iff {β : ℝ} (hβ0 : 0 < β) (hβ1 : β < 1) :
    0 < min (2 * β) (2 * (1 - β)) ∧
      min (2 * β) (2 * (1 - β)) ≤ 1 ∧
      (min (2 * β) (2 * (1 - β)) = 1 ↔ β = 1 / 2) := by
  refine ⟨lt_min (by linarith) (by linarith), ?_, ?_⟩
  · by_cases h : β ≤ 1 / 2
    · exact le_trans (min_le_left _ _) (by linarith)
    · exact le_trans (min_le_right _ _) (by linarith)
  · constructor
    · intro heq
      have h1 : 1 ≤ 2 * β := by
        calc
          (1 : ℝ) = min (2 * β) (2 * (1 - β)) := heq.symm
          _ ≤ 2 * β := min_le_left _ _
      have h2 : 1 ≤ 2 * (1 - β) := by
        calc
          (1 : ℝ) = min (2 * β) (2 * (1 - β)) := heq.symm
          _ ≤ 2 * (1 - β) := min_le_right _ _
      linarith
    · intro hβ
      rw [hβ]
      have h1 : (2 : ℝ) * (1 / 2) = 1 := by norm_num
      have h2 : (2 : ℝ) * (1 - 1 / 2) = 1 := by norm_num
      rw [h1, h2]
      exact min_self (1 : ℝ)

/-- **Theorem 30.8(a) Inductive Envelope Lemma (Polynomial Decay Rate for Population-Std `(P)`)**:
Let `β ∈ (0, 1)`, `γ = min(2 β, 2(1 - β)) ∈ (0, 1]`, `n_0 ≥ 4`, `η_0 > 0`, and
`η_n = η_0 (n + n_0)^{-β}`. If a non-negative residual expectation sequence `e : ℕ → ℝ` satisfies
`e_{n+1} ≤ e_n - c_1 η_n e_n^{3/2} + c_2 η_n^2 e_n` (`c_1 > 0`, `c_2 ≥ 0`, `c_2 η_n^2 ≤ 1/10`),
then for any envelope constant
`K_★ ≥ max(e_0 n_0^γ, 4 (2 c_2 / c_1)^2 η_0^2, (4 γ / (c_1 η_0))^2)`,
`e_n ≤ K_★ (n + n_0)^{-γ}` holds for every `n ∈ ℕ`. -/
theorem pop_std_decay_polynomial_upper_bound {e : ℕ → ℝ} (he_nonneg : ∀ n, 0 ≤ e n)
    {β η0 c1 c2 K_star : ℝ} {n0 : ℕ}
    (hβ0 : 0 < β) (hβ1 : β < 1) (hn0 : 4 ≤ n0) (hη0 : 0 < η0)
    (hc1 : 0 < c1) (_hc2 : 0 ≤ c2)
    (hstep_small : ∀ n : ℕ, c2 * (η0 * ((n + n0 : ℕ) : ℝ) ^ (-β)) ^ 2 ≤ 1 / 10)
    (h_rec : ∀ n : ℕ,
      let ηn := η0 * ((n + n0 : ℕ) : ℝ) ^ (-β)
      e (n + 1) ≤ e n - c1 * ηn * (e n) ^ ((3 : ℝ) / 2) + c2 * ηn ^ 2 * e n)
    (hK_init : e 0 * (n0 : ℝ) ^ (min (2 * β) (2 * (1 - β))) ≤ K_star)
    (hK_floor : 4 * (2 * c2 / c1) ^ 2 * η0 ^ 2 ≤ K_star)
    (hK_drift : (4 * (min (2 * β) (2 * (1 - β))) / (c1 * η0)) ^ 2 ≤ K_star) :
    ∀ n : ℕ, e n ≤ K_star * ((n + n0 : ℕ) : ℝ) ^ (-min (2 * β) (2 * (1 - β))) := by
  set γ := min (2 * β) (2 * (1 - β))
  have hγ_bounds := decay_exponent_le_one_and_eq_iff hβ0 hβ1
  have hγ_pos : 0 < γ := hγ_bounds.1
  have hγ_le1 : γ ≤ 1 := hγ_bounds.2.1
  have hK_pos : 0 < K_star :=
    lt_of_lt_of_le (sq_pos_of_pos (div_pos (by positivity) (mul_pos hc1 hη0))) hK_drift
  let B : ℕ → ℝ := fun n => K_star * ((n + n0 : ℕ) : ℝ) ^ (-γ)
  intro n
  induction n with
  | zero =>
    simp only [Nat.zero_add]
    have hn0_pos : (0 : ℝ) < (n0 : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hn0)
    have h_inv : (n0 : ℝ) ^ γ * (n0 : ℝ) ^ (-γ) = 1 := by
      rw [← Real.rpow_add hn0_pos, add_neg_cancel, Real.rpow_zero]
    have hmul := mul_le_mul_of_nonneg_right hK_init (le_of_lt (Real.rpow_pos_of_pos hn0_pos (-γ)))
    rwa [mul_assoc, h_inv, mul_one] at hmul
  | succ n ih =>
    set x : ℝ := ((n + n0 : ℕ) : ℝ)
    have hx_ge4 : (4 : ℝ) ≤ x := by
      dsimp only [x]
      have h4 : 4 ≤ n + n0 := le_trans hn0 (Nat.le_add_left n0 n)
      exact_mod_cast h4
    have hx_pos : 0 < x := by linarith
    have hx1_pos : 0 < x + 1 := by linarith
    have hB_succ_eq : B (n + 1) = K_star * (x + 1) ^ (-γ) := by
      dsimp only [B, x]
      have hcast : ((n + 1 + n0 : ℕ) : ℝ) = ((n + n0 : ℕ) : ℝ) + 1 := by push_cast; ring
      rw [hcast]
    have hB_ratio : (4 / 5 : ℝ) * B n ≤ B (n + 1) := by
      have h_ratio_le : ((x + 1) / x) ^ γ ≤ 5 / 4 := by
        have h1 : 1 ≤ (x + 1) / x := by
          rw [one_le_div hx_pos]; linarith
        have h2 : (x + 1) / x ≤ 5 / 4 := by
          rw [div_le_iff₀ hx_pos]; linarith
        calc
          ((x + 1) / x) ^ γ ≤ ((x + 1) / x) ^ (1 : ℝ) :=
            Real.rpow_le_rpow_of_exponent_le h1 hγ_le1
          _ = (x + 1) / x := Real.rpow_one _
          _ ≤ 5 / 4 := h2
      have h_inv_ge : (4 / 5 : ℝ) ≤ (x / (x + 1)) ^ γ := by
        have h_prod : ((x + 1) / x) ^ γ * (x / (x + 1)) ^ γ = 1 := by
          rw [← Real.mul_rpow (by positivity) (by positivity)]
          have hcancel : (x + 1) / x * (x / (x + 1)) = 1 := by
            field_simp [ne_of_gt hx_pos, ne_of_gt hx1_pos]
          rw [hcancel, Real.one_rpow]
        rw [div_le_iff₀ (by norm_num)]
        calc
          (4 : ℝ) = 4 * (((x + 1) / x) ^ γ * (x / (x + 1)) ^ γ) := by rw [h_prod, mul_one]
          _ ≤ 4 * ((5 / 4) * (x / (x + 1)) ^ γ) := by
              refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
              exact mul_le_mul_of_nonneg_right h_ratio_le (by positivity)
          _ = (x / (x + 1)) ^ γ * 5 := by ring
      rw [hB_succ_eq]
      have hBn_eq : B n = K_star * x ^ (-γ) := rfl
      rw [hBn_eq]
      have h_xpow : (x + 1) ^ (-γ) = x ^ (-γ) * (x / (x + 1)) ^ γ := by
        rw [Real.rpow_neg (le_of_lt hx1_pos), Real.rpow_neg (le_of_lt hx_pos),
          Real.div_rpow (le_of_lt hx_pos) (le_of_lt hx1_pos)]
        field_simp [ne_of_gt (Real.rpow_pos_of_pos hx_pos γ),
          ne_of_gt (Real.rpow_pos_of_pos hx1_pos γ)]
      rw [h_xpow]
      have hKx_pos : 0 < K_star * x ^ (-γ) := mul_pos hK_pos (Real.rpow_pos_of_pos hx_pos (-γ))
      nlinarith
    set ηn := η0 * x ^ (-β)
    have hηn_pos : 0 < ηn := mul_pos hη0 (Real.rpow_pos_of_pos hx_pos (-β))
    have hBn_pos : 0 < B n := mul_pos hK_pos (Real.rpow_pos_of_pos hx_pos (-γ))
    by_cases hcase_le : e n ≤ (7 / 10 : ℝ) * B n
    · have hrec_n := h_rec n
      dsimp only at hrec_n
      have h_nonneg_drift : 0 ≤ c1 * ηn * (e n) ^ ((3 : ℝ) / 2) :=
        mul_nonneg (mul_nonneg (le_of_lt hc1) (le_of_lt hηn_pos))
          (Real.rpow_nonneg (he_nonneg n) _)
      have h_c2 : c2 * ηn ^ 2 * e n ≤ (1 / 10 : ℝ) * e n :=
        mul_le_mul_of_nonneg_right (hstep_small n) (he_nonneg n)
      have he_succ : e (n + 1) ≤ (11 / 10 : ℝ) * e n := by linarith
      change e (n + 1) ≤ B (n + 1)
      linarith
    · have hcase : (7 / 10 : ℝ) * B n < e n := lt_of_not_ge hcase_le
      have hen_pos : 0 < e n := lt_trans (by positivity) hcase
      have hsqrt_en_eq : (e n) ^ ((3 : ℝ) / 2) = e n * Real.sqrt (e n) := by
        rw [Real.sqrt_eq_rpow]
        have h1 : e n * (e n) ^ (1 / 2 : ℝ) = (e n) ^ (1 : ℝ) * (e n) ^ (1 / 2 : ℝ) := by
          rw [Real.rpow_one]
        rw [h1, ← Real.rpow_add hen_pos]
        norm_num
      have h_above_floor : (2 * c2 / c1) * ηn ≤ Real.sqrt (e n) := by
        have hγ_le_2β : γ ≤ 2 * β := min_le_left _ _
        have hx_pow_le : x ^ (-2 * β) ≤ x ^ (-γ) :=
          Real.rpow_le_rpow_of_exponent_le (by linarith) (by linarith)
        have hf_le : (2 * c2 / c1) ^ 2 * ηn ^ 2 ≤ (1 / 4 : ℝ) * B n := by
          have hη_sq : ηn ^ 2 = η0 ^ 2 * x ^ (-2 * β) := by
            dsimp only [ηn]
            rw [mul_pow, ← Real.rpow_natCast (x ^ (-β)) 2, ← Real.rpow_mul (le_of_lt hx_pos)]
            push_cast; ring_nf
          rw [hη_sq]
          calc
            (2 * c2 / c1) ^ 2 * (η0 ^ 2 * x ^ (-2 * β))
                = ((2 * c2 / c1) ^ 2 * η0 ^ 2) * x ^ (-2 * β) := by ring
            _ ≤ ((1 / 4 : ℝ) * K_star) * x ^ (-2 * β) := by
                refine mul_le_mul_of_nonneg_right ?_ (by positivity)
                linarith
            _ ≤ ((1 / 4 : ℝ) * K_star) * x ^ (-γ) :=
                mul_le_mul_of_nonneg_left hx_pow_le (by positivity)
            _ = (1 / 4 : ℝ) * B n := by dsimp only [B]; ring
        have h_sq_le : ((2 * c2 / c1) * ηn) ^ 2 ≤ e n := by
          have h1 : ((2 * c2 / c1) * ηn) ^ 2 = (2 * c2 / c1) ^ 2 * ηn ^ 2 := by ring
          linarith
        calc
          (2 * c2 / c1) * ηn ≤ Real.sqrt (((2 * c2 / c1) * ηn) ^ 2) :=
            le_abs_self _ |>.trans (by rw [Real.sqrt_sq_eq_abs])
          _ ≤ Real.sqrt (e n) := Real.sqrt_le_sqrt h_sq_le
      have h_noise_dom : c2 * ηn ^ 2 * e n ≤ (1 / 2 : ℝ) * c1 * ηn * (e n) ^ ((3 : ℝ) / 2) := by
        rw [hsqrt_en_eq]
        have hmul := mul_le_mul_of_nonneg_left h_above_floor
          (show 0 ≤ (1 / 2 : ℝ) * c1 * ηn * e n by positivity)
        have hsimp : ((1 / 2 : ℝ) * c1 * ηn * e n) * ((2 * c2 / c1) * ηn) =
            c2 * ηn ^ 2 * e n := by
          field_simp [ne_of_gt hc1]
        linarith
      have he_decr : e (n + 1) ≤ e n - (1 / 2 : ℝ) * c1 * ηn * (e n) ^ ((3 : ℝ) / 2) := by
        have hrec_n := h_rec n
        dsimp only at hrec_n
        linarith
      by_cases hsub_le : e n ≤ B (n + 1)
      · have hpos_d : 0 ≤ (1 / 2 : ℝ) * c1 * ηn * (e n) ^ ((3 : ℝ) / 2) := by positivity
        change e (n + 1) ≤ B (n + 1)
        linarith
      · have hsub : B (n + 1) < e n := lt_of_not_ge hsub_le
        have h_en32 : (1 / 2 : ℝ) * (B n) ^ ((3 : ℝ) / 2) ≤ (e n) ^ ((3 : ℝ) / 2) := by
          have h1 : ((4 / 5 : ℝ) * B n) ^ ((3 : ℝ) / 2) ≤ (e n) ^ ((3 : ℝ) / 2) :=
            Real.rpow_le_rpow (by positivity) (le_trans hB_ratio (le_of_lt hsub)) (by norm_num)
          rw [Real.mul_rpow (by norm_num) (le_of_lt hBn_pos)] at h1
          have h45 : (1 / 2 : ℝ) ≤ (4 / 5 : ℝ) ^ ((3 : ℝ) / 2) := by
            have hsq : (1 / 2 : ℝ) ^ (2 : ℕ) ≤ ((4 / 5 : ℝ) ^ ((3 : ℝ) / 2)) ^ (2 : ℕ) := by
              rw [← Real.rpow_natCast ((4 / 5 : ℝ) ^ _), ← Real.rpow_mul (by norm_num)]
              norm_num
            rw [sq, sq] at hsq
            exact nonneg_le_nonneg_of_sq_le_sq (by positivity) hsq
          exact le_trans (mul_le_mul_of_nonneg_right h45 (by positivity)) h1
        have hexp_le : -(γ + 1) ≤ -(β + (3 / 2 : ℝ) * γ) := by
          have hγ_le_21β : γ ≤ 2 * (1 - β) := min_le_right _ _
          linarith
        have hBn_32 :
            ηn * (B n) ^ ((3 : ℝ) / 2) =
              η0 * K_star ^ ((3 : ℝ) / 2) * x ^ (-(β + (3 / 2 : ℝ) * γ)) := by
          dsimp only [ηn, B]
          rw [Real.mul_rpow (le_of_lt hK_pos) (by positivity),
            ← Real.rpow_mul (le_of_lt hx_pos)]
          have hcombine :
              x ^ (-β) * x ^ (-γ * ((3 : ℝ) / 2)) = x ^ (-(β + (3 / 2 : ℝ) * γ)) := by
            rw [← Real.rpow_add hx_pos]
            congr 1; ring
          calc
            η0 * x ^ (-β) * (K_star ^ ((3 : ℝ) / 2) * x ^ (-γ * ((3 : ℝ) / 2)))
                = η0 * K_star ^ ((3 : ℝ) / 2) * (x ^ (-β) * x ^ (-γ * ((3 : ℝ) / 2))) := by ring
            _ = η0 * K_star ^ ((3 : ℝ) / 2) * x ^ (-(β + (3 / 2 : ℝ) * γ)) := by rw [hcombine]
        have hx_exp : x ^ (-(γ + 1)) ≤ x ^ (-(β + (3 / 2 : ℝ) * γ)) :=
          Real.rpow_le_rpow_of_exponent_le (by linarith) hexp_le
        have hK_32 : (4 * γ / (c1 * η0)) * K_star ≤ K_star ^ ((3 : ℝ) / 2) := by
          have hsqrtK : 4 * γ / (c1 * η0) ≤ Real.sqrt K_star := by
            calc
              4 * γ / (c1 * η0) = Real.sqrt ((4 * γ / (c1 * η0)) ^ 2) :=
                (Real.sqrt_sq (by positivity)).symm
              _ ≤ Real.sqrt K_star := Real.sqrt_le_sqrt hK_drift
          have h32_eq : K_star ^ ((3 : ℝ) / 2) = Real.sqrt K_star * K_star := by
            rw [Real.sqrt_eq_rpow]
            have h1 : (K_star ^ (1 / 2 : ℝ)) * K_star =
                K_star ^ (1 / 2 : ℝ) * K_star ^ (1 : ℝ) := by rw [Real.rpow_one]
            rw [h1, ← Real.rpow_add hK_pos]
            norm_num
          rw [h32_eq]
          exact mul_le_mul_of_nonneg_right hsqrtK (le_of_lt hK_pos)
        have hB_diff : B n - B (n + 1) ≤ γ * K_star * x ^ (-(γ + 1)) := by
          have htan := rpow_neg_tangent (le_of_lt hγ_pos) hx_pos hx1_pos
          have hsub1 : (x + 1) - x = 1 := by ring
          rw [hsub1, mul_one] at htan
          have hmul := mul_le_mul_of_nonneg_left htan (le_of_lt hK_pos)
          rw [hB_succ_eq]
          have hBn_eq : B n = K_star * x ^ (-γ) := rfl
          rw [hBn_eq]
          linarith
        have h_drift_ge :
            γ * K_star * x ^ (-(γ + 1)) ≤ (1 / 4 : ℝ) * c1 * ηn * (B n) ^ ((3 : ℝ) / 2) := by
          calc
            γ * K_star * x ^ (-(γ + 1))
                = (1 / 4 : ℝ) * c1 * η0 * ((4 * γ / (c1 * η0)) * K_star) * x ^ (-(γ + 1)) := by
                  field_simp [ne_of_gt hc1, ne_of_gt hη0]
            _ ≤ (1 / 4 : ℝ) * c1 * η0 * K_star ^ ((3 : ℝ) / 2) * x ^ (-(γ + 1)) := by
                  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
                  exact mul_le_mul_of_nonneg_left hK_32 (by positivity)
            _ ≤ (1 / 4 : ℝ) * c1 * η0 * K_star ^ ((3 : ℝ) / 2) *
                  x ^ (-(β + (3 / 2 : ℝ) * γ)) :=
                  mul_le_mul_of_nonneg_left hx_exp (by positivity)
            _ = (1 / 4 : ℝ) * c1 * (ηn * (B n) ^ ((3 : ℝ) / 2)) := by
                  rw [hBn_32]; ring
            _ = (1 / 4 : ℝ) * c1 * ηn * (B n) ^ ((3 : ℝ) / 2) := by ring
        have h_step_final :
            (1 / 4 : ℝ) * c1 * ηn * (B n) ^ ((3 : ℝ) / 2) ≤
              (1 / 2 : ℝ) * c1 * ηn * (e n) ^ ((3 : ℝ) / 2) := by
          have hpos_c : 0 ≤ (1 / 2 : ℝ) * c1 * ηn := by positivity
          have hm := mul_le_mul_of_nonneg_left h_en32 hpos_c
          linarith
        have hBn_le : e n ≤ B n := ih
        change e (n + 1) ≤ B (n + 1)
        linarith

/-- Telescoping upper bound for decaying step sizes `∑_{k=0}^{n-1} (k + n_0)^{-β}`
(`β ∈ (0, 1)`, `n_0 ≥ 1`, `proof/30` Theorem 30.8(b)):
`∑_{k=0}^{n-1} (k + n_0)^{-β} ≤ ((n + n_0)^{1 - β} - n_0^{1 - β}) / (1 - β) + 1`. -/
lemma decay_stepsize_sum_upper_bound {β : ℝ} (hβ0 : 0 < β) (hβ1 : β < 1)
    {n0 : ℕ} (hn0 : 1 ≤ n0) (n : ℕ) :
    ∑ k ∈ Finset.range n, ((k + n0 : ℕ) : ℝ) ^ (-β) ≤
      ((((n + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β)) + 1 := by
  have h1β_pos : 0 < 1 - β := by linarith
  have h1β_le1 : 1 - β ≤ 1 := by linarith
  have h_term : ∀ x : ℝ, 2 ≤ x →
      x ^ (-β) ≤ (x ^ (1 - β) - (x - 1) ^ (1 - β)) / (1 - β) := by
    intro x hx
    have hx_pos : 0 < x := by linarith
    have hx1_pos : 0 < x - 1 := by linarith
    have h_amgm := rpow_le_one_add_mul (le_of_lt h1β_pos) h1β_le1 (div_pos hx1_pos hx_pos)
    rw [Real.div_rpow (le_of_lt hx1_pos) (le_of_lt hx_pos)] at h_amgm
    have hsub : (x - 1) / x - 1 = -(1 / x) := by field_simp [ne_of_gt hx_pos]; ring
    rw [hsub] at h_amgm
    have hx_1β_pos : 0 < x ^ (1 - β) := Real.rpow_pos_of_pos hx_pos (1 - β)
    have hmul := mul_le_mul_of_nonneg_left h_amgm (le_of_lt hx_1β_pos)
    have hlhs : x ^ (1 - β) * ((x - 1) ^ (1 - β) / x ^ (1 - β)) = (x - 1) ^ (1 - β) :=
      mul_div_cancel₀ _ (ne_of_gt hx_1β_pos)
    have hrhs : x ^ (1 - β) * (1 + (1 - β) * -(1 / x)) = x ^ (1 - β) - (1 - β) * x ^ (-β) := by
      have hx_pow : x ^ (1 - β) * (1 / x) = x ^ (-β) := by
        rw [one_div, ← Real.rpow_neg_one, ← Real.rpow_add hx_pos]
        congr 1; ring
      calc
        x ^ (1 - β) * (1 + (1 - β) * -(1 / x))
            = x ^ (1 - β) - (1 - β) * (x ^ (1 - β) * (1 / x)) := by ring
        _ = x ^ (1 - β) - (1 - β) * x ^ (-β) := by rw [hx_pow]
    rw [hlhs, hrhs] at hmul
    rw [le_div_iff₀ h1β_pos]
    linarith
  have h_tail : ∀ M : ℕ,
      ∑ k ∈ Finset.range M, ((k + 1 + n0 : ℕ) : ℝ) ^ (-β) ≤
        (((M + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β) := by
    intro M
    induction M with
    | zero => simp
    | succ j ihj =>
      rw [Finset.sum_range_succ]
      set y : ℝ := ((j + 1 + n0 : ℕ) : ℝ)
      have hy2 : (2 : ℝ) ≤ y := by
        dsimp only [y]
        have h2 : 2 ≤ j + 1 + n0 := by omega
        exact_mod_cast h2
      have hj_term := h_term y hy2
      have hy_m1 : y - 1 = ((j + n0 : ℕ) : ℝ) := by dsimp only [y]; push_cast; ring
      rw [hy_m1] at hj_term
      dsimp only [y] at hj_term
      calc
        (∑ k ∈ Finset.range j, ((k + 1 + n0 : ℕ) : ℝ) ^ (-β)) +
            ((j + 1 + n0 : ℕ) : ℝ) ^ (-β)
            ≤ (((j + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β) +
                (((j + 1 + n0 : ℕ) : ℝ) ^ (1 - β) - ((j + n0 : ℕ) : ℝ) ^ (1 - β)) /
                  (1 - β) := add_le_add ihj hj_term
        _ = (((j + 1 + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β) := by ring
  cases n with
  | zero =>
    simp
  | succ M =>
    rw [Finset.sum_range_succ' (fun k => ((k + n0 : ℕ) : ℝ) ^ (-β)) M]
    simp only [Nat.zero_add]
    have hn0_ge1 : (1 : ℝ) ≤ (n0 : ℝ) := by exact_mod_cast hn0
    have h0_le1 : (n0 : ℝ) ^ (-β) ≤ 1 := by
      calc
        (n0 : ℝ) ^ (-β) ≤ (n0 : ℝ) ^ (0 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le hn0_ge1 (by linarith)
        _ = 1 := Real.rpow_zero _
    have hM_tail := h_tail M
    have h_mono_end :
        (((M + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β) ≤
          (((M + 1 + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β) := by
      refine div_le_div_of_nonneg_right (sub_le_sub_right ?_ _) (le_of_lt h1β_pos)
      refine Real.rpow_le_rpow (by positivity) ?_ (le_of_lt h1β_pos)
      exact_mod_cast (by omega : M + n0 ≤ M + 1 + n0)
    linarith

/-- **Theorem 30.8(b) Cumulative Step-Size `Ω((n + n_0)^{-2(1 - β)})` Lower Bound**:
If `u_k` (representing `E[ε̄_k^{-1/2}]` or `e_k^{-1/2}`) satisfies `u_k ≥ e_k^{-1/2}` and
`u_{k+1} ≤ u_k + C_up η_k` with `η_k = η_0 (k + n_0)^{-β}` (`β ∈ (0, 1)`, `n_0 ≥ 1`), then
`e_n ≥ (u_0 + C_up η_0 (((n + n_0)^{1-β} - n_0^{1-β}) / (1 - β) + 1))^{-2}`. -/
theorem pop_std_decay_cumulative_lower_bound {e u : ℕ → ℝ}
    (he_pos : ∀ n, 0 < e n)
    {β η0 C_up : ℝ} {n0 : ℕ} (hβ0 : 0 < β) (hβ1 : β < 1) (hn0 : 1 ≤ n0)
    (hη0 : 0 < η0) (hCup : 0 < C_up) (_hu0 : 0 < u 0)
    (h_jensen : ∀ n, (e n) ^ (-(1 / 2 : ℝ)) ≤ u n)
    (h_step : ∀ k : ℕ, u (k + 1) ≤ u k + C_up * (η0 * ((k + n0 : ℕ) : ℝ) ^ (-β))) :
    ∀ n : ℕ,
      (u 0 + C_up * η0 *
        (((((n + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β)) + 1)) ^ (-2 : ℝ) ≤
          e n := by
  have hu_tel : ∀ n : ℕ,
      u n ≤ u 0 + C_up * η0 * ∑ k ∈ Finset.range n, ((k + n0 : ℕ) : ℝ) ^ (-β) := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      rw [Finset.sum_range_succ]
      have hk := h_step k
      linarith
  intro n
  have hsum := decay_stepsize_sum_upper_bound hβ0 hβ1 hn0 n
  set U_bound :=
    u 0 + C_up * η0 * (((((n + n0 : ℕ) : ℝ) ^ (1 - β) - (n0 : ℝ) ^ (1 - β)) / (1 - β)) + 1)
  have h_inv_sqrt : (e n) ^ (-(1 / 2 : ℝ)) ≤ U_bound := by
    calc
      (e n) ^ (-(1 / 2 : ℝ)) ≤ u n := h_jensen n
      _ ≤ u 0 + C_up * η0 * ∑ k ∈ Finset.range n, ((k + n0 : ℕ) : ℝ) ^ (-β) := hu_tel n
      _ ≤ U_bound := by
          dsimp only [U_bound]
          have hmul := mul_le_mul_of_nonneg_left hsum (show 0 ≤ C_up * η0 by positivity)
          linarith
  have h_pos_lhs : 0 < (e n) ^ (-(1 / 2 : ℝ)) := Real.rpow_pos_of_pos (he_pos n) _
  have h_rpow := rpow_le_rpow_of_nonpos_exp h_pos_lhs h_inv_sqrt (by norm_num : (-2 : ℝ) ≤ 0)
  have h_cancel : ((e n) ^ (-(1 / 2 : ℝ))) ^ (-2 : ℝ) = e n := by
    rw [← Real.rpow_mul (le_of_lt (he_pos n))]
    norm_num
  rwa [h_cancel] at h_rpow

/-- **General Power-Riccati Reciprocal Lemma (`proof/30` Theorem 30.9 Core Engine)**:
For any `r > 0` and `α > 0`, if a positive sequence `z : ℕ → ℝ` satisfies
`z_{n+1} ≤ z_n (1 - α z_n^r)` (equivalently `z_{n+1} ≤ z_n - α z_n^{1 + r}`), then:
1. `(z n)^{-r} + r α ≤ (z (n + 1))^{-r}` for all `n ∈ ℕ`;
2. `z n ≤ ((z 0)^{-r} + r α n)^{-1/r}` for all `n ∈ ℕ`. -/
theorem power_riccati_upper_bound {z : ℕ → ℝ} {r α : ℝ}
    (hr : 0 < r) (hα : 0 < α) (hz_pos : ∀ n, 0 < z n)
    (hstep : ∀ n : ℕ, z (n + 1) ≤ z n * (1 - α * (z n) ^ r)) :
    (∀ n : ℕ, (z n) ^ (-r) + r * α ≤ (z (n + 1)) ^ (-r)) ∧
      (∀ n : ℕ, z n ≤ ((z 0) ^ (-r) + r * α * (n : ℝ)) ^ (-1 / r)) := by
  have h_one_step : ∀ n : ℕ, (z n) ^ (-r) + r * α ≤ (z (n + 1)) ^ (-r) := by
    intro n
    have hzn := hz_pos n
    have hz_succ := hz_pos (n + 1)
    have htan := rpow_neg_tangent (le_of_lt hr) hzn hz_succ
    have hdiff : z (n + 1) - z n ≤ -α * (z n) ^ (r + 1) := by
      have hs := hstep n
      have hpow : z n * (z n) ^ r = (z n) ^ (r + 1) := by
        calc
          z n * (z n) ^ r = (z n) ^ (1 : ℝ) * (z n) ^ r := by rw [Real.rpow_one]
          _ = (z n) ^ (r + 1) := by rw [← Real.rpow_add hzn, add_comm]
      have hexp_mul : z n * (1 - α * (z n) ^ r) = z n - α * (z n * (z n) ^ r) := by ring
      rw [hpow] at hexp_mul
      linarith
    have h_prod_cancel : (z n) ^ (-(r + 1)) * (z n) ^ (r + 1) = 1 := by
      rw [← Real.rpow_add hzn, neg_add_cancel, Real.rpow_zero]
    have h_neg_term :
        r * α ≤ -(r * (z n) ^ (-(r + 1)) * (z (n + 1) - z n)) := by
      have hpos_fac : 0 < r * (z n) ^ (-(r + 1)) :=
        mul_pos hr (Real.rpow_pos_of_pos hzn _)
      have hm := mul_le_mul_of_nonneg_left hdiff (le_of_lt hpos_fac)
      have hrhs : (r * (z n) ^ (-(r + 1))) * (-α * (z n) ^ (r + 1)) =
          -(r * α * ((z n) ^ (-(r + 1)) * (z n) ^ (r + 1))) := by ring
      rw [hrhs, h_prod_cancel, mul_one] at hm
      linarith
    linarith
  refine ⟨h_one_step, ?_⟩
  have h_ind : ∀ n : ℕ, (z 0) ^ (-r) + r * α * (n : ℝ) ≤ (z n) ^ (-r) := by
    intro n
    induction n with
    | zero => simp
    | succ k ih =>
      have hk := h_one_step k
      push_cast
      linarith
  intro n
  have hbase_pos : 0 < (z 0) ^ (-r) + r * α * (n : ℝ) := by
    have h0 : 0 < (z 0) ^ (-r) := Real.rpow_pos_of_pos (hz_pos 0) (-r)
    have h1 : 0 ≤ r * α * (n : ℝ) := by positivity
    linarith
  have hneg_inv : -1 / r ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by norm_num) (le_of_lt hr)
  have hpow_le := rpow_le_rpow_of_nonpos_exp hbase_pos (h_ind n) hneg_inv
  have hcancel : ((z n) ^ (-r)) ^ (-1 / r) = z n := by
    rw [← Real.rpow_mul (le_of_lt (hz_pos n))]
    have hexp : -r * (-1 / r) = 1 := by field_simp [ne_of_gt hr]
    rw [hexp, Real.rpow_one]
  rwa [hcancel] at hpow_le

/-- **Theorem 30.9(c) (Infinite-Context Gapless Tsybakov Margin Tail `O(n^{-ν/(ν+2)})` Rate)**:
For any Tsybakov margin tail exponent `ν > 0` (`γ_min = 0`, `F_γ(u) asymp u^ν`), where average
residual `z_n = E[ε̄_n] > 0` obeys `z_{n+1} ≤ z_n - c z_n^{(2 ν + 2) / ν}` (`r = (ν + 2) / ν`,
`1 + r = (2 ν + 2) / ν`), `z_n` converges non-asymptotically at sublinear power-law rate:
`z_n ≤ (z_0^{-(ν + 2)/ν} + ((ν + 2)/ν) c n)^{-ν / (ν + 2)}`. -/
theorem tsybakov_tail_sublinear_rate {z : ℕ → ℝ} {ν c : ℝ}
    (hν : 0 < ν) (hc : 0 < c) (hz_pos : ∀ n, 0 < z n)
    (hstep : ∀ n : ℕ, z (n + 1) ≤ z n - c * (z n) ^ ((2 * ν + 2) / ν)) :
    ∀ n : ℕ,
      z n ≤ ((z 0) ^ (-((ν + 2) / ν)) + ((ν + 2) / ν) * c * (n : ℝ)) ^ (-(ν / (ν + 2))) := by
  set r := (ν + 2) / ν
  have hr_pos : 0 < r := by dsimp only [r]; positivity
  have hstep_fac : ∀ n : ℕ, z (n + 1) ≤ z n * (1 - c * (z n) ^ r) := by
    intro n
    have h1 : z n * (z n) ^ r = (z n) ^ ((2 * ν + 2) / ν) := by
      calc
        z n * (z n) ^ r = (z n) ^ (1 : ℝ) * (z n) ^ r := by rw [Real.rpow_one]
        _ = (z n) ^ (1 + r) := (Real.rpow_add (hz_pos n) 1 r).symm
        _ = (z n) ^ ((2 * ν + 2) / ν) := by
            congr 1; dsimp only [r]; field_simp [ne_of_gt hν]; ring
    have hexp_mul : z n * (1 - c * (z n) ^ r) = z n - c * (z n * (z n) ^ r) := by ring
    rw [h1] at hexp_mul
    linarith [hstep n]
  have hbound := (power_riccati_upper_bound hr_pos hc hz_pos hstep_fac).2
  intro n
  have hexp : -1 / r = -(ν / (ν + 2)) := by
    dsimp only [r]
    field_simp [ne_of_gt hν, show ν + 2 ≠ 0 by linarith]
  simpa [r, hexp] using hbound n

/-- Companion specialization of `power_riccati_upper_bound` at `r = 2 / ν`
(`z_{n+1} ≤ z_n - c z_n^{1 + 2/ν} ⟹ z_n ≤ (z_0^{-2/ν} + (2/ν) c n)^{-ν/2}`). -/
theorem tsybakov_tail_two_div_nu_rate {z : ℕ → ℝ} {ν c : ℝ}
    (hν : 0 < ν) (hc : 0 < c) (hz_pos : ∀ n, 0 < z n)
    (hstep : ∀ n : ℕ, z (n + 1) ≤ z n - c * (z n) ^ (1 + 2 / ν)) :
    ∀ n : ℕ,
      z n ≤ ((z 0) ^ (-(2 / ν)) + (2 / ν) * c * (n : ℝ)) ^ (-(ν / 2)) := by
  set r := 2 / ν
  have hr_pos : 0 < r := div_pos zero_lt_two hν
  have hstep_fac : ∀ n : ℕ, z (n + 1) ≤ z n * (1 - c * (z n) ^ r) := by
    intro n
    have h1 : z n * (z n) ^ r = (z n) ^ (1 + 2 / ν) := by
      calc
        z n * (z n) ^ r = (z n) ^ (1 : ℝ) * (z n) ^ r := by rw [Real.rpow_one]
        _ = (z n) ^ (1 + 2 / ν) := (Real.rpow_add (hz_pos n) 1 (2 / ν)).symm
    have hexp_mul : z n * (1 - c * (z n) ^ r) = z n - c * (z n * (z n) ^ r) := by ring
    rw [h1] at hexp_mul
    have hs : z (n + 1) ≤ z n - c * (z n) ^ (1 + 2 / ν) := hstep n
    linarith
  have hbound := (power_riccati_upper_bound hr_pos hc hz_pos hstep_fac).2
  intro n
  have hexp : -1 / r = -(ν / 2) := by
    dsimp only [r]; field_simp [ne_of_gt hν]
  simpa [r, hexp] using hbound n

/-- **Lemma 30.10 Part 1 (Exact Rational Fraction Decomposition for `σ_min`-Free `O(1/G)` Bias)**:
For any `s + δ ≠ 0`, `σ + δ ≠ 0`, and `σ ≠ 0`:
`1 / (s + δ) - 1 / (σ + δ) = -(s^2 - σ^2) / (2 σ (σ + δ)^2) + ((s - σ)^2 (s + 2 σ + δ)) / (2 σ (σ + δ)^2 (s + δ))`. -/
theorem sample_std_bias_rational_decomposition {s σ δ : ℝ}
    (hσ : σ ≠ 0) (hσδ : σ + δ ≠ 0) (hsδ : s + δ ≠ 0) :
    1 / (s + δ) - 1 / (σ + δ) =
      -(s ^ 2 - σ ^ 2) / (2 * σ * (σ + δ) ^ 2) +
        ((s - σ) ^ 2 * (s + 2 * σ + δ)) / (2 * σ * (σ + δ) ^ 2 * (s + δ)) := by
  field_simp [hσ, hσδ, hsδ]
  ring

/-- **Lemma 30.10 Part 2 (`σ_min`-Free Uniform Kernel Bounds)**:
For all `s ≥ 0`, `σ > 0`, and `δ > 0`, the singular denominators in the rational decomposition
cancel uniformly independently of `σ → 0`:
`σ / (σ + δ)^2 ≤ 1 / (4 δ)` and `(s + 2 σ + δ) / ((σ + δ) (s + δ)) ≤ 2 / δ`. -/
lemma sample_std_bias_kernel_bounds {s σ δ : ℝ} (hs : 0 ≤ s) (hσ : 0 < σ) (hδ : 0 < δ) :
    σ / (σ + δ) ^ 2 ≤ 1 / (4 * δ) ∧
      (s + 2 * σ + δ) / ((σ + δ) * (s + δ)) ≤ 2 / δ := by
  have hσδ : 0 < σ + δ := by linarith
  have hsδ : 0 < s + δ := by linarith
  constructor
  · rw [div_le_div_iff₀ (sq_pos_of_pos hσδ) (by positivity)]
    have hsq : 0 ≤ (σ - δ) ^ 2 := sq_nonneg (σ - δ)
    linarith
  · rw [div_le_div_iff₀ (mul_pos hσδ hsδ) hδ]
    nlinarith

/-- **Theorem 30.11 Part 1 (Effective Drift Lower Bound for `G ≥ G_crit`)**:
When `G ≥ 2` and `C_rel / G ≤ c_safe / 8`, if
`inner_grad_F ≥ κ_G c_safe grad_norm_sq` and
`|inner_grad_b| ≤ (C_rel / G) grad_norm_sq + (√p_+ C_bias / G) √grad_norm_sq`,
then `inner_grad_F + inner_grad_b ≥ (1 / 2) κ_G c_safe grad_norm_sq - (p_+ C_bias^2) / (κ_G c_safe G^2)`. -/
lemma sample_std_effective_drift_lower_bound {G : ℕ} (hG : 2 ≤ G)
    {c_safe C_rel p_plus C_bias grad_norm_sq inner_grad_F inner_grad_b : ℝ}
    (hc_safe : 0 < c_safe) (hp_plus : 0 < p_plus) (hgrad : 0 ≤ grad_norm_sq)
    (hG_crit : C_rel / (G : ℝ) ≤ c_safe / 8)
    (hF : kappaG G * c_safe * grad_norm_sq ≤ inner_grad_F)
    (hb : |inner_grad_b| ≤ (C_rel / (G : ℝ)) * grad_norm_sq +
      (Real.sqrt p_plus * C_bias / (G : ℝ)) * Real.sqrt grad_norm_sq) :
    (1 / 2) * kappaG G * c_safe * grad_norm_sq -
      (p_plus * C_bias ^ 2) / (kappaG G * c_safe * (G : ℝ) ^ 2) ≤
        inner_grad_F + inner_grad_b := by
  have hκ_ge_half : (1 / 2 : ℝ) ≤ kappaG G := by
    unfold kappaG
    have hG2 : (2 : ℝ) ≤ (G : ℝ) := by exact_mod_cast hG
    have hdiv : 1 / (G : ℝ) ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hG2
    linarith
  have hκ_pos : 0 < kappaG G := lt_of_lt_of_le (by norm_num) hκ_ge_half
  have hα_pos : 0 < kappaG G * c_safe := mul_pos hκ_pos hc_safe
  have h_young :
      (Real.sqrt p_plus * C_bias / (G : ℝ)) * Real.sqrt grad_norm_sq ≤
        (kappaG G * c_safe / 4) * grad_norm_sq +
          (p_plus * C_bias ^ 2) / (kappaG G * c_safe * (G : ℝ) ^ 2) := by
    set α := kappaG G * c_safe
    set u := Real.sqrt grad_norm_sq
    set v := Real.sqrt p_plus * C_bias / (G : ℝ)
    have hu2 : u ^ 2 = grad_norm_sq := Real.sq_sqrt hgrad
    have hv2 : v ^ 2 = p_plus * C_bias ^ 2 / (G : ℝ) ^ 2 := by
      dsimp only [v]
      rw [div_pow, mul_pow, Real.sq_sqrt (le_of_lt hp_plus)]
    have hsq_nonneg : 0 ≤ ((α / 2) * u - v) ^ 2 := sq_nonneg _
    have h_div := div_nonneg hsq_nonneg (le_of_lt hα_pos)
    have hexp :
        ((α / 2) * u - v) ^ 2 / α = (α / 4) * u ^ 2 + v ^ 2 / α - v * u := by
      field_simp [ne_of_gt hα_pos]
      ring
    rw [hexp, hu2, hv2] at h_div
    have hv_div : (p_plus * C_bias ^ 2 / (G : ℝ) ^ 2) / α =
        (p_plus * C_bias ^ 2) / (α * (G : ℝ) ^ 2) := by
      rw [div_div, mul_comm ((G : ℝ) ^ 2) α]
    rw [hv_div] at h_div
    linarith
  have h_rel_le : C_rel / (G : ℝ) ≤ (kappaG G * c_safe) / 4 := by
    calc
      C_rel / (G : ℝ) ≤ c_safe / 8 := hG_crit
      _ = ((1 / 2 : ℝ) * c_safe) / 4 := by ring
      _ ≤ (kappaG G * c_safe) / 4 := by
          have hm := mul_le_mul_of_nonneg_right hκ_ge_half (le_of_lt hc_safe)
          linarith
  have h_rel_mul : (C_rel / (G : ℝ)) * grad_norm_sq ≤ ((kappaG G * c_safe) / 4) * grad_norm_sq :=
    mul_le_mul_of_nonneg_right h_rel_le hgrad
  have hb_low : -((C_rel / (G : ℝ)) * grad_norm_sq +
      (Real.sqrt p_plus * C_bias / (G : ℝ)) * Real.sqrt grad_norm_sq) ≤ inner_grad_b :=
    (abs_le.mp hb).1
  linarith

/-- **Theorem 30.11 (Global Infinite-Context Minibatch Sample-Std SGD Non-Asymptotic
Stationary Convergence Bound)**:
Under `L_J`-smoothness, preconditioner bounds `0 < p_+`, safety margin `c_safe > 0`, direction
growth `C_δ > 0`, critical group size `G ≥ 2` (`C_rel / G ≤ c_safe / 8`), and explicit step size
`η = min(κ_G c_safe / (4 L_J C_δ^2), √(Δ_0 B / (L_J p_+^2 B_S^2 N)))`, the `N`-step average
expected squared gradient norm obeys the `|Q|, |A_q|`-independent three-term telescoping bound:
`O(1 / N) + O(1 / √(N B)) + O(1 / G^2)`. -/
theorem sample_std_sgd_stationary_convergence
    {G B N : ℕ} (hG : 2 ≤ G) (hB : 1 ≤ B) (hN : 1 ≤ N)
    {L_J c_safe C_δ p_plus B_S C_bias Δ_0 J_star : ℝ}
    (hL : 0 < L_J) (hc_safe : 0 < c_safe) (hCδ : 0 < C_δ)
    (hp_plus : 0 < p_plus) (hBS : 0 < B_S) (_hCbias : 0 ≤ C_bias) (hΔ0_pos : 0 < Δ_0)
    {E_J E_grad_sq : ℕ → ℝ}
    (h_init_gap : J_star - E_J 0 ≤ Δ_0)
    (h_upper_J : E_J N ≤ J_star)
    (hgrad_nonneg : ∀ n, 0 ≤ E_grad_sq n)
    (h_ascent :
      let η := min ((kappaG G * c_safe) / (4 * L_J * C_δ ^ 2))
        (Real.sqrt ((Δ_0 * (B : ℝ)) / (L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ))))
      ∀ n ∈ Finset.range N,
        E_J (n + 1) - E_J n ≥
          η * ((1 / 2) * kappaG G * c_safe - L_J * C_δ ^ 2 * η) * E_grad_sq n -
            (L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2 -
            η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
              L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2) :
    (1 / (N : ℝ)) * ∑ n ∈ Finset.range N, E_grad_sq n ≤
      (16 * L_J * C_δ ^ 2 * Δ_0) / ((kappaG G) ^ 2 * c_safe ^ 2 * (N : ℝ)) +
        (8 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
          (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) +
        (((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
          (p_plus ^ 2 * C_bias ^ 2) / (C_δ ^ 2)) / (G : ℝ) ^ 2) := by
  have hκ_pos : 0 < kappaG G := kappaG_pos hG
  have hB_pos : (0 : ℝ) < (B : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hB)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hG_pos : (0 : ℝ) < (G : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by norm_num) hG)
  set η1 := (kappaG G * c_safe) / (4 * L_J * C_δ ^ 2)
  set η2 := Real.sqrt ((Δ_0 * (B : ℝ)) / (L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ)))
  set η := min η1 η2
  have hη1_pos : 0 < η1 := by dsimp only [η1]; positivity
  have hη2_pos : 0 < η2 := by
    dsimp only [η2]
    exact Real.sqrt_pos.mpr (by positivity)
  have hη_pos : 0 < η := lt_min hη1_pos hη2_pos
  have hη_le1 : η ≤ η1 := min_le_left _ _
  have hη_le2 : η ≤ η2 := min_le_right _ _
  have hLη_le : L_J * C_δ ^ 2 * η ≤ (1 / 4 : ℝ) * kappaG G * c_safe := by
    have hden : 0 < 4 * L_J * C_δ ^ 2 := by positivity
    have hm := (le_div_iff₀ hden).mp hη_le1
    linarith
  have h_each : ∀ n ∈ Finset.range N,
      ((1 / 4 : ℝ) * kappaG G * c_safe * η) * E_grad_sq n ≤
        (E_J (n + 1) - E_J n) +
          (L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2 +
          η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
            L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2 := by
    intro n hn
    have hasc := h_ascent n hn
    change E_J (n + 1) - E_J n ≥
      η * ((1 / 2) * kappaG G * c_safe - L_J * C_δ ^ 2 * η) * E_grad_sq n -
        (L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2 -
        η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
          L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2 at hasc
    have hcoeff :
        (1 / 4 : ℝ) * kappaG G * c_safe * η ≤
          η * ((1 / 2) * kappaG G * c_safe - L_J * C_δ ^ 2 * η) := by
      nlinarith [hη_pos, hLη_le]
    have hmul := mul_le_mul_of_nonneg_right hcoeff (hgrad_nonneg n)
    linarith
  have h_tel : ∑ n ∈ Finset.range N, (E_J (n + 1) - E_J n) = E_J N - E_J 0 :=
    Finset.sum_range_sub E_J N
  have h_sum_le := Finset.sum_le_sum h_each
  rw [← Finset.mul_sum] at h_sum_le
  have h_rhs_sum :
      ∑ n ∈ Finset.range N,
        ((E_J (n + 1) - E_J n) +
          (L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2 +
          η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
            L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2)
        = (E_J N - E_J 0) +
            (N : ℝ) * ((L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2) +
            (N : ℝ) * (η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
              L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2) := by
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, h_tel,
      Finset.sum_const, Finset.sum_const, Finset.card_range, nsmul_eq_mul, nsmul_eq_mul]
  rw [h_rhs_sum] at h_sum_le
  have h_gap_le : E_J N - E_J 0 ≤ Δ_0 := by linarith
  have h_div_pos : 0 < (1 / 4 : ℝ) * kappaG G * c_safe * η * (N : ℝ) := by positivity
  have h_avg_bound :
      (1 / (N : ℝ)) * ∑ n ∈ Finset.range N, E_grad_sq n ≤
        (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η) +
          (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η) / (kappaG G * c_safe * (B : ℝ)) +
          (((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
            (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (kappaG G * c_safe)) / (G : ℝ) ^ 2) := by
    have h_check :
        ((1 / 4 : ℝ) * kappaG G * c_safe * η * (N : ℝ)) *
          ((1 / (N : ℝ)) * ∑ n ∈ Finset.range N, E_grad_sq n) ≤
        ((1 / 4 : ℝ) * kappaG G * c_safe * η * (N : ℝ)) *
          ((4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η) +
            (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η) / (kappaG G * c_safe * (B : ℝ)) +
            (((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
              (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (kappaG G * c_safe)) / (G : ℝ) ^ 2)) := by
      have hlhs_eq :
          ((1 / 4 : ℝ) * kappaG G * c_safe * η * (N : ℝ)) *
            ((1 / (N : ℝ)) * ∑ n ∈ Finset.range N, E_grad_sq n) =
              ((1 / 4 : ℝ) * kappaG G * c_safe * η) * ∑ n ∈ Finset.range N, E_grad_sq n := by
        field_simp [ne_of_gt hN_pos]
      have hrhs_eq :
          ((1 / 4 : ℝ) * kappaG G * c_safe * η * (N : ℝ)) *
            ((4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η) +
              (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η) / (kappaG G * c_safe * (B : ℝ)) +
              (((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
                (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (kappaG G * c_safe)) / (G : ℝ) ^ 2))
            = Δ_0 +
                (N : ℝ) * ((L_J * p_plus ^ 2 * B_S ^ 2) / (2 * (B : ℝ)) * η ^ 2) +
                (N : ℝ) * (η * ((p_plus * C_bias ^ 2) / (kappaG G * c_safe) +
                  L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (G : ℝ) ^ 2) := by
        field_simp [ne_of_gt hκ_pos, ne_of_gt hc_safe, ne_of_gt hN_pos,
          ne_of_gt hη_pos, ne_of_gt hB_pos, ne_of_gt hG_pos]
        ring
      rw [hlhs_eq, hrhs_eq]
      linarith [h_sum_le, h_gap_le]
    exact le_of_mul_le_mul_left h_check h_div_pos
  have h_inv_η : 1 / η ≤ 1 / η1 + 1 / η2 := by
    rcases le_total η1 η2 with hle | hle
    · have h_eq : η = η1 := min_eq_left hle
      rw [h_eq]
      have hpos2 : 0 ≤ 1 / η2 := by positivity
      linarith
    · have h_eq : η = η2 := min_eq_right hle
      rw [h_eq]
      have hpos1 : 0 ≤ 1 / η1 := by positivity
      linarith
  have h_sqrt_η2_inv :
      1 / η2 = (p_plus * B_S * Real.sqrt (L_J * (N : ℝ))) / Real.sqrt (Δ_0 * (B : ℝ)) := by
    dsimp only [η2]
    rw [Real.sqrt_div (by positivity), one_div_div]
    have hsq_p : Real.sqrt (L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ)) =
        p_plus * B_S * Real.sqrt (L_J * (N : ℝ)) := by
      have h_eq : L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ) =
          (p_plus * B_S) ^ 2 * (L_J * (N : ℝ)) := by ring
      rw [h_eq, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
    rw [hsq_p]
  have h_term1_2 :
      (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η) +
          (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η) / (kappaG G * c_safe * (B : ℝ))
        ≤ (16 * L_J * C_δ ^ 2 * Δ_0) / ((kappaG G) ^ 2 * c_safe ^ 2 * (N : ℝ)) +
            (8 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
              (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) := by
    have h_partA :
        (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η1) =
          (16 * L_J * C_δ ^ 2 * Δ_0) / ((kappaG G) ^ 2 * c_safe ^ 2 * (N : ℝ)) := by
      dsimp only [η1]
      field_simp [ne_of_gt hκ_pos, ne_of_gt hc_safe, ne_of_gt hN_pos,
        ne_of_gt hL, ne_of_gt hCδ]
      ring
    have h_partB :
        (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η2) =
          (4 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) := by
      rw [h_sqrt_η2_inv, Real.sqrt_mul (le_of_lt hL), Real.sqrt_mul (le_of_lt hL),
        Real.sqrt_mul (le_of_lt hΔ0_pos), Real.sqrt_mul (le_of_lt hN_pos)]
      have hsN_ne : Real.sqrt (N : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hN_pos)
      have hsB_ne : Real.sqrt (B : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hB_pos)
      have hsΔ_ne : Real.sqrt Δ_0 ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hΔ0_pos)
      field_simp [ne_of_gt hκ_pos, ne_of_gt hc_safe, ne_of_gt hN_pos, hsN_ne, hsB_ne, hsΔ_ne]
      rw [Real.sq_sqrt (le_of_lt hN_pos), Real.sq_sqrt (le_of_lt hΔ0_pos)]
      ring
    have h_partC :
        (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η2) / (kappaG G * c_safe * (B : ℝ)) =
          (2 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) := by
      dsimp only [η2]
      rw [Real.sqrt_div (by positivity)]
      have hsq_p : Real.sqrt (L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ)) =
          p_plus * B_S * (Real.sqrt L_J * Real.sqrt (N : ℝ)) := by
        have h_eq : L_J * p_plus ^ 2 * B_S ^ 2 * (N : ℝ) =
            (p_plus * B_S) ^ 2 * (L_J * (N : ℝ)) := by ring
        rw [h_eq, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity),
          Real.sqrt_mul (le_of_lt hL)]
      rw [hsq_p, Real.sqrt_mul (le_of_lt hΔ0_pos), Real.sqrt_mul (le_of_lt hL),
        Real.sqrt_mul (le_of_lt hN_pos)]
      have hsL_ne : Real.sqrt L_J ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hL)
      have hsN_ne : Real.sqrt (N : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hN_pos)
      have hsB_ne : Real.sqrt (B : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hB_pos)
      field_simp [ne_of_gt hκ_pos, ne_of_gt hc_safe, ne_of_gt hB_pos,
        ne_of_gt hp_plus, ne_of_gt hBS, hsL_ne, hsN_ne, hsB_ne]
      rw [Real.sq_sqrt (le_of_lt hB_pos), Real.sq_sqrt (le_of_lt hL)]
    have hm1 :
        (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η) ≤
          (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η1) +
            (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) * (1 / η2) := by
      have hc_pos : 0 ≤ (4 * Δ_0) / (kappaG G * c_safe * (N : ℝ)) := by positivity
      have hm := mul_le_mul_of_nonneg_left h_inv_η hc_pos
      linarith only [hm]
    have hm2 :
        (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η) / (kappaG G * c_safe * (B : ℝ)) ≤
          (2 * L_J * p_plus ^ 2 * B_S ^ 2 * η2) / (kappaG G * c_safe * (B : ℝ)) := by
      refine div_le_div_of_nonneg_right ?_ (by positivity)
      exact mul_le_mul_of_nonneg_left hη_le2 (by positivity)
    have h6_le_8 :
        (6 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) ≤
          (8 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) := by
      refine div_le_div_of_nonneg_right ?_ (by positivity)
      have hpos_f : 0 ≤ p_plus * B_S * Real.sqrt (L_J * Δ_0) := by positivity
      linarith only [hpos_f]
    have h42 :
        (4 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) +
          (2 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) =
          (6 * p_plus * B_S * Real.sqrt (L_J * Δ_0)) /
            (kappaG G * c_safe * Real.sqrt ((N : ℝ) * (B : ℝ))) := by ring
    linarith only [h_partA, h_partB, h_partC, hm1, hm2, h6_le_8, h42]
  have h_term3 :
      ((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
          (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (kappaG G * c_safe)) / (G : ℝ) ^ 2 ≤
        ((4 * p_plus * C_bias ^ 2) / ((kappaG G) ^ 2 * c_safe ^ 2) +
          (p_plus ^ 2 * C_bias ^ 2) / (C_δ ^ 2)) / (G : ℝ) ^ 2 := by
    have h_le1 :
        (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η) / (kappaG G * c_safe) ≤
          (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η1) / (kappaG G * c_safe) := by
      refine div_le_div_of_nonneg_right ?_ (by positivity)
      exact mul_le_mul_of_nonneg_left hη_le1 (by positivity)
    have h_eq1 :
        (4 * L_J * p_plus ^ 2 * C_bias ^ 2 * η1) / (kappaG G * c_safe) =
          (p_plus ^ 2 * C_bias ^ 2) / (C_δ ^ 2) := by
      dsimp only [η1]
      field_simp [ne_of_gt hκ_pos, ne_of_gt hc_safe, ne_of_gt hL, ne_of_gt hCδ]
    rw [h_eq1] at h_le1
    refine div_le_div_of_nonneg_right (by linarith only [h_le1]) (by positivity)
  linarith only [h_avg_bound, h_term1_2, h_term3]

end GRPO.StochasticRates

end
