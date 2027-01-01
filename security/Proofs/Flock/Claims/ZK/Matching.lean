module

public import Proofs.Flock.Claims.ZK.Prefix

/-! Matching tapes before the last challenge. The exceptional set is chosen
before the challenges. The injection may depend on the entire fixed list. -/
@[expose] public section
set_option autoImplicit false
namespace Claims.ZKMal
open FlockSoundness.ZK (Responder Strategy run_eq_iff)

/-- One partial injection suffices for both directions of statistical
closeness. Apply the same count to the complementary event. -/
theorem Pr_of_matching {Ω T : Type} [Fintype Ω] [Nonempty Ω] (p q : Ω → T)
    (good : Set Ω) (f : Ω → Ω) (inj : Set.InjOn f good)
    (same : ∀ r ∈ good, q (f r) = p r) (E : T → Prop) :
    |Pr (fun r => E (p r)) - Pr (fun r => E (q r))| ≤ Pr (fun r => r ∉ good) := by
  classical
  have side (A : T → Prop) :
      Pr (fun r => A (p r)) ≤ Pr (fun r => A (q r)) + Pr (fun r => r ∉ good) := by
    rw [Pr_split (fun r => A (p r)) (fun r => r ∈ good)]
    refine add_le_add ?_ (Pr_mono fun _ h => h.2)
    unfold Pr prUniform
    refine div_le_div_of_nonneg_right ?_ (by positivity)
    apply Nat.cast_le.mpr
    apply Finset.card_le_card_of_injOn f
    · intro r hr
      simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and] at hr ⊢
      rw [same r hr.2]
      exact hr.1
    · apply inj.mono
      intro r hr
      simp only [Finset.mem_coe, Finset.mem_filter] at hr
      exact hr.2.2
  have neg := side (fun t => ¬ E t)
  rw [Pr_compl, Pr_compl] at neg
  exact abs_sub_le_iff.mpr ⟨by linarith [side E], by linarith⟩

/-- Against an adaptive responder, use the matching at the answers
to the actual transcript. If two images coincide, their runs coincide,
so the same fixed-answer injection was used for both. -/
theorem match_runs {Ω M C : Type} [Inhabited M] {n : ℕ}
    (P Q : Strategy Ω M C n) (good : Set Ω)
    (matchAt : ∀ a, ∃ f : Ω → Ω, Set.InjOn f good ∧ ∀ r ∈ good, Q.msg (f r) a = P.msg r a)
    (V : Responder M C n) :
    ∃ f : Ω → Ω, Set.InjOn f good ∧ ∀ r ∈ good,
      FlockSoundness.ZK.run Q V (f r) = FlockSoundness.ZK.run P V r := by
  choose f inj eq using matchAt
  let send r := f (V.ans (FlockSoundness.ZK.run P V r)) r
  have same (r) (hr : r ∈ good) : FlockSoundness.ZK.run Q V (send r) = FlockSoundness.ZK.run P V r := by
    apply (run_eq_iff ..).mpr
    unfold send
    rw [eq _ _ hr]
    exact (run_eq_iff ..).mp rfl
  refine ⟨send, ?_, same⟩
  intro r hr s hs h
  have e := (same r hr).symm.trans ((congrArg (FlockSoundness.ZK.run Q V) h).trans (same s hs))
  unfold send at h
  rw [e] at h
  exact inj _ hr hs h

theorem run_matching {Ω M C : Type} [Fintype Ω] [Nonempty Ω] [Inhabited M] {n : ℕ}
    (P Q : Strategy Ω M C n) (good : Set Ω)
    (matchAt : ∀ a, ∃ f : Ω → Ω, Set.InjOn f good ∧ ∀ r ∈ good, Q.msg (f r) a = P.msg r a)
    (V : Responder M C n) (E : (Fin n → M) → Prop) :
    |Pr (fun r => E (FlockSoundness.ZK.run P V r)) - Pr (fun r => E (FlockSoundness.ZK.run Q V r))| ≤ Pr (fun r => r ∉ good) := by
  obtain ⟨send, inj, same⟩ := match_runs P Q good matchAt V
  exact Pr_of_matching _ _ good send inj same E

/-- Exact matching for each fixed challenge vector yields a single permutation
of tapes matching the entire adaptive conversation. -/
theorem run_perm {Ω M C : Type} [Fintype Ω] [Inhabited M] {n : ℕ}
    (P Q : Strategy Ω M C n) (V : Responder M C n)
    (matchAt : ∀ a, ∃ f : Equiv.Perm Ω, ∀ r, Q.msg (f r) a = P.msg r a) :
    ∃ f : Equiv.Perm Ω, ∀ r, FlockSoundness.ZK.run Q V (f r) = FlockSoundness.ZK.run P V r := by
  have fixed : ∀ a, ∃ f : Ω → Ω, Set.InjOn f Set.univ ∧ ∀ r ∈ Set.univ, Q.msg (f r) a = P.msg r a := by
    intro a
    obtain ⟨f, h⟩ := matchAt a
    exact ⟨f, f.injective.injOn, fun r _ => h r⟩
  obtain ⟨f, inj, same⟩ := match_runs P Q Set.univ fixed V
  exact ⟨Equiv.ofBijective f (Finite.injective_iff_bijective.mp (Set.injOn_univ.mp inj)),
    fun r => same r (Set.mem_univ _)⟩

namespace Proto
variable {W : Type}

/-- Pair all replies strictly before the final opening, with one injection
per fixed challenge list. No hypothesis on the last reply is needed. -/
def MatchesBeforeLast (G : Proto W) (H : Msg → Msg) (x : Msg) (w : W) (ν : G.Nonce)
    (good : Set G.Rand) : Prop :=
  ∀ cs : List G.Coin, cs.length = G.K x →
    ∃ f : G.Rand → G.Rand, Set.InjOn f good ∧ ∀ r ∈ good, ∀ j < G.K x,
      ((G.dmsg x ν (f r) (cs.take j)).eval H).1 = ((G.msg x w ν r (cs.take j)).eval H).1

theorem prefixHides_of_matching (G : Proto W) (H : Msg → Msg) (R : Rel W) (δ : Msg → ℝ)
    (matchAt : ∀ x w, R x w → ∀ ν, ∃ good : Set G.Rand,
      Pr (fun r => r ∉ good) ≤ δ x ∧ G.MatchesBeforeLast H x w ν good) :
    G.PrefixHides H R δ := by
  apply G.prefixHides_of_runs
  intro x w rel ν V E
  obtain ⟨good, small, eq⟩ := matchAt x w rel ν
  refine le_trans (run_matching _ _ good ?_ V E) small
  intro a
  let cs := List.ofFn fun k : Fin (G.K x) => G.dec (msgOf (a k.succ))
  obtain ⟨f, inj, same⟩ := eq cs List.length_ofFn
  refine ⟨f, inj, ?_⟩
  intro r hr
  funext i
  have len : (ansHist a i).length = i.val := List.length_ofFn
  have coins : ((ansHist a i).tail.map fun p => G.dec p.2) = cs.take (i.val - 1) := by
    apply List.ext_getElem
    · simp only [List.length_map, List.length_tail, len, List.length_take, cs, List.length_ofFn]
      omega
    · intro j hj hj'
      simp only [ansHist, cs, List.getElem_map, List.getElem_tail, List.getElem_take, List.getElem_ofFn]
      rfl
  simp only [preStrat, pmG]
  cases h : ansHist a i with
  | nil => rfl
  | cons p ops =>
    rw [h, List.length_cons] at len
    rw [h, List.tail_cons] at coins
    rw [strat_eval_cons, strat_eval_cons, coins]
    split
    · exact same r hr _ (by omega)
    · rfl

end Proto
end Claims.ZKMal
