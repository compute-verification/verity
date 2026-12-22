import Proofs.Flock.Chain.RefineDraws
import Proofs.Flock.Chain.Knowledge
import Proofs.Flock.Chain.Code

/-!
# Knowledge soundness at the code: what replaces `CodeRefines`

`CodeRefines` compares two probabilities, which transfers soundness. Knowledge soundness reruns the prover:
the extractor of `Knowledge.lean` reads the outputs of `K` reruns of the game's strategy, and at the code its
reruns are reruns of the code against the code's prover. So the game's play must be read off the code's run,
run by run, on every run, accepted or not.

* **`Simulates run accepts g accepted`**: every prover of the code has a strategy of the game; the code's coins
  `Ω` are the coins of that strategy's play (`Draws`); the play's output at each point of `Ω` is a fixed function
  (`view`, the same for every prover) of the code's transcript there; and the code accepts only where that
  output is accepted. Rerunning the code at `ω` and applying `view` is then rerunning the strategy at `ω`.
  `Simulates.refines` is `CodeRefines` with an empty bad event, so this is a strengthening of it.
* **`knowledge_sound_code`**: from a `Simulates` into one table's compiled game, `Security.KnowledgeSound` of
  the code, over uniform coins and a uniform seed of `K` coin vectors, with the game's error at the simulated
  strategy. The extractor reruns the code on the seed's coins, applies `view`, and answers as the game's does.

`RefineSound.lean`'s strategy is the deployed simulation `Sim`, which is not a `Simulates`: where the decoded
messages do not fit the game it stops following the prover (`Sim.dead`) and plays a strategy whose output is
not read off the code's run. A `Simulates` needs a simulation with no such case.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting Verity Verity.Game

variable {α : Type}

/-- **`K` uniform points of `Ω` give `K` independent plays**, read in order. -/
theorem Draws.mean_runs (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω] (d : Draws g s Ω) :
    ∀ (K : ℕ) (F : List α → ℝ),
      mean (fun ωs : Fin K → Ω => F (List.ofFn fun i => Draws.out g s d (ωs i))) = expectN g s K F
  | 0, F => by simp [expectN, mean]
  | K + 1, F => by
      rw [expectN, ← Draws.mean_out _ g s d]
      simp only [← Draws.mean_runs g s d K]
      rw [← mean_equiv (Fin.consEquiv fun _ => Ω), mean_prod]
      refine mean_congr fun ω => mean_congr fun ωs => ?_
      simp [Fin.consEquiv, List.ofFn_succ]

theorem Game.All.out {p : α → Prop} : ∀ {g : Game α}, Game.All p g → ∀ (s : Strategy g) {Ω : Type}
    (d : Draws g s Ω) (ω : Ω), p (Draws.out g s d ω)
  | .ret _, h, _, _, _, _ => h
  | .send _ _, h, s, _, d, ω => Game.All.out (h s.1) s.2 d ω
  | @Game.coin _ C _ _ k, h, s, Ω, d, ω =>
    let d' : (Ω' : Type) × Fintype Ω' × (Ω ≃ C × Ω') × ((c : C) → Draws (k c) (s c) Ω') := d
    Game.All.out (h (d'.2.2.1 ω).1) (s (d'.2.2.1 ω).1) (d'.2.2.2 (d'.2.2.1 ω).1) (d'.2.2.1 ω).2

/-- **The code's runs are the game's plays**: for the code's run `run P ω` of each prover `P` at coins `ω`, a
strategy of `g` whose play reads `Ω` as its coins and whose output at `ω` is `view` of the code's transcript
there, and the code accepts only where that output is accepted. -/
structure Simulates {Ω T Prover : Type} (run : Prover → Ω → T) (accepts : T → Prop) (g : Game α)
    (accepted : α → Prop) where
  strategy : Prover → Strategy g
  draws : (P : Prover) → Draws g (strategy P) Ω
  view : T → α
  out_eq : ∀ P ω, Draws.out g (strategy P) (draws P) ω = view (run P ω)
  accepted_of : ∀ P ω, accepts (run P ω) → accepted (view (run P ω))

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type} [Inhabited D]

omit [Field F] [Fintype F] [DecidableEq F] [Inhabited D] in
/-- **A simulation refines**: `CodeRefines` at every prover, with an empty bad event. -/
theorem Simulates.refines {Ω T Prover : Type} [Fintype Ω] [Nonempty Ω] {run : Prover → Ω → T} {accepts : T → Prop}
    {g : Game (OutC F D)} (sim : Simulates run accepts g (·.accepted = true)) (P : Prover) :
    CodeRefines (fun ω => accepts (run P ω)) (fun _ => False) g (sim.strategy P) := by
  unfold CodeRefines
  have h0 : Claims.Pr (fun _ : Ω => False) = 0 := by simp [Claims.Pr, Claims.prUniform]
  rw [h0, add_zero, ← prob_toReal, ← Draws.pr_out _ g _ (sim.draws P)]
  exact Pr_mono fun ω h => by rw [sim.out_eq]; exact sim.accepted_of P ω h

variable {S : Statement}

open Classical in
/-- **Knowledge soundness of the code, from a simulation.** If the code's runs are the plays of one plain Flock
table's compiled game (`Simulates`), then over uniform coins and a uniform seed of `K ≥ 1` coin vectors, the
event that the code accepts and the extractor returns no witness in `R` has probability at most
`ε_c⁻(σ) + K·adv₀(σ) + N₀/(e·K)` at the simulated strategy `σ`. The extractor makes exactly `K` reruns of the
code, on the seed's coins. -/
theorem knowledge_sound_code (A : Arith F K) (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ)
    (hsch : fast100 S.m = some ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (hlay : S.LinkLayout ptLocal mPts)
    (dec : Oracle F → List (Message F k0 l₀.logCols))
    (hdec : DecodesWithin A ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ dec) {W : Type} (R : W → Prop)
    (f : Witness S.m → W) (hf : ∀ z, S.Satisfies z → R (f z))
    {Ω T Prover : Type} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts) (·.accepted = true))
    (Kr : ℕ) (hK : 1 ≤ Kr) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Prover) (Seed := Fin Kr → Ω)
      (fun _ w => R w) id (fun P ω _ => run P ω) (fun _ t => accepts t)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = Kr)
      (fun P _ ev => Claims.Pr ev ≤
        epsCminus A H E S m k0 l₀ l₁ rest ext (fast100_shape S.m _ hsch).2.1 hm ptLocal mPts (sim.strategy P) +
          (Kr * adv₀ A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts (sim.strategy P) +
            2 ^ l₀.logLen / (Real.exp 1 * Kr))) := by
  let sch : Schedule := ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  let g := tableC A H E S sch hm ptLocal mPts
  refine ⟨fun _ seed => rerunAll Kr seed fun ts => answer A H E sch dec f (ts.map sim.view),
    fun x seed oracle => reruns_rerunAll _ _ _ _, fun P x => ?_⟩
  let σ : Strategy g := sim.strategy P
  have out : ∀ ω, sim.view (run P ω) = Draws.out g σ (sim.draws P) ω := fun ω => (sim.out_eq P ω).symm
  show Claims.Pr _ ≤ _
  rw [Pr_eq_mean]
  -- the event is inside the deployed theorem's event, run by run
  have hpt : ∀ (ω : Ω) (ωs : Fin Kr → Ω),
      ind (fun r : Ω × (Fin Kr → Ω) => accepts (run P (id r.1)) ∧
          ¬∃ w', (rerunAll Kr r.2 fun ts => answer A H E sch dec f (ts.map sim.view)).extract
            (fun c => run P (id c)) = some w' ∧ R w') (ω, ωs) ≤
      ind (fun out : OutC F D => out.accepted = true ∧
          ¬ Committed A S sch (extractTable H E sch σ.1 (List.ofFn fun i => Draws.out g σ (sim.draws P) (ωs i))))
        (Draws.out g σ (sim.draws P) ω) := by
    intro ω ωs
    refine ind_le_ind fun ⟨hacc, hnot⟩ => ?_
    refine ⟨by rw [← out]; exact sim.accepted_of P _ hacc, fun hcom => hnot ?_⟩
    rw [extract_rerunAll, List.map_ofFn]
    simp only [id, Function.comp_def, out]
    obtain ⟨Kr', rfl⟩ : ∃ Kr', Kr = Kr' + 1 := ⟨Kr - 1, by omega⟩
    rw [List.ofFn_succ] at hcom ⊢
    have hcap : (Draws.out g σ (sim.draws P) (ωs 0)).cap₀ = σ.1 :=
      Game.All.out (tableCmp_cap A H E S sch hm ptLocal mPts σ.1) σ.2 (sim.draws P) _
    rw [← hcap] at hcom
    obtain ⟨z, hz, hw⟩ := answer_holds A H E sch dec hdec f _ _ hcom
    exact ⟨f z, hw, hf z hz⟩
  rw [mean_prod_right]
  refine (mean_le fun ωs => (mean_le fun ω => hpt ω ωs).trans (le_of_eq (Draws.mean_out
    (ind fun out : OutC F D => out.accepted = true ∧ ¬ Committed A S sch (extractTable H E sch σ.1
      (List.ofFn fun i => Draws.out g σ (sim.draws P) (ωs i)))) g σ (sim.draws P)))).trans ?_
  -- the reruns are plays after the cap, whose coins are the same `Ω`
  let d : Draws (tableCmp A H E S sch hm ptLocal mPts σ.1) σ.2 Ω := sim.draws P
  have hout : ∀ ω, Draws.out g σ (sim.draws P) ω = Draws.out (tableCmp A H E S sch hm ptLocal mPts σ.1) σ.2 d ω :=
    fun _ => rfl
  simp only [hout]
  exact le_of_eq_of_le
    (Draws.mean_runs (tableCmp A H E S sch hm ptLocal mPts σ.1) σ.2 d Kr fun bs =>
      expect (ind fun out : OutC F D => out.accepted = true ∧ ¬ Committed A S sch (extractTable H E sch σ.1 bs)) g σ)
    (table_knowledge_sound_joint_tight A hA H E S m k0 l₀ l₁ rest ext hsch hm ptLocal mPts hlay σ Kr hK)

end FlockChain
