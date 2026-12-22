import Proofs.Flock.Chain.RefineDraws
import Proofs.Flock.Chain.Knowledge

/-!
# Knowledge soundness at the code: the game's play read off the code's run

Soundness at the code compares two probabilities (`Code.lean`). Knowledge soundness reruns the prover:
the extractor of `Knowledge.lean` reads the outputs of `K` reruns of the game's strategy, and at the code its
reruns are reruns of the code against the code's prover. So the game's play must be read off the code's run,
run by run, on every run, accepted or not.

* **`Simulates run accepts g accepted read`**: every prover of the code has a strategy of the game; the code's
  coins `Ω` are the coins of that strategy's play (`Draws`); what `read` takes of the play's output at each point
  of `Ω` is a fixed function (`view`, the same for every prover) of the code's transcript there; and the code
  accepts only where the play is accepted. Rerunning the code at `ω` and applying `view` is then reading a rerun
  of the strategy at `ω`. Only `read` of the output is asked, because a transcript can hold less than the play:
  Core's run that throws returns no history. `Simulates.pr_le`: the code accepts no more often than the strategy.
* **`knowledge_sound_code`**: from a `Simulates` into one table's compiled game with `read` the verifying
  level-0 openings (`PlainTable.openings`, all the table's extractor reads of a rerun), `Security.KnowledgeSound`
  of the code, over uniform coins and a uniform seed of `K` coin vectors, with the game's error at the simulated
  strategy.

The simulation of `live_sound` is the deployed `Sim`, which is not a `Simulates`: where the decoded messages do
not fit the game it stops following the prover (`Sim.dead`) and plays a strategy whose openings are not read off
the code's run. A `Simulates` needs a simulation with no such case, one that sends openings that verify nowhere
on every run the code leaves without a complete history.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

universe u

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

/-- **The code's runs are the game's plays, as far as `read` sees.** For the code's run `run P ω` of each prover
`P` at coins `ω`: a strategy of `g` whose play reads `Ω` as its coins; what `read` takes of the play's output at
`ω` is `view` of the code's transcript there, on every run; and the code accepts only where the play is accepted.
`view` is one function for every prover. A transcript may hold less than the play's output (a run that throws
holds nothing), so only `read` of the output is asked of it. -/
structure Simulates {Ω T β : Type} {Prover : Type u} (run : Prover → Ω → T) (accepts : T → Prop) (g : Game α)
    (accepted : α → Prop) (read : Strategy g → α → β) where
  strategy : Prover → Strategy g
  draws : (P : Prover) → Draws g (strategy P) Ω
  view : T → β
  read_eq : ∀ P ω, read (strategy P) (Draws.out g (strategy P) (draws P) ω) = view (run P ω)
  accepted_of : ∀ P ω, accepts (run P ω) → accepted (Draws.out g (strategy P) (draws P) ω)

/-- **A simulation loses nothing**: the code accepts no more often than the game's strategy does. -/
theorem Simulates.pr_le {Ω T β : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] {run : Prover → Ω → T}
    {accepts : T → Prop} {g : Game α} {accepted : α → Prop} {read : Strategy g → α → β}
    (sim : Simulates run accepts g accepted read) (P : Prover) :
    Claims.Pr (fun ω => accepts (run P ω)) ≤ (prob accepted g (sim.strategy P)).toReal := by
  rw [← Draws.pr_out _ g _ (sim.draws P)]
  exact Pr_mono fun ω h => sim.accepted_of P ω h

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- **What the extractor reads of a play**: its level-0 openings that verify, from their rows' leaves under their
salts, against the prover's cap, by position. -/
noncomputable def PlainTable.openings {A : Arith F K} (I : PlainTable A) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (σ : Strategy (I.game H E Lf))
    (out : OutCL F D Sl) : Fin (2 ^ (lvOf I.sch 0).logLen) → Option (Fin (2 ^ (lvOf I.sch 0).lanes) → F) :=
  op₀L H E Lf I.sch σ.1 out

/-- The first opening among what was read of each run is the first opening a run made. -/
theorem firstTable_map {β P V : Type} (op : β → P → Option V) (z₀ : P → V) (bs : List β) :
    Extract.firstTable (fun v : P → Option V => v) z₀ (bs.map op) = Extract.firstTable op z₀ bs := by
  funext p
  unfold Extract.firstTable
  rw [List.findSome?_map]
  rfl

variable [Inhabited D]

open Classical in
/-- **Knowledge soundness of the code, from a simulation.** If the code's runs are the plays of one plain Flock
table's game, under any leaf scheme, as far as their verifying level-0 openings (`Simulates … I.openings`), then
over uniform coins and a uniform seed of `reruns ≥ 1` coin vectors, the event that the code accepts and the
extractor returns no witness in `R` has probability at most `ε_know(σ, reruns)` at the simulated strategy `σ`. The
extractor makes exactly `reruns` reruns of the code, on the seed's coins; it fills the level-0 table with the first
opening a rerun's transcript shows at each position and decodes it (`decodeWitness` over `listAll`). -/
theorem knowledge_sound_code {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {W : Type} (R : W → Prop) (f : Witness I.S.m → W)
    (hf : ∀ z, I.S.Satisfies z → R (f z)) {Ω T : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω]
    (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts (I.game H E Lf) (·.accepted = true) (I.openings H E Lf)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Prover) (Seed := Fin reruns → Ω)
      (fun _ w => R w) id (fun P ω _ => run P ω) (fun _ t => accepts t)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun P _ ev => Claims.Pr ev ≤ I.knowledgeError H E Lf (sim.strategy P) reruns) := by
  let table : List (Fin (2 ^ (lvOf I.sch 0).logLen) → Option (Fin (2 ^ (lvOf I.sch 0).lanes) → F)) → Oracle F :=
    fun vs => tabOf (lvOf I.sch 0).lanes (lvOf I.sch 0).logLen
      (Extract.firstTable (fun v => v) (fun _ _ => 0) vs)
  let ans : List T → Option W := fun ts =>
    (decodeWitness A I.S I.sch (listAll A I.sch (table (ts.map sim.view)))).map f
  refine ⟨fun _ seed => rerunAll reruns seed ans, fun x seed oracle => reruns_rerunAll _ _ _ _, fun P x => ?_⟩
  let σ : Strategy (I.game H E Lf) := sim.strategy P
  show Claims.Pr _ ≤ _
  rw [Pr_eq_mean]
  -- the event is inside the joint bound's event, run by run
  have hpt : ∀ (ω : Ω) (ωs : Fin reruns → Ω),
      ind (fun r : Ω × (Fin reruns → Ω) => accepts (run P (id r.1)) ∧
          ¬∃ w', (rerunAll reruns r.2 ans).extract (fun c => run P (id c)) = some w' ∧ R w') (ω, ωs) ≤
      ind (fun out : OutCL F D Sl => out.accepted = true ∧
          ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1
            (List.ofFn fun i => Draws.out (I.game H E Lf) σ (sim.draws P) (ωs i))))
        (Draws.out (I.game H E Lf) σ (sim.draws P) ω) := by
    intro ω ωs
    refine ind_le_ind fun ⟨hacc, hnot⟩ => ?_
    refine ⟨sim.accepted_of P _ hacc, fun hcom => hnot ?_⟩
    rw [extract_rerunAll]
    have htab : table ((List.ofFn fun i => run P (id (ωs i))).map sim.view) =
        openedTable H E Lf I.sch σ.1 (List.ofFn fun i => Draws.out (I.game H E Lf) σ (sim.draws P) (ωs i)) := by
      rw [List.map_ofFn]
      have hv : (sim.view ∘ fun i => run P (id (ωs i))) =
          (op₀L H E Lf I.sch σ.1) ∘ fun i => Draws.out (I.game H E Lf) σ (sim.draws P) (ωs i) :=
        funext fun i => (sim.read_eq P (ωs i)).symm
      rw [hv, ← List.map_ofFn]
      show tabOf _ _ (Extract.firstTable _ _ (List.map _ _)) = _
      rw [firstTable_map]
      rfl
    obtain ⟨M, hclose, hsat⟩ := hcom
    obtain ⟨z, hz, hsat'⟩ := decodeWitness_satisfies A I.S I.sch (listAll A I.sch _)
      ⟨M, listAll_decodes A I.sch _ M hclose, hsat⟩
    exact ⟨f z, by show Option.map f (decodeWitness A I.S I.sch (listAll A I.sch (table _))) = _; rw [htab, hz]; rfl,
      hf z hsat'⟩
  rw [mean_prod_right]
  refine (mean_le fun ωs => (mean_le fun ω => hpt ω ωs).trans (le_of_eq (Draws.mean_out
    (ind fun out : OutCL F D Sl => out.accepted = true ∧ ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1
      (List.ofFn fun i => Draws.out (I.game H E Lf) σ (sim.draws P) (ωs i)))) (I.game H E Lf) σ
    (sim.draws P)))).trans ?_
  -- the reruns are plays after the cap, whose coins are the same `Ω`
  let d : Draws (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 Ω := sim.draws P
  have hout : ∀ ω, Draws.out (I.game H E Lf) σ (sim.draws P) ω =
      Draws.out (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 d ω := fun _ => rfl
  simp only [hout]
  exact le_of_eq_of_le
    (Draws.mean_runs (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2 d reruns fun bs =>
      expect (ind fun out : OutCL F D Sl => out.accepted = true ∧
        ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs))
        (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ.1) σ.2)
    (knowledge_sound_joint hA H E Lf I σ reruns hK)

end FlockChain
