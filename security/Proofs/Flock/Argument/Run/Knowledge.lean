import Proofs.Flock.Argument.Run.Coins
import Proofs.Flock.Argument.Table.Knowledge

/-!
# Knowledge soundness at the code: the game's play read off the code's run

Soundness at the code compares two probabilities (`Run/Live.lean`). Knowledge soundness reruns the prover:
the extractor of `Table/Knowledge.lean` reads the outputs of `K` reruns of the game's strategy, and at the code its
reruns are reruns of the code against the code's prover. So the game's play must be read off the code's run,
run by run, on every run, accepted or not.

* **`Simulates run accepts g accepted read`**: every prover of the code has a strategy of the game; the code's
  coins `Ω` are the coins of that strategy's play (`Draws`); what `read` takes of the play's output at each point
  of `Ω` is a fixed function (`view`, the same for every prover) of the code's transcript there; and the code
  accepts only where the play is accepted. Rerunning the code at `ω` and applying `view` is then reading a rerun
  of the strategy at `ω`. Only `read` of the output is asked, because a transcript can hold less than the play:
  Core's run that throws returns no history.
* **`knowledge_sound_code`**: from a `Simulates` into one table's compiled game with `read` the verifying
  level-0 openings (`PlainTable.openings`, all the table's extractor reads of a rerun), `Security.KnowledgeSound`
  of the code, over uniform coins and a uniform seed of `K` coin vectors, with the game's error at the simulated
  strategy.

The simulation of `live_sound` is the deployed `Sim`, which is not a `Simulates`: where the decoded messages do
not fit the game it stops following the prover (`Sim.dead`) and plays a strategy whose openings are not read off
the code's run. A `Simulates` needs a simulation with no such case, one that sends openings that verify nowhere
on every run the code leaves without a complete history. `simulates` (`Run/Simulate.lean`) is that simulation at
Core's run.
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

universe u

variable {α : Type}

/-- **`K` uniform points of `Ω` give `K` independent plays**, read in order. -/
theorem Draws.expectN_out (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω] (d : Draws g s Ω) :
    ∀ (K : ℕ) (F : List α → ℝ),
      Claims.Ex (fun ωs : Fin K → Ω => F (List.ofFn fun i => Draws.out g s d (ωs i))) = expectN g s K F
  | 0, F => by simp [expectN, Claims.Ex]
  | K + 1, F => by
      simp only [List.ofFn_succ]
      rw [Claims.Ex_cons K fun ω ωs => F (Draws.out g s d ω :: List.ofFn fun i => Draws.out g s d (ωs i)), expectN,
        ← Draws.expect_out _ g s d]
      simp only [← Draws.expectN_out g s d K]

open Classical in
/-- **A uniform point of `Ω` and `K` more give a fresh play and `K` independent ones.** -/
theorem Draws.pr_runs (g : Game α) (s : Strategy g) {Ω : Type} [Fintype Ω] [Nonempty Ω] (d : Draws g s Ω) (K : ℕ)
    (p : List α → α → Prop) :
    Claims.Pr (fun r : Ω × (Fin K → Ω) => p (List.ofFn fun i => Draws.out g s d (r.2 i)) (Draws.out g s d r.1)) =
      expectN g s K fun bs => expect (ind (p bs)) g s := by
  rw [← Draws.expectN_out g s d]
  simp only [← prob_toReal, ← Draws.pr_out _ g s d]
  calc Claims.Pr (fun r : Ω × (Fin K → Ω) =>
        p (List.ofFn fun i => Draws.out g s d (r.2 i)) (Draws.out g s d r.1))
      = Claims.Ex fun ω => Claims.Ex fun ωs : Fin K → Ω =>
          if p (List.ofFn fun i => Draws.out g s d (ωs i)) (Draws.out g s d ω) then (1 : ℝ) else 0 := by
        simp only [Claims.Ex_ind, Claims.Ex_Pr]
    _ = _ := by rw [Claims.Bridge.Ex_comm]; simp only [Claims.Ex_ind]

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

open Classical in
/-- **Knowledge soundness of the code, from a simulation into any game.** If the code's runs are the plays of `g` as
far as `read` sees (`Simulates`), and an event `miss` of the reruns' outputs and the fresh output holds wherever the
fresh output is accepted and `ans` of what `read` takes of the reruns is no witness in `R`, then over uniform coins and
a uniform seed of `runs` coin vectors, the code accepts while the extractor returns no witness in `R` with probability at
most any bound of `miss` over `runs` reruns and a fresh play of the simulated strategy. The extractor reruns the code on
the seed's coins and answers `ans` of `view` of the transcripts. -/
theorem knowledge_sound_sim {g : Game α} {accepted : α → Prop} {β W : Type} {read : Strategy g → α → β}
    (R : W → Prop) (ans : List β → Option W) (miss : Strategy g → List α → α → Prop) (ε : Strategy g → ℝ) (runs : ℕ)
    (hans : ∀ σ bs a, accepted a → ¬ miss σ bs a → ∃ w, ans (bs.map (read σ)) = some w ∧ R w)
    (hmiss : ∀ σ, expectN g σ runs (fun bs => expect (ind (miss σ bs)) g σ) ≤ ε σ)
    {Ω T : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts g accepted read) :
    Security.KnowledgeSound (Statement := Unit) (Prover := Prover) (Seed := Fin runs → Ω)
      (fun _ w => R w) id (fun P ω _ => run P ω) (fun _ t => accepts t)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = runs)
      (fun P _ ev => Claims.Pr ev ≤ ε (sim.strategy P)) := by
  refine ⟨fun _ seed => Security.Extractor.rerunAll runs seed (fun ts => ans (ts.map sim.view)),
    fun x seed oracle => Security.Extractor.reruns_rerunAll _ _ _ _, fun P x => ?_⟩
  let σ : Strategy g := sim.strategy P
  have hpt : ∀ r : Ω × (Fin runs → Ω),
      (accepts (run P r.1) ∧ ¬∃ w', (Security.Extractor.rerunAll runs r.2 (fun ts => ans (ts.map sim.view))).extract
        (fun c => run P c) = some w' ∧ R w') →
      miss σ (List.ofFn fun i => Draws.out g σ (sim.draws P) (r.2 i)) (Draws.out g σ (sim.draws P) r.1) := by
    rintro ⟨ω, ωs⟩ ⟨hacc, hnot⟩
    by_contra hm
    obtain ⟨w, hw, hR⟩ := hans σ _ _ (sim.accepted_of P ω hacc) hm
    refine hnot ⟨w, ?_, hR⟩
    rw [Security.Extractor.extract_rerunAll, List.map_ofFn]
    rw [List.map_ofFn] at hw
    refine Eq.trans (congrArg (fun v => ans (List.ofFn v)) (funext fun i => ?_)) hw
    exact (sim.read_eq P (ωs i)).symm
  exact (Claims.Pr_mono hpt).trans <| (Draws.pr_runs g σ (sim.draws P) runs (miss σ)).trans_le (hmiss σ)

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
  refine knowledge_sound_sim R (fun vs => (decodeWitness A I.S I.sch (listAll A I.sch (table vs))).map f)
    (fun (σ : Strategy (I.game H E Lf)) (bs : List (OutCL F D Sl)) (out : OutCL F D Sl) =>
      out.accepted = true ∧ ¬ Committed A I.S I.sch (openedTable H E Lf I.sch σ.1 bs))
    (fun σ => I.knowledgeError H E Lf σ reruns) reruns (fun σ bs out hacc hm => ?_)
    (fun σ => (expectN_send (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts) σ reruns _).trans_le
      (knowledge_sound_joint hA H E Lf I σ reruns hK)) run accepts sim
  have htab : table (bs.map (I.openings H E Lf σ)) = openedTable H E Lf I.sch σ.1 bs := by
    show tabOf _ _ (Extract.firstTable _ _ (List.map _ _)) = _
    rw [firstTable_map]
    rfl
  obtain ⟨M, hclose, hsat⟩ := of_not_not fun h => hm ⟨hacc, h⟩
  obtain ⟨z, hz, hsat'⟩ := decodeWitness_satisfies A I.S I.sch (listAll A I.sch _)
    ⟨M, listAll_decodes A I.sch _ M hclose, hsat⟩
  exact ⟨f z, by rw [htab, hz]; rfl, hf z hsat'⟩

end FlockArgument
