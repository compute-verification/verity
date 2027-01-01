module

public import Proofs.Constructions.Flock.Run.GameCoins
public import Proofs.Constructions.Flock.Table.Knowledge

/-!
# Knowledge soundness of a code from its simulation as a game

`Simulates`: every prover of the code has a strategy of a game whose play, at the same coins, shows the extractor what
the code's transcript shows, on every run, accepted or not. `knowledge_sound_code` then carries the table's knowledge
error to the code.
-/

@[expose] public section

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

universe u

variable {α : Type}

/-- Knowledge soundness of a run by rerunning the prover, at one statement. The extractor is fixed first, then any
prover `P`, which it reruns exactly `reruns` times on coins of its own. Over the uniform coins `Ω` of ONE execution and
of the reruns, that execution is accepted while the extractor returns no witness in `R` with probability at most
`error P`. -/
def RerunKnowledgeAt {Ω T W : Type} [Fintype Ω] {Prover : Type u} (run : Prover → Ω → T) (accepted : T → Prop)
    (R : W → Prop) (reruns : ℕ) (error : Prover → ℝ) : Prop :=
  Security.KnowledgeSound (Statement := Unit) (Prover := Prover) (Seed := Fin reruns → Ω) (fun _ w => R w) id
    (fun P ω _ => run P ω) (fun _ t => accepted t) (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
    (fun P _ ev => Claims.Pr ev ≤ error P)

/-- `K` uniform points of `Ω` give `K` independent plays, in order. -/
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
/-- A uniform point of `Ω` and `K` more give a fresh play and `K` independent ones. -/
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

/-- The code's runs are the game's plays as far as `read` sees: `read` of the play's output at `ω` is `view` of the
code's transcript there, and the code accepts only where the play is accepted. `view` is the same for every prover. -/
structure Simulates {Ω T β : Type} {Prover : Type u} (run : Prover → Ω → T) (accepts : T → Prop) (g : Game α)
    (accepted : α → Prop) (read : Strategy g → α → β) where
  strategy : Prover → Strategy g
  draws : (P : Prover) → Draws g (strategy P) Ω
  view : T → β
  read_eq : ∀ P ω, read (strategy P) (Draws.out g (strategy P) (draws P) ω) = view (run P ω)
  accepted_of : ∀ P ω, accepts (run P ω) → accepted (Draws.out g (strategy P) (draws P) ω)

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type}

/-- What the extractor reads of a play: at each position, its level-0 opening that verifies against the prover's cap. -/
noncomputable def FlockTable.openings {A : Arith F K} (I : FlockTable A) (H : List UInt8 → D)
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
/-- Knowledge soundness of a code from a simulation into any game: the error is any bound on `miss`, an event outside
which `ans` finds a witness wherever the play is accepted. -/
theorem knowledge_sound_sim {g : Game α} {accepted : α → Prop} {β W : Type} {read : Strategy g → α → β}
    (R : W → Prop) (ans : List β → Option W) (miss : Strategy g → List α → α → Prop) (ε : Strategy g → ℝ) (runs : ℕ)
    (hans : ∀ σ bs a, accepted a → ¬ miss σ bs a → ∃ w, ans (bs.map (read σ)) = some w ∧ R w)
    (hmiss : ∀ σ, expectN g σ runs (fun bs => expect (ind (miss σ bs)) g σ) ≤ ε σ)
    {Ω T : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts g accepted read) :
    RerunKnowledgeAt run accepts R runs fun P => ε (sim.strategy P) := by
  refine ⟨fun _ seed => Security.Extractor.rerunAll (List.ofFn seed) (fun ts => ans (ts.map sim.view)),
    fun _ _ _ => by rw [Security.Extractor.reruns_rerunAll, List.length_ofFn], fun P x => ?_⟩
  let σ : Strategy g := sim.strategy P
  have hpt : ∀ r : Ω × (Fin runs → Ω),
      (accepts (run P r.1) ∧ ¬∃ w', (Security.Extractor.rerunAll (List.ofFn r.2) (fun ts => ans (ts.map sim.view))).extract
        (fun c => run P c) = some w' ∧ R w') →
      miss σ (List.ofFn fun i => Draws.out g σ (sim.draws P) (r.2 i)) (Draws.out g σ (sim.draws P) r.1) := by
    rintro ⟨ω, ωs⟩ ⟨hacc, hnot⟩
    by_contra hm
    obtain ⟨w, hw, hR⟩ := hans σ _ _ (sim.accepted_of P ω hacc) hm
    refine hnot ⟨w, ?_, hR⟩
    rw [Security.Extractor.extract_rerunAll, List.map_ofFn, List.map_ofFn]
    rw [List.map_ofFn] at hw
    refine Eq.trans (congrArg (fun v => ans (List.ofFn v)) (funext fun i => ?_)) hw
    exact (sim.read_eq P (ωs i)).symm
  exact (Claims.Pr_mono hpt).trans <| (Draws.pr_runs g σ (sim.draws P) runs (miss σ)).trans_le (hmiss σ)

open Classical in
/-- `knowledge_sound_sim` where a run shows openings and the extractor decodes the first opening at each position: the
error is any bound on the play being accepted while those openings are not `good`, where `ans` finds a witness. -/
theorem knowledge_sound_opened {g : Game α} {accepted : α → Prop} {P V W : Type} {op : Strategy g → α → P → Option V}
    (R : W → Prop) (z₀ : P → V) (good : (P → V) → Prop) (ans : (P → V) → Option W)
    (hans : ∀ v, good v → ∃ w, ans v = some w ∧ R w) (ε : Strategy g → ℝ) (runs : ℕ)
    (hmiss : ∀ σ, expectN g σ runs (fun bs => expect
      (ind fun a => accepted a ∧ ¬ good (Extract.firstTable (op σ) z₀ bs)) g σ) ≤ ε σ)
    {Ω T : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω] (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts g accepted op) : RerunKnowledgeAt run accepts R runs fun P => ε (sim.strategy P) :=
  knowledge_sound_sim R (fun vs => ans (Extract.firstTable (fun v => v) z₀ vs)) _ ε runs
    (fun σ bs a hacc hm => by
      rw [firstTable_map]
      exact hans _ (of_not_not fun h => hm ⟨hacc, h⟩)) hmiss run accepts sim

variable [Inhabited D]

open Classical in
/-- Knowledge soundness of a code whose runs are the plays of one Flock table's game, with the table's knowledge error
at the simulated strategy, for an extractor of exactly `reruns` reruns. -/
theorem knowledge_sound_code {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A) {W : Type} (R : W → Prop) (f : Witness I.S.m → W)
    (hf : ∀ z, I.S.Satisfies z → R (f z)) {Ω T : Type} {Prover : Type u} [Fintype Ω] [Nonempty Ω]
    (run : Prover → Ω → T) (accepts : T → Prop)
    (sim : Simulates run accepts (I.game H E Lf) (·.accepted = true) (I.openings H E Lf)) (reruns : ℕ)
    (hK : 1 ≤ reruns) :
    RerunKnowledgeAt run accepts R reruns fun P => I.knowledgeError H E Lf (sim.strategy P) reruns :=
  knowledge_sound_opened R (fun _ _ => 0)
    (fun v => Committed A I.S I.sch (tabOf (lvOf I.sch 0).lanes (lvOf I.sch 0).logLen v))
    (fun v => (decodeWitness A I.S I.sch (listAll A I.sch (tabOf (lvOf I.sch 0).lanes (lvOf I.sch 0).logLen v))).map f)
    (fun v ⟨M, hclose, hsat⟩ => by
      obtain ⟨z, hz, hsat⟩ := decodeWitness_satisfies A I.S I.sch (listAll A I.sch _)
        ⟨M, listAll_decodes A I.sch _ M hclose, hsat⟩
      exact ⟨f z, by rw [hz]; rfl, hf z hsat⟩)
    (fun σ => I.knowledgeError H E Lf σ reruns) reruns
    (fun σ => (expectN_send (tableCmpL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts) σ reruns _).trans_le
      (knowledge_sound_joint hA H E Lf I σ reruns hK)) run accepts sim

end FlockArgument
