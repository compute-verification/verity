import Proofs.Flock.Argument.Spot.Accepted
import Proofs.Flock.Argument.TwoStage.Fibre

/-!
# Two-stage SPOT over Flock on Core's `spot`, in extraction form

A COUNT over the joint experiment: both challenges, every instance's live coins and the extractor's seed, each point
once. The accepting event is Core's replay of `Rounds.spot`, with `moves` for every request, returning the verdict
one. The conclusion is `Extracted.Bounded` (`security/Proofs/Protocols/SPOT/Extracted.lean`): no binding of an opening
relation is assumed; runs that read a committed entry two ways are counted and each is a collision of the commitment.

The prover is the stage-two message for each first challenge and one `Strategy` for each pair of challenges: a function
of everything delivered to its turns of Flock's session. The design selects one child for each pair of challenges, so
a run holds one session. The challenges are written as the messages `msg₁` and `msg₂`: one way of filling the bits of
a challenge message that the decoders do not read.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled
open Rounds (Message History spot)
open Rounds.Normalize (replay)
open Rounds.Execution (Strategy)

variable {A R B Pub C₁ C₂ Blind S Wit : Type} {Op' : ℕ → Type} {width : ℕ}

/-- The two-stage prover of the mathematics: the two commitments, and for each pair of challenges the numbered reply
a strategy of Flock's session is. -/
def prover {J : Type} (one : C₁) (two : A → C₂) (turns : List Turn) (σ : A → R → Strategy) :
    Prover C₁ A C₂ R J (Rounds.Reply Ask) :=
  ⟨one, two, fun a r _ => numbered (remembered turns (σ a r))⟩

open Classical in
/-- **Two-stage SPOT over Flock on Core's `spot`: a COUNT over both challenges, the live coins and the extractor's
seed.** `s` is a table whose pairs of challenges each select one child, with Core's `Coverage`; the declaration `d`
fixes its design. Finitely many instances `F` prove the selected statements, the statement `st` by the instance at
`key st`. The prover is `two`, `reply` and `σ`. For each pair of challenges, the request Core encodes for the selected
child is read as the setting of that child's instance (`Reads`).

Then one extractor of exactly `reruns` reruns gives `Extracted.Bounded` for the event that Core's replay of `spot`
returns the verdict one on the three stage messages followed by the transcript of Core's run of the instance's graph
against `σ`. Its terms: Core's coverage allowance of the joint experiment; `⌊ε_know · |Ω|⌋` for each pair of
challenges, Flock's knowledge error at the selected instance and the reply `σ` is; the runs that read an entry two ways
alone; and `β`, whose square is at most the number of entries times the pairs of runs that read an entry two ways. Each
run of the last two kinds gives a collision of `commit` (`Extracted.unbound_collides`). -/
theorem two_stage_core {s : SPOT.Table A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s.design s.first s.second harmful δ) {Q : Type} [Fintype Q] (F : Q → Argued) (reruns : ℕ)
    (positive : 1 ≤ reruns) (key : S → Q) {D : CircuitDescription Op'} {assign : D.Gate → Option s.Child}
    {eval : ∀ {n}, Op' n → Bits n → Bool} {commit : Commitment Blind width}
    (dz : Design Pub C₁ A C₂ R s.Child S) (x : Pub) (needs : ∀ a r, dz.selected x a r = s.selected (a, r))
    (child : A × R → s.Child) (single : ∀ w, s.selected w = [child w])
    (one : C₁) (two : A → C₂) (σ : A → R → Strategy)
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {wide : ℕ}
    {stage : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
    (d : Message) (fixed : design d = some s.sampler)
    (msg₁ : A → Message) (msg₂ : R → Message) (read₁ : ∀ a, decode₁ (msg₁ a) = some a)
    (read₂ : ∀ r, decode₂ (msg₂ r) = some r) (reply : A → Message)
    (reads : ∀ (w : A × R) (q : Message), encode d (reply w.1) w.1 (child w).1 (child w).2.val = some q →
      Reads (F (key (dz.statement x one w.1 (two w.1) w.2 (child w)))).ops
        (F (key (dz.statement x one w.1 (two w.1) w.2 (child w)))).setting turns check q)
    (read : Reading s D assign commit eval (fun st => Argued.Related F (key st)) fun w j =>
      dz.statement x one w.1 (two w.1) w.2 j)
    (ported : Ported s D assign read.ports) (tables : Tables s D assign read.ports) :
    ∃ E : S → Argued.Seed F reruns → Extractor (Argued.Coins F) (Except String History) (Argued.Witness F),
      (∀ st seed oracle, (E st seed).reruns oracle = reruns) ∧
      let p : Prover C₁ A C₂ R s.Child (Rounds.Reply Ask) := prover one two turns σ
      let y := read.extracted E fun w j ω =>
        Argued.run F (p.base w.1 w.2 j) ω (key (dz.statement x one w.1 (two w.1) w.2 j))
      let accepted := fun u : (A × R) × (Argued.Coins F × Argued.Seed F reruns) =>
        let k := key (dz.statement x one u.1.1 (two u.1.1) u.1.2 (child u.1))
        (replay (spot witness first second wide stage design decode₁ decode₂ encode n
            (fun _ => moves widths turns check) none) (fun _ => d)).run
          ((some first, msg₁ u.1.1) :: (none, reply u.1.1) :: (some second, msg₂ u.1.2) ::
            heard (F k).ops (F k).setting (F k).first (σ u.1.1 u.1.2) (u.2.1 k)) = some (fun _ => [true], [])
      y.Bounded harmful δ (trials id) tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j =>
          ⌊Argued.error F reruns (key (dz.statement x one w.1 (two w.1) w.2 j)) (p.base w.1 w.2 j) *
            Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum := by
  obtain ⟨E, exact, bounded⟩ := two_stage_sound coverage F reruns positive key dz x needs
    (prover one two turns σ) read ported tables
  refine ⟨E, exact, Extracted.Bounded.of_accepted bounded fun u hu => ?_⟩
  refine (accepts_run _ _ _ _ _ _).mpr fun j hj => ?_
  have mem : j ∈ s.selected u.1 := by
    have := needs u.1.1 u.1.2
    simpa [verifier, this] using hj
  rw [single] at mem
  obtain rfl := List.mem_singleton.mp mem
  exact accepted_of_spot _ _ _ (σ u.1.1 u.1.2) _ fixed (read₁ _) (read₂ _) (single u.1) (reads u.1) hu

/-! ## At a registered table -/

section Layout

variable {Q : Type} {F : Q → Argued}

open Classical in
/-- **Two-stage SPOT over Flock on Core's `spot`, at a registered table: a COUNT.** The verifier accepts the table's
layout `L`, `L.check` passes and the table has sixteen pairs of instances; Core's declaration `d` fixes the layout's
design (the first challenge selects a block, the second one child of it); the instances are Flock's tables for the
selected children (`Selects`). The prover is the stage-one bytes `one`, the stage-two bytes `two` and message `reply`
for each block, and a `Strategy` of Flock's session for each block and child. Then `BoundOn` holds of the event that
Core's replay of `spot` over `moves` returns the verdict one: the harm is one incorrect block or more at the
extracted stage-one trace, the coverage's rate is 31 of 32. -/
theorem two_stage_core_table {t : Table} {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    {key : CircuitStatement (t.chain.circuit (2 * (t.population / 2))) rowCommitment → Q}
    (registered : t.layout = .ok L) (ok : L.check = true) (sixteen : t.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (t.population / 2) → ByteArray) (σ : Fin (t.population / 2) → Fin 2 → Strategy)
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {wide : ℕ}
    {stage : Wit → Fin (t.population / 2) → List (Fin (t.population / 2)) → Option Message}
    {design : Message → Option ((m : Fin (t.population / 2) → ℕ) ×
      SPOT.SamplingDesign (Fin (t.population / 2)) (Fin 2) m)}
    {decode₁ : Message → Option (Fin (t.population / 2))} {decode₂ : Message → Option (Fin 2)}
    {encode : Message → Message → Fin (t.population / 2) → Fin (t.population / 2) → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
    (d : Message) (fixed : design d = some (layout t.chain (t.population / 2) (middle t)).design.sampler)
    (msg₁ : Fin (t.population / 2) → Message) (msg₂ : Fin 2 → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    (reply : Fin (t.population / 2) → Message)
    (sel : Selects F key (middle t) one two)
    (reads : ∀ (a : Fin (t.population / 2)) (r : Fin 2) (q : Message), encode d (reply a) a a r.val = some q →
      Reads (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).ops
        (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).setting turns check q) :
    BoundOn (prover one two turns σ) (reading (chain_of_table registered).1 (chain_of_table registered).2.1 sel) reruns
      fun u =>
        let k := key (selected (layout t.chain (t.population / 2) (middle t)) one (two u.1.1) u.1.1 u.1.2)
        (replay (spot witness first second wide stage design decode₁ decode₂ encode n
            (fun _ => moves widths turns check) none) (fun _ => d)).run
          ((some first, msg₁ u.1.1) :: (none, reply u.1.1) :: (some second, msg₂ u.1.2) ::
            heard (F k).ops (F k).setting (F k).first (σ u.1.1 u.1.2) (u.2.1 k)) = some (fun _ => [true], []) :=
  Bound.on (two_stage_table registered ok sixteen reruns positive (prover one two turns σ) sel) fun u hu =>
    accepted_of_spot (s := (layout t.chain (t.population / 2) (middle t)).design)
      (j := ⟨u.1.1, u.1.2⟩) _ _ _ (σ u.1.1 u.1.2) _ fixed (read₁ _) (read₂ _) rfl (reads u.1.1 u.1.2) hu

end Layout

end FlockArgument.Spot
