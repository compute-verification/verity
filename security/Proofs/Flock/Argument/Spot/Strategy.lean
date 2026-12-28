import Proofs.Flock.Argument.Spot.Extracted
import Proofs.Flock.Argument.TwoStage.Run

/-!
# Two-stage SPOT over Flock against any strategy of Core's composed graph

The prover is one `Rounds.Execution.Strategy` of the graph Core builds from `Rounds.spot` (`(normalize src).graph`):
a function of everything delivered to its turns of the whole composed run, padding slots included. The accepting
event is Core's `play` of that graph against the strategy returning the verdict one, on the verifier's inputs `tape`.

`Factored` is what ties that run to Flock's session: the transcript Core projects from an accepted run is the three
stage messages followed, where the instance has the turns of `moves` and one request is made, by what Core's run of
the selected instance's graph against one session strategy writes.
Under it, an accepted run is an accepted replay (`replay_of_play`, Core's `Normalize.checked` and `erase`), and the
counts of `Spot/Extracted.lean` hold of the played event.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled
open Rounds (Message History spot normalize)
open Rounds.Normalize (replay Transcript projected)
open Rounds.Execution (Strategy)

variable {A R B Pub C₁ C₂ Blind S Wit : Type} {Op' : ℕ → Type} {width : ℕ}

/-- The verifier's inputs of ONE run of the composed graph, by its turn: the first challenge message at its turn 0,
the second at its turn 1, and at every later turn the coin `coin` holds for the position asked. -/
def tape (first second : Message) (coin : ℕ → Option Message) (turn : ℕ) : Rounds.Provider Ask Id
  | _, _, .reply _ => none
  | _, _, .coins i => if turn = 0 then some first else if turn = 1 then some second else coin i

/-- ONE run of the composed graph `g` on Core's execution: the result and the log of `play` against the table `τ`
induces, on the declaration `d`, the challenge messages `x` and `y` and the live coins `ω` of the instance `I`. -/
def played (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy) (x y : Message) (I : Argued) (ω : Live I.setting) :
    (Unit → Option Message) × Rounds.Log :=
  (Rounds.Execution.play (τ.answers "prover" (tape x y (coinAt I.setting I.first ω)) g fun _ => some d) g
    fun _ => some d).run []

/-- That run returns the verdict one. -/
def won (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy) (x y : Message) (I : Argued) (ω : Live I.setting) :
    Prop :=
  (played g d τ x y I ω).1 () = some [true]

/-- **The strategy `τ` of the composed graph `g` is the stage-two message `reply` and the session strategies `σ`.**
About ONE execution, for every pair of challenges `a`, `r` and all live coins of the instance `inst a r`: if Core's
run of `g` against `τ`, on the declaration `d` and the verifier's inputs `tape`, returns the verdict one, the
transcript Core projects from its log starts with the three stage messages; and where the instance's turns are
`turns` and the three messages make one request (`requests`), the rest is the transcript of Core's run of the
instance's graph against `σ a r` on the same coins. -/
def Factored (N : Rounds.Normalized Ask "prover" "verifier" 1) (g : Rounds.Graph Ask 1) (d : Message)
    (first second : Ask "verifier" Message × ℕ) (msg₁ : A → Message) (msg₂ : R → Message) (turns : List Turn)
    (requests : Message → Message → Message → Message → Option (List Message))
    (inst : A → R → Argued) (τ : Strategy) (reply : A → Message) (σ : A → R → Strategy) : Prop :=
  ∀ (a : A) (r : R) (ω : Live (inst a r).setting) (ts : Transcript Ask "verifier"),
    won g d τ (msg₁ a) (msg₂ r) (inst a r) ω →
    projected N (played g d τ (msg₁ a) (msg₂ r) (inst a r) ω).2 = some (d, ts) →
    ∃ tail, ts = (some first, msg₁ a) :: (none, reply a) :: (some second, msg₂ r) :: tail ∧
      ((inst a r).setting.schedule.turns = turns →
        (∃ q, requests d (msg₁ a) (reply a) (msg₂ r) = some [q]) →
        tail = heard (inst a r).ops (inst a r).setting (inst a r).first (σ a r) ω)

/-- **ONE execution: a played verdict of one is an accepted replay.** If Core's `play` of the graph of the normalized
`spot` against `τ` returns the verdict one and `τ` is `reply` and `σ` (`Factored`), the challenges select the one
child `j`, and the instance has the turns of `moves` whenever that child's request is encoded, then Core's replay of
`spot` returns the verdict one on the three stage messages followed by the session's transcript, with nothing left. -/
theorem replay_of_play {s : SPOT.Table A R B} {witness : Ask "prover" Wit}
    {first second : Ask "verifier" Message × ℕ} {wide : ℕ} {stage : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    {widths : ℕ → ℕ} {turns : List Turn} {check : List Message → Bool} {n : ℕ} {g : Rounds.Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    {d : Message} {msg₁ : A → Message} {msg₂ : R → Message} {inst : A → R → Argued} {τ : Strategy}
    {reply : A → Message} {σ : A → R → Strategy}
    (factored : Factored (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none)) g d first second msg₁ msg₂ turns
      (Rounds.spotRequests design decode₁ decode₂ encode none) inst τ reply σ)
    (fixed : design d = some s.sampler) (a : A) (r : R) (first_read : decode₁ (msg₁ a) = some a)
    (second_read : decode₂ (msg₂ r) = some r) {j : s.Child} (single : s.selected (a, r) = [j])
    (same : ∀ q, encode d (reply a) a j.1 j.2.val = some q → (inst a r).setting.schedule.turns = turns)
    (ω : Live (inst a r).setting) (yes : won g d τ (msg₁ a) (msg₂ r) (inst a r) ω) :
    (replay (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none) (fun _ => d)).run
      ((some first, msg₁ a) :: (none, reply a) :: (some second, msg₂ r) ::
        heard (inst a r).ops (inst a r).setting (inst a r).first (σ a r) ω) = some (fun _ => [true], []) := by
  have ran : Rounds.Execution.Played
      (τ.answers "prover" (tape (msg₁ a) (msg₂ r) (coinAt (inst a r).setting (inst a r).first ω)) g fun _ => some d)
      g (fun _ => some d) (played g d τ (msg₁ a) (msg₂ r) (inst a r) ω).2
      (played g d τ (msg₁ a) (msg₂ r) (inst a r) ω).1 := Rounds.Execution.played _ g _
  have one : (played g d τ (msg₁ a) (msg₂ r) (inst a r) ω).1 = fun _ => some [true] := funext fun _ => yes
  rw [one] at ran
  obtain ⟨xs, found, approved⟩ :=
    Rounds.Normalize.checked prepared (show ("verifier" : Rounds.Party) ≠ "prover" by decide) ran
  have done := Rounds.Normalize.erase _ _ ((normalize _).canonical_of_decide _ approved) approved
  rw [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
    funext i; rw [Subsingleton.elim i 0]; rfl] at done
  obtain ⟨tail, shape, session⟩ := factored a r ω _ yes found
  rw [shape] at done
  obtain ⟨qs, asked, -⟩ := Rounds.Normalize.spot_calls done
  obtain ⟨q, encoded, rfl⟩ := requests_single fixed first_read second_read single asked
  rw [← session (same q encoded) ⟨q, asked⟩]
  exact done

open Classical in
/-- **Two-stage SPOT over Flock against any strategy of Core's composed graph: a COUNT over both challenges, the live
coins and the extractor's seed.** `two_stage_core` with the accepting event Core's `play` of the graph of the normalized
`spot`, with `moves` for every request, against the strategy `τ`, returning the verdict one. `τ` is any function of
everything delivered to the prover's turns of the composed run; `Factored` names the stage-two message `reply` and the
session strategies `σ` it is, and the knowledge errors read `σ`. -/
theorem two_stage_core_play {s : SPOT.Table A R B} {harmful : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s.design s.first s.second harmful δ) {Q : Type} [Fintype Q] (F : Q → Argued) (reruns : ℕ)
    (positive : 1 ≤ reruns) (key : S → Q) {D : CircuitDescription Op'} {assign : D.Gate → Option s.Child}
    {eval : ∀ {n}, Op' n → Bits n → Bool} {commit : Commitment Blind width}
    (dz : Design Pub C₁ A C₂ R s.Child S) (x : Pub) (needs : ∀ a r, dz.selected x a r = s.selected (a, r))
    (child : A × R → s.Child) (single : ∀ w, s.selected w = [child w])
    (one : C₁) (two : A → C₂) (τ : Strategy) (reply : A → Message) (σ : A → R → Strategy)
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {wide : ℕ}
    {stage : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
    (d : Message) (fixed : design d = some s.sampler)
    (msg₁ : A → Message) (msg₂ : R → Message) (read₁ : ∀ a, decode₁ (msg₁ a) = some a)
    (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    {g : Rounds.Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (factored : Factored (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none)) g d first second msg₁ msg₂ turns
      (Rounds.spotRequests design decode₁ decode₂ encode none)
      (fun a r => F (key (dz.statement x one a (two a) r (child (a, r))))) τ reply σ)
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
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F k) (u.2.1 k)
      y.Bounded harmful δ (trials id) tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j =>
          ⌊Argued.error F reruns (key (dz.statement x one w.1 (two w.1) w.2 j)) (p.base w.1 w.2 j) *
            Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum := by
  obtain ⟨E, exact, bounded⟩ := two_stage_core (witness := witness) (first := first) (second := second) (wide := wide)
    (stage := stage) (design := design) (decode₁ := decode₁) (decode₂ := decode₂) (encode := encode)
    coverage F reruns positive key dz x needs child single one two σ widths turns check n d fixed msg₁ msg₂ read₁ read₂
    reply reads read ported tables
  exact ⟨E, exact, Extracted.Bounded.of_accepted bounded fun u hu =>
    replay_of_play prepared factored fixed u.1.1 u.1.2 (read₁ _) (read₂ _) (single u.1)
      (fun q encoded => (reads u.1 q encoded).turns_eq) _ hu⟩

/-! ## At a registered table -/

section Layout

variable {Q : Type} {F : Q → Argued}

/-- `BoundOn` holds of every event inside the one it is stated of, with an extractor of its own. -/
theorem BoundOn.mono {c : Chain} {blocks : ℕ} {r₁ : List ℕ}
    {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}
    {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
    {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval (fun st => Argued.Related F (key st))
      (fun w j => (Verity.Flock.Argument.design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
    [Fintype Q] {reruns : ℕ} {acc acc' : (Fin blocks × Fin 2) × (Argued.Coins F × Argued.Seed F reruns) → Prop}
    (h : BoundOn p read reruns acc) (sub : ∀ u, acc' u → acc u) : BoundOn p read reruns acc' := by
  obtain ⟨E, exact, bounded⟩ := h
  exact ⟨E, exact, Extracted.Bounded.of_accepted bounded sub⟩

open Classical in
/-- **Two-stage SPOT over Flock against any strategy of Core's composed graph, at a registered table: a COUNT.**
`two_stage_core_table` with the accepting event Core's `play` of the graph of the normalized `spot` against `τ`
returning the verdict one. -/
theorem two_stage_core_table_play {t : Table} {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    {key : CircuitStatement (t.chain.circuit (2 * (t.population / 2))) rowCommitment → Q}
    (registered : t.layout = .ok L) (ok : L.check = true) (sixteen : t.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (t.population / 2) → ByteArray)
    (τ : Strategy) (reply : Fin (t.population / 2) → Message) (σ : Fin (t.population / 2) → Fin 2 → Strategy)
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
    {g : Rounds.Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (factored : Factored (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none)) g d first second msg₁ msg₂ turns
      (Rounds.spotRequests design decode₁ decode₂ encode none)
      (fun a r => F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))) τ reply σ)
    (sel : Selects F key (middle t) one two)
    (reads : ∀ (a : Fin (t.population / 2)) (r : Fin 2) (q : Message), encode d (reply a) a a r.val = some q →
      Reads (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).ops
        (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).setting turns check q) :
    BoundOn (prover one two turns σ) (reading (chain_of_table registered).1 (chain_of_table registered).2.1 sel) reruns
      fun u =>
        let k := key (selected (layout t.chain (t.population / 2) (middle t)) one (two u.1.1) u.1.1 u.1.2)
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F k) (u.2.1 k) :=
  BoundOn.mono (two_stage_core_table (witness := witness) (first := first) (second := second) (wide := wide)
      (stage := stage) (design := design) (decode₁ := decode₁) (decode₂ := decode₂) (encode := encode)
      registered ok sixteen reruns positive one two σ widths turns check n d fixed msg₁ msg₂ read₁ read₂ reply sel reads)
    fun u hu => replay_of_play (s := (layout t.chain (t.population / 2) (middle t)).design)
      (j := ⟨u.1.1, u.1.2⟩) prepared factored fixed u.1.1 u.1.2 (read₁ _) (read₂ _) rfl
      (fun q encoded => (reads u.1.1 u.1.2 q encoded).turns_eq) _ hu

open Classical in
/-- **Two-stage SPOT over plain Flock against any strategy of Core's composed graph, from the executable's accepts
and the registration: a COUNT.** `two_stage_core_table_play` with every instance what the executable accepted of a
selected statement (`Child`) and `Selects` discharged from the registration `r`. -/
theorem two_stage_core_registered_play (C : Q → Child) (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (R.table.population / 2) → ByteArray)
    (τ : Strategy) (reply : Fin (R.table.population / 2) → Message)
    (σ : Fin (R.table.population / 2) → Fin 2 → Strategy)
    (r : Verity.Flock.Argument.Registered) (size : r.blocks = R.table.population / 2)
    (registered : ∀ (a i : Fin (R.table.population / 2)) (k : Fin 2),
      ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
        r.setting one (two a) i' k' =
          .ok (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) i
            k))).setting)
    (same : ∀ q, (C q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (C q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (C q).setting.profile.files.tables = R.setting.profile.files.tables)
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {wide : ℕ}
    {stage : Wit → Fin (R.table.population / 2) → List (Fin (R.table.population / 2)) → Option Message}
    {design : Message → Option ((m : Fin (R.table.population / 2) → ℕ) ×
      SPOT.SamplingDesign (Fin (R.table.population / 2)) (Fin 2) m)}
    {decode₁ : Message → Option (Fin (R.table.population / 2))} {decode₂ : Message → Option (Fin 2)}
    {encode : Message → Message → Fin (R.table.population / 2) → Fin (R.table.population / 2) → ℕ →
      Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (n : ℕ)
    (d : Message)
    (fixed : design d = some (layout R.table.chain (R.table.population / 2) (middle R.table)).design.sampler)
    (msg₁ : Fin (R.table.population / 2) → Message) (msg₂ : Fin 2 → Message)
    (read₁ : ∀ a, decode₁ (msg₁ a) = some a) (read₂ : ∀ r, decode₂ (msg₂ r) = some r)
    {g : Rounds.Graph Ask 1}
    (prepared : (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)).graph = .ok g)
    (factored : Factored (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
        (fun _ => moves widths turns check) none)) g d first second msg₁ msg₂ turns
      (Rounds.spotRequests design decode₁ decode₂ encode none)
      (fun a k => (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) a
        k))).instance.argued) τ reply σ)
    (reads : ∀ (a : Fin (R.table.population / 2)) (k : Fin 2) (q : Message),
      encode d (reply a) a a k.val = some q →
      Reads Verity.Flock.Plain.ops
        (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) a k))).setting
        turns check q) :
    BoundOn (F := fun q => (C q).instance.argued) (prover one two turns σ)
      (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)) reruns
      fun u =>
        let k := key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two u.1.1) u.1.1
          u.1.2)
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (C k).instance.argued (u.2.1 k) :=
  two_stage_core_table_play (witness := witness) (first := first) (second := second) (wide := wide)
    (stage := stage) (design := design) (decode₁ := decode₁) (decode₂ := decode₂) (encode := encode)
    accepted ok sixteen reruns positive one two τ reply σ widths turns check n d fixed msg₁ msg₂ read₁ read₂ prepared
    factored (selects_registered C R accepted r size registered same) reads

/-! ## As a rate -/

section Rate

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}
  {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
    rowCommitment Op.eval (fun st => Argued.Related F (key st))
    (fun w j => (Verity.Flock.Argument.design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
  [Fintype Q] {reruns : ℕ}

/-- **The played verdict as a probability, where a block is incorrect.** `h` is a `BoundOn` of the event that Core's
`play` of the composed graph against `τ` returns the verdict one, the instance of block `a` and child `k` being
`F (sel a k)`. If a block is incorrect at the stage-one trace `h`'s extractor returns (`h.harm`), the average over the
sixteen blocks and two children of the probability, over the selected instance's uniform live coins, that the run
returns the verdict one is at most `31/32 + h.knowledge + h.pairTerm`:

* `31/32`: Core's coverage of the sixteen-by-two layout; no assumption;
* `h.knowledge`: the average over the 32 pairs of challenges of Flock's knowledge error at the selected instance and
  its session strategy;
* `h.pairTerm`: `√(80 · pairs) / (32 · |Ω|)`, `pairs` the pairs of runs that read a committed entry two ways; each
  such pair is a collision of the row commitment, returned by `Extracted.unbound_collides`. -/
theorem BoundOn.rate_played (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy) (msg₁ : Fin blocks → Message)
    (msg₂ : Fin 2 → Message) (sel : Fin blocks → Fin 2 → Q)
    (h : BoundOn p read reruns fun u =>
      won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F (sel u.1.1 u.1.2)) (u.2.1 (sel u.1.1 u.1.2)))
    (harm : h.harm) (sixteen : blocks = 16) :
    (∑ a, ∑ k, Claims.Pr fun ω : Live (F (sel a k)).setting => won g d τ (msg₁ a) (msg₂ k) (F (sel a k)) ω) /
        (blocks * 2 : ℕ) ≤ 31 / 32 + (h.knowledge + h.pairTerm) :=
  BoundOn.rate_coord h harm sixteen sel (fun a k ω => won g d τ (msg₁ a) (msg₂ k) (F (sel a k)) ω)
    fun _ _ _ => Iff.rfl

open Classical in
/-- **Failed extraction on the played verdict, as a probability.** With `h` as in `BoundOn.rate_played` and no
hypothesis on the trace: the average over blocks and children of the probability that the run returns the verdict
one, counted where a block the challenges need is not explained by what `h`'s extractor returns
(`h.unexplainedAt`), is at most `h.knowledge + h.pairTerm`. There is no `31/32`: this half is charged to the argument
alone. -/
theorem BoundOn.unexplained_played (g : Rounds.Graph Ask 1) (d : Message) (τ : Strategy)
    (msg₁ : Fin blocks → Message) (msg₂ : Fin 2 → Message) (sel : Fin blocks → Fin 2 → Q)
    (h : BoundOn p read reruns fun u =>
      won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F (sel u.1.1 u.1.2)) (u.2.1 (sel u.1.1 u.1.2)))
    (sixteen : blocks = 16) :
    (∑ a, ∑ k, if h.unexplainedAt (a, k) then
        Claims.Pr fun ω : Live (F (sel a k)).setting => won g d τ (msg₁ a) (msg₂ k) (F (sel a k)) ω else 0) /
        (blocks * 2 : ℕ) ≤ h.knowledge + h.pairTerm :=
  BoundOn.unexplained_coord h sixteen sel (fun a k ω => won g d τ (msg₁ a) (msg₂ k) (F (sel a k)) ω)
    fun _ _ _ => Iff.rfl

end Rate

end Layout

end FlockArgument.Spot
