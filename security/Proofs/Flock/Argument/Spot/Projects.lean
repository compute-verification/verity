import Proofs.Flock.Argument.Spot.Slots
import Proofs.Flock.Argument.Spot.Factor

/-!
# What the normalized `spot` projects

Statements about Core's `normalize` of `Rounds.spot`: no run and no party. `reserves_spot`: the slots of the normalized
`spot` over any argument are the first challenge, the stage-two reply and the second challenge, always active, then
each copy's slots, active while the requests fit the capacity and the copy's index is below their number
(`copyActive`). `projects_spot`: over Flock's session this is `Projects`, so `factored` and the count hold for every
strategy with nothing asked of the composed graph (`two_stage_core_table_any`, `two_stage_core_registered_strategy`).
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Normalize Rounds.Normalized Verity.Flock.Argument Verity.Security

variable {I : Inputs} {p v : Party}

/-- The slots of the three stage messages, and the wires they leave: position `j` of the transcript. -/
theorem reserves_stages (input : Option (List Message)) {α : Type} (first second : I v Message × Nat) (width : Nat)
    (req : I p α) (f : α → (Fin 2 → Message) → Option Message) (active : List Message → Bool) :
    ∃ stageWires : Fin 4 → Normalize.Wire,
      Reserves (fold input (spotStages (.challenge first) (.reply width req f) (.challenge second) :
          Interaction I p v (Fin 1) (Fin 4)) fun i xs => xs[i.val]?.getD []) active 1 stageWires
        [(some first, active), (none, active), (some second, active)] ∧
      ∀ (j : Fin 4) (xs : List Message), stageWires j xs = xs[j.val]?.getD [] := by
  exact ⟨_, by
    unfold spotStages Dataflow.step
    exact reserves_apply input (reserves_challenge input _ _) (reserves_rewire input
      (reserves_apply input (reserves_reply input _ _ _ _) (reserves_rewire input
        (reserves_apply input (reserves_challenge input _ _) (reserves_rewire input (reserves_ret input _ _)))))),
    fun j xs => by
      match j with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ => rfl
      | ⟨2, _⟩ => rfl
      | ⟨3, _⟩ => rfl⟩

/-- When copy `i` of the argument is active in the normalized `spot`: the requests the first four messages make fit
the capacity, and `i` is below their number. -/
def copyActive (capacity : Nat) (requests : Message → Message → Message → Message → Option (List Message))
    (i : Fin capacity) : List Message → Bool := fun xs =>
  (true && Move.controls capacity ((requests ((xs.take 4)[0]?.getD []) ((xs.take 4)[1]?.getD [])
      ((xs.take 4)[2]?.getD []) ((xs.take 4)[3]?.getD [])).map List.length) none == [true]) &&
    Move.controls capacity ((requests ((xs.take 4)[0]?.getD []) ((xs.take 4)[1]?.getD [])
      ((xs.take 4)[2]?.getD []) ((xs.take 4)[3]?.getD [])).map List.length) (some i) == [true]

/-- **The slots of any head followed by Core's `checkStatements`**: the head's slots, then each copy's, active while
the fragment is, the requests `select` reads off the head's wires fit the capacity and the copy's index is below
their number. The head is any interaction with four results; nothing is asked of its moves or their number. -/
theorem reserves_checked (input : Option (List Message)) {S : Type} {head : Interaction I p v S (Fin 4)}
    {x : S → Normalize.Wire} {active : List Message → Bool} {k : Nat} {wires : Fin 4 → Normalize.Wire}
    {held : List (View I v)} (first : Reserves (fold input head x) active k wires held)
    (select : (Fin 4 → Message) → Option (List Message)) (capacity : Nat)
    (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1))
    (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin 1 → Normalize.Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (argument i) y) act k out (E i act)) :
    ∃ out, Reserves (fold input (head.plug ((checkStatements select capacity argument).rewire Sum.inr)) x) active k
      out (held ++ (List.finRange capacity).flatMap fun i => E i fun xs =>
        (active xs && Move.controls capacity
          ((select fun j => wires j (xs.take (k + held.length))).map List.length) none == [true]) &&
        Move.controls capacity
          ((select fun j => wires j (xs.take (k + held.length))).map List.length) (some i) == [true]) := by
  obtain ⟨o, h⟩ := reserves_map input (id : Fin 4 → Fin 4) select argument [true] E each wires active
    (k + held.length)
  unfold checkStatements
  exact ⟨_, Reserves.of_eq (reserves_plug input first (reserves_rewire input (f := Sum.inr)
    (reserves_plug input h (reserves_apply input (reserves_compute input _ _) (reserves_ret input _ _)))))
    (by simp only [List.append_nil]; rfl)⟩

variable {Wit A R B : Type}

/-- **The slots of the normalized `spot`** over any argument whose copies' views `E i` depend on when the copy is
active alone: the three stage messages, always active, then each copy's slots, active by `copyActive`. The instance
of `reserves_checked` at the head `spotStages`. -/
theorem reserves_spot (input : Option (List Message)) (witness : I p Wit) (first second : I v Message × Nat)
    (wide : Nat) (stage : Wit → A → List B → Option Message)
    (design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m))
    (decode₁ : Message → Option A) (decode₂ : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (capacity : Nat) (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1)) (batch : Option Nat)
    (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin 1 → Normalize.Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (argument i) y) act k out (E i act)) :
    ∃ out, Reserves (fold input (spot witness first second wide stage design decode₁ decode₂ encode capacity argument
        batch) fun i xs => xs[i.val]?.getD []) (fun _ => true) 1 out
      ((some first, fun _ => true) :: (none, fun _ => true) :: (some second, fun _ => true) ::
        (List.finRange capacity).flatMap fun i =>
          E i (copyActive capacity (spotRequests design decode₁ decode₂ encode batch) i)) := by
  obtain ⟨stageWires, hY, val⟩ := reserves_stages (I := I) (p := p) (v := v) input first second wide witness
    (fun x (r : Fin 2 → Message) => do
      let ⟨_, s⟩ ← design (r 0)
      let a ← decode₁ (r 1)
      stage x a (s.stageOne a)) (fun _ => true)
  obtain rfl : stageWires = fun j xs => xs[j.val]?.getD [] := funext fun j => funext (val j)
  obtain ⟨o, h⟩ := reserves_checked input hY
    (fun xs : Fin 4 → Message => spotRequests design decode₁ decode₂ encode batch (xs 0) (xs 1) (xs 2) (xs 3))
    capacity argument E each
  exact ⟨o, h⟩

/-- Flock's turns reserve one slot each, with the fragment's `active`. -/
theorem reserves_movesWired (input : Option (List Message)) (widths : Nat → Nat) (check : List Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S) (x : S → Normalize.Wire) (active : List Message → Bool)
      (k : Nat),
      ∃ out, Reserves (fold input (movesWired widths check i w turns) x) active k out
        ((kindsOf i turns).map fun c => (c, active))
  | [], i, S, w, x, active, k =>
    ⟨_, by
      unfold movesWired
      exact reserves_apply input (reserves_compute input _ _) (reserves_ret input _ _)⟩
  | .reply :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_movesWired input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_apply input (reserves_reply input _ _ _ _) h
  | .coins bits :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_movesWired input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_apply input (reserves_challenge input _ _) h

theorem entries_nil (i : Nat) (turns : List Turn) : entries i turns [] = [] := by
  cases turns with
  | nil => rfl
  | cons t ts => cases t <;> rfl

/-- Flock's slots, active from their first position on, project the entries of the messages at their positions. -/
theorem projectViews_kinds (ys : List Message) (act : List Message → Bool) : ∀ (turns : List Turn) (i start : Nat),
    (∀ j, start ≤ j → act (ys.take j) = true) → start + turns.length ≤ ys.length →
    projectViews start ((kindsOf i turns).map fun c => (c, act)) ys =
      entries i turns ((ys.drop start).take turns.length)
  | [], i, start, _, _ => by simp [kindsOf, projectViews, entries_nil]
  | t :: ts, i, start, on, fits => by
    have lt : start < ys.length := by simp only [List.length_cons] at fits; omega
    have ih := projectViews_kinds ys act ts (i + 1) (start + 1) (fun j le => on j (by omega))
      (by simp only [List.length_cons] at fits; omega)
    have split : (ys.drop start).take (ts.length + 1) = ys[start] :: (ys.drop (start + 1)).take ts.length := by
      rw [List.drop_eq_getElem_cons lt, List.take_succ_cons]
    rw [List.length_cons, split]
    cases t with
    | reply =>
      simp only [kindsOf, List.map_cons, projectViews, List.zipIdx_cons, List.filterMap_cons, entries] at ih ⊢
      rw [on start (Nat.le_refl _), ih]
      simp [List.getElem?_eq_getElem lt]
    | coins bits =>
      simp only [kindsOf, List.map_cons, projectViews, List.zipIdx_cons, List.filterMap_cons, entries] at ih ⊢
      rw [on start (Nat.le_refl _), ih]
      simp [List.getElem?_eq_getElem lt]

/-- **The normalized `spot` over Flock's session projects the three stage messages, and where they make one request,
the entries of the first copy's messages**: `Projects`, for every capacity. A computation of Core's `normalize`. -/
theorem projects_spot (witness : Ask "prover" Wit) (first second : Ask "verifier" Message × Nat) (wide : Nat)
    (stage : Wit → A → List B → Option Message)
    (design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m))
    (decode₁ : Message → Option A) (decode₂ : Message → Option R)
    (encode : Message → Message → A → B → Nat → Option Message)
    (widths : Nat → Nat) (turns : List Turn) (check : List Message → Bool) (n : Nat) :
    Projects (normalize (spot witness first second wide stage design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) none)) first second turns
      (spotRequests design decode₁ decode₂ encode none) := by
  intro d xs canonical
  obtain ⟨out, em⟩ := reserves_spot none witness first second wide stage design decode₁ decode₂ encode n
    (fun _ => moves widths turns check) none (fun _ act => (kindsOf 0 turns).map fun c => (c, act))
    (fun i y act k => reserves_movesWired none widths check turns 0 (fun j => j) y act k)
  have views := slots_view _ em
  have len := length_of_canonical _ views canonical
  rw [project_of_views _ views]
  clear canonical views em out
  simp only [List.length_cons] at len
  obtain ⟨x0, x1, x2, rest, rfl⟩ : ∃ x0 x1 x2 rest, xs = x0 :: x1 :: x2 :: rest := by
    rcases xs with _ | ⟨x0, _ | ⟨x1, _ | ⟨x2, rest⟩⟩⟩
    all_goals first
      | exact ⟨_, _, _, _, rfl⟩
      | (exfalso; simp at len; done)
      | (exfalso; simp at len; omega)
  refine ⟨projectViews 4 ((List.finRange n).flatMap fun i => (kindsOf 0 turns).map fun c =>
    (c, copyActive n (spotRequests design decode₁ decode₂ encode none) i)) (d :: x0 :: x1 :: x2 :: rest), ?_, ?_⟩
  · exact projectViews_append _ [(some first, fun _ => true), (none, fun _ => true), (some second, fun _ => true)]
      _ 1
  · rintro ⟨q, one⟩
    simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD_some] at one
    have ctl : ∀ (i : Fin n) (j : Nat), 4 ≤ j →
        copyActive n (spotRequests design decode₁ decode₂ encode none) i
          ((d :: x0 :: x1 :: x2 :: rest).take j) = decide (i.val = 0) := by
      intro i j le
      have pos : 1 ≤ n := by have := i.isLt; omega
      unfold copyActive
      rw [List.take_take, Nat.min_eq_left le]
      simp [one, Move.controls, pos]
    cases n with
    | zero =>
      have : rest = [] := by simpa using len
      subst this
      simp [projectViews, entries_nil]
    | succ n =>
      have long : 4 + turns.length ≤ (d :: x0 :: x1 :: x2 :: rest).length := by
        simp [List.finRange_succ, kindsOf_length] at len ⊢
        omega
      rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map, projectViews_append, List.length_map,
        kindsOf_length]
      rw [projectViews_idle _ _ (4 + turns.length), List.append_nil, projectViews_kinds _ _ turns 0 4 _ long]
      · rfl
      · intro j le
        rw [ctl 0 j le]; rfl
      · intro s mem j le
        obtain ⟨i, -, mem⟩ := List.mem_flatMap.mp mem
        obtain ⟨c, -, rfl⟩ := List.mem_map.mp mem
        show copyActive _ _ (Fin.succ i) _ = false
        rw [ctl _ j (by omega)]
        simp

/-! ## The count against any strategy of Core's composed graph -/

section Headline

open Verity.Security.Sampled

variable {Q : Type}

open Classical in
/-- **Two-stage SPOT over Flock against any strategy of Core's composed graph, at a registered table: a COUNT.**
`two_stage_core_table_strategy` with `Projects` proved (`projects_spot`): nothing is asked of the composed graph but
`0 < n`. -/
theorem two_stage_core_table_any {F : Q → Argued} {t : Table}
    {L : PortLayout (t.chain.circuit (2 * (t.population / 2)))}
    {key : CircuitStatement (t.chain.circuit (2 * (t.population / 2))) rowCommitment → Q}
    (registered : t.layout = .ok L) (ok : L.check = true) (sixteen : t.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (t.population / 2) → ByteArray)
    (τ : Execution.Strategy)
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
    (pos : 0 < n)
    (sel : Selects F key (middle t) one two)
    (reads : ∀ (a : Fin (t.population / 2)) (r : Fin 2) (q : Message),
      encode d (stageReply g d τ (msg₁ a)) a a r.val = some q →
      Reads (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).ops
        (F (key (selected (layout t.chain (t.population / 2) (middle t)) one (two a) a r))).setting turns check q) :
    BoundOn (prover one two turns fun a r => sessionOf g d τ (msg₁ a) (msg₂ r))
      (reading (chain_of_table registered).1 (chain_of_table registered).2.1 sel) reruns
      fun u =>
        let k := key (selected (layout t.chain (t.population / 2) (middle t)) one (two u.1.1) u.1.1 u.1.2)
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (F k) (u.2.1 k) :=
  two_stage_core_table_strategy registered ok sixteen reruns positive one two τ widths turns check n d fixed msg₁ msg₂
    read₁ read₂ prepared pos
    (projects_spot witness first second wide stage design decode₁ decode₂ encode widths turns check n) sel reads

open Classical in
/-- **Two-stage SPOT over plain Flock against any strategy of Core's composed graph, from the executable's accepts
and the registration: a COUNT.** `two_stage_core_table_any` with every instance what the executable accepted of a
selected statement (`Child`) and `Selects` discharged from the registration `r` (`selects_registered`). The prover is
any `Strategy` `τ` of the graph Core compiles from `spot` with Flock's session for each of `n ≥ 1` requests; the
event is Core's `play` of that graph against `τ` returning the verdict one. -/
theorem two_stage_core_registered_strategy (C : Q → Child) (R : Child)
    {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}
    {key : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment → Q}
    (accepted : R.table.layout = .ok L) (ok : L.check = true) (sixteen : R.table.population / 2 = 16) [Fintype Q]
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (one : ByteArray) (two : Fin (R.table.population / 2) → ByteArray)
    (τ : Execution.Strategy)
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
    (pos : 0 < n)
    (reads : ∀ (a : Fin (R.table.population / 2)) (k : Fin 2) (q : Message),
      encode d (stageReply g d τ (msg₁ a)) a a k.val = some q →
      Reads Verity.Flock.Plain.ops
        (C (key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two a) a k))).setting
        turns check q) :
    BoundOn (F := fun q => (C q).instance.argued) (prover one two turns fun a k => sessionOf g d τ (msg₁ a) (msg₂ k))
      (reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
        (selects_registered C R accepted r size registered same)) reruns
      fun u =>
        let k := key (selected (layout R.table.chain (R.table.population / 2) (middle R.table)) one (two u.1.1) u.1.1
          u.1.2)
        won g d τ (msg₁ u.1.1) (msg₂ u.1.2) (C k).instance.argued (u.2.1 k) :=
  two_stage_core_table_any (F := fun q => (C q).instance.argued) accepted ok sixteen reruns positive one two τ widths
    turns check n d fixed msg₁ msg₂ read₁ read₂ prepared pos (selects_registered C R accepted r size registered same)
    reads

end Headline

end FlockArgument.Spot
