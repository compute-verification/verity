import Proofs.Flock.Argument.Spot.Slots
import Proofs.Flock.Argument.Spot.Replay
import constructions.Spot.Protocol

/-!
# What the normalized SPOT projects, for any sequence of stages

Statements about Core's `normalize` of `Spot.spot` (`experimental/constructions/Spot/Protocol.lean`): no run and no
party. `reserves_stages`: the stages reserve one slot for each challenge and each reply, always active, and leave
position `j` of the transcript on wire `j`. `reserves_spot`: after them each copy of the base argument reserves its
slots, active while the requests the head's messages select fit the capacity and the copy's index is below their
number (`leafActive`). `project_spot`: over Flock's session, the projection of a canonical padded transcript is the
head's messages, then the entries of each requested copy's messages in order.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Normalize Rounds.Normalized Verity.Flock.Argument

variable {I : Inputs} {p v : Party} {X : Type}

/-- The turns of the stages: each challenge, then its reply where the stage has one. -/
def stageKinds : List (Constructions.Spot.Stage I v X) → List (Kind I v)
  | [] => []
  | ⟨c, none⟩ :: rest => some c :: stageKinds rest
  | ⟨c, some _⟩ :: rest => some c :: none :: stageKinds rest

theorem scope_stages : ∀ (ss : List (Constructions.Spot.Stage I v X)) (i : Nat),
    Constructions.Spot.scope ss i = i + (stageKinds ss).length
  | [], _ => rfl
  | ⟨_, none⟩ :: rest, i => by
    rw [Constructions.Spot.scope, scope_stages rest, stageKinds, List.length_cons]; omega
  | ⟨_, some _⟩ :: rest, i => by
    rw [Constructions.Spot.scope, scope_stages rest, stageKinds, List.length_cons, List.length_cons]; omega

/-- The scope after one more message, when every wire is its position of the transcript. -/
theorem wire_snoc {i : Nat} (x : Fin i → Normalize.Wire) (hx : ∀ j, x j = fun xs => xs[j.val]?.getD [])
    (j : Fin (i + 1)) :
    ((Sum.elim x fun _ : Unit => (fun xs : List Message => xs[i]?.getD [])) ∘
        fun j : Fin (i + 1) => if h : j.val < i then Sum.inl ⟨j.val, h⟩ else Sum.inr ()) j =
      fun xs => xs[j.val]?.getD [] := by
  simp only [Function.comp]
  split
  · next h => exact hx ⟨j.val, h⟩
  · next h =>
    have : j.val = i := by omega
    simp [this]

/-- **The slots of the stages**, from position `i` with wire `j` position `j` of the transcript: one slot for each
challenge and each reply, active while the fragment is, and every wire they leave is its position. -/
theorem reserves_stages (input : Option (List Message)) (witness : I p X) (active : List Message → Bool) :
    ∀ (ss : List (Constructions.Spot.Stage I v X)) (i : Nat) (latest : Fin i) (x : Fin i → Normalize.Wire),
      (∀ j, x j = fun xs => xs[j.val]?.getD []) →
      ∃ out : Fin (Constructions.Spot.scope ss i) → Normalize.Wire,
        Reserves (fold input (Constructions.Spot.stages witness ss i latest) x) active i out
          ((stageKinds ss).map fun c => (c, active)) ∧ ∀ j, out j = fun xs => xs[j.val]?.getD []
  | [], i, latest, x, hx => ⟨x ∘ id, reserves_ret input id x, hx⟩
  | ⟨c, none⟩ :: rest, i, latest, x, hx => by
    obtain ⟨out, h, ho⟩ := reserves_stages input witness active rest (i + 1) (Fin.last i) _ (wire_snoc x hx)
    refine ⟨out, ?_, ho⟩
    show Reserves (fold input (.step (.challenge c) #v[latest]
      (Constructions.Spot.stages witness rest (i + 1) (Fin.last i))) x) active i out _
    unfold Dataflow.step
    exact reserves_apply input (reserves_challenge input c _) (reserves_rewire input h)
  | ⟨c, some r⟩ :: rest, i, latest, x, hx => by
    obtain ⟨out, h, ho⟩ := reserves_stages input witness active rest (i + 1 + 1) (Fin.last (i + 1)) _
      (wire_snoc _ (wire_snoc x hx))
    refine ⟨out, ?_, ho⟩
    show Reserves (fold input (.step (.challenge c) #v[latest] <|
      .step (.reply r.width witness fun x xs => r.message x (List.ofFn xs)) (Constructions.Spot.wires (i + 1)) <|
        Constructions.Spot.stages witness rest (i + 1 + 1) (Fin.last (i + 1))) x) active i out _
    unfold Dataflow.step
    exact reserves_apply input (reserves_challenge input c _) (reserves_rewire input
      (reserves_apply input (reserves_reply input _ _ _ _) (reserves_rewire input h)))

/-- **The slots of any head followed by `Spot.check`**: the head's slots, then each copy's, active while the fragment
is, the requests `select` reads off the head's wires fit the capacity and the copy's index is below their number. The
head is any interaction; nothing is asked of its moves or their number. -/
theorem reserves_check (input : Option (List Message)) {S : Type} {m : Nat} {head : Interaction I p v S (Fin m)}
    {x : S → Normalize.Wire} {active : List Message → Bool} {k : Nat} {wires : Fin m → Normalize.Wire}
    {held : List (View I v)} (first : Reserves (fold input head x) active k wires held)
    (select : (Fin m → Message) → Option (List Message)) (capacity : Nat)
    (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1))
    (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin 1 → Normalize.Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (argument i) y) act k out (E i act)) :
    ∃ out, Reserves (fold input (head.plug ((Constructions.Spot.check select capacity argument).rewire Sum.inr)) x) active k
      out (held ++ (List.finRange capacity).flatMap fun i => E i fun xs =>
        (active xs && Move.controls capacity
          ((select fun j => wires j (xs.take (k + held.length))).map List.length) none == [true]) &&
        Move.controls capacity
          ((select fun j => wires j (xs.take (k + held.length))).map List.length) (some i) == [true]) := by
  obtain ⟨o, h⟩ := reserves_map input (id : Fin m → Fin m) select argument [true] E each wires active
    (k + held.length)
  unfold Constructions.Spot.check
  exact ⟨_, Reserves.of_eq (reserves_plug input first (reserves_rewire input (f := Sum.inr)
    (reserves_plug input h (reserves_apply input (reserves_compute input _ _) (reserves_ret input _ _)))))
    (by simp only [List.append_nil]; rfl)⟩

/-- When copy `i` of the base argument is active in the normalized SPOT: the requests the declaration and the head's
`h` messages select fit the capacity, and `i` is below their number. -/
def leafActive (h : Nat) (select : List Message → Option (List Message)) (capacity : Nat) (i : Fin capacity) :
    List Message → Bool := fun xs =>
  (true && Move.controls capacity ((select (List.ofFn fun j : Fin (1 + h) =>
      (xs.take (1 + h))[j.val]?.getD [])).map List.length) none == [true]) &&
    Move.controls capacity ((select (List.ofFn fun j : Fin (1 + h) =>
      (xs.take (1 + h))[j.val]?.getD [])).map List.length) (some i) == [true]

/-- **The slots of the normalized SPOT** over any stages and any argument whose copies' views `E i` depend on when
the copy is active alone: the stages' slots, always active, then each copy's, active by `leafActive`. -/
theorem reserves_spot (input : Option (List Message)) (witness : I p X) (ss : List (Constructions.Spot.Stage I v X))
    (select : List Message → Option (List Message)) (capacity : Nat)
    (argument : Fin capacity → Interaction I p v (Fin 1) (Fin 1))
    (E : Fin capacity → (List Message → Bool) → List (View I v))
    (each : ∀ (i : Fin capacity) (y : Fin 1 → Normalize.Wire) (act : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (argument i) y) act k out (E i act)) :
    ∃ out, Reserves (fold input (Constructions.Spot.spot witness ss select capacity argument)
        fun i xs => xs[i.val]?.getD []) (fun _ => true) 1 out
      (((stageKinds ss).map fun c => (c, fun _ => true)) ++ (List.finRange capacity).flatMap fun i =>
        E i (leafActive (stageKinds ss).length select capacity i)) := by
  obtain ⟨wires, hY, val⟩ := reserves_stages (p := p) input witness (fun _ => true) ss 1 0
    (fun i xs => xs[i.val]?.getD []) (fun _ => rfl)
  obtain rfl : wires = fun j xs => xs[j.val]?.getD [] := funext val
  obtain ⟨o, h⟩ := reserves_check input hY (fun xs => select (List.ofFn xs)) capacity argument E each
  refine ⟨o, Reserves.of_eq h ?_⟩
  have scope := scope_stages ss 1
  simp only [List.length_map]
  unfold leafActive
  generalize Constructions.Spot.scope ss 1 = m at scope
  subst scope
  rfl

/-! ## The projection -/

/-- Slots that are always active project the messages at their positions. -/
theorem projectViews_on (ys : List Message) : ∀ (ks : List (Kind I v)) (start : Nat),
    start + ks.length ≤ ys.length →
    projectViews start (ks.map fun c => (c, fun _ => true)) ys = ks.zip ((ys.drop start).take ks.length)
  | [], _, _ => by simp [projectViews]
  | c :: ks, start, fits => by
    have lt : start < ys.length := by simp only [List.length_cons] at fits; omega
    have ih := projectViews_on ys ks (start + 1) (by simp only [List.length_cons] at fits; omega)
    have split : (ys.drop start).take (ks.length + 1) = ys[start] :: (ys.drop (start + 1)).take ks.length := by
      rw [List.drop_eq_getElem_cons lt, List.take_succ_cons]
    rw [List.length_cons, split]
    simp only [List.map_cons, projectViews, List.zipIdx_cons, List.filterMap_cons] at ih ⊢
    rw [ih]
    simp [List.getElem?_eq_getElem lt]

/-- The entries of the first `m` copies' messages, each `turns.length` long, from position `start`. -/
def leafEntries (turns : List Turn) (ys : List Message) : Nat → Nat → Transcript Ask "verifier"
  | _, 0 => []
  | start, m + 1 =>
    entries 0 turns ((ys.drop start).take turns.length) ++ leafEntries turns ys (start + turns.length) m

theorem kindsOf_length' : ∀ (turns : List Turn) (i : Nat), (kindsOf i turns).length = turns.length
  | [], _ => rfl
  | .reply :: turns, i => by simp [kindsOf, kindsOf_length' turns]
  | .coins bits :: turns, i => by simp [kindsOf, kindsOf_length' turns]

theorem entries_nil' (i : Nat) (turns : List Turn) : entries i turns [] = [] := by
  cases turns with
  | nil => rfl
  | cons t ts => cases t <;> rfl

/-- Flock's slots, active from their first position on, project the entries of the messages at their positions. -/
theorem projectViews_turns (ys : List Message) (act : List Message → Bool) : ∀ (turns : List Turn) (i start : Nat),
    (∀ j, start ≤ j → act (ys.take j) = true) → start + turns.length ≤ ys.length →
    projectViews start ((kindsOf i turns).map fun c => (c, act)) ys =
      entries i turns ((ys.drop start).take turns.length)
  | [], i, start, _, _ => by simp [kindsOf, projectViews, entries_nil']
  | t :: ts, i, start, on, fits => by
    have lt : start < ys.length := by simp only [List.length_cons] at fits; omega
    have ih := projectViews_turns ys act ts (i + 1) (start + 1) (fun j le => on j (by omega))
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

/-- Copies of Flock's slots, each active from `from_` on exactly when its index is below `m`, project the entries of
the first `m` copies' messages. -/
theorem projectViews_copies (ys : List Message) (turns : List Turn) (m from_ : Nat) :
    ∀ (n : Nat) (act : Fin n → List Message → Bool) (start : Nat), from_ ≤ start → m ≤ n →
    (∀ (i : Fin n) (j : Nat), from_ ≤ j → act i (ys.take j) = decide (i.val < m)) →
    start + n * turns.length ≤ ys.length →
    projectViews start ((List.finRange n).flatMap fun i => (kindsOf 0 turns).map fun c => (c, act i)) ys =
      leafEntries turns ys start m := by
  induction m generalizing from_ with
  | zero =>
    intro n act start le _ on _
    refine projectViews_idle _ _ _ fun s mem j hj => ?_
    obtain ⟨i, -, mem⟩ := List.mem_flatMap.mp mem
    obtain ⟨c, -, rfl⟩ := List.mem_map.mp mem
    simpa using on i j (by omega)
  | succ m ih =>
    intro n act start le fits on long
    obtain ⟨n, rfl⟩ : ∃ n', n = n' + 1 := ⟨n - 1, by omega⟩
    have room : start + turns.length ≤ ys.length := by
      rw [Nat.succ_mul] at long; omega
    rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map, projectViews_append, List.length_map,
      kindsOf_length', projectViews_turns ys _ turns 0 start (fun j hj => by simpa using on 0 j (by omega)) room]
    show _ ++ projectViews (start + turns.length)
      ((List.finRange n).flatMap fun i => (kindsOf 0 turns).map fun c => (c, act i.succ)) ys = _
    rw [ih from_ n (fun i => act i.succ) (start + turns.length) (by omega) (by omega)
      (fun i j hj => by simpa using on i.succ j hj) (by rw [Nat.succ_mul] at long; omega)]
    rfl

/-- A list is the messages at its positions. -/
theorem ofFn_positions (m : Nat) (l : List Message) (len : l.length = m) :
    (List.ofFn fun j : Fin m => l[j.val]?.getD []) = l := by
  subst len
  apply List.ext_getElem
  · simp
  · intro k h₁ h₂
    simp [List.getElem?_eq_getElem h₂]

/-- Flock's turns reserve one slot each, with the fragment's `active`. -/
theorem reserves_turns (input : Option (List Message)) (widths : Nat → Nat) (check : List Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S) (x : S → Normalize.Wire)
      (active : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (movesWired widths check i w turns) x) active k out
        ((kindsOf i turns).map fun c => (c, active))
  | [], i, S, w, x, active, k =>
    ⟨_, by
      unfold movesWired
      exact reserves_apply input (reserves_compute input _ _) (reserves_ret input _ _)⟩
  | .reply :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_turns input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_apply input (reserves_reply input _ _ _ _) h
  | .coins bits :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_turns input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_apply input (reserves_challenge input _ _) h

variable {Wit : Type}

/-- The slots of the normalized SPOT over Flock's session, as `project` reads them. -/
theorem views_spot (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) :
    (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).slots.map view =
      ((stageKinds ss).map fun c => (c, fun _ => true)) ++ (List.finRange n).flatMap fun i =>
        (kindsOf 0 turns).map fun c => (c, leafActive (stageKinds ss).length select n i) := by
  obtain ⟨out, em⟩ := reserves_spot none witness ss select n (fun _ => moves widths turns check)
    (fun _ act => (kindsOf 0 turns).map fun c => (c, act))
    (fun i y act k => reserves_turns none widths check turns 0 (fun j => j) y act k)
  exact slots_view _ em

/-- The length of a canonical padded transcript: the declaration, the head's messages, and every copy's. -/
theorem length_spot (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) {d : Message} {xs : List Message}
    (canonical : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical
      (d :: xs) = true) :
    xs.length = (stageKinds ss).length + n * turns.length := by
  have len := length_of_canonical _ (views_spot witness ss select widths turns check n) canonical
  simp only [List.length_cons, List.length_append, List.length_map, List.length_flatMap, kindsOf_length',
    List.map_const', List.sum_replicate_nat, List.length_finRange] at len
  omega

/-- **What the normalized SPOT over Flock's session projects**, for any stages, any `select` and every capacity: of
a canonical padded transcript `d :: xs` whose head messages select the requests `qs`, at most the capacity, the
head's messages with their turns, then the entries of each requested copy's messages in order. A computation of
Core's `normalize`. -/
theorem project_spot (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) {d : Message} {xs : List Message}
    (canonical : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical
      (d :: xs) = true)
    {qs : List Message} (asked : select (d :: xs.take (stageKinds ss).length) = some qs) (fits : qs.length ≤ n) :
    (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).project (d :: xs) =
      (stageKinds ss).zip (xs.take (stageKinds ss).length) ++
        leafEntries turns (d :: xs) (1 + (stageKinds ss).length) qs.length := by
  have len := length_spot witness ss select widths turns check n canonical
  rw [project_of_views _ (views_spot witness ss select widths turns check n), projectViews_append, List.length_map,
    projectViews_on _ _ 1 (by simp only [List.length_cons]; omega)]
  congr 1
  refine projectViews_copies _ turns qs.length (1 + (stageKinds ss).length) n _ _ (Nat.le_refl _) fits
    (fun i j hj => ?_) (by simp only [List.length_cons]; omega)
  have head : (((d :: xs).take j).take (1 + (stageKinds ss).length)) = d :: xs.take (stageKinds ss).length := by
    rw [List.take_take, Nat.min_eq_left hj, Nat.add_comm, List.take_succ_cons]
  unfold leafActive
  rw [ofFn_positions _ _ (by rw [head, List.length_cons, List.length_take]; omega), head, asked]
  simp [Move.controls, fits]

end FlockArgument.Spot
