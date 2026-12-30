module

public import Proofs.Constructions.Flock.Spot.Slots
public import Proofs.Constructions.Flock.Spot.Protocol
public import constructions.Spot.Protocol

/-!
# What the normalized SPOT projects, for any sequence of stages

Core's `normalize` of `Constructions.Spot.spot` over Flock's session, with no run or party: the stages' slots
(`reserves_stages`), then each copy's, active by `leafActive` (`views_spot`), and the projection of a canonical padded
transcript (`project_spot`).
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Normalize Rounds.Normalized Verity.Flock.Argument
open Constructions.Spot (Stage)

variable {I : Inputs} {p v : Party} {X : Type}

/-- The turns of the stages: each challenge, then its reply where the stage has one. -/
def stageKinds : List (Stage I v X) → List (Kind I v)
  | [] => []
  | ⟨c, none⟩ :: rest => some c :: stageKinds rest
  | ⟨c, some _⟩ :: rest => some c :: none :: stageKinds rest

theorem scope_stages : ∀ (ss : List (Stage I v X)) (i : Nat),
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
    ∀ (ss : List (Stage I v X)) (i : Nat) (latest : Fin i) (x : Fin i → Normalize.Wire),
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
    exact reserves_action input (reserves_challenge input c _) (reserves_rewire input h)
  | ⟨c, some r⟩ :: rest, i, latest, x, hx => by
    obtain ⟨out, h, ho⟩ := reserves_stages input witness active rest (i + 1 + 1) (Fin.last (i + 1)) _
      (wire_snoc _ (wire_snoc x hx))
    refine ⟨out, ?_, ho⟩
    show Reserves (fold input (.step (.challenge c) #v[latest] <|
      .step (.reply r.width witness fun x xs => r.message x (List.ofFn xs)) (Constructions.Spot.wires (i + 1)) <|
        Constructions.Spot.stages witness rest (i + 1 + 1) (Fin.last (i + 1))) x) active i out _
    unfold Dataflow.step
    exact reserves_action input (reserves_challenge input c _) (reserves_rewire input
      (reserves_action input (reserves_reply input _ _ _ _) (reserves_rewire input h)))

/-- When copy `i` of the base argument is active in the normalized SPOT: the requests the declaration and the head's
`h` messages select fit the capacity, and `i` is below their number. -/
def leafActive (h : Nat) (select : List Message → Option (List Message)) (capacity : Nat) (i : Fin capacity) :
    List Message → Bool := fun xs =>
  (true && Protocol.controls capacity ((select (List.ofFn fun j : Fin (1 + h) =>
      (xs.take (1 + h))[j.val]?.getD [])).map List.length) none == [true]) &&
    Protocol.controls capacity ((select (List.ofFn fun j : Fin (1 + h) =>
      (xs.take (1 + h))[j.val]?.getD [])).map List.length) (some i) == [true]

/-! ## The projection -/

/-- Slots active from their first position on project the messages at their positions. -/
theorem projectViews_on (ys : List Message) (act : List Message → Bool) : ∀ (ks : List (Kind I v)) (start : Nat),
    (∀ j, start ≤ j → act (ys.take j) = true) → start + ks.length ≤ ys.length →
    projectViews start (ks.map fun c => (c, act)) ys = ks.zip ((ys.drop start).take ks.length)
  | [], _, _, _ => by simp [projectViews]
  | c :: ks, start, on, fits => by
    have lt : start < ys.length := by simp only [List.length_cons] at fits; omega
    have ih := projectViews_on ys act ks (start + 1) (fun j le => on j (by omega))
      (by simp only [List.length_cons] at fits; omega)
    rw [List.length_cons, List.drop_eq_getElem_cons lt, List.take_succ_cons]
    simp only [List.map_cons, projectViews, List.zipIdx_cons, List.filterMap_cons] at ih ⊢
    rw [on start (Nat.le_refl _), ih]
    simp [List.getElem?_eq_getElem lt]

/-- The entries of the first `m` copies' messages, each `turns.length` long, from position `start`. -/
def leafEntries (turns : List Turn) (ys : List Message) : Nat → Nat → Transcript Ask "verifier"
  | _, 0 => []
  | start, m + 1 =>
    entries 0 turns ((ys.drop start).take turns.length) ++ leafEntries turns ys (start + turns.length) m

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
    rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map, projectViews_append, List.length_map, kindsOf_length,
      projectViews_on ys _ _ start (fun j hj => by simpa using on 0 j (by omega)) (by rwa [kindsOf_length]), kindsOf_length]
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
    simp

/-- Flock's turns reserve one slot each, with the fragment's `active`. -/
theorem reserves_turns (input : Option (List Message)) (widths : Nat → Nat) (check : List Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S) (x : S → Normalize.Wire)
      (active : List Message → Bool) (k : Nat),
      ∃ out, Reserves (fold input (movesWired widths check i w turns) x) active k out
        ((kindsOf i turns).map fun c => (c, active))
  | [], i, S, w, x, active, k =>
    ⟨_, by
      unfold movesWired
      exact reserves_action input (reserves_compute input _ _) (reserves_ret input _ _)⟩
  | .reply :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_turns input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_action input (reserves_reply input _ _ _ _) h
  | .coins bits :: ts, i, S, w, x, active, k => by
    obtain ⟨o, h⟩ := reserves_turns input widths check ts (i + 1) (wired w)
      (Sum.elim x fun _ => (fun xs : List Message => xs[k]?.getD [])) active (k + 1)
    refine ⟨o, ?_⟩
    unfold movesWired
    exact reserves_action input (reserves_challenge input _ _) h

variable {Wit : Type} (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
  (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
  (check : List Message → Bool) (n : Nat)

/-- **The slots of the normalized SPOT over Flock's session**, as `project` reads them: the stages', always active, then
each copy's, active by `leafActive`. -/
theorem views_spot :
    (Normalize.schedule (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).slots.map view =
      ((stageKinds ss).map fun c => (c, fun _ => true)) ++ (List.finRange n).flatMap fun i =>
        (kindsOf 0 turns).map fun c => (c, leafActive (stageKinds ss).length select n i) := by
  obtain ⟨wires, head, val⟩ := reserves_stages (p := "prover") none witness (fun _ => true) ss 1 0
    (fun i xs => xs[i.val]?.getD []) (fun _ => rfl)
  obtain rfl : wires = fun j xs => xs[j.val]?.getD [] := funext val
  obtain ⟨_, copies⟩ := reserves_map none (id : Fin (Constructions.Spot.scope ss 1) → _) (fun xs => select (List.ofFn xs))
    (fun _ : Fin n => moves widths turns check) [true] (fun _ act => (kindsOf 0 turns).map fun c => (c, act))
    (fun _ y act k => reserves_turns none widths check turns 0 (fun j => j) y act k)
    (fun j xs => xs[j.val]?.getD []) (fun _ => true) (1 + ((stageKinds ss).map fun c => (c, fun _ : List Message => true)).length)
  refine slots_view _ (Reserves.of_eq (reserves_comp none head
    (reserves_comp none copies (reserves_action none (reserves_compute none _ _) (reserves_ret none _ _)))) ?_)
  have scope := scope_stages ss 1
  simp only [List.append_nil, List.length_map]
  unfold leafActive
  generalize Constructions.Spot.scope ss 1 = m at scope
  subst scope
  rfl

/-- The length of a canonical padded transcript: the declaration, the head's messages, and every copy's. -/
theorem length_spot {d : Message} {xs : List Message}
    (canonical : (Normalize.schedule (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical
      (d :: xs) = true) :
    xs.length = (stageKinds ss).length + n * turns.length := by
  have len := length_of_canonical _ (views_spot witness ss select widths turns check n) canonical
  simp only [List.length_cons, List.length_append, List.length_map, List.length_flatMap, kindsOf_length,
    List.map_const', List.sum_replicate_nat, List.length_finRange] at len
  omega

/-- **What the normalized SPOT over Flock's session projects**, for any stages, `select` and capacity: of a canonical
padded transcript `d :: xs`, the head's messages with their turns, then each requested copy's entries. -/
theorem project_spot {d : Message} {xs : List Message}
    (canonical : (Normalize.schedule (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical
      (d :: xs) = true) :
    ∃ tail, (Normalize.schedule (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).project (d :: xs) =
        (stageKinds ss).zip (xs.take (stageKinds ss).length) ++ tail ∧
      ∀ qs, select (d :: xs.take (stageKinds ss).length) = some qs → qs.length ≤ n →
        tail = leafEntries turns (d :: xs) (1 + (stageKinds ss).length) qs.length := by
  have len := length_spot witness ss select widths turns check n canonical
  rw [project_of_views _ (views_spot witness ss select widths turns check n), projectViews_append, List.length_map,
    projectViews_on _ _ _ 1 (fun _ _ => rfl) (by simp only [List.length_cons]; omega)]
  refine ⟨_, rfl, fun qs asked fits => projectViews_copies _ turns qs.length (1 + (stageKinds ss).length) n _ _
    (Nat.le_refl _) fits (fun i j hj => ?_) (by simp only [List.length_cons]; omega)⟩
  have head : (((d :: xs).take j).take (1 + (stageKinds ss).length)) = d :: xs.take (stageKinds ss).length := by
    rw [List.take_take, Nat.min_eq_left hj, Nat.add_comm, List.take_succ_cons]
  unfold leafActive
  rw [ofFn_positions _ _ (by rw [head, List.length_cons, List.length_take]; omega), head, asked]
  simp [Protocol.controls, fits]

end FlockArgument.Spot
