module

public import constructions.Flock.Rounds
public import security.Properties.Recursion
public import evidence.Proofs.Reference.Bridge

/-! Flock's interaction numbered, for the proofs. The graph of Rounds is
    scheduled to these rounds, so its execution against any handler is
    `RoundList.interact` on them (`graph_interact`). No construction or
    statement reads this file. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {Op : Nat → Type u} {W : Nat → Type → Type} {I : Inputs} {X Y Z : Type}

theorem scheduleFlat_rewire (p : Dataflow (Instruction Op W) X Y) (f : X → Z) (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    {next : Nat} (inputs : Z → Fin next) :
    scheduleFlat (p.rewire f) wire next inputs = scheduleFlat p wire next (inputs ∘ f) := by
  induction p generalizing next Z with
  | ret refs => rfl
  | loop | cond => rfl
  | letOp instr args rest ih =>
    cases instr with
    | compute => rfl
    | action op =>
      simp only [Dataflow.rewire,scheduleFlat,ih]
      have scope : Sum.elim (Fin.castSucc ∘ inputs) (fun _ : Unit => Fin.last next) ∘ Sum.map f id =
          Sum.elim (Fin.castSucc ∘ inputs ∘ f) (fun _ : Unit => Fin.last next) := by
        funext j; cases j <;> rfl
      rw [scope]
      rfl

/-- A graph of actions alone has no loop to unroll. -/
theorem unroll_of_flat (p : Dataflow (Instruction Op W) X Y) (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    {next : Nat} (inputs : X → Fin next) (ok : (scheduleFlat p wire next inputs).isSome) : p.unrollLoops = p := by
  induction p generalizing next with
  | ret refs => rfl
  | loop | cond => simp [scheduleFlat] at ok
  | letOp instr args rest ih =>
    cases instr with
    | compute => simp [scheduleFlat] at ok
    | action op =>
      simp only [scheduleFlat,Option.bind_eq_bind] at ok
      cases h : scheduleFlat rest wire (next+1)
          (Sum.elim (Fin.castSucc ∘ inputs) (fun _ : Unit => Fin.last next)) with
      | none => simp [h] at ok
      | some r => simp only [Dataflow.unrollLoops]; rw [ih _ (by rw [h]; rfl)]

theorem schedule_of_flat (p : Dataflow (Instruction Op WireFn) X Y) (action : ∀ {k}, Op k → Local I k) {next : Nat}
    (inputs : X → Fin next) {r : RoundList I × (Y → Nat)}
    (ok : scheduleFlat p (fun op => (action op).wire) next inputs = some r) : schedule p action next inputs = some r := by
  unfold schedule
  rw [unroll_of_flat p (fun op => (action op).wire) inputs (by rw [ok]; rfl)]
  exact ok

end Rounds

namespace Verity.Flock.Argument
open Rounds

private theorem normalTurns (check : List Rounds.Message → Bool) (ts : List Turn)
    {S : Type} (i : Nat) (w : Fin (0+i) → S) (prev : Option S)
    (pred : ∀ x, prev = some x → ∃ j : Fin (0+i), j.val+1 = 0+i ∧ w j = x) :
    NormalFrom "prover" "verifier" prev
      (turnsWired [] 0 (fun _ h => nomatch h) check i w ts) := by
  induction ts generalizing i S with
  | nil => simp only [turnsWired,readWired]; exact .verdict _ _
  | cons t ts ih =>
    rw [turnsWired]
    unfold readWired
    refine .send ?_ ?_ ?_
    · intro x hx
      obtain ⟨j,last,rfl⟩ := pred x hx
      have mem : j.val ∈ t.reads [] 0 i := by
        simp [Turn.reads, List.mem_range'] <;> omega
      obtain ⟨k,hk⟩ := List.mem_iff_get.mp mem
      refine ⟨k, congrArg w (Fin.ext ?_)⟩
      simpa [Vector.get, List.get_eq_getElem] using hk
    · cases t with
      | reply => exact .inl rfl
      | coins bits => exact .inr ⟨.coins (0+i), bits, rfl⟩
    · apply ih
      intro x hx
      cases hx
      exact ⟨Fin.last (0+i),rfl,by simp [wired]⟩

/-- Reading the listed positions 0 to n-1 is reading the n wires themselves. -/
theorem readWired_all {I : Inputs} {n : Nat} {S O : Type} {deps : List Nat} (all : deps = List.range n)
    (early : ∀ j ∈ deps, j < n) (act : (k : Nat) → Local I k) (w : Fin n → S) (rest : Protocol (Local I) (S ⊕ Unit) O) :
    readWired deps early (act deps.length) w rest = .letOp (.action (act n)) w rest := by
  have same : ∀ {k : Nat} (size : k = n) (args : Fin k → S), (∀ j, args j = w (Fin.cast size j)) →
      (.letOp (.action (act k)) args rest : Protocol (Local I) S O) = .letOp (.action (act n)) w rest := by
    intro k size args eq
    subst size
    rw [show args = w from funext eq]
  subst all
  exact same List.length_range _ fun j => congrArg w (Fin.ext (by simp [Vector.get]))

/-- The one definition's graph, closed by its verdict, is the turns with
    their reads listed. -/
theorem converse_wired (check : List Rounds.Message → Bool) (seen : List Nat) (start : Nat)
    (all : seen = List.range start) (earlier : ∀ a ∈ seen, a < start) :
    ∀ (ts : List Turn) (i : Nat) {k : Nat} {S : Type} (w : Fin (start+i) → S) (size : start+i+ts.length = k),
      Dataflow.comp (.atom (.action (.test "verifier" check))) ((converse (start+i) w ts size).mapActions Send.native) =
        turnsWired seen start earlier check i w ts
  | [], i, k, S, w, size => by
    subst size
    exact (readWired_all rfl _ (fun _ => .test "verifier" check) w _).symm
  | t :: ts, i, k, S, w, size => by
    have rest := converse_wired check seen start all earlier ts (i+1) (k := k) (wired w)
      (by simp only [List.length_cons] at size; omega)
    have reads : t.reads seen start i = List.range (start+i) := by
      rw [Turn.reads,all,List.range_eq_range',List.range_eq_range',← List.range'_append_1,Nat.zero_add]
    unfold turnsWired
    rw [readWired_all reads _ (fun _ => t.action start i),← rest]
    cases t <;> rfl

theorem graphOf_wired (turns : List Turn) (check : List Rounds.Message → Bool) :
    graphOf turns check = turnsWired [] 0 (fun _ h => nomatch h) check 0 (fun j => j) turns :=
  converse_wired check [] 0 rfl (fun _ h => nomatch h) turns 0 (k := 0 + turns.length) (fun j => j) rfl

theorem graphOf_normal (ts : List Turn) (check : List Rounds.Message → Bool) :
    Normal "prover" "verifier" (graphOf ts check) :=
  ⟨by decide,graphOf_wired ts check ▸ normalTurns check ts 0 id none (by intros; contradiction)⟩

/-- The graph with each wire named once is the chain of `step`s, renamed. -/
theorem turnsWired_eq (check : List Rounds.Message → Bool) (seen : List Nat) (start : Nat)
    (earlier : ∀ a ∈ seen, a < start) (i : Nat) {S : Type} (w : Fin (start+i) → S) (ts : List Turn) :
    turnsWired seen start earlier check i w ts = (turnsFrom seen start earlier i ts (closing check)).rewire w := by
  have next : ∀ {k : Nat} {S : Type} (w : Fin k → S),
      (Sum.map w (id : Unit → Unit) ∘ fun j : Fin (k+1) => if h : j.val < k then Sum.inl ⟨j.val,h⟩ else Sum.inr ()) =
        wired w := by
    intros; funext j; unfold wired; simp only [Function.comp]; split <;> rfl
  induction ts generalizing i S with
  | nil =>
    unfold turnsWired turnsFrom closing readAt readWired Dataflow.step
    simp only [Dataflow.rewire]
    congr 1
    congr 1
    funext j
    simp
  | cons t ts ih =>
    unfold turnsWired turnsFrom readAt readWired Dataflow.step
    simp only [Dataflow.rewire,Dataflow.rewire_rewire,next]
    rw [ih]
    rfl

/-- One action with its wires named once is the `step`, renamed. -/
theorem readWired_eq {I : Inputs} {k : Nat} {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (w : Fin k → S) (rest : Protocol (Local I) (Fin (k+1)) O) :
    readWired deps early a w (rest.rewire (wired w)) = (readAt deps early a rest).rewire w := by
  have next : (Sum.map w (id : Unit → Unit) ∘ fun j : Fin (k+1) => if h : j.val < k then Sum.inl ⟨j.val,h⟩ else Sum.inr ()) =
      wired w := by
    funext j; unfold wired; simp only [Function.comp]; split <;> rfl
  unfold readAt readWired Dataflow.step
  simp only [Dataflow.rewire,Dataflow.rewire_rewire,next]
  rfl

/-- The graph of Rounds is the chain of `step`s. -/
theorem graphOf_steps (turns : List Turn) (check : List Rounds.Message → Bool) :
    graphOf turns check = turnsFrom [] 0 (fun _ h => nomatch h) 0 turns (closing check) := by
  rw [graphOf_wired,turnsWired_eq]
  exact Dataflow.rewire_id _

/-- One listed action is one round, then the rest. -/
theorem scheduleFlat_readAt {I : Inputs} {k : Nat} {O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (rest : Protocol (Local I) (Fin (k+1)) O) :
    scheduleFlat (readAt deps early a rest) (fun a => a.wire) k id =
      (scheduleFlat rest (fun a => a.wire) (k+1) id).map fun r =>
        (a.number deps :: r.1,r.2) := by
  unfold readAt Dataflow.step
  simp only [scheduleFlat,scheduleFlat_rewire]
  have scope : (Sum.elim (Fin.castSucc ∘ id) (fun _ : Unit => Fin.last k) ∘ fun j : Fin (k+1) =>
      if h : j.val < k then Sum.inl ⟨j.val,h⟩ else Sum.inr ()) = id := by
    funext j
    by_cases h : j.val < k
    · simp [h]
    · simp only [Function.comp,h,dite_false,Sum.elim_inr,id]
      exact Fin.ext (by simp; omega)
  have args : List.ofFn (Fin.val ∘ id ∘
      (⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩ : Vector (Fin k) deps.length).get) = deps := by
    apply List.ext_getElem
    · simp
    · intro i h₁ h₂
      simp [Vector.get]
  rw [scope]
  cases scheduleFlat rest (fun a => a.wire) (k+1) id with
  | none => rfl
  | some r =>
    simp only [Option.bind_eq_bind,Option.bind_some,Option.map_some,Local.wire]
    rw [args]
    rfl

/-- Turn i of an interaction that starts at `start`. `seen` are the
    parent's messages the prover has observed. -/
def Turn.round (seen : List Nat) (start i : Nat) : Turn → Round Ask
  | .reply => ⟨"prover", seen ++ List.range' start i, .ask (.reply (start+i)),
      fun m xs => if _ : xs.length = (seen ++ List.range' start i).length then some m else none, false⟩
  | .coins bits => ⟨"verifier", seen ++ List.range' start i, .ask (.coins (start+i)),
      fun c _ => if c.length = bits then some c else none, false⟩

/-- The turns at positions start, start+1, …. -/
def interactionFrom (seen : List Nat) (start : Nat) (turns : List Turn) : RoundList Ask :=
  turns.zipIdx.map fun (t,i) => t.round seen start i

def interaction (turns : List Turn) : RoundList Ask := interactionFrom [] 0 turns

/-- The turns, then one verdict over all their messages. -/
def argument (turns : List Turn) (check : List Rounds.Message → Bool) : RoundList Ask :=
  interaction turns ++ [verdict "verifier" (List.range turns.length) check]

section Laws
variable {I : Inputs} {turns : List Turn} {check : List Rounds.Message → Bool}

theorem interaction_length (seen : List Nat) (start : Nat) :
    (interactionFrom seen start turns).length = turns.length := by
  simp [interactionFrom]

/-- Turns that start at `start`, after that many earlier messages. -/
theorem interaction_valid (seen : List Nat) (start : Nat) (earlier : ∀ a ∈ seen, a < start) :
    (interactionFrom seen start turns).valid start = true := by
  apply List.all_eq_true.mpr
  rintro ⟨r,i⟩ mem
  rw [List.mem_zipIdx_iff_getElem?] at mem
  simp only [interactionFrom, List.getElem?_map, List.getElem?_zipIdx, Nat.zero_add] at mem
  obtain ⟨⟨t,k⟩,found,rfl⟩ := Option.map_eq_some_iff.mp mem
  obtain ⟨-,-,rfl⟩ : ∃ x, turns[i]? = some x ∧ k = i := by
    cases at_ : turns[i]? <;> simp_all
  apply List.all_eq_true.mpr
  intro j hj
  exact decide_eq_true (Turn.reads_lt earlier _ t j (by cases t <;> exact hj))

theorem argument_valid : (argument turns check).valid = true := by
  rw [argument, RoundList.valid_append, valid_verdict, interaction, interaction_valid [] 0 (by simp), interaction_length]
  simp

end Laws

variable {turns : List Turn} {check : List Rounds.Message → Bool}

theorem Turn.round_eq (seen : List Nat) (start i : Nat) (t : Turn) :
    t.round seen start i =
      (t.action start i (k := (t.reads seen start i).length)).number (t.reads seen start i) := by
  cases t <;> rfl

/-- The turns from position start+i are scheduled to their rounds, then the
    verdict over every message. -/
theorem turnsFrom_scheduled (check : List Rounds.Message → Bool) (seen : List Nat) (start : Nat)
    (earlier : ∀ a ∈ seen, a < start) :
    ∀ (i : Nat) (ts : List Turn),
      scheduleFlat (turnsFrom seen start earlier i ts (closing check)) (fun a => a.wire) (start+i) id =
        some ((ts.zipIdx i).map (fun x => x.1.round seen start x.2) ++
          [⟨"verifier",List.range (start+i+ts.length),.none,fun _ xs => some [check xs],false⟩],
          fun _ => start+i+ts.length)
  | i, [] => by
    unfold turnsFrom closing
    rw [scheduleFlat_readAt]
    rfl
  | i, t :: ts => by
    unfold turnsFrom
    rw [scheduleFlat_readAt]
    have rest := turnsFrom_scheduled check seen start earlier (i+1) ts
    have size : start + (i+1) + ts.length = start + i + (t :: ts).length := by simp; omega
    rw [size] at rest
    change scheduleFlat _ _ (start+i+1) id = _ at rest
    rw [rest,Option.map_some,List.zipIdx_cons,List.map_cons,List.cons_append,← Turn.round_eq]

/-- The graph of Rounds is scheduled to `argument`. -/
theorem graph_scheduled (turns : List Turn) (check : List Rounds.Message → Bool) :
    schedule (graphOf turns check) (fun a => a) 0 id =
      some ((argument turns check).unmark,fun _ => turns.length) := by
  rw [graphOf_steps]
  apply schedule_of_flat
  have ok := turnsFrom_scheduled check [] 0 (fun _ h => nomatch h) 0 turns
  simp only [Nat.zero_add] at ok
  change scheduleFlat (turnsFrom [] 0 (fun _ h => nomatch h) 0 turns (closing check)) _ 0 id = _ at ok
  rw [ok]
  have same : ∀ ts : List Turn, ∀ i, ((ts.zipIdx i).map fun x => x.1.round [] 0 x.2).map
      (fun r : Round Ask => {r with output := false}) = (ts.zipIdx i).map fun x => x.1.round [] 0 x.2 := by
    intro ts i
    rw [List.map_map]
    apply List.map_congr_left
    rintro ⟨t,j⟩ -
    cases t <;> rfl
  simp only [argument,interaction,interactionFrom,RoundList.unmark,List.map_append,same]
  rfl

/-- **Flock's graph at execution.** Against every handler its run is
    `RoundList.interact` on `argument`: the verdict is the entry after the
    turns and the record is the history. -/
theorem graph_interact {m : Type → Type} [Monad m] [LawfulMonad m] [MonadExceptOf String m]
    (turns : List Turn) (check : List Rounds.Message → Bool) (reply : Handler Ask m) :
    (graphOf turns check).interact reply Fin.elim0 =
      (do let h ← (argument turns check).interact (Handler.numbered reply)
          pure (h[turns.length]?.join,h)) :=
  Protocol.interact_closed _ (graph_scheduled turns check) reply

/-- A round of the numbered argument is the verifier's, or the prover's
    at a position that reads every earlier message. -/
theorem argument_round {i : Nat} {r : Round Ask} (at_ : (argument turns check)[i]? = some r) :
    r.party = "verifier" ∨ (r.party = "prover" ∧ r.dependencies.length = i) := by
  unfold argument interaction interactionFrom at at_
  by_cases lt : i < turns.length
  · rw [List.getElem?_append_left (by simpa using lt)] at at_
    have here : turns[i]? = some turns[i] := List.getElem?_eq_getElem lt
    simp only [List.getElem?_map,List.getElem?_zipIdx,Nat.zero_add,here,Option.map_some,Option.some.injEq] at at_
    rw [← at_]
    cases turns[i] with
    | coins => exact .inl rfl
    | reply => exact .inr ⟨rfl,by simp [Turn.round]⟩
  · rw [List.getElem?_append_right (by simpa using Nat.le_of_not_lt lt)] at at_
    simp only [List.length_map,List.length_zipIdx] at at_
    cases e : i - turns.length with
    | zero =>
      rw [e] at at_
      obtain rfl : verdict "verifier" (List.range turns.length) check = r := by simpa using at_
      exact .inl rfl
    | succ n => rw [e] at at_; simp at at_

end Verity.Flock.Argument
