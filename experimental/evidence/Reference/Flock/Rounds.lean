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

theorem scheduleFlat_rewire (p : Dataflow.Program (Instruction Op W) Empty X Y) (f : X → Z) (wire : ∀ {k}, Op k → (Fin k → Nat) → Round I)
    {next : Nat} (inputs : Z → Fin next) :
    scheduleFlat (p.rewire f) wire next inputs = scheduleFlat p wire next (inputs ∘ f) := by
  unfold scheduleFlat Dataflow.Program.rewire
  rw [scheduleWires]
  have same : (Fin.val ∘ inputs) ∘ f = Fin.val ∘ inputs ∘ f := rfl
  rw [same]
  cases scheduleWires p wire next (Fin.val ∘ inputs ∘ f) with
  | none => rfl
  | some r => simp [scheduleWires]

end Rounds

namespace Verity.Flock.Argument
open Rounds

private theorem normalTurns (check : List Rounds.Message → Bool) (ts : List Turn)
    {S : Type} (i : Nat) (w : Fin (0+i) → S) (prev : Option S)
    (pred : ∀ x, prev = some x → ∃ j : Fin (0+i), j.val+1 = 0+i ∧ w j = x) :
    NormalFrom "prover" "verifier" prev
      (turnsWired [] 0 (fun _ h => nomatch h) check i w ts) true := by
  induction ts generalizing i S with
  | nil => simp only [turnsWired,readWired]; exact .verdict _ _
  | cons t ts ih =>
    rw [turnsWired]
    unfold readWired
    refine .send ?_ ?_ ?_
    · intro x hx
      obtain ⟨j,last,rfl⟩ := pred x hx
      have mem : j.val ∈ t.reads [] 0 i := by
        cases t with
        | reply => simp [Turn.reads, List.mem_range'] <;> omega
        | coins => simp only [Turn.reads, ← last, before, List.mem_singleton]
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

theorem graphOf_normal (ts : List Turn) (check : List Rounds.Message → Bool) :
    Normal "prover" "verifier" (graphOf ts check) :=
  ⟨by decide,normalTurns check ts 0 id none (by intros; contradiction)⟩

/-- Older addresses are unchanged when a new reply is appended. -/
def extend {k : Nat} {S : Type} (ids : S → Fin k) : S ⊕ Unit → Fin (k+1) :=
  Sum.elim (Fin.castSucc ∘ ids) (fun _ => Fin.last k)

theorem wired_numbered {k : Nat} {S : Type} {w : Fin k → S} {ids : S → Fin k}
    (h : ∀ i, ids (w i) = i) : ∀ i, extend ids (wired w i) = i := by
  intro i
  apply Fin.ext
  unfold wired extend
  split
  · simp [h]
  · simp; omega

/-- The action sees exactly its listed dependencies in any numbered scope. -/
theorem readWired_eq {I : Inputs} {k : Nat} {S O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (w : Fin k → S) (rest : Protocol (Local I) (S ⊕ Unit) O)
    (ids : S → Fin k) (h : ∀ i, ids (w i) = i) :
    scheduleFlat (readWired deps early a w rest) (fun a => a.wire) k ids =
      (scheduleFlat rest (fun a => a.wire) (k+1) (extend ids)).map fun r =>
        (a.number deps :: r.1,r.2) := by
  let args : Vector (Fin k) deps.length :=
    ⟨(deps.attach.map fun j => (⟨j.1,early j.1 j.2⟩ : Fin k)).toArray,by simp⟩
  have named : List.ofFn ((Fin.val ∘ ids) ∘ (fun j => w (args.get j))) = deps := by
    apply List.ext_getElem
    · simp
    · intro i h₁ h₂
      simp [h,args,Vector.get]
  have more : Sum.elim (Fin.val ∘ ids) (fun _ : Unit => k) = Fin.val ∘ extend ids := by
    funext i; cases i <;> rfl
  dsimp only [args] at named
  unfold readWired Dataflow.Program.letOp scheduleFlat
  simp only [scheduleWires,Bind.bind,Option.bind,List.length_cons,List.length_nil,
    Local.wire,named,more]
  cases scheduleWires rest (fun a => a.wire) (k+1) (Fin.val ∘ extend ids) <;> rfl

/-- One listed action is one round, then the rest. -/
theorem scheduleFlat_readAt {I : Inputs} {k : Nat} {O : Type} (deps : List Nat) (early : ∀ j ∈ deps, j < k)
    (a : Local I deps.length) (rest : Protocol (Local I) (Fin (k+1)) O) :
    scheduleFlat (readAt deps early a rest) (fun a => a.wire) k id =
      (scheduleFlat rest (fun a => a.wire) (k+1) id).map fun r =>
        (a.number deps :: r.1,r.2) := by
  have h := readWired_eq deps early a id (rest.rewire (wired id)) id (fun _ => rfl)
  rw [scheduleFlat_rewire] at h
  have same : extend (id : Fin k → Fin k) ∘ wired id = id :=
    funext (wired_numbered (w := id) (fun _ => rfl))
  rw [same] at h
  exact h

/-- Naming every wire once and reindexing at each step give the same schedule. -/
theorem turnsWired_eq (check : List Rounds.Message → Bool) (seen : List Nat) (start : Nat)
    (earlier : ∀ a ∈ seen, a < start) (i : Nat) {S : Type} (w : Fin (start+i) → S) (ts : List Turn)
    (ids : S → Fin (start+i)) (h : ∀ j, ids (w j) = j) :
    scheduleFlat (turnsWired seen start earlier check i w ts) (fun a => a.wire) (start+i) ids =
      scheduleFlat (turnsFrom seen start earlier i ts (closing check)) (fun a => a.wire) (start+i) id := by
  induction ts generalizing i S with
  | nil =>
    unfold turnsWired turnsFrom closing
    rw [readWired_eq _ _ _ _ _ _ h,scheduleFlat_readAt]
    rfl
  | cons t ts ih =>
    unfold turnsWired turnsFrom
    erw [readWired_eq _ _ _ _ _ _ h, scheduleFlat_readAt, ih (i+1) _ _ (wired_numbered h)]
    rfl

theorem graphOf_steps (turns : List Turn) (check : List Rounds.Message → Bool) :
    scheduleFlat (graphOf turns check) (fun a => a.wire) 0 id =
      scheduleFlat (turnsFrom [] 0 (fun _ h => nomatch h) 0 turns (closing check)) (fun a => a.wire) 0 id :=
  turnsWired_eq check [] 0 _ 0 id turns id (fun _ => rfl)

/-- Turn i of an interaction that starts at `start`. `seen` are the
    parent's messages the prover has observed. -/
def Turn.round (seen : List Nat) (start i : Nat) : Turn → Round Ask
  | .reply => ⟨"prover", seen ++ List.range' start i, .ask (.reply (start+i)), fun m _ => some m, false⟩
  | .coins bits => ⟨"verifier", before (start+i), .ask (.coins (start+i)),
      fun c _ => if c.length = bits then some c else none, false⟩

/-- The turns at positions start, start+1, …. The first coins wait for the
    message just before start. -/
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
  cases t with
  | coins => exact decide_eq_true (before_lt hj)
  | reply =>
    rcases List.mem_append.mp hj with old | own
    · exact decide_eq_true (Nat.lt_of_lt_of_le (earlier j old) (Nat.le_add_right _ _))
    · exact decide_eq_true (by have := List.mem_range'_1.mp own; omega)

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
  unfold schedule
  rw [graphOf_steps]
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
