import security.Proofs.Computation
import security.Proofs.Protocols.Commitment

/-! Locate the prover's replies in its unrolled circuit C_P. A reply bit is
    the value of an output gate at a position the earlier frames determine.
    Whether that gate computes anything is a separate claim about the family. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type}

/-- Split the input gates of C into two sides, for example those delivered
    before a challenge and those delivered from it on. A selected bit that
    changes while either side is held fixed is no copy of an input. -/
theorem Matches.computed_of_sides {C : CircuitDescription Op} {W I : Type} {E : W → Prop}
    {τ : W → C.Trace} {v : W → I → Bool} {selected : I → Prop}
    (h : Matches E τ v (fun _ => True) selected) (early : C.Gate → Prop)
    (later : ∀ i, selected i → ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧
      ∀ g, C.computed g = false → early g → τ a g = τ b g)
    (earlier : ∀ i, selected i → ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧
      ∀ g, C.computed g = false → ¬early g → τ a g = τ b g) :
    Matches E τ v (fun g => C.computed g = true) selected := by
  apply h.computed
  intro i hi g input
  have pick : ∃ a b, E a ∧ E b ∧ v a i ≠ v b i ∧ τ a g = τ b g := by
    by_cases side : early g
    · obtain ⟨a,b,ha,hb,ne,same⟩ := later i hi
      exact ⟨a,b,ha,hb,ne,same g input side⟩
    · obtain ⟨a,b,ha,hb,ne,same⟩ := earlier i hi
      exact ⟨a,b,ha,hb,ne,same g input side⟩
  obtain ⟨a,b,ha,hb,ne,same⟩ := pick
  by_cases eq : τ a g = v a i
  · exact ⟨b,hb,fun at_b => ne (eq.symm.trans (same.trans at_b))⟩
  · exact ⟨a,ha,eq⟩

/-- The verifier's opening names the bits that entered the actual block.
    Binding compares two openings. That the produced input is itself an
    opening is a property of the commitment function. -/
theorem Commitment.Produced.opened {I O : Type} {C : CircuitDescription Op}
    {S : C.Gate → Prop} {src : I → Option C.Gate} {out : O → C.Gate}
    {commit : (I → Bool) → O → Bool} {τ : C.Trace} {x u : I → Bool} {receipt : O → Bool}
    {opens : (O → Bool) → (I → Bool) → Prop} (binding : Binding opens)
    (correct : ∀ x, opens (commit x) x)
    (made : Produced C S src out commit τ x receipt) (seen : opens receipt u) :
    Produced C S src out commit τ u receipt := by
  have eq : x = u := binding receipt x u (made.2.2.2 ▸ correct x) seen
  exact eq ▸ made

namespace CircuitDescription

/-- The gate behind the k-th output, counting repeated sends. -/
def outputAt (C : CircuitDescription Op) (k : Nat) : Option C.Gate :=
  if h : k < C.outputCount then some (C.output ⟨k,h⟩) else none

end CircuitDescription

namespace Program
open Rounds (Party Inputs)
variable {I : Inputs} {n : Nat}

theorem History.outputAt (h : History Op n) (k : Nat) : h.circuit.outputAt k = h.outputs[k]? := by
  unfold CircuitDescription.outputAt
  change (if lt : k < h.outputs.length then some (h.outputs.get ⟨k,lt⟩) else none) = _
  split
  · rename_i lt; simp [List.getElem?_eq_getElem lt]
  · rename_i ge; simp [List.getElem?_eq_none (Nat.le_of_not_gt ge)]

theorem History.sent_source (h : History Op n) (k : Nat) :
    (h.circuit.outputAt k).map h.value = h.sent[k]? := by
  rw [h.outputAt,← h.sends,List.getElem?_map]

/-- Bit k of a framed reply sits behind two markers per earlier bit. -/
theorem frame_bit (xs : Rounds.Message) (k : Nat) (lt : k < xs.length) :
    (frame (some xs))[2*k+2]? = some xs[k] := by
  have body (ys : List Bool) (j : Nat) (hj : j < ys.length) (tail : List Bool) :
      ((ys.flatMap fun b => [true,b]) ++ tail)[2*j+1]? = some ys[j] := by
    induction ys generalizing j with
    | nil => simp at hj
    | cons y ys ih =>
      cases j with
      | zero => simp
      | succ j =>
        have step : 2*(j+1)+1 = (2*j+1)+2 := by omega
        simpa [step] using ih j (by simpa using hj)
  simpa [frame] using body xs k lt [false]

/-- Frames sent before round i. Only P's own reached rounds contribute. -/
def offset (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) (i : Nat) : Nat :=
  (((turns a p m).take i).flatMap Turn.outgoing).length

/-- A prover round whose dependencies all arrived frames exactly the
    reply recorded in the joint history, an abort included. -/
theorem turn_outgoing (a : Rounds.Protocol I) (p : Party) (m : Rounds.History)
    {i : Nat} {r : Rounds.Round I} (atRound : a[i]? = some r) (mine : r.party = p)
    (deps : ∀ j ∈ r.dependencies, j < i ∧ ∃ xs, m[j]?.join = some xs) :
    ((turns a p m)[i]?).map Turn.outgoing = some (frame (m[i]?.join)) := by
  have lt : i < a.length := by
    apply Classical.byContradiction
    intro ge
    rw [List.getElem?_eq_none (Nat.le_of_not_gt ge)] at atRound
    contradiction
  have arrive : ∀ l : List Nat, (∀ j ∈ l, j < i ∧ ∃ xs, m[j]?.join = some xs) →
      ∃ ys, l.mapM (fun j => do
        let sender ← a[j]?.map Rounds.Round.party
        let xs ← (m.toList.take i)[j]?.join
        if sender == p then return []
        return (frame (some xs)).map (Event.deliver (.message sender))) = some ys := by
    intro l
    induction l with
    | nil => exact fun _ => ⟨[],rfl⟩
    | cons j l ih =>
      intro all
      obtain ⟨⟨before,xs,got⟩,rest⟩ := List.forall_mem_cons.mp all
      obtain ⟨ys,tail⟩ := ih rest
      have inside : j < a.length := Nat.lt_trans before lt
      have read : (m.toList.take i)[j]?.join = some xs := by
        rw [List.getElem?_take_of_lt before,Array.getElem?_toList]
        exact got
      rw [List.mapM_cons,tail]
      by_cases own : a[j].party = p <;>
        simp [List.getElem?_eq_getElem inside,read,own]
  obtain ⟨ys,ok⟩ := arrive r.dependencies deps
  simp only [turns,List.getElem?_map,List.getElem?_range lt,Option.map_some,Id.run,
    atRound,mine,beq_self_eq_true,ok]
  rfl

variable {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Party} {input : Nat → Rounds.Provider I Id}
    {m : Rounds.History} {cut : Nat} {h : Σ k, History Op k}

/-- The trace recorded for a realized prefix is the history's own values. -/
theorem Realizes.trace (ok : Realizes eval P initial fresh a p input m cut h) :
    h.2.circuit.evaluate eval h.2.inputs = h.2.value := by
  obtain ⟨⟨q,_,rfl⟩,_⟩ := ok.path
  exact q.history.evaluates eval q.valid

/-- Every bit P sent before the cut is the value of one output gate of
    C_P. Its position depends only on the lengths of the earlier frames. -/
theorem Realizes.reply (ok : Realizes eval P initial fresh a p input m cut h)
    {i : Nat} (before : i < cut) {xs : Rounds.Message}
    (turn : ((turns a p m)[i]?).map Turn.outgoing = some (frame (some xs))) :
    Materialized h.2.value (fun b : Fin xs.length => xs[b])
      (fun b => h.2.circuit.outputAt (offset a p m i + 2*b.val + 2)) := by
  intro b
  obtain ⟨t,atTurn,out⟩ := Option.map_eq_some_iff.mp turn
  have inside : i < (turns a p m).length := by
    apply Classical.byContradiction
    intro ge
    rw [List.getElem?_eq_none (Nat.le_of_not_gt ge)] at atTurn
    contradiction
  have split : (turns a p m).take cut =
      (turns a p m).take i ++ t :: ((turns a p m).take cut).drop (i+1) := by
    have here : ((turns a p m).take cut)[i]? = some t := by
      rw [List.getElem?_take_of_lt before]; exact atTurn
    have len : i < ((turns a p m).take cut).length := by
      apply Classical.byContradiction
      intro ge
      rw [List.getElem?_eq_none (Nat.le_of_not_gt ge)] at here
      contradiction
    have piece := List.take_append_drop i ((turns a p m).take cut)
    rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt before),
      List.drop_eq_getElem_cons len] at piece
    rw [Option.some.inj ((List.getElem?_eq_getElem len).symm.trans here)] at piece
    exact piece.symm
  have bit := frame_bit xs b.val b.isLt
  rw [History.sent_source,ok.path.2,split,List.flatMap_append,List.flatMap_cons,out]
  unfold offset
  rw [Nat.add_assoc,List.getElem?_append_right (Nat.le_add_right _ _),Nat.add_sub_cancel_left,
    List.getElem?_append_left (List.getElem?_eq_some_iff.mp bit).1]
  exact bit

/-- Vary the run under one program and one schedule. If the output
    positions and the lengths of the earlier frames stay the same, one
    gate supplies each bit of the reply at round i throughout the family.
    A program that branches before this reply can break either premise. -/
theorem replies_match {W : Type} {E : W → Prop} (nonempty : ∃ w, E w) {k len : Nat}
    {initial : W → Fin n → Initial × Bool} {fresh : W → Nat → List Fresh}
    {input : W → Nat → Rounds.Provider I Id} {m : W → Rounds.History} {h : W → History Op k}
    (ok : ∀ w, E w → Realizes eval P (initial w) (fresh w) a p (input w) (m w) cut ⟨k,h w⟩)
    {i : Nat} (before : i < cut) (bits : W → Bits len)
    (turn : ∀ w, E w → ((turns a p (m w))[i]?).map Turn.outgoing =
      some (frame (some (List.ofFn (bits w)))))
    (aligned : ∀ u w, E u → E w →
      (h u).outputs = (h w).outputs ∧ offset a p (m u) i = offset a p (m w) i) :
    Matches E (fun w => (h w).value) bits (fun _ => True) (fun _ => True) := by
  obtain ⟨w₀,h₀⟩ := nonempty
  refine match_inputs (source := fun b => (h w₀).outputs[offset a p (m w₀) i + 2*b.val + 2]?)
    (fun _ _ _ => trivial) ⟨w₀,h₀⟩ fun w hw b => ?_
  have bit : ((h w).circuit.outputAt (offset a p (m w) i + 2*b.val + 2)).map (h w).value =
      some (List.ofFn (bits w))[b.val] := (ok w hw).reply before (turn w hw) ⟨b.val,by simp⟩
  rw [History.outputAt,← (aligned w₀ w h₀ hw).1,← (aligned w₀ w h₀ hw).2] at bit
  simpa using bit

end Program
end Verity
