import verity.Semantics.Protocol

/- Device decisions require authenticated delivery for this device,
   registration, invocation and period. Clocks and seeds remain local. -/
namespace Verity
open Party Protocol
variable {X O : Inputs}
private abbrev device := attester 0

/-- Only the attester observes the measurement. The verifier gets the
    report and compares it with its own input. -/
private def report (id width : Nat)
    (record : X (attester id) → O (attester id) → Message width)
    (check : X verifier → Bits width → Bool) : Protocol O X Done :=
  (sendTo (attester id) [verifier] width record).conclude
    fun (r,x) => check x r

namespace PoUS
variable (count indexBits blockBits : Nat)

private abbrev State (X O : Inputs) := fun p => X p × (O p → Bool)

variable
    (ask : X device → Fin count → Message indexBits)
    (read : X prover → Bits indexBits → Message blockBits)
    (test : X device → O device → Fin count → Bits indexBits → Bits blockBits → Bool)

private def exchange (j : Fin count) : Protocol O (State X O) (State X O) :=
  route state with
    i ← send device prover indexBits := ask state.1 j;
    r ← send prover device blockBits := read state.1 i;
    return Protocol.map p => match p, state, i, r with
      | attester 0, (x,ok), i, r => (x, fun t => ok t && test x t j i r)
      | _, prior, _, _ => prior

local notation "step" => exchange count indexBits blockBits ask read test

def protocol : Protocol O X Done :=
  let rounds := Protocol.sequence ((List.finRange count).map step)
  (rounds.mapInput fun _ x => (x,fun _ => true)).andThen <| report 0 1 (fun (_,ok) clocks => .pure fun _ => ok clocks)
    (fun _ decision => count > 0 && decision 0)

/-- The attester keeps its local input and accumulates every check.
    Arbitrary clocks are passed only when the final report is sent. -/
private theorem accumulated (x : ∀ p, X p) (clocks : O device) (js : List (Fin count))
    (t : (Protocol.sequence (js.map step)).order.Tape O) :
    let a := Protocol.sequence (js.map step)
    let init := fun p => (x p, fun _ : O p => true)
    let m := a.play init t
    let y := fun p => a.result p (init p) (a.order.visible p m)
    (y prover).1 = x prover ∧ (y device).1 = x device ∧
      a.verify (init verifier) (a.order.visible verifier m) = true ∧
      (y device).2 clocks = js.all fun j =>
        let i := (ask (x device) j).get
        test (x device) clocks j i (read (x prover) i).get := by
  obtain ⟨l,rfl⟩ : ∃ l, js = List.reverse l := ⟨js.reverse, (List.reverse_reverse _).symm⟩
  induction l with
  | nil => exact ⟨rfl,rfl,rfl,rfl⟩
  | cons j l ih =>
    revert t
    rw [List.reverse_cons,List.all_append]
    generalize l.reverse = prior at *
    cases prior with
    | nil => exact fun _ => ⟨rfl,rfl,rfl,by simp; rfl⟩
    | cons k ks =>
      have append : Protocol.sequence (((k :: ks) ++ [j]).map step) =
          (Protocol.sequence ((k :: ks).map step)).andThen (step j) := by
        rw [List.map_append,List.map_cons,List.cons_append,Protocol.sequence,Protocol.sequence,List.foldl_append]
        rfl
      rw [append]
      intro t
      obtain ⟨hp,hd,hv,ok⟩ := ih t.1
      refine ⟨hp,hd,?_,?_⟩
      · exact congrArg (fun z => z && true) hv
      · rw [← ok]
        simp only [List.all_cons,List.all_nil,Bool.and_true]
        conv => rhs; arg 2; rw [← hp,← hd]
        rfl

/-- This is a statement about the attester's checks on the given responses,
    without any assumption about how much space the prover retained. -/
theorem measured (x : ∀ p, X p)
    (t : (protocol count indexBits blockBits ask read test).order.Tape O) :
    let a := protocol count indexBits blockBits ask read test
    a.run x t = true ↔
      0 < count ∧ ∀ j,
        let i := (ask (x device) j).get
        test (x device) t.2 j i (read (x prover) i).get = true := by
  obtain ⟨_,_,hv,ok⟩ := accumulated count indexBits blockBits ask read test x t.2 (List.finRange count) t.1
  let rounds := Protocol.sequence ((List.finRange count).map step)
  let init := fun p => (x p, fun _ : O p => true)
  let m := rounds.play init t.1
  change (rounds.verify (init verifier) (rounds.order.visible verifier m) &&
      (decide (0 < count) && (rounds.result device (init device) (rounds.order.visible device m)).2 t.2)) = true ↔ _
  rw [hv,ok]
  simp [List.all_eq_true]
end PoUS

namespace PoUB
variable (seedBits rootBits indexBits openingBits : Nat)
    (seed : X device → Message seedBits)
    (commit : X prover → Bits seedBits → Message rootBits)
    (ask : X device → Bits seedBits → Bits rootBits → Message indexBits)
    (openAt : X prover → Bits seedBits → Bits indexBits → Message openingBits)
    (check : X device → O device → Bits seedBits → Bits rootBits → Bits indexBits →
      Bits openingBits → Bool)

/-- Commit the pass result before requesting an opening. The attester
    checks its own timestamps and the opening at its actual request.
    Inferring read volume requires a separate resource argument. -/
def protocol : Protocol O X Done :=
  route x with
    s ← send device prover seedBits := seed x;
    root ← send prover device rootBits := commit x s;
    index ← send device prover indexBits := ask x s root;
    opening ← send prover device openingBits := openAt x s index;
    ok ← sendTo device [verifier] 1 := fun clocks => .pure fun _ => check x clocks s root index opening;
    return conclude => ok 0

/-- The request is made against the actual commitment. Only the last
    observation supplies the timing data checked by the attester. -/
theorem measured (x : ∀ p, X p)
    (t : (protocol seedBits rootBits indexBits openingBits seed commit ask openAt check).order.Tape O) :
    let a := protocol seedBits rootBits indexBits openingBits seed commit ask openAt check
    let s := (seed (x device)).get
    let root := (commit (x prover) s).get
    let i := (ask (x device) s root).get
    let (_,_,_,_,clocks) := t
    a.run x t =
      check (x device) clocks s root i (openAt (x prover) s i).get := rfl
end PoUB

namespace Network
/-- Compare the attested report against the declared traffic in the
    verifier's input. The report format fixes order and multiplicity. -/
def protocol (reportBits : Nat)
    (record : X (attester 1) → O (attester 1) → Message reportBits)
    (check : X verifier → Bits reportBits → Bool) : Protocol O X Done :=
  report 1 reportBits record check
end Network
end Verity
