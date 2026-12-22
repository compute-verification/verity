import verity.runtime.Runtime

/-! Flock's interaction as Core rounds. The two parties alternate. Each turn
    depends on the turn before it, so the coins of a turn are released only
    after the reply they answer has arrived. The verdict reads every message.
    The replies and the coins come from Core's provider, one request per
    position, so no answer is shared between two turns. Every run is Core's
    `Protocol.interact`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open Rounds

inductive Ask : Inputs where
  /-- the prover's message at this position -/
  | reply (position : Nat) : Ask "prover" Rounds.Message
  /-- the verifier's coins at this position -/
  | coins (position : Nat) : Ask "verifier" Rounds.Message

inductive Turn where
  | reply
  /-- coins of exactly this many bits -/
  | coins (bits : Nat)
  deriving Repr, BEq

def before : Nat → List Nat
  | 0 => []
  | i+1 => [i]

def Turn.round (i : Nat) : Turn → Round Ask
  | .reply => ⟨"prover", before i, .ask (.reply i), fun m _ => some m, false⟩
  | .coins bits => ⟨"verifier", before i, .ask (.coins i),
      fun c _ => if c.length = bits then some c else none, false⟩

/-- The turns at positions start, start+1, …. The first waits for the
    message just before start. -/
def interactionFrom (start : Nat) (turns : List Turn) : Protocol Ask :=
  turns.zipIdx.map fun (t,i) => t.round (start+i)

def interaction (turns : List Turn) : Protocol Ask := interactionFrom 0 turns

/-- The turns, then one verdict over all their messages. -/
def argument (turns : List Turn) (check : List Rounds.Message → Bool) : Protocol Ask :=
  interaction turns ++ [verdict "verifier" (List.range turns.length) check]

section Laws
variable {I : Inputs} {turns : List Turn} {check : List Rounds.Message → Bool}

theorem before_lt {i j : Nat} (h : j ∈ before i) : j < i := by
  cases i <;> simp_all [before]

theorem argument_valid : (argument turns check).valid = true := by
  apply List.all_eq_true.mpr
  rintro ⟨r,i⟩ mem
  rw [List.mem_zipIdx_iff_getElem?] at mem
  apply List.all_eq_true.mpr
  intro j hj
  simp only [Nat.zero_add, decide_eq_true_eq]
  have len : (interaction turns).length = turns.length := by simp [interaction, interactionFrom]
  by_cases lt : i < turns.length
  · rw [argument, List.getElem?_append_left (by omega)] at mem
    simp only [interaction, interactionFrom, Nat.zero_add, List.getElem?_map, List.getElem?_zipIdx,
      List.getElem?_eq_getElem lt, Option.map_some, Option.some.injEq] at mem
    subst mem
    revert hj
    cases turns[i] <;> (simp only [Turn.round]; exact before_lt)
  · rw [argument, List.getElem?_append_right (by omega), len] at mem
    have zero : i - turns.length = 0 := by
      by_cases h : i - turns.length = 0
      · exact h
      · obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero h
        simp [hk] at mem
    simp only [zero, List.getElem?_cons_zero, Option.some.injEq] at mem
    subst mem
    have : j < turns.length := by simpa [verdict] using hj
    omega

/-! Laws of Core's one loop, `Protocol.interact`, for any replies. A reply
    of none is an absent message. A reply that throws ends the run with no
    history. -/

abbrev Reply (I : Inputs) := Nat → Round I → List Rounds.Message → Except String (Option Rounds.Message)

/-- Party v's rounds are answered by the protocol's own functions, with
    some provider for its private inputs. Every other round is arbitrary. -/
def Follows (v : Party) (reply : Reply I) : Prop :=
  ∀ i (r : Round I), r.party = v → ∃ provide : Provider I (Except String), reply i r = r.respond provide

/-- Core's `run` is the experiment in which every party follows. -/
theorem run_follows (v : Party) (provide : Provider I (Except String)) :
    Follows v fun _ (r : Round I) xs => r.respond provide xs := fun _ _ _ => ⟨provide,rfl⟩

variable {reply : Reply I}

private theorem step_ok {h m : History} {r : Round I} (ran : Protocol.step reply h r = .ok m) :
    ∃ x, r.dispatch (reply h.size r) (fun i => h[i]?.join) = .ok x ∧ m = h.push x := by
  cases out : r.dispatch (reply h.size r) (fun i => h[i]?.join) with
  | error e => simp only [Protocol.step, out, Bind.bind, Except.bind] at ran; contradiction
  | ok x =>
    have step : Protocol.step reply h r = .ok (h.push x) := by unfold Protocol.step; rw [out]; rfl
    exact ⟨x,rfl,Except.ok.inj (ran.symm.trans step)⟩

/-- The loop appends one entry per round and never rewrites one. -/
theorem steps_extend {g : Protocol I} {h m : History} (ran : g.foldlM (Protocol.step reply) h = .ok m) :
    m.size = h.size + g.length ∧ ∀ i, i < h.size → m[i]? = h[i]? := by
  induction g generalizing h with
  | nil => cases ran; exact ⟨rfl,fun _ _ => rfl⟩
  | cons r g ih =>
    rw [List.foldlM_cons] at ran
    cases first : Protocol.step reply h r with
    | error e => rw [first] at ran; contradiction
    | ok next =>
      rw [first] at ran
      obtain ⟨x,-,rfl⟩ := step_ok first
      obtain ⟨size,keep⟩ := ih ran
      refine ⟨by rw [size, Array.size_push, List.length_cons]; omega,fun i lt => ?_⟩
      rw [keep i (by rw [Array.size_push]; omega), Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]

/-- A completed run has a valid schedule, and its last entry is the last
    round's dispatch on the entries before it. -/
theorem interact_last {g : Protocol I} {r : Round I} {m : History}
    (ran : Protocol.interact (g ++ [r]) reply = .ok m) :
    (∀ a ∈ r.dependencies, a < g.length) ∧
      ∃ x, r.dispatch (reply g.length r) (fun i => m[i]?.join) = .ok x ∧ m[g.length]? = some x := by
  unfold Protocol.interact at ran
  split at ran
  case isFalse => contradiction
  rename_i valid
  have early : ∀ a ∈ r.dependencies, a < g.length := by
    intro a mem
    have all := List.all_eq_true.mp valid (r,g.length) (List.mem_zipIdx_iff_getElem?.mpr (by simp))
    simpa using List.all_eq_true.mp all a mem
  refine ⟨early,?_⟩
  rw [List.foldlM_append] at ran
  cases before : g.foldlM (Protocol.step reply) #[] with
  | error e => rw [before] at ran; contradiction
  | ok h =>
    rw [before] at ran
    have size : h.size = g.length := by simpa using (steps_extend before).1
    have final : Protocol.step reply h r = .ok m := by
      change [r].foldlM (Protocol.step reply) h = .ok m at ran
      simpa using ran
    obtain ⟨x,sent,rfl⟩ := step_ok final
    have same : r.dependencies.mapM (fun i => (h.push x)[i]?.join) = r.dependencies.mapM fun i => h[i]?.join :=
      r.read_eq fun i mem => by
        have lt : i < h.size := size ▸ early i mem
        rw [Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]
    refine ⟨x,?_,by rw [← size, Array.getElem?_push_size]⟩
    rw [← size, ← sent]
    unfold Round.dispatch
    rw [same]

private theorem mapM_none {α β : Type} {f : α → Option β} {l : List α} {a : α} (mem : a ∈ l) (h : f a = none) :
    l.mapM f = none := by
  induction l with
  | nil => cases mem
  | cons b l ih =>
    rw [List.mapM_cons]
    rcases List.mem_cons.mp mem with rfl | later
    · simp [h]
    · rw [ih later]; cases f b <;> rfl

variable {g : Protocol I} {v : Party} {args : List Nat} {m : History}

/-- The verdict of a protocol that ends in one, for any replies of the
    other parties: absent unless every message it reads arrived, and then
    the check on those messages. -/
theorem verdict_eq (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m) :
    m[g.length]?.join = (args.mapM fun i => m[i]?.join).map fun ms => [check ms] := by
  obtain ⟨-,x,sent,last⟩ := interact_last ran
  obtain ⟨provide,own⟩ := honest g.length (verdict v args check) rfl
  rw [last, Option.join_some]
  rw [own] at sent
  have answer : ∀ xs, (verdict v args check : Round I).respond provide xs = .ok (some [check xs]) := fun _ => rfl
  unfold Round.dispatch at sent
  cases read : args.mapM fun i => m[i]?.join with
  | none =>
    have : (verdict v args check : Round I).dependencies.mapM (fun i => m[i]?.join) = none := read
    rw [this] at sent
    exact (Except.ok.inj sent).symm
  | some xs =>
    have : (verdict v args check : Round I).dependencies.mapM (fun i => m[i]?.join) = some xs := read
    rw [this] at sent
    exact (Except.ok.inj ((answer xs).symm.trans sent)).symm

/-- The verdict is one exactly when every message it reads arrived and
    the check accepts them, whoever computed them. -/
theorem verdict_one_of (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m) :
    m[g.length]?.join = some [true] ↔ ∃ ms, args.mapM (fun i => m[i]?.join) = some ms ∧ check ms = true := by
  rw [verdict_eq honest ran]
  cases args.mapM fun i => m[i]?.join <;> simp

/-- An omitted message that the verdict reads leaves no verdict. It is not
    a verdict of zero. -/
theorem verdict_absent_of (honest : Follows v reply)
    (ran : Protocol.interact (g ++ [verdict v args check]) reply = .ok m)
    {i : Nat} (read : i ∈ args) (omitted : m[i]?.join = none) : m[g.length]?.join = none := by
  rw [verdict_eq honest ran, mapM_none read omitted]
  rfl

end Laws

/-- Byte strings travel least significant bit first, as in Encoding. -/
private def bits (b : UInt8) : List Bool :=
  [b.toBitVec.getLsbD 0, b.toBitVec.getLsbD 1, b.toBitVec.getLsbD 2, b.toBitVec.getLsbD 3,
    b.toBitVec.getLsbD 4, b.toBitVec.getLsbD 5, b.toBitVec.getLsbD 6, b.toBitVec.getLsbD 7]

private def byte (a b c d e f g h : Bool) : UInt8 :=
  UInt8.ofBitVec (BitVec.ofBoolListLE [a,b,c,d,e,f,g,h])

private theorem byte_bits (x : UInt8) :
    byte (x.toBitVec.getLsbD 0) (x.toBitVec.getLsbD 1) (x.toBitVec.getLsbD 2) (x.toBitVec.getLsbD 3)
      (x.toBitVec.getLsbD 4) (x.toBitVec.getLsbD 5) (x.toBitVec.getLsbD 6) (x.toBitVec.getLsbD 7) = x := by
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  unfold byte
  rw [UInt8.toBitVec_ofBitVec]
  exact (BitVec.getLsbD_ofBoolListLE ..).trans (match j, hj with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => rfl)

def ofBytes (b : ByteArray) : Rounds.Message := b.data.toList.flatMap bits

private def readBytes : List Bool → Array UInt8 → Option ByteArray
  | [], out => some ⟨out⟩
  | a::b::c::d::e::f::g::h::rest, out =>
    readBytes rest (out.push (byte a b c d e f g h))
  | _, _ => none

/-- None unless the message is a whole number of bytes. -/
def toBytes (m : Rounds.Message) : Option ByteArray := readBytes m #[]

theorem toBytes_ofBytes (b : ByteArray) : toBytes (ofBytes b) = some b := by
  have all : ∀ (l : List UInt8) (out : Array UInt8),
      readBytes (l.flatMap bits) out = some ⟨out ++ l.toArray⟩ := by
    intro l
    induction l with
    | nil => intro out; simp [readBytes]
    | cons x l ih =>
      intro out
      simp only [List.flatMap_cons, bits, List.cons_append, List.nil_append, readBytes, byte_bits]
      rw [ih]
      simp
  simpa [toBytes, ofBytes] using all b.data.toList #[]

end Verity.Flock.Argument
