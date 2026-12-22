import verity.runtime.Runtime

/-! Flock's interaction as Core rounds. The two parties alternate. Each turn
    depends on the turn before it, so the coins of a turn are released only
    after the reply they answer has arrived. The verdict reads every message.
    The replies and the coins come from Core's provider, one request per
    position, so no answer is shared between two turns. -/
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

/-- A round's message once every request has a fixed answer. -/
def value (answer : ∀ {p : Party} {α : Type}, I p α → Option α) (r : Round I)
    (read : Nat → Option Rounds.Message) : Option Rounds.Message :=
  Id.run (r.run (m := Id) answer read)

/-- One run of any protocol through Core's runtime with fixed answers. -/
def play (g : Protocol I) (answer : ∀ {p : Party} {α : Type}, I p α → Option α) : Except String History :=
  g.run (m := Except String) fun r => pure (answer r)

variable {answer : ∀ {p : Party} {α : Type}, I p α → Option α}

private theorem run_pure (r : Round I) (read : Nat → Option Rounds.Message) :
    r.run (m := Except String) (fun q => pure (answer q)) read = pure (value answer r read) := by
  obtain ⟨_,deps,req,f,_⟩ := r
  unfold value Round.run
  cases deps.mapM read <;> cases req <;> rfl

private def grow (answer : ∀ {p : Party} {α : Type}, I p α → Option α) (g : Protocol I) (h : History) : History :=
  g.foldl (fun h r => h.push (value answer r fun i => h[i]?.join)) h

theorem play_eq (g : Protocol I) (valid : g.valid = true) : play g answer = .ok (grow answer g #[]) := by
  have loop : ∀ (l : Protocol I) (h : History),
      (forIn l h fun r h => (do
        let msg ← r.run (m := Except String) (fun q => pure (answer q)) (fun i => h[i]?.join)
        pure (ForInStep.yield (h.push msg)) : Except String (ForInStep History))) = .ok (grow answer l h) := by
    intro l
    induction l with
    | nil => intro h; rfl
    | cons r l ih =>
      intro h
      rw [List.forIn_cons, run_pure]
      exact ih _
  unfold play Protocol.run
  simp only [valid]
  exact congrArg (· >>= pure) (loop g #[])

private theorem mapM_none {α β : Type} {f : α → Option β} {l : List α} {a : α} (mem : a ∈ l) (h : f a = none) :
    l.mapM f = none := by
  induction l with
  | nil => cases mem
  | cons b l ih =>
    rw [List.mapM_cons]
    rcases List.mem_cons.mp mem with rfl | later
    · simp [h]
    · rw [ih later]; cases f b <;> rfl

private theorem grow_size (g : Protocol I) (h : History) : (grow answer g h).size = h.size + g.length := by
  induction g generalizing h with
  | nil => rfl
  | cons r g ih => simp only [grow, List.foldl_cons] at ih ⊢; rw [ih]; simp; omega

private theorem grow_keep (g : Protocol I) (h : History) {i : Nat} (lt : i < h.size) :
    (grow answer g h)[i]? = h[i]? := by
  induction g generalizing h with
  | nil => rfl
  | cons r g ih =>
    simp only [grow, List.foldl_cons] at ih ⊢
    rw [ih _ (by simp; omega), Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]

/-- The last round of a protocol that ends in a verdict over earlier messages. -/
private theorem last (g : Protocol I) (v : Party) (args : List Nat) (early : ∀ a ∈ args, a < g.length)
    (valid : (g ++ [verdict v args check] : Protocol I).valid = true) {h : History}
    (run : play (g ++ [verdict v args check]) answer = .ok h) :
    h[g.length]?.join = (args.mapM fun i => h[i]?.join).map fun ms => [check ms] := by
  rw [play_eq _ valid] at run
  obtain rfl := Except.ok.inj run
  let end_ : Round I := verdict v args check
  let start := grow answer g #[]
  have size : start.size = g.length := by simp [start, grow_size]
  have split : grow answer (g ++ [end_]) #[] = start.push (value answer end_ fun i => start[i]?.join) := by
    simp [grow, start]
  have same : args.mapM (fun i => (grow answer (g ++ [end_]) #[])[i]?.join) =
      args.mapM (fun i => start[i]?.join) := by
    apply end_.read_eq
    intro i hi
    have lt : i < start.size := by rw [size]; exact early i hi
    simp only [split, Array.getElem?_push_lt lt, Array.getElem?_eq_getElem lt]
  have final : (grow answer (g ++ [end_]) #[])[g.length]? = some (value answer end_ fun i => start[i]?.join) := by
    rw [split, ← size, Array.getElem?_push_size]
  change (grow answer (g ++ [end_]) #[])[g.length]?.join = Option.map _
    (args.mapM fun i => (grow answer (g ++ [end_]) #[])[i]?.join)
  rw [same, final]
  simp only [Option.join_some, value, Round.run, end_, verdict]
  cases args.mapM fun i => start[i]?.join <;> rfl

/-- A protocol that ends in a verdict over earlier messages, whoever
    computed them. The verdict is one exactly when every message it reads
    arrived and the check accepts them. -/
theorem verdict_one_of (g : Protocol I) (v : Party) (args : List Nat) (early : ∀ a ∈ args, a < g.length)
    (valid : (g ++ [verdict v args check] : Protocol I).valid = true) {h : History}
    (run : play (g ++ [verdict v args check]) answer = .ok h) :
    h[g.length]?.join = some [true] ↔ ∃ ms, args.mapM (fun i => h[i]?.join) = some ms ∧ check ms = true := by
  rw [last g v args early valid run]
  cases args.mapM fun i => h[i]?.join <;> simp

/-- An omitted message that the verdict reads leaves no verdict. It is not
    a verdict of zero. -/
theorem verdict_absent_of (g : Protocol I) (v : Party) (args : List Nat) (early : ∀ a ∈ args, a < g.length)
    (valid : (g ++ [verdict v args check] : Protocol I).valid = true) {h : History}
    (run : play (g ++ [verdict v args check]) answer = .ok h)
    {i : Nat} (read : i ∈ args) (omitted : h[i]?.join = none) : h[g.length]?.join = none := by
  rw [last g v args early valid run, mapM_none read omitted]
  rfl

theorem verdict_one (g : Protocol I) (v : Party)
    (valid : (g ++ [verdict v (List.range g.length) check] : Protocol I).valid = true) {h : History}
    (run : play (g ++ [verdict v (List.range g.length) check]) answer = .ok h) :
    h[g.length]?.join = some [true] ↔
      ∃ ms, (List.range g.length).mapM (fun i => h[i]?.join) = some ms ∧ check ms = true :=
  verdict_one_of g v _ (fun _ => List.mem_range.mp) valid run

theorem verdict_absent (g : Protocol I) (v : Party)
    (valid : (g ++ [verdict v (List.range g.length) check] : Protocol I).valid = true) {h : History}
    (run : play (g ++ [verdict v (List.range g.length) check]) answer = .ok h)
    {i : Nat} (lt : i < g.length) (omitted : h[i]?.join = none) : h[g.length]?.join = none :=
  verdict_absent_of g v _ (fun _ => List.mem_range.mp) valid run (List.mem_range.mpr lt) omitted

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
