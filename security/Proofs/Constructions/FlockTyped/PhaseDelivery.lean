module

public import Proofs.Constructions.FlockTyped.Network
public import Proofs.Constructions.FlockTyped.PhaseLaw

/-! Recover replies from one stream of bits. The phase already specifies
the readers, including the length prefixes of lists. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

namespace Phase

/-- For each send retain the reader's unused suffix. No widths, digest
sizes or list lengths have to be restated here. -/
def readers {R C : Type} : Phase R C → List (Message → Option Message)
  | .send f => [fun xs => (f.read xs).map Prod.snd]
  | .draw .. => []
  | .append p q => p.readers ++ q.readers
  | .each n p => (List.replicate n p.readers).flatten
  | .list xs p => xs.flatMap fun x => (p x).readers
  | .via p .. => p.readers

def Closed (read : Message → Option Message) (m : Message) : Prop :=
  ∀ tail, read (m ++ tail) = some tail

theorem readers_messages {R C : Type} (p : Phase R C) (b : p.Backs True) (r : R) (s : p.Shaped r) :
    List.Forall₂ Closed p.readers (p.messages r) := by
  induction p with
  | send f =>
    refine .cons (fun tail => ?_) .nil
    have h : f.read (f.write r ++ tail) = some (r,tail) := b trivial r tail
    exact congrArg (Option.map Prod.snd) h
  | draw => exact .nil
  | append p q hp hq => exact List.rel_append (hp b.1 _ s.1) (hq b.2 _ s.2)
  | via p _ _ _ _ _ _ h => exact h b _ s.1
  | each n p h =>
    change ∀ i, p.Shaped (r i) at s
    simp only [readers,messages]
    induction n with
    | zero => exact .nil
    | succ n ih =>
      rw [List.replicate_succ,List.ofFn_succ,List.flatten_cons,List.flatten_cons]
      exact List.rel_append (h b _ (s 0)) (ih b (fun i => r i.succ) (fun i => s i.succ))
  | list xs p h =>
    simp only [readers,messages,Shaped,Backs] at *
    induction xs generalizing r with
    | nil => exact .nil
    | cons x xs ih =>
      cases r with
      | nil => simp at s
      | cons y ys =>
        simp only [List.zip_cons_cons,List.flatMap_cons]
        refine List.rel_append (h x (b x (by simp)) y (s.2 (x,y) (by simp))) ?_
        exact ih (fun a ha => b a (by simp [ha])) ys
          ⟨Nat.succ.inj s.1,fun z hz => s.2 z (by simp [hz])⟩

end Phase

namespace Network

/-- Split the bit stream with the actual response formats. The outer
reader still checks the resulting messages with the phase's ordinary parser. -/
def readBits : List (Message → Option Message) → Nat → Message → Option Message
  | [],_,_ => none
  | f :: _,0,xs => (f xs).map fun tail => xs.take (xs.length - tail.length)
  | f :: fs,i+1,xs => (f xs).bind (readBits fs i)

theorem readBits_prefix {fs : List (Message → Option Message)} {ms : List Message}
    (h : List.Forall₂ Phase.Closed fs ms) (later : List (Message → Option Message)) (i : Nat) (hi : i < ms.length) (extra : Message) :
    readBits (fs ++ later) i ((ms.take (i+1)).flatten ++ extra) = ms[i]? := by
  induction h generalizing i with
  | nil => simp at hi
  | cons first rest ih =>
    cases i with
    | zero => simp [readBits,first _]
    | succ i =>
      simp only [List.cons_append,List.take_succ_cons,List.flatten_cons,List.append_assoc,readBits,first _,
        Option.bind_some,List.getElem?_cons_succ]
      exact ih i (Nat.lt_of_succ_lt_succ hi)

/-- If the next format cannot parse the rest of the stream, no
amount of re-reading the preceding messages can complete that turn. -/
theorem readBits_none {fs : List (Message → Option Message)} {ms : List Message}
    (h : List.Forall₂ Phase.Closed fs ms) (next : Message → Option Message)
    (later : List (Message → Option Message)) (bits : Message) (fail : next bits = none) :
    readBits (fs ++ next :: later) ms.length (ms.flatten ++ bits) = none := by
  induction h with
  | nil => simp [readBits,fail]
  | cons first rest ih =>
    simp only [List.cons_append,List.length_cons,List.flatten_cons,List.append_assoc,readBits,
      first _,Option.bind_some]
    exact ih

variable {L : Type} [DecidableEq L] (p v : L) (ne : p ≠ v)
include ne

theorem phase_framed {R C : Type} (phase : Phase R C) (b : phase.Backs True)
    (r : R) (s : phase.Shaped r) (c : C) (fit : phase.Fits c) :
    Framed p phase.turns (phase.messages r) (phase.draws c) (List.flatMap id)
      (fun i ys => readBits phase.readers i (ys.map Prod.snd))
      (packets p v id id phase.turns (phase.messages r) (phase.draws c)) := by
  refine packets_framed p v ne id id _ _ _ _ (phase.length_messages r s) (phase.length_draws c fit) ?_
  intro i hi more
  simpa [List.map_map,Function.comp_def] using
    readBits_prefix (phase.readers_messages b r s) [] i hi (more.map Prod.snd)

/-- Any well-shaped response, sent bit by bit. This uses no honesty
hypothesis on the endpoint. The reader depends only on the phase. -/
theorem Records.phase {R C : Type} {A : L → Type} {net rest : ∀ l, Endpoint L Bool (A l)}
    {senders : List L} {allow : Delivery L Bool → Bool}
    (phase : Phase R C) (b : phase.Backs True) (r : R) (s : phase.Shaped r) (c : C) (fit : phase.Fits c)
    (ran : executePrefix net senders allow =
      (packets p v id id phase.turns (phase.messages r) (phase.draws c),rest)) :
    Records (A := A) p phase.turns (List.flatMap id)
      (fun i ys => readBits phase.readers i (ys.map Prod.snd)) phase.reply (net p) (phase.draws c) (some r) :=
  ⟨net,rest,senders,allow,_,_,_,rfl,ran,phase_framed p v ne phase b r s c fit,phase.length_messages r s,
    widths_at (phase.widths b c fit),.inl ⟨rfl,phase.length_draws c fit,(phase.replied b r s).all⟩⟩

/-- A failed parse, including a truncated length prefix. The failure test
includes all bits the endpoint can offer without a subsequent challenge. -/
theorem Records.unreadable {R C : Type} {A : L → Type} {net rest : ∀ l, Endpoint L Bool (A l)}
    {senders : List L} {allow : Delivery L Bool → Bool} {ms : List Message}
    (phase : Phase R C) (b : phase.Backs True) (c : C) (fit : phase.Fits c)
    (pre post : List Move) (turn : phase.turns = pre ++ .send :: post)
    (fs : List (Message → Option Message)) (next : Message → Option Message)
    (later : List (Message → Option Message)) (split : phase.readers = fs ++ next :: later)
    (hm : ms.length = sendCount pre) (closed : List.Forall₂ Phase.Closed fs ms)
    (ran : executePrefix net senders allow =
      (packets p v id id pre ms ((phase.draws c).take (drawCount pre)),rest))
    (fail : next ((repliesTo (rest p) []).map Prod.snd) = none) :
    Records (A := A) p phase.turns (List.flatMap id)
      (fun i ys => readBits phase.readers i (ys.map Prod.snd)) phase.reply (net p) (phase.draws c) none := by
  have le : drawCount pre ≤ (phase.draws c).length := by
    rw [phase.length_draws c fit,turn,drawCount_append]
    omega
  have count : ((phase.draws c).take (drawCount pre)).length = drawCount pre := by simp [le]
  obtain ⟨ins,out⟩ := packets_io p v ne id id pre ms _ hm count
  have frame := packets_framed p v ne id id pre ms _ (fun i ys => readBits phase.readers i (ys.map Prod.snd))
    hm count (by
      intro i hi more
      rw [split]
      simpa [List.map_map,Function.comp_def] using
        readBits_prefix closed (next :: later) i hi (more.map Prod.snd))
  refine ⟨net,rest,senders,allow,_,ms,pre,rfl,ran,?_,hm,?_,.inr ⟨post,turn,le,ins,?_,rfl⟩⟩
  · intro a d eq
    have ha : drawCount a ≤ drawCount pre := by rw [eq,drawCount_append]; omega
    simpa only [List.take_take,Nat.min_eq_left ha] using frame a d eq
  · intro a d n e
    apply widths_at (phase.widths b c fit) a (d ++ .send :: post) n
    simp [turn,e]
  · rw [out,← hm,split]
    simpa [List.map_map,Function.comp_def] using
      readBits_none closed next later _ fail

end Network
end Constructions.FlockTyped
