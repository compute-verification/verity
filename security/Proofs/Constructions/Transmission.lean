module

public import security.Proofs.Transmission
public import Mathlib.Data.List.Forall2
public import Proofs.Core.Game.StatClose

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L B : Type} {l : L}

/-- Match the supplied readers to incoming deliveries in order. -/
def ReadsLog [DecidableEq L] {F : Type} (l : L)
    (read : L → F → Endpoint L B (Option (List B))) (fs : List F)
    (t : List (Delivery L (List B))) : Prop :=
  List.Forall₂ (fun e f => Follows l (read e.src f) (e.expand id) (some e.value))
    (t.filter (fun e => decide (l = e.dst))) fs

/-- Each reader is responsible only for its own incoming frame. The
message endpoint can choose its continuation from the received value. -/
theorem Follows.readFrames [DecidableEq L] {F : Type}
    {p : Endpoint L (List B) Bool} {t : List (Delivery L (List B))} {ok : Bool}
    (h : Follows l p t ok) {read : L → F → Endpoint L B (Option (List B))} {fs : List F}
    (valid : ReadsLog l read fs t) :
    Follows l (p.readFrames read fs) (t.flatMap (Delivery.expand id))
      (if ok then some (receivedBy l t) else none) := by
  unfold ReadsLog at valid
  induction h generalizing fs with
  | done => exact .done _
  | @send d v p t x ne _ ih =>
    simp only [List.filter_cons,ne,decide_false,Bool.false_eq_true,ite_false] at valid
    simp only [Endpoint.readFrames,List.flatMap_cons,receivedBy,List.filterMap_cons,ne,ite_false]
    exact (follows_sendAll ne v).bind (ih valid)
  | @recv s v k t x ne _ ih =>
    simp only [List.filter_cons,decide_true,ite_true] at valid
    cases valid with
    | cons first rest =>
      rw [Endpoint.readFrames,List.flatMap_cons]
      apply first.bind
      apply (ih rest).map
      cases x <;> simp [receivedBy]
  | @skip s d v p t x ns nd _ ih =>
    simp only [List.filter_cons,nd,decide_false,Bool.false_eq_true,ite_false] at valid
    have tail := ih valid
    simp only [List.flatMap_cons,Delivery.expand,id_eq,receivedBy,List.filterMap_cons,nd,ite_false]
    clear valid
    induction v with
    | nil => exact tail
    | cons b bs more => exact .skip ns nd more

/-- With matching readers at each party, an interruption exposes exactly
the allowed prefix of the expanded message log, including partial frames. -/
theorem readFrames_prefix [DecidableEq L] {F : Type}
    {p : L → Endpoint L (List B) Bool} {t : List (Delivery L (List B))} {ok : L → Bool}
    (h : ∀ l, Follows l (p l) t (ok l))
    {read : L → L → F → Endpoint L B (Option (List B))} {fs : L → List F}
    (valid : ∀ l, ReadsLog l (read l) (fs l) t)
    (allow : Delivery L B → Bool) :
    let u := t.flatMap (Delivery.expand id)
    (executePrefix (fun l => (p l).readFrames (read l) (fs l)) (u.map Delivery.src) allow).1 =
      u.takeWhile allow := by
  intro u
  have ran := (execute_iff (fun l => (h l).readFrames (valid l)) u _).mpr ⟨fun _ => rfl,rfl⟩
  exact executePrefix_takeWhile ran allow

open Game
open scoped ENNReal

/-- A public observer may truncate the ordered transmission anywhere.
The simulator encodes the simulated transcript and applies the same cut.
This includes stopping rules based on symbols already seen. It assumes the
observer cannot change what the endpoints would send if allowed to continue. -/
theorem transmit_private {L V B Ω : Type} [DecidableEq L] {A : L → Type}
    {encode : V → List B} {read : L → Endpoint L B (Option V)}
    {p : Ω → ∀ l, Endpoint L V (A l)} {y : Ω → ∀ l, A l}
    {trace : Ω → List (Delivery L V)} {real : PMF Ω} {sim : PMF (List (Delivery L V))}
    {ε : ℝ≥0∞} (close : StatClose ε (real.map trace) sim)
    (runs : ∀ ω l, Follows l (p ω l) (trace ω) (y ω l))
    (codec : ReadsFrames encode read) (cut : List (Delivery L B) → Nat) :
    StatClose ε
      (real.map fun ω =>
        let u := (trace ω).flatMap (Delivery.expand encode)
        (executePrefix (fun l => (p ω l).transmit encode read)
          ((u.map Delivery.src).take (cut u))).1)
      (sim.map fun t =>
        let u := t.flatMap (Delivery.expand encode)
        u.take (cut u)) := by
  have h := close.map fun t =>
    let u := t.flatMap (Delivery.expand encode)
    u.take (cut u)
  rw [PMF.map_comp] at h
  simp only [transmit_take (runs _) codec]
  exact h

end Verity.Endpoint
