module

public import constructions.FlockTyped.Format
public import constructions.FlockTyped.ReplyChecks
public import verity.runtime.Transmission

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds

/-- The same circuit is used on every prefix. Only the delivery mask and
data bits change. Neither the typed value nor a terminal offset is needed. -/
def receiveChecked {L : Type} (peer : L) (limit : Nat) (check : Frame.Check) : Endpoint L Bool (Option Message) :=
  let p := check limit
  Endpoint.receiveUntil peer (fun m => Frame.runCheck p (Frame.delivered limit m)) limit []

end Constructions.FlockTyped.Frame

namespace Constructions.FlockTyped.Format
open Verity Verity.Circuit Rounds

/-- A framing circuit recognizes exactly one value, with no trailing bits.
It need only agree with decoding on prefixes that fit the public budget. -/
class Framing {R : Type} (f : Format R) where
  test : Frame.Check
  correct : ∀ n (m : Message), m.length ≤ n →
    (test n).run @BoolGate.eval id (Frame.delivered n m) 0 = (f.codec.decode m).isSome

variable {X : Type} {f : Format X} {r : Message → Option Message}

/-- The circuit parser and the typed reader leave exactly the same
suffix, including failure on malformed input. -/
def Suffix (read : Message → Option (X × Message)) (r : Message → Option Message) : Prop :=
  ∀ m, (read m).map Prod.snd = r m

theorem Suffix.decode (h : Suffix f.read r) (m : Message) :
    (f.codec.decode m).isSome = decide (r m = some []) := by
  rw [← h m]
  simp only [codec]
  cases f.read m with
  | none => rfl
  | some pair =>
    obtain ⟨_, t⟩ := pair
    cases t <;> simp

theorem Suffix.decides {n : Nat}
    {p : Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n)}
    (hp : Frame.Advances p r) (h : Suffix f.read r) (m : Message) (fit : m.length ≤ n) :
    (Frame.complete p).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0 =
      (f.codec.decode m).isSome := by
  rw [hp.complete m fit, h.decode]

namespace Framing
variable {R : Type} {f : Format R}

@[implicit_reducible] def parsed {r : Message → Option Message} (p : (n : Nat) → Program BoolGate (Frame.buffer n) (Frame.cursor n))
    (hp : ∀ n, Frame.Advances (p n) r) (h : Format.Suffix f.read r) : Format.Framing f :=
  Format.Framing.mk (fun n => Frame.complete (p n)) fun n m fit => h.decides (hp n) m fit

@[implicit_reducible] def fixed {w : Nat} (h : Format.Suffix f.read (Frame.skipFixed w)) : Format.Framing f :=
  Format.Framing.mk (Frame.checkWidth w) fun n m fit => by
    rw [Frame.checkWidth_eq _ n _ fit, h.decode]
    apply Bool.eq_iff_iff.mpr
    unfold Frame.skipFixed
    split <;> simp [List.drop_eq_nil_iff] <;> omega

@[implicit_reducible] def block {w : Nat} (h : Format.Suffix f.read (Frame.skipBlock w)) : Format.Framing f :=
  parsed (fun n => Frame.block n w) (fun n => Frame.advances_block n w) h

end Framing

end Constructions.FlockTyped.Format

namespace Constructions.FlockTyped
open Verity

/-- One level sends rows, salts and paths in that order. -/
def Frame.queried (w n : Nat) :=
  let part (bits : Nat) := Frame.loop (Frame.block n bits)
  Circuit.Program.seq (part 128) (Frame.next
    (Circuit.Program.seq (part 1) (Frame.next (part w))))

def Frame.skipQueried (w : Nat) (m : Rounds.Message) :=
  let part (bits : Nat) := Frame.skipList (Frame.skipBlock bits)
  (part 128 m).bind fun t => (part 1 t).bind (part w)

theorem Frame.advances_queried (w n : Nat) :
    Frame.Advances (Frame.queried w n) (Frame.skipQueried w) :=
  (Frame.advances_block n 128).loop.seq
    ((Frame.advances_block n 1).loop.seq (Frame.advances_block n w).loop)

/-- The suffix after all levels is empty in a plain reply and starts the
inner proof in masked mode. -/
def Frame.queries (w n : Nat) := Frame.loop (Frame.queried w n)

def Frame.skipQueries (w : Nat) := Frame.skipList (Frame.skipQueried w)

theorem Frame.advances_queries (w n : Nat) :
    Frame.Advances (Frame.queries w n) (Frame.skipQueries w) :=
  (Frame.advances_queried w n).loop

end Constructions.FlockTyped
