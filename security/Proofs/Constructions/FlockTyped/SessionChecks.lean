module

public import Proofs.Constructions.FlockTyped.PhaseChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds
open scoped Program

namespace Phase.Checks
variable {R : Type} {f : Format R}

def parsed {r : Message → Option Message} (p : (n : Nat) → Program BoolGate (Frame.buffer n) (Frame.cursor n))
    (hp : ∀ n, Frame.Advances (p n) r) (h : Format.Suffix f.read r) : Checks (.send f) :=
  send (fun n => Frame.complete (p n)) fun m => h.decides (hp _) m (Nat.le_refl _)

def fixed {w : Nat} (h : Format.Suffix f.read (Frame.skipFixed w)) : Checks (.send f) :=
  send (Frame.checkWidth w) fun m => by
    rw [Frame.checkWidth_eq _ _ _ (Nat.le_refl _), h.decode]
    apply Bool.eq_iff_iff.mpr
    unfold Frame.skipFixed
    split <;> simp [List.drop_eq_nil_iff] <;> omega

def block {w : Nat} (h : Format.Suffix f.read (Frame.skipBlock w)) : Checks (.send f) :=
  parsed (fun n => Frame.block n w) (fun n => Frame.advances_block n w) h

end Phase.Checks

namespace Deployed
open Phase.Checks
open Format (suffix_number suffix_digest suffix_digestBlock)
local notation "num" => Format.number numberCodec 128
local notation "cap" => Format.fixedList digestCodec 512

theorem wideWidth : Format.Suffix (num).wide.read (Frame.skipFixed (128+128)) :=
  (suffix_number.fixedPair suffix_number).map _ _

theorem saidWidth : Format.Suffix (num).said.read (Frame.skipFixed (256+256)) :=
  wideWidth.fixedPair wideWidth

def frontChecks (S : Constraints) : Phase.Checks (frontPhase numberCodec 128 S) := by
  have row := suffix_number.vector 64
  have pair := suffix_number.fixedPair suffix_number
  repeat' first
    | apply append
    | apply each
    | apply via
    | exact draw
    | exact fixed pair
    | exact fixed row
    | exact fixed (row.fixedPair row)
    | exact fixed (suffix_number.vector 128)

def lanesChecks (k : Nat) : Phase.Checks (lanesPhase numberCodec 128 k) :=
  .append .draw (.each (.via (.append (.fixed saidWidth) .draw)))

def closeChecks {T : Type} {f : Format T} {q z : Nat} (x : Phase.Checks (.send f)) :
    Phase.Checks (closePhase numberCodec 128 f q z) := by
  repeat' first
    | exact x
    | apply append
    | apply each
    | apply via
    | exact draw
    | exact fixed saidWidth
    | exact fixed (suffix_number.fixedPair saidWidth)

theorem numberBlock : Format.Suffix ((num).fields 128 (Format.width_number numberCodec 128)).read
    (Frame.skipBlock 128) := by
  rw [Format.fields_eq]
  exact suffix_number.block

def tailChecks {T : Type} {f : Format T} {w : Nat} (h : Format.Suffix f.read (Frame.skipBlock w)) :
    Phase.Checks (.send ((num).said.list.pair f)) :=
  parsed (fun n => Frame.block n 512 ≫ Frame.next (Frame.block n w))
    (fun n => (Frame.advances_block n 512).seq (Frame.advances_block n w)) (saidWidth.block.pair h)

def foldChecks (m l : Nat) : Phase.Checks (foldPhase numberCodec 128 digestCodec 512 m l) :=
  .via (.append (lanesChecks _) (closeChecks (tailChecks suffix_digestBlock)))

def lastChecks (m : Nat) : Phase.Checks (lastPhase numberCodec 128 m) :=
  .append (lanesChecks _) (.append (tailChecks numberBlock) (.append .draw (.append .draw .draw)))

def openingChecks (m : Nat) : Phase.Checks (openingPhase numberCodec 128 digestCodec 512 m) :=
  .via (.append .draw (.append (.fixed suffix_number) (.append .draw (.append (.fixed saidWidth)
    (.append (.list (foldChecks m)) (lastChecks m))))))

def hiddenTailChecks : Phase.Checks (.send ((num).said.list.pair ((num).wide.pair
    ((num).wide.list.pair ((num).said.pair cap))))) :=
  parsed (fun n => Frame.block n 512 ≫ Frame.next (Frame.fixed n 256 ≫ Frame.next
    (Frame.block n 256 ≫ Frame.next (Frame.fixed n 512 ≫ Frame.next (Frame.block n 512)))))
    (fun n => (Frame.advances_block n 512).seq ((Frame.advances_fixed n 256).seq
      ((Frame.advances_block n 256).seq ((Frame.advances_fixed n 512).seq (Frame.advances_block n 512)))))
    (saidWidth.block.pair (wideWidth.pair (wideWidth.block.pair (saidWidth.pair suffix_digestBlock))))

def hiddenChecks (m : Nat) : Phase.Checks (hiddenOpeningPhase numberCodec 128 digestCodec 512 m) :=
  .via (.append .draw (.append (.fixed suffix_number) (.append .draw (.append (.fixed saidWidth)
    (.append (lanesChecks _) (.append (.fixed saidWidth) (.append .draw (.append .draw
      (.append (closeChecks hiddenTailChecks) (.append (.list (foldChecks m)) (lastChecks m)))))))))))

def innerChecks : Phase.Checks (innerPhase numberCodec 128 digestCodec 512) :=
  by
    repeat' first | apply append | apply via | exact draw
    · exact fixed suffix_number
    · exact fixed (suffix_number.fixedPair suffix_number)
    · exact fixed suffix_digest
    · exact block numberBlock

def twiceChecks {R C O : Type} {p : Phase R C} {f : Format O} {S : Constraints}
    (x : Phase.Checks p) (y : Phase.Checks (.send f)) :
    Phase.Checks (twicePhase numberCodec 128 digestCodec 512 S p f) :=
  .append (.block suffix_digestBlock) (.append .draw (.append x (.append x (.append y y))))

def sessionChecks (S : Constraints) : Phase.Checks (sessionPhase numberCodec 128 digestCodec 512 S) :=
  .via (twiceChecks (.via (.append (frontChecks S) (openingChecks S.m)))
    (.send (fun n => Frame.complete (Frame.queries 512 n)) fun m => Format.plain_opening_parse m (Nat.le_refl _)))

def maskedSessionChecks (S : Constraints) :
    Phase.Checks (maskedSessionPhase numberCodec 128 digestCodec 512 S) :=
  .via (twiceChecks (.via (.append (.fixed suffix_digest)
    (.append (frontChecks S) (.append (hiddenChecks S.m) innerChecks))))
    (.send (fun n => Frame.complete (Frame.maskedReply 128 512 n)) fun m =>
      Format.masked_opening_parse m (Nat.le_refl _)))

end Deployed
end Constructions.FlockTyped
