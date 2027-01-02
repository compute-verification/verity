module

public import constructions.FlockTyped.MaskedSession
public import constructions.FlockTyped.Replies

/-! Masked sessions use the ordinary front, folds and query formats.
Only the first opening level and the inner argument add fields. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section
variable {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)

/-- What a repetition owes until after the session's last coin. -/
def Format.maskedOpenings (n : Format E) (table : Format (List (Queried Digest)))
    (paths : Format (List (List Digest))) : Format (MaskedOpenings Digest E) :=
  (table.pair (n.pair (Format.bits.pair ((Format.list (n.pair n)).pair
    (Format.salts.pair paths))))).map
    (fun p => ⟨p.1, ⟨p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩⟩)
    fun o => (o.table, o.inner.τ, o.inner.salt, o.inner.columns, o.inner.salts, o.inner.paths)

open scoped Circuit.Program in
/-- The inner opening follows the table with no intervening message boundary.
It contains τ, its salt, pairs of field elements, salts and paths. -/
def Frame.innerReply (bits width n : Nat) :=
  let columns := Frame.block n (bits + bits)
  let salts := Frame.loop (Frame.block n 1)
  let paths := Frame.loop (Frame.block n width)
  Frame.fixed n bits ≫ Frame.next
    (Frame.block n 1 ≫ Frame.next (columns ≫ Frame.next (salts ≫ Frame.next paths)))

def Frame.skipInner (bits w : Nat) (m : Message) :=
  (Frame.skipFixed bits m).bind fun t =>
    (Frame.skipBlock 1 t).bind fun u =>
      (Frame.skipBlock (bits+bits) u).bind fun v =>
        (Frame.skipList (Frame.skipBlock 1) v).bind (Frame.skipList (Frame.skipBlock w))

theorem Frame.advances_inner (bits w n : Nat) :
    Frame.Advances (Frame.innerReply bits w n) (Frame.skipInner bits w) :=
  (Frame.advances_fixed n bits).seq ((Frame.advances_block n 1).seq
    ((Frame.advances_block n (bits+bits)).seq
      ((Frame.advances_block n 1).loop.seq (Frame.advances_block n w).loop)))

def Frame.maskedReply (bits width n : Nat) :=
  Circuit.Program.seq (Frame.queries width n) (Frame.next (Frame.innerReply bits width n))

def Format.maskedReply (coin : Codec E) (bits : Nat) (digest : Codec Digest) (w : Nat) :=
  Format.framed (.maskedOpenings (.number coin bits) (.queries digest w) (.paths digest w))
    (Frame.maskedReply bits w)
    (fun n => (Frame.advances_queries w n).seq (Frame.advances_inner bits w n))
    (by
      unfold Format.maskedOpenings
      apply Format.Tracks.map
      have field := Format.width_number coin bits
      have salt : Format.Tracks Format.bits (Frame.skipBlock 1) := by
        rw [Format.bits_eq]
        exact Format.Width.tracks (f := Format.bit) (Format.width_fixed Codec.bit 1)
      exact (Format.tracks_framed _ _ _ _).pair (field.tracks_fixed.pair
        (salt.pair ((field.pair field).tracks.pair
          ((Format.tracks_blocks _ _ _).pair (Format.tracks_blocks _ _ _))))))

theorem Format.maskedReply_eq (coin : Codec E) (bits : Nat) (digest : Codec Digest) (w : Nat) :
    Format.maskedReply coin bits digest w =
      Format.maskedOpenings (.number coin bits) (.queries digest w) (.paths digest w) := by
  erw [Format.maskedReply, Format.framed_eq]

end

namespace Draws
variable {E : Type} (f : Format E)

/-- Masking changes level zero. The challenge reader above it is shared. -/
def hidden (m : Nat) : Draws (HiddenCoins E) := do
  let point ← next (f.vector (m - 7))
  let batch ← next f
  let rounds ← lanes f (lanesAt m 0)
  let pair ← next f.wide
  let other ← next f.wide
  let samples ← vectorM (sample f (levelAt m 1).cols) 2
  let q ← query f (hiddenQueries m)
  let (fs,last,final) ← levels f m (List.range' 1 (levelsAt m - 2))
  return ⟨⟨List.ofFn point,batch,⟨rounds,List.ofFn samples,q⟩ :: fs,last,final⟩,pair,other⟩

def inner (f : Format E) : Draws (InnerCoins E) := do
  let sacrifice ← next f
  let batch ← next (f.vector 10)
  let β ← next f
  let columns ← next (f.vector innerQueries)
  return ⟨sacrifice,List.ofFn batch,β,List.ofFn columns⟩

def maskedRepetition (S : Constraints) : Draws (MaskedCoins E S) := do
  let z ← zerocheck f S
  let l ← lincheck f S
  let r ← ringSwitch f S
  let h ← hidden f S.m
  return ⟨⟨z,l,r,h.opening⟩,h.pair,← inner f⟩

def maskedSession (S : Constraints) : Draws (MaskedSessionCoins E S) :=
  twice f S (maskedRepetition f S) MaskedSessionCoins.mk

end Draws

namespace Format
variable {E D : Type} (coin : Codec E) (bits : Nat) (dg : Codec D) (db : Nat)
local notation "field" => number coin bits
local notation "cap" => fixedList dg db

/-- The pair of sums ends one frame. The blinded claim, padding,
next polynomial and cap share the following frame. -/
def hidden (m : Nat) : Format (HiddenResponse D E E) Message :=
  let n := field
  let first := n.frame.pair (n.said.frame.pair (n.said.frames (lanesAt m 0 - 1)))
  let hand := (n.wide.pair n.wide).frame
  let close := ((list n.said).pair (n.wide.pair ((list n.wide).pair (n.said.pair cap)))).frame
  let samples := ((n.pair n.said).frames 2).pair n.said.frame
  let rest := levels coin bits dg db m (List.range' 1 (levelsAt m - 2))
  (first.pair (hand.pair (close.pair (samples.pair rest)))).map
    (fun ((v,p,lanes),(e₀,e₁),(rs,b,pad,after,root),(xs,batch),fs,head,tail,word) =>
      ⟨v,p,List.ofFn lanes,⟨e₀,e₁,b,pad⟩,after,⟨rs,root,List.ofFn xs,batch⟩ :: fs,List.ofFn head ++ tail,word⟩)
    (fun o =>
      let f := o.folds.headD ⟨[],[],[],o.first⟩
      let k := lanesAt m (levelsAt m - 1) - 1
      ((o.value,o.first,fun i => o.lanes.getD i.val o.first),(o.handOver.e0,o.handOver.e1),
        (f.rounds,o.handOver.blinded,o.handOver.padding,o.after,f.cap),
        ((fun i => f.samples.getD i.val (o.value,o.first)),f.batch),o.folds.tail,
        (fun i => o.last.getD i.val o.first),o.last.drop k,o.word))

def inner : Format (InnerResponse E D) Message :=
  let n := field
  (n.frame.pair ((n.pair n).frame.pair ((fixed dg db).frame.pair
      (n.fields bits (width_number coin bits)).frame))).map
    (fun (c,(ρ,σ),sealed,y) => ⟨c,ρ,σ,sealed,y⟩) (fun r => (r.c,(r.ρ,r.σ),r.sealed,r.y))

def maskedRepetition (S : Constraints) : Format (MaskedResponse D E S) Message :=
  ((fixed dg db).frame.pair ((front field S).pair
      ((hidden coin bits dg db S.m).pair (inner coin bits dg db)))).map
    (fun (pads,(z,l,r),o,i) => ⟨pads,⟨z,l,r,o⟩,i⟩)
    (fun r => (r.pads,(r.covered.zerocheck,r.covered.lincheck,r.covered.ringSwitch),r.covered.opening,r.inner))

def maskedSession (S : Constraints) : Format (MaskedSessionResponse D E S) Message :=
  (twice cap (maskedRepetition coin bits dg db S) (maskedReply coin bits dg db)).map
    (fun (root,first,second,opens) => ⟨root,first,second,opens⟩)
    (fun r => (r.root,r.first,r.second,r.openings))

end Format

variable {E : Type} [OfNat E 0]

/-- The first masked query and the inner check change the public challenge shape. -/
def zeroMaskedCoins (S : Constraints) : MaskedSessionCoins E S :=
  let plain := zeroCoins (E := E) S
  let zeros := fun n => List.replicate n (0 : E)
  let query₀ : QueryCoins E := ⟨zeros (hiddenQueries S.m), zeros (Nat.log2 (hiddenQueries S.m - 1) + 1), 0⟩
  let opening := { plain.first.opening with
    folds := plain.first.opening.folds.modifyHead fun f => { f with query := query₀ } }
  let rep : MaskedCoins E S := ⟨{ plain.first with opening := opening }, (⟨0, 0⟩, ⟨0, 0⟩),
    ⟨0, zeros 10, 0, zeros innerQueries⟩⟩
  ⟨plain.points, rep, rep⟩

end Constructions.FlockTyped
