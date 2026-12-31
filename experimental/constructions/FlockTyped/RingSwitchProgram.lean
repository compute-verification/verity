module

public import constructions.FlockTyped.LincheckWitness
public import constructions.FlockTyped.RingSwitch
public import constructions.FlockTyped.Zerocheck

/-! The 128 columns are shared by all claims. For each claim the verifier
reads all slices once before releasing its seven challenges. Only then,
after all claims, does it send the batch. The packing operations on these
local outputs are the same ones used by the typed protocol. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Switch
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

abbrev Slices := axis 128
abbrev Point := axis 7
abbrev Bits (d : Nat) := prod Slices (axis d)
abbrev Query (d : Nat) := (axis d).sum (Slices.sum Point)
abbrev Answer := (Slices.sum Point).sum (Slices.sum Scalar)

def readSlices : Circuit (Slices.sum (Slices.sum Point)) (Point.sum (Slices.sum Scalar)) :=
  program (s,w,r) do
    let value ← product 128 (s,w)
    return (r,s,value)

def oneClaim (d : Nat) : Circuit ((Bits d).sum (Query d)) Answer :=
  program (bits,e,w,r) do
    let s ← Program.annotate prover (collapse 128 d) (e,bits)
    let (issued,received,value) ← Program.annotate verifier readSlices (s,w,r)
    let point ← Program.annotate prover (wires Point) issued
    return ((s,point),received,value)

abbrev Input (k d : Nat) := (Bits d).sum ((prod (axis k) (Query d)).sum (axis k))
abbrev Output (k : Nat) := (prod (axis k) Answer).sum (axis k)

def exchange (k d : Nat) : Circuit (Input k d) (Output k) :=
  program (bits,queries,batch) do
    let answers ← (oneClaim d).mapWith k (bits,queries)
    let challenges ← Program.annotate prover (wires (axis k)) batch
    return (answers,challenges)

def source (k d : Nat) : (Input k d).Pos → Nat :=
  Sum.elim (fun _ => prover) (Sum.elim (fun (_,i) => owners (A := axis d) (B := Slices.sum Point) i)
    (fun _ => verifier))

def target (k : Nat) : (Output k).Pos → Nat :=
  Sum.elim (fun (_,i) => owners (A := Slices.sum Point) (B := Slices.sum Scalar) i) (fun _ => prover)

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] (S : Constraints)
  (z : Table S) (pc vc : Fin S.claims → Claim E E S) (ch : RingSwitchCoins E S)

def inputs : (Input S.claims (2^(S.m-7))).Pos → E :=
  Sum.elim (fun (v,y) => ones (bit z) (128*y.val + v.val))
    (Sum.elim (fun (i,j) => Sum.elim (fun y => eqAt (pc i).tail y.val)
      (Sum.elim (switchWeight (vc i)) (ch.points i)) j) ch.batch)

def issued (y : (Output S.claims).Pos → E) : RingSwitchCoins E S :=
  ⟨fun i j => y (.inl (i,.inl (.inr j))), fun i => y (.inr i)⟩

def sent (y : (Output S.claims).Pos → E) : RingSwitchResponse E S :=
  ⟨fun i v => y (.inl (i,.inl (.inl v)))⟩

def received (y : (Output S.claims).Pos → E) : RingSwitchResponse E S :=
  ⟨fun i v => y (.inl (i,.inr (.inl v)))⟩

def equations (y : (Output S.claims).Pos → E) : List (Equation E) :=
  (List.finRange S.claims).map fun i => (0 + y (.inl (i,.inr (.inr 0))), (vc i).value)

end Constructions.FlockTyped.Switch
