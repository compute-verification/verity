module

public import constructions.Common.Program
public import constructions.ForcedReads.Codec

@[expose] public section

/- A local computation once a read has selected an encoding and received
   its challenge. The enclosing protocol owns those two decisions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity.Dataflow
open scoped Verity.Dataflow.Named
open Layout (encode)

universe u
variable {G : Type → Type → Type u} {Tag : Type}
  {I J K X Y : Type}

/-- The ports can carry whole words in a protocol or bits in a circuit. -/
def respond (decode : Program G Tag (I ⊕ J) X) (hash : Program G Tag (K ⊕ J) Y) :
    Program G Tag (I ⊕ J ⊕ K) (X ⊕ Y) :=
  program (key, E, challenge) do
    let B ← decode (key, E)
    let d ← hash (challenge, E)
    return (B, d)

/-- Change a block's key without exposing the decoded block as an output. -/
def rekey (decode : Program G Tag (I ⊕ J) X) (write : Program G Tag (I ⊕ X) J) :
    Program G Tag (I ⊕ J ⊕ I) J :=
  program (oldKey, E, newKey) do
    let B ← decode (oldKey, E)
    let E' ← write (newKey, B)
    return E'

variable {Key Block Enc Challenge Digest : Type}
  [Layout Key] [Layout Block] [Layout Enc] [Layout Challenge] [Layout Digest]

local infixr:25 " ⟶ " => Typed G Tag

theorem respond_eq (eval : ∀ {I O}, G I O → (I → Bool) → O → Bool)
    (C : Codec Key Block Enc) (H : Challenge → Enc → Digest)
    (decode : (Key × Enc) ⟶ Block) (hash : (Challenge × Enc) ⟶ Digest)
    (hd : ∀ k E, decode.run (m := Id) eval id (encode (k,E)) = encode (C.decode k E))
    (hh : ∀ s E, hash.run (m := Id) eval id (encode (s,E)) = encode (H s E))
    (k : Key) (E : Enc) (s : Challenge) :
    (respond decode hash).run (m := Id) eval id (encode (k,E,s)) =
      encode (C.decode k E, H s E) := by
  unfold respond
  refine Program.run_call (hd k E) ?_
  refine Program.run_call (hh s E) ?_
  funext i
  cases i <;> rfl

theorem rekey_eq (eval : ∀ {I O}, G I O → (I → Bool) → O → Bool)
    (C : Codec Key Block Enc)
    (decode : (Key × Enc) ⟶ Block) (write : (Key × Block) ⟶ Enc)
    (hd : ∀ k E, decode.run (m := Id) eval id (encode (k,E)) = encode (C.decode k E))
    (hw : ∀ k B, write.run (m := Id) eval id (encode (k,B)) = encode (C.encode k B))
    (k : Key) (E : Enc) (k' : Key) :
    (rekey decode write).run (m := Id) eval id (encode (k,E,k')) =
      encode (C.encode k' (C.decode k E)) := by
  unfold rekey
  refine Program.run_call (hd k E) ?_
  refine Program.run_call (hw k' (C.decode k E)) ?_
  rfl

variable {n m : Nat}

/-- One fixed schedule against an unchanged snapshot. Repeated addresses
    reuse the same key and encoding wires. Challenges are indexed by occurrence. -/
def reads (slot : Fin m → Fin n) (read : (Key × Enc × Challenge) ⟶ (Block × Digest)) :
    ((Fin n → Key × Enc) × (Fin m → Challenge)) ⟶ (Fin m → Block × Digest) :=
  (read.map m).rewire fun (i,a) =>
    match a with
    | .inl k => .inl (slot i, .inl k)
    | .inr (.inl e) => .inl (slot i, .inr e)
    | .inr (.inr s) => .inr (i,s)

theorem reads_eq (eval : ∀ {I O}, G I O → (I → Bool) → O → Bool)
    (C : Codec Key Block Enc) (H : Challenge → Enc → Digest)
    (slot : Fin m → Fin n) (read : (Key × Enc × Challenge) ⟶ (Block × Digest))
    (hr : ∀ k E s, read.run (m := Id) eval id (encode (k,E,s)) = encode (C.decode k E, H s E))
    (state : Fin n → Key × Enc) (s : Fin m → Challenge) :
    (reads slot read).run (m := Id) eval id (encode (state,s)) =
      encode (A := Fin m → Block × Digest) (fun i =>
        let (k,E) := state (slot i)
        (C.decode k E, H (s i) E)) := by
  funext ⟨i,b⟩
  unfold reads
  rw [Program.run_rewire, Program.run_map]
  refine Eq.trans ?_ (congrFun (hr (state (slot i)).1 (state (slot i)).2 (s i)) b)
  apply congrArg (fun x => read.run (m := Id) eval id x b)
  funext a
  rcases a with k | (e | c) <;> rfl

end Constructions.ForcedReads
