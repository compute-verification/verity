module

public import verity.Named
public import verity.Layout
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
  {Key Block Enc Challenge Digest : Type}
  [Layout Key] [Layout Block] [Layout Enc] [Layout Challenge] [Layout Digest]

local infixr:25 " ⟶ " => Typed G Tag

def respond (decode : (Key × Enc) ⟶ Block) (hash : (Challenge × Enc) ⟶ Digest) :
    (Key × Enc × Challenge) ⟶ (Block × Digest) :=
  program (key, E, challenge) do
    let B ← decode (key, E)
    let d ← hash (challenge, E)
    return (B, d)

theorem respond_eq (eval : ∀ {I O}, G I O → (I → Bool) → O → Bool)
    (C : Codec Key Block Enc) (H : Challenge → Enc → Digest)
    (decode : (Key × Enc) ⟶ Block) (hash : (Challenge × Enc) ⟶ Digest)
    (hd : ∀ k E, decode.run (m := Id) eval id (encode (k,E)) = encode (C.decode k E))
    (hh : ∀ s E, hash.run (m := Id) eval id (encode (s,E)) = encode (H s E))
    (k : Key) (E : Enc) (s : Challenge) :
    (respond decode hash).run (m := Id) eval id (encode (k,E,s)) =
      encode (C.respond H k E s) := by
  funext i
  cases i with
  | inl j =>
    refine Eq.trans ?_ (congrFun (hd k E) j)
    apply congrArg (fun x => decode.run (m := Id) eval id x j)
    funext i
    cases i <;> rfl
  | inr j =>
    refine Eq.trans ?_ (congrFun (hh s E) j)
    apply congrArg (fun x => hash.run (m := Id) eval id x j)
    funext i
    cases i <;> rfl
end Constructions.ForcedReads
