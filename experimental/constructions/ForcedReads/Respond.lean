module

public import constructions.Common.Program
public import constructions.ForcedReads.Codec

/-! The caller chooses the encoding and releases the challenge. The finite
    read and rekey circuits take their component programs explicitly. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity.Circuit Shape
open scoped Verity.Circuit.Program
variable {Op : Nat → Type} [GateCodec Op] {K E S B D : Shape} {V : Type}
  {eval : ∀ {n}, Op n → (Fin n → V) → V} {test : V → Bool}

def respond (decode : Program Op (sum K E) B) (hash : Program Op (sum S E) D) :
    Program Op (sum K (sum E S)) (sum B D) :=
  program (key, enc, challenge) do
    let block ← decode (key, enc)
    let digest ← hash (challenge, enc)
    return (block, digest)

def rekey (decode : Program Op (sum K E) B) (write : Program Op (sum K B) E) :
    Program Op (sum K (sum E K)) E :=
  program (oldKey, enc, newKey) do
    let block ← decode (oldKey, enc)
    let next ← write (newKey, block)
    return next

theorem respond_eq {decode : Program Op (sum K E) B} {hash : Program Op (sum S E) D}
    {key : K.Pos → V} {enc : E.Pos → V} {s : S.Pos → V} {block : B.Pos → V} {digest : D.Pos → V}
    (hd : decode.run @eval test (Sum.elim key enc) = block)
    (hh : hash.run @eval test (Sum.elim s enc) = digest) :
    (respond decode hash).run @eval test (Sum.elim key (Sum.elim enc s)) =
      Sum.elim block digest := by
  unfold respond
  refine Program.run_call hd ?_
  refine Program.run_call hh ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_left, Program.inputs_right, Program.inputs_id, Sum.elim_inl, Sum.elim_inr]

theorem rekey_eq {decode : Program Op (sum K E) B} {write : Program Op (sum K B) E}
    {key next : K.Pos → V} {enc result : E.Pos → V} {block : B.Pos → V}
    (hd : decode.run @eval test (Sum.elim key enc) = block)
    (hw : write.run @eval test (Sum.elim next block) = result) :
    (rekey decode write).run @eval test (Sum.elim key (Sum.elim enc next)) = result := by
  unfold rekey
  refine Program.run_call hd ?_
  refine Program.run_call hw ?_
  rw [Program.run_ret]
  simp only [Program.inputs_right, Program.inputs_id, Sum.elim_inr]

variable {n m : Nat}

/-- Fixed addresses against one snapshot. Each occurrence has its own challenge. -/
def reads (slot : Fin m → Fin n) (read : Program Op (sum K (sum E S)) (sum B D)) :
    Program Op (sum (prod (axis n) (sum K E)) (prod (axis m) S)) (prod (axis m) (sum B D)) :=
  .ret (Wiring.ofFn (O := prod (axis m) (sum K (sum E S))) fun (i,a) =>
    match a with
    | .inl k => .inl (slot i, .inl k)
    | .inr (.inl e) => .inl (slot i, .inr e)
    | .inr (.inr s) => .inr (i,s)) ≫ read.map m

theorem reads_eq (slot : Fin m → Fin n) (read : Program Op (sum K (sum E S)) (sum B D))
    (state : Fin n → (sum K E).Pos → V) (s : Fin m → S.Pos → V) (i : Fin m) (a : (sum B D).Pos) :
    (reads slot read).run @eval test (Sum.elim (Function.uncurry state) (Function.uncurry s)) (i,a) =
      read.run @eval test (Sum.elim (state (slot i) ∘ Sum.inl)
        (Sum.elim (state (slot i) ∘ Sum.inr) (s i))) a := by
  unfold reads
  rw [Program.run_seq, Program.run_map, Program.run_ret]
  apply congrArg (fun x => read.run @eval test x a)
  funext j
  unfold Verity.Circuit.Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  rcases j with k | (e | c) <;> rfl

end Constructions.ForcedReads
