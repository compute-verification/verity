module

public import verity.Layout
public import verity.Named
public import security.Proofs.Dataflow
public import security.Proofs.Projection
meta import verity.runtime.Endpoint
meta import verity.Layout
meta import Base.Field
meta import verity.circuits.Program
public import Base.Field
public import verity.circuits.Program

/- Flock's field addition. Both implementations use the same 256 input
   and 128 output bits. Low limb first, least significant bit first. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock.Addition
open Verity.Dataflow Verity.Dataflow.Layout
open _root_.Flock (F128)

instance : Layout F128 := via (fun a => (a.lo,a.hi)) (fun p => ⟨p.1,p.2⟩) (fun _ => rfl)

abbrev Basis := Verity.Instruction Verity.Program.BitOp Verity.GatesOnly

def bits : ∀ {I O}, Basis I O → (I → Bool) → O → Bool
  | _, _, .action g, x, _ => Verity.Program.BitOp.eval g x
  | _, _, .compute f, _, _ => nomatch f

def nand : Program Basis Empty (Fin 2) Unit := .prim (.action .nand)
def pair {A : Type} (x y : A) (i : Fin 2) := if i = 0 then x else y

def bitXor : Program Basis Empty (Fin 2) Unit :=
  .let nand id <|
  .let nand (pair (.inl 0) (.inr ())) <|
  .let nand (pair (.inl (.inl 1)) (.inl (.inr ()))) <|
  .let nand (pair (.inl (.inr ())) (.inr ())) (.ret Sum.inr)

theorem bitXor_correct (x : Fin 2 → Bool) :
    bitXor.run (m := Id) bits id x () = (x 0 ^^ x 1) := by
  change (!((!(x 0 && !(x 0 && x 1))) && (!(x 1 && !(x 0 && x 1))))) = _
  cases x 0 <;> cases x 1 <;> rfl

def pointwise {I : Type} [order : Numbering I] :
    Program Basis Empty (I ⊕ I) I :=
  .let (bitXor.map order.size)
    (fun (i,j) => pair (.inl (order.name i)) (.inr (order.name i)) j)
    (.ret (fun i => .inr (order.index i,())))

private theorem pointwise_correct {I : Type} [order : Numbering I]
    (x : I ⊕ I → Bool) (i : I) :
    pointwise.run (m := Id) bits id x i = (x (.inl i) ^^ x (.inr i)) := by
  let arg := fun (a : Fin order.size × Fin 2) =>
    x (pair (.inl (order.name a.1)) (.inr (order.name a.1)) a.2)
  change (bitXor.map order.size).run (m := Id) bits id arg (order.index i,()) = _
  rw [Program.run_map, bitXor_correct]
  simp [arg, pair, order.name_index]

def fieldAdd : Typed Basis Empty (F128 × F128) F128 := pointwise

-- The premise needed for arbitrary peers. This is stronger than testing
-- values of the form encode a.
theorem fieldAdd_all (x : Wires (F128 × F128) → Bool) :
    fieldAdd.run (m := Id) bits id x = lift (fun ab : F128 × F128 => ab.1 + ab.2) x := by
  funext i
  rw [fieldAdd, pointwise_correct]
  rcases i with ⟨⟨⟨j⟩⟩ | ⟨⟨j⟩⟩⟩
  ·
    change _ = ((ofBits (n:=64) (fun k => x (.inl ⟨.inl ⟨k⟩⟩))) ^^^
      (ofBits (fun k => x (.inr ⟨.inl ⟨k⟩⟩)))).getLsbD j.val
    rw [BitVec.getLsbD_xor,read_ofBits,read_ofBits]
  ·
    change _ = ((ofBits (n:=64) (fun k => x (.inl ⟨.inr ⟨k⟩⟩))) ^^^
      (ofBits (fun k => x (.inr ⟨.inr ⟨k⟩⟩)))).getLsbD j.val
    rw [BitVec.getLsbD_xor,read_ofBits,read_ofBits]

theorem fieldAdd_correct (a b : F128) :
    fieldAdd.run (m := Id) bits id (encode (a,b)) = encode (a+b) :=
  (fieldAdd_all _).trans (lift_encode _ _)

inductive Op : Type → Type → Type where
  | add : Op (Wires (F128 × F128)) (Wires F128)

def eval : ∀ {A B}, Op A B → (A → Bool) → B → Bool
  | _, _, .add => lift (fun ab : F128 × F128 => ab.1 + ab.2)

def lower : ∀ {A B}, Op A B → Program Basis Empty A B
  | _, _, .add => fieldAdd

theorem same_endpoint {L I O : Type} (p : Program (LocalOp L Op) Empty I O) :
    (p.expand (LocalOp.expand lower)).run (Verity.Endpoint.handle bits) id =
      p.run (Verity.Endpoint.handle eval) id := by
  apply run_local_expand
  intro A B g x
  cases g
  exact fieldAdd_all x

open Verity
open scoped Verity.Dataflow.Named
inductive Party where
  | prover | verifier
  deriving DecidableEq
open Party
local infixr:25 " ⟶ " => Typed Op Party

def add : (F128 × F128) ⟶ F128 := .prim .add

/-- Lower the body of one placement before projection. The input bundles
    may be split arbitrarily across the two parties. -/
theorem same_step (src : Wires (F128 × F128) → Party) (owner peer : Party) :
    (Projection.stepHere src owner (fieldAdd.filterMapAnnotations Empty.elim) peer).run
        (Endpoint.handle bits) id =
    (Projection.stepHere src owner add peer).run (Endpoint.handle eval) id := by
  apply Projection.run_stepHere_congr
  rw [Program.run_filterMapAnnotations]
  exact funext fieldAdd_all

def total : (F128 × F128 × F128) ⟶ F128 :=
  program (a, b, c) do
    let s ← place prover add (a, b)
    let t ← place verifier add (s, c)
    return t

theorem total_correct (a b c : F128) :
    total.run (m := Id) eval id (encode (a,b,c)) = encode ((a+b)+c) := by
  have h (x y : F128) : eval .add (encode (x,y)) = encode (x+y) :=
    lift_encode (fun p : F128 × F128 => p.1+p.2) (x,y)
  change eval .add (Sum.elim (eval .add (encode (a,b))) (encode c)) = _
  rw [h]
  exact h _ _

def owner : Wires (F128 × F128 × F128) → Party :=
  Sum.elim (fun _ => prover) (Sum.elim (fun _ => prover) (fun _ => verifier))

def result : Wires F128 → Party := fun _ => verifier
def endpoints := project? owner result total

-- The same prefix, even with an early stop or another participant's program.
theorem connect_eq {I O B : Type} (p : Program (LocalOp Party Op) Empty I O)
    (x : I → Bool) (peer : Endpoint Party Bool B) (allow : Bool → Bool) :
    Endpoint.connect prover verifier
      ((p.expand (LocalOp.expand lower)).run (Endpoint.handle bits) id x) peer allow =
    Endpoint.connect prover verifier
      (p.run (Endpoint.handle eval) id x) peer allow := by
  rw [same_endpoint]

def check : IO Unit := do
  let some net := endpoints | throw (.userError "projection")
  let a : F128 := ⟨0x42,0x12⟩
  let b : F128 := ⟨0x62,0x99⟩
  let c : F128 := ⟨0x14,0x33⟩
  let x := encode (a,b,c)
  let start := fun l => ((net l).expand (LocalOp.expand lower)).run
    (Endpoint.handle bits) id (Projection.localValues owner x l)
  let p := start prover
  let v := start verifier
  let (log, some (_, out)) := Endpoint.connect prover verifier p v
    | throw (.userError "delivery")
  let o := Layout.order (A := F128)
  let expected := List.ofFn (fun i => (prover, encode (a+b) (o.name i)))
  unless log == expected do throw (.userError "wrong bit or sender")
  let ans : F128 := decode (fun i => out ⟨i,rfl⟩)
  unless ans == (a+b)+c do throw (.userError "sum")
  let (cut, r) := Endpoint.connect prover verifier p v (!·)
  unless r.isNone && cut.length == 5 && cut == expected.takeWhile (fun e => !e.2) do
    throw (.userError "refusal")
  IO.println s!"named sum sent {log.length} bits, refusal stopped after {cut.length}"

#guard fieldAdd.operations.length == 512
#eval check

end Constructions.Flock.Addition
