module

public import constructions.FlockTyped.OpeningVerifier
public import constructions.FlockTyped.RingSwitch

/-! The opening prover. Each column contains two adjacent words and their
weights. The quadratic is reduced in increasing order and the two tables
are folded at the same challenge. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Lanes
open Verity.Circuit Arithmetic Linear
open Shape (axis prod batch)
open scoped Program

/-- Accumulate q(0) and its leading coefficient, in that order. -/
def coefficient : Circuit (Pair.sum Column) (Pair.sum Scalar) :=
  program ((a,b),(w,x),y,z) do
    let t ← mul (w,y)
    let u ← add (w,x)
    let v ← add (y,z)
    let top ← mul (u,v)
    let low ← add (a,t)
    let high ← add (b,top)
    return ((low,high),low)

def adjacent {E : Type} (f : Front E) (i : Nat) : Column.Pos → Wide E :=
  Sum.elim (pair (f.word (2*i)) (f.word (2*i+1)))
    (pair (f.weight (2*i)) (f.weight (2*i+1)))

def coefficients {E : Type} (m : Said E) := pair m.1 m.2

variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E]

def addTerm (f : Front E) (m : Said E) (i : Nat) : Said E :=
  (m.1 + f.word (2*i) * f.weight (2*i),
   m.2 + (f.word (2*i) + f.word (2*i+1)) * (f.weight (2*i) + f.weight (2*i+1)))

theorem coefficient_eq (f : Front E) (m : Said E) (i : Nat) :
    run coefficient (Sum.elim (coefficients m) (adjacent f i)) ∘ Sum.inl =
      coefficients (addTerm f m i) := by
  funext j
  cases j <;> simp only [Function.comp_apply,coefficient,run,Program.run_let,Program.run_ret,Program.feed]
    <;> simp -index [← run.eq_def,runMul,runAdd,adjacent,coefficients,addTerm,pair,scalar]

/-- The two folded entries at i. This same body is mapped over the whole
table by the projected prover. -/
def foldAt (p : Circuit (Scalar.sum Column) (Scalar.sum Pair))
    (r : Wide E) (f : Front E) (i : Nat) : Pair.Pos → Wide E :=
  run p (Sum.elim (scalar r) (adjacent f i)) ∘ Sum.inr

theorem foldAt_eq (r : Wide E) (f : Front E) (i : Nat) :
    foldAt foldColumn r f i = pair (halveLow r f.word i) (halveLow r f.weight i) := by
  funext j
  cases j <;> simp only [foldAt,Function.comp_apply,foldColumn,Linear.halve,run,
    Program.run_let,Program.run_ret,Program.feed] <;>
    simp -index [← run.eq_def,runMul,runAdd,adjacent,pair,scalar,halveLow]

def fold (p : Circuit (Scalar.sum Column) (Scalar.sum Pair)) (r : Wide E) (f : Front E) : Front E :=
  let row := foldAt p r f
  ⟨f.size / 2,fun i => row i (.inl 0),fun i => row i (.inr 0)⟩

theorem fold_eq : fold (E := E) foldColumn = Front.halve := by
  funext r f
  simp only [fold,foldAt_eq]
  rfl

/-- The prover receives one challenge for the entire table. No element
of either private table leaves its endpoint. -/
def receive (h : Nat) : Circuit (batch h Scalar Column) (batch h Scalar Pair) :=
  Program.annotate prover (Program.scan h foldColumn)

/-- Only the final two coefficients cross the wire. -/
def send (h : Nat) (p : Circuit (Pair.sum Column) (Pair.sum Scalar) := coefficient) : Circuit (batch h Pair Column) Pair :=
  Program.annotate prover (Program.seq (Program.scan h p)
    (.ret (.left _ (.id Pair))))

def inputs {S : Shape} (f : Front E) (x : S.Pos → Wide E) :
    (batch (f.size/2) S Column).Pos → Wide E :=
  Sum.elim x fun (i,j) => adjacent f i.val j

theorem receive_eq (r : Wide E) (f : Front E) (i : Fin (f.size/2)) (j : Pair.Pos) :
    run (receive (f.size/2)) (inputs (S := Scalar) f (scalar r)) (.inr (i,j)) =
      pair (halveLow r f.word i.val) (halveLow r f.weight i.val) j := by
  unfold receive run
  rw [Program.run_annotate]
  erw [Program.run_scan_fixed foldColumn keep]
  exact congrFun (foldAt_eq r f i.val) j

/-- Read the finite output directly. Outside its range, extend the
total Lean functions with the same single-column circuit. -/
def received (r : Wide E) (f : Front E)
    (y : (batch (f.size/2) Scalar Pair).Pos → Wide E) : Front E :=
  let entry := fun (i : Nat) (j : Pair.Pos) =>
    if hi : i < f.size/2 then y (.inr (⟨i,hi⟩,j)) else foldAt foldColumn r f i j
  ⟨f.size/2,fun i => entry i (.inl 0),fun i => entry i (.inr 0)⟩

theorem received_eq (r : Wide E) (f : Front E) :
    received r f (run (receive (f.size/2)) (inputs (S := Scalar) f (scalar r))) = f.halve r := by
  dsimp only [received,Front.halve]
  congr 1 <;> funext i <;> split <;> first | (erw [receive_eq]; rfl) | (rw [foldAt_eq]; rfl)

theorem send_eq (f : Front E) :
    run (send (f.size/2)) (inputs (S := Pair) f (coefficients (0,0))) = coefficients f.message := by
  have h := Program.run_scan_foldl (eval := @eval (Wide E) _ _ _) (test := fun _ => false)
    coefficient coefficients (adjacent f) (addTerm f) (coefficient_eq f) (List.range (f.size/2)) (0,0)
  simp only [List.get_eq_getElem,List.getElem_range] at h
  rw [List.length_range] at h
  unfold send run
  erw [Program.run_annotate, Program.run_seq, Program.run_ret, Program.inputs_left, Program.inputs_id]
  exact h

def reply (p : Circuit (Pair.sum Column) (Pair.sum Scalar)) (f : Front E) : Said E :=
  let y := run (send (f.size/2) p) (inputs (S := Pair) f (coefficients (0,0)))
  (y (.inl 0),y (.inr 0))

theorem reply_eq : reply (E := E) coefficient = Front.message := by
  funext f
  exact congrArg (fun g => (g (.inl 0),g (.inr 0))) (send_eq f)

/-- The typed opening owns the schedule,
the level split and the distribution of salts. -/
def prove {Digest : Type} [Inhabited Digest] [OfNat E 1] [Inv E]
    (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (low : E → Nat) (saltBits : Nat) (packing : Packing E) (S : Constraints)
    (w : Witness S) (b : Batched E E S) (c : OpeningCoins E)
    (sch : List Level) (state : Memo E × Committed Digest) :
    Openings Digest × OpeningResponse Digest E :=
  opening ω node leaf low saltBits packing.pack packing.bit S w b c sch state (fold foldColumn) (reply coefficient)

theorem prove_eq {Digest : Type} [Inhabited Digest] [OfNat E 1] [Inv E]
    (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (low : E → Nat) (saltBits : Nat) (packing : Packing E) (S : Constraints)
    (w : Witness S) (b : Batched E E S) (c : OpeningCoins E)
    (sch : List Level) (state : Memo E × Committed Digest) :
    prove ω node leaf low saltBits packing S w b c sch state =
      opening ω node leaf low saltBits packing.pack packing.bit S w b c sch state := by
  simp only [prove,fold_eq,reply_eq]

end Constructions.FlockTyped.Lanes
