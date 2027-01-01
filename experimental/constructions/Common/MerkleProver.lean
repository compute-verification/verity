module
public import constructions.Common.MerkleCorrect
public import constructions.Common.Oracle
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity.Circuit
open Shape (axis)

variable {Op : Nat → Type} [GateCodec Op] {D R : Shape} {V : Type}
  (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)
  (flag : Bool → V) (ok : ∀ b, test (flag b) = b)
  (leaf : Program Op R D) (hash : Program Op (D.sum D) D)

variable {A : Type} [Inhabited A] (encode : A → D.Pos → V) (node : A → A → A)
  (parent : ∀ x y, combine hash eval test (encode x) (encode y) = encode (node x y))

include parent in
private theorem pairUp_eq (b : List A) (f : Nat → D.Pos → V)
    (same : ∀ i, i < b.length → f i = encode (b.getD i default))
    (i : Nat) (hi : i < (above node b).length) :
    pairUp eval test hash f i = encode ((above node b).getD i default) := by
  have h : i < b.length / 2 := by simpa [above] using hi
  rw [pairUp,same _ (by omega),same _ (by omega),parent,above_get node b i h]

include parent in
theorem rootAt_eq (c k : Nat) (b : List A) (len : b.length = 2^(c+k))
    (f : Nat → D.Pos → V) (same : ∀ i, i < b.length → f i = encode (b.getD i default))
    (j : Nat) (hj : j < 2^c) :
    rootAt eval test hash k f j = encode (((layersUp node k b).getLastD []).getD j default) := by
  induction k generalizing b f with
  | zero => exact same j (by rw [len]; exact hj)
  | succ k ih =>
    rw [rootAt,last_succ]
    exact ih _ (step_length node len) _ (pairUp_eq eval test hash encode node parent b f same)

include parent in
theorem branchAt_eq (c k : Nat) (b : List A) (len : b.length = 2^(c+k))
    (f : Nat → D.Pos → V) (same : ∀ i, i < b.length → f i = encode (b.getD i default))
    (i : Nat) (hi : i < 2^(c+k)) :
    List.ofFn (branchAt eval test hash k f i) = (siblings (layersUp node k b) k i).map encode := by
  induction k generalizing b f i with
  | zero => simp [siblings]
  | succ k ih =>
    have lt : i/2 < 2^(c+k) := by rw [← Nat.add_assoc,Nat.pow_succ] at hi; omega
    simp only [List.ofFn_succ,branchAt,Fin.cases_zero,Fin.cases_succ,layersUp,siblings_cons,
      List.map_cons]
    rw [ih _ (step_length node len) _ (pairUp_eq eval test hash encode node parent b f same) _ lt]
    have idx : 2*(i/2) + (!(decide (i%2 ≠ 0))).toNat =
        if i%2 = 0 then i+1 else i-1 := by
      by_cases h : i%2 = 0 <;> simp [h] <;> omega
    rw [idx,same]
    rw [← Nat.add_assoc,Nat.pow_succ] at hi len
    split <;> omega

/-- Run the two programs with a private state shared across all addresses. -/
def send {B : Type} (unpack : (D.Pos → V) → B) (c k : Nat) (r : Nat → R.Pos → V) :
    List B × (Nat → (R.Pos → V) × List B) :=
  let inputs := layer (count (count 1 c) k) r
  let state := (prepare leaf hash c k).run eval test inputs
  (List.ofFn (n := count 1 c) fun j => unpack fun u => state (.inr (j,u)),fun i =>
    let answer := (answerProgram (Op := Op) R D c k).run eval test
      (Sum.elim inputs (Sum.elim (state ∘ Sum.inl) (address flag (c+k) i)))
    (answer ∘ Sum.inl,List.ofFn (n := k) fun j => unpack fun u => answer (.inr (j,u))))

include ok parent in
/-- The circuit sends the same cap and answers as the list implementation.
The prepared state is fixed outside the quantifier on addresses. -/
theorem send_eq {X S : Type} [Inhabited X] [Inhabited S]
    (digest : X → S → A) (pack : X → S → R.Pos → V)
    (unpack : (D.Pos → V) → A) (inv : ∀ x, unpack (encode x) = x)
    (c k : Nat) (rows : List X) (salts : List S) (size : rows.length = 2^(c+k))
    (correct : ∀ i, i < rows.length →
      leaf.run eval test (pack (rows.getD i default) (salts.getD i default)) =
        encode (digest (rows.getD i default) (salts.getD i default))) :
    let t := publish node digest k rows salts
    let p := send eval test flag leaf hash unpack c k fun i =>
      pack (rows.getD i default) (salts.getD i default)
    p.1 = t.cap ∧ ∀ i, i < rows.length →
      let (x,s,path) := t.answer k i
      p.2 i = (pack x s,path) := by
  let b := (List.range rows.length).map fun i => digest (rows.getD i default) (salts.getD i default)
  let r := fun i => pack (rows.getD i default) (salts.getD i default)
  let f := fun i => leaf.run eval test (r i)
  have len : b.length = 2^(c+k) := by simp [b,size]
  have same : ∀ i, i < b.length → f i = encode (b.getD i default) := by
    intro i hi
    have h : i < rows.length := by simpa [b] using hi
    simpa [b,List.getD_eq_getElem?_getD,h,f,r] using correct i h
  dsimp only [send]
  rw [prepare_eq]
  constructor
  · apply List.ext_getElem
    · change (List.ofFn _).length = ((layersUp node k b).getLastD []).length
      rw [List.length_ofFn,cap_length node (by omega : k ≤ c+k) len,count_eq,Nat.one_mul,Nat.add_sub_cancel]
    · intro j hj hj'
      rw [List.getElem_ofFn]
      have h : j < 2^c := by simpa [count_eq] using hj
      change unpack (fun u => (build eval test hash c k f ∘ Sum.inr) (⟨j,_⟩,u)) = _
      rw [build_cap]
      change unpack (rootAt eval test hash k f j) = _
      rw [rootAt_eq eval test hash encode node parent c k b len f same j h,inv]
      change j < ((layersUp node k b).getLastD []).length at hj'
      rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hj']; rfl
  · intro i hi
    have h : i < 2^(c+k) := size ▸ hi
    dsimp only [Tree.answer]
    rw [answerProgram_eq eval test flag ok hash c k i h r f]
    apply congrArg (Prod.mk _)
    have eq := congrArg (List.map unpack) (branchAt_eq eval test hash encode node parent c k b len f same i h)
    simpa [List.map_ofFn,Function.comp_def,inv] using! eq

end Constructions.Common.Merkle
