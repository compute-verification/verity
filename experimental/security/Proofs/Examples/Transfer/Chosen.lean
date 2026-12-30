module

public import security.Proofs.Examples.Transfer.Reads
public import security.Proofs.Examples.Boolean

/-! Joint cost of choosing addresses and answering one-bit reads.
The encoded store and the challenges range independently over all bit strings.
One circuit receives an arbitrary summary of the store and all challenges.
We need no assumption about when the addresses become fixed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Chosen
open Reads

variable {n m d b k w : Nat} {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
  {E : Draw n m → Prop} {addr : Draw n m → Fin m → Fin n}
  {code : Fin n → Bits d}

/-- Both constants are available, including any fixed public key bit. -/
def visible (x : Draw n m) := withConstants Prod.snd x

def receipt (a : Draw n m → Fin m → Fin n) (x : Draw n m) : Bits m :=
  fun j => x.2 j ^^ x.1 (a x j)

def outputs (name : Fin n → Bits d) (a : Draw n m → Fin m → Fin n)
    (digest : Draw n m → Bits m) :=
  Complexity.joint (fun x (p : Fin m × Fin d) => name (a x p.1) p.2) digest

def answers (name : Fin n → Bits d) (a : Draw n m → Fin m → Fin n) :=
  outputs name a (receipt a)

def touched (a : Fin m → Fin n) (i : Fin n) : Bool := (List.ofFn a).contains i

def distinct (a : Fin m → Fin n) : Nat := (List.finRange n).countP (touched a)

/-- Once the outputs identify the addresses, the unrequested bits
    can be listed in order without spending any bits on their positions. -/
theorem count (inj : Function.Injective code)
    (credit : ∀ x, E x → k ≤ distinct (addr x))
    (run : Complexity.Prepared eval E Prod.fst visible (answers code addr) w b) :
    hits (draws n m) E ≤ 2^(b+m+(n-k)) := by
  obtain ⟨save,C,_,feed,read,ok⟩ := run
  let rest (a : Fin m → Fin n) := (List.finRange n).filter (fun i => !touched a i)
  let extra (x : Draw n m) : Bits (n-k) :=
    fun j => if h : j.val < (rest (addr x)).length then x.1 (rest (addr x))[j.val] else false
  rw [Nat.pow_add,Nat.pow_add]
  apply (((Accounting.bits E (save ∘ Prod.fst)).pair
    (Accounting.bits E Prod.snd)).pair (Accounting.bits E extra)).count _ (uniform n m).unique
  intro x y hx hy same
  obtain ⟨both,tail⟩ := Prod.mk.inj same
  obtain ⟨saved,hs⟩ := Prod.mk.inj both
  have out : answers code addr x = answers code addr y := by
    rw [← ok x hx,← ok y hy]
    simp only [Complexity.joint,visible,withConstants,saved,hs]
  have names : addr x = addr y := funext fun j => inj (funext fun i =>
    congrFun out (.inl (j,i)))
  refine Prod.ext (funext fun i => ?_) hs
  cases hit : touched (addr x) i with
  | true =>
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp (List.contains_iff_mem.mp hit)
    simpa [answers,outputs,Complexity.joint,receipt,hs,← names] using congrFun out (.inr j)
  | false =>
    have len : (rest (addr x)).length ≤ n-k := by
      have h := List.length_eq_countP_add_countP (touched (addr x)) (l := List.finRange n)
      have bound := credit x hx
      simp at h
      simp only [rest,← List.countP_eq_length_filter]
      unfold distinct at bound
      omega
    obtain ⟨j,hj⟩ := List.get_of_mem (show i ∈ rest (addr x) by simp [rest,hit])
    have h := congrFun tail (j.castLE len)
    simpa [extra,← names,j.isLt,← List.get_eq_getElem,hj] using h

/-- Correctly returning the names and receipts of at least k distinct
    slots on more than half the draws needs at least k saved bits. -/
theorem saved (inj : Function.Injective code)
    (credit : ∀ x, E x → k ≤ distinct (addr x))
    (run : Complexity.Prepared eval E Prod.fst visible (answers code addr) w b)
    (many : (draws n m).length < 2 * hits (draws n m) E) : k ≤ b := by
  have bound := count inj credit run
  rw [population,← Nat.pow_add] at many
  have le : 2^(n+m) < 2^(b+m+(n-k)+1) := by rw [Nat.pow_succ]; omega
  have cap := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp le
  have existsGood : ∃ x, E x := by
    classical
    apply Classical.byContradiction
    intro no
    have zero : hits (draws n m) E = 0 := List.countP_eq_zero.mpr
      (fun x _ yes => no ⟨x,of_decide_eq_true yes⟩)
    rw [zero,Nat.mul_zero] at many
    exact Nat.not_lt_zero _ many
  obtain ⟨x,hx⟩ := existsGood
  have limit : distinct (addr x) ≤ n := by simpa [distinct] using
    (List.countP_le_length (p := touched (addr x)) (l := List.finRange n))
  have := credit x hx
  omega

/-- Fewer than 2^m errors force a majority on the subfamily where
    every slot holds the same bit. Address selection is immaterial there. -/
private theorem constant_majority (pos : 0 < n)
    (high : (draws n m).length < hits (draws n m) E + 2^m) :
    (draws 1 m).length < 2 * hits (draws 1 m)
      (fun x => E (fun _ => x.1 0,x.2)) := by
  classical
  let copy (x : Draw 1 m) : Draw n m := (fun _ => x.1 0,x.2)
  have inj : Function.Injective copy := by
    intro x y eq
    obtain ⟨same,hs⟩ := Prod.mk.inj eq
    refine Prod.ext (funext fun i => ?_) hs
    rw [show i = 0 by omega]
    exact congrFun same ⟨0,pos⟩
  let bad (x : Draw n m) := !decide (E x)
  have sub : (draws 1 m).map copy ⊆ draws n m := fun x _ => (uniform n m).full x
  have nd : ((draws 1 m).map copy).Nodup :=
    (uniform 1 m).unique.map copy (fun _ _ ne h => ne (inj h))
  have le := List.Nodup.length_le_of_subset (nd.filter bad)
    (l₂ := (draws n m).filter bad) (fun _ h =>
      List.mem_filter.mpr ⟨sub (List.mem_filter.mp h).1,(List.mem_filter.mp h).2⟩)
  rw [← List.countP_eq_length_filter,← List.countP_eq_length_filter,List.countP_map] at le
  have whole := List.length_eq_countP_add_countP (fun x => decide (E x)) (l := draws n m)
  have part := List.length_eq_countP_add_countP (fun x => decide (E (copy x))) (l := draws 1 m)
  change (draws 1 m).length < 2 * hits (draws 1 m) (E ∘ copy)
  rw [hits.count _ (fun x => decide (E x)) (fun _ => by simp)] at high
  rw [hits.count _ (fun x => decide (E (copy x))) (fun _ => by simp)]
  simp only [decide_not,Bool.decide_eq_true,Function.comp_def,bad] at whole part le
  rw [population,Nat.pow_one] at part ⊢
  omega

/-- Fixing the same addresses across the success set recovers the
    original majority threshold, with public literals available. -/
theorem fixed (a : Fin m → Fin n) (same : ∀ x, E x → addr x = a)
    (run : Complexity.Prepared eval E Prod.fst visible (receipt addr) w b)
    (many : (draws n m).length < 2 * hits (draws n m) E) : m ≤ w := by
  obtain ⟨save,fit⟩ := run
  let hold (u : Bits n) : Bits (b+2) := Fin.cases false (Fin.cases true (save u))
  let wire : Fin b ⊕ Bool ⊕ Fin m → Port (b+2) m :=
    Sum.elim (fun i => .inl i.succ.succ)
      (Sum.elim (fun v => .inl (if v then (0 : Fin (b+1)).succ else 0)) (Sum.inr ∘ Sum.inl))
  have row : inputs m hold ⟶[eval,E,w] response (fun _ => false) a := by
    apply Complexity.route eval _ (fit.readout id (Nat.le_refl w)
      (Z := response (fun _ => false) a) (fun x hx => by
        funext j; simp [same x hx,receipt,response])) wire
    intro x _
    funext i
    rcases i with i | (v | j)
    · rfl
    · cases v <;> rfl
    · rfl
  obtain ⟨diff,new⟩ := fresh (fun _ => false) a hold many
  simpa using row.lower _ diff new

/-- Under any address policy, success strictly above 1 - 2^(-n)
    forces m gates even with unlimited preprocessing. -/
theorem work (pos : 0 < n)
    (run : Complexity.Prepared eval E Prod.fst visible (receipt addr) w b)
    (high : (draws n m).length < hits (draws n m) E + 2^m) : m ≤ w := by
  let copy (x : Draw 1 m) : Draw n m := (fun _ => x.1 0,x.2)
  have many := constant_majority pos high
  have slice := run.pullback (early := Prod.fst) (F := E ∘ copy)
    copy (fun u _ => u 0) (fun _ h => h) (fun _ _ => rfl)
  exact fixed (addr := fun _ _ => 0) (fun _ => 0) (fun _ _ => rfl) slice many

/-- Choose the first zero slot if possible, otherwise the fallback.
    The same index goes out before each challenge. -/
def pick (fallback : Fin n) (store : Bits n) :=
  ((List.finRange n).find? fun i => !store i).getD fallback

theorem pick_iff (fallback : Fin n) (store : Bits n) :
    store (pick fallback store) = true ↔ store = fun _ => true := by
  constructor
  · intro one
    unfold pick at one
    cases h : (List.finRange n).find? (fun i => !store i) with
    | none =>
      funext i
      simpa using List.find?_eq_none.mp h i (List.mem_finRange i)
    | some i =>
      have hit := List.find?_some h
      simp [h] at one
      simp [one] at hit
  · rintro rfl; rfl

def zeroAvailable (x : Draw n m) := x.1 ≠ fun _ => true

theorem threshold (n m : Nat) :
    hits (draws n m) zeroAvailable + 2^m = (draws n m).length := by
  classical
  have same : hits (draws n m) (fun x => x.1 = fun _ => true) = 2^m := by
    unfold draws
    rw [swap,count_rows]
    have row : hits (Learning.vectors n) (fun a => a = fun _ => true) = 1 := by
      rw [hits.count _ (event := fun a => a = fun _ => true) (fun a => a == fun _ => true)
        (fun _ => beq_iff_eq.symm),← List.count_eq_countP,
        (Learning.distinct n).count,ite_eq_left (Learning.complete _)]
    change ((Learning.vectors m).map (fun _ => hits (Learning.vectors n)
      (fun a => a = fun _ => true))).sum = _
    simp [row,List.map_const',List.sum_replicate_nat,Learning.size]
  rw [← same]
  let test (x : Draw n m) := decide (x.1 = fun _ => true)
  rw [hits.count _ (event := zeroAvailable) (fun x => !test x) (fun _ => by simp [test,zeroAvailable]),
      hits.count _ test (fun _ => by simp [test]), Nat.add_comm]
  simpa using (List.length_eq_countP_add_countP test (l := draws n m)).symm

/-- At the threshold, save just the address and wire it and the
    challenges directly to the outputs. This also works for repeated reads. -/
theorem zeroGates (fallback : Fin n) (name : Fin n → Bits d) (m : Nat) :
    Complexity.Prepared Binary.eval (zeroAvailable (n := n) (m := m)) Prod.fst visible
      (answers name (fun x _ => pick fallback x.1)) 0 d := by
  let save (u : Bits n) := name (pick fallback u)
  have layer := Complexity.binaryLayer Binary.eval .add (n := 0) Fin.elim0 Fin.elim0
    (inputs m save) (inputPorts _ _) inputCover
  let pin : (Fin m × Fin d) ⊕ Fin m → Fin 0 ⊕ Port d m :=
    Sum.elim (fun p => .inr (.inl p.2)) (fun j => .inr (.inr (.inl j)))
  refine ⟨save,?_⟩
  let wire : Port d m → Fin d ⊕ Bool ⊕ Fin m :=
    Sum.elim Sum.inl (Sum.elim (Sum.inr ∘ Sum.inr) (fun _ => .inr (.inl false)))
  refine Complexity.route Binary.eval _ (X := inputs m save) ?_ wire ?_
  · exact (layer.restrict (F := zeroAvailable) (fun _ _ => trivial)).readout pin
      (Nat.le_refl _) (fun x hx => by
        funext i
        cases i with
        | inl p => rfl
        | inr j =>
          have zero := Bool.eq_false_iff.mpr (fun h => hx ((pick_iff fallback x.1).mp h))
          simp [pin,inputs,answers,outputs,Complexity.joint,receipt,zero])
  · intro x _
    funext i
    rcases i with i | (i | i) <;> rfl

end Verity.Transfer.Chosen
