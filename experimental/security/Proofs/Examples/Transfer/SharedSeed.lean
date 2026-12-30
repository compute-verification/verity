module

public import security.Proofs.Examples.Transfer.Chosen

/-! One fixed plaintext snapshot, one public seed bit and live one-bit
challenges. The circuit can depend on the snapshot. Its output wires
include the addresses as well as the XOR receipts. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.SharedSeed
open Reads

variable {n m d b w k : Nat} {B : Bits n} {E : Bits 1 × Bits m → Prop}
  {addr : Bits 1 × Bits m → Fin m → Fin n}
  {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}

/-- The seed, challenges and both literals are available for free. -/
def visible (x : Bits 1 × Bits m) := withConstants (fun y : Bits 1 × Bits m => Sum.elim y.1 y.2) x

def receipts (B : Bits n) (a : Bits 1 × Bits m → Fin m → Fin n) (x : Bits 1 × Bits m) : Bits m :=
  xorReceipts (fun i => B i ^^ x.1 0) (a x) x.2

/-- On successful runs each address is fixed before its challenge.
    Earlier challenges can affect every later address. -/
def Live (E : Bits 1 × Bits m → Prop) (a : Bits 1 × Bits m → Fin m → Fin n) :=
  ∀ x y, E x → E y → x.1 = y.1 → ∀ j, (∀ i, i < j → x.2 i = y.2 i) → a x j = a y j

def matching (B : Bits n) (σ : Bool) := (List.finRange n).filter (fun i => B i == σ)

/-- To earn k credits at this seed, at least this many reads
    have encoding one. Without a match this includes every repeat. -/
def cost (B : Bits n) (k m : Nat) (σ : Bool) :=
  let t := (matching B σ).length
  if t = 0 then m else k - t

section Lower
variable (live : Live E addr) (many : Majority E)
  (run : Complexity.Prepared eval E Prod.fst visible (receipts B addr) w b)

include live many in
private theorem flip (B : Bits n) (j : Fin m) :
    ∃ x y, E x ∧ E y ∧ x.1 = y.1 ∧ (∀ i, i ≠ j → x.2 i = y.2 i) ∧
      (∀ i, i < j → receipts B addr x i = receipts B addr y i) ∧
      receipts B addr x j ≠ receipts B addr y j := by
  let f (x : Bits 1 × Bits m) : Bits 1 × Bits m := (x.1,fun i => if i = j then !x.2 i else x.2 i)
  obtain ⟨x,hx,hy⟩ := overlap (uniform 1 m) many f (by
    intro x
    refine Prod.ext rfl (funext fun i => ?_)
    by_cases h : i = j <;> simp [f,h])
  have same (i) (h : i ≠ j) : x.2 i = (f x).2 i := by simp [f,h]
  have prior (i) (h : i ≤ j) : addr x i = addr (f x) i :=
    live x _ hx hy rfl i (fun l hl => same l (by omega))
  refine ⟨x,f x,hx,hy,rfl,same,fun i h => ?_,?_⟩
  · unfold receipts xorReceipts
    rw [prior i (by omega),same i (by omega)]
  · simp [receipts,xorReceipts,prior j (Nat.le_refl _),f]

include live many run in
/-- Count positions, even when different runs witness their nonzero
    encodings. A majority separates each receipt from earlier receipts
    and every input except its own challenge. -/
theorem positions {p : Fin m → Bool}
    (used : ∀ j, p j → ∃ x, E x ∧ B (addr x j) ≠ x.1 0) :
    ((List.finRange m).filter p).length ≤ w := by
  obtain ⟨save,fit⟩ := run
  apply fit.lower
  · apply ((List.pairwise_lt_finRange m).filter p).imp
    intro i j h
    obtain ⟨x,y,hx,hy,_,_,same,ne⟩ := flip live many B j
    by_cases eq : receipts B addr x i = receipts B addr x j
    · exact ⟨y,hy,fun bad => ne (eq.symm.trans ((same i h).trans bad))⟩
    exact ⟨x,hx,eq⟩
  rintro j hj ⟨i,eq⟩
  obtain ⟨x,y,hx,hy,key,same,_,ne⟩ := flip live many B j
  apply ne
  rw [← eq x hx,← eq y hy]
  rcases i with i | (v | (i | i))
  · exact congrArg (fun u => save u i) key
  · rfl
  · exact congrFun key i
  · by_cases h : i = j
    · subst i
      obtain ⟨z,hz,diff⟩ := used j (List.mem_filter.mp hj).2
      have he : z.2 j = receipts B addr z j := eq z hz
      simp only [receipts,xorReceipts] at he
      revert diff he
      cases z.2 j <;> cases B (addr z j) <;> cases z.1 0 <;> simp
    exact same i h

include many in
private theorem both (σ : Bool) : ∃ x, E x ∧ x.1 0 = σ := by
  obtain ⟨x,hx,hy⟩ := overlap (uniform 1 m) many
    (fun x => (fun i => !x.1 i,x.2)) (by intro x; simp)
  by_cases h : x.1 0 = σ
  · exact ⟨x,hx,h⟩
  exact ⟨_,hy,by simp; cases σ <;> simp_all⟩

include live many run in
theorem fixed (a : Fin m → Fin n) (same : ∀ x, E x → addr x = a) : m ≤ w := by
  have h := positions live many run (p := fun _ => true) (by
    intro j _
    obtain ⟨x,hx,key⟩ := both many (!(B (a j)))
    exact ⟨x,hx,by simp [same x hx,key]⟩)
  rw [List.filter_eq_self.mpr (fun _ _ => rfl),List.length_finRange] at h
  exact h

include live many run in
theorem necessary (credit : ∀ x, E x → k ≤ Chosen.distinct (addr x)) (σ : Bool) :
    cost B k m σ ≤ w := by
  obtain ⟨x,hx,key⟩ := both many σ
  let bad (j : Fin m) := B (addr x j) != σ
  let js := (List.finRange m).filter bad
  have work : js.length ≤ w :=
    positions live many run (fun j h => ⟨x,hx,by simpa [bad,key] using h⟩)
  have member (i) (h : B i = σ) : i ∈ matching B σ := by simp [matching,h]
  simp only [cost]
  split
  next none =>
    have all : js = List.finRange m := by
      apply List.filter_eq_self.mpr
      intro j _
      have h : B (addr x j) ≠ σ := fun e =>
        List.not_mem_nil (List.length_eq_zero_iff.mp none ▸ member _ e)
      simp [bad,h]
    simpa [all] using work
  next =>
    have limit : Chosen.distinct (addr x) ≤ (matching B σ ++ js.map (addr x)).length := by
      rw [Chosen.distinct,List.countP_eq_length_filter]
      apply List.Nodup.length_le_of_subset ((List.nodup_finRange _).filter _)
      intro i hi
      obtain ⟨j,rfl⟩ := List.mem_ofFn.mp (List.contains_iff_mem.mp (List.mem_filter.mp hi).2)
      by_cases matchAt : B (addr x j) = σ
      · exact List.mem_append_left _ (member _ matchAt)
      exact List.mem_append_right _ (List.mem_map_of_mem (a := j) (by simp [js,bad,matchAt]))
    rw [List.length_append,List.length_map] at limit
    have := credit x hx
    omega

end Lower

def ordered (B : Bits n) (σ : Bool) :=
  matching B σ ++ (List.finRange n).filter (fun i => !(B i == σ))

theorem ordered_perm (B : Bits n) (σ : Bool) :
    (ordered B σ).Perm (List.finRange n) := List.filter_append_perm _ _

/-- List the matching slots first, read the first k slots in reverse,
    then repeat the first slot. This aligns the costly reads at the
    beginning of both schedules. -/
def plan (B : Bits n) (k m : Nat) (pos : 0 < n) (slots : k ≤ n) (σ : Bool)
    (j : Fin m) : Fin n :=
  (ordered B σ)[k-1-j.val]'(by have := (ordered_perm B σ).length_eq; simp at this; omega)

theorem plan_spec (pos : 0 < n) (slots : k ≤ n) (reads : k ≤ m)
    (σ : Bool) (budget : cost B k m σ ≤ w) :
    let a := plan B k m pos slots σ
    k ≤ Chosen.distinct a ∧ ∀ j, w ≤ j.val → B (a j) = σ := by
  let good := matching B σ
  let all := ordered B σ
  have len : all.length = n := (ordered_perm B σ).length_eq.trans List.length_finRange
  constructor
  · have nd : (all.take k).Nodup :=
      ((ordered_perm B σ).nodup_iff.mpr (List.nodup_finRange n)).take
    rw [Chosen.distinct,List.countP_eq_length_filter]
    apply Nat.le_trans (Nat.le_of_eq (List.length_take_of_le (l := all) (by omega : k ≤ all.length)).symm)
    apply nd.length_le_of_subset
    intro i hi
    obtain ⟨t,ht,rfl⟩ := List.mem_take_iff_getElem.mp hi
    refine List.mem_filter.mpr ⟨List.mem_finRange _,List.contains_iff_mem.mpr
      (List.mem_ofFn.mpr ⟨⟨k-1-t,by omega⟩,?_⟩)⟩
    simp only [plan,all]
    congr 1
    omega
  · intro j hj
    change (if good.length = 0 then m else k - good.length) ≤ w at budget
    have early : k-1-j.val < (matching B σ).length := by
      change k-1-j.val < good.length
      split at budget <;> omega
    simp only [plan,ordered,List.getElem_append_left early]
    exact beq_iff_eq.mp (List.mem_filter.mp (show good[k-1-j.val] ∈ good from
      List.getElem_mem early)).2

private abbrev Pin (m : Nat) := Fin 1 ⊕ Bool ⊕ Fin 1 ⊕ Fin m

private def ports (m : Nat) : List (Pin m) :=
  [.inl 0,.inr (.inl false),.inr (.inl true),.inr (.inr (.inl 0))] ++
    (List.finRange m).map (fun i => .inr (.inr (.inr i)))

private theorem cover (i : Pin m) : i ∈ ports m := by
  rcases i with i | (v | (i | i))
  · simp [ports,show i = 0 by omega]
  · cases v <;> simp [ports]
  · simp [ports,show i = 0 by omega]
  · simp [ports]

private def save (u : Bits 1) : Bits 1 := fun _ => !u 0

/-- Each address bit and each encoding bit is a unary function of σ.
    The four possibilities are literals, σ itself and the saved bit. -/
private def pin (f : Bool → Bool) : Pin m :=
  match f false, f true with
  | false, false => .inr (.inl false)
  | true, true => .inr (.inl true)
  | false, true => .inr (.inr (.inl 0))
  | true, false => .inl 0

private theorem unary (x : Bits 1 × Bits m) (f : Bool → Bool) :
    Complexity.joint (save ∘ Prod.fst) visible x (pin f) = f (x.1 0) := by
  cases h : x.1 0 <;> cases h₀ : f false <;> cases h₁ : f true <;>
    simp [pin,h₀,h₁,Complexity.joint,save,visible,withConstants,h]

/-- With only one early public bit, any amount of saved information
    can be replaced by one XOR with true. This holds for arbitrary
    outputs on the same inputs and the same success set. -/
theorem withoutSaving {J : Type} {Y : Bits 1 × Bits m → J → Bool}
    (run : Complexity.Prepared Binary.eval E Prod.fst visible Y w b) :
    visible ⟶[Binary.eval,E,w+1] Y := by
  obtain ⟨z,fit⟩ := run
  have routed : Complexity.joint (save ∘ Prod.fst) visible ⟶[Binary.eval,E,w] Y := by
    apply Complexity.route Binary.eval E fit
      (Sum.elim (fun i => pin (fun σ => z (fun _ => σ) i)) Sum.inr)
    intro x _
    funext i
    cases i with
    | inr i => rfl
    | inl i =>
      have eq : (fun _ : Fin 1 => x.1 0) = x.1 :=
        funext fun j => congrArg x.1 (by omega)
      exact (unary x (fun σ => z (fun _ => σ) i)).trans (congrArg (fun u => z u i) eq)
  let pad (x : Bits 1 × Bits m) : Pin m → Bool := Sum.elim (fun _ => false) (visible x)
  have layer := Complexity.binaryLayer Binary.eval .add
    (fun _ : Fin 1 => .inr (.inr (.inl 0))) (fun _ => .inr (.inl true)) pad (ports m) cover
  rw [Nat.add_comm]
  apply Complexity.compose_direct Binary.eval E _ routed
  apply Complexity.route Binary.eval E (X := pad) _
    (Sum.elim (fun _ => .inl false) id) (fun x _ => funext fun i => by cases i <;> rfl)
  apply (layer.restrict (fun _ _ => trivial)).readout
    (Sum.elim Sum.inl (Sum.inr ∘ Sum.inr)) (Nat.le_refl _)
  intro x _
  funext i
  cases i with
  | inl i => simp [Binary.eval,pad,visible,withConstants,Complexity.joint,save]
  | inr i => rfl

/-- A single XOR at each listed position suffices if all other
    positions have encoding zero at both seeds. -/
private theorem circuit (name : Fin n → Bits d) (B : Bits n) (a : Bool → Fin m → Fin n)
    (js : List (Fin m)) (budget : js.length ≤ w)
    (free : ∀ σ j, j ∉ js → B (a σ j) = σ) :
    let policy := fun x : Bits 1 × Bits m => a (x.1 0)
    Complexity.Prepared Binary.eval (fun _ => True) Prod.fst visible
      (Chosen.outputs name policy (receipts B policy)) w 1 := by
  let s (j : Fin m) : Pin m := .inr (.inr (.inr j))
  let u (j : Fin m) : Pin m := pin (fun σ => B (a σ j) ^^ σ)
  have layer := Complexity.binaryLayer Binary.eval .add (s ∘ js.get) (u ∘ js.get)
    (Complexity.joint (save ∘ Prod.fst) (visible (m := m))) (ports m) cover
  let wire : (Fin m × Fin d) ⊕ Fin m → Fin js.length ⊕ Pin m :=
    Sum.elim (fun p => .inr (pin (fun σ => name (a σ p.1) p.2)))
      (fun j => if h : js.idxOf j < js.length then .inl ⟨js.idxOf j,h⟩ else .inr (s j))
  refine ⟨save,layer.readout wire budget ?_⟩
  intro x _
  funext i
  cases i with
  | inl p => exact unary x (fun σ => name (a σ p.1) p.2)
  | inr j =>
    by_cases h : js.idxOf j < js.length
    · simp [wire,h,Binary.eval,List.get_eq_getElem,List.getElem_idxOf h,u,unary]
      rfl
    · have eq := free (x.1 0) j (mt List.idxOf_lt_length_iff.mpr h)
      simp [wire,h,Chosen.outputs,Complexity.joint,receipts,xorReceipts,eq,s,visible,withConstants]

/-- Price a specified schedule at each seed. Count the union of the
    positions needing an XOR, since the same gate can serve either seed. -/
theorem scheduled (name : Fin n → Bits d) (B : Bits n) (a : Bool → Fin m → Fin n)
    (space : 1 ≤ b) (many : Majority E) (w : Nat) :
    let policy := fun x : Bits 1 × Bits m => a (x.1 0)
    Complexity.Prepared Binary.eval E Prod.fst visible
      (Chosen.outputs name policy (receipts B policy)) w b ↔
      ((List.finRange m).filter fun j => B (a false j) || !B (a true j)).length ≤ w := by
  let policy := fun x : Bits 1 × Bits m => a (x.1 0)
  let js := (List.finRange m).filter fun j => B (a false j) || !B (a true j)
  constructor
  · rintro ⟨z,fit⟩
    have run : Complexity.Prepared Binary.eval E Prod.fst visible (receipts B policy) w b :=
      ⟨z,fit.readout Sum.inr (Nat.le_refl _) (fun _ _ => rfl)⟩
    have live : Live E policy := fun x y _ _ same _ _ => by simp [policy,same]
    apply positions live many run
    intro j hj
    rcases Bool.or_eq_true_iff.mp hj with h | h
    · obtain ⟨x,hx,eq⟩ := both many false
      exact ⟨x,hx,by simp [policy,eq,h]⟩
    · obtain ⟨x,hx,eq⟩ := both many true
      exact ⟨x,hx,by simpa [policy,eq] using h⟩
  · intro budget
    have free : ∀ σ j, j ∉ js → B (a σ j) = σ := by
      intro σ j h
      simp [js] at h
      cases σ
      · exact h.1
      · exact h.2
    exact ((circuit name B a js budget free).relax (Nat.le_refl _) space).restrict
      (fun _ _ => trivial)

/-- One bit saved after the seed suffices. The entire address schedule
    depends only on the seed and every receipt uses only its own challenge. -/
theorem attainable (name : Fin n → Bits d) (pos : 0 < n) (slots : k ≤ n) (reads : k ≤ m)
    (budget : ∀ σ, cost B k m σ ≤ w) :
    let a := plan B k m pos slots
    let policy := fun x : Bits 1 × Bits m => a (x.1 0)
    (∀ σ, k ≤ Chosen.distinct (a σ)) ∧
    Complexity.Prepared Binary.eval (fun _ => True) Prod.fst visible
      (Chosen.outputs name policy (receipts B policy)) w 1 := by
  have spec (σ) := plan_spec pos slots reads σ (budget σ)
  refine ⟨fun σ => (spec σ).1,circuit name B _ ((List.finRange m).take w) (by simp; omega) ?_⟩
  intro σ j h
  apply (spec σ).2
  exact Nat.le_of_not_gt fun lt => h (List.mem_take_iff_getElem.mpr
    ⟨j.val,by simp; omega,by simp⟩)

/-- For a given fixed snapshot, a majority of joint successes costs
    exactly as many gates as answering every input. The circuit includes
    all address bits. A single saved bit suffices for the upper bound. -/
theorem frontier (name : Fin n → Bits d) (pos : 0 < n) (slots : k ≤ n) (reads : k ≤ m)
    (space : 1 ≤ b) (B : Bits n) (w : Nat) :
    (∃ (E : Bits 1 × Bits m → Prop) (addr : Bits 1 × Bits m → Fin m → Fin n),
      Majority E ∧ Live E addr ∧
      (∀ x, E x → k ≤ Chosen.distinct (addr x)) ∧
      Complexity.Prepared Binary.eval E Prod.fst visible
        (Chosen.outputs name addr (receipts B addr)) w b) ↔
    ∀ σ, cost B k m σ ≤ w := by
  constructor
  · rintro ⟨E,addr,many,live,credit,save,fit⟩
    exact necessary live many (eval := @Binary.eval) (b := b)
      ⟨save,fit.readout Sum.inr (Nat.le_refl _) (fun _ _ => rfl)⟩ credit
  · intro budget
    let a := plan B k m pos slots
    obtain ⟨credit,run⟩ := attainable name pos slots reads budget
    refine ⟨fun _ => True,fun x => a (x.1 0),full 1 m,?_,fun x _ => credit _,
      run.relax (Nat.le_refl w) space⟩
    intro x y _ _ same j _
    simp only [same]

end Verity.Transfer.SharedSeed
