module

public import security.Proofs.Examples.Transfer.Reads
public import security.Proofs.Examples.Boolean
public import security.Proofs.Complexity.Cone

/-! One-bit XOR encodings with public seeds, arbitrary preprocessing and repeated reads. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Stacking

/-- The first r blocks are independent. Every later plaintext is the
    encoding of a specified earlier block. A parent can be reused. -/
structure Layout (n r : Nat) where
  bound : r ≤ n
  parent : Fin n → Fin n
  earlier : ∀ i, r ≤ i.val → (parent i).val < i.val

abbrev Data (n r : Nat) := Bits r × Bits n
abbrev Draw (n r m : Nat) := Data n r × Bits m

variable {n r m b w : Nat} (p : Layout n r) (addr : Fin m → Fin n)

def encode (d : Data n r) (i : Fin n) : Bool :=
  (if h : i.val < r then d.1 ⟨i.val,h⟩ else encode d (p.parent i)) ^^ d.2 i
termination_by i.val
decreasing_by exact p.earlier i (by omega)

def visible (x : Draw n r m) := Sum.elim x.1.2 x.2

def receipts (x : Draw n r m) : Bits m :=
  xorReceipts (encode p x.1) addr x.2

def feasible (w b : Nat) :=
  Complexity.Prepared Binary.eval (fun _ => True) Prod.fst visible (receipts p addr) w b

/-- The string can depend on the independent blocks and seeds.
    A single function of that string, the seeds and the challenges suffices. -/
theorem strings (w b : Nat) :
    feasible p addr w b ↔
      ∃ f' : (Fin b ⊕ Fin n ⊕ Fin m → Bool) → Bits m,
        fits Binary.eval (fun _ => True) id f' w ∧
        ∀ B σ, ∃ z : Bits b, ∀ s,
          f' (Sum.elim z (Sum.elim σ s)) = receipts p addr ((B,σ),s) := by
  unfold feasible
  rw [Complexity.Prepared.iff_function]
  constructor
  · rintro ⟨f',cost,all⟩
    refine ⟨f',cost,fun B σ => ?_⟩
    obtain ⟨z,ok⟩ := all (B,σ)
    exact ⟨z,fun s => ok ((B,σ),s) trivial rfl⟩
  · rintro ⟨f',cost,all⟩
    refine ⟨f',cost,?_⟩
    rintro ⟨B,σ⟩
    obtain ⟨z,ok⟩ := all B σ
    refine ⟨z,?_⟩
    rintro ⟨d,s⟩ _ (rfl : d = (B,σ))
    exact ok s

def draws (n r m : Nat) := pairs (Reads.draws r n) (Learning.vectors m)

private theorem uniform : Uniform (draws n r m) :=
  ⟨pairs_unique (pairs_unique (Learning.distinct r) (Learning.distinct n)) (Learning.distinct m),
    fun _ => pairs_mem.mpr ⟨pairs_mem.mpr ⟨Learning.complete _,Learning.complete _⟩,
      Learning.complete _⟩⟩

private theorem population : (draws n r m).length = 2^(r+n+m) := by
  simp [draws,Reads.population,Learning.size,Nat.pow_add]

private theorem full : (draws n r m).length < 2 * hits (draws n r m) (fun _ => True) := by
  unfold hits
  rw [List.countP_eq_length.mpr (fun _ _ => by simp),population]
  have := Nat.two_pow_pos (r+n+m)
  omega

/-- Flipping all independent blocks flips every encoding, even at a
    descendant several steps away. -/
private theorem flip (d : Data n r) (i : Fin n) :
    encode p (fun j => !d.1 j,d.2) i = !encode p d i := by
  induction i using (measure (fun j : Fin n => j.val)).wf.induction with
  | h i ih =>
    conv => lhs; rw [encode]
    conv => rhs; arg 1; rw [encode]
    split
    · simp
    · simp [ih (p.parent i) (p.earlier i (by omega))]

section Lower
variable {p addr} {E : Draw n r m → Prop} (cover : ∀ i, ∃ j, addr j = i)
  (many : (draws n r m).length < 2 * hits (draws n r m) E)

include many in
private theorem countBits {a : Nat} (bound : hits (draws n r m) E ≤ 2^a) : r+n+m ≤ a := by
  rw [population] at many
  apply Classical.byContradiction
  intro h
  have le := Nat.pow_le_pow_right (by decide : 0 < 2) (show a+1 ≤ r+n+m by omega)
  rw [Nat.pow_succ] at le
  omega

include cover in
private theorem recover {x y : Draw n r m} (hs : x.2 = y.2)
    (ok : receipts p addr x = receipts p addr y) : encode p x.1 = encode p y.1 := by
  funext i
  obtain ⟨j,rfl⟩ := cover i
  simpa [receipts,xorReceipts,hs] using congrFun ok j

include cover many in
/-- Seeds, challenges and the saved string identify all successful draws. -/
private theorem roots (z : Data n r → Bits b)
    (run : Complexity.joint (z ∘ Prod.fst) visible ⟶[Binary.eval,E,w] receipts p addr) :
    r ≤ b := by
  obtain ⟨C,_,feed,read,ok⟩ := run
  have bound := ((Accounting.bits E (z ∘ Prod.fst)).pair
    ((Accounting.bits E (fun x => x.1.2)).pair (Accounting.bits E Prod.snd))).count
      _ uniform.unique (by
      intro x y hx hy same
      obtain ⟨hz,rest⟩ := Prod.mk.inj same
      obtain ⟨hσ,hs⟩ := Prod.mk.inj rest
      have pub : visible x = visible y := by simp only [visible,hσ,hs]
      have eq : receipts p addr x = receipts p addr y := by
        rw [← ok x hx,← ok y hy]
        simp only [Complexity.joint,hz,pub]
      refine Prod.ext (Prod.ext (funext fun i => ?_) hσ) hs
      have bit := congrFun (recover cover hs eq) (i.castLE p.bound)
      conv at bit => lhs; rw [encode]
      conv at bit => rhs; rw [encode]
      simpa [i.isLt,hσ] using bit)
  rw [← Nat.pow_add,← Nat.pow_add] at bound
  have := countBits many bound
  omega

include many in
/-- A fixed list of public wires sufficient alongside the string has
    to include every challenge. A missing bit gives a successful pair
    differing only in that bit, with different receipts. -/
private theorem challenges {z : Data n r → Bits b} {ports : List (Fin n ⊕ Fin m)}
    (agree : ∀ x y : Draw n r m, E x → E y → z x.1 = z y.1 →
      (∀ i ∈ ports, visible x i = visible y i) → receipts p addr x = receipts p addr y)
    (j : Fin m) : Sum.inr j ∈ ports := by
  apply Classical.byContradiction
  intro missing
  let toggle (x : Draw n r m) := (x.1,fun i => if i = j then !x.2 i else x.2 i)
  obtain ⟨x,h,k⟩ := Reads.overlap uniform many toggle (by
    intro x
    refine Prod.ext rfl (funext fun i => ?_)
    by_cases h : i = j <;> simp [toggle,h])
  have eq := agree _ _ h k rfl (by
    rintro (i|i) hi
    · rfl
    · have ne : i ≠ j := by rintro rfl; contradiction
      simp [visible,toggle,ne])
  simpa [receipts,xorReceipts,toggle] using congrFun eq j

include cover many in
/-- If the roots and saved string together take at most 2^(r+k)
    values, adding the public wires must distinguish every successful draw. -/
private theorem work {k : Nat} (z : Data n r → Bits b)
    (run : Complexity.joint (z ∘ Prod.fst) visible ⟶[Binary.eval,E,w] receipts p addr)
    (cap : Accounting.possibilities E (fun x => (x.1.1,z x.1)) (2^(r+k))) :
    r ≤ b ∧ m ≤ w ∧ n + m ≤ k + w := by
  have varies (i : Fin m) : ∃ x y, E x ∧ E y ∧ visible x = visible y ∧
      receipts p addr x i ≠ receipts p addr y i := by
    obtain ⟨x,h,k⟩ := Reads.overlap uniform many
      (fun x => ((fun j => !x.1.1 j,x.1.2),x.2)) (by intro x; simp)
    exact ⟨_,_,h,k,rfl,by simp [receipts,xorReceipts,flip]⟩
  obtain ⟨ports,len,agree⟩ := Complexity.publicInputs
    (fun {_} op => by cases op <;> rfl) run varies
  have all := challenges (z := z) many agree
  have sub : (List.finRange m).map (Sum.inr (α := Fin n)) ⊆ ports := by
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    exact all j
  have size := List.Nodup.length_le_of_subset
    ((List.nodup_finRange m).map _ (fun _ _ ne h => ne (Sum.inr.inj h))) sub
  simp only [List.length_map,List.length_finRange] at size
  refine ⟨roots cover many z run,Nat.le_trans size len,?_⟩
  let view (x : Draw n r m) := visible x ∘ ports.get
  have bound := (cap.pair (Accounting.bits E view)).count _ uniform.unique (by
    intro x y hx hy h
    obtain ⟨saved,wires⟩ := Prod.mk.inj h
    obtain ⟨hb,hz⟩ := Prod.mk.inj saved
    have same (i) (hi : i ∈ ports) : visible x i = visible y i := by
      obtain ⟨j,rfl⟩ := List.mem_iff_get.mp hi
      exact congrFun wires j
    have hs : x.2 = y.2 := funext fun j => same _ (all j)
    have eq := recover cover hs (agree x y hx hy hz same)
    refine Prod.ext (Prod.ext hb (funext fun i => ?_)) hs
    have bit := congrFun eq i
    conv at bit => lhs; rw [encode]
    conv at bit => rhs; rw [encode]
    simpa only [hb,eq,Bool.xor_right_inj] using bit)
  rw [← Nat.pow_add] at bound
  have := countBits many bound
  omega

include cover many in
/-- More than half the uniform draws correct as whole vectors already
    requires the same budgets as perfect correctness. -/
theorem necessary (run : Complexity.Prepared Binary.eval E Prod.fst visible
    (receipts p addr) w b) : r ≤ b ∧ m ≤ w ∧ n + m ≤ b + w := by
  obtain ⟨z,ok⟩ := run
  apply work cover many z ok
  rw [Nat.pow_add]
  exact (Accounting.bits E _).pair (Accounting.bits E _)

include cover many in
theorem necessaryBeforeSeeds (run : Complexity.Prepared Binary.eval E (fun x => x.1.1)
    visible (receipts p addr) w b) : r ≤ b ∧ n + m ≤ w := by
  obtain ⟨z,ok⟩ := run
  have bound := work (k := 0) cover many (z ∘ Prod.fst) ok (by
    exact (Accounting.bits E (fun x => x.1.1)).map (fun B => (B,z B)) (fun _ _ => rfl))
  exact ⟨bound.1,by simpa using bound.2.2⟩

end Lower

private def stage {k : Nat} (h : k ≤ n) (x : Draw n r m) :=
  Sum.elim (fun i : Fin k => encode p x.1 (i.castLE h)) (visible x)

/-- Reconstruct the next encoding from its parent and public seed.
    Keep every wire, including the challenges, available for later gates. -/
private theorem extend {k : Nat} (lo : r ≤ k) (hi : k < n) :
    stage (m := m) p (Nat.le_of_lt hi) ⟶[Binary.eval,fun _ => True,1] stage p hi := by
  let i : Fin n := ⟨k,hi⟩
  let j : Fin k := ⟨(p.parent i).val,p.earlier i lo⟩
  let pick : Fin (k+1) ⊕ Fin n ⊕ Fin m → Fin 1 ⊕ Fin k ⊕ Fin n ⊕ Fin m :=
    Sum.elim (fun t => if h : t.val < k then .inr (.inl ⟨t.val,h⟩) else .inl 0)
      (Sum.inr ∘ Sum.inr)
  have layer := Complexity.binaryLayer Binary.eval .add
    (fun _ : Fin 1 => Sum.inl j) (fun _ => Sum.inr (Sum.inl i))
    (stage p (Nat.le_of_lt hi)) (Reads.inputPorts k n m) Reads.inputCover
  apply layer.readout pick (Nat.le_refl 1)
  intro x _
  funext t
  cases t with
  | inr => rfl
  | inl t =>
    by_cases h : t.val < k
    · simp [pick,h,stage]
      rfl
    · have last : t.castLE hi = i := Fin.ext (by simp [i]; omega)
      simp only [Function.comp_apply,pick,Sum.elim_inl,dite_eq_right h,stage,last]
      change (encode p x.1 (p.parent i) ^^ x.1.2 i) = encode p x.1 i
      conv => rhs; rw [encode]
      rw [dite_eq_right (show ¬ i.val < r by change ¬ k < r; omega)]

private theorem finish :
    stage p (Nat.le_refl n) ⟶[Binary.eval,fun _ => True,m] receipts p addr := by
  have layer := Complexity.binaryLayer Binary.eval .add
    (fun j => Sum.inr (Sum.inr j)) (fun j => Sum.inl (addr j))
    (stage p (Nat.le_refl n)) (Reads.inputPorts n n m) Reads.inputCover
  exact layer.readout Sum.inl (Nat.le_refl m) (fun _ _ => rfl)

private theorem rebuild {k : Nat} (lo : r ≤ k) (hi : k ≤ n) :
    stage p hi ⟶[Binary.eval,fun _ => True,n-k+m] receipts p addr := by
  by_cases h : k = n
  · subst k
    simpa using finish p addr
  have lt : k < n := by omega
  have run := Complexity.compose_direct Binary.eval (fun _ => True)
    (extend p lo lt) (rebuild (Nat.le.step lo) lt)
  rwa [show 1 + (n-(k+1)+m) = n-k+m by omega] at run
termination_by n-k

/-- Save a prefix of encodings including all roots. One XOR per missing
    block reconstructs the rest. One more XOR answers each request. -/
theorem attainable (bits : r ≤ b) (work : m ≤ w) (total : n + m ≤ b + w) :
    feasible p addr w b := by
  have hi := Nat.min_le_left n b
  have lo : r ≤ min n b := Nat.le_min.mpr ⟨p.bound,bits⟩
  have run : feasible p addr (n-min n b+m) (min n b) :=
    ⟨fun d i => encode p d (i.castLE hi),rebuild p addr lo hi⟩
  exact Complexity.Prepared.relax run (by omega) (Nat.min_le_right n b)

/-- Exact frontier for every request sequence covering all n blocks.
    Both the saved string and the circuit may exploit the entire layout. -/
theorem frontier (cover : ∀ i, ∃ j, addr j = i) (w b : Nat) :
    feasible p addr w b ↔ r ≤ b ∧ m ≤ w ∧ n + m ≤ b + w := by
  constructor
  · exact necessary cover full
  · exact fun ⟨hr,hm,h⟩ => attainable p addr hr hm h

/-- With z fixed before the seeds, save the independent plaintexts and
    spend one extra gate on every encoding, including the roots. -/
theorem beforeSeeds (cover : ∀ i, ∃ j, addr j = i) (w b : Nat) :
    Complexity.Prepared Binary.eval (fun _ => True) (fun x => x.1.1) visible
      (receipts p addr) w b ↔ r ≤ b ∧ n + m ≤ w := by
  constructor
  · exact necessaryBeforeSeeds cover full
  · rintro ⟨bits,cost⟩
    let X := fun x : Draw n r m => Sum.elim x.1.1 (visible x)
    have layer := Complexity.binaryLayer Binary.eval .add
      (fun i : Fin r => Sum.inl i) (fun i => Sum.inr (Sum.inl (i.castLE p.bound)))
      X (Reads.inputPorts r n m) Reads.inputCover
    have first : X ⟶[Binary.eval,fun _ => True,r] stage p p.bound := by
      apply layer.readout (Sum.map id Sum.inr) (Nat.le_refl _)
      intro x _
      funext j
      cases j with
      | inl i =>
        change (x.1.1 i ^^ x.1.2 (i.castLE p.bound)) = encode p x.1 (i.castLE p.bound)
        rw [encode,dite_eq_left (show (i.castLE p.bound).val < r from i.isLt)]
        rfl
      | inr => rfl
    have build := Complexity.compose_direct Binary.eval (fun _ => True)
      first (rebuild p addr (Nat.le_refl r) p.bound)
    have enough : r + (n-r+m) ≤ w := by have := p.bound; omega
    exact Complexity.Prepared.relax ⟨id,build⟩ enough bits

/-- After the challenges the string can simply contain all the responses. -/
theorem afterChallenges :
    Complexity.Prepared Binary.eval (fun _ => True) id visible (receipts p addr) 0 m :=
  Complexity.Prepared.unrestricted.mpr (Complexity.raw Binary.eval _ _ _ _)

/-- B₂ = E₁. With one saved bit the second encoding costs an extra
    XOR. Saving both encodings leaves only the two receipt gates. -/
theorem twoStacked (w b : Nat) :
    feasible (⟨by decide,fun _ => 0,by decide⟩ : Layout 2 1) id w b ↔
      1 ≤ b ∧ 2 ≤ w ∧ 4 ≤ b + w :=
  frontier _ _ (fun i => ⟨i,rfl⟩) (w := w) (b := b)

-- The saved root plus three gates suffices, but one gate cannot answer both reads.
example : feasible (⟨by decide,fun _ => 0,by decide⟩ : Layout 2 1) id 3 1 ∧
    ¬feasible (⟨by decide,fun _ => 0,by decide⟩ : Layout 2 1) id 1 3 := by
  rw [twoStacked, twoStacked]
  decide

example (w b : Nat) :
    feasible (⟨by decide,id,by decide⟩ : Layout 2 2) id w b ↔ 2 ≤ b ∧ 2 ≤ w := by
  rw [frontier _ id (fun i => ⟨i,rfl⟩)]
  omega

example (w b : Nat) :
    feasible (⟨by decide,id,by decide⟩ : Layout 1 1) (fun _ : Fin 2 => 0) w b ↔
      1 ≤ b ∧ 2 ≤ w := by
  rw [frontier _ _ (by decide)]
  omega

end Verity.Transfer.Stacking
