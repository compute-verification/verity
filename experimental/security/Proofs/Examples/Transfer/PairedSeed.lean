module

public import security.Definitions.Reads
public import security.Proofs.Examples.Boolean
public import security.Proofs.Examples.Transfer.Reads

/-! A fixed read-only snapshot and one public seed (u,v). Each slot pairs
    its own bit of v with a bit of u. Slots can share the latter freely. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.PairedSeed

export Reads.Seeded (Data Inputs draws)

variable {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
  {r n m w b : Nat} (pick : Fin n → Fin r) (B : Bits n) (addr : Fin m → Fin n)

def encode (σ : Data n r) : Bits n := fun i => (B i ^^ σ.1 (pick i)) ^^ σ.2 i

theorem decode (σ : Data n r) : encode pick (encode pick B σ) σ = B := by
  funext i
  unfold encode
  cases B i <;> cases σ.1 (pick i) <;> cases σ.2 i <;> rfl

def receipts (x : Inputs n r m) := xorReceipts (encode pick B x.1) addr x.2

theorem timely : Reads.Timely (receipts pick B addr) := by
  intro x y seed j same
  simp only [receipts,xorReceipts,seed,same j (Nat.le_refl j)]

/-- Both seed halves, all challenges and the literals are free wires.
    Only the seed is available during preprocessing. -/
def visible (x : Inputs n r m) :=
  withConstants (fun u : Inputs n r m => Sum.elim u.1.1 (Sum.elim u.1.2 u.2)) x

/-- For every fixed snapshot a strict majority of joint successes forces
    one gate per read and at least n - b more. The read order may repeat slots. -/
theorem necessary {E : Inputs n r m → Prop} (binary : ∀ {p}, Op p → p = 2)
    (cover : ∀ i, ∃ j, addr j = i)
    (many : (draws n r m).length < 2 * hits (draws n r m) E)
    (run : Complexity.Prepared eval E Prod.fst visible (receipts pick B addr) w b) :
    m ≤ w ∧ n + m ≤ b + w := by
  obtain ⟨save,fit⟩ := run
  -- Group all u wires and literals with the saved bits. The remaining
  -- public wires are v and the challenges, just as in the stacking proof.
  let early (σ : Data n r) := Sum.elim (save σ) (Sum.elim (id : Bool → Bool) σ.1)
  apply Reads.Seeded.work cover many binary (encode pick B) _ _ early
  · let wire : Fin b ⊕ Bool ⊕ Fin r ⊕ Fin n ⊕ Fin m →
        (Fin b ⊕ Bool ⊕ Fin r) ⊕ Fin n ⊕ Fin m
      | .inl j => .inl (.inl j)
      | .inr (.inl c) => .inl (.inr (.inl c))
      | .inr (.inr (.inl i)) => .inl (.inr (.inr i))
      | .inr (.inr (.inr i)) => .inr i
    apply Complexity.route eval E fit wire
    intro x _
    funext j
    rcases j with j | (j | (j | j)) <;> rfl
  · rw [Nat.pow_add]
    exact ((Accounting.bits E (fun x => x.1.1)).pair
      (Accounting.bits _ (fun x => save x.1))).map
      (fun y => (y.1,Sum.elim y.2 (Sum.elim (id : Bool → Bool) y.1)))
      (fun _ _ => rfl)
  · intro x y same eq
    funext i
    simpa [encode,same] using congrFun eq i
  · intro σ i
    simp [encode]

/-- At zero data, save k pair parities and compute only the missing ones.
    Each answer then uses just its own challenge and one parity. The fixed
    address bits are read from the two literal wires. -/
theorem attainable {d : Nat} (name : Fin n → Bits d) (work : m ≤ w) (total : n + m ≤ b + w) :
    Complexity.Prepared Binary.eval (fun _ => True) Prod.fst visible
      (Reads.outputs name (fun _ => addr) (receipts pick (fun _ => false) addr)) w b := by
  let k := min b n
  let tail (j : Fin (n-k)) : Fin n := ⟨k + j.val,by omega⟩
  let save (σ : Data n r) (j : Fin k) := σ.1 (pick (j.castLE (Nat.min_le_right b n))) ^^
    σ.2 (j.castLE (Nat.min_le_right b n))
  let X := Complexity.joint (save ∘ Prod.fst) (visible (r := r) (n := n) (m := m))
  let ports := (List.finRange k).map Sum.inl ++
    ([false,true].map Sum.inl ++ (Reads.inputPorts r n m).map Sum.inr).map Sum.inr
  have layer := Complexity.binaryLayer Binary.eval .add
    (fun j => .inr (.inr (.inl (pick (tail j))))) (fun j => .inr (.inr (.inr (.inl (tail j)))))
    X ports (by
      rintro (i|(c|i))
      · simp [ports]
      · cases c <;> simp [ports]
      · simp [ports,Reads.inputCover])
  let stage (x : Inputs n r m) := Sum.elim (fun i => x.1.1 (pick i) ^^ x.1.2 i)
    (Sum.elim x.2 (id : Bool → Bool))
  have first : X ⟶[Binary.eval,fun _ => True,n-k] stage := by
    let route : Fin n ⊕ Fin m ⊕ Bool → Fin (n-k) ⊕ Fin k ⊕ Bool ⊕ Fin r ⊕ Fin n ⊕ Fin m
      | .inl i => if h : i.val < k then .inr (.inl ⟨i.val,h⟩)
        else .inl ⟨i.val-k,by omega⟩
      | .inr (.inl j) => .inr (.inr (.inr (.inr (.inr j))))
      | .inr (.inr c) => .inr (.inr (.inl c))
    apply layer.readout route (Nat.le_refl _)
    intro x _
    funext j
    rcases j with i | (j|j)
    · by_cases h : i.val < k
      · simp only [Function.comp_apply,route,dite_eq_left h]
        rfl
      · have e : tail ⟨i.val-k,by omega⟩ = i := Fin.ext (by simp [tail]; omega)
        simp only [Function.comp_apply,route,dite_eq_right h,Sum.elim_inl,Binary.eval,
          ↓reduceIte,show (1 : Fin 2) ≠ 0 by decide,e]
        rfl
    · rfl
    · rfl
  let pins := (List.finRange n).map Sum.inl ++
    ((List.finRange m).map Sum.inl ++ [false,true].map Sum.inr).map Sum.inr
  have last := Complexity.binaryLayer Binary.eval .add
    (fun j => .inr (.inl j)) (fun j => .inl (addr j))
    stage pins (by rintro (i|(j|(_|_))) <;> simp [pins])
  have all := Complexity.compose_direct Binary.eval _ first last
  apply Complexity.Prepared.relax (b := k) (w := n-k+m) _ (by omega) (Nat.min_le_left b n)
  let out : (Fin m × Fin d) ⊕ Fin m → Fin m ⊕ Fin n ⊕ Fin m ⊕ Bool :=
    Sum.elim (fun p => .inr (.inr (.inr (name (addr p.1) p.2)))) Sum.inl
  refine ⟨save,all.readout out (Nat.le_refl _) ?_⟩
  intro x _
  funext pin
  rcases pin with p | j
  · rfl
  change (x.2 j ^^ (x.1.1 (pick (addr j)) ^^ x.1.2 (addr j))) = _
  simp [Reads.outputs,Complexity.joint,receipts,xorReceipts,encode]

/-- Exact budgets when the prover can choose the snapshot before the seed.
    The same lower bound holds for each snapshot. Zero data attain it even
    with perfect success, so no assumption on the data distribution is needed. -/
theorem frontier {d : Nat} (name : Fin n → Bits d) (cover : ∀ i, ∃ j, addr j = i) (w b : Nat) :
    (∃ B : Bits n, ∃ E : Inputs n r m → Prop,
      (draws n r m).length < 2 * hits (draws n r m) E ∧
      Complexity.Prepared Binary.eval E Prod.fst visible
        (Reads.outputs name (fun _ => addr) (receipts pick B addr)) w b) ↔
    m ≤ w ∧ n + m ≤ b + w := by
  constructor
  · rintro ⟨B,E,many,run⟩
    exact necessary pick B addr (eval := @Binary.eval) (fun {_} op => by cases op <;> rfl)
      cover many (run.project Sum.inr)
  · exact fun ⟨work,total⟩ => ⟨_,_,Reads.Seeded.full,attainable pick addr name work total⟩

/-- One read per slot, in index order. At k = n the distinct-slot event
    forces the entire vector. No assumption about checking it is needed. -/
theorem bound {d : Nat} (binary : ∀ {p}, Op p → p = 2) (name : Fin n → Bits d) (b : Nat) :
    Reads.WorkBound eval (draws n r n) visible name id
      (fun a => a = fun _ => id)
      (fun x j i => x.2 j ^^ encode pick B x.1 i) b n (n + (n-b)) 1 2 := by
  rintro a sent w rfl _ _ small run
  let E := fun x : Inputs n r n => sent x = receipts pick B id x
  have few : 2 * hits (draws n r n) E ≤ (draws n r n).length := by
    apply Nat.le_of_not_gt
    intro many
    have exactOn : Complexity.Prepared eval E Prod.fst visible (receipts pick B id) w b := by
      obtain ⟨save,fit⟩ := run.restrict (F := E) (fun _ _ => trivial)
      exact ⟨save,fit.readout Sum.inr (Nat.le_refl _) (fun _ h => h)⟩
    obtain ⟨reads,total⟩ := necessary pick B id binary (fun i => ⟨i,rfl⟩) many exactOn
    omega
  rw [Nat.one_mul]
  refine Nat.le_trans (Nat.mul_le_mul_left 2 (hits.mono _ ?_)) few
  intro x credit
  have all := List.countP_eq_length.mp
    (Nat.le_antisymm List.countP_le_length (by rw [List.length_finRange]; exact credit))
  funext i
  simpa [Reads.covered,receipts,xorReceipts] using all i (List.mem_finRange i)

end Verity.Transfer.PairedSeed
