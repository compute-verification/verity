module

public import security.Proofs.Examples.Transfer.TwoReads

/-! Joint complexity for a particular target. The declared responses and
    the structure of optimal circuits for them come from TwoReads. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.ReadParity
open Reads TwoReads

def g (x : Draw 2 2) (_ : Unit) := x.1 0 ^^ x.1 1

variable {a : Address} {k w : Nat} {save : Bits 2 → Bits k}

-- The first response at zero challenge and parity determine both bits.
private theorem information
    (run : inputs 2 save ⟶[Binary.eval,fun _ => True,w] Complexity.joint (f a) g) :
    2 ≤ k := by
  obtain ⟨C,_,feed,read,ok⟩ := run
  have bound := (Accounting.bits (fun _ => True) save).count
    (Learning.vectors 2) (Learning.distinct 2) (by
      intro x y _ _ h
      have eq := ok (x,fun _ => false) trivial
      have same : inputs 2 save (x,fun _ => false) = inputs 2 save (y,fun _ => false) := by
        simp [inputs,h]
      rw [same,ok _ trivial] at eq
      have bit := congrFun eq (.inl 0)
      have parity := congrFun eq (.inr ())
      simp [Complexity.joint,f,receipts,xorReceipts,g] at bit parity
      apply funext
      rw [Fin.forall_fin_two]
      have : a 0 = 0 ∨ a 0 = 1 := by omega
      rcases this with h | h <;> rw [h] at bit <;> rw [bit] at parity
      · exact ⟨bit.symm, (Bool.xor_right_inj.mp parity).symm⟩
      · exact ⟨(Bool.xor_left_inj.mp parity).symm, bit.symm⟩)
  apply (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
  unfold hits at bound
  rwa [List.countP_eq_length.mpr (fun _ _ => by simp),Learning.size] at bound

/-- With two gates, store the requested bits and parity. Repeated reads
    can use the same slot. -/
private theorem stored (hw : 2 ≤ w) (loc : Fin 2 → Fin k) (p : Fin k)
    (save : Bits 2 → Bits k) (data : ∀ x i, save x (loc i) = x (a i))
    (parity : ∀ x, save x p = (x 0 ^^ x 1)) : feasible (Complexity.joint (f a) g) w k := by
  apply build hw save (fun i => .inr (.inl i)) (fun i => .inl (loc i))
    (Sum.elim Sum.inl (fun _ => .inr (.inl p)))
  rintro x (i | _)
  · simp [inputs,Complexity.joint,f,receipts,xorReceipts,data]
  · exact parity x.1

private theorem attainable (hk : 2 ≤ k) (hw : 2 ≤ w) (room : a 0 = a 1 ∨ 5 ≤ k+w) :
    feasible (Complexity.joint (f a) g) w k := by
  by_cases same : a 0 = a 1
  · apply stored hw (fun _ => ⟨0,by omega⟩) ⟨1,by omega⟩
      (fun x j => if j.val = 0 then x (a 0) else x 0 ^^ x 1)
    · intro x
      rw [Fin.forall_fin_two]
      exact ⟨rfl, congrArg x same⟩
    · intro x; rfl
  by_cases room' : 3 ≤ k
  · apply stored hw (Fin.castLE hk) ⟨2,by omega⟩
      (fun x j => if h : j.val < 2 then x (a ⟨j.val,h⟩) else x 0 ^^ x 1)
    · intro x i; simp
    · intro x; rfl
  let save (x : Bits 2) (j : Fin k) := if h : j.val < 2 then x ⟨j.val,h⟩ else false
  let z (i : Fin 2) : Port k 2 := .inl (i.castLE hk)
  let c (i : Fin 2) : Port k 2 := .inr (.inl i)
  apply build (by omega : 3 ≤ w) save
    (fun i => #v[c 0,c 1,z 0][i]) (fun i => #v[z (a 0),z (a 1),z 1][i])
    (Sum.elim (fun i => .inl (i.castLE (by decide))) (fun _ => .inl 2))
  intro x j
  have read (i : Fin 2) : inputs 2 save x (z i) = x.1 i := by simp [z,inputs,save]
  rcases j with i | u
  · have law (i : Fin 2) : (x.2 i ^^ x.1 (a i)) = f a x i := by simp [f,receipts,xorReceipts]
    have hi : i = 0 ∨ i = 1 := by omega
    rcases hi with rfl | rfl <;> exact (congrArg (_ ^^ ·) (read _)).trans (law _)
  · exact (congrArg (· ^^ _) (read 0)).trans (congrArg (_ ^^ ·) (read 1))

/-- At two gates every requested bit and parity must already be present
    on fixed input wires, even if preprocessing may compute any functions. -/
theorem supplied
    (run : inputs 2 save ⟶[Binary.eval,fun _ => True,2] Complexity.joint (f a) g) :
    (∀ i, ∃ j, ∀ d, save d j = d (a i)) ∧
    (∃ p, ∀ d, save d p = (d 0 ^^ d 1)) := by
  obtain ⟨C,cap,feed,read,ok⟩ := run
  obtain ⟨data,only⟩ := TwoReads.optimal (a := a) (save := save) (feed := feed)
    (read ∘ Sum.inl) cap (fun x => congrArg (· ∘ Sum.inl) (ok x trivial))
  refine ⟨data,?_⟩
  let p := read (.inr ())
  have parity (d c : Bits 2) :
      C.evaluate Binary.eval (inputs 2 save (d,c) ∘ feed) p = (d 0 ^^ d 1) :=
    congrFun (ok (d,c) trivial) (.inr ())
  cases hp : C.computed p with
  | true =>
    obtain ⟨i,hi⟩ := only _ hp
    let x : Draw 2 2 := (fun _ => false,fun _ => true)
    have h := parity x.1 x.2
    rw [hi] at h
    exact Bool.noConfusion ((congrFun (ok x trivial) (.inl i)).symm.trans h)
  | false =>
    have eq (d : Bits 2) := (C.evaluate_input Binary.eval
      (inputs 2 save (d,fun _ => false) ∘ feed) p hp).symm.trans (parity d _)
    rcases src : feed p with j | (j | j)
    · exact ⟨j,fun d => by simpa [inputs,src] using eq d⟩
    all_goals have h := eq (fun i => decide (i = 0)); simp [src,inputs] at h

private theorem necessary
    (run : inputs 2 save ⟶[Binary.eval,fun _ => True,w] Complexity.joint (f a) g) :
    2 ≤ k ∧ 2 ≤ w ∧ (a 0 = a 1 ∨ 5 ≤ k+w) := by
  have bits := information run
  have reads : feasible (f a) w k := by
    obtain ⟨C,cap,feed,read,ok⟩ := run
    exact ⟨save,C,cap,feed,read ∘ Sum.inl,fun x h => congrArg (· ∘ Sum.inl) (ok x h)⟩
  have gates := ((alone a (w := w) (k := k)).mp reads).2.1
  refine ⟨bits,gates,?_⟩
  by_cases tight : w = 2
  case neg => right; omega
  subst w
  obtain ⟨data,p,hp⟩ := supplied run
  obtain ⟨j,hj⟩ := data 0
  obtain ⟨l,hl⟩ := data 1
  by_cases same : a 0 = a 1
  · exact .inl same
  have nd : [j,l,p].Nodup := by
    simp only [List.nodup_cons,List.mem_cons,List.not_mem_nil,or_false,List.nodup_nil,
      and_true,not_or,not_false_eq_true]
    refine ⟨⟨fun e => ?_,fun e => ?_⟩,fun e => ?_⟩
    · have h := hj (fun i => decide (a 0 = i))
      simp [e,hl,same] at h
    · have h := hj (fun _ => true); simp [e,hp] at h
    · have h := hl (fun _ => true); simp [e,hp] at h
  have three := nd.length_le_of_subset (show [j,l,p] ⊆ List.finRange k from fun _ _ => List.mem_finRange _)
  simp at three
  right; omega

/-- Repetition lets the second saved bit supply parity. Distinct addresses
    require either a third saved bit or a third gate. -/
theorem frontier (a : Address) (w k : Nat) :
    feasible (Complexity.joint (f a) g) w k ↔ 2 ≤ k ∧ 2 ≤ w ∧ (a 0 = a 1 ∨ 5 ≤ k+w) := by
  constructor
  · exact fun ⟨_,run⟩ => necessary run
  · exact fun ⟨hk,hw,h⟩ => attainable hk hw h

/-- The same joint frontier with s retained bits and r passive deliveries. -/
theorem joint (a : Address) (s r w : Nat) :
    (∃ (hold : Bits 2 → Bits s) (load : Bits 2 → Bits r),
      Complexity.joint (inputs 2 hold) (fun x => load x.1) ⟶[Binary.eval,fun _ => True,w]
        Complexity.joint (f a) g) ↔
    2 ≤ s+r ∧ 2 ≤ w ∧ (a 0 = a 1 ∨ 5 ≤ s+r+w) :=
  (Reads.split s r _).trans (frontier a (w := w) (k := s+r))

end Verity.Transfer.ReadParity
