module

public import security.Proofs.Transfer.DistributionalComm
public import security.Proofs.Transfer.Splice

/-! Use the circuit complexity of f to bound the cost of computing g given f. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W I J A D : Type} {C : CircuitDescription BitOp}
  {ws : List W} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {E : W → Prop} {feed : C.Gate → I}
  {c₀ k₀ L Δ B α den : Nat} {b : Cost}

theorem SizeLowerBound.lower (hard : SizeLowerBound ws X T L α den)
    (large : α * ws.length < den * hits ws E) {a : Nat} (solves : Size X T a E) :
    L ≤ a :=
  Nat.le_of_not_lt fun lt => Nat.not_le_of_gt large (hard E a solves lt)

/-- The actual circuit is one solver. This alone gives no subtraction rule. -/
theorem SizeLowerBound.actual (hard : SizeLowerBound ws X T L α den)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (large : α * ws.length < den * hits ws E) :
    L ≤ C.computedGates.length := by
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) agree
  exact hard.lower large ⟨C,Nat.le_refl _,feed,pin,ok⟩

variable {Y : Type} {f : W → J → Bool} {g : W → Y → Bool} {cap : Nat}

/-- The comparison circuit gets both the original inputs and f.
    It recovers the selected actual outputs on the same draws. -/
theorem LimitedReuse.residual (reuse : LimitedReuse X f Δ)
    (hard : SizeLowerBound ws X f L α den)
    (run : Size X (Complexity.joint f g) cap E)
    (large : α * ws.length < den * hits ws E)
    (room : cap+Δ ≤ L+B) :
    Size (Complexity.joint X f) g B E := by
  obtain ⟨a,r,price,first,R,size,rest⟩ := reuse run
  have lower := hard.lower large first
  exact ⟨R,by omega,rest⟩

/-- The same transfer applies to a fixed circuit or one case of a
    dynamic program. The bound refers to the original distribution. -/
theorem LimitedReuse.transfer (reuse : LimitedReuse X f Δ)
    (hard : SizeLowerBound ws X f L α den)
    (simple : DistributionalComm ws task xs data ⟨b.cLoc,b.kLoc,c₀,k₀⟩
      (fun _ => True) (Complexity.joint X f))
    (room : cap+Δ ≤ L+B)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : c₀+B ≤ b.cTot) (bits : k₀+2*B ≤ b.kTot)
    (run : Size X (Complexity.joint f g) cap E)
    (large : α * ws.length < den * hits ws E) :
    DistributionalComm ws task xs data b E g :=
  simple.recover (fun _ _ => trivial)
    (reuse.residual hard run large room) hc hk work bits

/-- With independent draws (x,r), suppose f depends only on r. For fixed r,
    the available inputs X are just wires from data x and literals.
    Choose one r and supply its f r by literals. The resulting circuit sees
    only data x and succeeds at least as often as joint agreement and success.
    This counts NANDs and allows nonuniform constants. -/
theorem Size.standalone {R : Type} {rs : List R} {X : A × R → I → Bool}
    {f : R → J → Bool} {g : A × R → Y → Bool} {E : A × R → Prop}
    (run : Size (Complexity.joint X (f ∘ Prod.snd)) g B E)
    (pos : rs ≠ []) (ports : R → I → D) (layout : ∀ x r, X (x,r) = data x ∘ ports r)
    (lit : Bool → D) (literal : ∀ x v, data x (lit v) = v)
    (Q : A → (Y → Bool) → Prop) :
    ∃ answer, Size data answer B ∧
      hits (pairs xs rs) (fun w => E w ∧ Q w.1 (g w)) ≤
        rs.length * hits xs (fun x => Q x (answer x)) := by
  classical
  let win (w : A × R) := E w ∧ Q w.1 (g w)
  let count (r : R) := hits xs (fun x => win (x,r))
  have ne : rs.map count ≠ [] := by simpa using pos
  obtain ⟨r,_,best⟩ := List.mem_map.mp (List.max_mem ne)
  have avg := bound_rows rs xs (fun p => win p.swap) (fun _ => True) 1 (count r) (by
    intro s hs
    have le : count s ≤ count r := best.symm ▸ List.le_max_of_mem (List.mem_map_of_mem hs)
    simpa using le)
  obtain ⟨D',cost,feed,read,ok⟩ := run
  let wires := Sum.elim (ports r) (lit ∘ f r)
  let answer := fun x => trace D' (wires ∘ feed) data x ∘ read
  refine ⟨answer,⟨D',cost,wires ∘ feed,read,fun _ _ => rfl⟩,?_⟩
  change hits (pairs xs rs) win ≤ _
  rw [swap]
  refine Nat.le_trans (show hits (pairs rs xs) (fun p => win p.swap) ≤ rs.length * count r
    from by simpa [hits] using avg) (Nat.mul_le_mul_left _ (hits.mono xs ?_))
  intro x hx
  have eq : Complexity.joint X (f ∘ Prod.snd) (x,r) = data x ∘ wires := by
    funext i
    cases i with
    | inl j => exact congrFun (layout x r) j
    | inr j => exact (literal x (f r j)).symm
  have same := ok (x,r) hx.1
  rw [eq] at same
  exact (show answer x = g (x,r) from same).symm ▸ hx.2

end Verity.Transfer
