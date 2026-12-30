module

public import security.Proofs.Transfer.Completion

/-! How much work can a second task share with the first beyond
    using its answers? The largest such saving is exactly the loss
    in the split of the actual trace. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program
variable {W I J K : Type} {X : W → I → Bool} {T : W → J → Bool} {Y : W → K → Bool}
  {E : W → Prop} {G g h b : Nat}

/-- The marginal cost of a private answer can fall below its cost
    given T by at most h. This holds even on a restricted domain. -/
theorem LimitedReuse.split (reuse : LimitedReuse X T h)
    (solve : X ⟶[BitOp.eval,E,G] Complexity.joint T Y) :
    ∃ a b, a+b ≤ G+h ∧ (X ⟶[BitOp.eval,E,a] T) ∧
      (Complexity.joint X T ⟶[BitOp.eval,E,b] Y) := by
  obtain ⟨C,size,f,p,ok⟩ := solve
  have left : Matches E (trace C f X) T (fun _ => True) (fun _ => True) :=
    fun j _ => ⟨p (.inl j),trivial,fun w hw => congrFun (ok w hw) (.inl j)⟩
  obtain ⟨a,b,cap,first,D,d,feed,q,eq⟩ := reuse C f E left
  exact ⟨a,b,by omega,first,D,d,feed,q ∘ p ∘ Sum.inr,fun w hw =>
    (congrArg (· ∘ (p ∘ Sum.inr)) (eq w hw)).trans
      (congrArg (· ∘ Sum.inr) (ok w hw))⟩

/-- A uniform marginal bound for finite answers on the full domain
    suffices for a split of every actual trace on every subfamily. -/
theorem limited_iff_split [Nonempty I] (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    LimitedReuse X T h ↔
    ∀ q (Y : W → Bits q) G, (X ⟶[BitOp.eval,fun _ => True,G] Complexity.joint T Y) →
      ∃ a b, a+b ≤ G+h ∧ (X ⟶[BitOp.eval,fun _ => True,a] T) ∧
        (Complexity.joint X T ⟶[BitOp.eval,fun _ => True,b] Y) := by
  refine ⟨fun reuse _ _ _ => reuse.split,?_⟩
  intro bound
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨C,size,f,p,ok⟩ := run
    have solve : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T (trace C f X) := by
      refine ⟨C,size,f,Sum.elim p id,?_⟩
      intro w hw
      funext i
      cases i with
      | inl j => exact congrFun (ok w hw) j
      | inr => rfl
    obtain ⟨a,b,cap,first,D,d,feed,q,eq⟩ := bound _ _ _ solve
    by_cases lower : a < g
    · exact ih _ lower first
    exact limited_of_trace C f p (fun w => ok w trivial) ⟨D,by omega,feed,q,eq⟩

/-- Every shortest completion at the optimal budget witnesses
    the entire saving. Its bits cost h gates given the original
    answers, yet require no additional gates when computed jointly. -/
theorem LimitedReuse.sharp [Nonempty I] {U : W → Bits h}
    (reuse : LimitedReuse X T h) (least : ∀ r, LimitedReuse X T r → h ≤ r)
    (min : ∀ a, (X ⟶[BitOp.eval,fun _ => True,a] T) → g ≤ a)
    (work : X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U)
    (zero : LimitedReuse X (Complexity.joint T U) 0) :
    (Complexity.joint X T ⟶[BitOp.eval,fun _ => True,b] U) ↔ h ≤ b := by
  constructor
  · rintro ⟨C,c,f,p,eq⟩
    have need := least _ (zero.omit_bits work (supply_zero (C := C) (feed := f) (pin := p) eq))
    have length : (used C p).length ≤ C.computedGates.length := List.length_filter_le _ _
    omega
  · intro enough
    obtain ⟨a,r,cap,first,D,d,rest⟩ := reuse.split work
    have lower := min a first
    exact ⟨D,by omega,rest⟩

/-- At zero loss, the best joint cost equals the best sequential
    cost on every family, even for a prover using a different algorithm. -/
theorem LimitedReuse.zero_iff [Nonempty I] (reuse : LimitedReuse X T 0) :
    (X ⟶[BitOp.eval,E,G] Complexity.joint T Y) ↔
    ∃ a b, a+b ≤ G ∧ (X ⟶[BitOp.eval,E,a] T) ∧
      (Complexity.joint X T ⟶[BitOp.eval,E,b] Y) := by
  refine ⟨reuse.split,?_⟩
  rintro ⟨a,b,cap,first,second⟩
  obtain ⟨C,c,rest⟩ := follow first second
  exact ⟨C,Nat.le_trans c cap,rest⟩

/-- An answer realizing the maximum saving always exists. Its bits
    can be chosen among the intermediate values of an optimal circuit. -/
theorem LimitedReuse.witness [Nonempty I] (reuse : LimitedReuse X T h)
    (least : ∀ r, LimitedReuse X T r → h ≤ r)
    (run : X ⟶[BitOp.eval,fun _ => True,g] T)
    (min : ∀ a, (X ⟶[BitOp.eval,fun _ => True,a] T) → g ≤ a) :
    ∃ U : W → Bits h, (X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint T U) ∧
      LimitedReuse X (Complexity.joint T U) 0 ∧
      ∀ b, (Complexity.joint X T ⟶[BitOp.eval,fun _ => True,b] U) ↔ h ≤ b := by
  obtain ⟨r,le,U,work,zero⟩ := reuse.complete run
  have eq : r = h := Nat.le_antisymm le (least _ (zero.drop work))
  subst r
  exact ⟨U,work,zero,fun _ => reuse.sharp least min work zero⟩

end Verity.Transfer
