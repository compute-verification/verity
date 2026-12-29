import security.Proofs.Transfer.Bound

/-! Replay the entire trace or any selected part. The comparison circuit
can vary with an independent seed. It works across every task input on
which the checked values agree, without receiving a success flag. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity InputComplexity Classical
variable {X S W I J O Z H : Type} {xs : List X} {seeds : List S}
  {data : X → I → Bool} {Q : X → (O → Bool) → Prop}
  {b : Cost} {α δ β den err scale : Nat}

/-- The experiment is written in effective coordinates (seed, input).
For each fixed tape either matches are rare or all but β/den of the seeds
admit a low-communication replay on the matching inputs. -/
theorem by_replay {hs : List H} {accept : S × X → H → Prop} {view : S × X → H → Z}
    {E : Z → S × X → Prop} {τ : Z → S × X → J → Bool}
    (read : Z → O → J)
    (independent : IndependentView hs view)
    (error : AcceptedOutside (pairs seeds xs) hs accept view E err scale)
    (ban : Task.Hard xs (Within data · b) Q δ den)
    (replay : ∀ z, den * hits (pairs seeds xs) (E z) ≤ α * (pairs seeds xs).length ∨
      ∃ bad : S → Prop, den * hits seeds bad ≤ β * seeds.length ∧
        ∀ s, ¬bad s → ∃ Y, Within data Y b ∧ ∀ x, E z (s,x) → Y x = τ z (s,x)) :
    Task.Joint (pairs (pairs seeds xs) hs) (fun p => p.1.2) (fun p => accept p.1 p.2)
      (fun p => τ (view p.1 p.2) p.1 ∘ read (view p.1 p.2))
      Q (max α (δ+β)*scale + err*den) (den*scale) := by
  apply lift_bound (win := fun z w => Q w.2 (τ z w ∘ read z)) independent error
  intro z
  rcases replay z with small|⟨bad,rare,good⟩
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => h.1)))
      (Nat.le_trans small (Nat.mul_le_mul_right _ (Nat.le_max_left _ _)))
  let win (w : S × X) := E z w ∧ Q w.2 (τ z w ∘ read z)
  have clean : den * hits (pairs seeds xs) (fun w => ¬bad w.1 ∧ win w) ≤
      δ * (pairs seeds xs).length := by
    have each (s : S) : den * hits xs (fun x => ¬bad s ∧ win (s,x)) ≤ δ * xs.length := by
      by_cases off : bad s
      · simp [hits,off]
      obtain ⟨Y,⟨g,K,work,bits,l⟩,eq⟩ := good s off
      apply Nat.le_trans _ (ban _ ⟨g,K,work,bits,l.select (read z)⟩)
      apply Nat.mul_le_mul_left
      apply hits.mono
      rintro x ⟨_,ok,yes⟩
      rw [eq x ok]
      exact yes
    have avg := bound_rows seeds xs (fun w => ¬bad w.1 ∧ win w) (fun _ => True)
      den (δ * xs.length) (fun s _ => by simpa using each s)
    simpa only [hits,decide_true,List.countP_true,pairs_length,Nat.mul_left_comm] using avg
  have lost : den * hits (pairs seeds xs) (fun w => bad w.1) ≤ β * (pairs seeds xs).length := by
    have h := bound_rows seeds xs (fun w => bad w.1) bad 1 xs.length
      (fun s _ => by by_cases e : bad s <;> simp [hits,e])
    rw [Nat.one_mul] at h
    rw [pairs_length,← Nat.mul_assoc]
    exact Nat.le_trans (Nat.mul_le_mul_left _ h)
      (by rw [← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ rare)
  have split := hits.split (pairs seeds xs) (a := win)
    (b := fun w => ¬bad w.1 ∧ win w) (c := fun w => bad w.1)
    (fun w h => if e : bad w.1 then .inr e else .inl ⟨e,h⟩)
  refine Nat.le_trans (Nat.mul_le_mul_left _ split) (Nat.le_trans ?_
    (Nat.mul_le_mul_right _ (Nat.le_max_right _ _)))
  rw [Nat.mul_add,Nat.add_mul]
  exact Nat.add_le_add clean lost
end Verity.Transfer.Parents
