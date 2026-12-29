import security.Proofs.Examples.Transfer.Steer

/-! Check the five matrix tests under the shared masks. For a test
    against a primary seed wire, choose the opposite label to keep
    that wire unchanged. A bias is itself a primary input in either
    scheme, so the independent test for that bias still applies. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
variable {t m n b h : Nat} {code : Code m b}

private theorem against (port : Layout t m n h) (x : Bits h)
    (i : Cell t m) (a : Slot n) (v : Source t m n b) (f : Bool → Bool) :
    LocalTest Prod.fst [i.1,v.1] 6 (fun z => output code port (x,z) (i,a) ≠ f (z v)) := by
  rcases v with ⟨r,⟨s,d,c,k⟩|cell⟩
  · let v : Source t m n b := (r,.inl (s,d,c,k))
    let sel : Bool → Bool := fun _ => !d
    refine ⟨?_,(positions i a.1).map (project code sel),by simp [positions],?_,?_⟩
    · intro z y eq
      have same := inside (z := tape code port x z) (w := tape code port x y) i a
        (fun t ht => inside_tile _ _ _ (fun u hu => eq _ (by simp [hu,ht])))
      change value _ i a ≠ f (z v) → value _ i a ≠ f (y v)
      rw [same,eq v (by simp [v])]
      exact id
    · simp [positions,project,bias,left,right]
    intro z
    obtain ⟨w,old,ne⟩ := force_value i a (f (z v)) (tape code port x z)
    obtain ⟨y,rest,same⟩ := steer (i := i) (j := i) (sel := sel)
      (fun _ _ => rfl) z w _ old
    have no : v ∉ (positions i a.1).map (project code sel) := by
      intro mem
      obtain ⟨⟨r',⟨s',i',k'⟩|j⟩,_,e⟩ := List.mem_map.mp mem <;> simp [v,project,sel] at e
    refine ⟨y,rest,?_⟩
    change value (tape code port x y) i a ≠ f (y v)
    rw [(values (a := a) same).1,← rest v no]
    exact ne
  · let v : Coin t m n := (r,.inr cell)
    have test := single i a v f
    refine pull (port := port) (x := x) (code := code) (i := i) (j := i)
      (sel := fun _ => false) (fun _ _ => rfl) ?_ test
    intro z w same
    simp only [table,(values (a := a) same).1,same v (by simp [visible,v])]
    exact id

theorem tests (inj : Function.Injective code) (port : Layout t m n h) (x : Bits h) :
    Tests Prod.fst (fun z => output code port (x,z)) := by
  constructor
  · intro i j a b ne
    obtain ⟨sel,sep⟩ := choose_axis _ inj i j
    refine pull sep ?_ (different i j a b ne)
    intro z w same
    simp only [table,(values (a := a) same).1,(values (a := b) same).2]
    exact id
  · intro i j ne a b
    obtain ⟨sel,sep⟩ := choose_axis _ inj i j
    refine pull sep ?_ (zeros i j ne a b)
    intro z w same
    simp only [table,(values (a := a) same).1,(values (a := b) same).2]
    exact id
  · intro i a b ne
    refine pull (i := i) (j := i) (sel := fun _ => false) (fun _ _ => rfl) ?_ (equal i a b ne)
    intro z w same
    simp only [table,(values (a := a) same).1,(values (a := b) same).1]
    exact id
  · intro i a b
    refine pull (i := i) (j := i) (sel := fun _ => false) (fun _ _ => rfl) ?_ (constant i a b)
    intro z w same
    simp only [table,(values (a := a) same).1]
    exact id
  · exact against port x

end Verity.Transfer.LongDot.Shared
