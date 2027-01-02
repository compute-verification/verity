module
public import Proofs.Constructions.FlockTyped.OpeningCount
public import Proofs.Constructions.FlockTyped.RepetitionDistribution

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.FullSize
open Verity Common Rounds Draws

variable {F : Type} {xs : List F} {bits : Nat} {f : Format F}
  (h : FullSize xs bits) (w : Format.Suffix f.read (Frame.skipFixed bits))

include h w

/-- The front is shared, regardless of the opening distribution. -/
theorem repetition_of_opening (S : Constraints) (sch : List Level) {n : Nat}
    (o : FullSize (everyOpening xs sch S) n) :
    ∃ i j k, FullSize (everyRepetition xs sch S) (i+(j+(k+n))) ∧
      (Draws.zerocheck f S).Exact i ∧ (Draws.lincheck f S).Exact j ∧ (Draws.ringSwitch f S).Exact k := by
  have one : Exact (next f) bits := w
  have r := ((h.draws_count 7).draws_count S.claims).product (h.draws_count S.claims)
  refine ⟨_,_,_,?_,(exact_vector w (S.m-13)).bind fun _ => one.bind fun _ => (one.vector (S.m-6)).map _,
    one.bind fun _ => one.bind fun _ => (one.vector (S.kLog-6)).bind fun _ => one.map _,
    ((exact_vector w 7).vector S.claims).join (exact_vector w S.claims) _⟩
  have front := (h.draws_count (S.m-13)).product (h.product ((h.draws_count (S.m-6)).product
    ((h.product h).product ((h.draws_count (S.kLog-6)).product (h.product r)))))
  have count := front.pair o (fun t x => frontCoins x t) (by
    rintro ⟨a,b,c,⟨d,e⟩,f,g,h,i⟩ x ⟨a',b',c',⟨d',e'⟩,f',g',h',i'⟩ y eq
    cases eq
    exact ⟨rfl,rfl⟩)
  simp only [Nat.add_assoc] at count ⊢
  exact ⟨(repetition_front_perm xs S _).nodup_iff.mpr count.1,
    (repetition_front_perm xs S _).length_eq.trans count.2⟩

theorem twice {R C : Type} {n : Nat} {rs : List R} {read : Draws R}
    (S : Constraints) (count : FullSize rs n) (width : read.Exact n)
    (mk : LinkPoints F S → R → R → C)
    (inj : Function.Injective (fun p : LinkPoints F S × R × R => mk p.1 p.2.1 p.2.2)) :
    ∃ k, FullSize ((draws (draws xs (24 + S.blocksLog)) 2).flatMap fun p =>
      rs.flatMap fun a => rs.map (mk p a)) k ∧ (Draws.twice f S read mk).Exact k := by
  have both := ((h.draws_count (24+S.blocksLog)).draws_count 2).product (count.product count)
  have total := both.map _ inj
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] at total
  refine ⟨_,total,?_⟩
  exact (exact_vector (w.vector (24+S.blocksLog)) 2).bind fun _ => width.join width _

theorem session_count (S : Constraints) :
    ∃ n, FullSize (everySession xs S) n ∧ (Draws.session f S).Exact n := by
  obtain ⟨_,os,o⟩ := h.opening_count w S
  obtain ⟨_,_,_,count,z,l,r⟩ := h.repetition_of_opening w S _ os
  exact h.twice w S count (read := Draws.repetition f S)
    (z.bind fun _ => l.bind fun _ => r.bind fun _ => o.map _) SessionCoins.mk
    (by rintro ⟨a,b,c⟩ ⟨d,e,g⟩ eq; cases eq; rfl)

end Constructions.FlockTyped.FullSize
