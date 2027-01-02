module

public import Proofs.Constructions.FlockTyped.ReplySize

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E D : Type} (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)
  (digest : Codec D) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)

include dw in
private theorem exact_queries : (Format.queries digest db).Exact := by
  have b : Format.bit.Exact := Format.exact_fixed Codec.bit 1 (fun _ => rfl)
  rw [Format.queries_eq,Format.queried,Format.rows_eq,Format.words_eq,Format.salts_eq,
    Format.bits_eq,Format.paths_eq,Format.fixedList,Format.fields_eq]
  exact (((b.vector 128).list.list.pair
    (b.list.list.pair (Format.exact_fixed digest db dw).list.list)).map _ _ (fun _ => rfl)).list

include width dw in
theorem Format.session_widths (S : Constraints) :
    (Format.session coin bits digest db S).PreservesWidths := by
  have num : (Format.number coin bits).Exact := Format.exact_fixed coin bits width
  have dig := Format.exact_fixed digest db dw
  have said : (Format.number coin bits).said.Exact := by
    have wide : (Format.number coin bits).wide.Exact := (num.pair num).map _ _ (fun _ => rfl)
    exact wide.pair wide
  have cap : (Format.fixedList digest db).Exact := by
    rw [Format.fixedList,Format.fields_eq]
    exact dig.list
  have lanes {A : Type} {f : Format A} (last : f.Exact) (n : Nat) :=
    (said.frames (n-1)).pair (said.list.pair last).frame
  have fold (i : Nat) :
      (Format.fold (Format.number coin bits) (Format.fixedList digest db) S.m i).PreservesWidths := by
    unfold Format.fold
    apply PreservesWidths.map
    · exact (lanes cap _).pair (((num.pair said).frames 2).pair said.frame)
    rintro ⟨⟨head,tail,root⟩,samples,batch⟩
    simp [funext_iff,List.getD_eq_getElem?_getD,List.getElem?_append]
  have opening : (Format.opening coin bits digest db S.m).PreservesWidths := by
    have word : ((Format.number coin bits).fields bits (Format.width_number coin bits)).Exact := by
      rw [Format.fields_eq]
      exact num.list
    unfold Format.opening
    apply PreservesWidths.map
    · exact num.frame.pair (said.frame.pair
        ((Format.PreservesWidths.indexed fold _).pair (lanes word _)))
    rintro ⟨v,t,fs,head,tail,w⟩
    simp [List.getD_eq_getElem?_getD,List.getElem?_append]
  have front : (Format.front (Format.number coin bits) S).PreservesWidths := by
    have row := num.vector 64
    have pair := num.pair num
    dsimp only [Format.front,Format.zerocheck,Format.lincheck,Format.ringSwitch]
    repeat' first | apply PreservesWidths.map | apply PreservesWidths.pair | apply Exact.frames |
      apply Exact.frame | exact pair | exact row | exact row.pair row | exact num.vector 128 | exact fun _ => rfl
  have rep : (Format.repetition coin bits digest db S).PreservesWidths := by
    unfold Format.repetition
    apply PreservesWidths.map (front.pair opening)
    exact fun _ => rfl
  have q := (exact_queries digest db dw).frame
  unfold Format.session
  apply PreservesWidths.map (cap.frame.pair (rep.pair (rep.pair (q.pair q))))
  exact fun _ => rfl

end Constructions.FlockTyped
