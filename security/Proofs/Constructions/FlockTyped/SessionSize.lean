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
theorem sessionPhase_exact (S : Constraints) : (sessionPhase coin bits digest db S).Exact := by
  have num : (Format.number coin bits).Exact := Format.exact_fixed coin bits width
  have dig := Format.exact_fixed digest db dw
  have said : (Format.number coin bits).said.Exact := by
    have wide : (Format.number coin bits).wide.Exact := (num.pair num).map _ _ (fun _ => rfl)
    exact wide.pair wide
  have rep : (repetitionPhase coin bits digest db S).Exact := by
    simp only [repetitionPhase,frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,openingPhase,
      foldPhase,lastPhase,lanesPhase,closePhase,samplePhase,Phase.rounds,Phase.Exact,
      Format.fixedList,Format.fields_eq,true_and,and_true]
    repeat' first | exact num | exact dig | exact said | apply Format.Exact.vector |
      apply Format.Exact.pair | apply Format.Exact.list | apply And.intro | intro
  have q := exact_queries digest db dw
  simp only [sessionPhase,twicePhase,Phase.Exact,Format.fixedList,Format.fields_eq]
  exact ⟨dig.list,trivial,rep,rep,q,q⟩

end Constructions.FlockTyped
