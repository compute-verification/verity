import Proofs.Constructions.FlockTyped.CausalTurns

/-! The front's messages and draws in order and read back: `Phase`'s laws at `frontPhase`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E : Type} (coin : Codec E) (numberBits : Nat) {S : Constraints}

local notation "num" => Format.number coin numberBits

theorem front_shaped (r : ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S) :
    (frontPhase coin numberBits S).Shaped r := by simp [phase]

theorem front_fits (c : ZerocheckCoins E S × LincheckCoins E S × RingSwitchCoins E S) :
    (frontPhase coin numberBits S).Fits c := by simp [phase]

/-- The front's sends and draws are as many whatever the number's width. -/
theorem frontTurns_counts (S : Constraints) (bits bits' : Nat) :
    sendCount (frontTurns S bits) = sendCount (frontTurns S bits') ∧
      drawCount (frontTurns S bits) = drawCount (frontTurns S bits') := by
  constructor <;> simp only [frontTurns, phase, sendCount_append, sendCount_send, sendCount_draw,
    sendCount_rounds, drawCount_append, drawCount_send, drawCount_draw, drawCount_rounds]

theorem length_frontMessages (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S)
    (rs : RingSwitchResponse E S) (bits : Nat) :
    (frontMessages coin numberBits S z l rs).length = sendCount (frontTurns S bits) :=
  (Phase.length_messages _ _ (front_shaped ..)).trans (frontTurns_counts S numberBits bits).1

theorem length_frontDraws (S : Constraints) (c : RepetitionCoins E S) (bits : Nat) :
    (frontDraws coin numberBits c).length = drawCount (frontTurns S bits) :=
  (Phase.length_draws _ _ (front_fits ..)).trans (frontTurns_counts S numberBits bits).2

section back
variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem front_backs (S : Constraints) : (frontPhase coin numberBits S).Backs True := by
  have n := reads_number coin numberBits long back
  simp [phase, n, fun k => reads_next_vector _ n k, reads_pair, length_number coin numberBits long,
    length_vector coin numberBits long]

theorem replied_front (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S)
    (rs : RingSwitchResponse E S) :
    Replied (readFront coin numberBits S) (frontMessages coin numberBits S z l rs) (z, l, rs) :=
  Phase.replied _ (front_backs coin numberBits long back S) _ (front_shaped ..)

theorem reads_front (S : Constraints) (c : RepetitionCoins E S) :
    Reads (readFrontCoins coin numberBits S) (frontDraws coin numberBits c).flatten
      (c.zerocheck, c.lincheck, c.ringSwitch) :=
  Phase.drawn _ (front_backs coin numberBits long back S) _ (front_fits ..)

theorem frontDraws_widths (S : Constraints) (c : RepetitionCoins E S) :
    (frontDraws coin numberBits c).map List.length = drawWidths (frontTurns S numberBits) :=
  Phase.widths _ (front_backs coin numberBits long back S) _ (front_fits ..)

end back

end Constructions.FlockTyped
