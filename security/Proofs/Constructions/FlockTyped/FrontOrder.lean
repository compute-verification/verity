import Proofs.Constructions.FlockTyped.PhaseLaw

/-! The front's messages and draws in order and read back: `Phase`'s laws at `frontPhase`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

variable {E : Type} (coin : Codec E) (numberBits : Nat) {S : Constraints}

local notation "num" => Format.number coin numberBits

theorem front_inOrder (S : Constraints) : (frontPhase coin numberBits S).InOrder :=
  .via (.append (.draw _ _) <| .append (.send _) <| .append (.draw _ _) <| .append (.rounds _ _ _ _) <|
    .append (.send _) <| .append (.draw _ _) <| .append (.draw _ _) <| .append (.rounds _ _ _ _) <|
    .append (.send _) <| .append (.draw _ _) <| .append (.rounds _ _ _ _) <| .draw _ _) _ _ fun _ => rfl

theorem front_shaped (r : ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S) :
    (frontPhase coin numberBits S).shaped r := by
  simp [frontPhase, phase]

theorem front_fits (c : ZerocheckCoins E S × LincheckCoins E S × RingSwitchCoins E S) :
    (frontPhase coin numberBits S).fits c := by
  simp [frontPhase, phase]

/-- The front's sends and draws are as many whatever the number's width. -/
theorem frontTurns_counts (S : Constraints) (bits bits' : Nat) :
    sendCount (frontTurns S bits) = sendCount (frontTurns S bits') ∧
      drawCount (frontTurns S bits) = drawCount (frontTurns S bits') := by
  constructor <;>
    simp [frontTurns, frontPhase, Phase.via, Phase.append, Phase.each, Phase.rounds, Phase.send, Phase.draw, sendCount,
      drawCount, Move.isDraw, List.countP_append, List.countP_flatten, List.countP_cons]

theorem length_frontMessages (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S)
    (rs : RingSwitchResponse E S) (bits : Nat) :
    (frontMessages coin numberBits S z l rs).length = sendCount (frontTurns S bits) :=
  ((front_inOrder coin numberBits S).sent _ (front_shaped ..)).trans (frontTurns_counts S numberBits bits).1

theorem length_frontDraws (S : Constraints) (c : RepetitionCoins E S) (bits : Nat) :
    (frontDraws coin numberBits c).length = drawCount (frontTurns S bits) :=
  ((front_inOrder coin numberBits S).drawn _ (front_fits ..)).trans (frontTurns_counts S numberBits bits).2

theorem takes_readFront (S : Constraints) : Takes (readFront coin numberBits S) (sendCount (frontTurns S numberBits)) :=
  (front_inOrder coin numberBits S).takes

section back
variable (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

theorem front_readsBack (S : Constraints) : (frontPhase coin numberBits S).ReadsBack := by
  have rn := reads_number coin numberBits long back
  have ln := length_number coin numberBits long
  have vec := fun n => reads_next_vector _ rn n
  have lv := length_vector coin numberBits long
  have rp := fun p : E × E => reads_pair (rn p.1) (rn p.2)
  have rows := fun p : (Fin 64 → E) × (Fin 64 → E) => reads_pair (vec 64 p.1) (vec 64 p.2)
  exact .via (.append (.draw (vec _) (lv _)) <| .append (.send rows) <| .append (.draw rn ln) <|
    .append (.rounds _ rp rn ln) <| .append (.send rp) <| .append (.draw rn ln) <| .append (.draw rn ln) <|
    .append (.rounds _ rp rn ln) <| .append (.send (vec 64)) <| .append (.draw rn ln) <|
    .append (.rounds _ (vec 128) (vec 7) (lv 7)) <| .draw (vec _) (lv _)) _ _ _ _

theorem replied_front (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S) (rs : RingSwitchResponse E S) :
    Replied (readFront coin numberBits S) (frontMessages coin numberBits S z l rs) (z, l, rs) :=
  (front_readsBack coin numberBits long back S).reply _ (front_shaped ..)

theorem reads_front (S : Constraints) (c : RepetitionCoins E S) :
    Reads (readFrontCoins coin numberBits S) (frontDraws coin numberBits c).flatten
      (c.zerocheck, c.lincheck, c.ringSwitch) :=
  (front_readsBack coin numberBits long back S).coins _ (front_fits ..)

theorem frontDraws_widths (S : Constraints) (c : RepetitionCoins E S) :
    (frontDraws coin numberBits c).map List.length = drawWidths (frontTurns S numberBits) :=
  (front_readsBack coin numberBits long back S).widths _ (front_fits ..)

end back

end Constructions.FlockTyped
