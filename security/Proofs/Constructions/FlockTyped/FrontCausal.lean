import Proofs.Constructions.FlockTyped.OpeningLevelsAgree

/-! **The first three phases' honest messages are fixed by the coins before them** (`front_agrees`): the zerocheck's
rows read its outer coins, its rounds the coins before each (`replyRounds_before`), a and b all of them; the
lincheck's rounds the same, its row its round coins; the ring switch's slices none of its own. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section
variable {X E : Type} (half : Nat → E → (Nat → E) → Nat → E)
  (message : (n : Nat) → (Fin n → X) → (Nat → E) → (Nat → E) → E × E)

/-- A round's message reads only the coins before it. -/
theorem sentRounds_before (n : Nat) (x : Fin n → X) (r r' : Fin n → E) (a b : Nat → E) (i : Fin n)
    (h : before r i = before r' i) : sentRounds half message n x r a b i = sentRounds half message n x r' a b i :=
  Option.some.inj ((replyRounds_before half message n x r a b i).symm.trans
    (h ▸ replyRounds_before half message n x r' a b i))

variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- The zerocheck's, from its tables. -/
theorem zerocheckFrom_before {n : Nat} (hats : E → Memo E × Memo E × Memo E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E)
    (ρ ρ' : Fin n → E) (i : Fin n) (h : before ρ i = before ρ' i) :
    (zerocheckFrom hats nodes x z ρ).2.2.1 i = (zerocheckFrom hats nodes x z ρ').2.2.1 i := by
  have run := zerocheckFrom_eq hats _ _ _ (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) nodes x z
  rw [run ρ, run ρ']
  exact sentRounds_before (fun _ => halveLow) zerocheckMessageAt n x ρ ρ' _ _ i h

omit [OfNat E 1] in
/-- The lincheck's, from its tables. -/
theorem lincheckTables_before {n : Nat} (r r' : Fin n → E) (c z : Nat → E) (i : Fin n) (h : before r i = before r' i) :
    (lincheckTables r c z).1 i = (lincheckTables r' c z).1 i := by
  rw [lincheckTables_eq, lincheckTables_eq]
  exact sentRounds_before lincheckHalve lincheckMessageAt n _ r r' c z i h

end

section
variable {E : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

local notation "num" => Format.number coin numberBits

theorem vector_inj {n : Nat} {v v' : Fin n → E} (h : (Format.vector num n).write v = (Format.vector num n).write v') :
    v = v' :=
  Reads.inj (reads_next_vector _ (reads_number coin numberBits long back) n v)
    (reads_next_vector _ (reads_number coin numberBits long back) n v') h

theorem numbers_inj {n : Nat} {v v' : Fin n → E}
    (h : List.ofFn (fun i => (num).write (v i)) = List.ofFn fun i => (num).write (v' i)) : v = v' :=
  funext fun i => number_inj coin numberBits long back (by simpa using congrArg (fun l => l[i.val]?) h)

end

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)

/-- **The honest front follows the coins**, on any table and link claims. -/
theorem front_follows (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) :
    (frontPhase coin numberBits S).Follows (c.zerocheck, c.lincheck, c.ringSwitch)
      (c'.zerocheck, c'.lincheck, c'.ringSwitch) (honestFront lagrange skip pinned packing S z links c).2
      (honestFront lagrange skip pinned packing S z links c').2 := by
  obtain ⟨⟨o, x, ρ⟩, ⟨α, β, t, r⟩, s, _⟩ := c
  obtain ⟨⟨o', x', ρ'⟩, ⟨α', β', t', r'⟩, s', _⟩ := c'
  simp only [phase, true_and, and_true, true_implies, implies_true]
  refine ⟨?_, fun e => ⟨?_, fun e' _ _ => ?_⟩⟩
  · rintro rfl
    refine ⟨rfl, ?_⟩
    rintro rfl
    refine ⟨fun i h => ?_, ?_⟩
    · simp only [honestFront, zerocheck]; exact zerocheckFrom_before _ _ _ _ ρ ρ' i h
    · rintro rfl; rfl
  · obtain ⟨⟩ := e
    rintro rfl rfl
    refine ⟨fun i h => ?_, ?_⟩
    · simp only [honestFront, lincheck]; exact lincheckTables_before r r' _ _ i h
    · rintro rfl; rfl
  · obtain ⟨⟩ := e; obtain ⟨⟩ := e'; rfl

include long back

/-- **The first three phases agree**, on any table and link claims. -/
theorem front_agrees (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) :
    let msgs := fun c : RepetitionCoins E S =>
      let f := honestFront lagrange skip pinned packing S z links c
      frontMessages coin numberBits S f.2.1 f.2.2.1 f.2.2.2
    Agrees (frontTurns S numberBits) (frontDraws coin numberBits c) (frontDraws coin numberBits c') (msgs c) (msgs c') :=
  Phase.agrees _ (front_backs coin numberBits long back S) (front_fits ..) (front_fits ..)
    (front_shaped ..) (front_shaped ..) (front_follows coin numberBits lagrange skip pinned packing S z links c c')

omit long back in
/-- **`FrontCausal`**, on codecs that write numbers of their width and read them back. -/
theorem front_causal : FrontCausal (coin := coin) (numberBits := numberBits) (lagrange := lagrange) (skip := skip)
    (pinned := pinned) (packing := packing) :=
  fun S z links long back => causal_of_agrees fun c c' _ _ =>
    front_agrees coin numberBits long back lagrange skip pinned packing S z links c c'

end

end Constructions.FlockTyped
