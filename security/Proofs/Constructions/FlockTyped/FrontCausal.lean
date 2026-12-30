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
    (lincheckTables r c z).2.1 i = (lincheckTables r' c z).2.1 i := by
  rw [lincheckTables_eq, lincheckTables_eq]
  exact sentRounds_before lincheckHalve lincheckMessage n _ r r' c z i h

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

theorem vector7_inj {n : Nat} {v v' : Fin n → Fin 7 → E}
    (h : List.ofFn (fun i => (Format.vector num 7).write (v i)) = List.ofFn fun i => (Format.vector num 7).write (v' i)) :
    v = v' :=
  funext fun i => vector_inj coin numberBits long back (by
    simpa using congrArg (fun l => l[i.val]?) h)

theorem numbers_inj {n : Nat} {v v' : Fin n → E}
    (h : List.ofFn (fun i => (num).write (v i)) = List.ofFn fun i => (num).write (v' i)) : v = v' :=
  funext fun i => number_inj coin numberBits long back (by simpa using congrArg (fun l => l[i.val]?) h)

end

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
include long back

local notation "num" => Format.number coin numberBits

/-- **The first three phases agree**, on any table and link claims. -/
theorem front_agrees (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) :
    let msgs := fun c : RepetitionCoins E S =>
      frontMessages coin numberBits S (zerocheck lagrange skip pinned S z c.zerocheck).2
        (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1 c.lincheck).2
        (ringSwitch packing S z (gather (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1
          c.lincheck).1 ((zerocheck lagrange skip pinned S z c.zerocheck).1.cClaim lagrange) links) c.ringSwitch).2
    Agrees (frontTurns S numberBits) (frontDraws coin numberBits c) (frontDraws coin numberBits c') (msgs c) (msgs c') := by
  intro msgs
  obtain ⟨⟨outer, zc, ρ⟩, ⟨α, β, last, lr⟩, rc, op⟩ := c
  obtain ⟨⟨outer', zc', ρ'⟩, ⟨α', β', last', lr'⟩, rc', op'⟩ := c'
  simp only [msgs, frontTurns, frontDraws, frontMessages, List.append_assoc]
  refine agrees_append rfl rfl rfl rfl ?_ fun e => ?_
  · refine agrees_draw fun e => ?_
    obtain rfl := vector_inj coin numberBits long back e
    exact agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)
  simp only [List.cons.injEq] at e
  obtain ⟨e₁, e₂, -⟩ := e
  obtain rfl := vector_inj coin numberBits long back e₁
  obtain rfl := number_inj coin numberBits long back e₂
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      ρ ρ' _ _ fun i h => congrArg ((num).pair num).write
        (by simp only [zerocheck]; exact zerocheckFrom_before _ _ _ _ ρ ρ' i h)) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_append rfl rfl rfl rfl
    (agrees_send rfl (agrees_draw fun _ => agrees_draw fun _ => agrees_nil _ _ _)) fun e => ?_
  simp only [List.cons.injEq] at e
  obtain ⟨e₁, e₂, -⟩ := e
  obtain rfl := number_inj coin numberBits long back e₁
  obtain rfl := number_inj coin numberBits long back e₂
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      lr lr' _ _ fun i h => congrArg ((num).pair num).write
        (by simp only [lincheck]; exact lincheckTables_before lr lr' _ _ i h)) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_append rfl rfl rfl rfl (agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)) fun e => ?_
  simp only [List.cons.injEq] at e
  obtain rfl := number_inj coin numberBits long back e.1
  exact agrees_rfl _ _ _ _

omit long back in
/-- **`FrontCausal`**, on codecs that write numbers of their width and read them back. -/
theorem front_causal : FrontCausal (coin := coin) (numberBits := numberBits) (lagrange := lagrange) (skip := skip)
    (pinned := pinned) (packing := packing) :=
  fun S z links long back => causal_of_agrees fun c c' _ _ =>
    front_agrees coin numberBits long back lagrange skip pinned packing S z links c c'

end

end Constructions.FlockTyped
