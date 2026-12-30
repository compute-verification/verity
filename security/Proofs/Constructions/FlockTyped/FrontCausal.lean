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

theorem numbers_inj {n : Nat} {v v' : Fin n → E}
    (h : List.ofFn (fun i => (num).write (v i)) = List.ofFn fun i => (num).write (v' i)) : v = v' :=
  funext fun i => number_inj coin numberBits long back (by simpa using congrArg (fun l => l[i.val]?) h)

/-- **The first three phases agree**, whatever writes them, where each message reads only the coins before it: the rows
the outer coins, a round the coins before it, the lincheck's row every coin but its last, the slices none of their own. -/
theorem front_agrees_of (S : Constraints) (z : ZerocheckCoins E S → ZerocheckResponse E S)
    (l : ZerocheckCoins E S → LincheckCoins E S → LincheckResponse E S)
    (s : ZerocheckCoins E S → LincheckCoins E S → RingSwitchCoins E S → RingSwitchResponse E S)
    (rows : ∀ o x x' ρ ρ', ((z ⟨o, x, ρ⟩).rowAB, (z ⟨o, x, ρ⟩).rowC) = ((z ⟨o, x', ρ'⟩).rowAB, (z ⟨o, x', ρ'⟩).rowC))
    (rounds : ∀ o x ρ ρ' (i : Fin (S.m - 6)), before ρ i = before ρ' i → (z ⟨o, x, ρ⟩).rounds i = (z ⟨o, x, ρ'⟩).rounds i)
    (folds : ∀ c α β t t' r r' (i : Fin (S.kLog - 6)), before r i = before r' i → (l c ⟨α, β, t, r⟩).rounds i = (l c ⟨α, β, t', r'⟩).rounds i)
    (row : ∀ c α β t t' r, (l c ⟨α, β, t, r⟩).row = (l c ⟨α, β, t', r⟩).row)
    (slices : ∀ c c' r r', (s c c' r).slices = (s c c' r').slices) (c c' : RepetitionCoins E S) :
    let msgs := fun c : RepetitionCoins E S => frontMessages coin numberBits S (z c.zerocheck)
      (l c.zerocheck c.lincheck) (s c.zerocheck c.lincheck c.ringSwitch)
    Agrees (frontTurns S numberBits) (frontDraws coin numberBits c) (frontDraws coin numberBits c') (msgs c) (msgs c') := by
  intro msgs
  obtain ⟨⟨outer, zc, ρ⟩, ⟨α, β, last, lr⟩, rc, op⟩ := c
  obtain ⟨⟨outer', zc', ρ'⟩, ⟨α', β', last', lr'⟩, rc', op'⟩ := c'
  dsimp only [msgs, frontTurns, frontDraws, frontMessages, frontPhase, phase]
  simp only [Phase.flatten_ofFn_single]
  refine agrees_draw fun e => ?_
  obtain rfl := vector_inj coin numberBits long back e
  refine agrees_send (congrArg _ (rows ..)) (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      ρ ρ' _ _ fun i h => congrArg ((num).pair num).write (rounds _ _ _ _ i h)) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_append (by simp [drawCount_rounds]) (by simp [drawCount_rounds]) (by simp [sendCount_rounds])
    (by simp [sendCount_rounds]) (agrees_rounds (num).write (fun _ _ => number_inj coin numberBits long back) numberBits
      lr lr' _ _ fun i h => congrArg ((num).pair num).write (folds _ _ _ _ _ _ _ i h)) fun e => ?_
  obtain rfl := numbers_inj coin numberBits long back e
  refine agrees_send (congrArg _ (row ..)) (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  rw [slices _ _ rc rc']
  exact agrees_rfl _ _ _ _

end

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (lagrange : E → Fin 64 → E) (skip : SkipDomain E)
  (pinned : Fin 7 → E) (S : Constraints) (z : Table S)

/-- The honest zerocheck's round reads only the coins before it. -/
theorem zerocheck_before (o : Fin (S.m - 13) → E) (x : E) (ρ ρ' : Fin (S.m - 6) → E) (i : Fin (S.m - 6))
    (h : before ρ i = before ρ' i) : (zerocheck lagrange skip pinned S z ⟨o, x, ρ⟩).2.rounds i =
      (zerocheck lagrange skip pinned S z ⟨o, x, ρ'⟩).2.rounds i := by
  simp only [zerocheck]; exact zerocheckFrom_before _ _ _ _ ρ ρ' i h

/-- The honest lincheck's. -/
theorem lincheck_before (ev : Evaluations E E S) (α β t t' : E) (r r' : Fin (S.kLog - 6) → E) (i : Fin (S.kLog - 6))
    (h : before r i = before r' i) : (lincheck lagrange S z ev ⟨α, β, t, r⟩).2.rounds i =
      (lincheck lagrange S z ev ⟨α, β, t', r'⟩).2.rounds i := by
  simp only [lincheck]; exact lincheckTables_before r r' _ _ i h

end

section
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
include long back

/-- **The first three phases agree**, on any table and link claims. -/
theorem front_agrees (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c c' : RepetitionCoins E S) :
    let msgs := fun c : RepetitionCoins E S =>
      frontMessages coin numberBits S (zerocheck lagrange skip pinned S z c.zerocheck).2
        (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1 c.lincheck).2
        (ringSwitch packing S z (gather (lincheck lagrange S z (zerocheck lagrange skip pinned S z c.zerocheck).1
          c.lincheck).1 ((zerocheck lagrange skip pinned S z c.zerocheck).1.cClaim lagrange) links) c.ringSwitch).2
    Agrees (frontTurns S numberBits) (frontDraws coin numberBits c) (frontDraws coin numberBits c') (msgs c) (msgs c') :=
  front_agrees_of coin numberBits long back S (fun c => (zerocheck lagrange skip pinned S z c).2)
    (fun c c' => (lincheck lagrange S z (zerocheck lagrange skip pinned S z c).1 c').2)
    (fun c c' r => (ringSwitch packing S z (gather (lincheck lagrange S z (zerocheck lagrange skip pinned S z c).1 c').1
      ((zerocheck lagrange skip pinned S z c).1.cClaim lagrange) links) r).2)
    (fun _ _ _ _ _ => rfl) (zerocheck_before lagrange skip pinned S z)
    (fun _ => lincheck_before lagrange S z _) (fun _ _ _ _ _ _ => rfl) (fun _ _ _ _ => rfl) c c'

omit long back in
/-- **`FrontCausal`**, on codecs that write numbers of their width and read them back. -/
theorem front_causal : FrontCausal (coin := coin) (numberBits := numberBits) (lagrange := lagrange) (skip := skip)
    (pinned := pinned) (packing := packing) :=
  fun S z links long back => causal_of_agrees fun c c' _ _ =>
    front_agrees coin numberBits long back lagrange skip pinned packing S z links c c'

end

end Constructions.FlockTyped
