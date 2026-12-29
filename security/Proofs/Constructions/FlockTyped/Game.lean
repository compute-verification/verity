import constructions.FlockTyped
import Definitions.Flock.Session

/-! The game's two sumchecks are `lincheck` and `zerocheck` of the messages received and the coins drawn. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.InGame
open FlockSoundness FlockSoundness.Game FlockSoundness.Model

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K]

/-- The rounds' messages and coins: a pair is received, then a coin is drawn. -/
def exchange (F : Type) [Fintype F] [Nonempty F] : (n : ℕ) → Game ((Fin n → F × F) × (Fin n → F))
  | 0 => pure (Fin.elim0, Fin.elim0)
  | n + 1 => do
      let q ← recv (F × F)
      let r ← draw F
      let (qs, rs) ← exchange F n
      pure (Fin.cons q qs, Fin.cons r rs)

def dot (w a : Fin 64 → F) : F := ∑ i, w i * a i

def equal (x y : F) : Option Unit := if x = y then some () else none

theorem bind_assoc {α β γ : Type} (g : Game α) (f : α → Game β) (h : β → Game γ) :
    (g.bind f).bind h = g.bind fun a => (f a).bind h := by
  induction g with
  | ret a => rfl
  | send M k ih => exact congrArg _ (funext ih)
  | coin C k ih => exact congrArg _ (funext ih)

omit [Field F] [Fintype F] in
theorem checked {β γ : Type} (x y : F) (f : Unit → β) (g : β → γ) :
    (f <$> equal x y).map g = if x = y then some (g (f ())) else none := by
  unfold equal
  split <;> rfl

/-! ## Lincheck -/

omit [Fintype F] [DecidableEq F] in
theorem lincheckRound_eq (claim : F) (q : F × F) (t : F) :
    q.2 * t ^ 2 + (claim + q.1 + q.1 + q.2) * t + (claim + q.1) = lincheckRound claim q t := by
  simp only [lincheckRound, pow_two]

omit [DecidableEq F] in
theorem lincheckRounds_eq (n : ℕ) (claim : F) :
    Model.lincheckRounds n claim = (exchange F n).map fun m => (m.2, lincheckRounds claim m.1 m.2) := by
  induction n generalizing claim with
  | zero => rfl
  | succ n ih =>
    refine congrArg (Game.send (F × F)) (funext fun q => congrArg (Game.coin F) (funext fun t => ?_))
    change (Model.lincheckRounds n _).bind _ = ((exchange F n).bind _).bind _
    rw [ih, lincheckRound_eq, Game.map, bind_assoc, bind_assoc]
    refine congrArg _ (funext fun m => ?_)
    exact congrArg Game.ret (Prod.ext rfl (lincheckRounds_succ claim (Fin.cons q m.1) (Fin.cons t m.2)).symm)

/-- The circuit's combined columns at α and β, folded at the rounds' coins. -/
def circuit (A : Arith F K) (S : Statement) (zc : ZcOut F S.m) (α β : F) (r : Fin (S.kLog - 6) → F) : Fin 64 → F :=
  fun s => foldAll (List.ofFn r) (2 ^ S.kLog)
    (comb A S zc.z α β fun j => zc.ρ ⟨j.val, by have := S.hk; omega⟩) s

/-- The lincheck of one execution. -/
def linchecked (A : Arith F K) (S : Statement) (zc : ZcOut F S.m) (α β : F)
    (m : (Fin (S.kLog - 6) → F × F) × (Fin (S.kLog - 6) → F)) (u : Fin 64 → F) (s : F) : Option (Model.Claim F S.m) :=
  (lincheck dot equal (circuit A S zc) A.lagS zc.va zc.vb zc.ρ α β m.1 m.2 u s).map
    fun o => ⟨o.1.value, o.1.skip, o.1.point⟩

theorem lincheck_eq (A : Arith F K) (S : Statement) (zc : ZcOut F S.m) :
    Model.lincheck A S zc = (do
      let α ← draw F
      let β ← draw F
      let m ← exchange F (S.kLog - 6)
      let u ← recv (Fin 64 → F)
      let s ← draw F
      pure (linchecked A S zc α β m u s)) := by
  refine congrArg (Game.coin F) (funext fun α => congrArg (Game.coin F) (funext fun β => ?_))
  change (Model.lincheckRounds _ _).bind _ = (exchange F _).bind _
  rw [lincheckRounds_eq, Game.map, bind_assoc]
  refine congrArg _ (funext fun m => congrArg (Game.send _) (funext fun u => congrArg (Game.coin F) (funext fun s => ?_)))
  refine congrArg Game.ret ?_
  rw [mul_comm α]
  unfold linchecked lincheck batch
  simp only [checked]
  rfl

/-! ## Zerocheck -/

omit [Fintype F] [DecidableEq F] in
theorem zerocheckRound_eq (x claim : F) (g : F × F) (ρ : F) :
    residualStep x claim g.1 g.2 ρ = zerocheckRound x claim g ρ := by
  simp only [residualStep, zerocheckRound]
  ring

omit [DecidableEq F] in
theorem zerocheckRounds_eq (n : ℕ) (x : Fin n → F) (claim : F) :
    residualRounds n x claim = (exchange F n).map fun m => (m.2, zerocheckRounds x claim m.1 m.2) := by
  induction n generalizing claim with
  | zero => rfl
  | succ n ih =>
    refine congrArg (Game.send (F × F)) (funext fun g => congrArg (Game.coin F) (funext fun ρ => ?_))
    change (residualRounds n _ _).bind _ = ((exchange F n).bind _).bind _
    rw [ih, zerocheckRound_eq, Game.map, bind_assoc, bind_assoc]
    refine congrArg _ (funext fun m => ?_)
    exact congrArg Game.ret (Prod.ext rfl (zerocheckRounds_succ x claim (Fin.cons g m.1) (Fin.cons ρ m.2)).symm)

/-- The zerocheck of one execution. -/
def zerochecked (A : Arith F K) (n : ℕ) (coins : Fin (n - 13) → F) (rows : (Fin 64 → F) × (Fin 64 → F)) (z : F)
    (m : (Fin (n - 6) → F × F) × (Fin (n - 6) → F)) (v : F × F) : Option (ZcOut F n) :=
  (zerocheck dot (· * ·) equal A.pinned A.combW A.lagΛ coins rows.1 rows.2 z m.1 m.2 v.1 v.2).map
    fun o => ⟨o.1.z, o.1.ρ, o.1.outer, o.1.a, o.1.b, o.1.c⟩

theorem zerocheck_eq (A : Arith F K) (n : ℕ) :
    Model.zerocheck A n = (do
      let _ ← draw (Fin 6 → F)
      let coins ← draw (Fin (n - 13) → F)
      let rows ← recv ((Fin 64 → F) × (Fin 64 → F))
      let z ← draw F
      let m ← exchange F (n - 6)
      let v ← recv (F × F)
      pure (zerochecked A n coins rows z m v)) := by
  refine congrArg (Game.coin _) (funext fun _ => congrArg (Game.coin _) (funext fun coins =>
    congrArg (Game.send _) (funext fun rows => congrArg (Game.coin F) (funext fun z => ?_))))
  change (residualRounds _ _ _).bind _ = (exchange F _).bind _
  rw [zerocheckRounds_eq, Game.map, bind_assoc]
  refine congrArg _ (funext fun m => congrArg (Game.send _) (funext fun v => congrArg Game.ret ?_))
  unfold zerochecked zerocheck
  simp only [checked]
  rfl

end Constructions.FlockTyped.InGame
