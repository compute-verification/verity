import constructions.FlockTyped
import Definitions.Flock.Session

/-! The game's lincheck rounds are the fold of `update`, and the game's zerocheck is `zerocheckCheck`, of the messages
received and the coins drawn. -/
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

theorem bind_assoc {α β γ : Type} (g : Game α) (f : α → Game β) (h : β → Game γ) :
    (g.bind f).bind h = g.bind fun a => (f a).bind h := by
  induction g with
  | ret a => rfl
  | send M k ih => exact congrArg _ (funext ih)
  | coin C k ih => exact congrArg _ (funext ih)

/-! ## Lincheck -/

omit [Fintype F] [DecidableEq F] in
theorem lincheckRound_eq (claim : F) (q : F × F) (t : F) :
    q.2 * t ^ 2 + (claim + q.1 + q.1 + q.2) * t + (claim + q.1) = update claim q t := by
  simp only [update, pow_two]

omit [DecidableEq F] in
theorem lincheckRounds_eq (n : ℕ) (claim : F) :
    Model.lincheckRounds n claim =
      (exchange F n).map fun m => (m.2, Fin.foldl n (fun c i => update c (m.1 i) (m.2 i)) claim) := by
  induction n generalizing claim with
  | zero => rfl
  | succ n ih =>
    refine congrArg (Game.send (F × F)) (funext fun q => congrArg (Game.coin F) (funext fun t => ?_))
    change (Model.lincheckRounds n _).bind _ = ((exchange F n).bind _).bind _
    rw [ih, lincheckRound_eq, Game.map, bind_assoc, bind_assoc]
    refine congrArg _ (funext fun m => ?_)
    exact congrArg Game.ret (Prod.ext rfl (by simp only [Fin.foldl_succ, Fin.cons_zero, Fin.cons_succ]))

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
  let (o, lhs, rhs) := zerocheckCheck dot (· * ·) A.pinned (A.combW z) (A.lagΛ z) coins rows.1 rows.2 z m.1 m.2 v.1 v.2
  if lhs = rhs then some ⟨o.z, o.ρ, o.outer, o.a, o.b, o.c⟩ else none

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
  rfl

end Constructions.FlockTyped.InGame
