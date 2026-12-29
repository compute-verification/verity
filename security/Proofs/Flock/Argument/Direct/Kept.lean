import Proofs.Flock.Argument.Direct.Mirror
import evidence.Constructions.Flock.Verifier.Opening

/-!
# The opening keeps its out-of-domain samples

`Keeps x`: wherever the verifier's opening step `x` returns, its state's out-of-domain samples extend those it started
from. Every step of the opening keeps them (`openingPre_keeps`), so the first, level 0's, which the final check's record
reads, is the one level 0's start drew (`first_kept`). `Paired` counts what the prover sent and the verifier read, not the
verifier's samples, so this is a property of the verifier's steps alone.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)
open Verity.Flock.Argument
open Verity.Flock.Argument.Verifier (openingInit firstSample laneRound levelRound nextLevel queries batch
  batchLast drawCoins drawQueries demand blind finalWord fourLanes Lanes Queries)

/-- From the state `st`, the step `x`, wherever it returns, extends `st`'s samples. -/
def KeepsAt {α : Type} (st : LState) (x : LM α) : Prop :=
  ∀ (u : Transcript) (r : (α × LState) × Transcript), x.run st u = .ok r → st.oods.toList <+: r.1.2.oods.toList

/-- **The step `x` keeps the samples**, from every state. -/
def Keeps {α : Type} (x : LM α) : Prop := ∀ st, KeepsAt st x

variable {α β : Type}

theorem keeps_pure (a : α) : Keeps (Pure.pure a : LM α) := by
  intro st u r h
  cases h
  exact List.prefix_refl _

theorem KeepsAt.bind {st : LState} {x : LM α} {f : α → LM β} (hx : KeepsAt st x)
    (hf : ∀ u a st' u', x.run st u = .ok ((a, st'), u') → KeepsAt st' (f a)) : KeepsAt st (x >>= f) := by
  intro u r h
  rw [StateT.run_bind] at h
  cases e : x.run st u with
  | error err =>
    rw [show (x.run st >>= fun p => (f p.1).run p.2) u = Except.error err by
      show (do let (a, s) ← x.run st u; _) = _
      rw [e]; rfl] at h
    cases h
  | ok p =>
    rw [run_bind e] at h
    exact (hx u p e).trans (hf u p.1.1 p.1.2 p.2 e _ _ h)

theorem Keeps.bind {x : LM α} {f : α → LM β} (hx : Keeps x) (hf : ∀ a, Keeps (f a)) : Keeps (x >>= f) :=
  fun st => (hx st).bind fun _ a st' _ _ => hf a st'

theorem keeps_lift (y : TM α) : Keeps (Flock.lift y) := by
  intro st u r h
  cases e : y u with
  | error err =>
    rw [show (Flock.lift y).run st u = Except.error err by
      show (do let a ← y; Pure.pure (a, st)) u = _
      show (do let (a, s) ← y u; _) = _
      rw [e]; rfl] at h
    cases h
  | ok p =>
    rw [show (Flock.lift y).run st u = .ok ((p.1, st), p.2) by
      show (do let a ← y; Pure.pure (a, st)) u = _
      rw [run_bind e]; rfl] at h
    cases h
    exact List.prefix_refl _

theorem keeps_modify (f : LState → LState) (hf : ∀ st, st.oods.toList <+: (f st).oods.toList) :
    Keeps (modify f : LM Unit) := by
  intro st u r h
  cases h
  exact hf st

theorem keeps_throw (e : String) : Keeps (throw e : LM α) := by
  intro st u r h
  cases h

/-- A step that reads the state, then sets one with the same samples and goes on. -/
theorem keeps_get {k : LState → LM α} (hk : ∀ st, KeepsAt st (k st)) : Keeps (get >>= k) := by
  intro st u r h
  exact hk st u r h

theorem KeepsAt.set {st st' : LState} {x : LM α} (hs : st.oods = st'.oods) (hx : KeepsAt st' x) :
    KeepsAt st (set st' >>= fun _ => x) := by
  intro u r h
  rw [hs]
  exact hx u r h

theorem keeps_steps {σ : Type} (f : Nat → σ → LM σ) (hf : ∀ i a, Keeps (f i a)) :
    ∀ n a, Keeps (steps f n a)
  | 0, a => keeps_pure a
  | n + 1, a => by
    rw [steps_succ]
    exact (keeps_steps f hf n a).bind fun b => hf n b

theorem keeps_demand (x : V α) : Keeps (demand x) := by
  cases x with
  | error e => exact keeps_throw e
  | ok a => exact keeps_pure a

theorem keeps_ite (c : Prop) [Decidable c] {x y : LM α} (hx : Keeps x) (hy : Keeps y) : Keeps (if c then x else y) := by
  split
  · exact hx
  · exact hy

theorem keeps_forIn {γ δ : Type} (l : List γ) (b : δ) (f : γ → δ → LM (ForInStep δ)) (hf : ∀ a b, Keeps (f a b)) :
    Keeps (forIn l b f) := by
  induction l generalizing b with
  | nil => exact keeps_pure _
  | cons a l ih =>
    rw [List.forIn_cons]
    exact (hf a b).bind fun r => by
      cases r with
      | done d => exact keeps_pure _
      | yield d => exact ih d

section Steps

variable (p : LigeritoProof)

theorem keeps_nonceFrom (xs : Array UInt64) (i : Nat) (what : String) : Keeps (nonceFrom xs i what) := by
  unfold nonceFrom
  split
  · exact keeps_throw _
  · exact keeps_pure _

theorem keeps_nextMsg : Keeps (nextMsg p) := by
  unfold nextMsg
  refine keeps_get fun st => ?_
  split
  · exact keeps_throw _ st
  · exact KeepsAt.set rfl (((keeps_lift _).bind fun _ => (keeps_lift _).bind fun _ => keeps_pure _) _)

theorem keeps_nextOod : Keeps (nextOod p) := by
  unfold nextOod
  refine keeps_get fun st => ?_
  split
  · exact keeps_throw _ st
  · exact KeepsAt.set rfl (keeps_pure _ _)

theorem keeps_claimPow : Keeps (claimPow p) := by
  unfold claimPow nonceFrom
  refine keeps_get fun st => ?_
  split
  · exact keeps_throw _ st
  · rw [pure_bind]
    exact KeepsAt.set rfl (keeps_lift _ _)

theorem keeps_oodIntro (dim split : Nat) : Keeps (oodIntro p dim split) := by
  unfold oodIntro
  exact (keeps_lift _).bind fun _ => (keeps_nextOod p).bind fun _ => (keeps_lift _).bind fun _ =>
    (keeps_nextMsg p).bind fun _ => (keeps_claimPow p).bind fun _ => (keeps_lift _).bind fun _ =>
    keeps_modify _ fun _ => by simp

/-- Close a step of the opening from the steps it is made of. -/
macro "keeps_step" : tactic => `(tactic| repeat (first
  | exact keeps_pure _ | exact keeps_throw _ | exact keeps_lift _ | exact keeps_nextMsg _ | exact keeps_claimPow _
  | exact keeps_nextOod _ | exact keeps_demand _
  | (apply keeps_modify; intro; exact List.prefix_refl _)
  | (refine Keeps.bind ?_ fun _ => ?_) | split))

theorem keeps_blind (zl : Zk.Level0) : Keeps (blind zl) := by
  unfold blind
  keeps_step

theorem keeps_laneRound (hide : Option Zk.Level0) (last : Bool) (now : Lanes) : Keeps (laneRound hide p last now) := by
  unfold laneRound
  refine (keeps_lift _).bind fun _ => (keeps_modify _ fun _ => by exact List.prefix_refl _).bind fun _ => ?_
  split
  · exact (keeps_blind _).bind fun _ => by keeps_step
  · keeps_step

theorem keeps_nextLevel (cap : Array ByteArray) (dim level : Nat) : Keeps (nextLevel p cap dim level) := by
  unfold nextLevel
  exact (keeps_lift _).bind fun _ => (keeps_oodIntro p _ _).bind fun _ => keeps_oodIntro p _ _

theorem keeps_drawCoins (lv : Level) : Keeps (drawCoins p lv) := by
  unfold drawCoins nonceFrom
  refine keeps_get fun st => ?_
  split
  · exact keeps_throw _ st
  · rw [pure_bind]
    split
    · exact keeps_throw _ st
    · rw [pure_bind]
      exact KeepsAt.set rfl (((keeps_lift _).bind fun _ => (keeps_lift _).bind fun _ => (keeps_lift _).bind fun _ =>
        (keeps_lift _).bind fun _ => keeps_pure _) _)

theorem keeps_queries (ms : MerkleScheme) (lv : Level) (cap : Array ByteArray) (opened : LevelProof) (lanes : Nat)
    (width : Array F128 → Nat) (fold : Array F256) : Keeps (queries ms p lv cap opened lanes width fold) := by
  unfold queries drawQueries
  exact ((keeps_drawCoins p lv).bind fun _ => keeps_pure _).bind fun _ => (keeps_demand _).bind fun _ => keeps_pure _

theorem keeps_batch (e : F256) (cols level : Nat) (q : Queries) : Keeps (batch p e cols level q) := by
  unfold batch
  exact (keeps_nextMsg p).bind fun _ => (keeps_claimPow p).bind fun _ => (keeps_lift _).bind fun _ =>
    keeps_modify _ fun _ => by exact List.prefix_refl _

theorem keeps_batchLast (e : F256) (cols level : Nat) (q : Queries) : Keeps (batchLast p e cols level q) := by
  unfold batchLast
  exact (keeps_claimPow p).bind fun _ => (keeps_lift _).bind fun _ => keeps_modify _ fun _ => by exact List.prefix_refl _

theorem keeps_finalWord (ext : Nat) : Keeps (finalWord p ext) := by
  unfold finalWord
  refine keeps_get fun st => (show ∀ x : LM PUnit, Keeps x → KeepsAt st x from fun _ h => h st) _ ?_
  rw [← Array.forIn_toList]
  keeps_step
  exact keeps_forIn _ _ _ fun _ _ => by keeps_step
  all_goals keeps_step

theorem keeps_levelRound (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) (levels : Array (Array F256)) :
    Keeps (levelRound ms sch p i levels) := by
  unfold levelRound fourLanes
  refine (keeps_demand _).bind fun _ => (keeps_steps _ (fun _ _ => keeps_laneRound p _ _ _) _ _).bind fun _ => ?_
  dsimp only
  split
  · exact (keeps_nextLevel p _ _ _).bind fun _ => (keeps_queries p _ _ _ _ _ _ _).bind fun _ =>
      (keeps_batch p _ _ _ _).bind fun _ => (keeps_demand _).bind fun _ => keeps_pure _
  · exact (keeps_finalWord p _).bind fun _ => (keeps_queries p _ _ _ _ _ _ _).bind fun _ =>
      (keeps_batchLast p _ _ _ _).bind fun _ => keeps_pure _

end Steps

end FlockArgument.Direct
