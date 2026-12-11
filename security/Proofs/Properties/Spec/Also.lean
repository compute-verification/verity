module

public import Proofs.Properties.Spec.AllWithFuel

/-!
# A spec with a last round that also holds more, at any error

`AlsoSound`: where `S` is sound for `G` at `δ`, so is `S.also extra`, on the same parameters, statement, devices and
fuel, for every `G` of runs and every `δ`.

The two games are coupled: against one prover, on the same coins, they are at the same state at every step until the
run ends (`prob_gameOf_couple`). Every party's walk of `O.also extra` is its walk of `O` but at the verifier's output of
the run itself, where the result of `O.also extra` accepts only where that of `O` does (`walk_also_rel`); so a step
makes the same move in both (`pickOf_norm`), but where the verifier outputs the bit of the run itself, and there a run
that ends with bit 1 in `S.also extra`'s game ends the same in `S`'s (`step_rel`).
-/

@[expose] public section

namespace Core.Spec

open Verity AllSim AllWith
open scoped ENNReal

section Couple

theorem sizesAvg_mono (sz : Party → Option Nat) :
    ∀ (ps : List Party) (r : Party → Nat → Option ByteArray) (F₁ F₂ : (Party → Nat → Option ByteArray) → ℝ≥0∞),
      (∀ ρ, F₁ ρ ≤ F₂ ρ) → sizesAvg sz ps r F₁ ≤ sizesAvg sz ps r F₂
  | [], r, _, _, h => h r
  | p :: ps, r, F₁, F₂, h => by
    simp only [sizesAvg]
    split
    · exact Game.avg_mono fun _ => sizesAvg_mono sz ps _ F₁ F₂ h
    · exact sizesAvg_mono sz ps r F₁ F₂ h

/-- **One step of two games**: where the first's step goes on, the second's goes on to the same run, and where the
first's ends with a run that has the event, the second's ends with the same run. -/
def StepLE (Ev : Run → Prop) (o₁ o₂ : Run ⊕ Run) : Prop :=
  (∀ R, o₁ = .inr R → o₂ = .inr R) ∧ (∀ R, o₁ = .inl R → Ev R → o₂ = .inl R)

variable {W : Type} (parties : List Party) (alg₁ alg₂ : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Capabilities)

/-- **Two games coupled step by step**: where at every state and turn the honest parties of the two flip as many bytes,
and on every randomness the first's step is bounded by the second's (`StepLE`), the first game has the event with
probability at most the second has it, against every prover and from every state. -/
theorem prob_gameOf_couple (P : Prover) (Ev : Run → Prop)
    (hflip : ∀ st turn p, flipSize (moveAt alg₁ device st turn (fun _ => none) p) =
      flipSize (moveAt alg₂ device st turn (fun _ => none) p))
    (hstep : ∀ st turn (r : Party → Nat → Option ByteArray), StepLE Ev
      (step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg₁ device st turn (r p) p)) st.run)
      (step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg₂ device st turn (r p) p)) st.run)) :
    ∀ fuel st, Game.prob Ev (gameOf parties alg₁ device fuel st) (playOf parties alg₁ device P fuel st) ≤
      Game.prob Ev (gameOf parties alg₂ device fuel st) (playOf parties alg₂ device P fuel st)
  | 0, _ => le_rfl
  | fuel + 1, st => by
    rw [prob_step, prob_step, flipsAvg_sizes, flipsAvg_sizes]
    have hsz : (fun p => flipSize (moveAt alg₁ device st (P.turn device st) (fun _ => none) p)) =
        fun p => flipSize (moveAt alg₂ device st (P.turn device st) (fun _ => none) p) :=
      funext fun p => hflip st _ p
    rw [hsz]
    refine sizesAvg_mono _ _ _ _ _ fun r => ?_
    obtain ⟨hr, hl⟩ := hstep st (P.turn device st) r
    generalize step (sendAt device st (P.turn device st)) (P.turn device st).first
      (parties.map fun p => (p, moveAt alg₁ device st (P.turn device st) (r p) p)) st.run = o₁ at hr hl
    generalize step (sendAt device st (P.turn device st)) (P.turn device st).first
      (parties.map fun p => (p, moveAt alg₂ device st (P.turn device st) (r p) p)) st.run = o₂ at hr hl
    cases o₁ with
    | inl R =>
      by_cases hE : Ev R
      · rw [hl R rfl hE]
        exact le_rfl
      · simp [afterVal, Game.prob, hE]
    | inr R =>
      rw [hr R rfl]
      exact Game.avg_mono fun c => prob_gameOf_couple P Ev hflip hstep fuel _

end Couple

section Norm

/-- A move with the result of an output forgotten. -/
def normMove : Move → Move
  | .output path place _ => .output path place (.ok ())
  | m => m

theorem norm_position (m : Move) : (normMove m).position = m.position := by
  cases m <;> rfl

/-- The filter of `firstMove`: the moves that are made. -/
abbrev isReal : Party × Move → Bool := fun (_, move) =>
  match move with
  | .flip _ | .wait _ _ | .done _ => false
  | _ => true

/-- A pair with its move's result forgotten. -/
abbrev nm (a : Party × Move) : Party × Move := (a.1, normMove a.2)

theorem isReal_nm (a : Party × Move) : isReal (nm a) = isReal a := by
  obtain ⟨_, m⟩ := a
  cases m <;> rfl

theorem pickNext_nm (o : Option (Party × Move)) (n : Party × Move) :
    pickNext (o.map nm) (nm n) = (pickNext o n).map nm := by
  cases o with
  | none => rfl
  | some e =>
    simp only [Option.map_some, pickNext, nm, norm_position]
    split_ifs <;> rfl

theorem foldl_nm : ∀ (L : List (Party × Move)) (o : Option (Party × Move)),
    (L.map nm).foldl pickNext (o.map nm) = (L.foldl pickNext o).map nm
  | [], _ => rfl
  | n :: L, o => by
    simp only [List.map_cons, List.foldl_cons, pickNext_nm]
    exact foldl_nm L _

theorem firstMove_nm (L : List (Party × Move)) : firstMove (L.map nm) = (firstMove L).map nm := by
  show ((L.map nm).filter isReal).foldl pickNext none = (((L.filter isReal).foldl pickNext none)).map nm
  have hf : (L.map nm).filter isReal = (L.filter isReal).map nm := by
    rw [List.filter_map]
    congr 1
    exact List.filter_congr fun a _ => isReal_nm a
  rw [hf, ← foldl_nm]
  rfl

theorem pickOf_nm (first : Bool) (L : List (Party × Move)) : pickOf first (L.map nm) = (pickOf first L).map nm := by
  unfold pickOf
  have hp : (L.map nm).filter (fun (p, _) => p == Party.prover) = (L.filter fun (p, _) => p == Party.prover).map nm := by
    rw [List.filter_map]
    rfl
  rw [hp, firstMove_nm, firstMove_nm]
  cases first <;> cases firstMove (L.filter fun (p, _) => p == Party.prover) <;> cases firstMove L <;> rfl

theorem waiting_nm (L : List (Party × Move)) : waiting (L.map nm) = waiting L := by
  unfold waiting
  rw [List.any_map]
  congr 1
  funext a
  obtain ⟨_, m⟩ := a
  cases m <;> rfl

end Norm

section Rel

/-- **The move of `O.also extra` beside that of `O`**: the same, or both the verifier's output of the run itself at one
place, the first's result accepting only where the second's does. -/
def MoveRel (a b : Move) : Prop :=
  a = b ∨ ∃ (place : Nat) (r r' : Flock.V Unit), b = .output [] place r ∧ a = .output [] place r' ∧ (r' = .ok () → r = .ok ())

theorem moveRel_norm {a b : Move} (h : MoveRel a b) : normMove a = normMove b := by
  rcases h with rfl | ⟨place, r, r', rfl, rfl, -⟩
  · rfl
  · rfl

theorem moveRel_flipSize {a b : Move} (h : MoveRel a b) : flipSize a = flipSize b := by
  rcases h with rfl | ⟨place, r, r', rfl, rfl, -⟩
  · rfl
  · rfl

theorem lastMove_also (p : Party) (d : Capabilities) (id : String) (check e : View Unit → Flock.V Unit) (M : Log)
    (h : Held) : MoveRel (lastMove p d id (fun view => do check view; e view) M h) (lastMove p d id check M h) := by
  unfold lastMove
  by_cases hp : p != .verifier
  · simp only [hp, ite_true]
    exact Or.inl rfl
  · simp only [hp, Bool.false_eq_true, ite_false]
    split
    · exact Or.inl rfl
    · split
      · exact Or.inl rfl
      · refine Or.inr ⟨_, _, _, rfl, rfl, fun hok => ?_⟩
        generalize check _ = c at hok ⊢
        cases c with
        | error _ => cases hok
        | ok u => rfl

/-- **Every party's walk of `O.also extra` is its walk of `O`** but at the verifier's output of the run itself, where
the first's result accepts only where the second's does. -/
theorem walk_also_rel (p : Party) (d : Capabilities) (e : View Unit → Flock.V Unit) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (given : p.Reads W) (M : Log) (h : Held) (w : Option Waits),
      MoveRel ((O.also e).walk p d id parties given M h w) (O.walk p d id parties given M h w) := by
  induction O with
  | round m next ih =>
    intro id parties given M h w
    rw [Order.also]
    unfold Order.walk
    split
    · exact ih none _ _ _ _ _ _
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact ih _ _ _ _ _ _ _
  | run rid input rparties inner next _ ihn =>
    intro id parties given M h w
    rw [Order.also]
    unfold Order.walk
    dsimp only
    split
    · exact ihn _ _ _ _ _ _
    · exact ihn _ _ _ _ _ _
    · exact Or.inl rfl
  | last check =>
    intro id parties given M h w
    rw [Order.also]
    unfold Order.walk
    split
    · exact Or.inl rfl
    · exact lastMove_also p d id check e M h

theorem build_also_rel (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params)
    (x : S.Statement) (p : Party) (given : p.Reads S.Input) (M : Log) (d : Capabilities) :
    MoveRel (build (S.also extra) pp p x given M d) (build S pp p x given M d) :=
  walk_also_rel p d _ (S.order pp x) S.id S.parties given M #[] none

theorem moveAt_also_rel (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params)
    (x : S.Statement) (device : Party → Nat → Capabilities) (st : State) (turn : Turn) (r : Nat → Option ByteArray)
    (p : Party) :
    MoveRel (moveAt (fun p given => build (S.also extra) pp p x given) device st turn r p)
      (moveAt (fun p given => build S pp p x given) device st turn r p) := by
  cases p with
  | prover => exact Or.inl rfl
  | verifier => exact build_also_rel S extra pp x _ _ _ _
  | attester n => exact build_also_rel S extra pp x _ _ _ _

/-- **A step of `S.also extra`'s game is bounded by `S`'s**, for every event that holds only of a run whose bit is 1. -/
theorem step_rel (Ev : Run → Prop) (hEv : ∀ R, Ev R → R.bit = true)
    (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (first : Bool) (parties : List Party)
    (a b : Party → Move) (hab : ∀ p, MoveRel (a p) (b p)) (run : Run) :
    StepLE Ev (step send first (parties.map fun p => (p, a p)) run)
      (step send first (parties.map fun p => (p, b p)) run) := by
  have hmap : (parties.map fun p => (p, a p)).map nm = (parties.map fun p => (p, b p)).map nm := by
    simp only [List.map_map]
    congr 1
    funext p
    simp only [Function.comp, nm, moveRel_norm (hab p)]
  have hw : waiting (parties.map fun p => (p, a p)) = waiting (parties.map fun p => (p, b p)) := by
    rw [← waiting_nm, hmap, waiting_nm]
  have hpick := pickOf_nm first (parties.map fun p => (p, a p))
  rw [hmap, pickOf_nm] at hpick
  have hsame : pickOf first (parties.map fun p => (p, a p)) = pickOf first (parties.map fun p => (p, b p)) →
      step send first (parties.map fun p => (p, a p)) run = step send first (parties.map fun p => (p, b p)) run := by
    intro hp
    unfold step
    rw [hp, hw]
  cases hb : pickOf first (parties.map fun p => (p, b p)) with
  | none =>
    rw [hb] at hpick
    have ha : pickOf first (parties.map fun p => (p, a p)) = none := by
      cases h : pickOf first (parties.map fun p => (p, a p)) <;> simp_all
    rw [hsame (ha.trans hb.symm)]
    exact ⟨fun _ h => h, fun _ h _ => h⟩
  | some qb =>
    obtain ⟨q, mb⟩ := qb
    rw [hb] at hpick
    obtain ⟨⟨q', ma⟩, ha, hqa⟩ : ∃ qa, pickOf first (parties.map fun p => (p, a p)) = some qa ∧ nm qa = nm (q, mb) := by
      cases h : pickOf first (parties.map fun p => (p, a p)) with
      | none => rw [h] at hpick; cases hpick
      | some qa => rw [h] at hpick; exact ⟨qa, rfl, (Option.some.inj hpick).symm⟩
    simp only [nm, Prod.mk.injEq] at hqa
    obtain ⟨rfl, -⟩ := hqa
    have hma : ma = a q' := by
      obtain ⟨p, -, hp⟩ := List.mem_map.mp (pickOf_mem ha)
      simp only [Prod.mk.injEq] at hp
      obtain ⟨rfl, rfl⟩ := hp
      rfl
    have hmb : mb = b q' := by
      obtain ⟨p, -, hp⟩ := List.mem_map.mp (pickOf_mem hb)
      simp only [Prod.mk.injEq] at hp
      obtain ⟨rfl, rfl⟩ := hp
      rfl
    rcases hab q' with he | ⟨place, r, r', hr, hr', hok⟩
    · rw [hsame (by rw [ha, hb, hma, hmb, he])]
      exact ⟨fun _ h => h, fun _ h _ => h⟩
    · rw [← hma] at hr'
      rw [← hmb] at hr
      subst hr hr'
      cases r' with
      | ok u =>
        cases u
        rw [hok rfl] at hb
        rw [hsame (ha.trans hb.symm)]
        exact ⟨fun _ h => h, fun _ h _ => h⟩
      | error why =>
        unfold step
        rw [ha]
        cases q' with
        | verifier =>
          refine ⟨fun _ h => by simp at h, fun R h hE => ?_⟩
          simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h
          have := hEv R hE
          rw [← h] at this
          simp [Except.isOk, Except.toBool] at this
        | prover =>
          rw [hb]
          exact ⟨fun _ h => h, fun _ h _ => h⟩
        | attester n =>
          rw [hb]
          exact ⟨fun _ h => h, fun _ h _ => h⟩

end Rel

/-- **`S.also extra` is sound where `S` is**: for every property `G` of runs and every error `δ`, on the same
parameters, statement, devices and fuel. -/
def AlsoSound : Prop :=
  ∀ (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params) (x : S.Statement)
    (device : Party → Nat → Capabilities) (fuel : Nat) (G : Run → Prop) (δ : ℝ≥0∞),
    S.SoundFor pp x device fuel G δ → (S.also extra).SoundFor pp x device fuel G δ

theorem alsoSound : AlsoSound := by
  intro S extra pp x device fuel G δ hS
  refine (soundFor_iff (S.also extra) pp x device fuel G δ).mpr fun P => ?_
  refine le_trans ?_ ((soundFor_iff S pp x device fuel G δ).mp hS P)
  exact prob_gameOf_couple S.parties (fun p given => build (S.also extra) pp p x given)
    (fun p given => build S pp p x given) device P _
    (fun st turn p => moveRel_flipSize (moveAt_also_rel S extra pp x device st turn _ p))
    (fun st turn r => step_rel _ (fun _ h => h.1) _ _ _ _ _ (fun p => moveAt_also_rel S extra pp x device st turn _ p)
      st.run) fuel {}

end Core.Spec
