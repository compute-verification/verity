module

public import Proofs.Properties.Spec.ListOne

/-!
# A list's soundness from an entry's: the induction over the fuel

`prob_two` unfolds one step of the game of two parties, the verifier and the prover, as an average over the coins the
verifier flips (`flipAvg`) of the value once the step is made (`afterVal`). `prob_couple` writes the list's step as an
average over entry `k`'s coins, and `probS_succ` the entry's against the prover against entry `k`. `prob_le` is the
induction over the fuel, under an invariant of the simulation (`Invariant`), and `listSoundFor_of_invariant` is
`ListSoundFor`'s form, for an entry `k` between the verifier and the prover in that order, wherever such an invariant
holds from the start.
-/

@[expose] public section

namespace Core.Spec.ListSim

open Verity
open scoped ENNReal

/-- The average of `f` over the randomness the verifier's move `a`, on no randomness, flips. -/
noncomputable def flipAvg (a : Move) (f : (Nat → Option ByteArray) → ℝ≥0∞) : ℝ≥0∞ :=
  match a with
  | .flip n => Game.avg fun c : Flip n => f c.randomness
  | _ => f fun _ => none

/-- The value of the event `Ev` once a step is made: at the run it ends with, whether `Ev` holds; where it goes on,
`cont` of the run. -/
noncomputable def afterVal (Ev : Run → Prop) (cont : Run → ℝ≥0∞) : Run ⊕ Run → ℝ≥0∞
  | .inl R => Game.prob Ev (.ret R) PUnit.unit
  | .inr R => cont R

section Two

variable {W : Type} (alg : (p : Party) → p.Reads W → Algorithm) (device : Party → Nat → Device)

theorem prob_after_eq (g : Run → Game Run) (s : (run : Run) → (g run).Strategy) (Ev : Run → Prop) (o : Run ⊕ Run) :
    Game.prob Ev (after g o) (afterStrategy g s o) = afterVal Ev (fun R => Game.prob Ev (g R) (s R)) o := by
  cases o <;> rfl

/-- The coins of a step in which one party, `q`, may flip. -/
theorem prob_flips_one (move : Party → (Nat → Option ByteArray) → Move) (q : Party)
    (f : (Party → Nat → Option ByteArray) → Game Run) (t : (r : _) → (f r).Strategy) (Ev : Run → Prop)
    (ps : List Party) (hps : ps = [q]) :
    Game.prob Ev ((flips move ps fun _ _ => none).bind f)
        (Game.Strategy.bind _ f (flipsStrategy move ps fun _ _ => none) t) =
      flipAvg (move q fun _ => none) fun ρ => Game.prob Ev (f (Function.update (fun _ _ => none) q ρ))
        (t (Function.update (fun _ _ => none) q ρ)) := by
  subst hps
  have hnone : Function.update (fun (_ : Party) (_ : Nat) => (none : Option ByteArray)) q (fun _ => none) =
      fun _ _ => none := by
    funext p n; by_cases hp : p = q <;> simp [hp]
  show Game.prob Ev ((flipThen _ q (flips move []) (move q fun _ => none)).bind f)
      (Game.Strategy.bind _ f (flipThenStrategy _ q (flips move []) (flipsStrategy move []) (move q fun _ => none)) t) = _
  generalize move q (fun _ => none) = m
  cases m with
  | flip n => rfl
  | send => dsimp only [flipAvg]; rw [hnone]; rfl
  | output => dsimp only [flipAvg]; rw [hnone]; rfl
  | abort => dsimp only [flipAvg]; rw [hnone]; rfl
  | wait => dsimp only [flipAvg]; rw [hnone]; rfl
  | done => dsimp only [flipAvg]; rw [hnone]; rfl

/-- **One step of the game of the verifier and the prover**, against the prover `P`. -/
theorem prob_two (P : Prover) (Ev : Run → Prop) (fuel : Nat) (st : State) :
    Game.prob Ev (gameOf [.verifier, .prover] alg device (fuel + 1) st)
        (playOf [.verifier, .prover] alg device P (fuel + 1) st) =
      flipAvg (moveAt alg device st (P.turn device st) (fun _ => none) .verifier) fun r =>
        afterVal Ev (fun R => Game.avg fun c : Flip (P.turn device st).flip =>
            Game.prob Ev (gameOf [.verifier, .prover] alg device fuel (nextOf device st (P.turn device st) R c.bytes))
              (playOf [.verifier, .prover] alg device P fuel (nextOf device st (P.turn device st) R c.bytes)))
          (step (sendAt device st (P.turn device st)) (P.turn device st).first
            [(.verifier, moveAt alg device st (P.turn device st) r .verifier),
              (.prover, (P.turn device st).move)] st.run) := by
  refine (Game.prob_send Ev Turn _ _).trans ?_
  refine (prob_flips_one _ .verifier _ _ Ev _ (by decide)).trans ?_
  congr 1
  funext ρ
  dsimp only [playOf]
  erw [prob_after_eq]
  simp only [List.map_cons, List.map_nil, Function.update_self]
  rfl

/-- **One step of the game of the prover and the verifier**, the prover listed first, against the prover `P`. -/
theorem prob_two_swap (P : Prover) (Ev : Run → Prop) (fuel : Nat) (st : State) :
    Game.prob Ev (gameOf [.prover, .verifier] alg device (fuel + 1) st)
        (playOf [.prover, .verifier] alg device P (fuel + 1) st) =
      flipAvg (moveAt alg device st (P.turn device st) (fun _ => none) .verifier) fun r =>
        afterVal Ev (fun R => Game.avg fun c : Flip (P.turn device st).flip =>
            Game.prob Ev (gameOf [.prover, .verifier] alg device fuel (nextOf device st (P.turn device st) R c.bytes))
              (playOf [.prover, .verifier] alg device P fuel (nextOf device st (P.turn device st) R c.bytes)))
          (step (sendAt device st (P.turn device st)) (P.turn device st).first
            [(.prover, (P.turn device st).move),
              (.verifier, moveAt alg device st (P.turn device st) r .verifier)] st.run) := by
  refine (Game.prob_send Ev Turn _ _).trans ?_
  refine (prob_flips_one _ .verifier _ _ Ev _ (by decide)).trans ?_
  congr 1
  funext ρ
  dsimp only [playOf]
  erw [prob_after_eq]
  simp only [List.map_cons, List.map_nil, Function.update_self]
  rfl

theorem tie_swap {α : Type} (a b : List Nat) (u v : α) :
    (if a < b then u else if b < a then v else u) = (if b < a then v else u) := by
  by_cases h : b < a
  · simp [h, List.lt_asymm h]
  · simp [h]

/-- A step picks the same move whichever of the verifier and the prover is listed first. -/
theorem pickOf_swap (first : Bool) (a b : Move) :
    pickOf first [(.prover, b), (.verifier, a)] = pickOf first [(.verifier, a), (.prover, b)] := by
  rw [pickOf_two]
  unfold pickOf
  cases first <;> cases a <;> cases b <;> simp [firstMove, pickNext, Party.ahead, real, tie_swap]

theorem step_swap (send : Party → String → Option String → ByteArray → Flock.V ByteArray) (first : Bool)
    (a b : Move) (run : Run) :
    step send first [(.prover, b), (.verifier, a)] run = step send first [(.verifier, a), (.prover, b)] run := by
  have hw : waiting [(.prover, b), (.verifier, a)] = waiting [(.verifier, a), (.prover, b)] := by
    simp [waiting, Bool.or_comm]
  unfold step
  rw [pickOf_swap, hw]

/-- **The game of the prover and the verifier is the same whichever is listed first.** -/
theorem prob_swap (P : Prover) (Ev : Run → Prop) : ∀ fuel st,
    Game.prob Ev (gameOf [.prover, .verifier] alg device fuel st) (playOf [.prover, .verifier] alg device P fuel st) =
      Game.prob Ev (gameOf [.verifier, .prover] alg device fuel st) (playOf [.verifier, .prover] alg device P fuel st)
  | 0, _ => rfl
  | fuel + 1, st => by
    rw [prob_two_swap, prob_two]
    congr 1
    funext r
    rw [step_swap]
    congr 1
    funext R
    congr 1
    funext c
    exact prob_swap P Ev fuel _

theorem perm_two {l : List Party} (h : l.Perm [.verifier, .prover]) :
    l = [.verifier, .prover] ∨ l = [.prover, .verifier] := by
  have hl := h.length_eq
  match l, hl with
  | [a, b], _ =>
    have hn : [a, b].Nodup := h.nodup_iff.mpr (by decide)
    have ha : a ∈ [Party.verifier, .prover] := h.subset (by simp)
    have hb : b ∈ [Party.verifier, .prover] := h.subset (by simp)
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha hb
    rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> simp_all

theorem avg_back (a b : Nat) (F : ByteArray → ℝ≥0∞) :
    Game.avg (fun c : Flip (a + b) => F (back c.bytes a b)) = Game.avg fun c : Flip b => F c.bytes := by
  rw [avg_flip_add]
  simp only [back_bytes, Equiv.apply_symm_apply]
  exact Game.avg_const _

theorem avg_front_back (a b : Nat) (F : ByteArray → ByteArray → ℝ≥0∞) :
    Game.avg (fun c : Flip (a + b) => F (front c.bytes a) (back c.bytes a b)) =
      Game.avg fun c₁ : Flip a => Game.avg fun c₂ : Flip b => F c₁.bytes c₂.bytes := by
  rw [avg_flip_add]
  simp only [front_bytes, back_bytes, Equiv.apply_symm_apply]

theorem avg_afterVal {C : Type} [Fintype C] [Nonempty C] (Ev : Run → Prop) (cont : C → Run → ℝ≥0∞) (o : Run ⊕ Run) :
    Game.avg (fun c => afterVal Ev (cont c) o) = afterVal Ev (fun R => Game.avg fun c => cont c R) o := by
  cases o with
  | inl R => exact Game.avg_const _
  | inr R => rfl

theorem flipAvg_const (a : Move) (X : ℝ≥0∞) : flipAvg a (fun _ => X) = X := by
  unfold flipAvg
  split
  · exact Game.avg_const X
  · rfl

theorem flipAvg_mono (a : Move) (f g : (Nat → Option ByteArray) → ℝ≥0∞)
    (h : ∀ ρ, (∀ n, a = .flip n → (ρ n).isSome) → f ρ ≤ g ρ) : flipAvg a f ≤ flipAvg a g := by
  unfold flipAvg
  split
  · rename_i n
    exact Game.avg_mono fun c => h _ fun m hm => by
      cases hm
      simp [Flip.randomness]
  · rename_i hn
    exact h _ fun m hm => absurd hm (hn m)

/-- A step that ends the run leaves its bit, or is the verifier's bit of the run itself. -/
theorem step_inl_out {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inl R) :
    R.bit = run.bit ∨ ∃ place result, pickOf first ms = some (.verifier, .output [] place result) ∧
      R.bit = result.isOk := by
  unfold step at h
  split at h
  · split at h
    · cases h
    · cases h; exact .inl rfl
  · rename_i path place result hp
    cases path with
    | nil =>
      simp only [List.isEmpty_nil, ite_true, Sum.inl.injEq] at h
      subst h
      exact .inr ⟨place, result, hp, rfl⟩
    | cons _ _ => simp at h
  · cases h; exact .inl rfl
  · cases h; exact .inl rfl
  · split at h
    · cases h
    · cases h; exact .inl rfl

/-- A step that goes on leaves the run's bit. -/
theorem step_inr_bit {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run R : Run} (h : step send first ms run = .inr R) : R.bit = run.bit := by
  unfold step at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · rename_i path place result hp
    cases path with
    | nil => simp at h
    | cons _ _ =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, Sum.inr.injEq] at h
      subst h; rfl
  · cases h
  · cases h
  · split at h
    · cases h; rfl
    · cases h

/-- The prover's message to no one, sent as its bytes, goes on. -/
theorem step_junk_inr {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run : Run} (hp : pickOf first ms = some (.prover, junk))
    (hs : send .prover "" none .empty = .ok .empty) : ∃ R, step send first ms run = .inr R := by
  unfold step
  rw [hp]
  dsimp only [junk]
  rw [hs]
  exact ⟨_, rfl⟩

/-- Where no party moves and one waits, the step goes on. -/
theorem step_wait_inr {send : Party → String → Option String → ByteArray → Flock.V ByteArray} {first : Bool}
    {ms : List (Party × Move)} {run : Run} (hp : pickOf first ms = none) (hw : waiting ms = true) :
    ∃ R, step send first ms run = .inr R := by
  unfold step
  rw [hp]
  simp [hw]

end Two

section Coupling

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)
  (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)

theorem firstAt_lt_swap (σ : State) (r : Nat → Option ByteArray) (mk mk' : Move) (j : Nat) (a : Move) (hj : j < k)
    (hf : firstAt (movesWith specs pp x k device σ r mk) = some (j, a)) :
    firstAt (movesWith specs pp x k device σ r mk') = some (j, a) := by
  obtain ⟨hjl, ha, hp, hbefore⟩ := (movesWith_some specs pp x k device σ r mk j a).mp hf
  refine (movesWith_some specs pp x k device σ r mk' j a).mpr ⟨hjl, ?_, hp, fun i hi => ?_⟩
  · rw [if_neg (by omega)] at ha ⊢; exact ha
  · have := hbefore i hi
    rw [if_neg (by omega)] at this ⊢; exact this

include hk hv h

/-- Where entry `k`'s verifier flips and the list verifier moves in no entry before `k`, the list verifier flips as
many bytes. -/
theorem listV_flip (hb : below specs pp x k device σL = false) (m : Nat)
    (hm : entryV device S ppS xS σS (fun _ => none) = .flip m) :
    listV specs pp x device σL (fun _ => none) = .flip m := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept (fun _ => none)
    noTurn noTurn
  simp only [moveAt] at LM
  have hf := firstAt_k specs pp x k device σL hb (k_lt S ppS xS hk) (fun _ => none)
    (entryV device S ppS xS σS fun _ => none) (by rw [hm]; rfl)
  have := LM.1 (Move.under k (entryV device S ppS xS σS fun _ => none)) (by simp [ahead, hf])
  rw [hm] at this
  exact this

include hnd in
/-- Where entry `k`'s verifier does not flip, or the list verifier moves in an entry before `k`, a flip of the list
verifier is the one it makes with entry `k`'s verifier waiting. -/
theorem listV_flip_need (hII : (∀ n, entryV device S ppS xS σS (fun _ => none) ≠ .flip n) ∨
      below specs pp x k device σL = true) (n : Nat)
    (hn : listV specs pp x device σL (fun _ => none) = .flip n) :
    verifierMove specs pp x k device σL (fun _ => none) (.wait none []) = .flip n := by
  have LM := list_move specs pp x k device S ppS xS hk hv σL σS h.shared h.arrival h.count h.kept (fun _ => none)
    noTurn noTurn
  simp only [moveAt] at LM
  have hn' : build (Spec.list specs) pp .verifier x () (holdsAt device σL .verifier)
      (deviceAt device σL .verifier fun _ => none) = .flip n := hn
  cases hb : below specs pp x k device σL with
  | true =>
    unfold below at hb
    cases hf : firstAt (movesWith specs pp x k device σL (fun _ => none) (.wait none [])) with
    | none => rw [hf] at hb; cases hb
    | some ja =>
      obtain ⟨j, a⟩ := ja
      rw [hf] at hb
      have hj : j < k := of_decide_eq_true hb
      have hf' := firstAt_lt_swap σL (fun _ => none) (.wait none [])
        (entryV device S ppS xS σS fun _ => none) j a hj hf
      have := LM.1 (a.under j) (by simp [ahead, hf'])
      rw [hn'] at this
      simp [verifierMove, ahead, hf, ← this]
  | false =>
    have hnf : ∀ n, entryV device S ppS xS σS (fun _ => none) ≠ .flip n := by
      rcases hII with h' | h'
      · exact h'
      · rw [hb] at h'; cases h'
    by_cases hp : passes (entryV device S ppS xS σS fun _ => none) = true
    · have hsw := firstAt_swap specs pp x k device σL (fun _ => none) (entryV device S ppS xS σS fun _ => none)
        (.wait none []) hp rfl
      cases hf : firstAt (movesWith specs pp x k device σL (fun _ => none) (.wait none [])) with
      | none =>
        rw [hf] at hsw
        have hw : ∃ w s, entryV device S ppS xS σS (fun _ => none) = .wait w s := by
          cases he : entryV device S ppS xS σS (fun _ => none) <;>
            first | exact ⟨_, _, rfl⟩ | exact absurd he (hnd _) | (rw [he] at hp; cases hp)
        obtain ⟨w, s, hws⟩ := LM.2.1 (by simp [ahead, hsw]) hw
        rw [hws] at hn'; cases hn'
      | some ja =>
        obtain ⟨j, a⟩ := ja
        rw [hf] at hsw
        have := LM.1 (a.under j) (by simp [ahead, hsw])
        rw [hn'] at this
        simp [verifierMove, ahead, hf, ← this]
    · simp only [Bool.not_eq_true] at hp
      have hf := firstAt_k specs pp x k device σL hb (k_lt S ppS xS hk) (fun _ => none)
        (entryV device S ppS xS σS fun _ => none) hp
      have := LM.1 (Move.under k (entryV device S ppS xS σS fun _ => none)) (by simp [ahead, hf])
      rw [hn'] at this
      revert this hnf
      cases entryV device S ppS xS σS (fun _ => none) <;> simp [Move.under]

omit hk hv h in
/-- The list verifier's move that is no flip reads no randomness. -/
theorem listV_rand (hn : ∀ n, listV specs pp x device σL (fun _ => none) ≠ .flip n) (r : Nat → Option ByteArray) :
    listV specs pp x device σL r = listV specs pp x device σL (fun _ => none) := by
  simp only [listV]
  rw [deviceAt_rand device σL .verifier r]
  exact build_rand _ _ _ _ _ r hn

end Coupling

theorem avg_split_rand (a b : Nat) (X : (Nat → Option ByteArray) → ByteArray → ℝ≥0∞) :
    Game.avg (fun c : Flip (a + b) => X (fun m => if m = a then some (front c.bytes a) else none) (back c.bytes a b)) =
      Game.avg fun c₁ : Flip a => Game.avg fun c₂ : Flip b => X c₁.randomness c₂.bytes :=
  avg_front_back a b fun u v => X (fun m => if m = a then some u else none) v

section Fuel

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover) (S : Spec) (ppS : S.Params) (xS : S.Statement) (G : Run → Prop)

/-- The list's run is accepted while `G` fails of entry `k`'s run inside it, up to its bit. -/
def EvL : Run → Prop := fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k))

/-- The entry's run is accepted while `G` fails of it, up to its bit. -/
def EvS : Run → Prop := fun run => run.bit = true ∧ ¬ G (resultOf run.log)

/-- The list's game from `σ` for `fuel` steps against `P`: the probability of `EvL`. -/
noncomputable def probL (fuel : Nat) (σ : State) : ℝ≥0∞ :=
  Game.prob (EvL k G) (gameOf [.verifier, .prover] (fun p g => build (Spec.list specs) pp p x g) device fuel σ)
    (playOf [.verifier, .prover] (fun p g => build (Spec.list specs) pp p x g) device P fuel σ)

/-- The entry's game from `σ` for `fuel` steps against the prover against entry `k`: the probability of `EvS`. -/
noncomputable def probS (fuel : Nat) (σ : State) : ℝ≥0∞ :=
  Game.prob (EvS G) (gameOf [.verifier, .prover] (fun p g => build S ppS p xS g) device fuel σ)
    (playOf [.verifier, .prover] (fun p g => build S ppS p xS g) device (proverOf specs pp x k device P) fuel σ)

/-- The list's step at `σL` with the list verifier's randomness `r`. -/
abbrev stepL (σL : State) (r : Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σL (plan specs pp x k device P σL).turn) (plan specs pp x k device P σL).turn.first
    [(.verifier, listV specs pp x device σL r), (.prover, (plan specs pp x k device P σL).turn.move)] σL.run

/-- The entry's step at `σS`, where the list's state is `σL`, with entry `k`'s verifier's randomness `ρ`. -/
abbrev stepS (σL σS : State) (ρ : Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σS (turnOf (plan specs pp x k device P σL))) (turnOf (plan specs pp x k device P σL)).first
    [(.verifier, entryV device S ppS xS σS ρ), (.prover, (turnOf (plan specs pp x k device P σL)).move)] σS.run

variable {specs pp x k device P S ppS xS}

theorem need_eq {σ : State} {n : Nat}
    (h : verifierMove specs pp x k device σ (fun _ => none) (.wait none []) = .flip n) :
    (plan specs pp x k device P σ).need = n := by
  unfold plan
  simp only [h]

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  {σL σS : State} (h : Rel specs pp x k (Uses S ppS xS) device P σL σS)
  (hnd : ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)

include hk hv h hnd in
/-- **The list's game as the entry's coins give it**: the list verifier's coins are entry `k`'s verifier's where it
flips and the list verifier moves in no entry before `k`, and else the front of the bytes flipped for the prover
against entry `k`; the list prover's are the back of those. -/
theorem prob_couple (fuel : Nat) :
    probL specs pp x k device P G (fuel + 1) σL =
      flipAvg (entryV device S ppS xS σS (fun _ => none)) fun ρ =>
        Game.avg fun c : Flip ((plan specs pp x k device P σL).need + (plan specs pp x k device P σL).turn.flip) =>
          afterVal (EvL k G) (fun RL => probL specs pp x k device P G fuel
              (nextOf device σL (plan specs pp x k device P σL).turn RL
                (back c.bytes (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip)))
            (stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c.bytes)) := by
  unfold probL
  rw [prob_two]
  change flipAvg (listV specs pp x device σL fun _ => none) (fun r => afterVal (EvL k G) (fun R =>
      Game.avg fun c : Flip (plan specs pp x k device P σL).turn.flip => probL specs pp x k device P G fuel
        (nextOf device σL (plan specs pp x k device P σL).turn R c.bytes))
      (stepL specs pp x k device P σL r)) = _
  by_cases hI : (∃ m, entryV device S ppS xS σS (fun _ => none) = .flip m) ∧ below specs pp x k device σL = false
  · obtain ⟨⟨m, hm⟩, hb⟩ := hI
    rw [listV_flip S ppS xS hk hv h hb m hm, hm]
    simp only [flipAvg]
    congr 1
    funext c₀
    have hc : ∀ cb, listCoins specs pp x k device P S ppS xS σL σS c₀.randomness cb = c₀.randomness := by
      intro cb; simp [listCoins, hm, hb]
    simp only [hc]
    rw [avg_afterVal]
    congr 1
    funext RL
    exact (avg_back _ _ fun b => probL specs pp x k device P G fuel
      (nextOf device σL (plan specs pp x k device P σL).turn RL b)).symm
  · have hII : (∀ n, entryV device S ppS xS σS (fun _ => none) ≠ .flip n) ∨ below specs pp x k device σL = true := by
      cases hb : below specs pp x k device σL with
      | true => exact .inr rfl
      | false => exact .inl fun n hn => hI ⟨⟨n, hn⟩, hb⟩
    have hco : ∀ ρ cb, listCoins specs pp x k device P S ppS xS σL σS ρ cb = rF (plan specs pp x k device P σL) cb := by
      intro ρ cb
      rcases hII with hf | hb
      · exact coins_rF S ppS xS ρ cb hf
      · exact coins_below S ppS xS ρ cb hb
    simp only [hco]
    rw [flipAvg_const]
    have e := avg_split_rand (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip
      fun r b => afterVal (EvL k G) (fun RL => probL specs pp x k device P G fuel
        (nextOf device σL (plan specs pp x k device P σL).turn RL b)) (stepL specs pp x k device P σL r)
    refine Eq.trans ?_ e.symm
    conv_rhs => enter [1, c₁]; rw [avg_afterVal]
    by_cases hf : ∃ n, listV specs pp x device σL (fun _ => none) = .flip n
    · obtain ⟨n, hn⟩ := hf
      have hneed := need_eq (P := P) (listV_flip_need S ppS xS hk hv h hnd hII n hn)
      rw [hn]
      simp only [flipAvg]
      revert e
      generalize (plan specs pp x k device P σL).need = N at hneed ⊢
      subst hneed
      intro _
      rfl
    · have hr := listV_rand (specs := specs) (pp := pp) (x := x) (device := device) (σL := σL)
        (fun n hn => hf ⟨n, hn⟩)
      have hfl : ∀ f, flipAvg (listV specs pp x device σL fun _ => none) f = f fun _ => none := by
        intro f
        unfold flipAvg
        split
        · rename_i n hn; exact absurd ⟨n, hn⟩ hf
        · rfl
      rw [hfl]
      simp only [stepL, hr]
      rw [Game.avg_const]

include h in
omit hk hv in
/-- **The entry's game, one step**, against the prover against entry `k`, whose turn is the one its plan at the list's
state gives. -/
theorem probS_succ (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i →
      ¬ Uses S ppS xS i) (fuel : Nat) :
    probS specs pp x k device P S ppS xS G (fuel + 1) σS =
      flipAvg (entryV device S ppS xS σS (fun _ => none)) fun ρ =>
        afterVal (EvS G) (fun RS => Game.avg fun c : Flip (turnOf (plan specs pp x k device P σL)).flip =>
            probS specs pp x k device P S ppS xS G fuel
              (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c.bytes))
          (stepS specs pp x k device P S ppS xS σL σS ρ) := by
  have ht : (proverOf specs pp x k device P).turn device σS = turnOf (plan specs pp x k device P σL) := by
    show turnOf (plan specs pp x k device P (replay specs pp x k device P (seenAt device σS :: σS.seen))) = _
    rw [plan_agree specs pp x k device P h.replay hdisj]
  unfold probS
  rw [prob_two, ht]
  rfl

section OneEnd

variable (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i →
      ¬ Uses S ppS xS i)
  (ρS : Nat → Option ByteArray) (hρS : ∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρS n).isSome)
  (c : ByteArray)

include hk hv h hnd hρS

/-- **Where the entry's step ends its run**, both steps make the same move: where the list's ends its run too, its bit
is unchanged; where it goes on, the move is entry `k`'s verifier's bit, pushed in both. -/
theorem one_end (RS : Run) (h1 : stepS specs pp x k device P S ppS xS σL σS ρS = .inl RS) :
    (∀ RL, stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) = .inl RL →
      RL.bit = σL.run.bit) ∧
    (∀ RL, stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) = .inr RL →
      ∃ (place : Nat) (result : Flock.V Unit), entryV device S ppS xS σS ρS = .output [] place result ∧
        RS.bit = result.isOk ∧
        RS.log = σS.run.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          σS.run.log.size + σS.run.waits⟩ ∧
        RL.log = σL.run.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
          σS.run.log.size + σS.run.waits⟩) := by
  have hsend := sendAt_turnOf device σS σL (plan specs pp x k device P σL) h.count
  have hsend' : ∀ q spec pg bytes, sendAt device σS (turnOf (plan specs pp x k device P σL)) q spec pg bytes =
      sendAt device σL (plan specs pp x k device P σL).turn q spec pg bytes := fun q spec pg bytes => by rw [hsend]
  have same : ∀ q mv,
      pickOf (turnOf (plan specs pp x k device P σL)).first
        [(.verifier, entryV device S ppS xS σS ρS), (.prover, (turnOf (plan specs pp x k device P σL)).move)] =
          some (q, mv) →
      pickOf (plan specs pp x k device P σL).turn.first
        [(.verifier, listV specs pp x device σL (listCoins specs pp x k device P S ppS xS σL σS ρS c)),
          (.prover, (plan specs pp x k device P σL).turn.move)] = some (q, mv.under k) →
      (∀ RL, stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) = .inl RL →
        RL.bit = σL.run.bit) ∧
      (∀ RL, stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρS c) = .inr RL →
        ∃ (place : Nat) (result : Flock.V Unit), entryV device S ppS xS σS ρS = .output [] place result ∧
          RS.bit = result.isOk ∧
          RS.log = σS.run.log.push ⟨[], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
            σS.run.log.size + σS.run.waits⟩ ∧
          RL.log = σL.run.log.push ⟨[k], place, .verifier, [], if result.isOk then ACCEPT else REJECT,
            σS.run.log.size + σS.run.waits⟩) := by
    intro q mv hS hL
    refine ⟨fun RL h2 => same_inl_bit hL RL h2, fun RL h2 => ?_⟩
    simp only [stepL] at h2
    rcases same_inl (hsend' q) h.count hS hL RS h1 with ⟨RL', h2'⟩ | ⟨RL', place, result, h2', hq, hmv, hb, hlS, hlL⟩
    · rw [h2] at h2'; cases h2'
    · rw [h2] at h2'
      cases h2'
      subst hq hmv
      have hm := pickOf_mem hS
      simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
      rcases hm with ⟨-, hm⟩ | ⟨hq, -⟩
      · exact ⟨place, result, hm.symm, hb, hlS, hlL⟩
      · cases hq
  cases hpk : (plan specs pp x k device P σL).kind with
  | forward =>
    obtain ⟨q, mv, hS, hL⟩ := pick_fwd S ppS xS hk hv h hnd ρS hρS c hpk
    exact same q mv hS hL
  | low =>
    by_cases hre : real (entryV device S ppS xS σS ρS) = true
    · obtain ⟨hS, hL⟩ := pick_lowR S ppS xS hk hv h hnd ρS hρS c hpk hre
      exact same _ _ hS hL
    · simp only [Bool.not_eq_true] at hre
      obtain ⟨hS, hw, -⟩ := pick_lowW S ppS xS hk hv h hnd ρS hρS c hpk hre
      obtain ⟨R, hR⟩ := step_wait_inr (send := sendAt device σS (turnOf (plan specs pp x k device P σL)))
        (run := σS.run) hS hw
      simp only [stepS] at h1
      rw [hR] at h1; cases h1
  | junk =>
    obtain ⟨hS, -⟩ := pick_junk S ppS xS hk hv h hnd ρS hρS c hpk
    obtain ⟨R, hR⟩ := step_junk_inr (send := sendAt device σS (turnOf (plan specs pp x k device P σL)))
      (run := σS.run) hS rfl
    simp only [stepS] at h1
    rw [hR] at h1; cases h1

end OneEnd

section Induction

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : S.parties.contains .verifier = true)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)
  (J : State → State → Prop)
  (hJnd : ∀ σL σS, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b)
  (hJbit : ∀ σL σS, J σL σS → σL.run.bit = false)
  (hJacc : ∀ σL σS, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    ∀ r place (result : Flock.V Unit), listV specs pp x device σL r = .output [] place result → result.isOk = false)
  (hJnext : ∀ σL σS ρ c RS RL, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    (∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρ n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρ = .inr RS →
    stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL →
    J (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c))
  (hJafter : ∀ σL σS ρ c RS RL, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    (∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρ n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρ = .inl RS →
    stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL →
    ∀ fuel, probL specs pp x k device P G fuel (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip)) ≤
      Game.prob (EvS G) (.ret RS) PUnit.unit)

include hk hv hdisj hJnd hJbit hJacc hJnext hJafter in
/-- **The induction over the fuel**: from states the simulation relates and at which `J` holds, the list's game has
`EvL` with probability at most the entry's game has `EvS`, where `J` goes on with the simulation, entry `k`'s verifier
is never done and the list verifier never accepts while `J` holds, and once the entry's run ends the list's game is
bounded by its end. -/
theorem prob_le : ∀ fuel σL σS, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    probL specs pp x k device P G fuel σL ≤ probS specs pp x k device P S ppS xS G fuel σS
  | 0, σL, σS, hJ, _ => by
    have hb := hJbit σL σS hJ
    simp [probL, gameOf, playOf, Game.prob, EvL, hb]
  | fuel + 1, σL, σS, hJ, h => by
    have hnd := hJnd σL σS hJ h
    rw [prob_couple G hk hv h hnd, probS_succ G h hdisj]
    refine flipAvg_mono _ _ _ fun ρ hρ => ?_
    cases hs : stepS specs pp x k device P S ppS xS σL σS ρ with
    | inl RS =>
      refine (Game.avg_mono fun c => ?_).trans (Game.avg_const _).le
      cases hl : stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c.bytes) with
      | inl RL =>
        have hb := (one_end hk hv h hnd ρ hρ c.bytes RS hs).1 RL hl
        simp [afterVal, Game.prob, EvL, hb, hJbit σL σS hJ]
      | inr RL => exact hJafter σL σS ρ c.bytes RS RL hJ h hρ hs hl fuel
    | inr RS =>
      refine Game.avg_mono fun c => ?_
      cases hl : stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c.bytes) with
      | inl RL =>
        have hb : RL.bit = false := by
          rcases step_inl_out hl with hb | ⟨place, result, hp, hb⟩
          · rw [hb]; exact hJbit σL σS hJ
          · have hm := pickOf_mem hp
            simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
            rcases hm with ⟨-, hm⟩ | ⟨hq, -⟩
            · rw [hb]; exact hJacc σL σS hJ h _ place result hm.symm
            · cases hq
        simp [afterVal, Game.prob, EvL, hb]
      | inr RL =>
        exact prob_le fuel _ _ (hJnext σL σS ρ c.bytes RS RL hJ h hρ hs hl)
          (one_step S ppS xS hk hv h hdisj hnd ρ hρ c.bytes RS RL hs hl)

end Induction

end Fuel

section Sound

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover) (S : Spec) (ppS : S.Params) (xS : S.Statement) (G : Run → Prop)

/-- **An invariant of the simulation** against entry `k`: entry `k`'s verifier is never done and the list verifier
never accepts where it holds, the list's run has bit 0 there, it goes on with the simulation, and once the entry's run
ends the list's game has `EvL` with probability at most the entry's end has `EvS`. -/
structure Invariant (J : State → State → Prop) : Prop where
  nd : ∀ σL σS, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    ∀ b, entryV device S ppS xS σS (fun _ => none) ≠ .done b
  bit : ∀ σL σS, J σL σS → σL.run.bit = false
  acc : ∀ σL σS, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    ∀ r place (result : Flock.V Unit), listV specs pp x device σL r = .output [] place result → result.isOk = false
  next : ∀ σL σS ρ c RS RL, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    (∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρ n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρ = .inr RS →
    stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL →
    J (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf (plan specs pp x k device P σL)) RS c)
  after : ∀ σL σS ρ c RS RL, J σL σS → Rel specs pp x k (Uses S ppS xS) device P σL σS →
    (∀ n, entryV device S ppS xS σS (fun _ => none) = .flip n → (ρ n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρ = .inl RS →
    stepL specs pp x k device P σL (listCoins specs pp x k device P S ppS xS σL σS ρ c) = .inr RL →
    ∀ fuel, probL specs pp x k device P G fuel (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c (plan specs pp x k device P σL).need (plan specs pp x k device P σL).turn.flip)) ≤
      Game.prob (EvS G) (.ret RS) PUnit.unit

theorem entries_fst : ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs),
    (entries specs pp x).map Sigma.fst = specs
  | [], _, _ => rfl
  | S :: rest, (pp, pps), (x, xs) => by simp [entries, entries_fst rest pps xs]

theorem rel_empty (uses : String → Prop) : Rel specs pp x k uses device P {} {} where
  shared := by simp [Log.inside]
  count := rfl
  kept := fun _ _ => rfl
  arrival := fun _ => rfl
  replay := ⟨by simp [replay], rfl, fun _ _ _ => rfl, rfl, rfl, rfl⟩

variable {specs pp x k S ppS xS}

/-- **The list is sound for what entry `k` is sound for**, against the list prover `P`, where entry `k`'s parties are the
verifier and the prover, no other entry uses an id entry `k` uses, and an invariant of the simulation holds from the
start. -/
theorem list_sound_of_invariant (h2 : ∀ S ∈ specs, ∀ p ∈ S.parties, p = .prover ∨ p = .verifier)
    (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hparts : S.parties.Perm [.verifier, .prover])
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)
    (δ : ℝ≥0∞) (fuel : Nat)
    (hS : S.SoundFor ppS xS device fuel (fun run => G (resultOf run.log)) δ)
    (J : State → State → Prop) (hJ : Invariant specs pp x k device P S ppS xS G J) (h0 : J {} {}) :
    Game.prob (fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k)))
      ((Spec.list specs).game pp x device fuel) ((Spec.list specs).play pp x device fuel P) ≤ δ := by
  have hSmem : S ∈ specs := by
    have hmem := List.mem_of_getElem? hk
    have := List.mem_map_of_mem (f := Sigma.fst) hmem
    rwa [entries_fst specs pp x] at this
  have hpar : (Spec.list specs).parties = [.verifier, .prover] :=
    list_parties specs h2 ⟨S, hSmem, hparts.mem_iff.mpr (by simp)⟩
  have hv : S.parties.contains .verifier = true := by
    rw [List.contains_iff_mem]; exact hparts.mem_iff.mpr (by simp)
  have hL : Game.prob (fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k)))
      ((Spec.list specs).game pp x device fuel) ((Spec.list specs).play pp x device fuel P) =
      probL specs pp x k device P G fuel {} := by
    unfold probL Spec.game Spec.play
    rw [hpar]
    rfl
  have hSg : probS specs pp x k device P S ppS xS G fuel {} =
      Game.prob (fun run => run.bit = true ∧ ¬ G (resultOf run.log)) (S.game ppS xS device fuel)
        (S.play ppS xS device fuel (proverOf specs pp x k device P)) := by
    unfold probS Spec.game Spec.play
    rcases perm_two hparts with h | h <;> rw [h]
    · rfl
    · exact (prob_swap _ device _ _ fuel {}).symm
  rw [hL]
  refine (prob_le G hk hv hdisj J hJ.nd hJ.bit hJ.acc hJ.next hJ.after fuel {} {} h0 (rel_empty _ _ _ _ _ _ _)).trans ?_
  rw [hSg]
  exact (soundFor_iff S ppS xS device fuel _ δ).mp hS _

theorem all_iff (Q : (S : Spec) → S.Params → S.Statement → Nat → Prop) :
    ∀ (specs : List Spec) (pp : Specs.Params specs) (x : Specs.Statement specs) (n : Nat),
      Specs.All Q specs pp x n ↔ ∀ j (hj : j < (entries specs pp x).length),
        Q (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 (n + j)
  | [], _, _, _ => by simp [Specs.All, entries]
  | S :: rest, (pp, pps), (x, xs), n => by
    simp only [Specs.All, all_iff Q rest pps xs (n + 1), entries, List.length_cons]
    constructor
    · rintro ⟨h0, hr⟩ j hj
      cases j with
      | zero => simpa using h0
      | succ j =>
        have := hr j (by omega)
        simpa [Nat.add_assoc, Nat.add_comm 1 j] using this
    · intro h
      refine ⟨by simpa using h 0 (by omega), fun j hj => ?_⟩
      have := h (j + 1) (by omega)
      simpa [Nat.add_assoc, Nat.add_comm 1 j] using this

/-- **A list is sound for what an entry is sound for**, where an invariant of the simulation holds: `ListSoundFor` with
an invariant from the start against every list prover. -/
theorem listSoundFor_of_invariant (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement)
    (k : Nat) (G : Run → Prop) (δ : ℝ≥0∞) (h2 : ∀ S ∈ specs, ∀ p ∈ S.parties, p = .prover ∨ p = .verifier) :
    Specs.All (fun S ppS xS j => j = k → S.parties.Perm [.verifier, .prover] →
      (∀ device fuel, S.SoundFor ppS xS device fuel (fun run => G (resultOf run.log)) δ) →
      Specs.All (fun S' pp' x' j' => j' ≠ k → ∀ i, Uses S' pp' x' i → ¬ Uses S ppS xS i) specs pp x 0 →
      (∀ device P, ∃ J, J {} {} ∧ Invariant specs pp x k device P S ppS xS G J) →
      ∀ device fuel, (Spec.list specs).SoundFor pp x device fuel (fun run => G (resultOf (run.log.inside k))) δ)
      specs pp x 0 := by
  refine (all_iff _ specs pp x 0).mpr ?_
  intro j hj hjk hparts hS hall hInv device fuel
  rw [Nat.zero_add] at hjk
  subst hjk
  rw [soundFor_iff]
  intro P
  obtain ⟨J, h0, hJ⟩ := hInv device P
  have hk : (entries specs pp x)[j]? =
      some ⟨(entries specs pp x)[j].1, (entries specs pp x)[j].2.1, (entries specs pp x)[j].2.2⟩ :=
    List.getElem?_eq_getElem hj
  have hdisj : ∀ E j', (E, j') ∈ (entries specs pp x).zipIdx → j' ≠ j → ∀ i, Uses E.1 E.2.1 E.2.2 i →
      ¬ Uses (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 i := by
    intro E j' hE hj'
    have hE' := List.mem_zipIdx_iff_getElem?.mp hE
    have hj'l : j' < (entries specs pp x).length := by
      by_contra hc
      rw [List.getElem?_eq_none (by omega)] at hE'
      cases hE'
    rw [List.getElem?_eq_getElem hj'l] at hE'
    cases Option.some.inj hE'
    have := (all_iff _ specs pp x 0).mp hall j' hj'l
    exact this (by omega)
  exact list_sound_of_invariant device P G h2 hk hparts hdisj δ fuel (hS device fuel) J hJ h0

end Sound

end Core.Spec.ListSim
