module

public import Proofs.Properties.Spec.ListOne

/-!
# A list's soundness from an entry's: the induction over the fuel

`prob_two` unfolds one step of the game of two parties, the verifier and the prover, as an average over the coins the
verifier flips (`flipAvg`) of the value once the step is made (`afterVal`).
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

theorem flip_randomness_front (n : Nat) (bytes : ByteArray) :
    (fun m => if m = n then some (front bytes n) else none) = fun m => if m = n then some (front bytes n) else none :=
  rfl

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

end Fuel

end Core.Spec.ListSim
