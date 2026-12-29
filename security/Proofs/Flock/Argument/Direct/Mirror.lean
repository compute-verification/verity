import evidence.Constructions.Flock.Prover.Reduce

/-!
# The verifier reads what the prover recorded

`Mirrors y s v t`: from the prover's transcript `s` to `t`, the verifier's action `y`, run on any rounds `R` that hold
`t`'s (`Reads`: the same counts, coins and bytes, as a record keeps them), returns `v` and moves the same way. Each prover action is paired with the verifier's:
an absorb with the same absorb (`mirror_lift`), a squeeze with the replayed squeeze (`mirror_squeeze`), and a
sumcheck's rounds with the verifier's rounds (`rounds_mirror`), whose claim is the verifier's fold over the messages it
reads, at the coins the prover drew.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open Verity.Local (steps)

/-- The verifier's view of the prover's transcript `t`, on the recorded rounds `R`. -/
def view (R : Array Round) (t : Transcript) : Transcript := ⟨R, t.k, t.pending⟩

/-- Every round recorded is read. -/
def Synced (t : Transcript) : Prop := t.k = t.rounds.size

/-- The rounds `R` hold each of `P`'s: its count, its coins and its bytes. Its digest is not read where bytes are kept. -/
def Reads (P R : Array Round) : Prop :=
  ∀ (k : Nat) (ρ : Round), P[k]? = some ρ → ∃ r : Round, R[k]? = some r ∧ r.n = ρ.n ∧ r.coins = ρ.coins ∧ r.bytes = ρ.bytes

theorem Reads.refl (P : Array Round) : Reads P P := fun _ ρ h => ⟨ρ, h, rfl, rfl, rfl⟩

theorem Reads.of_prefix {P P' R : Array Round} (h : Reads P' R) (hp : P.toList <+: P'.toList) : Reads P R := by
  intro k ρ hk
  refine h k ρ ?_
  obtain ⟨l, hl⟩ := hp
  obtain ⟨hlt, -⟩ := Array.getElem?_eq_some_iff.1 hk
  rw [← Array.getElem?_toList, ← hl, List.getElem?_append_left (by simpa using hlt), Array.getElem?_toList]
  exact hk

/-- **The pairing**: from a synced `s`, the prover reached the synced `t` keeping `s`'s rounds, and on any `R`
that holds `t`'s rounds the verifier's `y` returns `v` from `s`'s view to `t`'s. -/
def Mirrors {α : Type} (y : TM α) (s : Transcript) (v : α) (t : Transcript) : Prop :=
  Synced s → s.rounds.toList <+: t.rounds.toList ∧ Synced t ∧
    ∀ R : Array Round, Reads t.rounds R → y (view R s) = .ok (v, view R t)

section Pairing

variable {α β : Type}

theorem run_bind {x : TM α} {f : α → TM β} {u u' : Transcript} {a : α} (h : x u = .ok (a, u')) :
    (x >>= f) u = f a u' := by
  show (do let (a, s) ← x u; f a s) = _
  rw [h]
  rfl

theorem Mirrors.pure (v : α) (s : Transcript) : Mirrors (pure v) s v s :=
  fun hs => ⟨List.prefix_refl _, hs, fun _ _ => rfl⟩

theorem Mirrors.bind {y : TM α} {g : α → TM β} {s t u : Transcript} {a : α} {b : β} (h₁ : Mirrors y s a t)
    (h₂ : Mirrors (g a) t b u) : Mirrors (y >>= g) s b u := by
  intro hs
  obtain ⟨p₁, st, r₁⟩ := h₁ hs
  obtain ⟨p₂, su, r₂⟩ := h₂ st
  exact ⟨p₁.trans p₂, su, fun R hR => by rw [run_bind (r₁ R (hR.of_prefix p₂)), r₂ R hR]⟩

/-- A verifier step that reads no round and returns. -/
theorem Mirrors.lift {x : V α} {g : α → TM β} {s t : Transcript} {a : α} {b : β} (hx : x = .ok a)
    (h : Mirrors (g a) s b t) : Mirrors ((liftM x : TM α) >>= g) s b t := by
  subst hx
  exact h

theorem Mirrors.map {y : TM α} {f : α → β} {s t : Transcript} {a : α} (h : Mirrors y s a t) :
    Mirrors (f <$> y) s (f a) t := by
  rw [map_eq_pure_bind]
  exact h.bind (Mirrors.pure _ _)

end Pairing

/-! ## The prover's actions, paired -/

section Prover

open Verity.Flock.Argument.Prover

variable {C : Type} (ch : Channel C) {α β : Type}

/-- A peeled bind of the prover. -/
theorem go_bind_ok {x : PM C α} {f : α → PM C β} {s : Talk C} {out : (β × Transcript) × C}
    (h : go (x >>= f) s = .ok out) : ∃ r, go x s = .ok r ∧ go (f r.1.1) (after_ r) = .ok out := by
  rw [go_bind] at h
  cases e : go x s with
  | error _ => rw [e] at h; cases h
  | ok r => rw [e] at h; exact ⟨r, rfl, h⟩

theorem go_pure_ok {a a' : α} {s : Talk C} {t : Transcript} {c : C} (h : go (pure a : PM C α) s = .ok ((a', t), c)) :
    a' = a ∧ t = s.1 ∧ c = s.2 := by
  cases h
  exact ⟨rfl, rfl, rfl⟩

/-- An action on what has been absorbed only, lifted into the prover, is the verifier's own. -/
theorem mirror_lift (f : ByteArray → ByteArray) {s : Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : go (liftTM (modify fun t : Transcript => { t with pending := f t.pending }) : PM C Unit) s = .ok ((v, t), c)) :
    Mirrors (modify fun t : Transcript => { t with pending := f t.pending }) s.1 v t ∧ c = s.2 := by
  cases h
  exact ⟨fun hs => ⟨List.prefix_refl _, hs, fun _ _ => rfl⟩, rfl⟩

theorem mirror_liftM {x : V α} {s : Talk C} {v : α} {t : Transcript} {c : C}
    (h : go (liftM x : PM C α) s = .ok ((v, t), c)) : x = .ok v ∧ t = s.1 ∧ c = s.2 := by
  cases x with
  | error _ => cases h
  | ok a => cases h; exact ⟨rfl, rfl, rfl⟩

theorem mirror_label (l : String) {s : Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : go (liftTM (label l) : PM C Unit) s = .ok ((v, t), c)) : Mirrors (label l) s.1 v t :=
  (mirror_lift (fun p => p ++ header 2 0 l.toUTF8.size ++ padded l.toUTF8) h).1

theorem mirror_absorbBytes (b : ByteArray) {s : Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : go (liftTM (absorbBytes b) : PM C Unit) s = .ok ((v, t), c)) : Mirrors (absorbBytes b) s.1 v t :=
  (mirror_lift (fun p => p ++ header 5 0 b.size ++ padded b) h).1

theorem mirror_absorbF (x : F128) {s : Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : go (liftTM (absorbF x) : PM C Unit) s = .ok ((v, t), c)) : Mirrors (absorbF x) s.1 v t :=
  (mirror_lift (fun p => F128.pushBytes (p ++ header 3 1 1) x) h).1

theorem mirror_absorbSlice (xs : Array F128) {s : Talk C} {v : Unit} {t : Transcript} {c : C}
    (h : go (liftTM (absorbSlice xs) : PM C Unit) s = .ok ((v, t), c)) : Mirrors (absorbSlice xs) s.1 v t :=
  (mirror_lift (fun p => xs.foldl F128.pushBytes (p ++ header 3 2 xs.size)) h).1

/-- **A squeeze**: the prover records the round its coins answer, and the verifier, reading it, draws the same coins. -/
theorem mirror_squeeze (kind : UInt8) (n : Nat) {s : Talk C} {v : Array F128} {t : Transcript} {c : C}
    (h : go (squeezeP ch kind n) s = .ok ((v, t), c)) : Mirrors (Transcript.squeeze kind n) s.1 v t := by
  intro hs
  unfold squeezeP go at h
  by_cases hn : n = 0
  · subst hn
    cases h
    exact ⟨List.prefix_refl _, hs, fun _ _ => rfl⟩
  · simp only [hn, ↓reduceIte] at h
    simp only [StateT.run] at h
    change StateT.run (_ >>= _) s.2 = _ at h
    rw [StateT.run_bind] at h
    cases e : (ch.round (framed s.1 kind n)).run s.2 with
    | error _ => rw [e] at h; cases h
    | ok r =>
      rw [e] at h
      cases h
      have hs' : s.1.k = s.1.rounds.size := hs
      refine ⟨by simp [List.prefix_append], by simp [Synced, hs'], fun R hR => ?_⟩
      obtain ⟨q, hget, hn', hc', hb'⟩ := hR s.1.k
        ⟨n, ByteArray.empty, (Array.range n).map r.1, some (framed s.1 kind n)⟩ (by simp [hs'])
      show Transcript.squeeze kind n ⟨R, s.1.k, s.1.pending⟩ = _
      unfold Transcript.squeeze
      simp only [hn, ↓reduceIte, hget]
      have hc : framed ⟨R, s.1.k, s.1.pending⟩ kind n = framed s.1 kind n := rfl
      simp [hc, hn', hc', hb', Round.answers, view]

theorem squeeze_size (kind : UInt8) (n : Nat) {s : Talk C} {v : Array F128} {t : Transcript} {c : C}
    (h : go (squeezeP ch kind n) s = .ok ((v, t), c)) : v.size = n := by
  unfold squeezeP go at h
  by_cases hn : n = 0
  · subst hn
    cases h
    rfl
  · simp only [hn, ↓reduceIte] at h
    simp only [StateT.run] at h
    change StateT.run (_ >>= _) s.2 = _ at h
    rw [StateT.run_bind] at h
    cases e : (ch.round (framed s.1 kind n)).run s.2 with
    | error _ => rw [e] at h; cases h
    | ok r => rw [e] at h; cases h; simp

theorem mirror_sample {s : Talk C} {v : F128} {t : Transcript} {c : C}
    (h : go (sampleP ch) s = .ok ((v, t), c)) : Mirrors Transcript.sample s.1 v t := by
  unfold sampleP at h
  obtain ⟨r, h₁, h₂⟩ := go_bind_ok h
  obtain ⟨rfl, rfl, -⟩ := go_pure_ok h₂
  exact (mirror_squeeze ch 1 1 h₁).bind (Mirrors.pure _ _)

/-- A sent message is answered by the verifier's challenge. -/
theorem mirror_challenge {g : F128 × F128} {s : Talk C} {v : F128} {t : Transcript} {c : C}
    (h : go (Verity.Flock.Argument.Prover.challenge ch g) s = .ok ((v, t), c)) :
    Mirrors (Verity.Flock.Argument.Verifier.challenge g) s.1 v t := by
  unfold Verity.Flock.Argument.Prover.challenge at h
  obtain ⟨r₁, h₁, h⟩ := go_bind_ok h
  obtain ⟨r₂, h₂, h⟩ := go_bind_ok h
  obtain ⟨m₁, -⟩ := mirror_lift (fun p => F128.pushBytes (p ++ header 3 1 1) g.1) h₁
  obtain ⟨m₂, -⟩ := mirror_lift (fun p => F128.pushBytes (p ++ header 3 1 1) g.2) h₂
  exact m₁.bind (m₂.bind (mirror_sample ch h))

theorem steps_succ {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type} (step : Nat → σ → m σ) (n : Nat)
    (a : σ) : steps step (n + 1) a = steps step n a >>= step n := by
  simp only [steps, List.range'_concat, List.foldlM_append, Nat.zero_add, Nat.one_mul, List.foldlM_cons,
    List.foldlM_nil, bind_pure]

end Prover

/-! ## A sumcheck's rounds, paired -/

section Rounds

open Verity.Flock.Argument

variable {C : Type} (ch : Prover.Channel C) {T A : Type}

/-- The prover's tables after `i` rounds, folded at the coins `ρ`. -/
def track (fold : F128 → T → T) (ρ : Nat → F128) (t₀ : T) : Nat → T
  | 0 => t₀
  | i + 1 => fold (ρ i) (track fold ρ t₀ i)

/-- The verifier's claim after `i` rounds, on the messages it reads and the coins `ρ`. -/
def claimAt (v : Verifier.Sumcheck A) (coordinates : Array F128) (P : _root_.Flock.Proof) (ρ : Nat → F128) (x : A) :
    Nat → A
  | 0 => x
  | i + 1 => v.next i coordinates (claimAt v coordinates P ρ x i) (v.message P i) (ρ i)

/-- Round `i`'s message as sent. -/
def sentAt (send : Prover.Sends) (p : Prover.Sumcheck T) (i : Nat) (g : F128 × F128) : F128 × F128 :=
  (send.one (p.slot i 0) g.1, send.one (p.slot i 1) g.2)

theorem track_congr (fold : F128 → T → T) {ρ ρ' : Nat → F128} (t₀ : T) :
    ∀ n, (∀ i < n, ρ i = ρ' i) → track fold ρ t₀ n = track fold ρ' t₀ n
  | 0, _ => rfl
  | n + 1, h => by
    simp only [track, h n (by omega), track_congr fold t₀ n fun i hi => h i (by omega)]

theorem claimAt_congr (v : Verifier.Sumcheck A) (coordinates : Array F128) (P : _root_.Flock.Proof) {ρ ρ' : Nat → F128}
    (x : A) : ∀ n, (∀ i < n, ρ i = ρ' i) → claimAt v coordinates P ρ x n = claimAt v coordinates P ρ' x n
  | 0, _ => rfl
  | n + 1, h => by
    simp only [claimAt, h n (by omega), claimAt_congr v coordinates P x n fun i hi => h i (by omega)]

theorem push_get_lt {α : Type} [Inhabited α] (a : Array α) (x : α) {i : Nat} (hi : i < a.size) :
    (a.push x)[i]! = a[i]! := by
  simp [getElem!_pos, hi, Array.getElem_push_lt, Nat.lt_succ_of_lt hi]

theorem push_get_eq {α : Type} [Inhabited α] (a : Array α) (x : α) : (a.push x)[a.size]! = x := by
  simp [getElem!_pos]

/-- **A sumcheck's rounds, paired**: the prover's `n` rounds from the tables `tb` record their coins, fold the tables
at them and send each round's message on the folded tables; and wherever the proof's messages are the ones sent, the
verifier's rounds from the claim `x` read them at the same coins and end at its fold. -/
theorem rounds_mirror (p : Prover.Sumcheck T) (send : Prover.Sends) (v : Verifier.Sumcheck A)
    (coordinates vcoords : Array F128) (P : _root_.Flock.Proof) (tb : T) (x : A) :
    ∀ n (s : Prover.Talk C) res t c,
      Prover.go (steps (p.round ch send coordinates) n (tb, #[], #[])) s = .ok ((res, t), c) →
      res.2.1.size = n ∧ res.2.2.size = n ∧ res.1 = track p.fold (fun i => res.2.1[i]!) tb n ∧
      (∀ i < n, res.2.2[i]! = sentAt send p i (p.message i coordinates (track p.fold (fun i => res.2.1[i]!) tb i))) ∧
      ((∀ i < n, v.message P i = res.2.2[i]!) →
        Mirrors (steps (v.round vcoords P) n (x, #[])) s.1
          (claimAt v vcoords P (fun i => res.2.1[i]!) x n, res.2.1) t)
  | 0, s, res, t, c, h => by
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok h
    exact ⟨rfl, rfl, rfl, fun _ h => absurd h (Nat.not_lt_zero _), fun _ => Mirrors.pure _ _⟩
  | n + 1, s, res, t, c, h => by
    rw [steps_succ] at h
    obtain ⟨mid, h₁, h⟩ := go_bind_ok h
    obtain ⟨hc, hm, htb, hmsg, hmir⟩ := rounds_mirror p send v coordinates vcoords P tb x n s _ _ _ h₁
    unfold Prover.Sumcheck.round at h
    obtain ⟨r, h₂, h⟩ := go_bind_ok h
    obtain ⟨rfl, rfl, -⟩ := go_pure_ok h
    have hρ : ∀ i < n, (mid.1.1.2.1.push r.1.1)[i]! = mid.1.1.2.1[i]! := fun i hi => push_get_lt _ _ (by rw [hc]; exact hi)
    have hlast : (mid.1.1.2.1.push r.1.1)[n]! = r.1.1 := by rw [← hc]; exact push_get_eq _ _
    have htr : track p.fold (fun i => (mid.1.1.2.1.push r.1.1)[i]!) tb n =
        track p.fold (fun i => mid.1.1.2.1[i]!) tb n := track_congr _ _ n hρ
    refine ⟨by simp [hc], by simp [hm], ?_, fun i hi => ?_, fun hP => ?_⟩
    · simp only [track, hlast, htr, ← htb]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
      · rw [push_get_lt _ _ (by rw [hm]; exact hi), hmsg i hi,
          track_congr p.fold tb i fun j hj => (hρ j (by omega)).symm]
      · rw [← hm, push_get_eq, hm, htr, ← htb]
        rfl
    · have hP' : ∀ i < n, v.message P i = mid.1.1.2.2[i]! := fun i hi => by
        rw [hP i (by omega), push_get_lt _ _ (by rw [hm]; exact hi)]
      have hn : v.message P n = sentAt send p n (p.message n coordinates mid.1.1.1) := by
        rw [hP n (by omega), ← hm, push_get_eq]
        rfl
      rw [steps_succ]
      refine (hmir hP').bind ?_
      unfold Verifier.Sumcheck.round
      rw [hn]
      refine (mirror_challenge ch h₂).bind ?_
      have e : claimAt v vcoords P (fun i => (mid.1.1.2.1.push r.1.1)[i]!) x (n + 1) =
          v.next n vcoords (claimAt v vcoords P (fun i => mid.1.1.2.1[i]!) x n)
            (sentAt send p n (p.message n coordinates mid.1.1.1)) r.1.1 := by
        rw [claimAt, hlast, claimAt_congr v vcoords P x n hρ, hn]
      rw [e]
      exact Mirrors.pure _ _

end Rounds

end FlockArgument.Direct
