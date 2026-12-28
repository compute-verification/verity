import Proofs.Flock.Argument.Spot.Through
import Proofs.Flock.Argument.Play

/-!
# Flock and masked Flock supply Core's `BaseSound`

Core's two-stage SPOT asks of its base argument `BaseSound`: for each false request, a COUNT of the values of the
fresh coins on which the transcript is accepted through that request. Here the base argument is `moves` and the count
is Flock's, over the uniform live coins of that request's session.

The transcripts covered are those in which the session of the false request is Core's run of Flock's graph against a
`Strategy`, a function of everything delivered to the prover's turns of that session so far. The coins before that
session, the verifier's message at its position 1 among them, are a prefix that fixes the strategy; the session's live
coins are uniform and independent of the prefix. A transcript that is an arbitrary function of all the coins is not
covered: its replies in that session may read the session's later coins.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Verity.Flock.Argument Verity.Security
open Rounds (Message)
open Rounds.Normalize (Transcript)
open Rounds.Execution (Strategy results)

/-! ## ONE execution -/

/-- **ONE run: a complete accepted sequence of messages is a verdict of one.** If every message of Core's run of a
profile's graph against `σ` arrived and the profile's decision accepts them, the run returns the verdict one. -/
theorem play_one (o : Verity.Flock.Argument.Ops) (s : Setting) (first : Message) (σ : Strategy) (ω : Live s) {ms : List Message}
    (arrived : (List.range s.schedule.turns.length).mapM
      (fun k => (results (playAtWith o s first σ ω).2)[k]?.join) = some ms)
    (ok : (decisionWith o s ms).isOk = true) :
    (playAtWith o s first σ ω).1 () = some [true] := by
  obtain ⟨ran, out⟩ := playAtWith_numbered o s first σ ω
  rw [out]
  unfold runAtWith protocolWith argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran arrived ⊢
  exact (Rounds.verdict_one_of (live_follows s _ first ω) ran).mpr ⟨ms, by simpa using arrived, ok⟩

/-! ## Counts over coins -/

theorem hits_perm {T : Type} {a b : List T} (same : a.Perm b) (event : T → Prop) : hits a event = hits b event :=
  same.countP_eq _

theorem hits_map {A T : Type} (l : List A) (f : A → T) (event : T → Prop) :
    hits (l.map f) event = hits l (fun a => event (f a)) := by
  simp [hits, List.countP_map, Function.comp_def]

theorem hits_flatMap_le {P T : Type} (prefixes : List P) (f : P → List T) (event : T → Prop) (κ : ℕ)
    (each : ∀ p ∈ prefixes, hits (f p) event ≤ κ) : hits (prefixes.flatMap f) event ≤ prefixes.length * κ := by
  induction prefixes with
  | nil => simp [hits]
  | cons p ps ih =>
    have one := each p (by simp)
    have rest := ih fun p mem => each p (by simp [mem])
    simp only [hits, List.flatMap_cons, List.countP_append, List.length_cons, Nat.succ_mul] at *
    omega

/-- Every value of a finite type once, as the Lean list Core's counts read. -/
noncomputable def every (Ω : Type) [Fintype Ω] : List Ω := (Finset.univ : Finset Ω).toList

/-- **From a probability to a count, on the same distribution.** An event of probability at most `β` over the uniform
distribution on `Ω` holds for at most `⌊|Ω| · β⌋` of its values; every value is counted, whatever the run does on it. -/
theorem hits_every_le {Ω : Type} [Fintype Ω] (event : Ω → Prop) {β : ℝ} (rare : Claims.Pr event ≤ β) :
    hits (every Ω) event ≤ ⌊(Fintype.card Ω : ℝ) * β⌋₊ := by
  classical
  have count : hits (every Ω) event = (Finset.univ.filter event).card := by
    unfold hits every
    rw [List.countP_eq_length_filter, ← Finset.length_toList]
    exact (List.Perm.length_eq (by
      rw [← Multiset.coe_eq_coe, ← Multiset.filter_coe, Finset.coe_toList, Finset.coe_toList, Finset.filter_val])).symm
  rw [count]
  apply Nat.le_floor
  by_cases empty : Fintype.card Ω = 0
  · have none : (Finset.univ.filter event).card = 0 := by
      have := Finset.card_le_univ (Finset.univ.filter event); omega
    have zero : Claims.Pr event = 0 := by simp [Claims.Pr, Claims.prUniform, empty]
    simp [none, empty]
  · have pos : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Nat.pos_of_ne_zero empty
    have : ((Finset.univ.filter event).card : ℝ) / Fintype.card Ω ≤ β := by
      simpa [Claims.Pr, Claims.prUniform] using rare
    calc ((Finset.univ.filter event).card : ℝ) = (Finset.univ.filter event).card / Fintype.card Ω * Fintype.card Ω := by
          field_simp
      _ ≤ β * Fintype.card Ω := by gcongr
      _ = Fintype.card Ω * β := mul_comm _ _

/-! ## The sessions covered -/

/-- **Request `i` of the transcripts `tail` is a session of a profile of Flock**, for the request `q`, with at most
`κ` accepting values of its live coins for each prefix.

* `s` is Flock's setting for the request, with the turns every request has, and `reads` says that `check` on this
  request decides as the profile's decision for `s` does.
* `split`: the coins are, in some order, every prefix in `prefixes` joined with every value of the session's live
  coins: the live coins are uniform and independent of the prefix.
* `first p` is the verifier's message at position 1 of the session and `σ p` the prover: both are fixed by the prefix.
* `generated`: whenever the transcript's part for request `i` is one message per turn, each of its width, those are
  the messages of Core's run of the profile's graph against `σ p` on the coins `first p` and `ω`. A run in which a
  message is missing shows no such part.
* `rare`: for each prefix, at most `κ` values of the live coins on which that run returns the verdict one. -/
structure Session (o : Verity.Flock.Argument.Ops) (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) {T : Type}
    (coins : List T) (tail : T → Transcript Ask "verifier") (i : ℕ) (q : Message) (κ : ℕ) where
  s : Setting
  P : Type
  prefixes : List P
  join : P → Live s → T
  first : P → Message
  σ : P → Strategy
  turns_eq : s.schedule.turns = turns
  reads : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true
  split : coins.Perm (prefixes.flatMap fun p => (every (Live s)).map (join p))
  generated : ∀ p ω ms rest, (tail (join p ω)).drop (i * turns.length) = entries 0 turns ms ++ rest →
    Fits widths 0 turns ms →
    (List.range turns.length).mapM (fun k => (results (playAtWith o s (first p) (σ p) ω).2)[k]?.join) = some ms
  rare : ∀ p ∈ prefixes, hits (every (Live s)) (fun ω => (playAtWith o s (first p) (σ p) ω).1 () = some [true]) ≤ κ

/-- **Core's `BaseSound` for a profile of Flock: a COUNT over the coins.** Let every false request `q` at an index
`i` be a session of the profile (`Session`) with at most `κ` accepting values of its live coins for each of its
prefixes, and `prefixes.length * κ ≤ δ`. Then for each false request at most `δ` of the coins give a transcript that
Core's replay of `moves` accepts through that request. Nothing is assumed of the other requests or of the transcript
outside that request's part. -/
theorem baseSound_moves (o : Verity.Flock.Argument.Ops) {n : ℕ} (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool)
    (claim : Message → Prop) (qs : List Message) {T : Type} (coins : List T)
    (tail : T → Transcript Ask "verifier") (δ : ℕ)
    (sessions : ∀ (i : Fin n) (q : Message), qs[i.val]? = some q → ¬claim q →
      ∃ κ, ∃ S : Session o widths turns check coins tail i.val q κ, S.prefixes.length * κ ≤ δ) :
    BaseSound (fun _ : Fin n => moves widths turns check) claim qs coins tail δ := by
  intro i q asked falseClaim
  obtain ⟨κ, S, small⟩ := sessions i q asked falseClaim
  refine Nat.le_trans ?_ small
  rw [hits_perm S.split]
  refine hits_flatMap_le _ _ _ _ fun p mem => ?_
  rw [hits_map]
  refine Nat.le_trans (hits.mono _ fun ω through => ?_) (S.rare p mem)
  obtain ⟨q', ms, rest, asked', fits, part, ok⟩ := acceptsThrough_moves through
  cases Option.some.inj (asked.symm.trans asked')
  have arrived := S.generated p ω ms rest part fits
  rw [← congrArg List.length S.turns_eq] at arrived
  exact play_one o S.s (S.first p) (S.σ p) ω arrived (S.reads ms ok)

end FlockArgument.Spot
