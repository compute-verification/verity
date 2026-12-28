import Proofs.Flock.Argument.Spot.Interaction
import security.Proofs.Protocols.Normalize

/-!
# Core's replay of Flock's interaction

Statements about ONE execution: what Core's `replay` of `moves` consumes from one transcript and what it returns.
-/

set_option autoImplicit false

namespace Verity.Flock.Argument

open Rounds Rounds.Normalize

/-- The transcript entries of the turns from position `i` carrying the messages `ms`: a reply has no sender tag, coins
carry their slot. -/
def entries : Nat → List Turn → List Rounds.Message → Transcript Ask "verifier"
  | i, .reply :: ts, m :: ms => (none, m) :: entries (i + 1) ts ms
  | i, .coins bits :: ts, m :: ms => (some (.coins i, bits), m) :: entries (i + 1) ts ms
  | _, _, _ => []

/-- One message per turn from position `i`, each of its width: a reply `widths i` bits, coins their turn's. -/
def Fits (widths : Nat → Nat) : Nat → List Turn → List Rounds.Message → Prop
  | _, [], [] => True
  | i, .reply :: ts, m :: ms => m.length = widths i ∧ Fits widths (i + 1) ts ms
  | i, .coins bits :: ts, m :: ms => m.length = bits ∧ Fits widths (i + 1) ts ms
  | _, _, _ => False

theorem Fits.length {widths : Nat → Nat} : ∀ {i : Nat} {turns : List Turn} {ms : List Rounds.Message},
    Fits widths i turns ms → ms.length = turns.length
  | _, [], [], _ => rfl
  | _, [], _ :: _, h => nomatch h
  | _, .reply :: _, [], h => nomatch h
  | _, .coins _ :: _, [], h => nomatch h
  | _, .reply :: _, _ :: _, h => congrArg (· + 1) h.2.length
  | _, .coins _ :: _, _ :: _, h => congrArg (· + 1) h.2.length

theorem entries_length {widths : Nat → Nat} : ∀ {i : Nat} {turns : List Turn} {ms : List Rounds.Message},
    Fits widths i turns ms → (entries i turns ms).length = turns.length
  | _, [], [], _ => rfl
  | _, [], _ :: _, h => nomatch h
  | _, .reply :: _, [], h => nomatch h
  | _, .coins _ :: _, [], h => nomatch h
  | _, .reply :: _, _ :: _, h => congrArg (· + 1) (entries_length h.2)
  | _, .coins _ :: _, _ :: _, h => congrArg (· + 1) (entries_length h.2)

variable {S α : Type} {k : Nat}

open Classical in
/-- Where `replay` reads an entry: the next one must carry this tag and width, and the rest replays on. -/
private theorem taken (tag : Option (Ask "verifier" Rounds.Message × Nat)) (width : Nat)
    (step : StateT (Transcript Ask "verifier") Option (Fin 1 → Rounds.Message))
    (next : Rounds.Message → StateT (Transcript Ask "verifier") Option (Fin 1 → Rounds.Message))
    (nil : step.run [] = none)
    (cons : ∀ sender msg es,
      step.run ((sender, msg) :: es) = if sender = tag ∧ msg.length = width then (next msg).run es else none)
    (ts rest : Transcript Ask "verifier") (out : Fin 1 → Rounds.Message) :
    step.run ts = some (out, rest) ↔
      ∃ m es, ts = (tag, m) :: es ∧ m.length = width ∧ (next m).run es = some (out, rest) := by
  cases ts with
  | nil => simp [nil]
  | cons e es =>
    obtain ⟨sender, msg⟩ := e
    rw [cons sender msg es]
    by_cases h : sender = tag ∧ msg.length = width
    · rw [ite_eq_left h]
      constructor
      · intro ran; exact ⟨msg, es, by rw [h.1], h.2, ran⟩
      · rintro ⟨m, es', same, _, ran⟩
        cases same
        exact ran
    · rw [ite_eq_right h]
      constructor
      · intro no; exact nomatch no
      · rintro ⟨m, es', same, len, _⟩
        cases same
        exact absurd ⟨rfl, len⟩ h

theorem replay_reply (width : Nat) (request : Ask "prover" α)
    (f : α → (Fin k → Rounds.Message) → Option Rounds.Message) (args : Fin k → S)
    (rest : Interaction Ask "prover" "verifier" (S ⊕ Unit) (Fin 1)) (x : S → Rounds.Message)
    (ts left : Transcript Ask "verifier") (out : Fin 1 → Rounds.Message) :
    (replay (.apply (.reply width request f) args rest) x).run ts = some (out, left) ↔
      ∃ m es, ts = (none, m) :: es ∧ m.length = width ∧
        (replay rest (Sum.elim x fun _ => m)).run es = some (out, left) :=
  taken none width _ (fun m => replay rest (Sum.elim x fun _ => m)) rfl
    (fun sender msg es => by
      show (Bind.bind (m := Option) (@guard Option _ (sender = none ∧ msg.length = width) _ >>= fun _ => pure (msg, es))
        fun p : Rounds.Message × Transcript Ask "verifier" => (replay rest (Sum.elim x fun _ => p.1)).run p.2) = _
      by_cases h : sender = none ∧ msg.length = width
      · simp [guard, h]
      · simp only [guard, h, ite_false]
        rfl) ts left out

open Classical in
theorem replay_challenge (slot : Ask "verifier" Rounds.Message × Nat) (args : Fin 0 → S)
    (rest : Interaction Ask "prover" "verifier" (S ⊕ Unit) (Fin 1)) (x : S → Rounds.Message)
    (ts left : Transcript Ask "verifier") (out : Fin 1 → Rounds.Message) :
    (replay (.apply (.challenge slot) args rest) x).run ts = some (out, left) ↔
      ∃ m es, ts = (some slot, m) :: es ∧ m.length = slot.2 ∧
        (replay rest (Sum.elim x fun _ => m)).run es = some (out, left) :=
  taken (some slot) slot.2 _ (fun m => replay rest (Sum.elim x fun _ => m)) rfl
    (fun sender msg es => by
      show (Bind.bind (m := Option) (@guard Option _ (sender = some slot ∧ msg.length = slot.2) _ >>= fun _ => pure (msg, es))
        fun p : Rounds.Message × Transcript Ask "verifier" => (replay rest (Sum.elim x fun _ => p.1)).run p.2) = _
      by_cases h : sender = some slot ∧ msg.length = slot.2
      · simp [guard, h]
      · simp only [guard, h, ite_false]
        rfl) ts left out

theorem replay_compute (f : (Fin k → Rounds.Message) → Rounds.Message) (args : Fin k → S)
    (x : S → Rounds.Message) :
    replay (I := Ask) (p := "prover") (v := "verifier") (Y := Fin 1)
      (.apply (.compute f) args (.ret fun _ => .inr ())) x = pure fun _ => f (x ∘ args) := rfl

theorem ofFn_wired {i : Nat} (w : Fin (1 + i) → S) (x : S → Rounds.Message) (m : Rounds.Message) :
    List.ofFn ((Sum.elim x fun _ => m) ∘ wired w) = List.ofFn (x ∘ w) ++ [m] := by
  apply List.ext_getElem
  · simp
  · intro j h₁ h₂
    simp only [List.length_ofFn] at h₁
    simp only [List.getElem_ofFn, Function.comp, wired]
    by_cases lt : j < 1 + i
    · simp [lt, List.getElem_append_left]
    · have at_end : j = 1 + i := by omega
      subst at_end
      simp

/-- `replay` of the turns from position `i`, on ONE transcript: it succeeds exactly when the transcript starts with one
entry per turn, in order, each with its tag and width, and it then returns the verdict on the scope's messages followed
by those and leaves what follows them. -/
theorem replay_movesWired (widths : Nat → Nat) (check : List Rounds.Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S) (x : S → Rounds.Message)
      (ts rest : Transcript Ask "verifier") (out : Fin 1 → Rounds.Message),
      (replay (movesWired widths check i w turns) x).run ts = some (out, rest) ↔
        ∃ ms, Fits widths i turns ms ∧ ts = entries i turns ms ++ rest ∧
          out = fun _ => [check (List.ofFn (x ∘ w) ++ ms)]
  | [], i, S, w, x, ts, rest, out => by
    rw [movesWired, replay_compute]
    constructor
    · intro h
      simp only [StateT.run_pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
      exact ⟨[], trivial, by rw [h.2]; rfl, by simp [← h.1]⟩
    · rintro ⟨ms, fits, rfl, rfl⟩
      cases ms with
      | nil => simp
      | cons _ _ => exact nomatch fits
  | .reply :: turns, i, S, w, x, ts, rest, out => by
    rw [movesWired, replay_reply]
    constructor
    · rintro ⟨m, es, rfl, len, ran⟩
      obtain ⟨ms, fits, rfl, rfl⟩ := (replay_movesWired widths check turns (i + 1) (wired w) _ _ _ _).mp ran
      exact ⟨m :: ms, ⟨len, fits⟩, rfl, by rw [ofFn_wired, List.append_assoc]; rfl⟩
    · rintro ⟨ms, fits, rfl, rfl⟩
      cases ms with
      | nil => exact nomatch fits
      | cons m ms =>
        refine ⟨m, entries (i + 1) turns ms ++ rest, rfl, fits.1, ?_⟩
        exact (replay_movesWired widths check turns (i + 1) (wired w) _ _ _ _).mpr
          ⟨ms, fits.2, rfl, by rw [ofFn_wired, List.append_assoc]; rfl⟩
  | .coins bits :: turns, i, S, w, x, ts, rest, out => by
    rw [movesWired, replay_challenge]
    constructor
    · rintro ⟨m, es, rfl, len, ran⟩
      obtain ⟨ms, fits, rfl, rfl⟩ := (replay_movesWired widths check turns (i + 1) (wired w) _ _ _ _).mp ran
      exact ⟨m :: ms, ⟨len, fits⟩, rfl, by rw [ofFn_wired, List.append_assoc]; rfl⟩
    · rintro ⟨ms, fits, rfl, rfl⟩
      cases ms with
      | nil => exact nomatch fits
      | cons m ms =>
        refine ⟨m, entries (i + 1) turns ms ++ rest, rfl, fits.1, ?_⟩
        exact (replay_movesWired widths check turns (i + 1) (wired w) _ _ _ _).mpr
          ⟨ms, fits.2, rfl, by rw [ofFn_wired, List.append_assoc]; rfl⟩

/-- **Core's replay of Flock's interaction, on ONE transcript.** `replay` of `moves` on the request `q` returns the
verdict one and leaves `rest` exactly when the transcript is one entry per turn, in order, a reply untagged and
`widths i` bits and coins tagged with their slot and of their width, followed by `rest`, and `check` holds of the
request followed by those messages. -/
theorem replay_moves (widths : Nat → Nat) (turns : List Turn) (check : List Rounds.Message → Bool)
    (q : Rounds.Message) (ts rest : Transcript Ask "verifier") :
    (replay (moves widths turns check) (fun _ => q)).run ts = some (fun _ => [true], rest) ↔
      ∃ ms, Fits widths 0 turns ms ∧ ts = entries 0 turns ms ++ rest ∧ check (q :: ms) = true := by
  rw [moves, replay_movesWired]
  refine exists_congr fun ms => and_congr_right fun _ => and_congr_right fun _ => ?_
  have one : List.ofFn ((fun _ : Fin 1 => q) ∘ fun j : Fin (1 + 0) => j) = [q] := rfl
  rw [one]
  constructor
  · intro h; simpa using congrFun h 0
  · intro h; funext _; simp [h]

end Verity.Flock.Argument
