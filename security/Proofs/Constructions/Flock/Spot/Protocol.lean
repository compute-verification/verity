module

public import constructions.Flock.Rounds
public import constructions.Common.Words
public import security.Proofs.Protocols.Normalize
public import Batteries.Tactic.OpenPrivate

/-!
# Flock's session as SPOT's interaction, and Core's replay of it

`moves` is Flock's session as the `Rounds.Protocol` SPOT takes, from one request on wire `0` to one verdict:
`graphOf`'s turns in order, each reply of a public width, and the verdict a public computation on the request and every
message, which reads the statement off the request. `replay_moves`: what Core's `replay` of it consumes from ONE
transcript.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Flock.Argument

open Rounds Rounds.Normalize
open _root_.Constructions.Common (elim_snoc ofFn_snoc)
open private read from security.Proofs.Protocols.Normalize

/-- Flock's turns from position `i`, the wires `w` naming the request and the `i` earlier messages: a reply reads them
all and is `widths i` bits, coins their turn's width, and the verdict is `check` on all of them. -/
def movesWired (widths : Nat → Nat) (check : List Rounds.Message → Bool) :
    (i : Nat) → {S : Type} → (Fin (1 + i) → S) → List Turn → Protocol (Send Ask "prover" "verifier") S (Fin 1)
  | _, _, w, [] => .letOp (.compute (WireFn.single fun xs => [check (List.ofFn xs)])) w (.ret fun _ => .inr ())
  | i, _, w, .reply :: ts =>
    .letOp (.action (.prover (widths i) (.reply i) fun m _ => some m)) w (movesWired widths check (i + 1) (wired w) ts)
  | i, _, w, .coins bits :: ts =>
    .letOp (.action (n := 0) (.verifier (.coins i, bits))) (fun j => j.elim0) (movesWired widths check (i + 1) (wired w) ts)

/-- **Flock's session as an interaction from one request to one verdict.** -/
def moves (widths : Nat → Nat) (turns : List Turn) (check : List Rounds.Message → Bool) :
    Protocol (Send Ask "prover" "verifier") (Fin 1) (Fin 1) :=
  movesWired widths check 0 (fun j => j) turns

/-- What the transcript tags the turn at position `i` with: a reply nothing, coins their request and width. -/
def turnKind (i : Nat) : Turn → Option (Ask "verifier" Rounds.Message × Nat)
  | .reply => none
  | .coins bits => some (.coins i, bits)

/-- The tags of the turns from position `i`. -/
def kindsOf (i : Nat) (turns : List Turn) : List (Option (Ask "verifier" Rounds.Message × Nat)) :=
  (turns.zipIdx i).map fun t => turnKind t.2 t.1

theorem kindsOf_length (i : Nat) (turns : List Turn) : (kindsOf i turns).length = turns.length := by simp [kindsOf]

theorem kindsOf_at (turns : List Turn) (i j : Nat) : (kindsOf i turns)[j]? = turns[j]?.map (turnKind (i + j)) := by
  simp [kindsOf, List.getElem?_zipIdx, Function.comp_def]

/-- The transcript entries of the turns from position `i` carrying the messages `ms`, each under its turn's tag. -/
def entries (i : Nat) (turns : List Turn) (ms : List Rounds.Message) : Transcript Ask "verifier" :=
  (kindsOf i turns).zip ms

theorem entries_length {i : Nat} {turns : List Turn} {ms : List Rounds.Message} (len : ms.length = turns.length) :
    (entries i turns ms).length = turns.length := by simp [entries, kindsOf_length, len]

/-- Two sequences of one message per turn with the same entries are the same sequence. -/
theorem entries_inj {i : Nat} {turns : List Turn} {ms ms' : List Rounds.Message} {rest : Transcript Ask "verifier"}
    (len : ms.length = turns.length) (len' : ms'.length = turns.length)
    (eq : entries i turns ms' = entries i turns ms ++ rest) : ms' = ms := by
  have messages := congrArg (List.map Prod.snd) eq
  rw [List.map_append, entries, entries, List.map_snd_zip (by simp [kindsOf_length, len']),
    List.map_snd_zip (by simp [kindsOf_length, len])] at messages
  exact (List.append_inj ((List.append_nil _).trans messages) (len'.trans len.symm)).1

/-- The messages at the first `n` positions of a sequence at least that long are its first `n`. -/
theorem map_positions {n : Nat} {ms : List Rounds.Message} (le : n ≤ ms.length) :
    (List.range n).map (fun j => ms[j]?.getD []) = ms.take n := by
  apply List.ext_getElem
  · simp [le]
  · intro j h₁ h₂
    have lt : j < ms.length := by simp at h₁; omega
    simp [List.getElem?_eq_getElem lt]

variable {S : Type} {k : Nat}

/-- Where `replay` reads an entry, the next one carries the tag it reads, and the rest replays on. -/
private theorem taken {tag : Option (Ask "verifier" Rounds.Message × Nat)} {width : Nat}
    {next : Rounds.Message → StateT (Transcript Ask "verifier") Option (Fin 1 → Rounds.Message)}
    {ts rest : Transcript Ask "verifier"} {out : Fin 1 → Rounds.Message}
    (ran : (StateT.bind (read tag width) next).run ts = some (out, rest)) :
    ∃ m es, ts = (tag, m) :: es ∧ (next m).run es = some (out, rest) := by
  obtain ⟨⟨m, es⟩, took, next⟩ := Option.bind_eq_some_iff.mp ran
  match ts, took with
  | (sender, msg) :: tail, took =>
    obtain ⟨_, legal, same⟩ := Option.bind_eq_some_iff.mp took
    cases same
    obtain ⟨rfl, -⟩ : sender = tag ∧ m.length = width := by simpa [guard] using legal
    exact ⟨m, es, rfl, next⟩

theorem replay_compute (f : (Fin k → Rounds.Message) → Rounds.Message) (args : Fin k → S)
    (x : S → Rounds.Message) :
    replay (I := Ask) (p := "prover") (v := "verifier") (Y := Fin 1)
      (.letOp (.compute (WireFn.single f)) args (.ret fun _ => .inr ())) x = pure fun _ => f (x ∘ args) := rfl

theorem ofFn_wired {i : Nat} (w : Fin (1 + i) → S) (x : S → Rounds.Message) (m : Rounds.Message) :
    List.ofFn ((Sum.elim x fun _ => m) ∘ wired w) = List.ofFn (x ∘ w) ++ [m] :=
  (congrArg List.ofFn (elim_snoc x w m)).trans (ofFn_snoc _ m)

/-- Where `replay` of the turns from position `i` on ONE transcript succeeds, the transcript starts with one entry per
turn, under its tag, and the verdict is `check` on the scope's messages and those. -/
theorem replay_movesWired (widths : Nat → Nat) (check : List Rounds.Message → Bool) :
    ∀ (turns : List Turn) (i : Nat) {S : Type} (w : Fin (1 + i) → S) (x : S → Rounds.Message)
      (ts rest : Transcript Ask "verifier") (out : Fin 1 → Rounds.Message),
      (replay (movesWired widths check i w turns) x).run ts = some (out, rest) →
        ∃ ms, ms.length = turns.length ∧ ts = entries i turns ms ++ rest ∧
          out = fun _ => [check (List.ofFn (x ∘ w) ++ ms)]
  | [], i, S, w, x, ts, rest, out, h => by
    rw [movesWired, replay_compute] at h
    simp only [StateT.run_pure, Option.pure_def, Option.some.injEq, Prod.mk.injEq] at h
    exact ⟨[], rfl, by rw [h.2]; rfl, by simp [← h.1]⟩
  | t :: turns, i, S, w, x, ts, rest, out, h => by
    obtain ⟨m, es, rfl, ran⟩ : ∃ m es, ts = (turnKind i t, m) :: es ∧
        (replay (movesWired widths check (i + 1) (wired w) turns) (Sum.elim x fun _ => m)).run es = some (out, rest) := by
      cases t with
      | reply =>
        simp only [movesWired, replay, Verity.Dataflow.Program.foldActions_action] at h
        exact taken (width := widths i) (next := fun m =>
          replay (movesWired widths check (i + 1) (wired w) turns) (Sum.elim x fun _ => m)) h
      | coins bits =>
        simp only [movesWired, replay, Verity.Dataflow.Program.foldActions_action] at h
        exact taken (width := bits) (next := fun m =>
          replay (movesWired widths check (i + 1) (wired w) turns) (Sum.elim x fun _ => m)) h
    obtain ⟨ms, len, rfl, rfl⟩ := replay_movesWired widths check turns (i + 1) (wired w) _ _ _ _ ran
    exact ⟨m :: ms, congrArg (· + 1) len, rfl, by rw [ofFn_wired, List.append_assoc]; rfl⟩

/-- **Core's replay of Flock's interaction, on ONE transcript**: where `replay` of `moves` on `q` returns one and leaves
`rest`, the transcript is one entry per turn, under its tag, then `rest`, and `check` holds. -/
theorem replay_moves {widths : Nat → Nat} {turns : List Turn} {check : List Rounds.Message → Bool}
    {q : Rounds.Message} {ts rest : Transcript Ask "verifier"}
    (ran : (replay (moves widths turns check) (fun _ => q)).run ts = some (fun _ => [true], rest)) :
    ∃ ms, ms.length = turns.length ∧ ts = entries 0 turns ms ++ rest ∧ check (q :: ms) = true := by
  obtain ⟨ms, len, eq, out⟩ := replay_movesWired widths check turns 0 _ _ _ _ _ ran
  exact ⟨ms, len, eq, by simpa using (congrFun out 0).symm⟩

end Verity.Flock.Argument
