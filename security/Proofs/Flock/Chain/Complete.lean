import Proofs.Flock.Claims.Complete.WalkPacked
import Proofs.Flock.Chain.Honest
import security.Proofs.Argument

/-!
# Completeness of plain Flock, at the deployed plain verifier

`Verity.Security.Complete` at the deployed plain record (`FlockDeploy.deployPlain`, whose verifier `V false`
runs the shipped verdict), from `FlockComplete.Replay.complete_plain_json`.

* **Statement and relation.** The statement is the session's bytes `x`. The relation is the deployed one:
  `x` is in the verifier's scope (`Claims.Flock.Scope`) and its parsed block circuit maps inputs to outputs in
  every block under the hidden values `w` (`Claims.Flock.R`).
* **Prover, tape, coins.** The honest prover is the record's reference prover `honestP w` with its tape `ω`.
  Coins are one coin per round, `ℕ → Coin`; the verifier reads the first `V.k x`.
* **The bound** holds at every tape `ω`, not only on average: the verifier rejects with probability at
  most `δc H x`, which is `ε x = |outer coins of x| / 2^128` where the honest record is `ready` at `x`
  (`FlockComplete.δc`), and `1` elsewhere. `FlockComplete.δc_sha512_lt_one` says where `ready` holds at
  SHA-512. The error enters from the outer coins alone: a coin that hits one of the PIOP's excluded values.
* **Assumption.** `H` returns 64 bytes (`Claims.Out64`), which SHA-512 does.

`complete_circuit` is `complete` pulled back along a witness map (`Security.Complete.pullback`). Its premise
`WitnessCompiles` is the Flock-specific content: a map from a caller's witnesses to the session's hidden values
that keeps the relation. It is completeness of the compiler, which no Lean statement here proves;
`witnessCompiles_of_tables` reduces it to each table's model statement on its share of the hidden values,
which for the executable's statement is `Filled` (`Honest.lean`).

`complete_game` carries `complete` to a game: the honest prover of a game `g` is the simulated strategy
`d.strategy (live w ω)` (`Honest.lean`) at the honest prover of the live session, and the game rejects it
with probability at most `δc H x` when the live session carries the deployed run (`LiveCarries`).
-/

set_option autoImplicit false

namespace FlockChain

open FlockDeploy Claims

/-- The deployed plain record at the deployed relation. -/
noncomputable abbrev plainRecord : Claims.Flock.Deploy Coin (List FlockLevel3.GF128) Claims.Flock.PlainTrace :=
  deployPlain _root_.Flock.Readable.relation

/-- Coins for every round: the first `k` coins of a coin per round. -/
def extendCoins {k : ℕ} (r : Fin k → Coin) : ℕ → Coin := fun i => if h : i < k then r ⟨i, h⟩ else default

/-- **The run at the deployed verifier**, with the prover's tape beside it and the first `V.k x` coins read. -/
noncomputable def plainRun (H : Msg → Msg) (P : Claims.Prover plainRecord.Tape × plainRecord.Tape) (c : ℕ → Coin)
    (x : Msg) : Transcript :=
  Claims.run H P.1 plainRecord.V x P.2 fun i => c i.val

theorem plainRun_extend (H : Msg → Msg) (P : Claims.Prover plainRecord.Tape × plainRecord.Tape) (x : Msg)
    (r : Fin (plainRecord.V.k x) → Coin) : plainRun H P (extendCoins r) x = Claims.run H P.1 plainRecord.V x P.2 r := by
  unfold plainRun extendCoins
  congr 1
  funext i
  simp [i.isLt]

/-- **Completeness of plain Flock at the deployed plain verifier.** For every statement in scope and every
witness of the deployed relation, at every tape of the reference prover, the verifier rejects with
probability at most `δc H x`. -/
theorem complete (H : Msg → Msg) (h64 : Out64 H) :
    Verity.Security.Complete (Statement := Msg) (Coins := ℕ → Coin) (Tape := plainRecord.Tape)
      (fun x w => Claims.Flock.Scope plainRecord x ∧ Claims.Flock.R plainRecord.parse x w)
      (fun _ w ω => (plainRecord.P w, ω)) id (plainRun H) (fun _ t => t.out = .acc)
      (fun x _ ev => ∀ ω, Pr (fun r : Fin (plainRecord.V.k x) → Coin => ev (ω, extendCoins r)) ≤ plainRecord.δc H x) := by
  intro x w ⟨hs, hR⟩ ω
  have h := FlockComplete.Replay.complete_plain_json H h64 x w hs hR ω
  simp only [id, plainRun_extend]
  rw [FlockComplete.Pr_not (fun r => (Claims.run H (plainRecord.P w) plainRecord.V x ω r).out = .acc)]
  linarith

/-- **The circuit witnesses compile to the session's witness**: a map from circuit witnesses that keeps the
relation, at the statement `x`. -/
def WitnessCompiles {W : Type} (holds : W → Prop) (x : Msg) (toWit : W → Claims.Flock.Wit) : Prop :=
  ∀ w, holds w → Claims.Flock.Scope plainRecord x ∧ Claims.Flock.R plainRecord.parse x (toWit w)

open _root_.Flock.Readable in
/-- **`WitnessCompiles` from each table's statement.** At a statement in scope whose bytes parse to `p`, a map
compiles when, table by table, the table fits the first table's blocks and its share of the compiled hidden
values (`zOf`) satisfies its model statement (`relS_relation`). -/
theorem witnessCompiles_of_tables {W : Type} (holds : W → Prop) (x : Msg) (toWit : W → Claims.Flock.Wit)
    (hscope : Claims.Flock.Scope plainRecord x) (p : Parsed)
    (hp : plainRecord.parse x = some (toReadable relation p))
    (htab : ∀ w, holds w → ∀ c < p.sts.size,
      ∃ h : (Tab.ofStmt p.sts[c]!).Fits (toReadable relation p).m (toReadable relation p).kLog,
        ((Tab.ofStmt p.sts[c]!).toModel h.2.2).Satisfies (zOf p.sts.size (toWit w) c p.sts[c]!.m)) :
    WitnessCompiles holds x toWit :=
  fun w hw => ⟨hscope, _, hp, (relS_relation p (toWit w)).2 (htab w hw)⟩

/-- **Completeness for a caller's relation**, conditional on `WitnessCompiles`: the honest prover runs on the
compiled witness. -/
theorem complete_circuit (H : Msg → Msg) (h64 : Out64 H) {W : Type} (holds : Msg → W → Prop)
    (toWit : Msg → W → Claims.Flock.Wit) (hcomp : ∀ x, WitnessCompiles (holds x) x (toWit x)) :
    Verity.Security.Complete (Statement := Msg) (Coins := ℕ → Coin) (Tape := plainRecord.Tape) holds
      (fun x w ω => (plainRecord.P (toWit x w), ω)) id (plainRun H) (fun _ t => t.out = .acc)
      (fun x _ ev => ∀ ω, Pr (fun r : Fin (plainRecord.V.k x) → Coin => ev (ω, extendCoins r)) ≤ plainRecord.δc H x) :=
  (complete H h64).pullback toWit hcomp

/-! ## From the deployed run to a game -/

open Verity Verity.Game

variable {α β : Type} {pL : β → Prop} {pg : α → Prop} {L : Game β} {g : Game α}

/-- **The live session carries the deployed run** at the honest prover, on the statement `x`: `live w ω` is
the reference prover on the witness `w` and tape `ω` as a prover of the live session `L`, and the live
verdict `pL` holds of it at least as often as the deployed verifier accepts the reference prover. -/
def LiveCarries (H : Msg → Msg) (x : Msg) (pL : β → Prop) (L : Game β)
    (live : Claims.Flock.Wit → plainRecord.Tape → Strategy L) : Prop :=
  ∀ w ω, Pr (fun r : Fin (plainRecord.V.k x) → Coin =>
      (Claims.run H (plainRecord.P w) plainRecord.V x ω r).out = .acc) ≤ expect (ind pL) L (live w ω)

open Classical in
/-- **Completeness of a game from the deployed completeness.** For a statement `x` in scope and every witness
of the deployed relation, the game `g` rejects the simulated honest prover `d.strategy (live w ω)` with
probability at most `δc H x`, at every tape `ω`, when the live session carries the deployed run. -/
theorem complete_game (H : Msg → Msg) (h64 : Out64 H) (x : Msg) (d : FlockSoundness.Game.Sim pL pg L g)
    (live : Claims.Flock.Wit → plainRecord.Tape → Strategy L) (hcarry : LiveCarries H x pL L live) :
    Verity.Security.Complete
      (fun (_ : Unit) w => Claims.Flock.Scope plainRecord x ∧ Claims.Flock.R plainRecord.parse x w)
      (fun _ w ω => d.strategy (live w ω)) id (fun σ c _ => play g σ c) (fun _ a => pg a)
      (fun _ w ev => ∀ ω, mean (fun t : Tape g (d.strategy (live w ω)) =>
        ind ev (ω, embed g (d.strategy (live w ω)) t)) ≤ plainRecord.δc H x) :=
  LiveProver.complete ⟨live, fun w hw ω =>
    (FlockComplete.Replay.complete_plain_json H h64 x w hw.1 hw.2 ω).trans (hcarry w ω)⟩ d

end FlockChain
