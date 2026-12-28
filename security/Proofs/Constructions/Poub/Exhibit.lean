import Proofs.Constructions.Poub.Frames
import Proofs.Constructions.Poub.Example
import Proofs.Constructions.Poub.Binding
import Proofs.Constructions.Poub.Witness

/-!
# PoUB, the honest prover at which the headline's hypotheses hold

`honest` is `Example.lean`'s honest prover as Core's `Strategy`: on the seed it sends every pass's root line, framed
twice, and on the seed and the position every window's openings line, framed, each a function of what the boundary
reads from what it was delivered. The attester's challenges are six uniform 64-byte coins, its closing coins six uniform
coins of a window's sample stream (`seedOf`, `coinMsg`), and its device is `Example.lean`'s at every outcome (`z`).

* `honest_point` (a COUNT over executions, a probability over the attester's coins): `sampling_play_bound` at this
  prover, with every hypothesis discharged but the claim. `stored`: the example's eight blocks are on its registered
  root (`stored_eight`). `faithful`: the attester signs one close at each outcome, over its own log of the run, and each
  coin that log releases at window `t`'s close is its closing coin `ω.2 t` (the position read back across the byte
  boundary: `coins_coinMsg`, from `Frames.lean`). `hU` at `2^64 − 1` (`size_le_most`); the graph's parties and inputs by
  definition. The claim `cr/sha-512` at each window's fork finder stays a hypothesis, an explicit break: at the honest
  prover it says SHA-512 has no collision among the messages the checks of a receipt's two openings hash.
* `example_outcome` (proved) and the `#guard` after it (ONE execution, evaluated, not by the kernel): at an outcome
  whose coins are `Example.lean`'s, Core's `play` of the honest prover is accepted. So the event the bound counts is not
  empty of accepted runs: the theorem is not vacuous at this prover.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph.Exhibit

open Rounds Rounds.Execution
open _root_.Poub ResourceAccounting.Remote.Sample ResourceAccounting.SecurityProofs.Remote.RawSample

/-- The challenge coins' width: 64 bytes a window. -/
abbrev CH : Nat := 512

/-- The closing coins' width: a window's sample stream, `Session.sampleBytes 1,024 1` bytes. -/
abbrev K : Nat := 8 * Session.sampleBytes 1024 1

/-- The attester's challenges as the seed message: the six windows' 64 bytes, in order. -/
def seedOf (x : Fin 6 → Pous.Bits CH) : Message :=
  bitsOf ((List.ofFn fun t => Properties.Spot.bytesOf (coinBytes (x t))).foldl (· ++ ·) .empty)

/-- The attester's closing coins as the position message: the six windows' coins, framed. -/
def coinMsg (y : Fin 6 → Pous.Bits K) : Message :=
  bitsOf (frame (List.ofFn fun t => Properties.Spot.bytesOf (coinBytes (y t))))

/-- **The honest prover as a strategy**: on the seed, every pass's root line, from the challenges it reads there; on
the seed and the position, every window's openings line, from the challenges and the closing coins. -/
def honest : Rounds.Execution.Strategy
  | [[s]] => (Boundary.bytes.challenges s).map fun ch => bitsOf (frame ((Example.roots ch).map frame))
  | [[s], [_, c]] => do
    some (bitsOf (frame (Example.openings (← Boundary.bytes.challenges s) (← Boundary.bytes.coins c))))
  | _ => none

/-- The attester's device, the same at every outcome. -/
def z : Measurement := Example.device Example.key Example.sign

/-- What the attester reads at outcome `ω`: its challenges, its closing coins, its device. -/
def inputs (ω : SampleCoins 6 K (Fin 6 → Pous.Bits CH)) (_ : Nat) : Provider Example.Ask Id := fun q =>
  match q with
  | .seed => some (seedOf ω.1)
  | .sample => some (coinMsg ω.2)
  | .measurement => some z
  | .witness => some ()

/-- The honest prover's case at each outcome. -/
def caseAt : Verity.Constructions.Poub.Strategy K (Fin 6 → Pous.Bits CH) :=
  (Prover.ofStrategy honest).strategy Boundary.bytes Example.params Example.commitment z seedOf coinMsg

/-- The closes the honest attester signs: at each outcome, under every key, the one close of its log. -/
def closes (ω : SampleCoins 6 K (Fin 6 → Pous.Bits CH)) : Closes := fun _ =>
  [(P2Protocol.headOf Example.params Example.commitment, (caseAt ω).log)]

/-! ## The hypotheses, proved -/

/-- The store the example registers: its eight blocks are on the registered root. -/
theorem stored : Stored Example.commitment.held.reg Example.blocks := by
  refine stored_eight fun j hj => ?_
  show (storeOf _ _ _).size = _
  unfold storeOf
  rw [dite_eq_left (by omega : j / 4 < 2)]
  simp [← ByteArray.size_data]

theorem coinBytes_size {κ : Nat} (c : Pous.Bits κ) : (Properties.Spot.bytesOf (coinBytes c)).size = κ / 8 := by
  simp [Properties.Spot.bytesOf, ← ByteArray.size_data]

/-- The position message reads back as the closing coins. -/
theorem coins_coinMsg (y : Fin 6 → Pous.Bits K) :
    Boundary.bytes.coins (coinMsg y) = some (List.ofFn fun t => Properties.Spot.bytesOf (coinBytes (y t))) :=
  coins_frame _ fun x hx => by
    obtain ⟨t, rfl⟩ := List.mem_ofFn.1 hx
    rw [coinBytes_size]
    decide

/-- **The honest attester is faithful**: the one close it signs at each outcome is over its decoded log, and each coin
that log releases at window `t`'s close is the attester's closing coin `ω.2 t`. -/
theorem faithful : Faithful closes coinsAt := by
  intro ω pk x hx
  simp only [closes, List.mem_singleton] at hx
  subst hx
  refine ⟨decoded_strategy (Prover.ofStrategy honest) Boundary.bytes Example.params Example.commitment z seedOf
    coinMsg ω, ?_⟩
  rintro t now coin ⟨l, hl, hop⟩
  simp only [caseAt, Prover.strategy, Prover.caseOf, coins_coinMsg, Option.getD_some, evidenceOf, logOf, prefixLines,
    windowLines, auditLines, List.mem_toArray, List.mem_append, List.mem_cons, List.mem_flatMap, List.mem_map,
    List.not_mem_nil, or_false] at hl
  rcases hl with (rfl | ⟨u, -, ⟨⟨l', i⟩, -, rfl⟩ | rfl⟩) | ⟨u, hu, rfl | rfl⟩
  · simp [startLine, eventLine, line] at hop
  · simp [rootLine, line] at hop
  · simp [boundaryLine, eventLine, line] at hop
  · simp only [closeLine, eventLine, line, P2Protocol.Op.event.injEq, Session.Event.close.injEq] at hop
    obtain ⟨⟨htu, -⟩, hc⟩ := hop
    have hu6 : u < 6 := List.mem_range.1 hu
    have : u = t.val := by omega
    subst this
    simp only [List.getElem?_ofFn, hu6, ↓reduceDIte, Option.some.injEq] at hc
    rw [← hc]
    rfl
  · simp [openLine, line] at hop

/-! ## An accepted outcome -/

theorem ofFn_bytes {κ L : Nat} (h : L = κ / 8) :
    ∃ x : Fin 6 → Pous.Bits κ, (List.ofFn fun t => Properties.Spot.bytesOf (coinBytes (x t))) =
      (List.range 6).map (Example.bytes L) := by
  have hb : ∀ t : Fin 6, ∃ c : Pous.Bits κ, Properties.Spot.bytesOf (coinBytes c) = Example.bytes L t := fun t =>
    coin_onto (by simp [Example.bytes, ← ByteArray.size_data, h])
  choose x hx using hb
  exact ⟨x, by simp [List.ofFn_succ, List.range_succ, hx]⟩

/-- **An outcome at which the attester reads what the example's run reads**: its challenges and closing coins are
`Example.challenges` and `Example.coins`. -/
theorem example_outcome : ∃ ω : SampleCoins 6 K (Fin 6 → Pous.Bits CH),
    inputs ω = fun _ => (Example.provider : Provider Example.Ask Id) := by
  obtain ⟨x, hx⟩ := ofFn_bytes (κ := CH) (L := 64) rfl
  obtain ⟨y, hy⟩ := ofFn_bytes (κ := K) (L := Session.sampleBytes 1024 1) (by unfold K; omega)
  have hs : seedOf x = Example.seedMsg := by rw [seedOf, hx]; rfl
  have hc : coinMsg y = Example.coinsMsg := by rw [coinMsg, hy]; rfl
  refine ⟨(x, y), ?_⟩
  unfold inputs
  simp only [hs, hc]
  rfl

-- The honest prover's `play` at that outcome is accepted (evaluation, not the kernel).
#guard ((Execution.play (honest.answers "prover" (fun _ => Example.provider) Example.graph fun _ => some [])
  Example.graph fun _ => some []).run []).1 () == some [true]

/-! ## The headline at the honest prover -/

/-- **The headline at the honest prover: an accepted run with more than 2.71% of its receipts wrong has probability at
most `2^-40 + 6·2^-119`**, at `q_t ≤ 2^100` SHA-512 calls a window. A probability over the attester's coins:
`sampling_play_bound` at `honest`, with the attester's closes `closes` and its device `z`, its other hypotheses proved
here (`stored`, `faithful`, `size_le_most`, the graph's inputs by definition), and `error_most`. One hypothesis remains,
`hq`: claim `cr/sha-512` at window `t`'s fork finder, an explicit break returned as an advantage term. -/
theorem honest_point (q : Fin 6 → ℕ) (hq100 : ∀ t, q t ≤ 2 ^ 100)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (Verity.sha512 u).bytes)
      ((receipts Example.params Example.commitment caseAt).finder
        (openings (run Example.params Example.commitment Example.blocks caseAt)) t (q t))) :
    Pouw.pr (fun ω => ((Execution.play (honest.answers "prover" (inputs ω) Example.graph fun _ => some [])
        Example.graph fun _ => some []).run []).1 () = some [true] ∧
      ¬ StoreBreak Example.commitment.held.reg Example.blocks (caseAt ω) ∧
      ¬ CloseBreak Example.params Example.commitment (closes ω) (caseAt ω) ∧
      271 / 10000 * ∑ t, (((run Example.params Example.commitment Example.blocks caseAt).size t ω : ℕ) : ℝ) <
        (run Example.params Example.commitment Example.blocks caseAt).incorrect ω) ≤
      1 / 2 ^ 40 + 6 / 2 ^ 119 :=
  (sampling_play_bound honest Boundary.bytes (a := "attester") (v := "verifier") (by decide) (by decide) z seedOf
    coinMsg [] inputs (fun _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl) stored faithful (fun _ => MOST) q
    (fun t ω => size_le_most _ _ _ _ t ω) hq).trans (error_most q hq100)

end Verity.Constructions.Poub.InGraph.Exhibit
