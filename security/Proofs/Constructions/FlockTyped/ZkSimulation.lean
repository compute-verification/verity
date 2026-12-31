module

public import Proofs.Constructions.FlockTyped.ZkMasked
public import Proofs.Constructions.FlockTyped.DeployedCodes
public import Proofs.Constructions.FlockTyped.StatementLaw
public import Proofs.Constructions.FlockTyped.CompletenessAt
public import Proofs.Constructions.FlockTyped.TranscriptCompletion

/-! **Response simulation for masked Flock** (`Simulation`, Core's `SHVZK`) holds
(`masked_flock_simulation`): the prover's window and the simulator's are uniform (`PMF.uniformOfFintype`), and the
honest masked session and the simulator are `StatClose` at one ε for all coins of the deployed lengths, the bound of
`masked_flock_zk` taken at its largest over the coins. At the deployed parameters (`Deployed.masked_flock_simulation`)
the codes separate and the encoding is correct, and ε is 2·(2^40 + 2·2^13)·δ. `Covered` can hold
(`covered_witness`).

`Deployed.masked_transcript_simulation` includes every delivered message
through refusal. It adds the probability that all public completions stop. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common Game
open scoped ENNReal

/-- Level 0's unopened rows are at most its rows. -/
theorem hidden0_length_le {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] {S : Constraints} (low : F → ℕ)
    (c : MaskedSessionCoins F S) : (c.hidden0 low).length ≤ 2 ^ (hiddenLevel0 S.m).d :=
  (List.length_filter_le _ _).trans (List.length_range).le

section simulation
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
  (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

/-- The simulator as a distribution: `simulate` on the simulator's uniform window, given the statement's coins. -/
noncomputable def simulated (s : DecidedStatement D commit) (u : Unit × FitCoins (E := F) (constraints s)) :
    PMF (Option (MaskedSessionResponse Digest F (constraints s))) :=
  (fun t => simulate lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s
    (simWindow saltBits t) u.2.1) <$> PMF.uniformOfFintype (SimWindow F (constraints s) (slot s) saltBits)

/-- The simulation's error at a statement: 2·δ for each leaf that can stay unopened, level 0's rows and both
    repetitions' unshown pads columns, at most over the coins. -/
noncomputable def simulationError (S : Constraints) (δ : ℝ≥0∞) : ℝ≥0∞ :=
  2 * (2 ^ (hiddenLevel0 S.m).d + 2 * (2 ^ innerDepth (padCount S) - innerQueries) : ℕ) * δ

include facts fixed pf in
/-- **Masked Flock is special honest-verifier zero knowledge** (`Simulation`): at a covered statement, for every
    opening the relation holds of, the honest masked session over the prover's uniform window and `simulated`, given the
    statement's coins of the deployed lengths and no opening, are `StatClose` at `simulationError`.
    `hide`, primitive idealized: the leaf hash hides its content up to δ a leaf.
    `codes`, check on the parameters: the codes separate their positions.
    `correct`, check on the parameters: the encoded table of an opening the relation holds of satisfies the constraints.
    `cov`, check on the statement: whole-word regions, an aligned slot they do not read, 25 ≤ m ≤ 35. -/
theorem masked_flock_simulation {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (codes : CodesSeparate ω padding point) (correct : EncodeCorrect D eval commit constraints encode)
    (s : DecidedStatement D commit) (cov : Covered D commit constraints slot s) :
    Simulation D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s (PMF.uniformOfFintype (Window F (constraints s) (slot s) saltBits))
      (simulated lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s)
      (StatClose (simulationError (constraints s) δ)) := by
  refine fun _ => ⟨_, rfl, fun u a rel => ?_⟩
  dsimp only at rel ⊢
  have zk := masked_flock_zk lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low D
    commit constraints encode slot hide codes s a u.2.1 cov (correct s a rel) u.2.2
  rw [PMF.monad_map_eq_map, simulated, PMF.monad_map_eq_map]
  refine (StatClose.of_prCoin fun Ev => zk Ev).mono ?_
  unfold simulationError
  gcongr
  exact hidden0_length_le low u.2.1

end simulation

namespace Deployed
open _root_.Flock (F128)

variable {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ)
  {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (least : ℕ)

/-- **Masked Flock is special honest-verifier zero knowledge at the deployed parameters**: the codes separate and the
    encoding is correct, and at every covered statement the error is at most 2·(2^40 + 2·2^13)·δ.
    `hide`, primitive idealized: the leaf hash hides its content up to δ a leaf.
    `cov`, check on the statement: whole-word regions, an aligned slot they do not read, 25 ≤ m ≤ 35 (the range of m). -/
theorem masked_flock_simulation {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ) (s : DecidedStatement D commit)
    (cov : Covered D commit (constraints C · least) (maskSlot C) s) :
    Simulation D RowOp.eval commit (constraints C · least) (encode C · least) (maskSlot C) lagrange skip pinned packing
      omega _root_.Flock.Zk.PAD_C node leaf tauLeaf saltBits innerPoint low s
      (PMF.uniformOfFintype (Window F128 (constraints C s least) (maskSlot C s) saltBits))
      (simulated lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C node leaf tauLeaf saltBits innerPoint low D commit
        (constraints C · least) (maskSlot C) s)
      (StatClose (2 * (2 ^ 40 + 2 * 2 ^ 13 : ℕ) * δ)) := by
  have h := FlockTyped.masked_flock_simulation lagrange skip pinned facts fixed packing packing_facts omega
    _root_.Flock.Zk.PAD_C node leaf tauLeaf saltBits innerPoint low D RowOp.eval commit (constraints C · least)
    (encode C · least) (maskSlot C) hide codesSeparate (encode_correct C least) s cov
  refine fun _ => (h ()).elim fun sim ok => ⟨sim, ok.1, fun u a rel => (ok.2 u a rel).mono ?_⟩
  unfold simulationError
  obtain ⟨hl, hd⟩ := level0_shape _ cov.2.2.2.1 cov.2.2.2.2
  have hi := innerDepth_le (constraints C s least) cov.2.2.2.2
  have hp : 2 ^ (hiddenLevel0 (constraints C s least).m).d ≤ 2 ^ 40 := by
    rw [hl]; exact Nat.pow_le_pow_right (by norm_num) (by omega)
  have hn : 2 ^ (hiddenLevel0 (constraints C s least).m).d +
      2 * (2 ^ innerDepth (padCount (constraints C s least)) - innerQueries) ≤ 2 ^ 40 + 2 * 2 ^ 13 := by
    have := Nat.sub_le (2 ^ innerDepth (padCount (constraints C s least))) innerQueries
    omega
  exact mul_le_mul_left (mul_le_mul_right (Nat.cast_le.mpr hn) 2) δ

/-- Honest-verifier privacy for both repetitions on the whole-message
channel. The simulator uses only the statement, public references and
the verifier's draws. Charge the response error and the probability
that all attempted completions stop. Empty references give the original
stop probability. No bound on the simulator's runtime is asserted. -/
theorem masked_transcript_simulation {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (s : DecidedStatement D commit) (cov : Covered D commit (constraints C · least) (maskSlot C) s)
    (coin : Codec F128) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
    (codecs : Codecs coin numberBits digest digestBits)
    (draws : PMF (FitCoins (E := F128) (constraints C s least)))
    (refs : List (FitCoins (E := F128) (constraints C s least)))
    (a : Opening D (Blind := Bits blindBits)) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let S := constraints C s least
    let sl := maskSlot C s
    let tapes := PMF.uniformOfFintype (Window F128 S sl saltBits)
    let log := maskedLog coin numberBits digest digestBits D commit (constraints C · least) (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C node leaf tauLeaf saltBits innerPoint low s a
    let sim := simulated lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C node leaf tauLeaf saltBits
      innerPoint low D commit (constraints C · least) (maskSlot C) s
    let repair := trySuffixes coin numberBits codecs.long codecs.back pinned packing sl refs
    StatClose (2 * (2 ^ 40 + 2 * 2 ^ 13 : ℕ) * δ + draws.toOuterMeasure {c | (repair c).1.stops packing pinned sl})
      (draws.bind fun c => (tapes.map (log c)).map (Prod.mk c))
      (draws.bind fun c => ((sim ((),repair c)).map
        (renderTranscript coin numberBits digest digestBits pinned packing sl c.1)).map (Prod.mk c)) := by
  exact transcript_simulation_repair coin numberBits digest digestBits D commit (constraints C · least)
    (encode C · least) (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C node leaf tauLeaf
    saltBits innerPoint low RowOp.eval s _ _
    (masked_flock_simulation node leaf tauLeaf saltBits low C least hide s cov) codecs draws _
    (trySuffixes_preserves coin numberBits codecs.long codecs.back pinned packing (maskSlot C s) refs)
    (encode_correct C least) cov.2.2.1 cov.2.2.2.1 cov.2.2.2.2
    (masked_session_answers lagrange skip pinned facts fixed packing packing_facts omega _root_.Flock.Zk.PAD_C
      node leaf tauLeaf saltBits innerPoint low D commit (constraints C · least) (encode C · least) (maskSlot C))
    a rel

end Deployed

/-- Constraints of identity rows at m = 25, every B row the pin, and no region. -/
def coveredConstraints : Constraints where
  kLog := 10
  blocksLog := 15
  six := by norm_num
  rowsA c := [c]
  rowsB _ := [0]
  pin := 0
  regions := []

/-- **`Covered` can hold**: at `coveredConstraints`, with the slot of 128 bits at 128. -/
theorem covered_witness {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (s : DecidedStatement D commit) :
    Covered D commit (fun _ => coveredConstraints) (fun _ => ⟨128, 7⟩) s := by
  unfold Covered coveredConstraints
  dsimp only
  refine ⟨fun _ h => (List.not_mem_nil h).elim, ⟨by norm_num, le_refl _, by norm_num, by norm_num⟩,
    ⟨fun c _ => ⟨fun j => ?_, fun j => ?_⟩, fun i c hc hi => ⟨?_, ?_⟩, by simp [MaskSlot.has],
      fun _ h => (List.not_mem_nil h).elim⟩, by norm_num [Constraints.m], by norm_num [Constraints.m]⟩
  · by_cases e : j = c
    · simp [Constraints.A, rowBit, e]
    · simp [Constraints.A, rowBit, e, Ne.symm e]
  · by_cases e : j = 0
    · simp [Constraints.B, rowBit, e]
    · simp [Constraints.B, rowBit, e, Ne.symm e]
  · have : c ≠ i := fun e => by rw [e] at hc; simp [hc] at hi
    simp [Constraints.A, rowBit, Ne.symm this]
  · have : c ≠ 0 := fun e => by rw [e] at hc; simp [MaskSlot.has] at hc
    simp [Constraints.B, rowBit, Ne.symm this]

end Constructions.FlockTyped
