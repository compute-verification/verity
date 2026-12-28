import Proofs.Constructions.Pouw.Ordered
import Proofs.Constructions.Pouw.Sample
import Proofs.Constructions.Pouw.Salt
import Proofs.Constructions.Pouw.Passes
import Proofs.Constructions.Pouw.Numbers
import evidence.Proofs.Reference.Play

/-!
# PoUW, every prover of Core's execution

Core's `Rounds.Execution.Strategy` answers each of the prover's turns from everything delivered to its turns so far.
`Rounds.pouw` delivers the declaration to the verifier's turns only: the prover is delivered the salt at its first turn
and the salt and the sample at its second. So a strategy depends on the declaration only by being fixed together with
it, before the first challenge; its ticket is a function of the first challenge, and its openings of the two
challenges. A general strategy is thereby a Pearl+ `Strategy` (`Strategy.ofGeneral`), and an accepted run of `pearl`
under Core's `play` of the strategy's own answers is one of its runs (`runs_of_general`). `sound_play` is the bound for
every general strategy, at every first challenge; it is not a joint probability over the two challenges.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

/-- A general strategy on `pearl`: its ticket is its reply to the salt, its openings its reply to the salt and then the
salt and the sample. Neither reads the declaration, which `Rounds.pouw` delivers to the verifier's turns alone. -/
def Strategy.ofGeneral (σ : Rounds.Execution.Strategy) : Strategy :=
  ⟨fun _ salt => σ [[salt]], fun _ salt sample => σ [[salt], [salt, sample]]⟩

variable {I : Inputs} {B : Boundary} {P : Params} {select : Message → Option Declaration}

/-- **An accepted run of the graph against any prover of Core's execution is a run of its Pearl+ strategy**: `play` of
the answers a general strategy induces on `pearl`, the verifier's two challenges `salt` and `sample`. -/
theorem runs_of_general {X : Type} {p v : Party} {witness : I p X} {saltIn sampleIn : I v Message × ℕ}
    {commit : X → Message → Option Message} {open_ : X → Message → Message → Option Message}
    {input : ℕ → Provider I Id} {d salt sample : Message} (σ : Rounds.Execution.Strategy) (hv : v ≠ p)
    (hs : ∀ j, input j saltIn.1 = some salt) (hc : ∀ j, input j sampleIn.1 = some sample)
    (yes : ((play (σ.answers p input (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d)
      (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d).run []).1 () = some [true]) :
    ∃ r : AcceptedRun B P select, (Strategy.ofGeneral σ).runs d salt r ∧ r.transcript.sample = sample := by
  set g := pearl B P select p v witness saltIn sampleIn commit open_ with hg
  set a := σ.answers p input g fun _ => some d with ha
  obtain ⟨r, i, hd, hh, hsalt, ht, hsample, ho⟩ := pearl_accepted (a := a) rfl hv (played a g _) yes
  obtain ⟨h1, h3⟩ := turns_of_indexed hv (play_indexed a g fun _ => some d) _ i hh
  have es : r.transcript.salt = salt := Option.some.inj (hsalt.symm.trans (hs _))
  have ec : r.transcript.sample = sample := Option.some.inj (hsample.symm.trans (hc _))
  have L : ((σ.play p input g fun _ => some d).run []).2 = r.transcript.log p v i :=
    (congrArg Prod.snd (σ.play_answers p input g fun _ => some d)).symm.trans hh
  have r0 := σ.answers_reply p input g (fun _ => some d) 0
  have r1 := σ.answers_reply p input g (fun _ => some d) 1
  rw [L] at r0 r1
  simp [delivered, Transcript.log, hv] at r0 r1
  rw [h1] at ht
  rw [h3] at ho
  refine ⟨r, ⟨hd, es, ?_, ?_⟩, ec⟩
  · simpa [Strategy.ofGeneral, es] using r0.symm.trans ht
  · simpa [Strategy.ofGeneral, es, ec] using r1.symm.trans ho

/-! ## One execution -/

/-- **The equation an opened tile satisfies**, written out (the deployed `TileAcceptMeans`, at the pass's own noise).
The tile is the verifier's own enumeration's (`tile?`: record `pos`, rows, columns); the opened A rows, B rows and leaf
are at those positions and open against the call's A root, the fixed operand's root and the pass's transcript root; the
words formed from the opened rows under the pass's salt and the fixed operand's SHA-512 noise (`formed`) hash to the
opened leaf; the rows keep the per-row rules; the replayed inert work is within its bound (`bound = none`) or over it
(`bound = some why`, a tile credited nothing); and where the call commits y, the opened y rows open against its root
and are the words' unscale. -/
def TileEquation (p : Pass) (tid : ℕ) (o : TileOpening) (bound : Option String) : Prop :=
  ∃ pos rows cols ops ch, p.tile? tid = some (pos, rows, cols) ∧
    let r := p.records[pos]!
    let u := r.matmul
    o.a.map (·.position) = rows ∧ o.b.map (·.position) = cols ∧ o.leaf.position = tid ∧
    o.a.all (opens (rowsDomain (activationBinding p.salt u.index) u.index u.m HM96 false) p.rootsA[pos]! ROW_SCHEMA) ∧
    o.b.all (opens (rowsDomain (weightBinding u.weight) (-2) u.n HM96 false)
      ((p.weightRoots.lookup u.weight).getD ByteArray.empty) ROW_SCHEMA) ∧
    opens (transcriptDomain p.salt p.weightsRoot p.count HM96) p.transcriptRoot TILE_SCHEMA o.leaf ∧
    formed p (noiseOf p tid) rows cols u o = .ok (ops, ch) ∧ leaf ch = openedValue o.leaf.value ∧
    Rule.rowsFailure r rows cols ops = none ∧ Rule.inertBoundCheck p.scheme r rows cols ops = .ok bound ∧
    ∀ yRoot, p.yRoots[pos]! = some yRoot → ∃ ys, o.y = .ok ys ∧
      ys.map (·.position) = rows.filter (· < r.realRows) ∧
      ys.all (opens (rowsDomain (yBinding p.salt u.index) u.index r.realRows HM96 false) yRoot ROW_SCHEMA) ∧
      Rule.yReason rows cols ops ch (ys.map fun y => words32 (openedValue y.value)) = none

/-- **One accepted run, no probability.** Every tile the run's plan asks for (the sample's tiles, then each pass's
exclusion tiles) was opened, and its opening satisfies `TileEquation` at the run's own passes. It says nothing of a tile
the run did not open. -/
theorem AcceptedRun.opened (r : AcceptedRun B P select) :
    ∀ pi tid, (pi, tid) ∈ r.decoded.plan.todo → ∃ p o bound, r.passes[pi]? = some p ∧ r.opener pi tid = .ok o ∧
      TileEquation p tid o bound := by
  intro pi tid hm
  obtain ⟨pl, hpl, -, hall⟩ := accept_checks r.input r.opener r.decoded.accept
  cases Except.ok.inj (hpl.symm.trans r.decoded.planned)
  obtain ⟨p, o, hp, ho, hacc, -⟩ := hall pi tid hm
  rcases hacc with h | ⟨why, h⟩
  · exact ⟨p, o, none, hp, ho, tileAcceptMeans p (noiseOf p tid) tid o none h⟩
  · exact ⟨p, o, some why, hp, ho, tileAcceptMeans p (noiseOf p tid) tid o (some why) h⟩

/-- **One execution of any prover of Core's execution.** If Core's `play` of a general strategy's own answers on
`pearl` accepts, then the run is five messages the deployed check accepts (`r`), its ticket and openings are the
strategy's replies to what it was delivered, and every tile its plan asks for satisfies `TileEquation`. No sample space
and no other run enter. -/
theorem play_opened {X : Type} {p v : Party} {witness : I p X} {saltIn sampleIn : I v Message × ℕ}
    {commit : X → Message → Option Message} {open_ : X → Message → Message → Option Message}
    {input : ℕ → Provider I Id} {d salt sample : Message} (σ : Rounds.Execution.Strategy) (hv : v ≠ p)
    (hs : ∀ j, input j saltIn.1 = some salt) (hc : ∀ j, input j sampleIn.1 = some sample)
    (yes : ((play (σ.answers p input (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d)
      (pearl B P select p v witness saltIn sampleIn commit open_) fun _ => some d).run []).1 () = some [true]) :
    ∃ r : AcceptedRun B P select, r.transcript.declaration = d ∧ r.transcript.salt = salt ∧
      r.transcript.sample = sample ∧ σ [[salt]] = some r.transcript.ticket ∧
      σ [[salt], [salt, sample]] = some r.transcript.openings ∧
      ∀ pi tid, (pi, tid) ∈ r.decoded.plan.todo → ∃ q o bound, r.passes[pi]? = some q ∧ r.opener pi tid = .ok o ∧
        TileEquation q tid o bound := by
  obtain ⟨r, ⟨hd, hsalt, ht, ho⟩, hsm⟩ := runs_of_general σ hv hs hc yes
  exact ⟨r, hd, hsalt, hsm, ht, hsm ▸ ho, r.opened⟩

/-- The oracle of the game the deployed theorems are stated in. Pearl+'s noise is SHA-512's and never reads it
(`sha512Sem`), so the statements here fix it at the trivial one. -/
abbrev noOracle : Unit → Unit := id

/-- **Pearl+ is sound against every prover of Core's execution.** Fix any general strategy `σ` for the prover on
`pearl Boundary.bytes`, a declaration `d` and a first challenge `salt`, which decodes to the coins `k`; let `r₀` be any
accepted run of `σ` there, on a served instance whose fixed operands are one each. There is one salt `x`, `Coins.saltAt`
of the first challenge at every pass's fixed operands' root, such that over a second challenge of `L` uniform bytes the
probability is at most `DELTA + η` (`DELTA` 1/100, `η` the sample's distance from uniform, `SampleWithin`) that Core's `play` of `σ`'s own answers accepts and the run leaves the tiles
that are not good at `x` more than `epsilon` of the tickets; or two of `σ`'s openings collide (`Rewound`); or two
messages hashed in checking the salt coin's openings collide (`CoinCollision`).

This is about the family of `σ`'s runs at the first challenge, not one run: the tiles "not good" are fixed by `σ`'s
replies over all samples (`Strategy.good`), and the probability is over the sample. What one accepted run shows by
itself is `play_opened`. It is not established that the values behind the ticket were computed before the sample was
seen: the bound holds equally of a prover that forms each sampled tile's opening on demand.

A tile's noise is SHA-512's at the salt `x`, not an oracle's (`noOracle`). It holds at every first challenge, so over
a uniform one. Kinds of assumption: no restriction on `σ`'s computation; the
two collisions are exhibited, not assumed away; the idealized primitive is the error term `η`, which nothing here
bounds (`η = 1` always holds, `η = 0` is the ideal stream); with no hash stream at all the bound `DELTA` holds over
uniform tickets (`sound_tied` at `Strategy.ofGeneral σ`). -/
theorem sound_play (σ : Rounds.Execution.Strategy) {X : Type} {p v : Party} {witness : I p X}
    {saltIn sampleIn : I v Message × ℕ} {commit : X → Message → Option Message}
    {open_ : X → Message → Message → Option Message} (input : Message → ℕ → Provider I Id) (d salt : Message)
    {r₀ : AcceptedRun Boundary.bytes P select} (h₀ : (Strategy.ofGeneral σ).runs d salt r₀)
    (one : OneOperand r₀.passes) (served : P.testInstance = false) {k : Coins}
    (hk : (bytes? salt).bind Coins.ofChallenge? = some k) {L : ℕ} {η : ℝ}
    (within : SampleWithin r₀.passes P.draws L η)
    (ticketed : ticketTotal (tickets r₀.passes) ≠ 0) :
    (∃ x, (∀ q ∈ r₀.passes, k.saltAt q.weightsRoot = .ok x) ∧
      pr (fun src : Fin L → Fin 256 => ∃ (m : Message) (r : AcceptedRun Boundary.bytes P select),
        Boundary.bytes.source m = some (Properties.Spot.bytesOf src) ∧
        ((play (σ.answers p (input m) (pearl Boundary.bytes P select p v witness saltIn sampleIn commit open_)
            fun _ => some d)
          (pearl Boundary.bytes P select p v witness saltIn sampleIn commit open_) fun _ => some d).run []).1 () =
            some [true] ∧
        (Strategy.ofGeneral σ).runs d salt r ∧ r.transcript.sample = m ∧
        ¬ TicketShare r₀.passes (badTiles (fun _ : Unit => _root_.Pouw.PearlPlus.Bridge.bytesNat x) (runRoot r₀.passes) noOracle ()
          r₀.passes ((Strategy.ofGeneral σ).table d salt r₀).workload ((Strategy.ofGeneral σ).table d salt r₀).trace)
          (epsilon P.draws r.over DELTA)) ≤ (DELTA : ℝ) + η) ∨
      Rewound ((Strategy.ofGeneral σ).table d salt r₀) ∨
      ∃ q ∈ r₀.passes, ∃ o, CoinCollision 0 o (k.opening 0 q.weightsRoot) := by
  rcases r₀.salt_tied (h₀.2.1 ▸ hk) with tied | col
  · rcases sound_of_sampleWithin noOracle () (Strategy.ofGeneral σ) d salt h₀ one served within ticketed with h | rew
    · refine .inl ⟨r₀.passes[0]!.salt, fun q hq => ?_, le_trans (_root_.Pouw.pr_mono ?_) h⟩
      · have e : q.salt = r₀.passes[0]!.salt := (planMeans _ _ r₀.decoded.planned).2.2.1 q hq
        exact (tied q hq).trans (congrArg Except.ok e)
      · rintro src ⟨m, r, hm, -, hr, hmr, hn⟩
        subst hmr
        exact ⟨r, hr, Option.some.inj (r.decoded.sample_eq.symm.trans hm), hn⟩
    · exact .inr (.inl rew)
  · exact .inr (.inr col)

/-! ## Both challenges -/

/-- The verifier's message of a challenge's bytes. -/
def challenge (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- **Pearl+ over both challenges, drawn as the protocol draws them**: the first uniform on 224 bytes, then the
sample's source uniform on `L` bytes, for one strategy and one declaration fixed before either. For a fixed `η ≥ 0`
the probability is at most `DELTA + η` (`DELTA` 1/100) that the strategy has an accepted run `r` on the two challenges which leaves the tiles that are not
good at its salt more than `epsilon` of the tickets, with no collision among the strategy's openings at that first
challenge (`Rewound`), on a run whose fixed operands are one each, whose tickets are not all zero, and whose sample is
within `η` of uniform (`SampleWithin`). `η` is the distance of the SHA-512-derived sample from uniform at the run's
tickets, a number nothing here bounds: at `η = 1` the statement is trivially true, at `η = 0` it is the ideal stream's.

The premises of the pointwise statement that depend on the first challenge are conditions on the run inside the
event, since the passes, so the tickets, are the ticket's and vary with the first challenge. Nothing is claimed of first
challenges at which they fail. The salt of `r` is one for the declaration and the first challenge, within the scope of
`salt_of_declaration`. Averaging is `Pouw.pr_prod_le`. -/
theorem sound_play_joint (σ : Rounds.Execution.Strategy) (d : Message) (L : ℕ) {η : ℝ}
    (hη : 0 ≤ η) (served : P.testInstance = false) :
    pr (fun cs : (Fin 224 → Fin 256) × (Fin L → Fin 256) =>
      ∃ r : AcceptedRun Boundary.bytes P select,
        (Strategy.ofGeneral σ).runs d (challenge (Properties.Spot.bytesOf cs.1)) r ∧
        r.decoded.source = Properties.Spot.bytesOf cs.2 ∧
        OneOperand r.passes ∧ SampleWithin r.passes P.draws L η ∧ ticketTotal (tickets r.passes) ≠ 0 ∧
        ¬ TicketShare r.passes ((Strategy.ofGeneral σ).notGood d (challenge (Properties.Spot.bytesOf cs.1)) noOracle () r)
          (epsilon P.draws r.over DELTA) ∧
        ¬ Rewound ((Strategy.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r)) ≤ (DELTA : ℝ) + η := by
  have hδ : (0 : ℝ) ≤ (DELTA : ℝ) := by
    have : (0 : ℚ) ≤ DELTA := by decide
    exact_mod_cast this
  refine _root_.Pouw.pr_prod_le _ _ (add_nonneg hδ hη) fun ch => ?_
  set salt := challenge (Properties.Spot.bytesOf ch) with hsalt
  set τ := Strategy.ofGeneral σ with hτ
  let Ψ : List Pass → ℕ → Prop := fun passes ov =>
    TicketShare passes (badTiles (fun _ : Unit => runSalt passes) (runRoot passes) noOracle () passes
      (Pouw.answers (τ.runs (B := Boundary.bytes) (P := P) (select := select) d salt) passes P.draws).workload
      (Pouw.answers (τ.runs (B := Boundary.bytes) (P := P) (select := select) d salt) passes P.draws).trace)
      (epsilon P.draws ov DELTA)
  by_cases hex : ∃ (src : Fin L → Fin 256) (r : AcceptedRun Boundary.bytes P select), τ.runs d salt r ∧
      r.decoded.source = Properties.Spot.bytesOf src ∧ OneOperand r.passes ∧ SampleWithin r.passes P.draws L η ∧
      ticketTotal (tickets r.passes) ≠ 0 ∧ ¬ Ψ r.passes r.over ∧ ¬ Rewound (τ.table d salt r)
  · obtain ⟨-, r₀, h₀, -, one, uni, tick, -, hrew⟩ := hex
    rcases sound_of_sampleWithin noOracle () τ d salt h₀ one served uni tick with h | rew
    · refine le_trans (_root_.Pouw.pr_mono ?_) h
      rintro src ⟨r, hr, hsrc, -, -, -, hbad, -⟩
      have e : r.passes = r₀.passes := (τ.ticketFirst (B := Boundary.bytes) (P := P) (select := select) d salt).passes hr h₀
      have hb : ¬ Ψ r.passes r.over := hbad
      rw [e] at hb
      exact ⟨r, hr, hsrc, hb⟩
    · exact absurd rew hrew
  · refine le_trans (_root_.Pouw.pr_mono (P' := fun _ => False) fun src h => hex ⟨src, h⟩) ?_
    refine le_trans (le_of_eq ?_) (add_nonneg hδ hη)
    unfold _root_.Pouw.pr Claims.Pr Claims.prUniform
    simp

/-! ## At concrete numbers -/

theorem TicketShare.mono {passes : List Pass} {bad : Finset ℕ} {ε ε' : ℚ} (h : TicketShare passes bad ε)
    (le : ε ≤ ε') : TicketShare passes bad ε' :=
  le_trans h (mul_le_mul_of_nonneg_right (by exact_mod_cast le) (Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _))

/-- **At 44 samples, none over its bound: with probability at least 99/100 − η, at most one tenth of the tickets are on
tiles that are not good.** `sound_play_joint` with the numbers substituted (`epsilon_tenth`): over both challenges, the
probability is at most 1/100 + η that the strategy has an accepted run, none of whose samples is over the inert-work
bound, which leaves the tiles that are not good more than 10% of the tickets (and meets the joint statement's other
conditions). -/
theorem sound_play_tenth (σ : Rounds.Execution.Strategy) (d : Message) (L : ℕ) {η : ℝ}
    (hη : 0 ≤ η) (served : P.testInstance = false) (samples : P.draws = 44) :
    pr (fun cs : (Fin 224 → Fin 256) × (Fin L → Fin 256) =>
      ∃ r : AcceptedRun Boundary.bytes P select,
        (Strategy.ofGeneral σ).runs d (challenge (Properties.Spot.bytesOf cs.1)) r ∧
        r.decoded.source = Properties.Spot.bytesOf cs.2 ∧
        OneOperand r.passes ∧ SampleWithin r.passes P.draws L η ∧ ticketTotal (tickets r.passes) ≠ 0 ∧
        r.over = 0 ∧
        ¬ TicketShare r.passes ((Strategy.ofGeneral σ).notGood d (challenge (Properties.Spot.bytesOf cs.1)) noOracle () r)
          (1 / 10) ∧
        ¬ Rewound ((Strategy.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r)) ≤ 1 / 100 + η := by
  have hδ : (DELTA : ℝ) = 1 / 100 := by
    have : DELTA = 1 / 100 := by decide +kernel
    rw [this]; norm_num
  rw [← hδ]
  refine le_trans (_root_.Pouw.pr_mono ?_) (sound_play_joint (select := select) σ d L hη served)
  rintro cs ⟨r, hr, hsrc, one, uni, tick, hover, hbad, hrew⟩
  refine ⟨r, hr, hsrc, one, uni, tick, fun h => hbad (h.mono ?_), hrew⟩
  rw [samples, hover]
  exact epsilon_tenth.2.1

/-! ## The challenge's encoding -/

/-- A byte's bits, the least significant first. -/
def byteBits (x : UInt8) : List Bool := List.ofFn fun j : Fin 8 => x.toBitVec.getLsbD j

theorem byte_of_bits : ∀ n : Fin 256,
    UInt8.ofNat ((if (BitVec.ofNat 8 n).getLsbD 0 = true then 2 ^ 0 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 1 = true then 2 ^ 1 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 2 = true then 2 ^ 2 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 3 = true then 2 ^ 3 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 4 = true then 2 ^ 4 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 5 = true then 2 ^ 5 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 6 = true then 2 ^ 6 else 0) +
      (if (BitVec.ofNat 8 n).getLsbD 7 = true then 2 ^ 7 else 0)) = UInt8.ofNat n := by decide +kernel

theorem go_byte (x : UInt8) (rest : List Bool) (acc : ByteArray) :
    bytes?.go (fun b i => if b = true then 2 ^ i else 0) (byteBits x ++ rest) acc =
      bytes?.go (fun b i => if b = true then 2 ^ i else 0) rest (acc.push x) := by
  have hx : x = UInt8.ofNat x.toNat := by simp
  have hb : x.toBitVec = BitVec.ofNat 8 (⟨x.toNat, x.toNat_lt⟩ : Fin 256) := by
    apply BitVec.eq_of_toNat_eq; simp
  have h := byte_of_bits ⟨x.toNat, x.toNat_lt⟩
  rw [← hb] at h
  simp only [byteBits, List.ofFn_succ, List.ofFn_zero, List.cons_append, List.nil_append]
  rw [bytes?.go]
  simp only [Fin.val_zero, Fin.val_succ] at *
  rw [h, ← hx]

theorem go_bytes : ∀ (l : List UInt8) (acc : ByteArray),
    bytes?.go (fun b i => if b = true then 2 ^ i else 0) (l.flatMap byteBits) acc = some ⟨acc.data ++ l.toArray⟩
  | [], acc => by simp [bytes?.go]
  | x :: l, acc => by
    rw [List.flatMap_cons, go_byte, go_bytes l]
    simp [ByteArray.push]

theorem bits_getElem? : ∀ (l : List UInt8) (i : ℕ),
    (l.flatMap byteBits)[i]? = (l[i / 8]?).map fun x => x.toBitVec.getLsbD (i % 8)
  | [], i => by simp
  | x :: l, i => by
    rw [List.flatMap_cons]
    by_cases h : i < 8
    · rw [List.getElem?_append_left (by simp [byteBits]; exact h)]
      simp [byteBits, Nat.div_eq_of_lt h, Nat.mod_eq_of_lt h, h]
      interval_cases i <;> rfl
    · have h8 : 8 ≤ i := Nat.le_of_not_lt h
      rw [List.getElem?_append_right (by simp [byteBits]; exact h8), bits_getElem? l]
      have e1 : (i - (byteBits x).length) / 8 = i / 8 - 1 := by simp [byteBits]; omega
      have e2 : (i - (byteBits x).length) % 8 = i % 8 := by simp [byteBits]; omega
      have e3 : i / 8 = (i / 8 - 1) + 1 := by omega
      rw [e1, e2]
      conv_rhs => rw [e3, List.getElem?_cons_succ]

/-- A challenge's bits are its bytes' bits in order. -/
theorem challenge_bits (b : ByteArray) : challenge b = b.data.toList.flatMap byteBits := by
  apply List.ext_getElem?
  intro i
  rw [bits_getElem?, challenge, List.getElem?_ofFn]
  have hs : b.data.toList.length = b.size := Array.length_toList
  by_cases h : i < 8 * b.size
  · have h8 : i / 8 < b.data.toList.length := by rw [hs]; omega
    simp [h, Verity.bitsOfBytes, List.getElem?_eq_getElem h8, ByteArray.getElem_eq_getElem_data]
  · have h8 : b.data.toList.length ≤ i / 8 := by rw [hs]; omega
    simp [h, List.getElem?_eq_none h8]

/-- **The boundary reads back the bytes the verifier sends**: so the first challenge's 224 bytes are the coins the
boundary decodes, and the joint statement's event is not empty for want of a decoding. -/
theorem bytes?_challenge (b : ByteArray) : bytes? (challenge b) = some b := by
  rw [bytes?, challenge_bits, go_bytes]
  cases b
  simp [ByteArray.emptyWithCapacity]
  rfl

/-! ## The salt as a function of the declaration and the first challenge -/

/-- **The salt of a version-2 record `w` and a first challenge's bytes `c`**: `declaredSalt` of the coins `c` decodes
to; empty where `c` is not 224 bytes or `w`'s declared roots have no fold or no salt. No message of the prover enters. -/
def challengeSalt (w : Lean.Json) (c : ByteArray) : ByteArray :=
  ((Coins.ofChallenge? c).bind fun k => (declaredSalt k w).toOption).getD ByteArray.empty

/-- **Pearl+ over both challenges, at the salt the declaration and the first challenge fix.** `sound_play_joint` for a
declaration `d` whose record `w` states version 2, with the tiles' salt the function `challengeSalt w` of the first
challenge's bytes in place of the run's own: for one strategy and one declaration fixed before either challenge, the
probability is at most `DELTA + η` that the strategy has an accepted run `r` on the two challenges which leaves the
tiles that are not good at `challengeSalt w` of the first challenge more than `epsilon` of the tickets, and which
exhibits no collision: none among the strategy's openings (`Rewound`), none in checking the salt coin's openings
(`CoinCollision`), no two passes' different fixed operands' roots with one salt (`SaltCollision`), no two passes'
different sets of roots with one fold (`FoldCollision`). The run's own conditions stay inside the event: every pass
states the operands it reads (`OperandsStated`), its tickets are not all zero, and its sample is within `η` of uniform
(`SampleWithin`). `OneOperand` is no longer a condition: the record gives it. -/
theorem sound_play_joint_declared (σ : Rounds.Execution.Strategy) (d : Message) (L : ℕ) {η : ℝ}
    (hη : 0 ≤ η) (served : P.testInstance = false) {D : Declaration} {w : Lean.Json} (hd : select d = some D)
    (hw : D.window = some w) (version : wVersion w = .ok W_VERSION) :
    pr (fun cs : (Fin 224 → Fin 256) × (Fin L → Fin 256) =>
      ∃ r : AcceptedRun Boundary.bytes P select,
        (Strategy.ofGeneral σ).runs d (challenge (Properties.Spot.bytesOf cs.1)) r ∧
        r.decoded.source = Properties.Spot.bytesOf cs.2 ∧
        (∀ p ∈ r.passes, OperandsStated p) ∧ SampleWithin r.passes P.draws L η ∧
        ticketTotal (tickets r.passes) ≠ 0 ∧
        ¬ TicketShare r.passes
          (badTiles (fun _ : Unit => _root_.Pouw.PearlPlus.Bridge.bytesNat (challengeSalt w (Properties.Spot.bytesOf cs.1)))
            (runRoot r.passes) noOracle () r.passes
            ((Strategy.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r).workload
            ((Strategy.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r).trace)
          (epsilon P.draws r.over DELTA) ∧
        ¬ Rewound ((Strategy.ofGeneral σ).table d (challenge (Properties.Spot.bytesOf cs.1)) r) ∧
        (∀ k, Coins.ofChallenge? (Properties.Spot.bytesOf cs.1) = some k →
          (¬ ∃ p ∈ r.passes, ∃ o, CoinCollision 0 o (k.opening 0 p.weightsRoot)) ∧
            ¬ ∃ p ∈ r.passes, ∃ q ∈ r.passes, SaltCollision k p.weightsRoot q.weightsRoot) ∧
        ¬ ∃ p ∈ r.passes, ∃ q ∈ r.passes, FoldCollision p.weightRoots q.weightRoots) ≤ (DELTA : ℝ) + η := by
  refine le_trans (_root_.Pouw.pr_mono ?_) (sound_play_joint (select := select) σ d L hη served)
  rintro cs ⟨r, hr, hsrc, stated, uni, tick, hbad, hrew, hcol, hfold⟩
  have hw' : r.declared.window = some w := by
    have h := r.selected
    rw [hr.1, hd] at h
    cases h
    exact hw
  obtain ⟨k, hk, -⟩ := r.coins
  have hk' : Coins.ofChallenge? (Properties.Spot.bytesOf cs.1) = some k := by
    rw [hr.2.1, bytes?_challenge] at hk
    simpa using hk
  obtain ⟨c1, c2⟩ := hcol k hk'
  have all := (r.salt_declared hk hw' version stated).resolve_right (by
    rintro (h | h | h)
    exacts [c1 h, c2 h, hfold h])
  have h0 : r.passes[0]! ∈ r.passes := by
    cases hp : r.passes with
    | nil =>
      rw [hp] at tick
      exact absurd rfl tick
    | cons a l => simp
  have hs : challengeSalt w (Properties.Spot.bytesOf cs.1) = r.passes[0]!.salt := by
    simp [challengeSalt, hk', (all _ h0).2, Except.toOption]
  rw [hs] at hbad
  exact ⟨r, hr, hsrc, r.oneOperand hw' version, uni, tick, hbad, hrew⟩

end Verity.Constructions.Pouw
