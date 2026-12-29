import Proofs.Constructions.Chance
import Proofs.Constructions.Pous.Relation
import Proofs.Constructions.Pous.Verifier
import Proofs.Pous.PeriodDeployed
import Proofs.Pous

/-!
# PoUS: soundness

* (a) `sound`, **unconditional**: an accept of `verify` establishes `Setup`, and the answers on time or a `Break`
  (`Pous.EndToEnd.SecurityProofs.runCertifiesAt` after `verify_iff`). At the deployed
  point the accept is the event the storage bound counts (`accepted_of_verify`).
* (b) `storage`, **conditional**: `Pous.Period.SecurityProofs.periodHeldDeployed` with each hypothesis a named
  argument; `ring`, its ring-model core (`endToEndRingDeployed`); `error_eq` and `stateBound_eq`, its numbers.
* Findings: `certify_deployed`, `certify_small`; and `instantiates_iff`, `Instantiates` as the open `AnswersAreCode`.
* (c) `idealPermutations`: the proved bound for `m1p`, ideal permutations, **not P2**, as evidence for the conjecture
  (b) takes.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period PousVerifier PousVerifier.Properties MemoryAttester
  MemoryAttester.Properties
open scoped ENNReal

/-! ## (a) Unconditional -/

/-- **An accept certifies the setup, and the answers or a break.** If `verify` accepts, it publishes `certify` of the
point, `C*` decodes to the committed payload and setup published its root (`Setup`), and on every memory attester
`dev` the holder of the session's key ran that session with every answer the challenged block of `C*`, on time
(`Answered`), or the run's own data holds a SHA-512 collision or an LMS forgery under a trusted key (`Break`). No
assumption. -/
theorem sound {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) (dev : Challengers) :
    out = RunProtocol.certify p.point ∧
      Setup p.point p.trusted.toList e.setup.commitment e.setup.store pub e.session p.sessionId ∧
      (Answered dev e.session e.setup.store ∨
        Break p.point p.trusted.toList pub e.digests e.session dev e.setup.store) := by
  obtain ⟨ha, hout, -⟩ := (verify_iff p pub e out prof).1 h
  exact ⟨hout, runCertifiesAt_iff.1 SecurityProofs.runCertifiesAt _ _ _ _ _ _ _ _ dev ha⟩

/-- **The relation, or a break.** -/
theorem relation_or_break {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) (dev : Challengers) :
    Relation p.point p.trusted.toList e.setup.commitment e.setup.store pub e.session p.sessionId dev ∨
      Break p.point p.trusted.toList pub e.digests e.session dev e.setup.store :=
  let ⟨_, hs, ha⟩ := sound h dev
  ha.imp (⟨hs, ·⟩) id

/-- **At the deployed point an accept is `Pous.EndToEnd.Accepted`**, the decision `Audits.Accepts` reads and
`storage` bounds. -/
theorem accepted_of_verify {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (hp : p.point = Run.DEPLOYED)
    (h : verify p pub e = .accept out prof) :
    Accepted p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session p.sessionId := by
  have ha := ((verify_iff p pub e out prof).1 h).1
  rw [hp] at ha
  exact (RunProtocol.accepts_deployed _ _ _ _ _ _ _).1 ((RunProtocol.accepts_iff _ _ _ _ _ _ _ _ _).2 ha)

/-! ## (b) Conditional: the storage bound -/

/-- **The storage bound, at the deployed point (`2^19` blocks of 16,448 bits, `k = 105`, deadline 854 µs).**
Hypotheses, each named:

* `conjecture`: `P2RingAuditSecure` at the deployed budget `(16,446, 2^20, 2^64)` (multiplication rounds, key queries,
  ring operations per answer), a **conjecture** about P2 in the ring model;
* `device`: `DeviceModel`, an **assumption** about hardware, falsifiable by measurement: each on-time answer within
  that budget, and the prover's state at each round boundary within `B + S_chip + Σ cap_i · round` bits;
* `instantiation`: `Instantiates`, an **assumption**: on a certified coin the challenger's sample is the ring game's
  and the prover's ring-model answers are the challenged blocks;
* `charge`: `S · len + S_chip + Σ cap_i · round ≤ S₀`, arithmetic about the certificate.

Then for every value `o` of the other audits' coins, the probability over the capacity coins (primitive, the
challenger's hm96 coins and streams) that the verifier's whole decision accepts, with no break of the period's data,
while the capacity account held fewer than `S · len` **bit-ticks** over the capacity window, is at most
`δ + ε_max = 1% + 2^-128` (`error_eq`) for this one audit. `S` is bits per tick; `S₀ = 8,169,621,180` bits
(`stateBound_eq`). -/
theorem storage (conjecture : P2.Assumptions.P2RingAuditSecure RING_D RING_Q RING_L)
    {ι α ΩW ΩQ : Type} [Fintype ι] [Fintype α] (d : ResourceAccounting.Device ι)
    (r : ResourceAccounting.Run d α ΩW ΩQ ((ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams))
    (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) (round : ℕ) (S : ℝ)
    (device : DeviceModel r P τ RING_D RING_Q RING_L round) (instantiation : Instantiates P τ)
    (charge : S * (r.win .capacity).len + d.chip + ((∑ i, d.cap i * round : ℕ) : ℝ) ≤ _root_.Pous.EndToEnd.S)
    (o : ΩW × ΩQ) :
    Claims.Pr (fun x : (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams =>
        P.Accepts (o.1, o.2, x) ∧ ¬ P.Break (o.1, o.2, x) ∧
          (r.held (o.1, o.2, x) : ℝ) < S * (r.win .capacity).len) ≤
      (Params.δ : ℝ) + Params.εMax.toReal :=
  Period.SecurityProofs.periodHeldDeployed conjecture ι α ΩW ΩQ d r P τ round S device instantiation charge o

/-- **The ring-model audit** the storage bound rests on: under `conjecture`, every `S₀`-bit server within the deployed
budget passes a session with probability at most `1% + 2^-128` over the primitive, the challenger's coins and its
uniform streams. -/
theorem ring (conjecture : P2.Assumptions.P2RingAuditSecure 16446 (2 ^ 20) (2 ^ 64)) (session : ByteArray)
    (W : Bits sch.n) (A : Server _root_.Pous.EndToEnd.S 16446 (2 ^ 20) (2 ^ 64)) :
    Claims.Pr (Passes session W A) ≤ (Params.δ : ℝ) + Params.εMax.toReal :=
  (Chance.pr_le_of_prCoin ENNReal.ofReal_ne_top Period.SecurityProofs.εMax_ne_top
    (EndToEnd.SecurityProofs.endToEndRingDeployed conjecture session W A)).trans_eq
    (by rw [ENNReal.toReal_ofReal (by norm_num [Params.δ])])

/-- The error: `δ + ε_max = 1% + 2^-128`. -/
theorem error_eq : (Params.δ : ℝ) + Params.εMax.toReal = 1 / 100 + (2⁻¹ : ℝ) ^ 128 := by
  rw [Period.SecurityProofs.εMax_toReal]; norm_num [Params.δ]

/-- The state bound `S₀ = ⌊18/19 · 2^19 · 16,448⌋` bits. -/
theorem stateBound_eq : _root_.Pous.EndToEnd.S = 8169621180 := Period.SecurityProofs.S_eq

/-! ## (c) Evidence: ideal permutations, not P2 -/

/-- **Ideal permutations, not P2** (`m1p`): at every block count from `2^8` to `2^23` and payload width, the abstract
model with `128` more bits a block than `⌊ρ·|C|⌋` and `2^20` forward queries an answer passes `105` sequential
challenges with probability at most `1% + 2^-128`; and its `64`- and `256`-bit rows. Unconditional. It is evidence for
`conjecture`, which asserts P2 is no easier than this model, and no part of the storage bound. -/
theorem idealPermutations : Guarantees.P2SlackFamilyUncond := SecurityProofs.P2SlackFamilyUncond

/-! ## Findings: the executable against `storage`, checked -/

/-- **`certify` publishes `S₀` itself at the deployed point**: certified, with `s_bits = ⌊ρ · blocks · w⌋ = S₀`, nothing
of the chip, the side channels or the window subtracted, while `storage`'s `charge` asks
`S · len + S_chip + Σ cap_i · round ≤ S₀` of the bits a tick it bounds. -/
theorem certify_deployed :
    (RunProtocol.certify Run.DEPLOYED).certified = true ∧ (RunProtocol.certify Run.DEPLOYED).sBits = _root_.Pous.EndToEnd.S := by
  rw [stateBound_eq]; exact ⟨rfl, rfl⟩

/-- **`certify` certifies a store of `2^8` blocks**, below the `2^19` where P2's ring conjectures start, citing the
`m1p` theorem (`familyCertificate`), which is about ideal permutations, not P2. -/
theorem certify_small :
    (RunProtocol.certify { Run.DEPLOYED with params := ⟨16448, 21065, 2 ^ 8, 1⟩ }).certified = true ∧
      (RunProtocol.familyCertificate 16448 21065 (2 ^ 8)).map (·.theoremName) =
        some "Pous.SecurityProofs.P2SlackFamilyUncond" ∧ 2 ^ 8 < 2 ^ 19 := by
  exact ⟨rfl, rfl, by norm_num⟩

/-! ## The instantiation -/

/-- **The index–coin step.** On every coin where the period is certified, the indices the challenger recorded in the
session it signed are the ones the ring game draws from that coin's streams (`Drawn`). No headline takes it:
`Instantiates` reads the prover's answers at the drawn indices, never the recorded ones (`instantiates_iff`).
`not_indexCoin` refutes it at the certified honest witness, which records block 0 every round
(`certified_indices`); `zeroAudit_indexCoin` meets it, with an accept, only at a challenger that runs at one coin. -/
def IndexCoin {ΩW ΩQ : Type} (P : Audits ΩW ΩQ) : Prop :=
  ∀ (o : ΩW × ΩQ) x I v, Drawn P.sid x I v → P.Certified (o.1, o.2, x) →
    ∀ run ∈ (P.device (o.1, o.2, x)).sessions (P.session (o.1, o.2, x)).signed.publicKey,
      run.commitment = (P.session (o.1, o.2, x)).commitment →
        ∀ j : Fin 105, run.coins.indices[j.val]! = (I j).val

/-- **What `Instantiates` asks once the sample is drawn (open).** Wherever the coin draws `I` and the period is certified,
the prover's ring-model answers at `I` are the ring code's blocks there. `Certified` gives that the recorded answers are
`C*`'s blocks at the recorded indices; what remains is that `τ`'s answers are the recorded ones, and that `C*`'s block
read as 16,448 bits is the ring code's block under the coin's primitive. The second at `φ = id` with the
code's SHA-512 keys is the deployed tree's `DecodeIsModel`, a stated `Prop`; taking the primitive uniform in their place
is the instantiation proper, which no theorem gives. -/
def AnswersAreCode {ΩW ΩQ : Type} (P : Audits ΩW ΩQ) (τ : Strategy ΩW ΩQ) : Prop :=
  ∀ (o : ΩW × ΩQ) x I v, Drawn P.sid x I v → P.Certified (o.1, o.2, x) →
    P.answers τ o x I = List.ofFn fun j => (sch.enc (P.W o) x.1 ()).2 (I j)

/-- A coin draws one sample. -/
theorem drawn_unique {sid : ByteArray} {x : (ringRO (2 ^ 19) 16448 (2 ^ 16448 - 21065)).Ω × HmCoins × Streams}
    {I I' : Fin 105 → Fin (2 ^ 19)} {v v' : ByteArray × ByteArray} (h : Drawn sid x I v) (h' : Drawn sid x I' v') :
    I = I' :=
  funext fun j => Fin.ext (Option.some.inj ((h.1 j).symm.trans (h'.1 j)))

/-- **`Instantiates` is `AnswersAreCode`** at a 32-byte session id: every coin draws exactly one sample
(`coinView_some`, `uniformOn_split`). -/
theorem instantiates_iff {ΩW ΩQ : Type} {P : Audits ΩW ΩQ} {τ : Strategy ΩW ΩQ} (hsid : P.sid.size = 32) :
    Instantiates P τ ↔ AnswersAreCode P τ := by
  constructor
  · intro h o x I v hD hc
    obtain ⟨I', v', hD', ha⟩ := h o x hc
    rw [drawn_unique hD hD']
    exact ha
  · intro answers o x hc
    obtain ⟨v, hv⟩ := EndToEnd.SecurityProofs.coinView_some P.sid hsid x.2.1 (EndToEnd.SecurityProofs.splitAll x.2.2).1
    exact ⟨_, v, ⟨fun j => EndToEnd.SecurityProofs.uniformOn_split (x.2.2 j), hv⟩, answers o x _ v
      ⟨fun j => EndToEnd.SecurityProofs.uniformOn_split (x.2.2 j), hv⟩ hc⟩

end Verity.Constructions.Pous
