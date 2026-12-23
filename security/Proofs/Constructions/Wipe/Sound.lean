import Proofs.Constructions.Wipe.Verifier
import Proofs.Pous.StreamedWipe.Family
import Proofs.Properties.Pous.Wipe

/-!
# The wipe: soundness

* `relation_or_break`, **unconditional**: an accept of the last round establishes the relation, or an explicit break.
* `erasure`, **conditional** on `Faithful`: the server cannot pass and keep more than the published formula's bits.
* `erasure_needs_prf`: the labels' PRF advantage in that bound cannot be dropped.
* Findings: `certifies_nothing`, `survivorBound_vacuous`, `list_threshold`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open Lean (Json)
open MemoryAttester MemoryAttester.Properties
open _root_.Pous (Bits pr)
open _root_.Pous.StreamedWipe (Prover Keeps prfAdvantage wipeDistinguisher winReal)
open scoped ENNReal

/-- **What an accept of `check` alone establishes**, whoever runs it: the session, or a break. -/
theorem session_or_break {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence}
    {out : WipeProtocol.Public} {prof : StreamedWipe.Params × Int} (ok : WipeProtocol.protocol.check p c e = .accept out prof)
    (dev : SignedWipeParty) : ∃ s, e.signed = some s ∧ (Session dev p.trusted c e s ∨ Break dev p.trusted s) := by
  obtain ⟨s, signed, -, hc, -⟩ := SecurityProofs.Wipe.accepted_of ok
  obtain ⟨s', hs', trusted, ran⟩ := SecurityProofs.wipeSigned _ _ _ _ _ dev ok
  obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
  exact ⟨s, signed, ran.imp_left fun ran => ⟨signed, by simpa using trusted, hc, ran⟩⟩

/-- **An accept establishes the relation, or a break.** For every model `dev` of the memory attesters, no assumption. -/
theorem relation_or_break {pp : WipeSpec.Params} {x : Json} {h : Core.Held} (ok : verify pp x h = .ok ())
    (dev : SignedWipeParty) : ∃ v s, Reads pp h v ∧ v.evidence.signed = some s ∧ Published pp v.evidence x ∧
      (Relation dev pp v s ∨ Break dev pp.trusted s) := by
  obtain ⟨v, s, reads, signed, opened, check, published, -⟩ := (verify_iff pp x h).1 ok
  obtain ⟨s', hs', holds⟩ := session_or_break check dev
  obtain rfl : s = s' := Option.some.inj (signed.symm.trans hs')
  exact ⟨v, s, reads, signed, published, holds.imp_left fun session => ⟨session, opened⟩⟩

/-! ## The resource claim -/

/-- The run's coins: the server's `q` bits of prior content and the attester's `k` reads, and its label key's `κ` bits. -/
abbrev Coins (pp : WipeSpec.Params) (q κ : ℕ) : Type :=
  (Bits q × (Fin pp.wipe.k → Fin pp.wipe.labels)) × Bits κ

/-- The attester's labels as the game's function family: SHA-512 of the key `K` gives and the index. -/
def labels (pp : WipeSpec.Params) {κ : ℕ} (key : Bits κ → ByteArray) (K : Bits κ) : Fin pp.wipe.labels → Bits 512 :=
  fun i => bits512 (wipeLabel (key K) i)

/-- What the attester draws and observes in a wipe besides its key and its reads. -/
structure Trace where
  salt : ByteArray
  startMark : ByteArray
  fillStartNs : ℤ
  fillEndNs : ℤ
  observed : List WipeObserved

/-- The attester's wipe of the session on the coins `o`. -/
def runOf (pp : WipeSpec.Params) (session : ByteArray) {q κ : ℕ} (key : Bits κ → ByteArray) (o : Coins pp q κ)
    (t : Trace) : WipeRun :=
  ⟨WipeSpec.commitment pp session, key o.2, t.salt, o.1.2, t.startMark, t.fillStartNs, t.fillEndNs, t.observed⟩

/-- **The device model.** On every coin, each wipe of this session run under a trusted key has the coins' key and reads
(the attester is faithful, and its reads are uniform and independent of the fill), and the server's answers in it are the
prover `P`'s: a function of the `M` bits it holds when the fill ends, the `E` bits it sent out by then and the reads so
far. So `M` counts every tier, `E` every bit out, and no label reaches the server's side another way. It says nothing of
sessions the attester did not run: a signature on one is a `Break`. `premises_hold` is an instance. -/
def Faithful (pp : WipeSpec.Params) (session : ByteArray) {q κ M E : ℕ} (key : Bits κ → ByteArray)
    (dev : Coins pp q κ → SignedWipeParty) (P : Prover pp.wipe.labels pp.wipe.k 512 q M E) : Prop :=
  ∀ o, ∀ pk ∈ pp.trusted, ∀ r ∈ (dev o).wipes pk, r.commitment = WipeSpec.commitment pp session →
    ∃ t, r = runOf pp session key o t ∧ (runOf pp session key o t).Plays P o.1.1

theorem labels_pos {w : StreamedWipe.Params} (valid : w.check = .ok ()) : 0 < w.labels := by
  refine Nat.pos_of_ne_zero fun none => ?_
  simp [StreamedWipe.Params.check, none, throw, throwThe, MonadExceptOf.throw, bind, Except.bind] at valid

/-- **The game's bound, for any event `A`** on whose coins the attester's run is accepted and the server's answers in it
are `P`'s. -/
theorem keeps_le {pp : WipeSpec.Params} {session : ByteArray} {q κ M E : ℕ} {key : Bits κ → ByteArray}
    {P : Prover pp.wipe.labels pp.wipe.k 512 q M E} (valid : pp.wipe.check = .ok ())
    (tiers : M = pp.wipe.labels * 512 + WipeProtocol.outsideBits pp.wipe)
    (kept : WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + E ≤ q) {A : Coins pp q κ → Prop}
    (ran : ∀ o, A o → ∃ t, (runOf pp session key o t).Accepted ∧ (runOf pp session key o t).Plays P o.1.1) :
    pr (fun o => A o ∧ Keeps P o.1.1 (labels pp key o.2) o.1.2) ≤
      (2⁻¹ : ℝ≥0∞) ^ 128 + prfAdvantage (labels pp key) (wipeDistinguisher P) := by
  obtain ⟨hr, hs⟩ := SecurityProofs.ratio_samples (SecurityProofs.params_check_k valid)
  refine le_trans (_root_.Pous.pr_mono fun o ⟨holds, keeps⟩ => ?_)
    (PousStreamedWipe.streamed_wipe_le_of_reads hr hs (labels_pos valid) tiers
      (by simpa [WipeProtocol.foreignBits, StreamedWipe.LABEL_BYTES] using kept) (labels pp key) P)
  obtain ⟨t, accepted, plays⟩ := ran o holds
  exact ⟨accepted.2.2.2.2.2 P o.1.1 plays, keeps⟩

/-- **A wiped server keeps little.** Under the device model, for every prover and every held messages as a function of
the coins: the probability that the last round accepts, with no break of the run's data, while the server still recovers
all `q` bits of its uniform prior content, is at most `2^-128` plus the labels' PRF advantage, once `q` is at least the
check's own formula at the session's `k` (`foreignBits`: the labels it can miss unseen, and the memory past the fill)
plus the egress `E`. The bound is one wipe's. Two inputs are unpriced: nothing in the list measures `E`, so its accept alone
gives no erasure bound (the deployed route to it is `wipeCountTied`, for the counted wipe, which is not in the list), and the key and reads are taken uniform where the code derives
them by SHA-512. -/
theorem erasure {pp : WipeSpec.Params} {session : ByteArray} {q κ M E : ℕ} {key : Bits κ → ByteArray}
    {dev : Coins pp q κ → SignedWipeParty} {P : Prover pp.wipe.labels pp.wipe.k 512 q M E}
    (faithful : Faithful pp session key dev P) (valid : pp.wipe.check = .ok ())
    (tiers : M = pp.wipe.labels * 512 + WipeProtocol.outsideBits pp.wipe)
    (kept : WipeProtocol.foreignBits pp.wipe (WipeProtocol.ratio pp.wipe.k) + E ≤ q)
    (x : Coins pp q κ → Json) (h : Coins pp q κ → Core.Held)
    (derived : ∀ o, (h o).bytes WipeSpec.SESSION_AT = session) :
    pr (fun o => (verify pp (x o) (h o) = .ok () ∧ ∀ v s, Reads pp (h o) v → v.evidence.signed = some s →
        ¬ Break (dev o) pp.trusted s) ∧ Keeps P o.1.1 (labels pp key o.2) o.1.2) ≤
      (2⁻¹ : ℝ≥0∞) ^ 128 + prfAdvantage (labels pp key) (wipeDistinguisher P) := by
  refine keeps_le (session := session) valid tiers kept fun o ⟨ok, unbroken⟩ => ?_
  obtain ⟨v, s, reads, signed, -, holds⟩ := relation_or_break ok (dev o)
  obtain ⟨⟨-, trusted, -, r, hr, hc, -, -, -, -, accepted⟩, -⟩ := holds.resolve_right (unbroken v s reads signed)
  rw [reads.1, derived o] at hc
  obtain ⟨t, rfl, plays⟩ := faithful o _ trusted r hr hc
  exact ⟨t, accepted, plays⟩

/-- **The PRF term cannot be dropped**: a server that finds the `κ`-bit key from the labels keeps all `q` bits of its
prior content in `q + κ` bits and always passes. So `erasure` is security only against servers for which the labels'
advantage is small, which is an assumption about computation (`prf/sha-512`), nowhere proved. -/
theorem erasure_needs_prf {N k b q κ : ℕ} (hN : 0 < N) (prf : Bits κ → Fin N → Bits b) :
    ∃ P : Prover N k b q (q + κ) 0, winReal prf P = 1 := by
  classical
  let find (L : Fin N → Bits b) : Bits κ := if h : ∃ K, prf K = L then h.choose else fun _ => false
  have found (K : Bits κ) : prf (find (prf K)) = prf K := by
    have h : ∃ K', prf K' = prf K := ⟨K, rfl⟩
    simp only [find, h, ↓reduceDIte]
    exact h.choose_spec
  have : Nonempty (Fin N) := ⟨⟨0, hN⟩⟩
  refine ⟨⟨fun z L => (Fin.append z (find L), fun _ => false), fun σ _ _ i => prf (fun j => σ (Fin.natAdd q j)) i,
    fun σ _ _ j => σ (Fin.castAdd κ j)⟩, _root_.Pous.pr_eq_one fun o => ⟨fun j => ?_, ?_⟩⟩
  · simp only [Fin.append_right]
    exact congrFun (found o.2) _
  · simp only [Keeps, Fin.append_left]

/-! ## Findings: the executable, checked -/

/-- **What the check publishes of every accepted wipe**: not certified, error 0, and all the declared memory as what may
survive. -/
theorem uncounted_eq (w : StreamedWipe.Params) : WipeProtocol.uncounted w = ⟨false, StreamedWipe.EGRESS_MAX_UNITS, ⟨0, 1⟩,
    WipeProtocol.memoryBits w, w.k, WipeProtocol.memoryBits w, WipeProtocol.ratioOf w⟩ := by
  have gap : (WipeProtocol.gaps w StreamedWipe.EGRESS_MAX_UNITS).isEmpty = false := by
    simp [WipeProtocol.gaps]
  simp [WipeProtocol.uncounted, WipeProtocol.certify, gap]

/-- **An accepted wipe certifies nothing**, on every accepted input: no attester signs the egress. `Published` says the
list's statement is this one. -/
theorem certifies_nothing {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence}
    {out : WipeProtocol.Public} {prof : StreamedWipe.Params × Int}
    (h : WipeProtocol.protocol.check p c e = .accept out prof) :
    out.certified = false ∧ out.eps = ⟨0, 1⟩ ∧ out.foreignBits = WipeProtocol.memoryBits c.params := by
  rw [(check_out h).1, uncounted_eq]
  exact ⟨rfl, rfl, rfl⟩

/-- **So the deployed tree's `WipeSurvivorBound` says nothing of this check**: it assumes an accept that certifies. -/
theorem survivorBound_vacuous {p : WipeProtocol.Params} {c : StreamedWipe.Commitment} {e : WipeProtocol.Evidence}
    {mib : ℤ} {eps : Core.Ratio} {f k m r : ℕ} {prof : StreamedWipe.Params × Int} :
    WipeProtocol.protocol.check p c e ≠ .accept ⟨true, mib, eps, f, k, m, r⟩ prof :=
  fun h => Bool.noConfusion (certifies_nothing h).1

/-- **At the parameters `tools/verity/configurations/onsite_list.toml` sets under `[params."verity/wipe/v0"]`** (4 labels, 3 reads, one tier of 256 bytes) `erasure` begins at 1,671 of
the 2,048 bits. -/
theorem list_threshold : let w : StreamedWipe.Params := ⟨4, 3, 1, 3000000, #[("gpu", 256)]⟩
    WipeProtocol.foreignBits w (WipeProtocol.ratio w.k) = 1671 ∧ WipeProtocol.memoryBits w = 2048 := by
  decide +kernel

end Verity.Constructions.Wipe
