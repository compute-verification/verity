import Proofs.Constructions.Pous.Sound
import Proofs.Constructions.Lists
import constructions.PoUS.Protocol

/-!
# The deployed PoUS check refines the library's

`refines`: if the deployed `RunProtocol.check` accepts, then the library's `Constructions.PoUS.accepts` accepts the
run's values, with the library's primitives instantiated by the deployed ones (`scheme`), or the run's own data holds a
SHA-512 collision or an LMS forgery (`Break`). The values: the declared commitment and the salt of setup, `C*`'s blocks
in block order as the memory, and for each round of the session the attester ran its drawn index, the block it
received and its two clock readings. The deployed wire has no reply in its evidence, only the reply's digest under
the attester's signature, so the replies are the attester's own record (`Challengers`), as in `sound`.

Not proved, the converse. The deployed check also asks what the library has no message for: valid parameters and the
published Merkle root of `C*`'s leaves, a 24-byte salt, the digest table with that root, the session's block count,
block size, binding to the root and designated id, the LMS signature under a trusted key, the coin tree's openings,
and a session ended complete. Given those, `verdict_complete` gives the session's half; the setup's half is
`setup_complete`, under the open `AcceptsComplete`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd PousVerifier PousVerifier.Properties MemoryAttester MemoryAttester.Properties
open _root_.Constructions.PoUS (Scheme Probe accepts setupOk probeOk payload)

/-- A block's payload is a function of the block. -/
theorem blockDecodes_unique {q : P2.Params} {salt : ByteArray} {s j : Nat} {block m m' : ByteArray}
    (h : BlockDecodes q salt s j block m) (h' : BlockDecodes q salt s j block m') : m = m' := by
  obtain ⟨pre, k, t, a, hp, hk, -, -, -, rfl⟩ := h
  obtain ⟨pre', k', t', a', hp', hk', -, -, -, rfl⟩ := h'
  obtain rfl : pre = pre' := Except.ok.inj (hp.symm.trans hp')
  have e := Except.ok.inj (hk.symm.trans hk')
  simp only [Prod.mk.injEq] at e
  obtain ⟨rfl, rfl, -⟩ := e
  rfl

open Classical in
/-- P2's decoder of one block, at its address in block order. -/
noncomputable def decodeBlock (q : P2.Params) (salt : ByteArray) (i : Nat) (block : ByteArray) : Option ByteArray :=
  if h : ∃ m, BlockDecodes q salt (i / q.blocksPerSegment) (i % q.blocksPerSegment) block m then some h.choose else none

open Classical in
/-- **The deployed primitives as the library's scheme**, at a point: P2's block decoder, the row digest of a block,
and the payload commitment, which opens to the payload's words in block order. -/
noncomputable def scheme (pt : Run.Point) : Scheme ByteArray where
  blocks := pt.params.blocks
  probes := pt.k
  limit := pt.limitNs
  decode := decodeBlock pt.params
  digest := Merkle.rowDigest
  opens c ws := decide (∃ W, Commit.commit pt.params W = .ok c ∧ ∀ i (h : i < ws.length),
    ws[i] = W.extract (i * pt.params.payloadBytes) (i * pt.params.payloadBytes + pt.params.payloadBytes))
  width := 0

/-- The probes of a session the attester ran: each round's drawn index, the block received, the two readings. -/
def probes (run : Run) : List (Probe ByteArray) :=
  (List.finRange (answers run).length).map fun j =>
    ⟨run.coins.indices[j.val]!, (answers run)[j.val].block, ((answers run)[j.val].sendNs, (answers run)[j.val].receiptNs)⟩

theorem length_flatten_const {α : Type} (b : ℕ) : ∀ l : List (List α), (∀ x ∈ l, x.length = b) →
    l.flatten.length = l.length * b
  | [], _ => by simp
  | x :: l, h => by
    rw [List.flatten_cons, List.length_append, h x (by simp), length_flatten_const b l fun y hy => h y (by simp [hy]),
      List.length_cons, Nat.succ_mul, Nat.add_comm]

/-- **Setup refines**: a `C*` that decodes to the committed payload passes the library's setup check. -/
theorem setup_refines {pt : Run.Point} {c : SetupProtocol.Commitment} {C : Array (Array ByteArray)}
    (h : DecodesToCommitment pt.params c C) : setupOk (scheme pt) c.w c.salt (flat C).toList = true := by
  have hS := SecurityProofs.shaped_ofAt h
  obtain ⟨W, ⟨hCs, -, hseg⟩, hW⟩ := h
  have len : (flat C).toList.length = pt.params.blocks := by
    rw [flat, Array.toList_flatten, length_flatten_const pt.params.blocksPerSegment]
    · simp [hCs, P2.Params.blocks]
    · intro x hx
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
      obtain ⟨s, hs, rfl⟩ := Array.mem_iff_getElem.1 (Array.mem_toList_iff.1 ha)
      simpa using (hseg s hs).1
  let pb := pt.params.payloadBytes
  have each : ∀ i (hi : i < (flat C).toList.length),
      decodeBlock pt.params c.salt i (flat C).toList[i] = some (W.extract (i * pb) (i * pb + pb)) := by
    intro i hi
    rw [len, P2.Params.blocks] at hi
    have hb : 0 < pt.params.blocksPerSegment := Nat.pos_of_ne_zero fun z => by simp [z] at hi
    have hs : i / pt.params.blocksPerSegment < C.size := by
      rw [hCs]; exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hi)
    have hv := Nat.mod_lt i hb
    have hj : i % pt.params.blocksPerSegment < C[i / pt.params.blocksPerSegment].size := by rwa [(hseg _ hs).1]
    have at_ := SecurityProofs.flat_getElem?At hS (i / pt.params.blocksPerSegment) (i % pt.params.blocksPerSegment) hv
    rw [Nat.div_add_mod' i _] at at_
    have blk : (flat C).toList[i] = C[i / pt.params.blocksPerSegment][i % pt.params.blocksPerSegment] := by
      have := at_
      rw [Array.getElem?_eq_getElem hs, Option.bind_some, Array.getElem?_eq_getElem hj,
        ← Array.getElem?_toList, List.getElem?_eq_getElem (by rw [len, P2.Params.blocks]; exact hi)] at this
      exact Option.some.inj this
    have dec := (hseg _ hs).2 _ hj
    simp only [Nat.div_add_mod' i _] at dec
    have ex : ∃ m, BlockDecodes pt.params c.salt (i / pt.params.blocksPerSegment) (i % pt.params.blocksPerSegment)
        (flat C).toList[i] m := ⟨_, blk ▸ dec⟩
    rw [decodeBlock, dite_eq_left_of_eq_true (eq_true ex)]
    exact congrArg some (blockDecodes_unique ex.choose_spec (blk ▸ dec))
  have pay : payload (scheme pt) c.salt (flat C).toList =
      some ((flat C).toList.mapIdx fun i _ => W.extract (i * pb) (i * pb + pb)) := by
    rw [payload, mapM_eq_some_iff]
    refine ⟨by simp, fun i hi => ?_⟩
    simp only [List.length_mapIdx] at hi
    simpa [scheme] using each i hi
  rw [setupOk, pay, Option.any_some, Bool.and_eq_true, beq_iff_eq]
  refine ⟨len, ?_⟩
  simp only [scheme, decide_eq_true_eq]
  exact ⟨W, hW, fun i hi => by simp [pb]⟩

/-- **The deployed check refines the library's.** If `RunProtocol.check` accepts, then on every model of the memory
attesters the attester ran the accepted session and the library's check accepts its values under the deployed
primitives, or the run's own data holds a SHA-512 collision or an LMS forgery. No assumption. -/
theorem refines {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) (dev : Challengers) :
    (∃ run ∈ dev.sessions e.session.signed.publicKey, run.commitment = e.session.commitment ∧
        accepts (scheme p.point) e.setup.commitment.w e.setup.commitment.salt (flat e.setup.store).toList
          (probes run) = true) ∨
      Break p.point p.trusted.toList pub e.digests e.session dev e.setup.store := by
  obtain ⟨-, ⟨hdec, -, haud, -, -⟩, hans⟩ := sound h dev
  refine hans.imp (fun ⟨run, hrun, hcom, hk, hon⟩ => ⟨run, hrun, hcom, ?_⟩) id
  obtain ⟨-, -, -, hpk, hlim, -, -⟩ := haud
  rw [← hcom] at hpk hlim
  simp only [accepts, setup_refines hdec, Bool.true_and, Bool.and_eq_true, beq_iff_eq, List.all_eq_true]
  have hpk' : run.coins.k = p.point.k := hpk
  refine ⟨by simpa [probes, scheme, hk] using hpk', fun q hq => ?_⟩
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hq
  obtain ⟨hb, hs, hr⟩ := hon j j.isLt
  have lim : run.limitNs ≤ p.point.limitNs := hlim
  simp only [probeOk, scheme, List.getElem?_map, Array.getElem?_toList, hb, Option.map_some, Bool.and_eq_true,
    beq_iff_eq, decide_eq_true_eq, true_and]
  exact ⟨hs, decide_eq_true (Nat.le_trans hr (Nat.add_le_add_left lim _))⟩

end Verity.Constructions.Pous
