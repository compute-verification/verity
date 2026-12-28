import Proofs.Constructions.Pous.Graph
import Proofs.Constructions.Pous.Sound

/-!
# PoUS: what an accepted run of the graph says of its messages

Three objects stay apart. The **encoded memory** is `C*`, which the evidence opens and the declared root fixes. What the
prover **keeps** before an address is sent, and what it can **compute or receive** by the deadline, appear in no statement
here: an accept is about the replies alone.

* `accepted_answers`: in an accepted run of the graph every reply is the encoded memory's block at its address, on time
  by the attester's clock, or the run's own data holds a SHA-512 collision or an LMS forgery (`sound`, read on the graph's
  messages through `answered_or_break`). It takes one premise on the auditor's device: the only session it signs under
  the audit's id is this run (`Transcript.OnlySession`).
* `one_memory`: two accepted runs on one declaration open one encoded memory, or the two memories hold a collision
  (`one_root`). The memory is a function of the declaration, so of nothing the attester sends.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Rounds Rounds.Execution
open _root_.Pous.EndToEnd PousVerifier PousVerifier.Properties MemoryAttester MemoryAttester.Properties
open PousVerifier.Properties.SecurityProofs (hash_size append_cancel mth_binds leaves_entry root_mth)
open _root_.Pous.EndToEnd.SecurityProofs (shaped_ofAt leaves_sizeAt leaves_getElem?At flat_getElem?At getElem!_of_some)

/-! ## The attester's session is the run's probes -/

/-- What the attester's device observes in a probe: its two clock readings and the reply's bytes. Nothing, if there was
no reply. -/
def Probe.observed (q : Probe (ℕ × ℕ)) (B : Boundary) : Option Observed :=
  q.reply.bind fun r => (B.block r).bind fun b => q.clock.map fun c => ⟨c.1, c.2, b⟩

/-- **The device's session `s` is this run**: it committed the header, has one coin a probe, sent the coins' indices as
the addresses, and observed the replies the graph delivered to it. -/
structure Transcript.RecordedAs {k : ℕ} (t : Transcript k) (B : Boundary) (s : MemoryAttester.Properties.Run) : Prop where
  header : B.header t.header = some s.commitment
  rounds : s.coins.k = k
  indices : ∀ (j : Fin k) m, (t.probes j).address = some m → B.address m = some s.coins.indices[j.val]!
  observed : s.observed = (List.ofFn fun j => (t.probes j).observed B).filterMap id

/-- **The auditor's device, as this run needs it**: the only session it signs under a trusted key and the audit's id is
this run. The served device refuses an id it has used. -/
def Transcript.OnlySession {k : ℕ} (t : Transcript k) (B : Boundary) (D : Declaration) (dev : Challengers) : Prop :=
  ∀ key ∈ D.params.trusted.toList, ∀ s ∈ dev.sessions key, s.commitment.session = D.params.sessionId → t.RecordedAs B s

/-- The probe's reply is the encoded memory's block at its address, and came within `limit` of the address on the
attester's clock. -/
def Probe.Answered (q : Probe (ℕ × ℕ)) (B : Boundary) (limit : ℕ) (C : Array (Array ByteArray)) : Prop :=
  ∃ m i r b c, q.address = some m ∧ B.address m = some i ∧ q.reply = some r ∧ B.block r = some b ∧
    (flat C)[i]? = some b ∧ q.clock = some c ∧ c.1 ≤ c.2 ∧ c.2 ≤ c.1 + limit

theorem filterMap_full {α : Type} : ∀ {l : List (Option α)}, (l.filterMap id).length = l.length →
    l = (l.filterMap id).map some
  | [], _ => rfl
  | none :: l, h => by
    have := List.length_filterMap_le id l
    rw [List.filterMap_cons_none (by rfl), List.length_cons] at h
    omega
  | some x :: l, h => by
    simp only [List.filterMap_cons, id, List.length_cons, Nat.add_right_cancel_iff] at h ⊢
    exact congrArg (some x :: ·) (filterMap_full h)

/-- If the first `k` kept entries of `k` optional ones number `k`, every entry is there and none moved. -/
theorem kept_full {α : Type} {k : ℕ} {o : Fin k → Option α} {f : α → Bool}
    (h : ((((List.ofFn o).filterMap id).filter f).take k).length = k) (j : Fin k) :
    ∃ x, o j = some x ∧ ((((List.ofFn o).filterMap id).filter f).take k)[j.val]? = some x := by
  have h1 := List.length_filterMap_le id (List.ofFn o)
  have h2 := List.length_filter_le f ((List.ofFn o).filterMap id)
  rw [List.length_ofFn] at h1
  rw [List.length_take] at h
  have e1 : ((List.ofFn o).filterMap id).filter f = (List.ofFn o).filterMap id :=
    List.filter_eq_self.2 (List.length_filter_eq_length_iff.1 (by omega))
  have e2 := filterMap_full (l := List.ofFn o) (by rw [List.length_ofFn]; omega)
  rw [e1, List.take_of_length_le (by omega)]
  have hj : (List.ofFn o)[j.val]? = some (o j) := by simp
  rw [e2, List.getElem?_map] at hj
  obtain ⟨x, hx, hox⟩ := Option.map_eq_some_iff.1 hj
  exact ⟨x, hox.symm, hx⟩

theorem answered_of_onTime {k : ℕ} {t : Transcript k} {B : Boundary} {s : MemoryAttester.Properties.Run} {limit : ℕ}
    {C : Array (Array ByteArray)} (hrec : t.RecordedAs B s) (reached : ∀ j, (t.probes j).reply.isSome → (t.probes j).address.isSome)
    (h : AnsweredOnTime s C) (hl : s.limitNs ≤ limit) (j : Fin k) : (t.probes j).Answered B limit C := by
  obtain ⟨hlen, hall⟩ := h
  have hans : answers s = (((List.ofFn fun j => (t.probes j).observed B).filterMap id).filter
      fun o => o.block.size == s.blockBytes).take k := by unfold answers; rw [hrec.observed, hrec.rounds]
  rw [hrec.rounds] at hlen
  obtain ⟨o, ho, hget⟩ := kept_full (hans ▸ hlen) j
  rw [← hans] at hget
  obtain ⟨hj, hget⟩ := List.getElem?_eq_some_iff.1 hget
  obtain ⟨hC, h1, h2⟩ := hall j.val hj
  rw [hget] at hC h1 h2
  obtain ⟨r, hr, ho⟩ := Option.bind_eq_some_iff.1 ho
  obtain ⟨b, hb, ho⟩ := Option.bind_eq_some_iff.1 ho
  obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.1 ho
  obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 (reached j (by rw [hr]; rfl))
  exact ⟨m, _, r, b, c, hm, hrec.indices j m hm, hr, hb, hC, hc, h1, by simp only at h2; omega⟩

/-- **An accepted run's replies are the encoded memory at the addresses, on time, or its data holds a break.** For any
prover: `t` is an accepted run's messages (`pous_accepted`), `dev` the auditor's devices, whose one session under the
audit's id is this run. No probability and no assumption on SHA-512 or LMS: `Break` is an explicit collision, or a
signature under a trusted key that the device never made. -/
theorem answered_or_break {k : ℕ} {t : Transcript k} {B : Boundary} {D : Declaration} {e : RunProtocol.Evidence}
    (ok : t.Checked B D e) (reached : ∀ j, (t.probes j).reply.isSome → (t.probes j).address.isSome) {dev : Challengers}
    (only : t.OnlySession B D dev) :
    Setup D.params.point D.params.trusted.toList e.setup.commitment e.setup.store D.setup e.session D.params.sessionId ∧
      ((k = D.params.point.k ∧ ∀ j, (t.probes j).Answered B D.params.point.limitNs e.setup.store) ∨
        Break D.params.point D.params.trusted.toList D.setup e.digests e.session dev e.setup.store) := by
  obtain ⟨-, hs, ha⟩ := sound ok.accept dev
  refine ⟨hs, ha.imp_left ?_⟩
  rintro ⟨s, hmem, hc, hans⟩
  obtain ⟨-, -, ⟨-, -, -, hk, hlim, -, -⟩, hsid, htr⟩ := hs
  have hrec := only _ htr s hmem (by rw [hc]; exact hsid)
  have ek : s.coins.k = e.session.commitment.k := congrArg ChallengePhaseCommitment.k hc
  have el : s.limitNs = e.session.commitment.limitNs := congrArg ChallengePhaseCommitment.limitNs hc
  exact ⟨hrec.rounds.symm.trans (ek.trans hk), answered_of_onTime hrec reached hans (el ▸ hlim)⟩

/-- An answered probe passes the attester's own test, so Core's conjunction over the probes is true of the run. -/
theorem Probe.Answered.timely {q : Probe (ℕ × ℕ)} {B : Boundary} {D : Declaration} {C : Array (Array ByteArray)}
    {d : Message} (h : q.Answered B D.params.point.limitNs C) (hd : B.declaration d = some D)
    (hC : ShapedAt D.params.point.params C) :
    ∃ m r c, q.address = some m ∧ q.reply = some r ∧ q.clock = some c ∧ B.timely c [d, m, r] = true := by
  obtain ⟨m, i, r, b, c, hm, -, hr, hb, hi, hc, h1, h2⟩ := h
  refine ⟨m, r, c, hm, hr, hc, ?_⟩
  have hmem := Array.mem_of_getElem? hi
  obtain ⟨seg, hseg, hbs⟩ := Array.mem_flatten.1 hmem
  obtain ⟨s, hs, rfl⟩ := Array.mem_iff_getElem.1 hseg
  obtain ⟨v, hv, rfl⟩ := Array.mem_iff_getElem.1 hbs
  simp [Boundary.timely, hd, hb, (hC.2 s hs).2 v hv, h1, h2]

/-! ## The encoded memory is fixed before the first address -/

/-- What setup hashes of an encoded memory: its tree's inner nodes, its leaves and its blocks. -/
def memoryStrings (q : P2.Params) (salt : ByteArray) (C : Array (Array ByteArray)) : List ByteArray :=
  nodeInputs (leaves salt C) 0 (leaves salt C).size ++
    ((List.range q.blocks).map fun i =>
      leafInput salt (i / q.blocksPerSegment) (i % q.blocksPerSegment) (Merkle.rowDigest (flat C)[i]!)) ++
    (flat C).toList.map blockInput

/-- Two distinct strings, one hashed for each memory, with one SHA-512 digest. -/
def MemoryCollision (q : P2.Params) (salt : ByteArray) (C C' : Array (Array ByteArray)) : Prop :=
  ∃ x ∈ memoryStrings q salt C, ∃ y ∈ memoryStrings q salt C', x ≠ y ∧ Flock.Sha512.hash x = Flock.Sha512.hash y

/-- **One root opens to one encoded memory**, or the two hold a collision: two memories of one shape whose leaves under
one salt have one root agree at every block. -/
theorem one_root {q : P2.Params} {salt root : ByteArray} {C C' : Array (Array ByteArray)} (hS : ShapedAt q C)
    (hS' : ShapedAt q C') (h : Merkle.root (leaves salt C) = some root) (h' : Merkle.root (leaves salt C') = some root) :
    (∀ i < q.blocks, (flat C)[i]? = (flat C')[i]?) ∨ MemoryCollision q salt C C' := by
  by_cases hcol : MemoryCollision q salt C C'
  · exact .inr hcol
  left
  intro i hi
  have e1 := root_mth h
  have e2 := root_mth h'
  rw [leaves_sizeAt hS] at e1
  rw [leaves_sizeAt hS'] at e2
  rcases mth_binds _ _ (leaves_entry salt C) (leaves_entry salt C') q.blocks 0 (by rw [leaves_sizeAt hS]; omega)
      (by rw [leaves_sizeAt hS']; omega) (e1.trans e2.symm) with hl | ⟨x, hx, y, hy, hxy⟩
  swap
  · refine absurd ⟨x, ?_, y, ?_, hxy⟩ hcol
    · rw [← leaves_sizeAt hS] at hx; exact List.mem_append_left _ (List.mem_append_left _ hx)
    · rw [← leaves_sizeAt hS'] at hy; exact List.mem_append_left _ (List.mem_append_left _ hy)
  have hbps : 0 < q.blocksPerSegment := Nat.pos_of_ne_zero fun h0 => by simp [P2.Params.blocks, h0] at hi
  have hsplit : i = i / q.blocksPerSegment * q.blocksPerSegment + i % q.blocksPerSegment := (Nat.div_add_mod' i _).symm
  have hv : i % q.blocksPerSegment < q.blocksPerSegment := Nat.mod_lt _ hbps
  have hsl : i / q.blocksPerSegment < q.segments := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
  generalize hs0 : i / q.blocksPerSegment = s at hsplit hsl
  generalize hv0 : i % q.blocksPerSegment = v at hsplit hv
  have pick : ∀ {D : Array (Array ByteArray)}, ShapedAt q D →
      ∃ b, (flat D)[i]? = some b ∧ b.size = q.blockBytes ∧ (leaves salt D)[i]! = Merkle.packageLeaf salt s v b := by
    intro D hD
    have hs : s < D.size := hD.1 ▸ hsl
    have hvD : v < D[s].size := (hD.2 _ hs).1 ▸ hv
    refine ⟨D[s][v], ?_, (hD.2 _ hs).2 _ hvD, ?_⟩
    · rw [hsplit, flat_getElem?At hD _ _ hv, Array.getElem?_eq_getElem hs]
      simp [Array.getElem?_eq_getElem hvD]
    · apply getElem!_of_some
      rw [hsplit, leaves_getElem?At hD salt _ _ hv, Array.getElem?_eq_getElem hs]
      simp [Array.getElem?_eq_getElem hvD]
  obtain ⟨b, hb, hbs, hlb⟩ := pick hS
  obtain ⟨b', hb', hbs', hlb'⟩ := pick hS'
  have hleaf := hl i (Nat.zero_le _) (by omega)
  rw [hlb, hlb'] at hleaf
  have mem1 : ∀ {D : Array (Array ByteArray)} {c : ByteArray}, (flat D)[i]? = some c →
      leafInput salt s v (Merkle.rowDigest c) ∈ memoryStrings q salt D ∧
        blockInput c ∈ memoryStrings q salt D := by
    intro D c hc
    refine ⟨List.mem_append_left _ (List.mem_append_right _ (List.mem_map.2 ⟨i, List.mem_range.2 hi, ?_⟩)),
      List.mem_append_right _ (List.mem_map.2 ⟨c, Array.mem_toList_iff.2 (Array.mem_of_getElem? hc), rfl⟩)⟩
    rw [getElem!_of_some hc, hs0, hv0]
  obtain ⟨m1, k1⟩ := mem1 hb
  obtain ⟨m2, k2⟩ := mem1 hb'
  have hrow : Merkle.rowDigest b = Merkle.rowDigest b' := by
    by_cases e : leafInput salt s v (Merkle.rowDigest b) = leafInput salt s v (Merkle.rowDigest b')
    · exact (append_cancel e rfl).2
    · exact absurd ⟨_, m1, _, m2, e, hleaf⟩ hcol
  have hblk : b = b' := by
    by_cases e : blockInput b = blockInput b'
    · exact (append_cancel e (by rw [hbs, hbs'])).2
    · exact absurd ⟨_, k1, _, k2, e, hrow⟩ hcol
  rw [hb, hb', hblk]

/-- **Two accepted runs on one declaration open one encoded memory**, or the two memories hold a collision: the
memory is a function of the declaration, so of nothing the attester sends. -/
theorem one_memory {k k' : ℕ} {t : Transcript k} {t' : Transcript k'} {B : Boundary} {D : Declaration}
    {e e' : RunProtocol.Evidence} (ok : t.Checked B D e) (ok' : t'.Checked B D e') :
    (∀ i < D.params.point.params.blocks, (flat e.setup.store)[i]? = (flat e'.setup.store)[i]?) ∨
      MemoryCollision D.params.point.params D.setup.salt e.setup.store e'.setup.store := by
  obtain ⟨-, ⟨hD, hP, -⟩, -⟩ := sound ok.accept ⟨fun _ => []⟩
  obtain ⟨-, ⟨hD', hP', -⟩, -⟩ := sound ok'.accept ⟨fun _ => []⟩
  have r : Merkle.root (leaves D.setup.salt e.setup.store) = some D.setup.root := by rw [hP.2.2.1]; exact hP.1
  have r' : Merkle.root (leaves D.setup.salt e'.setup.store) = some D.setup.root := by rw [hP'.2.2.1]; exact hP'.1
  exact one_root (shaped_ofAt hD) (shaped_ofAt hD') r r'

/-- **What an accepted run of the graph establishes**, against any prover, given the auditor's device signs no other
session under the audit's id: the setup the declaration names, and the run's replies the encoded memory at the
addresses, on time, or an explicit break of SHA-512 or LMS in the run's own data. -/
theorem accepted_answers {I : Inputs} {X : Type} {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X}
    {header record : I w Message} {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)}
    {read : X → Message → Option Message} {relay : X → Message → Message → Option Message} {a : Answers I}
    (hp : p = a.prover) (hw : w ≠ a.prover) (hv : v ≠ a.prover) {d : Message} {h : Log} {out : Unit → Option Message}
    (ran : Played a (graph B k p w v witness header record address clock read relay) (fun _ => some d) h out)
    (yes : out () = some [true]) (dev : Challengers) :
    ∃ (t : Transcript k) (n : Fin k → Fin 3 → ℕ) (i : Fin 6 → ℕ) (D : Declaration) (e : RunProtocol.Evidence),
      t.declaration = d ∧ h = t.log p w v n i (some [true]) ∧ t.Checked B D e ∧
      (∀ j, (t.probes j).From a (address j) (clock j) B.timely d (n j)) ∧
      (t.OnlySession B D dev →
        Setup D.params.point D.params.trusted.toList e.setup.commitment e.setup.store D.setup e.session
            D.params.sessionId ∧
          ((k = D.params.point.k ∧ ∀ j, (t.probes j).Answered B D.params.point.limitNs e.setup.store) ∨
            Break D.params.point D.params.trusted.toList D.setup e.digests e.session dev e.setup.store)) := by
  obtain ⟨t, n, i, rfl, rfl, -, hq, -, -, -, D, e, ok⟩ := pous_accepted hp hw hv ran yes
  exact ⟨t, n, i, D, e, rfl, rfl, ok, hq, answered_or_break ok fun j hr => (hq j).reply _ (Option.get_mem hr) |>.1⟩

end Verity.Constructions.Pous
