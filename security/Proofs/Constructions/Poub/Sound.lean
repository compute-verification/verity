import Proofs.Constructions.Poub.Verifier
import Proofs.Constructions.Poub.Close
import Proofs.Flock.Claims.Sampling.Select.Below
import Proofs.Poub.RemoteHeld.RawSample
import Proofs.Poub.RemoteHeld.SketchP2
import Proofs.Properties.Poub.Remote.Bisect
import Proofs.Properties.Poub.Remote.Pooled
import Proofs.Flock.Bridge.Spec.Hm96
import Proofs.Flock.Bridge.Spec.Row
import Proofs.Flock.Soundness.Discharge.Exec.SamplingDesignSample
import Properties.Verity.Sha512

/-!
# PoUB (P2): soundness

`store_receipt` (one execution): an opened receipt is the store's unit's, or the log holds a `StoreBreak`. `sampling`,
`credited_bound` (probabilities, off a `CloseBreak`): on `Stored`, `LiveRun`, `Decoded` and a `Faithful` attester. `sketch`:
the credited units were present, on the idealized and device premises it names. `error` is the sum of the two.
-/

set_option autoImplicit false
set_option exponentiation.threshold 600

namespace Verity.Constructions.Poub

open _root_.Poub Properties.Poub ResourceAccounting.Remote.Sample ResourceAccounting.Remote.Sample.Assumptions
  ResourceAccounting.SecurityProofs.Remote.RawSample Flock.Bridge.Spec Properties.Certifier.Bytes
open scoped ENNReal

/-! ## (a) Unconditional -/

/-- A path is accepted only at an index of the tree. -/
theorem lt_blocks {reg : P2.Registration} {j : Nat} {b : ByteArray} {path : Array ByteArray}
    (h : reg.checkPath j b path = true) : j < reg.blocks := by
  unfold P2.Registration.checkPath PousVerifier.Merkle.verifyPath at h
  simp only [Bool.and_eq_true, Id.run] at h
  refine Nat.lt_of_not_le fun hn => ?_
  have := h.2
  simp [hn] at this

/-- **An opened receipt is the store's unit's**, off a break of the store's root in the log's data. -/
theorem store_receipt {reg : P2.Registration} {blocks : Nat → ByteArray} {e : P2Protocol.Evidence} {t : Nat}
    {os : Array P2.Opening} {seed : ByteArray} {pass : PassRecord} {i q : Nat} (hs : Stored reg blocks)
    (hp : Presented e t os) {o : P2.Opening} (ho : o ∈ os) (h : Opens reg seed pass i q o)
    (hb : ¬ StoreBreak reg blocks e) :
    leafReceipt o.leaf q pass.plan.length =
      some (receiptOf reg seed (pass.plan.block q) (storeUnit blocks (pass.plan.block q))) := by
  have he : ∀ b < P2.UNIT_BLOCKS, o.blocks[b]! = blocks (P2.UNIT_BLOCKS * pass.plan.block q + b) := fun b hlt => by
    obtain ⟨path, hpath⟩ := hs _ (lt_blocks (h.stored b hlt))
    exact Classical.byContradiction fun hne => hb (.of_ne hp ho hlt (h.stored b hlt) hne hpath)
  have : o.blocks = (Array.range P2.UNIT_BLOCKS).map fun b => blocks (P2.UNIT_BLOCKS * pass.plan.block q + b) := by
    refine Array.ext (by simpa using h.blocks) fun b h1 h2 => ?_
    rw [← getElem!_pos o.blocks b h1, he b (h.blocks ▸ h1)]
    simp
  rw [h.receipt, unitOf, this, storeUnit]

/-! ## The receipt leaf as the spec's row leaf -/

theorem sha512_hashOf : HashOf Verity.sha512 := fun x => by
  have hx : (⟨(bs x).toArray⟩ : ByteArray) = x := by cases x; simp only [bs, Array.toArray_toList]
  unfold Verity.sha512 dig
  rw [hx]

/-- The bits of a leaf's bytes, least significant first. -/
def rowOf (b : ByteArray) : Hash.Row := b.data.toList.flatMap fun x => (List.range 8).map x.toNat.testBit

/-- What the verifier holds of a pass's receipt tree, as `Hash.RowLeaf` states it. -/
def rowVerifier (seed : ByteArray) (plan : Plan) : Hash.RowLeaf.Verifier :=
  ⟨⟨dig (treeDomain seed plan).id, (treeDomain seed plan).count, id⟩, bs Flock.Hm96.Default512.key, .v2⟩

/-- A receipt leaf's opening, as `Hash.RowLeaf` states it. -/
def rowOpening (o : P2.Opening) : Hash.RowLeaf.Opening :=
  ⟨rowOf o.leaf, bs o.leafSalt, o.receiptPath.toList.map dig⟩

theorem rowOf_length (b : ByteArray) : (rowOf b).length = 8 * b.size := by
  unfold rowOf
  rw [← ByteArray.size_data, ← Array.length_toList, List.length_flatMap]
  simp only [List.length_map, List.length_range]
  induction b.data.toList with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; omega

theorem packBits_flatMap : ∀ l : List UInt8,
    Hash.RowSeg.packBits (l.flatMap fun x => (List.range 8).map x.toNat.testBit) = l := by
  intro l
  apply List.ext_getElem
  · simp [Hash.RowSeg.packBits, List.length_flatMap, Nat.mul_comm]; omega
  · intro j h1 h2
    have hd : ∀ (l : List UInt8) (j : ℕ) (h : j < l.length),
        ((l.flatMap fun x => (List.range 8).map x.toNat.testBit).drop (8 * j)).take 8 =
          (List.range 8).map l[j].toNat.testBit := by
      intro l
      induction l with
      | nil => intro j h; simp at h
      | cons a l ih =>
        intro j h
        rw [List.flatMap_cons]
        cases j with
        | zero => simp
        | succ j =>
          rw [Nat.mul_succ, Nat.add_comm, ← List.drop_drop, List.drop_left' (by simp)]
          simpa using ih j (by simpa using h)
    simp only [Hash.RowSeg.packBits, List.getElem_map, List.getElem_range]
    rw [hd l j h2]
    generalize l[j] = x
    revert x
    decide +kernel

theorem row_digest (b : ByteArray) : dig (Codec.rowDigest b) = Hash.RowV2.digest Verity.sha512 (rowOf b) := by
  rw [Hash.RowV2.digest, Hash.RowV2.msg, rowOf_length, rowOf, packBits_flatMap, ← rowPrefixV2_eq]
  have h : Codec.rowDigest b = Flock.Sha512.hash (Flock.HmRow.rowPrefixV2 (8 * b.size) ++ b) := by
    unfold Codec.rowDigest Flock.HmRow.rowPrefixV2 pad128 Flock.Hm96.pad
    have hbe : be 8 (8 * b.size) =
        ByteArray.mk ((Array.range 8).map fun i => (8 * b.size / 256 ^ (7 - i) % 256).toUInt8) := by
      unfold be
      congr 2
      funext i
      rw [toUInt8_mod, Nat.shiftRight_eq_div_pow, Nat.pow_mul]
    have hsz : (tag0 "verity/sha512-row/v2" ++ be 8 (8 * b.size)).size = 29 := by
      have h8 : ∀ x, (be 8 x).size = 8 := fun x => by unfold be; simp [← ByteArray.size_data]
      rw [ByteArray.size_append, h8, tag0, ByteArray.size_push, FlockLevel3.RowV2.tag_size]
    have key : ∀ T b : ByteArray, T.size = 29 → Flock.Sha512.hash (T ++ zeros ((128 - T.size % 128) % 128) ++ b) =
        Flock.Sha512.hash (T ++ ByteArray.mk (Array.replicate (128 - min 128 T.size) 0) ++ b) := by
      intro T b hT; rw [hT]; rfl
    rw [← hbe]
    exact key _ b hsz
  rw [h, ← sha512_hashOf, bs_append]
  rfl

theorem xor_bytes {x m : ByteArray} (hx : x.size = 64) (hm : m.size = 64) :
    bs ⟨(Array.range 64).map fun i => x.get! i ^^^ m.get! i⟩ =
      List.ofFn fun i : Fin 64 => dig x i ^^^ (bs m).getD i 0 := by
  apply List.ext_getElem
  · simp [bs]
  intro i h1 h2
  have get : ∀ (a : ByteArray), a.size = 64 → a.get! i = a.data.getD i 0 := fun a ha => by
    rw [FlockSoundness.Discharge.Hm.get!_eq_getD]; simp [Array.getD_eq_getD_getElem?, List.getD_eq_getElem?_getD]
  simp only [bs, Array.toList_map, Array.toList_range, List.getElem_map, List.getElem_range, List.getElem_ofFn]
  rw [get _ hx, get _ hm]
  simp only [dig, Array.getD_eq_getD_getElem?, List.getD_eq_getElem?_getD, Array.getElem?_toList]

/-- The code's hm96 leaf, by its table, is the spec's. -/
theorem hm96_leaf (x salt : ByteArray) (hx : x.size = 64) :
    dig (Flock.Hm96.Default512.leaf x salt) =
      Hash.Hm96.leaf Verity.sha512 (bs Flock.Hm96.Default512.key) (dig x) (bs salt) := by
  have hb := bs_mask (bs salt)
  have hs : (⟨(bs salt).toArray⟩ : ByteArray) = salt := by cases salt; simp only [bs, Array.toArray_toList]
  rw [hs] at hb
  have hc : Flock.Hm96.Default512.commitString x salt =
      ⟨(Array.range 64).map fun i => x.get! i ^^^ (Flock.Hm96.Default512.mask salt).get! i⟩ ++
        Flock.Sha512.hash (Flock.Hm96.Default512.saltPrefix ++ salt) := by
    unfold Flock.Hm96.Default512.commitString; rfl
  have hy : bs (Flock.Sha512.hash (Flock.Hm96.Default512.saltPrefix ++ salt)) =
      (Verity.sha512 (Hash.Hm96.saltPrefix ++ bs salt)).bytes := by
    rw [← dig_bytes (Flock.Sha512.hash_size _), ← sha512_hashOf, bs_append, saltPrefix_eq]
  have hz : bs (Flock.Hm96.Default512.commitString x salt) =
      Hash.Hm96.commitString Verity.sha512 (bs Flock.Hm96.Default512.key) (dig x) (bs salt) := by
    rw [hc, bs_append, hy, xor_bytes hx (FlockSoundness.Refine.mask_size salt), hb, Hash.Hm96.commitString]
  rw [Flock.Hm96.Default512.leaf, Flock.Hm96.Default512.treeLeaf, ← sha512_hashOf, bs_append,
    leafPrefix_eq sha512_hashOf, hz, Hash.Hm96.leaf]

theorem domain_size (binding : ByteArray) (owner : Int) (start count : Nat) :
    (Flock.FV3.Sha512.Domain.make binding owner start count).id.size = 64 :=
  Flock.Sha512.hash_size _

theorem leaf_size (d : Flock.FV3.Sha512.Domain) (r i : Nat) (s : String) (v : ByteArray) : (d.leaf r i s v).size = 64 :=
  Flock.Sha512.hash_size _

/-- The code's opening check over a domain starting at 0 is `Hash.Tree`'s. -/
theorem tree_accepts {d : Flock.FV3.Sha512.Domain} (hid : d.id.size = 64) (hst : d.start = 0) {root v : ByteArray}
    {r : Nat} {schema : String} {path : Array ByteArray}
    (h : d.verifyOpening root d.count r v schema path = true) :
    Hash.Tree.accepts Verity.sha512 ⟨dig d.id, d.count, id⟩ (dig root) r
      (Verity.sha512 (Hash.Tree.leafMsg ⟨dig d.id, d.count, id⟩ r schema (bs v))) (path.toList.map dig) := by
  unfold Flock.FV3.Domain.verifyOpening at h
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨-, hlt⟩, hlen⟩, hall⟩, hc⟩ := h
  have hsib : ∀ s ∈ path.toList, s.size = 64 := fun s hs =>
    beq_iff_eq.1 ((Array.all_eq_true_iff_forall_mem.1 hall) s (by simpa using hs))
  refine ⟨by show r < d.count; omega, by rw [List.length_map, Array.length_toList, hlen]; rfl, ?_⟩
  have h2 := climbL_spec sha512_hashOf hid ⟨dig d.id, d.count, id⟩ rfl path.toList (d.leaf r r schema v) r 0
    (leaf_size _ _ _ _ _) hsib
  have h3 : dig (d.leaf r r schema v) = Verity.sha512 (Hash.Tree.leafMsg ⟨dig d.id, d.count, id⟩ r schema (bs v)) := by
    rw [← leafInAs_bs hid _ rfl (fun _ => rfl), sha512_hashOf]; rfl
  rw [← h3, ← h2, Flock.FV3.Sha512.climbL_eq]
  refine congrArg dig (Eq.trans ?_ hc)
  unfold Flock.FV3.Domain.climb
  rw [hst, Nat.sub_zero]

/-- **The code's receipt-leaf check is `Hash.RowLeaf`'s**, at SHA-512. -/
theorem leaf_accepts {seed : ByteArray} {plan : Plan} {root : ByteArray} {q : Nat} {o : P2.Opening}
    (hl : o.leaf.size < 2 ^ 61) (hs : o.leafSalt.size = SALT_BYTES)
    (h : verifyLeaf seed plan root q o.leaf o.leafSalt o.receiptPath = true) :
    Hash.RowLeaf.accepts Verity.sha512 Verity.sha512 (rowVerifier seed plan) (dig root) (q / PER_LEAF)
      (rowOpening o) := by
  have ha := tree_accepts (domain_size _ _ _ _) rfl h
  rw [_root_.Poub.hidden, hiddenDigest] at ha
  have hr : (Codec.rowDigest o.leaf).size = 64 := Flock.Sha512.hash_size _
  rw [← dig_bytes (Flock.Hm96.Default512.leaf_size _ _), hm96_leaf _ _ hr, row_digest] at ha
  refine ⟨?_, ?_, ha⟩
  · show (rowOf o.leaf).length < 2 ^ 64
    rw [rowOf_length]; omega
  · show (bs o.leafSalt).length = _
    rw [bs_length, hs]; rfl

/-! ## What a request leaves of the windows -/

section

open Session (Win)

variable {α : Type} (g : Win → α)

/-- What `g` reads of the windows stays where the window changed keeps it. -/
theorem read_modify (ws : Array Win) (u v : Nat) (f : Win → Win) (hf : ∀ w, g (f w) = g w) :
    g (ws.modify u f)[v]! = g ws[v]! := by
  rw [get!_modify]
  split
  · exact hf _
  · rfl

/-- What `g` reads of the windows stays where the window added reads as no window does. -/
theorem read_push (ws : Array Win) (w : Win) (hw : g w = g default) (v : Nat) : g (ws.push w)[v]! = g ws[v]! := by
  rcases Nat.lt_trichotomy v ws.size with h | rfl | h
  · rw [getElem!_pos (ws.push w) v (by simp; omega), getElem!_pos ws v h, Array.getElem_push_lt h]
  · rw [getElem!_neg ws ws.size (by omega), getElem!_pos (ws.push w) ws.size (by simp), Array.getElem_push_eq, hw]
  · rw [getElem!_neg ws v (by omega), getElem!_neg (ws.push w) v (by simp; omega)]

/-- A refusal changes a window's verdict alone. -/
theorem read_fail (hg : ∀ w v, g { w with verdict := v } = g w) (s : Session.State) (t : Nat) (f : Failure)
    (a : Option (Nat × Nat)) (u : Nat) : g (s.fail t f a).2.windows[u]! = g s.windows[u]! := by
  unfold Session.State.fail
  dsimp only
  split
  · exact read_modify g _ _ _ _ fun _ => hg _ _
  · rfl

end

/-! ## (b) The sampling bound for the run -/

/-- The pass and position of receipt `u` of a window whose passes have lengths `ls`, as `receiptSample` places it. -/
def place (ls : Array Nat) (u : Nat) : Nat × Nat :=
  let ends := (ls.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1
  let i := bisectRight ends u
  (i, u - (if i = 0 then 0 else ends[i - 1]!))

/-- The check accepts the case, and the log holds no break of the store's root. -/
def Accepted (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (e : P2Protocol.Evidence) : Prop :=
  (∃ out prof, verify p c e = .accept out prof) ∧ ¬ StoreBreak c.held.reg blocks e

/-- The log presents `o` for window `t` of `s`, and receipt `u` of that window opens as `o`. -/
def Shown (reg : P2.Registration) (e : P2Protocol.Evidence) (s : Session.State) (t u : Nat) (o : P2.Opening) : Prop :=
  (∃ os, Presented e t os ∧ o ∈ os) ∧ Opens reg ((s.record t).seedOf (place (lengths s t) u).1)
    (s.record t).passes[(place (lengths s t) u).1]! (place (lengths s t) u).1 (place (lengths s t) u).2 o

/-- A prover's strategy: the signed log it leaves at each value of the coins. Not Core's `Strategy`, which answers messages:
this is what any play leaves, so the sampling bound needs no message order beyond `LiveRun`. -/
abbrev Strategy (κ : Nat) (X : Type) := SampleCoins 6 κ X → P2Protocol.Evidence

variable {κ m : Nat} {X : Type} {p : P2Protocol.Params} {c : P2Protocol.Commitment} {blocks : Nat → ByteArray}

/-- **The run's receipts as its roots hold them**: for receipt `u` of window `t`, the tree of its pass in the session
the log replays to, and an opening the log presents that the check accepts there, if there is one. -/
noncomputable def receipts (p : P2Protocol.Params) (c : P2Protocol.Commitment) (A : Strategy κ X) :
    Receipts 6 κ X :=
  let at_ {β : Type} (none : β) (f : Session.State → β) (ω) : β :=
    match P2Protocol.replay p c (A ω) with | .ok s => f s | .error _ => none
  { hash := Verity.sha512
    verifier := fun t ω u => at_ ⟨⟨dig .empty, 0, id⟩, [], .v2⟩ (fun s =>
      rowVerifier ((s.record t).seedOf (place (lengths s t) u).1)
        (s.record t).passes[(place (lengths s t) u).1]!.plan) ω
    root := fun t ω u => at_ (dig .empty) (fun s => dig (s.record t).passes[(place (lengths s t) u).1]!.root) ω
    rank := fun t ω u => at_ 0 (fun s => (place (lengths s t) u).2 / PER_LEAF) ω
    opened := fun t ω u => at_ ⟨[], [], []⟩ (fun s => open Classical in
      if h : ∃ o, Shown c.held.reg (A ω) s t u o then rowOpening h.choose else ⟨[], [], []⟩) ω }

/-- The coins the memory challenger releases at an outcome: window `t`'s closing coins are the uniform `ω.2 t`. -/
def coinsAt (ω : SampleCoins 6 κ X) (t : Fin 6) : ByteArray := Properties.Spot.bytesOf (coinBytes (ω.2 t))

/-- **The coins are the challenger's**: in a log that is accepted with no break of its close, the coins at window
`t`'s close are the challenger's uniform coins `ω.2 t`. `coinsReleased` proves it from `Faithful` and `Decoded`. -/
def CoinsReleased (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (Ch : SampleCoins 6 κ X → Closes) (A : Strategy κ X) : Prop :=
  ∀ ω, Accepted p c blocks (A ω) → ¬ CloseBreak p c (Ch ω) (A ω) → ∀ (t : Fin 6) coin, Released (A ω) t coin →
    coin = coinsAt ω t

theorem coinsReleased {p : P2Protocol.Params} {c : P2Protocol.Commitment} {blocks : Nat → ByteArray}
    {Ch : SampleCoins 6 κ X → Closes} {A : Strategy κ X} (decoded : ∀ ω, Decoded (A ω).log)
    (faithful : Faithful Ch coinsAt) : CoinsReleased p c blocks Ch A := fun ω ha hb =>
  have hr := ((verify_iff p c _ _ _).1 ha.1.choose_spec.choose_spec).2.1
  coin_of_close (decoded ω) (fun x hx => faithful ω _ x hx) hr hb

/-- **Live coins (model assumption)**: two accepted outcomes that agree on the other coins and on the closing coins of the windows
before `t` have the same window `t`. The prover sends its roots before its closing coins are released. -/
def LiveRun (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray) (A : Strategy κ X) : Prop :=
  ∀ (t : Fin 6) (ω ω' : SampleCoins 6 κ X), ω.1 = ω'.1 → (∀ j < t, ω.2 j = ω'.2 j) →
    Accepted p c blocks (A ω) → Accepted p c blocks (A ω') → ∀ s s', P2Protocol.replay p c (A ω) = .ok s →
      P2Protocol.replay p c (A ω') = .ok s' → s.record t = s'.record t ∧ lengths s t = lengths s' t

/-- What `leaf` carries as receipt `u` of window `t` is the receipt of the store's unit there. -/
def Carries (reg : P2.Registration) (blocks : Nat → ByteArray) (w : WindowRecord) (ls : Array Nat) (u : Nat)
    (leaf : ByteArray) : Prop :=
  let i := (place ls u).1
  let plan := w.passes[i]!.plan
  leafReceipt leaf (place ls u).2 plan.length = some (receiptOf reg (w.seedOf i) (plan.block (place ls u).2)
    (storeUnit blocks (plan.block (place ls u).2)))

open Classical in
/-- Window `t` as every accepted continuation of `ω` from its closing coins on has it (`LiveRun`): one such
continuation's record and lengths, none when none is accepted. It reads `ω` only up to window `t`'s closing coins. -/
noncomputable def windowAt (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (A : Strategy κ X) (t : Fin 6) (ω : SampleCoins 6 κ X) : Option (WindowRecord × Array Nat) :=
  if h : ∃ x : SampleCoins 6 κ X × Session.State, Accepted p c blocks (A (cont t ω x.1)) ∧
      P2Protocol.replay p c (A (cont t ω x.1)) = .ok x.2 then
    some (h.choose.2.record t, lengths h.choose.2 t)
  else none

/-- The most receipts a window can hold: the check refuses `RECEIPT_LIMIT = 2^64`. -/
abbrev MOST : Nat := 2 ^ 64 - 1

/-- Window `t`'s receipts, counted. -/
noncomputable def sizes (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (A : Strategy κ X) (t : Fin 6) (ω : SampleCoins 6 κ X) : Fin (MOST + 1) :=
  ⟨min (((windowAt p c blocks A t ω).map (·.2.toList.sum)).getD 0) MOST, by omega⟩

open Classical in
/-- **The run as the sampling model reads it**, from the strategy alone: a window's size is its receipts' count, and its correct
receipts are those whose row, as the pass's root holds it, carries the store's unit's receipt. -/
noncomputable def run [Fintype X] (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (A : Strategy κ X) : Run 6 MOST (fun _ => 1024) κ X where
  size := sizes p c blocks A
  correct t ω := match windowAt p c blocks A t ω with
    | none => ∅
    | some (w, ls) => (Finset.range ls.toList.sum).filter fun u => ∃ leaf, rowOf leaf =
        (receipts p c A).held (openings (s := fun _ => 1024) ⟨sizes p c blocks A, fun _ _ => ∅⟩) t ω u ∧ Carries c.held.reg blocks w ls u leaf

theorem cont_congr {t : Fin 6} {ω ω' : SampleCoins 6 κ X} (h : ω.1 = ω'.1) (hj : ∀ j < t, ω.2 j = ω'.2 j) :
    cont t ω = cont t ω' := by
  funext ζ
  refine Prod.ext h (funext fun j => ?_)
  by_cases hlt : j < t
  · simp only [cont, hlt, ite_true]; exact hj j hlt
  · simp only [cont, hlt, ite_false]

/-- `Live`, of the model: by definition it reads a window off the coins before its own. -/
theorem run_live [Fintype X] (A : Strategy κ X) : Live (run p c blocks A) := by
  intro t ω ω' h hj
  have hc := cont_congr h hj
  have hw : windowAt p c blocks A t ω = windowAt p c blocks A t ω' := by unfold windowAt; rw [hc]
  have hh : ∀ O u, (receipts p c A).held O t ω u = (receipts p c A).held O t ω' u := fun O u => by
    unfold Receipts.held ResourceAccounting.TS.plural ResourceAccounting.TS.tally; rw [hc]
  exact ⟨by simp only [run, sizes, hw], by
    simp only [run, hw]
    split
    · rfl
    · ext u; simp only [Finset.mem_filter, hh]⟩

/-- On an accepted outcome the model's window is the replayed session's. -/
theorem windowAt_run {A : Strategy κ X} (hl : LiveRun p c blocks A) {ω : SampleCoins 6 κ X}
    (ha : Accepted p c blocks (A ω)) {s : Session.State} (hs : P2Protocol.replay p c (A ω) = .ok s) (t : Fin 6) :
    windowAt p c blocks A t ω = some (s.record t, lengths s t) := by
  have hself : cont t ω ω = ω := by unfold cont; simp
  have h : ∃ x : SampleCoins 6 κ X × Session.State, Accepted p c blocks (A (cont t ω x.1)) ∧
      P2Protocol.replay p c (A (cont t ω x.1)) = .ok x.2 := ⟨(ω, s), by rw [hself]; exact ⟨ha, hs⟩⟩
  obtain ⟨ha', hs'⟩ := h.choose_spec
  obtain ⟨e1, e2⟩ := hl t (cont t ω h.choose.1) ω rfl (fun j hj => by simp [cont, hj]) ha' ha _ s hs' hs
  unfold windowAt
  rw [dite_eq_left h, e1, e2]

/-- On an accepted outcome the model's sizes are the replayed session's. -/
theorem run_size [Fintype X] {A : Strategy κ X} (hl : LiveRun p c blocks A) {ω : SampleCoins 6 κ X}
    (ha : Accepted p c blocks (A ω)) {s : Session.State} (hs : P2Protocol.replay p c (A ω) = .ok s) (t : Fin 6) :
    ((run p c blocks A).size t ω : Nat) = (lengths s t).toList.sum := by
  have hlt : (lengths s t).toList.sum ≤ MOST := by
    obtain ⟨⟨out, prof, hv⟩, -⟩ := ha
    obtain ⟨s', -, -, hs', -, h6, -⟩ := relation_of_accept hv
    cases hs.symm.trans hs'
    have ht : t.val < s.windows.size := by omega
    have hr := (replay_good hs).inv.receipts t ht
    rw [← getElem!_pos s.windows t.val ht] at hr
    exact Nat.le_sub_one_of_lt hr
  show min _ MOST = _
  rw [windowAt_run hl ha hs]
  exact min_eq_left hlt

/-- The running ends `receiptSample` places its units by. -/
theorem ends_prefix (ls : Array Nat) : PrefixSums
    (ls.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1 ls.toList := by
  have h := prefixSums_fold id ls
  rw [List.map_id] at h
  exact h

/-- The verifier's sample is the proof layer's draw, placed. -/
theorem sample_draw {n : Nat} {src : ByteArray} {ls : Array Nat} {ds : Array (Nat × Nat)}
    (h : receiptSample n src ls = some ds) (h0 : ds.size ≠ 0) :
    ∃ us read, Spot.Draw.sampleUnits (.subset (min n ls.toList.sum)) ls.toList.sum src = .ok (us, read) ∧
      ds = us.map (place ls) := by
  unfold receiptSample receiptSampleRead at h
  dsimp only at h
  rw [back_getD_of_prefix (ends_prefix ls)] at h
  split at h
  · cases h; exact absurd rfl h0
  cases hu : Spot.Draw.sampleUnits (.subset (min n ls.toList.sum)) ls.toList.sum src with
  | error w => rw [hu] at h; cases h
  | ok x =>
    obtain ⟨us, read⟩ := x
    rw [hu] at h
    cases h
    exact ⟨us, read, rfl, rfl⟩

theorem leaf_small {leaf y : ByteArray} {q n : Nat} (h : leafReceipt leaf q n = some y) : leaf.size < 2 ^ 61 := by
  unfold leafReceipt at h
  dsimp only at h
  split at h
  · cases h
  rename_i hs
  simp only [PER_LEAF, DIGEST_BYTES] at hs
  omega

/-- **A draw that ends** gives units of its population, at most its sample count of them. -/
theorem sample_spec {k n : Nat} {src : ByteArray} {us : Array Nat} {read : Nat}
    (h : Spot.Draw.sampleUnits (.subset k) n src = .ok (us, read)) :
    (∀ u ∈ us, u < n) ∧ us.toList.toFinset.card ≤ k := by
  unfold Spot.Draw.sampleUnits at h
  cases hw : (Flock.Draw.drawWith (fun _ need => Spot.Draw.take src need) (.subset k) n).run 0 with
  | error w => rw [hw] at h; cases h
  | ok x =>
    obtain ⟨_ | d, r⟩ := x <;> rw [hw] at h <;> cases h
    unfold Flock.Draw.drawWith at hw
    dsimp only at hw
    rw [StateT.run_bind] at hw
    cases ho : (Flock.Draw.onWith (fun need => Spot.Draw.take src need) (2 * k * Flock.Draw.width n + 64)
        (Flock.Draw.subset k n)).run 0 with
    | error w => rw [ho] at hw; cases hw
    | ok y =>
      obtain ⟨v, r'⟩ := y
      obtain ⟨_, D, rfl, -, -, -, hD, -⟩ := Properties.Spot.SecurityProofs.onWith_take src _ (by omega) _ 0 _ _ ho
      rw [ho] at hw
      cases hw
      obtain ⟨π, hk, hπ, hm⟩ := FlockSoundness.Discharge.Exec.subset_spec hD
      refine ⟨fun u hu => ?_, (Finset.card_le_card (t := (Finset.range k).image π) fun u hu => ?_).trans
        (Finset.card_image_le.trans (Finset.card_range k).le)⟩
      · obtain ⟨i, hi, rfl⟩ := (hm u).1 hu
        exact hπ i (by omega)
      · obtain ⟨i, hi, rfl⟩ := (hm u).1 (by simpa using hu)
        exact Finset.mem_image.2 ⟨i, Finset.mem_range.2 hi, rfl⟩

theorem sample_lt {k n : Nat} {src : ByteArray} {us : Array Nat} {read u : Nat}
    (h : Spot.Draw.sampleUnits (.subset k) n src = .ok (us, read)) (hu : u ∈ us) : u < n :=
  (sample_spec h).1 u hu

/-- **An audited window's draw opens**: the coins its close released draw its receipts, one or more, each `Shown`. -/
theorem Audited.shown {e : P2Protocol.Evidence} {s : Session.State} {t : Nat} (h : Audited c.held.reg e s t) :
    ∃ coin us read, Released e t coin ∧ 0 < min s.params.samples (lengths s t).toList.sum ∧
      Spot.Draw.sampleUnits (.subset (min s.params.samples (lengths s t).toList.sum)) (lengths s t).toList.sum coin =
        .ok (us, read) ∧ ∀ u ∈ us, ∃ o, Shown c.held.reg e s t u o := by
  obtain ⟨-, coin, ds, os, hrel, hdraw, -, hsz, h0, hpres, hopen⟩ := h
  obtain ⟨us, read, hus, rfl⟩ := sample_draw hdraw h0
  refine ⟨coin, us, read, hrel, by omega, hus, fun u hu => ?_⟩
  obtain ⟨k, hk, rfl⟩ := Array.mem_iff_getElem.1 hu
  have hkd : k < (us.map (place (lengths s t))).size := by simpa using hk
  have ho := hopen.2 k hkd
  rw [Array.getElem_map] at ho
  refine ⟨_, ⟨os, hpres, ?_⟩, ho⟩
  rw [getElem!_pos os k (by rw [hopen.1]; exact hkd)]
  exact Array.getElem_mem _

open ResourceAccounting.Remote.Held in
/-- The trace whose wrong receipts are the model's own, accepting as the run does: what `pooledSampleRaw` bounds. -/
def wrongTrace (D : Run 6 m (fun _ => 1024) κ X) (acc : SampleCoins 6 κ X → Prop) : Trace (SampleCoins 6 κ X) where
  blocks := 6 * m
  passes := 1
  accepts := acc
  tick _ := id
  plan ω _ := Finset.univ.filter (·.val < D.incorrect ω)
  correct _ _ := ∅
  mem _ _ := ∅
  chip _ _ := ∅
  rebuilt _ _ := 0
  disk _ _ := 0
  link _ _ := 0

theorem wrongTrace_incorrect (D : Run 6 m (fun _ => 1024) κ X) (acc : SampleCoins 6 κ X → Prop)
    (ω : SampleCoins 6 κ X) : (wrongTrace D acc).incorrect ω = D.incorrect ω := by
  have hle : D.incorrect ω ≤ 6 * m := by
    refine (Finset.sum_le_card_nsmul _ _ m fun t _ => ?_).trans (by simp)
    exact (Nat.sub_le _ _).trans (Nat.lt_succ_iff.1 (D.size t ω).isLt)
  show ∑ _p ∈ Finset.range 1, (Finset.univ.filter (fun j : Fin (6 * m) => j.val < D.incorrect ω) \ ∅).card = _
  rw [Finset.sum_range_one, Finset.sdiff_empty, Fin.card_filter_val_lt, min_eq_right hle]

/-- **`RefusedRaw`, proved of the run**: on an accepted outcome with no break, every window's draw ended, and each
receipt it opened is the store's unit's, or was presented with a row other than the one its root holds. -/
theorem refused [Fintype X] {Ch : SampleCoins 6 κ X → Closes} {A : Strategy κ X} (hs : Stored c.held.reg blocks)
    (hl : LiveRun p c blocks A) (hc : CoinsReleased p c blocks Ch A) :
    RefusedRaw (run p c blocks A)
      (wrongTrace (run p c blocks A) fun ω => Accepted p c blocks (A ω) ∧ ¬ CloseBreak p c (Ch ω) (A ω))
      (receipts p c A) := by
  intro ω ⟨hacc, hcb⟩ t
  obtain ⟨⟨out, prof, hv⟩, hnb⟩ := id hacc
  obtain ⟨s, -, -, hrep, hpar, -, haud, -⟩ := relation_of_accept hv
  obtain ⟨coin, us, read, hrel, -, hus, hshown⟩ := (haud t t.isLt).shown
  have hcoin : coin = _ := hc ω hacc hcb t coin hrel
  unfold coinsAt at hcoin
  have hsz := run_size hl hacc hrep t
  rw [hpar] at hus
  have hk : (run p c blocks A).samples t ω = min 1024 (lengths s t).toList.sum := by rw [← hsz]; rfl
  have hO : openedRaw (run p c blocks A) t ω = some us.toList.toFinset := by
    unfold openedRaw
    rw [hk, hsz, ← hcoin]
    have hus : Spot.Draw.sampleUnits (.subset (min 1024 (lengths s t).toList.sum)) (lengths s t).toList.sum coin =
      .ok (us, read) := hus
    rw [hus]
  refine ⟨us.toList.toFinset, hO, fun u hu => ?_⟩
  have hu : u ∈ us := by simpa using hu
  have hlt : u < (lengths s t).toList.sum := sample_lt hus hu
  have hsh := hshown u hu
  obtain ⟨⟨os', hp', ho'⟩, hOp⟩ := hsh.choose_spec
  have hrec := store_receipt hs hp' ho' hOp hnb
  have hR : (receipts p c A).opened t ω u = rowOpening hsh.choose := by
    simp only [receipts, hrep, dite_eq_left hsh]
  by_cases hrow : rowOf hsh.choose.leaf = (receipts p c A).held (openings (run p c blocks A)) t ω u
  · refine Or.inl ?_
    simp only [run, windowAt_run hl hacc hrep]
    simp only [Finset.mem_filter]
    exact ⟨Finset.mem_range.2 hlt, _, hrow, hrec⟩
  · refine Or.inr ⟨?_, by rw [hR]; exact hrow⟩
    have := leaf_accepts (leaf_small hrec) hOp.salt hOp.leaf
    rw [hR]
    simpa only [receipts, hrep] using this

/-- **The sampling bound for the run**: the log is accepted, with no break of the store's root or of the close, and has more wrong
receipts than the pooled bound at `δ`, with probability at most `δ` plus the receipts' binding term. -/
theorem sampling [Fintype X] {Ch : SampleCoins 6 κ X → Closes} {A : Strategy κ X} (hs : Stored c.held.reg blocks)
    (hl : LiveRun p c blocks A) (decoded : ∀ ω, Decoded (A ω).log) (faithful : Faithful Ch coinsAt)
    {δ : ℝ} (hδ : 0 ≤ δ) :
    Pouw.pr (fun ω => (Accepted p c blocks (A ω) ∧ ¬ CloseBreak p c (Ch ω) (A ω)) ∧
        (run p c blocks A).pooled δ ω < (run p c blocks A).incorrect ω) ≤
      δ + ((receipts p c A).binding (openings (run p c blocks A))).toReal := by
  have h := pooledSampleRaw 6 MOST (fun _ => 1024) κ X (run p c blocks A)
    (wrongTrace (run p c blocks A) fun ω => Accepted p c blocks (A ω) ∧ ¬ CloseBreak p c (Ch ω) (A ω))
    (receipts p c A) δ hδ (run_live A)
    (refused hs hl (coinsReleased decoded faithful)) fun ω _ => (wrongTrace_incorrect _ _ ω).le
  unfold ResourceAccounting.Remote.Held.Trace.Holds at h
  simp only [wrongTrace_incorrect, not_le] at h
  exact h

/-! ## What `certify` credits -/

/-- An accepted summary's windows are the replayed session's, each with `min(1024, U)` samples of its `U` receipts. -/
theorem windows_of_accept {e : P2Protocol.Evidence} {out : P2Protocol.Public} {prof : Lean.Json}
    (h : verify p c e = .accept out prof) : ∃ s sm, P2Protocol.replay p c e = .ok s ∧ out = (P2Protocol.certify c.held sm).1 ∧
      sm.windows.map (fun w => (w.lengths.toList.sum, w.drawn)) =
        Array.ofFn fun t : Fin 6 => ((lengths s t).toList.sum, min 1024 (lengths s t).toList.sum) := by
  obtain ⟨s, -, -, hs, hp, h6, haud, sm, hsm, hout⟩ := relation_of_accept h
  obtain ⟨-, hsz, hw⟩ := summary_windows hsm
  refine ⟨s, sm, hs, hout, Array.ext (by simp [hsz, h6]) fun t h1 h2 => ?_⟩
  have ht : t < sm.windows.size := by simpa using h1
  obtain ⟨-, -, ds, -, -, -, hd, hds, -⟩ := haud t (by omega)
  simp only [Array.getElem_map, Array.getElem_ofFn]
  rw [(hw t ht).1, (hw t ht).2, hd]
  rw [hp] at hds
  exact congrArg (Prod.mk _) hds

/-- **What `certify` credits is sound where the pooled bound holds**: at most `UNIT_BYTES` for each correct receipt of the model
(`pooledCoversRun`). -/
theorem credited {e : P2Protocol.Evidence} {out : P2Protocol.Public} {prof : Lean.Json}
    {D : Run 6 m (fun _ => 1024) κ X} {ω : SampleCoins 6 κ X} (h : verify p c e = .accept out prof)
    (hsz : ∀ s, P2Protocol.replay p c e = .ok s → ∀ t : Fin 6, (D.size t ω : Nat) = (lengths s t).toList.sum)
    (hw : (D.incorrect ω : ℝ) ≤ D.pooled (P2Session.DELTA : ℚ) ω) :
    out.qBytes ≤ P2.UNIT_BYTES * ∑ t, D.good t ω := by
  obtain ⟨s, sm, hs, rfl, hws⟩ := windows_of_accept h
  have hsz := hsz s hs
  have hws : sm.windows.map (fun w => (w.lengths.toList.sum, w.drawn)) =
      Array.ofFn fun t : Fin 6 => ((D.size t ω : Nat), D.samples t ω) := by
    rw [hws]; congr 1; funext t; rw [← hsz]; rfl
  have hus : ((Array.ofFn fun t : Fin 6 => ((D.size t ω : Nat), D.samples t ω)).map (·.1)).toList.sum =
      ∑ t, (D.size t ω : Nat) := by
    rw [Array.map_ofFn, Array.toList_ofFn, List.sum_ofFn]; rfl
  have hsum : ∑ t, (D.size t ω : Nat) = ∑ t, D.good t ω + D.incorrect ω := by
    rw [Run.incorrect, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    have : D.good t ω ≤ D.size t ω := ResourceAccounting.SecurityProofs.Remote.Sample.good_le D t ω
    omega
  show (P2Session.credit sm).qBytes ≤ _
  unfold P2Session.credit
  dsimp only
  rw [hws, hus]
  cases hb : Pooled.pooled (Array.ofFn fun t : Fin 6 => ((D.size t ω : Nat), D.samples t ω)) P2Session.DELTA with
  | error w => simp
  | ok b =>
    have hle := hw.trans (Properties.Poub.pooledCoversRun _ _ _ _ _ D ω _ b hb)
    have hle : (D.incorrect ω : ℚ) ≤ b.wrong := by exact_mod_cast hle
    have hceil : D.incorrect ω ≤ (b.wrong.num.toNat + b.wrong.den - 1) / b.wrong.den := by
      have h1 : (D.incorrect ω : ℚ) * b.wrong.den ≤ b.wrong.num := by
        rw [← Rat.num_div_den b.wrong] at hle
        exact (le_div_iff₀ (by exact_mod_cast b.wrong.den_pos)).1 hle
      have h2 : (D.incorrect ω : ℤ) * b.wrong.den ≤ b.wrong.num := by exact_mod_cast h1
      have h3 := b.wrong.den_pos
      rw [Nat.le_div_iff_mul_le h3]
      zify at h2 ⊢
      omega
    dsimp only
    rw [Nat.mul_comm P2.UNIT_BYTES]
    exact Nat.mul_le_mul_right _ (by omega)

/-- **The credited bytes, for the run**, on `sampling`'s premises: at most 8,224 for each correct receipt, but for `2^-40` plus the
binding term. The credit is before any charge (`credit_uncharged`). -/
theorem credited_bound [Fintype X] {Ch : SampleCoins 6 κ X → Closes} {A : Strategy κ X}
    (hs : Stored c.held.reg blocks) (hl : LiveRun p c blocks A) (decoded : ∀ ω, Decoded (A ω).log)
    (faithful : Faithful Ch coinsAt) :
    Pouw.pr (fun ω => ¬ StoreBreak c.held.reg blocks (A ω) ∧ ¬ CloseBreak p c (Ch ω) (A ω) ∧
      ∃ out prof, verify p c (A ω) = .accept out prof ∧
        P2.UNIT_BYTES * ∑ t, (run p c blocks A).good t ω < out.qBytes) ≤
      1 / 2 ^ 40 + ((receipts p c A).binding (openings (run p c blocks A))).toReal := by
  have hδ : ((P2Session.DELTA : ℚ) : ℝ) = 1 / 2 ^ 40 := by unfold P2Session.DELTA; push_cast; norm_num
  have hb := sampling (δ := ((P2Session.DELTA : ℚ) : ℝ)) hs hl decoded faithful (by rw [hδ]; positivity)
  refine le_trans (Pouw.pr_mono fun ω h => ?_) (hb.trans (by rw [hδ]))
  obtain ⟨hnb, hcb, out, prof, hv, hq⟩ := h
  have ha : Accepted p c blocks (A ω) := ⟨⟨out, prof, hv⟩, hnb⟩
  exact ⟨⟨ha, hcb⟩, not_le.1 fun hw => absurd (credited hv (fun s hs => run_size hl ha hs) hw) (not_le.2 hq)⟩

/-- **The credit is before every charge** (checked of the code): the bytes `certify` publishes are its receipts less
those charged wrong, at `UNIT_BYTES` = 8,224 bytes each, and `account` declares that number verified reads from HBM. -/
theorem credit_uncharged (held : P2Session.Held) (sm : Session.Summary) :
    (P2Protocol.certify held sm).1.qBytes =
        ((P2Session.credit sm).receipts - (P2Session.credit sm).wrong) * P2.UNIT_BYTES ∧
      P2.UNIT_BYTES = 8224 ∧ P2Protocol.account.amounts.map (fun a => (a.part, a.key, a.side)) =
        [(.read [.hbm], .published "q_bytes", .verified)] :=
  ⟨rfl, rfl, rfl⟩

/-! ## (c) The sketch bound, conditional, as the deployed tree drafts it -/

open ResourceAccounting.Remote.Held ResourceAccounting.Remote.Held.Assumptions ResourceAccounting.Remote.Sketch
  ResourceAccounting.Remote.Sketch.Assumptions ResourceAccounting.Assumptions ResourceAccounting.Guarantees.Remote in
/-- **A correct receipt's unit was present** (deployed, marked drafted there): in node memory or on a chip during its pass, but
for the sketch term, in the model of a prover of `Q` SHA-512 compressions. -/
theorem sketch {β Hs : Type} [Fintype β] [Fintype Hs] {P N S L q Q : ℕ} {G qtot : Fin P → ℕ} {ε : ℝ}
    {A : ResourceAccounting.Remote.Sketch.Run β Hs P N 257 512 S L q 16 G} {T : Trace (Outcome β Hs N 257)}
    (hε : 0 ≤ ε) (passes : T.passes ≤ P) (rank : SketchRank 16 257 12 (ENNReal.ofReal ε))
    (seeds : ∑ j, G j ≤ Q + P) (queries : ∑ j, qtot j ≤ Q)
    (oracle : SketchHashRandom A (((Q : ℝ) + P) ^ 2 / 2 ^ 257)) (budget : KeyBudget A qtot)
    (receipted : Receipted A T) (present : Present A T) :
    SketchBound T ((Q : ℝ) / 2 ^ 96 + ((Q : ℝ) + P) * (ε + N / 2 ^ 512) + ((Q : ℝ) + P) ^ 2 / 2 ^ 257) :=
  ResourceAccounting.SecurityProofs.Remote.SketchBoundP2 β Hs P N S L q Q G qtot ε A T hε passes rank seeds queries
    oracle budget receipted present

/-! ## (d) The error, and what `certify` publishes -/

/-- **What `certify` publishes** as an accept's error: `2^-40 + S/2^64`, `S ≤ 6,144` its samples. -/
theorem published {e : P2Protocol.Evidence} {out : P2Protocol.Public} {prof : Lean.Json}
    (h : verify p c e = .accept out prof) :
    ∃ S : ℕ, S ≤ 6144 ∧ (out.eps.num : ℝ) / out.eps.den = 1 / 2 ^ 40 + S / 2 ^ 64 := by
  obtain ⟨s, sm, -, rfl, hws⟩ := windows_of_accept h
  have hr : ∀ n d : Nat, d ≠ 0 → ((((Core.Ratio.mk' n d).getD ⟨1, 1⟩).num : ℝ) / ((Core.Ratio.mk' n d).getD ⟨1, 1⟩).den) =
      n / d := fun n d hd => by
    have hg : (Nat.gcd n d : ℝ) ≠ 0 := by exact_mod_cast (Nat.gcd_pos_of_pos_right n (Nat.pos_of_ne_zero hd)).ne'
    simp only [Core.Ratio.mk', ite_eq_right hd, Option.getD_some]
    rw [Nat.cast_div (Nat.gcd_dvd_left n d) hg, Nat.cast_div (Nat.gcd_dvd_right n d) hg, div_div_div_cancel_right₀ hg]
  refine ⟨((P2Session.credit sm).draws.toList).sum, ?_, ?_⟩
  · show ((sm.windows.map fun w => (w.lengths.toList.sum, w.drawn)).map (·.2)).toList.sum ≤ _
    rw [hws, Array.map_ofFn, Array.toList_ofFn, List.sum_ofFn]
    exact (Finset.sum_le_card_nsmul _ _ 1024 fun t _ => min_le_left _ _).trans (by simp)
  · refine (hr (2 ^ 24 + _) (2 ^ 64) (by norm_num)).trans ?_
    push_cast
    ring

/-- **The sketch term is missing from what is published**: at the code's own budget `Q = 2^80` it alone is at least
`2^-16`, over `2^23` times what an accept publishes, at every rank tail, pass and unit count. -/
theorem published_lt_sketch {S P N : ℕ} {ε : ℝ} (hε : 0 ≤ ε) (hS : S ≤ 6144) :
    2 ^ 23 * (1 / 2 ^ 40 + S / 2 ^ 64 : ℝ) < ResourceAccounting.Guarantees.Remote.δSketch 96 257 (2 ^ 80) P N ε := by
  have h1 : (0 : ℝ) ≤ (((2 ^ 80 : ℕ) : ℝ) + P) * (ε + N / 2 ^ 512) := by positivity
  have h2 : (0 : ℝ) ≤ (((2 ^ 80 : ℕ) : ℝ) + P) ^ 2 / 2 ^ 257 := by positivity
  have h3 : (S : ℝ) ≤ 6144 := by exact_mod_cast hS
  unfold ResourceAccounting.Guarantees.Remote.δSketch
  have h4 : (((2 ^ 80 : ℕ) : ℝ)) / 2 ^ 96 = 1 / 2 ^ 16 := by push_cast; norm_num
  rw [h4]
  have h5 : (2 : ℝ) ^ 23 * (1 / 2 ^ 40 + S / 2 ^ 64) < 1 / 2 ^ 16 := by norm_num; linarith
  linarith

/-- **The error the theorems support**: the sampling bound's `2^-40`, the binding term `bind`, and the sketch term at `Q` compressions, `P`
passes, `N` units and rank tail `ε`. `present_bound` (`Compose.lean`) proves it of one event. -/
noncomputable def error (bind ε : ℝ) (Q P N : ℕ) : ℝ :=
  1 / 2 ^ 40 + bind + ResourceAccounting.Guarantees.Remote.δSketch 96 257 Q P N ε

end Verity.Constructions.Poub
