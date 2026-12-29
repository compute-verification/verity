module

public import Proofs.Constructions.Flock.Witness.BlockTrace
public import Proofs.Flock.SessionLoop.Concrete.Regions
public import Proofs.Flock.Soundness.Discharge.Hidden.Theorems
public import Proofs.Flock.Soundness.Discharge.Integrate.Bridge
public import Proofs.Constructions.Flock.Complete.Kernel

/-!
# The trace holds the two rows' commitments, and satisfies the statement

A hidden-output statement's public regions are its rows' `b ‖ c`, one a row. At `wH` both rows' messages and salts are 0,
so each `hm96` slot's output is the zero row's commitment under a zero salt (`wH_bc`), which the public file and the
pinned dummies hold. `traced_of_shape` is the relation at a statement `Stmt.setupHidden` returned, of the shape
`ShapeH` and `PortsH` read.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Witness.Copy16

open _root_.Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge.Hm
open _root_.Flock.HmNets hiding and
open FlockDeploy.Concrete (BC)
open FlockDeploy.Concrete.Trace (msW padW wbit bytesOf_false commitString_zero BC_size log2_one bit_inj' bit_ite)
open Rows
open Properties.Flock.Nets (FixedNetsBuild)

/-- What the regions' proof reads of the circuit and the drawn public file: two rows of 64 words, one compression each. -/
structure PortsH (c : Circuit) (pub : Public) : Prop where
  g : c.g = 1
  nports : c.ports.size = 2
  segs : ∀ p < 2, c.ports[p]!.segs = none
  slots : ∀ p < 2, ((HmRow.rowSlots c.ports).2[p]!).size = 1
  sub : ∀ p < 2, shaSub c p 0 = p
  base : ∀ p < 2, shaBase c 0 p 0 = 524288
  shaIn : ∀ i < 4, shaIn c i = #[0, 512, 1536, 2048].getD i 0
  shaOut : ∀ p < 2, shaOut c p = 253952 + 512 * p
  hmSlot : ∀ p < 2, c.slotCol c.hmNet 0 p = 262144 * p
  hmIn : ∀ i < 3, hmIn c i = #[0, 512, 1536].getD i 0
  hmOut : hmOut c = 245760
  fixed : ∀ p < 2, Discharge.Layout.hmFixed c p = 262144 * p + 245760
  widths : (c.nets.getD c.shaNet default).2.unitLog = 18 ∧ (c.nets.getD c.hmNet default).2.unitLog = 18
  dummy : ∀ p < 2, c.dummyDigests.getD p ByteArray.empty = BC
  n : pub.n = 1
  digest : ∀ p < 2, pub.digest 0 p 2 = BC

theorem midstate_words : HmRow.midstate 64 = msW.map (·.toUInt64) := by decide +kernel
theorem pad_words : HmRow.padWords 64 = padW.map (·.toUInt64) := by decide +kernel
theorem midstate_bit : ∀ t < 512, wordsBit (HmRow.midstate 64) t = wbit msW t := by
  rw [midstate_words]; decide +kernel
theorem pad_bit : ∀ t < 1024, wordsBit (HmRow.padWords 64) t = wbit padW t := by
  rw [pad_words]; decide +kernel

/-- The slot's values are the net's, so its laid rows hold. -/
theorem laidRows_of {l : Laid} {nRows b : ℕ} {net : Net} {name : String} {v : ℕ → Bool}
    (hl : Net.ofRows name l.useful l.constPos l.inGroups l.outGroups l.ra l.rb = .ok net) (hw : net.unitLog = 18)
    (hc : l.constPos < 262144) (hv : ∀ j < 262144, wH (b + j) = v j) (h1 : v l.constPos = true)
    (hh : ∀ i, Holds l v i) : LaidRows l nRows fun j => wH (b + j) := by
  obtain ⟨-, ha, hb, -⟩ := Net.ofRows_ok hl
  have hx : ∀ cs : Array ℕ, (∀ y ∈ cs.toList, y < 2 ^ net.unitLog) → xorRow (fun j => wH (b + j)) cs = xorRow v cs :=
    fun cs hcs => FlockDeploy.Concrete.Trace.xorRow_congr fun j hj =>
      hv j (lt_of_lt_of_eq (hcs j hj) (by rw [hw]; norm_num))
  refine ⟨(hv _ hc).trans h1, fun i _ hi => ?_⟩
  rw [hx _ (ofRows_cols_lt ha _), hx _ (ofRows_cols_lt hb _)]
  exact (hh i).trans (hv i (lt_trans hi hc)).symm

/-- **Row `p`'s `b ‖ c` at the trace** is the zero row's commitment under a zero salt. -/
theorem wH_bc {c : Circuit} {pub : Public} (P : PortsH c pub) (hn : FixedNetsBuild) (hck : HmNets.check c = .ok ())
    {p : ℕ} (hp : p < 2) {q : ℕ} (hq : q < 1024) : wH (262144 * p + 245760 + q) = bitL BC.data.toList q := by
  have hs : ∀ i < 262144, wH (524288 + i) = vSha inS i := fun i hi => wH_sha hi
  have hm : ∀ i < 262144, wH (262144 * p + i) = vHm (inH p) i := fun i hi => by
    rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
    · rw [Nat.mul_zero, Nat.zero_add]; exact wH_hm0 hi
    · exact wH_hm1 hi
  have hin0 : shaIn c (2 * shaSub c p 0) = 1536 * p := by
    rw [P.sub p hp, P.shaIn _ (by omega)]
    rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl <;> rfl
  have hin1 : shaIn c (2 * shaSub c p 0 + 1) = 1536 * p + 512 := by
    rw [P.sub p hp, P.shaIn _ (by omega)]
    rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl <;> rfl
  have hh0 : hmIn c 0 = 0 := P.hmIn 0 (by omega)
  have hh1 : hmIn c 1 = 512 := P.hmIn 1 (by omega)
  have hh2 : hmIn c 2 = 1536 := P.hmIn 2 (by omega)
  have h := port_commit_rows c wH 0 p (words := 64) (n := 1) (P.segs p hp) Nat.one_pos rfl (P.slots p hp).ge hck
    (fun k hk => by rw [show k = 0 by omega, P.sub p hp]; omega)
    (fun k hk => by
      obtain rfl : k = 0 := by omega
      rw [P.base p hp]
      exact laidRows_of (shaNet_ofRows hck) P.widths.1 (by
        rw [FlockDeploy.Concrete.Trace.shaLaid_constPos hn]; decide) hs (by
        rw [FlockDeploy.Concrete.Trace.shaLaid_constPos hn]; exact vSha_const hn _) (sha_rows hn inS_past))
    (by
      rw [P.hmSlot p hp]
      exact laidRows_of (hmNet_ofRows hck) P.widths.2 (by
        rw [FlockDeploy.Concrete.Trace.hmLaid_constPos hn]; decide) hm (by
        rw [FlockDeploy.Concrete.Trace.hmLaid_constPos hn]; exact vHm_const hn _) (hm_rows hn (inH_past p)))
    (fun t ht => by
      rw [P.base p hp, hin0, midstate_bit t ht, Nat.add_assoc, hs _ (by omega), vSha_in (by omega)]
      unfold inS
      rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
      · rw [Nat.mul_zero, Nat.zero_add, ite_eq_left ht]
      · rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.mul_one, Nat.add_sub_cancel_left])
    (fun k hk => absurd hk (by omega))
    (fun t ht => by
      rw [P.hmSlot p hp, hh0, Nat.add_zero, Nat.sub_self, P.base p hp, P.sub p hp, P.shaOut p hp, Nat.add_assoc 524288,
        hm t (by omega), hs _ (by omega), vHm_in (by omega)]
      unfold inH
      rw [ite_eq_left ht])
    (fun t ht => by
      rw [P.hmSlot p hp, hh1, pad_bit t ht, Nat.add_assoc, hm _ (by omega), vHm_in (by omega)]
      unfold inH
      rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left])
  have hmsg : Discharge.Hm.bytesOf wH (2 * 64) (Typed.msgCol c 0 p) = List.replicate 128 0 := by
    refine bytesOf_false fun j hj t ht => ?_
    have e := msgCol_eq c 0 p 0 (P.segs p hp) (by rw [P.slots p hp]; omega) (show j < 128 by omega) ht
    rw [show 128 * 0 + j = j by omega, P.base p hp, hin1] at e
    have hwb : HmNets.wordBit (8 * j + t) < 1024 := by unfold HmNets.wordBit; omega
    rw [e, Nat.add_assoc 524288, hs _ (by omega), vSha_in (by omega)]
    exact inS_msg (by rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl <;> omega)
  have hsalt : Discharge.Hm.bytesOf wH 192 (saltCol c 0 p) = List.replicate 192 0 := by
    refine bytesOf_false fun j hj t ht => ?_
    unfold saltCol
    rw [P.hmSlot p hp, hh2, show 262144 * p + 1536 + 8 * j + t = 262144 * p + (1536 + 8 * j + t) by omega,
      hm _ (by omega), vHm_in (by omega)]
    unfold inH
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  rw [hmsg, hsalt, commitString_zero] at h
  have hb := bitL_bytesOf wH (bcCol c 0 p) (N := 128) (show q < 8 * 128 by omega)
  rw [h] at hb
  rw [hb]
  unfold bcCol
  rw [P.hmSlot p hp, P.hmOut]
  congr 1
  omega

/-- Region `p`'s bytes at every block: the drawn row's digest, or the pinned dummy, both the zero row's. -/
theorem chunk_BC {c : Circuit} {pub : Public} (P : PortsH c pub) (b : ℕ) {p : ℕ} (hp : p < 2) :
    Discharge.Layout.bcChunk c pub b 0 p = BC := by
  unfold Discharge.Layout.bcChunk
  cases hi : c.instOf pub.n b 0 with
  | none => exact P.dummy p hp
  | some i =>
    have hi0 : i = 0 := by
      unfold Circuit.instOf at hi
      simp only [P.g, P.n] at hi
      simp at hi
      omega
    subst hi0
    show pub.digest 0 p c.ports.size = BC
    rw [P.nports]
    exact P.digest p hp

variable {tags : Tags} {cf pf : ByteArray} {coins : Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- The witness: `wH` in each of the statement's blocks. -/
def witH (m : ℕ) : Claims.Flock.Wit := ⟨List.ofFn fun a : Fin (2 ^ m) => wH (a.val % 2 ^ 22)⟩

theorem zOf_witH (m : ℕ) : _root_.Flock.Readable.zOf 1 (witH m) 0 m = zW wH m := by
  funext a
  simp only [_root_.Flock.Readable.zOf, witH, Nat.mul_one, Nat.add_zero, List.getD_eq_getElem?_getD,
    List.getElem?_ofFn, a.isLt, dite_true, Option.getD_some, _root_.Flock.Readable.toZ, zW]

/-- **The relation holds at `witH`** for a statement `Stmt.setupHidden` returned of this shape. -/
theorem traced_of_shape (ht : tags.typed = false)
    (hset : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hpin : HmRow.pinnedCount st.c.metaJ = 0) (S : ShapeH st) (P : PortsH st.c st.pub) (hn : FixedNetsBuild) :
    Traced st (witH st.m) := by
  have s := Discharge.Hidden.setupHidden_spec' hset
  have hC := Discharge.Hidden.committed_of_commit s.parse
  have hW := hC.netWidths ht
  have hK := hC.netKinds ht
  have L := Discharge.Hidden.hidden_layout' ht hset hpin
  have F := Discharge.Hidden.flat_unitFactsC ht (Discharge.Hidden.setupHidden_specC hset)
  have R : RowRanges st.c := RowRanges.ofL L F.parse F.check
  obtain ⟨hwf, -⟩ := Discharge.Hidden.setupHidden_wf hset
  refine ⟨hwf, ?_⟩
  have he := Discharge.Integrate.model_eqW hW hK L s.leaf hwf (Refine.regionsOf st)
  suffices h : (L.model (Refine.regionsOf st)).Satisfies (zW wH (L.model (Refine.regionsOf st)).m) by
    rw [he] at h
    rw [zOf_witH]
    exact h
  have h0 := satisfies_block L S hn R
  refine ⟨h0.1, h0.2.1, ?_⟩
  obtain ⟨-, hrs, hreg⟩ := Discharge.Hidden.public_exposes hset
  intro R' hR' o i hi h
  have hR'' : R' ∈ st.regions.toList.map (Refine.regionOf st.c.kLog (st.m - st.c.kLog)) := hR'
  obtain ⟨reg, hmem, rfl⟩ := List.mem_map.1 hR''
  obtain ⟨p, hp, hget⟩ := List.getElem_of_mem hmem
  rw [Array.length_toList, hrs, P.nports] at hp
  obtain ⟨r, hr, hmk⟩ := hreg p (by rw [P.nports]; exact hp)
  obtain rfl : r = reg := by
    rw [← hget, Array.getElem_toList]
    exact (Option.some.inj ((Array.getElem?_eq_getElem (by rw [hrs, P.nports]; exact hp)).symm.trans hr)).symm
  suffices key : wH ((Refine.regionOf st.c.kLog (st.m - st.c.kLog) r).inBlock i) =
      ((r.bytes o.val).get! (i / 8)).toNat.testBit (i % 8) by
    apply bit_inj'
    exact (congrArg FlockSoundness.bit
      (block_zW (S := L.model (Refine.regionsOf st)) wH S.kLog o ⟨_, h⟩)).trans
      ((bit_ite _).trans (key.trans (Discharge.Layout.regionOf_bit st.c.kLog (st.m - st.c.kLog) r o i).symm))
  obtain ⟨hrf, -, -, -, -, hlt⟩ := Discharge.Layout.mkRegion_spec hmk
  have hfree : r.free = Discharge.Layout.hmFree st.c := by rw [hrf]
  have hbytes : r.bytes = Discharge.Layout.hmBytes st.c st.pub p := by rw [hrf]
  have hlen : (Refine.regionOf st.c.kLog (st.m - st.c.kLog) r).free.length = 10 := by
    rw [← List.length_map (f := Fin.val), Discharge.Layout.regionOf_free_map _ _ _ (fun b hb => hlt b (by
      rw [hfree] at hb; exact Array.mem_toList_iff.1 hb)), hfree, Discharge.Layout.hmFree_toList, P.g, log2_one]
    simp
  have hi0 : i < 2 ^ (Refine.regionOf st.c.kLog (st.m - st.c.kLog) r).free.length := hi
  rw [hlen] at hi0
  have hi' : i < 1024 := lt_of_lt_of_eq hi0 (by norm_num)
  have hib := Discharge.Layout.inBlock_digest (st.m - st.c.kLog) hmk (g := 0) (j := i / 8) (t := i % 8)
    (Nat.two_pow_pos _) (by omega) (Nat.mod_lt _ (by norm_num))
  rw [show 0 * 1024 + (8 * (i / 8) + i % 8) = i by omega] at hib
  have hcol : (Refine.regionOf st.c.kLog (st.m - st.c.kLog) r).inBlock i = 262144 * p + 245760 + i := by
    rw [hib]; unfold Discharge.Layout.bcAddr
    rw [P.fixed p hp, Nat.zero_mul]; omega
  have hbyte : (r.bytes o.val).get! (i / 8) = BC.data.toList.getD (i / 8) default := by
    have := Discharge.Layout.hmBytes_get (c := st.c) (pub := st.pub) (p := p) (b := o.val) (g := 0) (j := i / 8)
      (by rw [P.g]; omega) (by omega) (fun g' hg' => by
        obtain rfl : g' = 0 := by omega
        exact (congrArg ByteArray.size (chunk_BC P o.val hp)).trans BC_size)
    rw [Nat.zero_mul, Nat.zero_add, chunk_BC P o.val hp, Discharge.Layout.get!_eq_getD BC] at this
    rw [hbytes]
    exact this
  rw [hcol, wH_bc P hn R.rowNets hp hi', hbyte]
  rfl

end FlockArgument.Witness.Copy16
