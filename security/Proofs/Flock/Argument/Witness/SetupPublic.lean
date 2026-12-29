import Proofs.Flock.Argument.Witness.FilesFacts

/-!
# The drawn unit's statement, and its public file's check

`drawn_pop` is the one drawn unit's statement at the sample `sampleH`, and `checkPublic_pub` holds the two roots and the
pinned dummy rows to the rows.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

/-! ## The drawn unit -/

theorem zeroSalt_eq : HmOut.rowBcZeroSalt = fun p row =>
    let bytes := row.extract 0 p.bytes ++ ByteArray.mk (Array.replicate (p.bytes - row.size) 0)
    (if p.segs.isSome then HmRow.segDigest p.bits bytes else Sha512.hash (HmRow.prefixOf p ++ bytes)) ++ SD := by
  funext p row; unfold HmOut.rowBcZeroSalt; rw [sd_eq]

/-- `HmRow.drawn` where each of its steps is known. -/
theorem drawn_of {c : Circuit} {pub : Public} {draw us hdr : Json} {d : Draw.UnitSample} {xs : Array Json}
    {idx : Array Nat} {t : String} (h1 : Draw.UnitSample.ofJson draw = .ok d)
    (h2 : (d.population != pub.n || pub.population.isSome) = false) (h3 : J.get pub.header "units" "public file" = .ok us)
    (h4 : J.arr us "indices" "public file" = .ok xs) (h5 : xs.mapM (J.asNat · "a unit index") = .ok idx)
    (ht : pub.tables = none)
    (h6 : ((pub.header.setObjVal! "unit_draw" draw).setObjVal! "instances" (Lean.toJson d.proved.size)
      |>.setObjVal! "population" (Lean.toJson pub.n)).setObjVal! "units"
        (HmRow.unitsEntry c (d.proved.map fun u => idx.getD u 0)) = hdr)
    (h7 : canonUtf8 hdr = .ok t) :
    HmRow.drawn c pub draw = .ok
      { header := hdr, n := d.proved.size,
        digests := d.proved.foldl (fun acc u => acc ++ pub.digests.extract (u * c.ports.size) (u * c.ports.size +
          c.ports.size)) #[],
        outputs := d.proved.foldl (fun acc u => acc ++ pub.outputs.extract (u * c.outWords) (u * c.outWords +
          c.outWords)) #[],
        sha := Sha512.hash (t.toUTF8 ++ pub.outputs.foldl (fun b w => (b.push (w % 256).toUInt8).push (w / 256).toUInt8)
          (pub.digests.foldl (· ++ ·) ByteArray.empty)),
        population := some (pub.n, pub.digests, pub.outputs), tables := none } := by
  subst h6
  unfold HmRow.drawn HmRow.publicDigest
  simp only [h1, h2, h3, h4, h5, h7, ht, bind, Except.bind, pure, Except.pure, Bool.false_eq_true, ↓reduceIte,
    Option.map_none, Option.isSome_none]
  rw [Fwd.forIn_array_yield _ _ _ (fun (b : ByteArray) (w : Nat) => (b.push (w % 256).toUInt8).push (w / 256).toUInt8)
    (fun _ _ => rfl)]

/-- **The drawn unit's statement** of the population `pop`. -/
noncomputable def pubD (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 : String) : Public :=
  { header := hdrD (hexOf H) (hexOf K), n := 1, digests := #[BC, BC], outputs := #[],
    sha := Sha512.hash (s5.toUTF8 ++ (pop ls lh H K A B A' B' s1 s3 s4).digests.foldl (· ++ ·) ByteArray.empty),
    population := some (1, #[BC, BC], #[]), tables := none }

/-- The drawn statement's public file at `argsO`. -/
scoped notation "pubDO" => pubD lsO lhO HO KO AO BO AO' BO' s1O s3O s4O s5O

theorem drawn_pop (hK : (KO).isEmpty = false) (hdD : canonUtf8 (hdrD (hexOf HO) (hexOf KO)) = .ok s5O) :
    HmIn.drawn cirO {} popO (_root_.Flock.norm sampleH) = .ok pubDO := by
  have h6 : (((popO).header.setObjVal! "unit_draw" (_root_.Flock.norm sampleH)).setObjVal! "instances"
      (Lean.toJson (1 : Nat)) |>.setObjVal! "population" (Lean.toJson (1 : Nat))).setObjVal! "units"
        (HmRow.unitsEntry (circ0 lsO lhO HO KO AO BO AO' BO' s1O) #[0]) = hdrD (hexOf HO) (hexOf KO) := by
    rw [unitsEntry_circ _ _ _ _ _ _ _ _ _ hK]; kernel_rfl'
  have h := drawn_of (c := circ0 lsO lhO HO KO AO BO AO' BO' s1O) (pub := popO) (draw := _root_.Flock.norm sampleH)
    (d := { samplingDesign := .subset 1, population := 1, units := #[0] }) (us := unitsH (hexOf KO)) (xs := #[jn 0])
    (idx := #[0]) (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl')
    (Eq.trans (by kernel_rfl') h6) hdD
  refine Eq.trans (Eq.trans ?_ h) ?_ <;> kernel_rfl'

/-! ## The public file's check -/

/-- The root of a tree of one row, the zero row's commitment under a zero salt, at the domain `d`. -/
def rootAt (d : ByteArray) : ByteArray :=
  FV3.root d #[Registered.leafAs HmRow.ROW_SCHEMA d 0 (Hm96.Default512.treeLeaf BC)] Sha512.hash

/-- The two rows' published domains and roots, as bytes. -/
def IB0 : ByteArray := ⟨Array.replicate 64 0⟩
def IB1 : ByteArray := ⟨Array.replicate 64 1⟩
def RB0 : ByteArray := (unhex RT0).toOption.getD ByteArray.empty
def RB1 : ByteArray := (unhex RT1).toOption.getD ByteArray.empty

theorem pub0 : rootAt IB0 = RB0 := by unfold rootAt; rw [tl_eq]; decide +kernel
theorem pub1 : rootAt IB1 = RB1 := by unfold rootAt; rw [tl_eq]; decide +kernel

/-- What `HmOut.checkPublic` reads of row `p`: an `hm96-sha512/row/v1` row, its published domain, schema and root, the root
its one row hashes to, and its pinned dummy. -/
structure RowChecks (c : Circuit) (pub : Public) (fv : Json) (bcs : Array ByteArray) (p : ℕ) : Prop where
  segs : (c.ports[p]!).segs = none
  v2 : (c.ports[p]!).v2 = false
  schema : (J.get fv "schemas" "public file" >>= fun j => J.str j (c.ports[p]!).name "public file") = .ok HmRow.ROW_SCHEMA
  root : ∃ dom, pub.fv3Bytes "domain_ids" (c.ports[p]!).name = .ok dom ∧
    pub.fv3Bytes "roots" (c.ports[p]!).name = .ok (FV3.root dom ((Array.range 1).map fun r => FV3.leaf dom r
      HmRow.ROW_SCHEMA (Hm96.Default512.treeLeaf (bcs.getD (r * 2 + p) ByteArray.empty)) Sha512.hash) Sha512.hash)
  dummy : HmOut.rowBcZeroSalt (c.ports[p]!) (HmOut.dummyRow c p) = c.dummyDigests.getD p ByteArray.empty

/-- `HmOut.checkPublic` accepts one drawn unit of two rows where each row's checks pass. -/
theorem checkPublic_of {c : Circuit} {pub : Public} {fv d : Json} {u : Draw.UnitSample} {bcs : Array ByteArray}
    {outs : Array Nat} (hfv : pub.frameV3 = .ok fv) (h1 : J.str fv "frame" "public file" = .ok "frame-v3-sha512")
    (h2 : J.str fv "row_key_sha512" "public file" = .ok KH) (hnp : c.ports.size = 2)
    (hpop : pub.population = some (1, bcs, outs)) (hd : pub.header.getObjVal? "unit_draw" = .ok d)
    (hu : Draw.UnitSample.ofJson d = .ok u) (hi : J.nat pub.header "instances" "public file" = .ok u.proved.size)
    (hn : pub.n = u.proved.size) (ht : pub.tables = none) (hp0 : RowChecks c pub fv bcs 0)
    (hp1 : RowChecks c pub fv bcs 1) : HmOut.checkPublic c pub = .ok () := by
  obtain ⟨a1, a2, a3, ⟨a4, a5, a6⟩, a7⟩ := hp0
  obtain ⟨b1, b2, b3, ⟨b4, b5, b6⟩, b7⟩ := hp1
  have a3' := HmNets.bind_ok a3
  have b3' := HmNets.bind_ok b3
  obtain ⟨ja, ja1, ja2⟩ := a3'
  obtain ⟨jb, jb1, jb2⟩ := b3'
  obtain rfl : ja = jb := Except.ok.inj (ja1.symm.trans jb1)
  have hb : ∀ b : ByteArray, (b != b) = false := fun b => by
    cases b with | mk d => show (!(d == d)) = false; simp
  unfold HmOut.checkPublic
  rw [keyHex_eq]
  simp only [hfv, h1, h2, hnp, hpop, hd, hu, hi, hn, ht, bind, Except.bind, pure, Except.pure, List.range',
    Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, Option.getD_some, bne_self_eq_false, hb, Bool.or_self,
    Bool.false_eq_true, ↓reduceIte, List.forIn_cons, List.forIn_nil, a1, a2, a5, a6, a7, b1, b2, b5, b6, b7, ja1, ja2,
    jb2, Option.isSome_none, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one, Nat.zero_add]

theorem dummy0 : HmOut.rowBcZeroSalt ((cirO).ports[0]!) (HmOut.dummyRow cirO 0) =
    (cirO).dummyDigests.getD 0 ByteArray.empty := by rw [zeroSalt_eq]; kernel_rfl'
theorem dummy1 : HmOut.rowBcZeroSalt ((cirO).ports[1]!) (HmOut.dummyRow cirO 1) =
    (cirO).dummyDigests.getD 1 ByteArray.empty := by rw [zeroSalt_eq]; kernel_rfl'

theorem checkPublic_pub : HmOut.checkPublic cirO pubDO = .ok () :=
  checkPublic_of (fv := fv3H) (d := _root_.Flock.norm sampleH) (bcs := #[BC, BC]) (outs := #[])
    (u := { samplingDesign := .subset 1, population := 1, units := #[0] }) (by kernel_rfl') (by kernel_rfl')
    (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') (by kernel_rfl')
    (by kernel_rfl')
    ⟨by kernel_rfl', by kernel_rfl', by kernel_rfl', ⟨IB0, by kernel_rfl', 
      Eq.trans (b := .ok RB0) (by kernel_rfl') (congrArg Except.ok (pub0.symm.trans (by kernel_rfl')))⟩, dummy0⟩
    ⟨by kernel_rfl', by kernel_rfl', by kernel_rfl', ⟨IB1, by kernel_rfl', 
      Eq.trans (b := .ok RB1) (by kernel_rfl') (congrArg Except.ok (pub1.symm.trans (by kernel_rfl')))⟩, dummy1⟩

end FlockArgument.Witness.Copy16
