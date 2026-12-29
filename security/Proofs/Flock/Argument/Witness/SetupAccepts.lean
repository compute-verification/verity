import Proofs.Flock.Argument.Witness.PublicFile
import Proofs.Flock.Argument.Witness.BlockTrace
import Proofs.Flock.Soundness.Discharge.Hidden.Delta
import evidence.Constructions.Flock.Zk
import Proofs.Pouw.MonitoringPeriod.Sort

/-!
# Masked setup accepts the committed-output files

`stH` is the statement `Stmt.setupHiddenBy` returns on the files' circuit `circ` and public file `pubH` at the sample
`sampleH`, with Δ kept as `HmOut.delta`'s two arrays, and `delta_stH` reads Δ as the copies `copiesH`. `profileH` is the
files as a profile, `setup_profileH` its `Masked.setup`: the session of `stH` and `stH` itself, of `2^25` variables.

The hypotheses are the facts `FixedNetsBuild` gives of the two nets, the circuit file's digest and class, and the
canonical forms the setup compares.
-/

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the setup and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

/-! ## The circuit and the public file, as a hidden-output statement reads them -/

/-- The files' common variables, with what the parse asks of them. -/
structure Files (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String) : Prop where
  hH : Sha512.hash (bytesH ls lh) = H
  hK : HmRow.classOf (bytesH ls lh) "flock-circuit copy16" mjH = .ok K
  hKe : K.isEmpty = false
  hls : VStar.netLines ls = 256002
  hlh : VStar.netLines lh = 246786
  hps : Net.parse (netLs "sha512x3" ls).toArray = .ok (shaB A B)
  hph : Net.parse (netLs "hm96" lh).toArray = .ok (hmB A' B')
  hc1 : canon lsH = .ok s1
  hc2 : canon pinH = .ok s1
  hck : ∀ c : Circuit, (c.nets.getD c.shaNet default).2 = shaB A B → (c.nets.getD c.hmNet default).2 = hmB A' B' →
    HmNets.check c = .ok ()
  hu1 : canon (unitsH (hexOf K)) = .ok s3
  hu2 : canon (HmRow.unitsEntry (circ0 ls lh H K A B A' B' s1) #[0]) = .ok s3
  hd : canonUtf8 (hdrH (hexOf H) (hexOf K)) = .ok s4
  hdD : canonUtf8 (hdrD (hexOf H) (hexOf K)) = .ok s5
  hid : canonUtf8 tM.identity = .ok s6
  hhello : ∀ σ m, helloOf tM σ m coinsH = .ok (hello σ m)

theorem names_qsort : (#["x", "out"] : Array String).qsort (fun a b => decide (a < b)) = #["out", "x"] := by
  apply Array.toList_inj.1
  rw [Properties.Pouw.MonitoringPeriod.SecurityProofs.Sort.qsort_eq_of_perm (bs := #["out", "x"])
    (List.Perm.swap "out" "x" []), Properties.Pouw.MonitoringPeriod.SecurityProofs.Sort.qsort_of_sorted]
  exact List.pairwise_pair.2 (of_decide_eq_true (by decide +kernel : decide ("out" < "x") = true))

section files

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
  (hello : ByteArray → Nat → String)

theorem names_circ : (((circ ls lh H K A B A' B' s1).ports.extract 0 1).map (·.name) ++
    (circ ls lh H K A B A' B' s1).outPorts.map (·.1)).qsort (fun a b => decide (a < b)) = #["out", "x"] := by
  have e : ((circ ls lh H K A B A' B' s1).ports.extract 0 1).map (·.name) ++
      (circ ls lh H K A B A' B' s1).outPorts.map (·.1) = #["x", "out"] := by kernel_rfl'
  rw [e]; exact names_qsort

theorem input_ports_circ : J.nat (circ ls lh H K A B A' B' s1).metaJ "input_ports" "circuit META" = .ok 1 := by
  kernel_rfl'

theorem checkRows_circ : HmOut.checkRows (circ ls lh H K A B A' B' s1) = .ok () := by
  unfold HmOut.checkRows
  rw [input_ports_circ]
  simp only [bind, Except.bind]
  rw [names_circ]
  kernel_rfl'


theorem inputs_circ : HmIn.parse (circ ls lh H K A B A' B' s1) = .ok {} := by kernel_rfl'

variable {ls lh H K A B A' B' s1 s3 s4 s5 s6 hello}

theorem commit_circ (F : Files ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) :
    HmOut.parseCommit tM (bytesH ls lh) [] = .ok (circ ls lh H K A B A' B' s1) := by
  have h := parse_circ ls lh H K A B A' B' s1 F.hH F.hK F.hls F.hlh F.hps F.hph F.hc1 F.hc2 F.hck
  have hc := checkRows_circ ls lh H K A B A' B' s1
  have hi : tM.isTmpl = false := by decide +kernel
  have ht : tM.typed = false := rfl
  unfold HmOut.parseCommit HmOut.parse
  rw [hi, ht]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.not_false]
  rw [h]
  show (HmOut.checkRows (circ ls lh H K A B A' B' s1) >>= fun _ => _) = _
  rw [hc]
  rfl

end files

theorem loadIn (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)
    (h : HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4)) :
    HmIn.loadPublic tM (circ ls lh H K A B A' B' s1) {} (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4) := by
  unfold HmIn.loadPublic
  refine Eq.trans (congrArg (· >>= _) h) ?_
  kernel_rfl'

theorem loadOut (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)
    (h : HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4)) :
    HmOut.loadPublic tM (circ ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4) := by
  unfold HmOut.loadPublic
  refine Eq.trans (congrArg (· >>= _) h) ?_
  kernel_rfl'

/-! ## Δ -/

/-- Δ_A and Δ_B of a hidden-output circuit, named so that no walk evaluates them. -/
def dA (c : Circuit) (pin : Nat) : Array (Nat × Nat) := (HmOut.delta c pin).1
def dB (c : Circuit) (pin : Nat) : Array (Nat × Nat) := (HmOut.delta c pin).2

theorem delta_in (c : Circuit) (pin : Nat) : HmIn.delta c {} pin = (dA c pin, dB c pin) := rfl

section delta

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String)

theorem pinned_circ : HmRow.pinnedCount (circ ls lh H K A B A' B' s1).metaJ = 0 := by kernel_rfl'

theorem rowDelta_circ :
    HmRow.deltaL (circ ls lh H K A B A' B' s1) PINH =
      ((Rows.deltaOf rowCopiesH).reverse, (Rows.deltaOf rowCopiesH).reverse) := by kernel_rfl'

theorem outDelta_circ :
    FlockSoundness.Discharge.Hidden.outPairs (circ ls lh H K A B A' B' s1) = Rows.deltaOf outCopiesH := by kernel_rfl'

/-- **Δ is the copies `copiesH`**, in A and in B. -/
theorem delta_circ : (dA (circ ls lh H K A B A' B' s1) PINH).toList = Rows.deltaOf copiesH ∧
    (dB (circ ls lh H K A B A' B' s1) PINH).toList = Rows.deltaOf copiesH := by
  have h := deltaL_eq (circ ls lh H K A B A' B' s1) PINH
  rw [rowDelta_circ] at h
  have h1 := congrArg Prod.fst h
  have h2 := congrArg Prod.snd h
  simp only [Φ, φ, List.reverse_inj] at h1 h2
  have hd := FlockSoundness.Discharge.Hidden.hidden_delta_unpinned (pinned_circ ls lh H K A B A' B' s1) PINH
  unfold dA dB copiesH
  rw [hd, Rows.deltaOf_append, ← outDelta_circ ls lh H K A B A' B' s1]
  exact ⟨by rw [Array.toList_append, h1], by rw [Array.toList_append, h2]⟩

end delta

/-! ## The drawn unit -/

/-- `HmOut.checkPublic` with the default key's digest, the tree leaf and the padding rows' digest as parameters, so that
the kernel derives the key once. -/
def checkPublicP (kh : String) (tl : ByteArray → ByteArray) (zr : Port → ByteArray → ByteArray) (c : Circuit)
    (pub : Public) : V Unit := do
  let fv ← pub.frameV3
  if (← J.str fv "frame" "public file") != "frame-v3-sha512"
      || (← J.str fv "row_key_sha512" "public file") != kh then
    throw "the instance file's rows are not frame-v3-sha512 hm96 leaves under the default key"
  let np := c.ports.size
  let (n, bcs, _) := pub.population.getD (pub.n, pub.digests, pub.outputs)
  if let .ok d := pub.header.getObjVal? "unit_draw" then
    let u ← Draw.UnitSample.ofJson d
    if (← J.nat pub.header "instances" "public file") != u.proved.size || pub.n != u.proved.size then
      throw "U3: the statement's instances are not the drawn units and their closure"
  let H := Sha512.hash
  for p in [0:np] do
    let port := c.ports[p]!
    let dom ← pub.fv3Bytes "domain_ids" port.name
    let schema := if port.segs.isSome then HmRow.ROW_SCHEMA_SEG else if port.v2 then HmRow.ROW_SCHEMA_V2 else HmRow.ROW_SCHEMA
    if (← J.str (← J.get fv "schemas" "public file") port.name "public file") != schema then
      throw s!"row {port.name}: schema is not {schema}"
    let (count, row) : Nat × (Nat → Nat) := match pub.tables with
      | some t => (t.counts[p]!, fun r => t.starts[p]! + r)
      | none => (n, fun i => i * np + p)
    let leaves := (Array.range count).map fun r => FV3.leaf dom r schema (tl (bcs.getD (row r) ByteArray.empty)) H
    if FV3.root dom leaves H != (← pub.fv3Bytes "roots" port.name) then
      throw s!"row {port.name}: the rows' b || c do not hash to the header's frame-v3-sha512 root"
    if zr port (HmOut.dummyRow c p) != c.dummyDigests.getD p ByteArray.empty then
      throw s!"the pinned dummy b || c of row {port.name} is not the padding instance's row under a zero salt"

theorem checkPublic_eqP (c : Circuit) (pub : Public) : HmOut.checkPublic c pub =
    checkPublicP (hexOf (Sha512.hash Hm96.Default512.key)) Hm96.Default512.treeLeaf HmOut.rowBcZeroSalt c pub := rfl

theorem zeroSalt_eq : HmOut.rowBcZeroSalt = fun p row =>
    let bytes := row.extract 0 p.bytes ++ ByteArray.mk (Array.replicate (p.bytes - row.size) 0)
    (if p.segs.isSome then HmRow.segDigest p.bits bytes else Sha512.hash (HmRow.prefixOf p ++ bytes)) ++ SD := by
  funext p row; unfold HmOut.rowBcZeroSalt; rw [sd_eq]

fwd_def pubD drawn_pop (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 : String)
    (hdD : canonUtf8 (hdrD (hexOf H) (hexOf K)) = .ok s5) :
    HmIn.drawn (circ ls lh H K A B A' B' s1) {} (pop ls lh H K A B A' B' s1 s3 s4) (_root_.Flock.norm sampleH) by
  [hdD]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.parse, HmRow.classOf, HmRow.loadPublic]
  shallow [metaS]

theorem checkPublic_pub (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 : String) :
    HmOut.checkPublic (circ ls lh H K A B A' B' s1) (pubD ls lh H K A B A' B' s1 s3 s4 s5) = .ok () := by
  rw [checkPublic_eqP, keyHex_eq, tl_eq, zeroSalt_eq]
  kernel_rfl'

/-! ## The statement -/

/-- The verifier's program: a descriptor of one primitive Definition, `copy16`. -/
def programH : ByteArray :=
  "{\"callees\":[],\"definitions\":{\"copy16\":{\"form\":\"primitive\"}},\"root\":\"copy16\",\"schema\":\"verity-ir/descriptor/v2\"}".toUTF8

fwd_def stH setup_stH (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String)
    (hin : HmIn.loadPublic tM (circ ls lh H K A B A' B' s1) {} (pubH (hexOf H) (hexOf K)) =
      .ok (pop ls lh H K A B A' B' s1 s3 s4))
    (hdr : HmIn.drawn (circ ls lh H K A B A' B' s1) {} (pop ls lh H K A B A' B' s1 s3 s4) (_root_.Flock.norm sampleH) =
      .ok (pubD ls lh H K A B A' B' s1 s3 s4 s5))
    (hid : canonUtf8 tM.identity = .ok s6) (hhello : ∀ σ m, helloOf tM σ m coinsH = .ok (hello σ m)) :
    Stmt.setupHiddenBy TemplateQuery.Desc.parse Program.decode (.ok (circ ls lh H K A B A' B' s1)) tM
      (pubH (hexOf H) (hexOf K)) coinsH (some (_root_.Flock.norm sampleH)) none (some programH) none by
  [inputs_circ ls lh H K A B A' B' s1, hin, hdr, checkPublic_pub ls lh H K A B A' B' s1 s3 s4 s5, delta_in, bne_self, hid,
    hhello, unit_eq]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.parse, HmRow.classOf, HmIn.loadPublic, HmIn.drawn, HmOut.checkPublic, HmIn.delta, dA, dB]
  shallow [metaS]

section statement

variable (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
  (hello : ByteArray → Nat → String)

theorem c_stH : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).c = circ ls lh H K A B A' B' s1 := by kernel_rfl'
theorem pub_stH : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).pub = pubD ls lh H K A B A' B' s1 s3 s4 s5 := by
  kernel_rfl'
theorem pin_stH : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).pin = PINH := by kernel_rfl'
theorem m_stH : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).m = 25 := by kernel_rfl'

theorem delta_stH : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).da.toList = Rows.deltaOf copiesH ∧
    (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).db.toList = Rows.deltaOf copiesH := by
  have ha : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).da =
      dA (circ ls lh H K A B A' B' s1) (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).pin := rfl
  have hb : (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).db =
      dB (circ ls lh H K A B A' B' s1) (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello).pin := rfl
  rw [ha, hb, pin_stH]
  exact delta_circ ls lh H K A B A' B' s1

/-- **The statement has the shape masking needs**: `m = 25`, a mask slot of `2^14` bits, and Δ and the regions apart
from it. -/
theorem shapeOk_stH : Zk.shapeOk (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) = .ok () := by
  obtain ⟨ha, hb⟩ := delta_stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello
  unfold Zk.shapeOk Zk.maskFree
  simp only [← Array.all_toList, ha, hb]
  kernel_rfl'

end statement

fwd_def tabH setup_tabH (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String)
    (hst : Stmt.setupHiddenBy TemplateQuery.Desc.parse Program.decode (.ok (circ ls lh H K A B A' B' s1)) tM
      (pubH (hexOf H) (hexOf K)) coinsH (some (_root_.Flock.norm sampleH)) none (some programH) none =
        .ok (stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello)) :
    Stmt.setupTablesBy TemplateQuery.Desc.parse Program.decode (.ok (circ ls lh H K A B A' B' s1)) tM (bytesH ls lh)
      (pubH (hexOf H) (hexOf K)) coinsH 1 [] (some (_root_.Flock.norm sampleH)) none (some programH) none none none none by
  [hst]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.parse, HmRow.classOf, HmRow.loadPublic, HmOut.checkPublic, HmIn.delta, dA, dB, Stmt.setupHiddenBy,
    HmOut.parseCommit]
  shallow [metaS]

/-- **`verify`'s setup and its checks accept**, on the parsed circuit. -/
theorem setup_refusals (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 s5 s6 : String)
    (hello : ByteArray → Nat → String)
    (htab : Stmt.setupTablesBy TemplateQuery.Desc.parse Program.decode (.ok (circ ls lh H K A B A' B' s1)) tM
      (bytesH ls lh) (pubH (hexOf H) (hexOf K)) coinsH 1 [] (some (_root_.Flock.norm sampleH)) none (some programH) none
      none none none = .ok (tabH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello)) :
    Refusals.setup TemplateQuery.Desc.parse Program.decode true false (.ok (circ ls lh H K A B A' B' s1)) tM
      (bytesH ls lh) (pubH (hexOf H) (hexOf K)) .empty coinsH [] 1 (some (_root_.Flock.norm sampleH)) none
      (some programH) none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ()) =
        .ok (tabH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello) := by
  fwd_walk [htab, forIn_one, forM_one, shapeOk_stH ls lh H K A B A' B' s1 s3 s4 s5 s6 hello]
    block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
      HmRow.parse, HmRow.classOf, HmRow.loadPublic, HmOut.checkPublic, HmIn.delta, dA, dB, Stmt.setupHiddenBy,
      Stmt.setupTablesBy, HmOut.parseCommit, Zk.shapeOk] shallow [metaS]

end FlockArgument.Witness.Copy16
