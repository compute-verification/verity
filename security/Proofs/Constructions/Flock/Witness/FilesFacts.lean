module

public import Proofs.Constructions.Flock.Witness.PublicFile
public import constructions.Flock.Masked
public import Proofs.Flock.SessionLoop.Concrete.Stmt

/-!
# The setup's hypotheses hold at the verifier's own two nets

`files_of`: `Files` at `HmNets.shaLaid ()` and `HmNets.hmLaid ()`, given that the two nets build (`FixedNetsBuild`). The
circuit's class is a SHA-512 digest (`classOf_bytesH`), each canonical form exists because each value holds only integers
(`IntJ`), and the file's META states the served statement's leaf scheme (`leafScheme_canon`).
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Properties.Flock.Nets (sparseOf FixedNetsBuild)
open Lean (Json)

/-- The units entry the verifier computes, at class `k`. -/
def unitsE (k : String) : Json := Json.mkObj ([("vus_per_block", Lean.toJson (1 : Nat)),
  ("units_per_vu", Lean.toJson (1 : Nat)), ("indices", Json.arr #[Lean.toJson (0 : Nat)]),
  ("blocks", Json.arr #[Json.arr #[Lean.toJson (0 : Nat)]])] ++ [("classes", Json.arr #[.str k])])

/-- The drawn statement's header: the population's, with the sample, its counts and the drawn unit's entry. -/
def hdrD (s k : String) : Json :=
  (((hdrH s k).setObjVal! "unit_draw" (_root_.Flock.norm sampleH)).setObjVal! "instances" (Lean.toJson (1 : Nat))
    |>.setObjVal! "population" (Lean.toJson (1 : Nat))).setObjVal! "units" (unitsE k)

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

/-! ## The circuit file's first two lines -/

/-- The file's lines past META. -/
def restH (ls lh : HmNets.Laid) : ByteArray := (joinNl (restLs ls lh)).toByteArray

theorem bytesH_split (ls lh : HmNets.Laid) : bytesH ls lh =
    ("flock-circuit " ++ "copy16").toByteArray ++ ("\n".toByteArray ++ (("META " ++ metaS).toByteArray ++
      ("\n".toByteArray ++ restH ls lh))) := by
  simp only [bytesH, linesH, fileLs, restLs, restH, joinNl, List.cons_append, List.nil_append, List.append_assoc,
    List.map_cons, String.join_cons, String.toUTF8_eq_toByteArray, String.toByteArray_append, ByteArray.append_assoc]

theorem metaH_noTen : (10 : UInt8) ∉ ("META " ++ metaS).toByteArray.data.toList := by
  rw [String.toByteArray_append, ByteArray.data_append, Array.toList_append, List.mem_append, not_or]
  refine ⟨by decide +kernel, ?_⟩
  have h := utf8_noTen metaH (by have := noNl_metaS; unfold NoNl metaS at this; rwa [String.toList_ofList] at this)
  rwa [String.toUTF8_eq_toByteArray] at h

theorem mask_mjH : (mjH.getObjValAs? Nat "mask_log").toOption.getD 14 = 14 := by decide +kernel

/-- **The file's mask slot has `2^14` bits**, so the masked session's tags are `tM`. -/
theorem maskLog_bytesH (ls lh : HmNets.Laid) : Zk.maskLogOf (bytesH ls lh) = 14 := by
  rw [bytesH_split, maskLog_of _ _ _ first_noTen metaH_noTen (by rw [dropH]; exact parseH)]
  exact mask_mjH

/-! ## The class -/

/-- META without its bindings, as the class hashes it. -/
def metaBare : Json := match mjH with
  | .obj kvs => Json.mkObj (kvs.toArray.filter (fun kv => !HmRow.BINDING_KEYS.contains kv.1)).toList
  | j => j

theorem isEmpty_of_size {b : ByteArray} (h : b.size = 64) : b.isEmpty = false := by
  unfold ByteArray.isEmpty; rw [h]; rfl

/-- **The circuit's class is a SHA-512 digest.** -/
theorem classOf_bytesH (ls lh : HmNets.Laid) :
    ∃ m, HmRow.classOf (bytesH ls lh) "flock-circuit copy16" mjH = .ok (Sha512.hash m) := by
  have h1 : findByte (bytesH ls lh) 10 = some ("flock-circuit " ++ "copy16").toByteArray.size := by
    rw [bytesH_split]
    exact findByte_nl _ _ 0 (Nat.zero_le _) (by rw [List.drop_zero]; exact first_noTen)
  have h2 : findByte (bytesH ls lh) 10 (("flock-circuit " ++ "copy16").toByteArray.size + 1) =
      some (("flock-circuit " ++ "copy16").toByteArray ++ "\n".toByteArray ++ ("META " ++ metaS).toByteArray).size := by
    have hc : bytesH ls lh = (("flock-circuit " ++ "copy16").toByteArray ++ "\n".toByteArray ++
        ("META " ++ metaS).toByteArray) ++ ("\n".toByteArray ++ restH ls lh) := by
      rw [bytesH_split]; simp only [ByteArray.append_assoc]
    rw [hc]
    refine findByte_nl _ _ _ (by rw [ByteArray.size_append, ByteArray.size_append, nl_size]; omega) ?_
    rw [ByteArray.data_append, ByteArray.data_append, Array.toList_append, Array.toList_append, nl_data,
      List.drop_left' (by rw [List.length_append, Array.length_toList]; rfl)]
    exact metaH_noTen
  have hm : canonUtf8 metaBare = .ok ((canonUtf8 metaBare).toOption.getD "") := canonUtf8_eq (by decide +kernel)
  unfold HmRow.classOf
  rw [h1]
  dsimp only
  rw [h2]
  dsimp only
  exact ⟨_, (congrArg (· >>= _) hm).trans rfl⟩

/-! ## Canonical forms -/

theorem scheme_lit : pinH = Json.mkObj [("id", .str "hm96-sha512/v1"), ("inner", .str "sha512 column digest"),
    ("salt_bytes", Lean.toJson (192 : Nat)),
    ("salt_source", .str "os bytes (getrandom), 192 per leaf, each tree's read once, never reused or stored"),
    ("key", .str "default_key, a statement constant for every tree"), ("key_sha512", .str KH)] := by
  have h : pinH = Tags.leafSchemeHm96Os := by kernel_rfl'
  rw [h]
  unfold Tags.leafSchemeHm96Os
  rw [keyHex_eq]
  rfl

/-- The served leaf scheme's canonical text. -/
def s1H : String := (canon pinH).toOption.getD ""

theorem hc2H : canon pinH = .ok s1H := canon_eq (j := pinH) (by decide +kernel)

/-- **META's `leaf_scheme` is the served one**, in canonical form. -/
theorem leafScheme_canon : canon lsH = .ok s1H := by
  have h1 : lsH = .obj (objM lsH) := by kernel_rfl'
  have h2 : pinH = .obj (objM pinH) := by rw [scheme_lit]; kernel_rfl'
  have h3 : (objM lsH).toArray = (objM pinH).toArray := by rw [scheme_lit]; kernel_rfl'
  rw [h1, canon_obj_congr h3, ← h2]
  exact hc2H

theorem unitsEntry_circ (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String)
    (hK : K.isEmpty = false) : HmRow.unitsEntry (circ0 ls lh H K A B A' B' s1) #[0] = unitsE (hexOf K) := by
  have hc : (circ0 ls lh H K A B A' B' s1).classSha = K := by kernel_rfl'
  unfold HmRow.unitsEntry
  dsimp only
  rw [hc, hK]
  kernel_rfl'

/-- The units entry's canonical text. -/
def s3H (K : ByteArray) : String := (canon (unitsH (hexOf K))).toOption.getD ""

theorem hu1H (K : ByteArray) : canon (unitsH (hexOf K)) = .ok (s3H K) := canon_eq (by kernel_rfl')

theorem units_canon (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String)
    (hK : K.isEmpty = false) : canon (HmRow.unitsEntry (circ0 ls lh H K A B A' B' s1) #[0]) = .ok (s3H K) := by
  have h1 : unitsE (hexOf K) = .obj (objM (unitsE (hexOf K))) := by kernel_rfl'
  have h2 : unitsH (hexOf K) = .obj (objM (unitsH (hexOf K))) := by kernel_rfl'
  have h3 : (objM (unitsE (hexOf K))).toArray = (objM (unitsH (hexOf K))).toArray := by kernel_rfl'
  rw [unitsEntry_circ ls lh H K A B A' B' s1 hK, h1, canon_obj_congr h3, ← h2]
  exact hu1H K

/-- The two headers' and the identity's canonical texts, and `Hello`. -/
def s4H (H K : ByteArray) : String := (canonUtf8 (hdrH (hexOf H) (hexOf K))).toOption.getD ""
def s5H (H K : ByteArray) : String := (canonUtf8 (hdrD (hexOf H) (hexOf K))).toOption.getD ""
def s6H : String := (canonUtf8 tM.identity).toOption.getD ""
def helloH (σ : ByteArray) (m : Nat) : String := (helloOf tM σ m coinsH).toOption.getD ""

theorem intJ_hdrH (s k : String) : IntJ (hdrH s k) = true := by kernel_rfl'
theorem intJ_hdrD (s k : String) : IntJ (hdrD s k) = true := by kernel_rfl'

theorem hello_ok (σ : ByteArray) (m : Nat) : helloOf tM σ m coinsH = .ok (helloH σ m) :=
  ok_of_isOk _ (canon_ok _ _ (Nat.lt_succ_self _) (by kernel_rfl'))

/-! ## At the verifier's nets -/

/-- **The files**: the circuit file at the verifier's two nets, its digest and class, and the public file. -/
def fileC : ByteArray := bytesH (HmNets.shaLaid ()) (HmNets.hmLaid ())
def digestC : ByteArray := Sha512.hash fileC
def classC : ByteArray := (HmRow.classOf fileC "flock-circuit copy16" mjH).toOption.getD ByteArray.empty

theorem classC_eq : HmRow.classOf fileC "flock-circuit copy16" mjH = .ok classC ∧ classC.isEmpty = false := by
  obtain ⟨m, hm⟩ := classOf_bytesH (HmNets.shaLaid ()) (HmNets.hmLaid ())
  have h : HmRow.classOf fileC "flock-circuit copy16" mjH = .ok (Sha512.hash m) := hm
  have hc : classC = Sha512.hash m := by unfold classC; rw [h]; rfl
  exact ⟨by rw [hc]; exact h, by rw [hc]; exact isEmpty_of_size (hash_size m)⟩

theorem files_of (hn : FixedNetsBuild) :
    Files (HmNets.shaLaid ()) (HmNets.hmLaid ()) digestC classC (sparseOf (HmNets.shaLaid ()).ra)
      (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb) s1H
      (s3H classC) (s4H digestC classC) (s5H digestC classC) s6H helloH :=
  have hp := FlockDeploy.fixedNets_parse hn
  { hH := rfl
    hK := classC_eq.1
    hKe := classC_eq.2
    hls := FlockDeploy.sha_lines hn
    hlh := FlockDeploy.hm_lines hn
    hps := hp.1.2
    hph := hp.2.2
    hc1 := leafScheme_canon
    hc2 := hc2H
    hck := fun c h1 h2 => check_of hp.1.1 hp.2.1 c h1 h2
    hu1 := hu1H _
    hu2 := units_canon _ _ _ _ _ _ _ _ _ classC_eq.2
    hd := canonUtf8_eq (intJ_hdrH _ _)
    hdD := canonUtf8_eq (intJ_hdrD _ _)
    hid := canonUtf8_eq (by decide +kernel)
    hhello := hello_ok }

/-! ## One constant for the files' data

The kernel reduces `Nat` arithmetic on numerals only in a term with no free variable, so a check that computes columns is
stated at closed data. `argsO` is `argsC` behind a constant the kernel can't unfold, so that no check builds a net or
hashes the file; what holds at `argsO` holds at `argsC` by `argsO.2`. -/

/-- The data the setup's theorems read. -/
structure Args where
  ls : HmNets.Laid
  lh : HmNets.Laid
  H : ByteArray
  K : ByteArray
  A : Sparse
  B : Sparse
  A' : Sparse
  B' : Sparse
  s1 : String
  s3 : String
  s4 : String
  s5 : String
  s6 : String
  hello : ByteArray → Nat → String

/-- The data at the verifier's two nets. -/
noncomputable def argsC : Args :=
  ⟨HmNets.shaLaid (), HmNets.hmLaid (), digestC, classC, sparseOf (HmNets.shaLaid ()).ra, sparseOf (HmNets.shaLaid ()).rb,
    sparseOf (HmNets.hmLaid ()).ra, sparseOf (HmNets.hmLaid ()).rb, s1H, s3H classC, s4H digestC classC,
    s5H digestC classC, s6H, helloH⟩

noncomputable opaque argsO : {a : Args // a = argsC} := ⟨argsC, rfl⟩

/-- `Files` at the data `a`. -/
abbrev FilesAt (a : Args) : Prop :=
  Files a.ls a.lh a.H a.K a.A a.B a.A' a.B' a.s1 a.s3 a.s4 a.s5 a.s6 a.hello

theorem filesO (hn : FixedNetsBuild) : FilesAt argsO.1 := argsO.2.symm ▸ (files_of hn : FilesAt argsC)

noncomputable abbrev lsO := argsO.1.ls
noncomputable abbrev lhO := argsO.1.lh
noncomputable abbrev HO := argsO.1.H
noncomputable abbrev KO := argsO.1.K
noncomputable abbrev AO := argsO.1.A
noncomputable abbrev BO := argsO.1.B
noncomputable abbrev AO' := argsO.1.A'
noncomputable abbrev BO' := argsO.1.B'
noncomputable abbrev s1O := argsO.1.s1
noncomputable abbrev s3O := argsO.1.s3
noncomputable abbrev s4O := argsO.1.s4
noncomputable abbrev s5O := argsO.1.s5
noncomputable abbrev s6O := argsO.1.s6
noncomputable abbrev helloO := argsO.1.hello

/-- The parsed circuit, the public file and its population at `argsO`. -/
scoped notation "cirO" => circ lsO lhO HO KO AO BO AO' BO' s1O
scoped notation "pubO" => pubH (hexOf HO) (hexOf KO)
scoped notation "popO" => pop lsO lhO HO KO AO BO AO' BO' s1O s3O s4O

end FlockArgument.Witness.Copy16
