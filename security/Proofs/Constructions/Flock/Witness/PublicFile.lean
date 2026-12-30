module

public import Proofs.Constructions.Flock.Witness.CircuitFile

/-!
# The public file of the committed-output circuit, and what the verifier loads of it

`pubH` is the header `hdrH` (the circuit file's SHA-512, its class, the `frame-v3-sha512` roots of the two rows and the
units entry), printed by `printJson`, then a newline and the two rows' digests `b ‖ c`, both the zero row's under a zero
salt. It holds no output word: the output is the second row's commitment. The circuit's digest and class are parameters,
so no term here hashes the circuit file.

`load_pop` is `HmRow.loadPublic` on it, the population. The drawn unit's statement at the sample `sampleH` is
`SetupPublic.lean`'s.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the load and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open FlockSoundness.Discharge.Recursion.ZkServerJson (parse_printJson)
open Lean (Json)

/-! ## The header -/

/-- The two rows' published domains: 64 zero bytes for `x`, 64 one bytes for `out`. -/
def ID0 : String := String.ofList (List.replicate 128 '0')
def ID1 : String := String.ofList ((List.replicate 64 ['0', '1']).flatten)

/-- The root of a tree of one row, the zero row's commitment under a zero salt, at the domain `d`. -/
def rootAt (d : ByteArray) : ByteArray :=
  FV3.root d #[Registered.leafAs HmRow.ROW_SCHEMA d 0 (Hm96.Default512.treeLeaf BC)] Sha512.hash

/-- The two rows' published domains, as bytes. -/
def IB0 : ByteArray := ⟨Array.replicate 64 0⟩
def IB1 : ByteArray := ⟨Array.replicate 64 1⟩

/-- The two rows' published roots, tied to `rootAt` by `pub0` and `pub1`. -/
def RT0 : String := hex% (rootAt IB0)
def RT1 : String := hex% (rootAt IB1)

def fv3H : Json := Json.mkObj [("domain_ids", Json.mkObj [("out", .str ID1), ("x", .str ID0)]),
  ("frame", .str "frame-v3-sha512"), ("roots", Json.mkObj [("out", .str RT1), ("x", .str RT0)]),
  ("row_key_sha512", .str KH),
  ("schemas", Json.mkObj [("out", .str "hm96-sha512/row/v1"), ("x", .str "hm96-sha512/row/v1")])]

/-- The units entry: one unit in one block, of class `k`. -/
def unitsH (k : String) : Json := Json.mkObj [("blocks", .arr #[.arr #[jn 0]]), ("classes", .arr #[.str k]),
  ("indices", .arr #[jn 0]), ("units_per_vu", jn 1), ("vus_per_block", jn 1)]

/-- The public header, at the circuit's digest `s` and class `k`. -/
def hdrH (s k : String) : Json := Json.mkObj [("circuit_sha512", .str s), ("format", .str "flock-circuit-inputs"),
  ("frame_v3", fv3H), ("instances", jn 1), ("rows", .bool false), ("statement", .str "verity/flock-circuit"),
  ("units", unitsH k)]

def bodyH : ByteArray := BC ++ BC
def tailH : ByteArray := "\n".toUTF8 ++ bodyH

/-- The public file. -/
def pubH (s k : String) : ByteArray := (printJson (hdrH s k)).toUTF8 ++ tailH

theorem unitsH_obj (k : String) : unitsH k = .obj ⟨⟨objT (unitsH k)⟩⟩ := by kernel_rfl'
theorem unitsH_model (k : String) : (objT (unitsH k)).toListModel =
    [⟨"blocks", .arr #[.arr #[jn 0]]⟩, ⟨"classes", .arr #[.str k]⟩, ⟨"indices", .arr #[jn 0]⟩, ⟨"units_per_vu", jn 1⟩,
      ⟨"vus_per_block", jn 1⟩] := by kernel_rfl'
theorem unitsH_asc (k : String) : ascending (objT (unitsH k)) = true := by kernel_rfl'

theorem unitsH_plain (k : String) (hk : plainStr k = true) : plain (unitsH k) = true := by
  rw [unitsH_obj]
  refine plain_obj_of (unitsH_model k) (unitsH_asc k) ?_
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;>
    simp [plain, plainList, plainStr, String.all_bool_eq, jn, hk] <;>
    simpa [plainStr, String.all_bool_eq] using hk

/-- A literal's characters are printable. -/
macro "plit" : tactic => `(tactic| first
  | simp [plain, plainList, plainStr, String.all_bool_eq, jn, ID0, ID1, RT0, RT1, KH, String.toList_ofList]
  | (simp only [plainStr, String.all_bool_eq, ID0, ID1, String.toList_ofList]; decide))

theorem fv3H_obj : fv3H = .obj ⟨⟨objT fv3H⟩⟩ := by kernel_rfl'
theorem fv3H_model : (objT fv3H).toListModel =
    [⟨"domain_ids", Json.mkObj [("out", .str ID1), ("x", .str ID0)]⟩, ⟨"frame", .str "frame-v3-sha512"⟩,
     ⟨"roots", Json.mkObj [("out", .str RT1), ("x", .str RT0)]⟩, ⟨"row_key_sha512", .str KH⟩,
     ⟨"schemas", Json.mkObj [("out", .str "hm96-sha512/row/v1"), ("x", .str "hm96-sha512/row/v1")]⟩] := by
  kernel_rfl'
theorem fv3H_asc : ascending (objT fv3H) = true := by kernel_rfl'

theorem fv3H_plain : plain fv3H = true := by
  rw [fv3H_obj]
  refine plain_obj_of fv3H_model fv3H_asc ?_
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  exact ⟨⟨by plit, obj2_plain (by plit) (by plit)⟩, ⟨by plit, by plit⟩, ⟨by plit, obj2_plain (by plit) (by plit)⟩,
    ⟨by plit, by plit⟩, ⟨by plit, obj2_plain (by plit) (by plit)⟩⟩

theorem hdrH_obj (s k : String) : hdrH s k = .obj ⟨⟨objT (hdrH s k)⟩⟩ := by kernel_rfl'
theorem hdrH_model (s k : String) : (objT (hdrH s k)).toListModel =
    [⟨"circuit_sha512", .str s⟩, ⟨"format", .str "flock-circuit-inputs"⟩, ⟨"frame_v3", fv3H⟩, ⟨"instances", jn 1⟩,
     ⟨"rows", .bool false⟩, ⟨"statement", .str "verity/flock-circuit"⟩, ⟨"units", unitsH k⟩] := by kernel_rfl'
theorem hdrH_asc (s k : String) : ascending (objT (hdrH s k)) = true := by kernel_rfl'

theorem hdrH_plain (s k : String) (hs : plainStr s = true) (hk : plainStr k = true) : plain (hdrH s k) = true := by
  rw [hdrH_obj]
  refine plain_obj_of (hdrH_model s k) (hdrH_asc s k) ?_
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  refine ⟨⟨by plit, hs⟩, ⟨by plit, by plit⟩, ⟨by plit, fv3H_plain⟩, ⟨by plit, by plit⟩, ⟨by plit, by plit⟩,
    ⟨by plit, by plit⟩, ⟨by plit, unitsH_plain k hk⟩⟩

/-! ## The header's text reads back -/

section text

variable (a b : ByteArray)

theorem plain_ab : plain (hdrH (hexOf a) (hexOf b)) = true := hdrH_plain _ _ (plainStr_hexOf a) (plainStr_hexOf b)

theorem P1 : findByte (pubH (hexOf a) (hexOf b)) 10 = some (printJson (hdrH (hexOf a) (hexOf b))).toUTF8.size := by
  have h10 : (10 : UInt8) ∉ (printJson (hdrH (hexOf a) (hexOf b))).toUTF8.data.toList :=
    utf8_noTen _ (noNl _ (plain_ab a b))
  have h := findByte_nl (printJson (hdrH (hexOf a) (hexOf b))).toUTF8 bodyH 0 (Nat.zero_le _)
    (by rw [List.drop_zero]; exact h10)
  exact h

theorem P2 : (pubH (hexOf a) (hexOf b)).extract 0 (printJson (hdrH (hexOf a) (hexOf b))).toUTF8.size =
    (printJson (hdrH (hexOf a) (hexOf b))).toUTF8 := ByteArray.extract_append_eq_left rfl

theorem jn_hdrH (s k : String) : FlockSoundness.Discharge.Recursion.ZkServerJson.norm (hdrH s k) = hdrH s k := by
  kernel_rfl'
theorem norm_hdrH (s k : String) : _root_.Flock.norm (hdrH s k) = hdrH s k := by kernel_rfl'

theorem P4 : JsonParse.parse (printJson (hdrH (hexOf a) (hexOf b))) = .ok (hdrH (hexOf a) (hexOf b)) := by
  rw [parse_printJson (plain_ab a b), jn_hdrH]

theorem P5 : (pubH (hexOf a) (hexOf b)).extract ((printJson (hdrH (hexOf a) (hexOf b))).toUTF8.size + 1)
    (pubH (hexOf a) (hexOf b)).size = bodyH := by
  rw [pubH, tailH, ← ByteArray.append_assoc]
  exact ByteArray.extract_append_eq_right (by rw [ByteArray.size_append]; rfl) ByteArray.size_append

end text

theorem any_bne_self (s : String) : (#[s] : Array String).any (· != s) = false := by simp

/-! ## The population and the drawn unit -/

/-- The sample: the one unit of a population of one, drawn as a subset. -/
def sampleH : Json := Json.mkObj [("k", jn 1), ("law", .str "subset"), ("population", jn 1), ("units", .arr #[jn 0])]

/-- The circuit without output words, on which a hidden-output statement's public file is read. -/
noncomputable abbrev circ0 (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String) : Circuit :=
  { circ ls lh H K A B A' B' s1 with outPorts := #[] }

theorem circ0_sha (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String) :
    (circ0 ls lh H K A B A' B' s1).sha = H := rfl
theorem circ0_class (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String) :
    (circ0 ls lh H K A B A' B' s1).classSha = K := rfl

theorem cls_one (k : String) : (((Array.emptyWithCapacity #[Json.str k].size).push k).size != 1 ||
    ((Array.emptyWithCapacity #[Json.str k].size).push k).any fun x => x != k) = false := by
  simp [Array.emptyWithCapacity]

fwd_def pop load_pop (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 s3 s4 : String)
    (hKe : K.isEmpty = false)
    (hu1 : canon (unitsH (hexOf K)) = .ok s3)
    (hu2 : canon (HmRow.unitsEntry (circ0 ls lh H K A B A' B' s1) #[0]) = .ok s3)
    (hd : canonUtf8 (hdrH (hexOf H) (hexOf K)) = .ok s4) :
    HmRow.loadPublic tM (circ0 ls lh H K A B A' B' s1) (pubH (hexOf H) (hexOf K)) by
  [circ0_sha, circ0_class, cls_one, P1 H K, P2 H K, fromUTF8?_toUTF8, P4 H K, P5 H K, norm_hdrH, bne_self, any_bne_self, hKe, hu1, hu2, hd]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.parse, HmRow.classOf]
  shallow [metaS]

end FlockArgument.Witness.Copy16
