module

public import Circuits.Program
import Batteries.Tactic.OpenPrivate
import Proofs.Flock.SessionLoop.Concrete.Fwd
import Std.Data.HashMap.Lemmas
import Std.Data.HashSet.Lemmas
import Std.Data.String.ToNat
import Base.Canon
import Base.JsonParse
import all Init.Data.Array.QSort.Basic
import all Init.Data.String.Defs
import all Init.Data.String.Basic
import all Lean.Data.Json.Basic
import all Init.Data.Ord.String
import all Init.Data.Array.Basic
import all Init.Data.Array.DecidableEq
import all Init.Data.List.Control
import all Init.Data.Range.Basic
import all Init.Data.Int.Repr
import all Init.Data.Repr
import all Lean.Data.Json.FromToJson.Basic
import all Std.Data.TreeMap.Raw.Basic
import all Std.Data.DTreeMap.Raw.Basic
import all Std.Data.DTreeMap.Internal.Operations
import all Std.Data.DTreeMap.Internal.Queries
import all Std.Data.DTreeMap.Internal.Balancing
import all Std.Data.DTreeMap.Internal.Def
import all Init.Data.Ord.Basic
import all Init.Data.String.TakeDrop
import all Init.Data.String.Slice
import all Init.Data.String.Pattern.Basic
import all Init.Data.String.Pattern.String
import all Init.Data.String.Pattern.Char
import all Init.Data.String.Pattern.Pred
import all Init.Data.String.Subslice
import all Init.Data.String.Search
import all Init.Data.String.Iterate
import all Init.Data.String.Decode
import all Init.Data.String.PosRaw
import all Init.Data.String.FindPos
import all Init.Data.String.Termination
import all Init.Data.String.ToSlice
import all Init.Data.String.Bootstrap
import all Init.Data.String.Iter
import all Init.Data.String.Iterator
import all Init.Data.String.Substring
import all Init.Data.String.Modify
import all Init.Data.String.Extra
import all Init.Data.String.Legacy

import all Proofs.Properties.InferenceOnly.DecodeEmpty
import Proofs.Core.QSort
import all Init.Data.Stream
import all Init.Data.Array.Subarray

/-!
# A Program of one gate, decoded in the kernel

`decode_one`: the decoder reads `programOne`'s bytes as `progOne`, a root that holds one constant bit. The walk is the
one of `decode_empty`, a Definition at a time: each `walk_def` proves a call, and the lemma after it states the call's
value as a rule for the next walk.
-/

namespace Flock.Program.Closed

open Lean (Json JsonNumber)
open private DecState DecState.mk Desc Desc.mk getDef from Circuits.Descriptor

local macro "chars% " s:str : term => do
  `([$((s.getString.toList.map fun c => Lean.Syntax.mkCharLit c).toArray),*])

@[expose] public def oneChars : List Char := chars%
   "{\"annotations\":{},\"boolean\":{},\"callees\":[\"Const1[0x0]_v1\"],\"definitions\":{\"Const1[0x0]_v1\":\
    {\"form\":\"primitive\",\"id\":\"Const1[0x0]_v1\",\"params\":[],\"ret\":[\"Value\",1]},\"Root_v1\":{\"binding\
    s\":{},\"body\":{\"nodes\":[{\"args\":[],\"fn\":0,\"form\":\"primitive\",\"out\":0}],\"params\":[],\"ret\":{\"af\
    fine\":[\"n\",0,0,1]},\"ret_type\":[\"Value\",1]},\"form\":\"composite\",\"id\":\"Root_v1\"}},\"program_fn\":\
    \"Root_v1\",\"root\":\"Root_v1\",\"schema\":\"verity-ir/descriptor/v2\",\"types\":[[\"Value\",1]]}"

@[expose] public def programOne : String := String.ofList oneChars

def jO : Json := (JsonParse.parseList oneChars).toOption.getD .null

theorem parseList_one : JsonParse.parseList oneChars = .ok jO := by kernel_rfl'

theorem parse_one : JsonParse.parse programOne = .ok jO := by
  rw [JsonParse.parse_eq, programOne, String.toList_ofList]; exact parseList_one

def constE : Json :=
  ((jO.getObjVal? "definitions").toOption.bind fun d => (d.getObjVal? "Const1[0x0]_v1").toOption).getD .null
def rootO : Json :=
  ((jO.getObjVal? "definitions").toOption.bind fun d => (d.getObjVal? "Root_v1").toOption).getD .null

def valueJ : Json := .arr #[.str "Value", .num (JsonNumber.fromInt 1)]

theorem ofJson_value (j : Json) (h : j = valueJ) : Ty.ofJson j = .ok (.value 1) := by
  subst h; rw [valueJ, Ty.ofJson]; kernel_rfl'

theorem types_rule (xs : Array Json) (h : xs = #[valueJ]) : xs.mapM Ty.ofJson = .ok #[.value 1] := by
  subst h
  rw [Array.mapM_eq_mapM_toList]
  simp only [List.mapM_cons, List.mapM_nil, ofJson_value _ rfl]
  rfl

theorem leaves_value (t : Ty) (h : t = .value 1) : t.leaves = 1 := by subst h; rw [Ty.leaves]

public abbrev C : String := "Const1[0x0]_v1"
public abbrev R : String := "Root_v1"
public abbrev IX : Std.HashMap String Nat := ((∅ : Std.HashMap String Nat).insert C 0).insert R 1
abbrev DD : Std.HashMap String Json := ((∅ : Std.HashMap String Json).insert C constE).insert R rootO

theorem dd_root (m : Std.HashMap String Json) (hm : m = DD) (k : String) (hk : k = R) : m[k]? = some rootO := by
  subst hm hk; exact Std.HashMap.getElem?_insert_self
theorem dd_const (m : Std.HashMap String Json) (hm : m = DD) (k : String) (hk : k = C) : m[k]? = some constE := by
  subst hm hk; rw [DD, Std.HashMap.getElem?_insert]; simp [C, R]
theorem dd_has (m : Std.HashMap String Json) (hm : m = DD) (k : String) (hk : k = C) : m.contains k = true := by
  subst hm hk; simp [DD]
theorem ix_none (m : Std.HashMap String Nat) (hm : m = ∅) (k : String) : m[k]? = none := by
  subst hm; exact Std.HashMap.getElem?_empty
theorem bz_none (m : Std.HashSet String) (hm : m = ∅) (k : String) : m.contains k = false := by
  subst hm; exact Std.HashSet.contains_empty
theorem ix_const (m : Std.HashMap String Nat) (hm : m = (∅ : Std.HashMap String Nat).insert C 0) (k : String)
    (hk : k = C) : m[k]? = some 0 := by subst hm hk; exact Std.HashMap.getElem?_insert_self
theorem ix_const2 (m : Std.HashMap String Nat) (hm : m = IX) (k : String)
    (hk : k = C) : m[k]? = some 0 := by subst hm hk; rw [Std.HashMap.getElem?_insert]; simp [C, R]
theorem bz_const (m : Std.HashSet String) (hm : m = (∅ : Std.HashSet String).insert R) (k : String)
    (hk : k = C) : m.contains k = false := by subst hm hk; simp [C, R]
theorem st_forIn_range1 {β} (m : Nat) (h : m = 1) (b : β) (f : Nat → β → DM (ForInStep β)) (s : DecState) :
    (forIn [0:m] b f : DM β) s = (f 0 b s >>= fun p => match p.1 with
      | .done c => .ok (c, p.2)
      | .yield c => .ok (c, p.2)) := by
  subst h
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  show (forIn [0] b f : DM β) s = _
  rw [List.forIn_cons, st_bind]
  congr 1
  funext p
  obtain ⟨c | c, t⟩ := p <;> rfl
theorem qsort_keys (xs : Array String) (h : xs = #["args", "fn", "form", "out"]) :
    xs.qsort (fun a b => decide (a < b)) = #["args", "fn", "form", "out"] := by
  subst h; exact Verity.QSort.qsort_sorted _ _ (by decide)
theorem ty_beq (a b : Ty) (ha : a = .value 1) (hb : b = .value 1) : (a == b) = true := by
  subst ha hb
  show Ty.beq _ _ = true; rw [Ty.beq]; decide
abbrev desc0 : Desc := Desc.mk DD #[.str C] #[.value 1]
abbrev sR : DecState := DecState.mk #[] ∅ ((∅ : Std.HashSet String).insert R) 0
public abbrev constD : Defn where
  key := C
  id := C
  prim := true
  params := #[]
  ret := .value 1
  gates := 1
  paramLeaves := 0
  outLeaves := 1
abbrev sC : DecState :=
  DecState.mk #[constD] ((∅ : Std.HashMap String Nat).insert C 0) (((∅ : Std.HashSet String).insert R).erase C) 0

theorem st_forIn_C {β} (xs : Array String) (h : xs = #[C]) (b : β) (f : String → β → DM (ForInStep β)) (s : DecState) :
    (forIn xs b f : DM β) s = (f C b s >>= fun p => match p.1 with
      | .done c => .ok (c, p.2)
      | .yield c => .ok (c, p.2)) := by
  subst h
  rw [← Array.forIn_toList, List.forIn_cons, st_bind]
  congr 1
  funext p
  obtain ⟨c | c, t⟩ := p <;> rfl
theorem st_discard {α} (x : DM α) (s : DecState) :
    (Functor.mapConst PUnit.unit x : DM PUnit) s = (x s >>= fun p => .ok (⟨⟩, p.2)) := rfl

/-- `fwd_def` with the rules every walk below takes, and its own first. -/
local macro "walk_def " v:ident t:ident " : " m:term " with " "[" xs:term,* "]" : command =>
  `(fwd_def $v $t : $m by
    [$xs,*, domain_none, split_rule, toNat_rule, rfi_rule, String.all_bool_eq, Array.mapM_empty,
      st_run, st_bind, st_get, st_modify, st_pure, st_ite, st_forIn_nil, st_forIn_range0, st_forIn_range1, st_forIn_C,
      st_discard, qsort_keys, ty_beq, dup_rule, ix_const, ix_const2, ix_none, bz_const, bz_none, dd_root, dd_const,
      dd_has, ofJson_value, types_rule, leaves_value]
    block [domainError, Ty.ofJson] shallow [programOne])

set_option maxHeartbeats 1000000 in
walk_def constV getDef_constV : getDef 4611686018427387902 desc0 C false sR with [parse_one]
theorem getDef_const (n : Nat) (hn : n = 4611686018427387902) (d : Desc) (hd : d = desc0) (k : String) (hk : k = C)
    (s : DecState) (hs : s = sR) : getDef n d k false s = .ok (0, sC) := by
  subst hn hd hk hs; exact getDef_constV.trans (by kernel_rfl')

public abbrev bodyO : Body :=
  Body.mk #[] (.value 1) #[Node.mk .prim 0 #[] (.value 1) #[] 1 0] (Seq.ofParts #[.affine false 0 0 1]) #[0, 1] #[]

theorem ranges : Widths.rangeWidths (.value 1) 0 1 = [1] := by rw [Widths.rangeWidths]; rfl
theorem homo_one : Widths.homo (.value 1) = some 1 := by rw [Widths.homo, leaves_value _ rfl, ranges]
abbrev sr : Widths.Src := Widths.Src.mk #[] #[.value 1] #[] #[some 1] 1 #[] #[]
theorem slice_one : Widths.sliceWidth (.value 1) 0 1 = some 1 := by rw [Widths.sliceWidth, ranges]
theorem part_ok (n : Nat) : Widths.partOk sr (.value 1) (some 1) 0 (.affine false 0 0 1) n = .ok true n := by kernel_rfl'
theorem seq_ok : Widths.seqBad sr (.value 1) (Seq.ofParts #[.affine false 0 0 1]) 0 = .ok none 0 := by
  have p := part_ok 0
  unfold Widths.seqBad
  rw [show (Seq.ofParts #[.affine false 0 0 1]) = Seq.mk #[.affine false 0 0 1] #[0] 1 from rfl]
  obtain ⟨t, next⟩ : ∃ t, Std.Stream.next? (Std.toStream (#[0] : Array Nat)) = some (0, t) := ⟨_, rfl⟩
  simp [Part.count, slice_one, bind, EStateM.bind, pure, EStateM.pure, p, next]
theorem width_ok : (Widths.bodyBad #[constD] R bodyO false).run 0 = .ok none 0 := by
  have hn : (#[Ty.value 1].map Widths.homo) = #[some 1] := by simp [homo_one]
  unfold Widths.bodyBad
  simp [bodyO, homo_one, bind, EStateM.bind, pure, EStateM.pure, EStateM.run, seq_ok]
theorem width_rule (ds : Array Defn) (hd : ds = #[constD]) (k : String) (hk : k = R) (B : Body) (hB : B = bodyO) :
    (Widths.bodyBad ds k B false).run 0 = .ok none 0 := by subst hd hk hB; exact width_ok
abbrev s0 : DecState := DecState.mk #[] ∅ ∅ 0
set_option maxHeartbeats 4000000 in
walk_def rootV getDef_rootV : getDef Steps.FUEL desc0 R false s0 with [width_rule, getDef_const]
public abbrev rootD : Defn where
  key := R
  id := R
  prim := false
  params := #[]
  ret := .value 1
  body := bodyO
  gates := 1
  paramLeaves := 0
  outLeaves := 1
abbrev sD : DecState := DecState.mk #[constD, rootD] IX
  ((((∅ : Std.HashSet String).insert R).erase C).erase R) 0
theorem getDef_root (d : Desc) (hd : d = desc0) (k : String) (hk : k = R) (s : DecState) (hs : s = s0) :
    getDef Steps.FUEL d k false s = .ok (1, sD) := by subst hd hk hs; exact getDef_rootV.trans (by kernel_rfl')

theorem words_rule (ps : Array String) (hp : ps = #[C]) (m : Std.HashMap String Nat)
    (hm : m = IX) (ds : Array Defn) (hd : ds = #[constD, rootD]) :
    (ps.filter fun f => (m[f]?.map fun i => isWordPrim ds[i]!.prim f).getD false) = #[] := by
  subst hp hd
  have h := ix_const2 m hm C rfl
  have w : isWordPrim true C = false := by kernel_rfl'
  simp [h, w]
theorem forIn_defs {β ε : Type} (xs : Array Defn) (h : xs = #[constD, rootD]) (b : β)
    (f : Defn → β → Except ε (ForInStep β)) : forIn xs b f = (f constD b >>= fun r => match r with
      | .done c => .ok c
      | .yield c => f rootD c >>= fun r => match r with
        | .done c => .ok c
        | .yield c => .ok c) := by
  subst h
  rw [← Array.forIn_toList, List.forIn_cons]
  congr 1

walk_def keysV keys_one : booleanKeys #[constD, rootD] IX #[C] (.obj ∅)
  with [words_rule, forIn_defs]
theorem keys_rule (ds : Array Defn) (hd : ds = #[constD, rootD]) (m : Std.HashMap String Nat)
    (hm : m = IX) (ps : Array String) (hp : ps = #[C]) (j : Json)
    (hj : j = .obj ∅) : booleanKeys ds m ps j = .ok #[] := by
  subst hd hm hp hj; exact keys_one

set_option maxHeartbeats 4000000 in
walk_def valueOne decodeOf_one : decodeOf (some (.ok jO)) with [keys_rule, forIn_defs, getDef_root, getDef_const]

/-- The decoded Program: a constant bit, and the root that holds it. -/
@[expose] public noncomputable def progOne : Prog where
  defs := #[constD, rootD]
  index := IX
  root := 1
  programFn := R
  sha512 := valueOne.sha512
  boolean := ∅

/-- The walk starts after the parse: from the bytes, the kernel would compare the whole text's encodings. -/
public theorem decode_one : decode programOne.toUTF8 = .ok progOne := by
  rw [decode_eq_of, readJson, fromUTF8?_toUTF8, Option.map_some, parse_one]
  exact decodeOf_one.trans (by kernel_rfl')

end Flock.Program.Closed
