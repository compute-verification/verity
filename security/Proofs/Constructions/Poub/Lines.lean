import Proofs.Constructions.Poub.Strategy
import Proofs.Constructions.Poub.Decode
import Proofs.Flock.Recursive.ZkServerObj
import Proofs.Flock.Soundness.Discharge.Hidden.CanonOk

/-!
# PoUB (P2): the attester's log is decoded

Every line of the log the graph's attester keeps (`logOf`) is what the deployed line parser (`P2Protocol.lineOf`)
returns on the value it was printed from, and that value's objects hold their keys in order (`decoded_logOf`), whatever
the prover sends. Each line's value is an object built by `Json.mkObj` from members whose keys ascend, as the parser's
`keys` asks; its values are hex strings (`hexJ`, which `unhex` reads back: `Flock.Hex.unhex_hexOf`), whole numbers
(`natJ` of a `Nat`), fixed strings, null and one such object, the event. No size, range or form of a message enters:
the coins and the openings are any bytes, the roots any lines, the clock readings any numbers.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds
open _root_.Poub _root_.Poub.P2Protocol
open Lean (Json)
open Flock (V J.get J.str J.nat J.asStr J.asInt J.asNat)
open Spot (sortedKeys)
open Properties.Challenger
open FlockSoundness.Discharge.Recursion.ZkServerObj (Asc mkObj_eq toListModel_ofList toArray_toList
  getObjVal?_of_mem ordered_ofList)

open private keys hexOf? from Poub.P2Protocol
open private nat int from Poub.Difftest

/-! ## Objects built from ascending members -/

theorem asc_iff {L : List (String × Json)} :
    Asc Prod.fst L ↔ (L.map Prod.fst).Pairwise fun a b => compare a b = .lt := by
  unfold Asc; rw [List.pairwise_map]

theorem toArray_mkObj {L : List (String × Json)} (h : Asc Prod.fst L) :
    ∃ kvs, Json.mkObj L = .obj kvs ∧ kvs.toArray.toList = L := by
  refine ⟨_, mkObj_eq L, ?_⟩
  rw [toArray_toList, toListModel_ofList h, List.map_map]
  exact List.map_id' _

theorem get_mkObj {L : List (String × Json)} (h : Asc Prod.fst L) {k : String} {v : Json} (hm : (k, v) ∈ L)
    (ctx : String) : J.get (Json.mkObj L) k ctx = .ok v := by
  have e : (Json.mkObj L).getObjVal? k = .ok v := by
    rw [mkObj_eq]
    refine getObjVal?_of_mem (ordered_ofList L) ?_
    rw [toListModel_ofList h]
    exact List.mem_map_of_mem hm
  unfold J.get; rw [e]

theorem keys_mkObj {L : List (String × Json)} (h : Asc Prod.fst L) (ctx : String) :
    keys (Json.mkObj L) (L.map Prod.fst) ctx = .ok () := by
  obtain ⟨kvs, e, hl⟩ := toArray_mkObj h
  have hk : kvs.keys = L.map Prod.fst := by
    rw [← Std.TreeMap.Raw.map_fst_toList_eq_keys, ← Std.TreeMap.Raw.toList_toArray, hl]
  rw [e]; unfold keys; simp [hk]; rfl

/-- A value with canonical text whose objects hold their keys in order. -/
def Plain (v : Json) : Prop := (Flock.canon v).isOk = true ∧ sortedKeys v = true

theorem plain_mkObj {L : List (String × Json)} (h : Asc Prod.fst L) (hi : Spot.increasing (L.map Prod.fst) = true)
    (hv : ∀ e ∈ L, Plain e.2) :
    Plain (Json.mkObj L) := by
  obtain ⟨kvs, e, hl⟩ := toArray_mkObj h
  have mem : ∀ p ∈ kvs.toArray, p ∈ L := fun p hp => hl ▸ Array.mem_toList_iff.2 hp
  rw [e]
  refine ⟨(FlockSoundness.Discharge.Hidden.canon_obj kvs).2 fun p hp => (hv p (mem p hp)).1,
    CanonRead.sortedKeys_obj.2 ⟨?_, fun p hp => (hv p (mem p hp)).2⟩⟩
  rw [hl]; exact hi

theorem keys_of {L : List (String × Json)} (h : Asc Prod.fst L) {want : List String} (hw : L.map Prod.fst = want)
    (ctx : String) : keys (Json.mkObj L) want ctx = .ok () := hw ▸ keys_mkObj h ctx

theorem plain_str (s : String) : Plain (.str s) :=
  ⟨by rw [Flock.canon]; rfl, by simp [Spot.sortedKeys]⟩

theorem plain_natJ (n : Int) : Plain (natJ n) :=
  ⟨by unfold natJ; rw [Flock.canon]; rfl, by simp [natJ, Spot.sortedKeys]⟩

theorem plain_null : Plain .null := ⟨by rw [Flock.canon]; rfl, by simp [Spot.sortedKeys]⟩

theorem plain_hexJ (b : ByteArray) : Plain (hexJ b) := plain_str _

theorem hexOf?_hexJ (b : ByteArray) (ctx : String) : hexOf? (hexJ b) ctx = .ok b := by
  unfold hexOf? hexJ
  simp only [J.asStr, Json.getStr?, bind, Except.bind, Flock.Hex.unhex_hexOf, pure, Except.pure]

theorem asStr_str (x : String) (ctx : String) : J.asStr (.str x) ctx = .ok x := rfl

theorem asInt_natJ (n : Int) (ctx : String) : J.asInt (natJ n) ctx = .ok n := rfl

theorem asNat_natJ (n : Nat) (ctx : String) : J.asNat (natJ n) ctx = .ok n := rfl

/-- A line whose value is plain and parses to its request is decoded. -/
theorem decoded_line {j : Json} {op : Op} (hp : Plain j) (ho : opOf j = .ok op) :
    ∃ j', sortedKeys j' = true ∧ lineOf j' = .ok (line j op) := by
  obtain ⟨s, hs⟩ : ∃ s, Flock.canon j = .ok s := by
    cases h : Flock.canon j with
    | error => have := hp.1; rw [h] at this; cases this
    | ok s => exact ⟨s, rfl⟩
  refine ⟨j, hp.2, ?_⟩
  unfold lineOf line
  rw [hs, ho]
  rfl

/-! ## Each line the graph builds -/

/-- The graph's event value of `e`. -/
def eventJ : Session.Event → Json
  | .start now => Json.mkObj [("kind", .str "start"), ("now", natJ now)]
  | .boundary now => Json.mkObj [("kind", .str "boundary"), ("now", natJ now)]
  | .close t now => Json.mkObj [("kind", .str "close"), ("now", natJ now), ("t", natJ t)]
  | _ => .null

/-- The value the graph prints a line of its request `op` from: `line (jsonOf op) op` is each line `logOf` builds. -/
def jsonOf : Op → Json
  | .event e c => Json.mkObj [("coin", (c.map hexJ).getD .null), ("event", eventJ e), ("op", .str "p2_event")]
  | .root t i now l => Json.mkObj [("i", natJ i), ("line", hexJ l), ("now", natJ now), ("op", .str "p2_root"),
      ("t", natJ t)]
  | .openings t l => Json.mkObj [("line", hexJ l), ("op", .str "p2_openings"), ("t", natJ t)]
  | .fail => Json.mkObj [("op", .str "p2_fail")]

theorem startLine_eq (now : Nat) (c : Option ByteArray) : startLine now c = line (jsonOf (.event (.start now) c))
    (.event (.start now) c) := rfl

theorem opOf_root (t i : Int) (now : Nat) (l : ByteArray) :
    opOf (jsonOf (.root t i now l)) = .ok (.root t i now l) := by
  have h : Asc Prod.fst [("i", natJ i), ("line", hexJ l), ("now", natJ now), ("op", Json.str "p2_root"),
      ("t", natJ t)] := asc_iff.2 (by simp only [List.map]; decide)
  unfold opOf jsonOf
  simp only [J.str, J.nat, get_mkObj h (k := "op") (v := .str "p2_root") (by simp),
    get_mkObj h (k := "t") (v := natJ t) (by simp), get_mkObj h (k := "i") (v := natJ i) (by simp),
    get_mkObj h (k := "now") (v := natJ now) (by simp), get_mkObj h (k := "line") (v := hexJ l) (by simp),
    keys_of h (want := ["i", "line", "now", "op", "t"]) rfl, hexOf?_hexJ, asInt_natJ, asNat_natJ, asStr_str,
    bind, Except.bind, pure, Except.pure]

theorem opOf_openings (t : Int) (l : ByteArray) : opOf (jsonOf (.openings t l)) = .ok (.openings t l) := by
  have h : Asc Prod.fst [("line", hexJ l), ("op", Json.str "p2_openings"), ("t", natJ t)] :=
    asc_iff.2 (by simp only [List.map]; decide)
  unfold opOf jsonOf
  simp only [J.str, get_mkObj h (k := "op") (v := .str "p2_openings") (by simp),
    get_mkObj h (k := "t") (v := natJ t) (by simp), get_mkObj h (k := "line") (v := hexJ l) (by simp),
    keys_of h (want := ["line", "op", "t"]) rfl, hexOf?_hexJ, asInt_natJ, asStr_str,
    bind, Except.bind, pure, Except.pure]

theorem eventOf_start (now : Nat) : Difftest.eventOf (eventJ (.start now)) = .ok (.start now) := by
  have h : Asc Prod.fst [("kind", Json.str "start"), ("now", natJ now)] := asc_iff.2 (by simp only [List.map]; decide)
  unfold Difftest.eventOf eventJ
  simp only [J.str, nat, J.nat, get_mkObj h (k := "kind") (v := .str "start") (by simp),
    get_mkObj h (k := "now") (v := natJ now) (by simp), asNat_natJ, asStr_str, bind, Except.bind, pure, Except.pure]

theorem eventOf_boundary (now : Nat) : Difftest.eventOf (eventJ (.boundary now)) = .ok (.boundary now) := by
  have h : Asc Prod.fst [("kind", Json.str "boundary"), ("now", natJ now)] :=
    asc_iff.2 (by simp only [List.map]; decide)
  unfold Difftest.eventOf eventJ
  simp only [J.str, nat, J.nat, get_mkObj h (k := "kind") (v := .str "boundary") (by simp),
    get_mkObj h (k := "now") (v := natJ now) (by simp), asNat_natJ, asStr_str, bind, Except.bind, pure, Except.pure]

theorem eventOf_close (t : Int) (now : Nat) : Difftest.eventOf (eventJ (.close t now)) = .ok (.close t now) := by
  have h : Asc Prod.fst [("kind", Json.str "close"), ("now", natJ now), ("t", natJ t)] :=
    asc_iff.2 (by simp only [List.map]; decide)
  unfold Difftest.eventOf eventJ
  simp only [J.str, nat, int, J.nat, get_mkObj h (k := "kind") (v := .str "close") (by simp),
    get_mkObj h (k := "now") (v := natJ now) (by simp), get_mkObj h (k := "t") (v := natJ t) (by simp),
    asNat_natJ, asInt_natJ, asStr_str, bind, Except.bind, pure, Except.pure]

theorem opOf_event {e : Session.Event} (he : Difftest.eventOf (eventJ e) = .ok e) (c : Option ByteArray) :
    opOf (jsonOf (.event e c)) = .ok (.event e c) := by
  unfold opOf jsonOf
  cases c with
  | none =>
    have h : Asc Prod.fst [("coin", Json.null), ("event", eventJ e), ("op", Json.str "p2_event")] :=
      asc_iff.2 (by simp only [List.map]; decide)
    simp only [Option.map_none, Option.getD_none]
    simp only [J.str, get_mkObj h (k := "op") (v := .str "p2_event") (by simp),
      get_mkObj h (k := "event") (v := eventJ e) (by simp), get_mkObj h (k := "coin") (v := .null) (by simp),
      keys_of h (want := ["coin", "event", "op"]) rfl, he, asStr_str,
      bind, Except.bind, pure, Except.pure]
  | some b =>
    have h : Asc Prod.fst [("coin", hexJ b), ("event", eventJ e), ("op", Json.str "p2_event")] :=
      asc_iff.2 (by simp only [List.map]; decide)
    simp only [Option.map_some, Option.getD_some]
    simp only [J.str, get_mkObj h (k := "op") (v := .str "p2_event") (by simp),
      get_mkObj h (k := "event") (v := eventJ e) (by simp), get_mkObj h (k := "coin") (v := hexJ b) (by simp),
      keys_of h (want := ["coin", "event", "op"]) rfl, he, asStr_str,
      bind, Except.bind, pure, Except.pure]
    simp only [hexJ]
    rw [show Json.str (Flock.hexOf b) = hexJ b from rfl, hexOf?_hexJ]
    rfl

/-! ## Each line's value is plain -/

theorem plain_eventJ_start (now : Nat) : Plain (eventJ (.start now)) :=
  plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl)
    exacts [plain_str _, plain_natJ _])

theorem plain_eventJ_boundary (now : Nat) : Plain (eventJ (.boundary now)) :=
  plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl)
    exacts [plain_str _, plain_natJ _])

theorem plain_eventJ_close (t : Int) (now : Nat) : Plain (eventJ (.close t now)) :=
  plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl | rfl)
    exacts [plain_str _, plain_natJ _, plain_natJ _])

theorem plain_event {e : Session.Event} (he : Plain (eventJ e)) (c : Option ByteArray) :
    Plain (jsonOf (.event e c)) := by
  have hc : Plain ((c.map hexJ).getD .null) := by cases c <;> first | exact plain_null | exact plain_hexJ _
  exact plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl | rfl)
    exacts [hc, he, plain_str _])

theorem plain_root (t i : Int) (now : Nat) (l : ByteArray) : Plain (jsonOf (.root t i now l)) :=
  plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl | rfl | rfl | rfl)
    exacts [plain_natJ _, plain_hexJ _, plain_natJ _, plain_str _, plain_natJ _])

theorem plain_openings (t : Int) (l : ByteArray) : Plain (jsonOf (.openings t l)) :=
  plain_mkObj (asc_iff.2 (by simp only [List.map]; decide)) (by simp only [List.map]; rfl) (by
    simp only [List.mem_cons, List.not_mem_nil, or_false]
    rintro e (rfl | rfl | rfl)
    exacts [plain_hexJ _, plain_str _, plain_natJ _])

/-! ## The log -/

/-- A line the deployed parser returns on a sorted value. -/
def IsDecoded (l : Line) : Prop := ∃ j, sortedKeys j = true ∧ lineOf j = .ok l

theorem decoded_startLine (now : Nat) (c : Option ByteArray) : IsDecoded (startLine now c) :=
  decoded_line (plain_event (plain_eventJ_start now) c) (opOf_event (eventOf_start now) c)

theorem decoded_boundaryLine (now : Nat) (c : Option ByteArray) : IsDecoded (boundaryLine now c) :=
  decoded_line (plain_event (plain_eventJ_boundary now) c) (opOf_event (eventOf_boundary now) c)

theorem decoded_closeLine (t now : Nat) (c : Option ByteArray) : IsDecoded (closeLine t now c) :=
  decoded_line (plain_event (plain_eventJ_close t now) c) (opOf_event (eventOf_close t now) c)

theorem decoded_rootLine (t i now : Nat) (l : ByteArray) : IsDecoded (rootLine t i now l) :=
  decoded_line (plain_root t i now l) (opOf_root t i now l)

theorem decoded_openLine (t : Nat) (l : ByteArray) : IsDecoded (openLine t l) :=
  decoded_line (plain_openings t l) (opOf_openings t l)

/-- **The attester's log is decoded**, whatever the prover sends: every line `logOf` builds, from any challenges, roots,
closing coins, openings and readings, is what `P2Protocol.lineOf` returns on a value whose objects hold their keys in
order. -/
theorem decoded_logOf (ch : List ByteArray) (roots : List (List ByteArray)) (coins opens : List ByteArray)
    (z : Measurement) : Decoded (logOf ch roots coins opens z) := by
  intro l hl
  simp only [logOf, prefixLines, windowLines, auditLines, List.mem_toArray, List.mem_append, List.mem_cons,
    List.mem_flatMap, List.mem_map, List.not_mem_nil, or_false] at hl
  rcases hl with (rfl | ⟨t, -, ⟨⟨l', i⟩, -, rfl⟩ | rfl⟩) | ⟨t, -, rfl | rfl⟩
  · exact decoded_startLine _ _
  · exact decoded_rootLine _ _ _ _
  · exact decoded_boundaryLine _ _
  · exact decoded_closeLine _ _ _
  · exact decoded_openLine _ _

/-- **Every prover's case is decoded**, at every seed and every value of the closing coins. -/
theorem decoded_caseOf (σ : Prover) (B : Boundary) (p : P2Protocol.Params) (c : P2Protocol.Commitment)
    (z : Measurement) (seed coins : Message) : Decoded (σ.caseOf B p c z seed coins).log :=
  decoded_logOf _ _ _ _ _

/-- Every prover's strategy is decoded at every outcome: `sampling`'s premise `Decoded`, discharged. -/
theorem decoded_strategy {κ : ℕ} {X : Type} (σ : Prover) (B : Boundary) (p : P2Protocol.Params)
    (c : P2Protocol.Commitment) (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) :
    ∀ ω, Decoded (σ.strategy B p c z seedOf coinMsg ω).log := fun _ => decoded_caseOf _ _ _ _ _ _ _

end Verity.Constructions.Poub.InGraph
