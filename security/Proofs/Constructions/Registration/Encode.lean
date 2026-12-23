import Batteries.Tactic.OpenPrivate
import Proofs.Constructions.Registration.Sound
import Proofs.Flock.Claims.CanonLine
import Proofs.Flock.Soundness.Discharge.Hidden.CanonOk
import Proofs.Properties.Challenger.CanonRead

/-!
# An entry's canonical text determines it

`encodes` proves `Encodes`, so `HeadBinds` holds (`head_binds`) up to a SHA-512 collision. Two values with one
canonical text are equivalent (`CanonLine.canon_inj`); each `toJson` here is injective up to that equivalence.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Lean (Json)
open FlockDeploy (JsonEquiv)
open Spot (sortedKeys)
open Properties.Challenger.CanonRead (get?_ofList lookup_toList increasing_iff sortedKeys_obj sortedKeys_arr)
open FlockSoundness.Discharge.Hidden (canon_mkObj canon_str canon_arr mem_insertMany)
open private optJson sharedJson from CoreSite

/-! ## Printed values -/

/-- A value with its keys in order, which `Flock.canon` prints. -/
def Printed (j : Json) : Prop := sortedKeys j = true ∧ (Flock.canon j).isOk = true

theorem printed_null : Printed .null := ⟨by unfold sortedKeys; rfl, by rw [Flock.canon]; rfl⟩
theorem printed_str (s : String) : Printed (.str s) := ⟨by unfold sortedKeys; rfl, canon_str s⟩
theorem printed_nat (n : ℕ) : Printed (Lean.toJson n) := ⟨by unfold sortedKeys; rfl, by
  rw [show Lean.toJson n = Json.num (Lean.JsonNumber.fromNat n) from rfl, Flock.canon]; rfl⟩

theorem printed_arr {α : Type} {f : α → Json} (h : ∀ a, Printed (f a)) (l : List α) : Printed (.arr (l.map f).toArray) := by
  have all : ∀ x ∈ (l.map f).toArray, Printed x := fun x hx => by
    obtain ⟨a, -, rfl⟩ := List.mem_map.1 (List.mem_toArray.1 hx)
    exact h a
  exact ⟨sortedKeys_arr.2 fun x hx => (all x hx).1, canon_arr fun x hx => (all x hx).2⟩

theorem printed_opt {α : Type} {f : α → Json} (h : ∀ a, Printed (f a)) : ∀ o, Printed (optJson f o)
  | none => printed_null
  | some a => h a

theorem printed_obj {l : List (String × Json)} (h : ∀ v ∈ l.map (·.2), Printed v) : Printed (Json.mkObj l) := by
  have wf : (Std.TreeMap.Raw.ofList l compare).WF := .ofList
  refine ⟨?_, canon_mkObj fun v hv => (h v hv).2⟩
  rw [Json.mkObj, sortedKeys_obj, increasing_iff, Std.TreeMap.Raw.toList_toArray]
  refine ⟨?_, fun p hp => ?_⟩
  · rw [List.pairwise_map]
    exact (Std.TreeMap.Raw.ordered_keys_toList wf).imp fun hab => compareOfLessAndEq_eq_lt.1 hab
  · rw [Std.TreeMap.Raw.ofList_eq_insertMany_empty] at hp
    rcases mem_insertMany .emptyc hp with hp | hp
    · have none : (∅ : Std.TreeMap.Raw String Json compare).toArray = #[] :=
        Array.isEmpty_iff.1 (by rw [Std.TreeMap.Raw.isEmpty_toArray]; exact Std.TreeMap.Raw.isEmpty_emptyc)
      exact absurd (none ▸ hp) (Array.not_mem_empty _)
    · exact (h _ hp).1

/-! ## Injective encodings -/

/-- `f` is injective up to equivalence of values. -/
def Inj {α : Type} (f : α → Json) : Prop := ∀ a b, JsonEquiv (f a) (f b) → a = b

theorem inj_str : Inj Json.str := fun a b h => by simpa [JsonEquiv, FlockDeploy.jsonForm] using h

theorem inj_nat : Inj (Lean.toJson : ℕ → Json) := fun a b h => by
  simpa [JsonEquiv, FlockDeploy.jsonForm, Lean.toJson, Lean.JsonNumber.fromNat] using h

theorem inj_name {α : Type} {f : α → String} (h : Function.Injective f) : Inj fun a => .str (f a) :=
  fun _ _ e => h (inj_str _ _ e)

theorem inj_arr {α : Type} {f : α → Json} (h : Inj f) : Inj fun l : List α => .arr (l.map f).toArray := fun a b e => by
  obtain ⟨size, all⟩ := (FlockDeploy.jsonEquiv_arr_iff _ _).1 e
  refine List.ext_getElem (by simpa using size) fun i ha hb => h _ _ ?_
  have := all i (by simpa using ha) (by simpa using hb)
  simpa only [List.getElem_toArray, List.getElem_map] using this

theorem inj_opt {α : Type} {f : α → Json} (h : Inj f) (some? : ∀ a, ¬ JsonEquiv .null (f a)) : Inj (optJson f)
  | none, none, _ => rfl
  | none, some b, e => absurd e (some? b)
  | some a, none, e => absurd e.symm (some? a)
  | some a, some b, e => congrArg some (h a b e)

/-- Equivalent objects, each with its keys once, have equivalent values at each key. -/
theorem field {l m : List (String × Json)} (h : JsonEquiv (Json.mkObj l) (Json.mkObj m)) (hl : (l.map (·.1)).Nodup)
    (hm : (m.map (·.1)).Nodup) (k : String) {a b : Json} (ha : l.lookup k = some a) (hb : m.lookup k = some b) :
    JsonEquiv a b := by
  have get {l : List (String × Json)} (hl : (l.map (·.1)).Nodup) {a : Json} (ha : l.lookup k = some a) :
      (Std.TreeMap.Raw.ofList l compare).get? k = some a :=
    Std.TreeMap.Raw.getElem?_ofList_of_mem (Std.LawfulEqCmp.compare_eq_iff_eq.2 rfl)
      ((List.pairwise_map.1 hl).imp fun ne eq => ne (Std.LawfulEqCmp.compare_eq_iff_eq.1 eq)) (lookup_toList ha)
  exact ((FlockDeploy.jsonEquiv_obj_iff .ofList .ofList).1 h).2 k a b (get hl ha) (get hm hb)

/-- Equivalent objects, each with its keys in order, have the same keys. -/
theorem same_keys {l m : List (String × Json)} (h : JsonEquiv (Json.mkObj l) (Json.mkObj m))
    (hl : (l.map (·.1)).Pairwise (· < ·)) (hm : (m.map (·.1)).Pairwise (· < ·)) (k : String) :
    (l.lookup k).isSome = (m.lookup k).isSome := by
  rw [← get?_ofList hl, ← get?_ofList hm]
  exact ((FlockDeploy.jsonEquiv_obj_iff .ofList .ofList).1 h).1 k

theorem not_null_str (s : String) : ¬ JsonEquiv .null (.str s) := by simp [JsonEquiv, FlockDeploy.jsonForm]
theorem not_null_nat (n : ℕ) : ¬ JsonEquiv .null (Lean.toJson n) := by
  simp [JsonEquiv, FlockDeploy.jsonForm, Lean.toJson]

/-- The keys of a literal object are distinct, or in order. -/
macro "keys" : tactic => `(tactic| (simp only [List.map_cons, List.map_nil]; decide))

theorem repr_no_slash (n : ℕ) : '/' ∉ n.repr.toList := fun h => by
  rw [Nat.toList_repr] at h
  exact absurd (Nat.isDigit_of_mem_toDigits (by decide) (by decide) h) (by decide)

theorem inj_figure : Inj Core.Site.Figure.toJson := fun ⟨p, hp⟩ ⟨q, hq⟩ e => by
  have num {r : ℚ} (h : 0 ≤ r) : ∃ n : ℕ, r.num = n := Int.eq_ofNat_of_zero_le (Rat.num_nonneg.2 h)
  obtain ⟨n, hn⟩ := num hp
  obtain ⟨m, hm⟩ := num hq
  have text (r : ℚ) (n : ℕ) (h : r.num = n) : (toString r).toList =
      if r.den = 1 then n.repr.toList else n.repr.toList ++ '/' :: r.den.repr.toList := by
    show (if r.den = 1 then toString r.num else s!"{r.num}/{r.den}").toList = _
    rw [h]
    split
    · rfl
    · simp [toString]
      exact Nat.toList_repr
  have e : (toString p).toList = (toString q).toList := congrArg _ (inj_str _ _ e)
  rw [text p n hn, text q m hm] at e
  have same : n = m ∧ p.den = q.den := by
    have hs := repr_no_slash
    split_ifs at e with a b b
    · exact ⟨Nat.repr_inj.1 (String.toList_inj.1 e), a.trans b.symm⟩
    · exact absurd (e ▸ by simp : '/' ∈ n.repr.toList) (hs n)
    · exact absurd (e ▸ by simp : '/' ∈ m.repr.toList) (hs m)
    · obtain ⟨x, -, y⟩ := (List.append_cons_inj_of_notMem (hs _) (hs _)).1 e
      exact ⟨Nat.repr_inj.1 (String.toList_inj.1 x), Nat.repr_inj.1 (String.toList_inj.1 y)⟩
  exact Subtype.ext (Rat.ext (by rw [hn, hm, same.1]) same.2)

theorem not_null_figure (q : Core.Site.Figure) : ¬ JsonEquiv .null q.toJson := not_null_str _

/-! ## The Site's entry -/

theorem kind_name : Function.Injective Core.Site.Kind.name := fun a b h => by
  cases a <;> cases b <;> first | rfl | exact absurd h (by decide)
theorem owner_name : Function.Injective Core.Site.Owner.name := fun a b h => by
  cases a <;> cases b <;> first | rfl | exact absurd h (by decide)
theorem tier_name : Function.Injective Core.Site.Tier.name := fun a b h => by
  cases a <;> cases b <;> first | rfl | exact absurd h (by decide)

theorem inj_figures : Inj Core.Site.DeviceFigures.toJson := fun a b h => by
  have f := @field _ _ h (by keys) (by keys)
  have names : (Core.Site.OperandClass.all.map (·.name)).Nodup := by decide
  have rates : ∀ c, a.peakRate c = b.peakRate c := fun c => inj_figure _ _
    (field (f "peak_rate" rfl rfl) (by rw [List.map_map]; exact names) (by rw [List.map_map]; exact names)
      c.name (by cases c <;> rfl) (by cases c <;> rfl))
  have clock := inj_figure _ _ (f "clock" rfl rfl)
  have sku := inj_str _ _ (f "sku" rfl rfl)
  have rates := funext rates
  cases a; cases b
  simp_all

theorem inj_sheet : Inj Core.Site.Sheet.toJson := fun a b h => by
  have f := @field _ _ h (by keys) (by keys)
  have h1 := inj_nat _ _ (f "bw" rfl rfl)
  have h2 := inj_nat _ _ (f "chip" rfl rfl)
  have h3 := inj_figures _ _ (f "figures" rfl rfl)
  have h4 := inj_nat _ _ (f "mem" rfl rfl)
  cases a; cases b
  simp_all

theorem inj_shared : Inj sharedJson := fun a b h => by
  have f := @field _ _ h (by keys) (by keys)
  exact Prod.ext (inj_name tier_name _ _ (f "tier" rfl rfl)) (inj_nat _ _ (f "bw" rfl rfl))

theorem inj_link : Inj Core.Site.Link.toJson := fun a b h => by
  have f := @field _ _ h (by keys) (by keys)
  have h1 := inj_opt inj_nat not_null_nat _ _ (f "beta" rfl rfl)
  have h2 := inj_arr inj_str [a.ends.1, a.ends.2] [b.ends.1, b.ends.2] (f "ends" rfl rfl)
  have h3 := inj_str _ _ (f "id" rfl rfl)
  have h4 := inj_nat _ _ (f "latency" rfl rfl)
  have h5 := inj_opt inj_str not_null_str _ _ (f "unmediated" rfl rfl)
  cases a; cases b
  simp_all [Prod.ext_iff]

theorem inj_loc : Inj Core.Site.Loc.toJson := fun a b h => by
  have f := @field _ _ h (by keys) (by keys)
  have h1 := inj_opt inj_nat not_null_nat _ _ (f "bw" rfl rfl)
  have h2 := inj_nat _ _ (f "bytes" rfl rfl)
  have h3 := inj_opt inj_nat not_null_nat _ _ (f "chip" rfl rfl)
  have h4 := inj_opt inj_figure not_null_figure _ _ (f "drift" rfl rfl)
  have h5 := inj_str _ _ (f "id" rfl rfl)
  have h6 := inj_str _ _ (f "key" rfl rfl)
  have h7 := inj_name kind_name _ _ (f "kind" rfl rfl)
  have h8 := inj_name owner_name _ _ (f "owner" rfl rfl)
  have h9 := inj_opt inj_str not_null_str _ _ (f "parent" rfl rfl)
  have h10 := inj_str _ _ (f "scheme" rfl rfl)
  have h11 := inj_arr inj_shared _ _ (f "shared" rfl rfl)
  have h12 := inj_str _ _ (f "sheet" rfl rfl)
  have h13 := inj_opt (inj_name tier_name) (fun _ => not_null_str _) _ _ (f "tier" rfl rfl)
  have h14 := inj_opt inj_figure not_null_figure _ _ (f "time_unit" rfl rfl)
  have h15 := inj_opt inj_str not_null_str _ _ (f "timebase" rfl rfl)
  cases a; cases b
  simp_all

theorem printed_figures (d : Core.Site.DeviceFigures) : Printed d.toJson :=
  printed_obj (by
    simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
    refine ⟨printed_str _, printed_obj fun v hv => ?_, printed_str _⟩
    simp only [List.map_map, List.mem_map] at hv
    obtain ⟨c, -, rfl⟩ := hv
    exact printed_str _)

/-- A literal object is printed where each of its values is. -/
macro "printed" "[" ts:term,* "]" : tactic => `(tactic| (
  refine printed_obj ?_
  simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  exact ⟨$ts,*⟩))

theorem printed_sheet (k : Core.Site.Sheet) : Printed k.toJson := by
  printed [printed_nat _, printed_nat _, printed_figures _, printed_nat _]

theorem printed_shared (p : Core.Site.Tier × ℕ) : Printed (sharedJson p) := by
  printed [printed_nat _, printed_str _]

theorem printed_link (k : Core.Site.Link) : Printed k.toJson := by
  printed [printed_opt printed_nat _, printed_arr printed_str [k.ends.1, k.ends.2], printed_str _, printed_nat _,
    printed_opt printed_str _]

theorem printed_loc (x : Core.Site.Loc) : Printed x.toJson := by
  printed [printed_opt printed_nat _, printed_nat _, printed_opt printed_nat _, printed_opt (fun _ => printed_str _) _,
    printed_str _, printed_str _, printed_str _, printed_str _, printed_opt printed_str _, printed_str _,
    printed_arr printed_shared _, printed_str _, printed_opt (fun _ => printed_str _) _,
    printed_opt (fun _ => printed_str _) _, printed_opt printed_str _]

/-! ## The log's entries -/

open Core.Registration (Theta Item Entry)

/-- A θ item's object: two of its keys are written only where they say something. -/
def thetaFields (t : Theta) : List (String × Json) :=
  (t.checkpoint.map fun c => [("checkpoint_sha512", Json.str c)]).getD [] ++
    [("domain", .str t.domain), ("kind", .str "theta"), ("leaves", Lean.toJson t.leaves), ("root", .str t.root),
      ("value", .str t.value)] ++ (if t.wordBits == 16 then [] else [("word_bits", Lean.toJson t.wordBits)]) ++
    [("words", Lean.toJson t.words)]

theorem thetaFields_sorted (t : Theta) : ((thetaFields t).map (·.1)).Pairwise (· < ·) := by
  have all : ∀ a b : Bool, ((if a then ["checkpoint_sha512"] else []) ++ ["domain", "kind", "leaves", "root", "value"] ++
      (if b then [] else ["word_bits"]) ++ ["words"]).Pairwise (· < ·) := by decide
  unfold thetaFields
  cases t.checkpoint <;> cases t.wordBits == 16
  exacts [all false false, all false true, all true false, all true true]

/-- What each key of a θ item's object holds. -/
theorem thetaFields_lookup (t : Theta) : (thetaFields t).lookup "domain" = some (.str t.domain) ∧
    (thetaFields t).lookup "kind" = some (.str "theta") ∧ (thetaFields t).lookup "leaves" = some (Lean.toJson t.leaves) ∧
    (thetaFields t).lookup "root" = some (.str t.root) ∧ (thetaFields t).lookup "value" = some (.str t.value) ∧
    (thetaFields t).lookup "words" = some (Lean.toJson t.words) ∧
    (thetaFields t).lookup "checkpoint_sha512" = t.checkpoint.map Json.str ∧
    (thetaFields t).lookup "word_bits" = if t.wordBits == 16 then none else some (Lean.toJson t.wordBits) := by
  unfold thetaFields
  cases t.checkpoint <;> cases t.wordBits == 16 <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem inj_theta : Inj fun t => Json.mkObj (thetaFields t) := fun t u h => by
  have f := @field _ _ h ((thetaFields_sorted t).imp ne_of_lt) ((thetaFields_sorted u).imp ne_of_lt)
  have g := same_keys h (thetaFields_sorted t) (thetaFields_sorted u)
  obtain ⟨d, -, l, r, v, w, c, b⟩ := thetaFields_lookup t
  obtain ⟨d', -, l', r', v', w', c', b'⟩ := thetaFields_lookup u
  have h1 := inj_str _ _ (f _ d d')
  have h2 := inj_nat _ _ (f _ l l')
  have h3 := inj_str _ _ (f _ r r')
  have h4 := inj_str _ _ (f _ v v')
  have h5 := inj_nat _ _ (f _ w w')
  have h6 : t.checkpoint = u.checkpoint := by
    have same := g "checkpoint_sha512"
    rw [c, c'] at same
    cases ht : t.checkpoint <;> cases hu : u.checkpoint <;> simp only [ht, hu, Option.map_none, Option.map_some,
      Option.isSome_none, Option.isSome_some, reduceCtorEq] at same c c' ⊢
    exact congrArg _ (inj_str _ _ (f _ c c'))
  have h7 : t.wordBits = u.wordBits := by
    have same := g "word_bits"
    rw [b, b'] at same
    by_cases ht : t.wordBits = 16 <;> by_cases hu : u.wordBits = 16 <;> simp only [ht, hu, beq_self_eq_true, ↓reduceIte,
      beq_iff_eq, Option.isSome_none, Option.isSome_some, reduceCtorEq] at same b b' ⊢
    exact inj_nat _ _ (f _ b b')
  cases t; cases u
  simp_all

theorem inj_item : Inj Item.toJson := by
  have theta (t : Theta) : Item.toJson (.theta t) = Json.mkObj (thetaFields t) := rfl
  have once (t : Theta) := (thetaFields_sorted t).imp ne_of_lt
  have kind (t : Theta) := (thetaFields_lookup t).2.1
  have ne {x y : String} (h : JsonEquiv (.str x) (.str y)) (d : x ≠ y) : False := d (inj_str _ _ h)
  rintro (t | b | d) (u | b' | d') h
  · exact congrArg _ (inj_theta _ _ h)
  · exact (ne (field (theta t ▸ h) (once t) (by keys) "kind" (kind t) rfl) (by decide)).elim
  · exact (ne (field (theta t ▸ h) (once t) (by keys) "kind" (kind t) rfl) (by decide)).elim
  · exact (ne (field (theta u ▸ h) (by keys) (once u) "kind" rfl (kind u)) (by decide)).elim
  · have f := @field _ _ h (by keys) (by keys)
    have h1 := inj_str _ _ (f "advice" rfl rfl)
    have h2 := inj_nat _ _ (f "cap" rfl rfl)
    have h3 := inj_str _ _ (f "digest" rfl rfl)
    cases b; cases b'
    simp_all
  · exact (ne (field h (by keys) (by keys) "kind" rfl rfl) (by decide)).elim
  · exact (ne (field (theta u ▸ h) (by keys) (once u) "kind" rfl (kind u)) (by decide)).elim
  · exact (ne (field h (by keys) (by keys) "kind" rfl rfl) (by decide)).elim
  · exact congrArg _ (inj_str _ _ (field h (by keys) (by keys) "digest" rfl rfl))

theorem printed_item : ∀ i : Item, Printed i.toJson
  | .theta t => by
    refine printed_obj fun v hv => ?_
    simp only [List.map_append, List.mem_append, List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil,
      or_false] at hv
    rcases hv with ((hv | rfl | rfl | rfl | rfl | rfl) | hv) | rfl
    · cases hc : t.checkpoint <;> simp [hc] at hv
      exact hv ▸ printed_str _
    · exact printed_str _
    · exact printed_str _
    · exact printed_nat _
    · exact printed_str _
    · exact printed_str _
    · split at hv <;> simp at hv
      exact hv ▸ printed_nat _
    · exact printed_nat _
  | .builder b => by printed [printed_str _, printed_nat _, printed_str _, printed_str _]
  | .configuration d => by printed [printed_str _, printed_str _]

theorem printed_entry : ∀ e : Entry, Printed e.toJson
  | .site (.site p s) => by
    printed [printed_str _, printed_arr printed_link _, printed_arr printed_loc _, printed_str _,
      printed_arr printed_sheet _]
  | .information p items => by printed [printed_str _, printed_arr printed_item _, printed_str _]
  | .declaration p d => by
    printed [printed_arr printed_str _, printed_nat _, printed_str _, printed_str _, printed_str _]

/-- Two entries of one kind with equivalent values are one. -/
theorem inj_entry (e e' : Entry) (kind : e.format = e'.format) (h : JsonEquiv e.toJson e'.toJson) : e = e' := by
  have si : Core.Site.SITE ≠ Core.Registration.INFORMATION := by decide
  have sd : Core.Site.SITE ≠ Core.Registration.DECLARATION := by decide
  have di : Core.Registration.DECLARATION ≠ Core.Registration.INFORMATION := by decide
  rcases e with ⟨p, s⟩ | ⟨p, is⟩ | ⟨p, d⟩ <;> rcases e' with ⟨p', s'⟩ | ⟨p', is'⟩ | ⟨p', d'⟩ <;>
    first
    | exact (si kind).elim | exact (si kind.symm).elim | exact (sd kind).elim | exact (sd kind.symm).elim
    | exact (di kind).elim | exact (di kind.symm).elim | skip
  · have f := @field _ _ h (by keys) (by keys)
    have h1 := inj_arr inj_link _ _ (f "links" rfl rfl)
    have h2 := inj_arr inj_loc _ _ (f "locs" rfl rfl)
    have h3 := inj_str _ _ (f "previous" rfl rfl)
    have h4 := inj_arr inj_sheet _ _ (f "sheets" rfl rfl)
    cases s; cases s'
    simp_all
  · have f := @field _ _ h (by keys) (by keys)
    rw [inj_str _ _ (f "previous" rfl rfl), inj_arr inj_item _ _ (f "items" rfl rfl)]
  · have f := @field _ _ h (by keys) (by keys)
    have h1 := inj_arr inj_str _ _ (f "blocks" rfl rfl)
    have h2 := inj_nat _ _ (f "day" rfl rfl)
    have h3 := inj_str _ _ (f "previous" rfl rfl)
    have h4 := inj_str _ _ (f "program" rfl rfl)
    cases d; cases d'
    simp_all

/-! ## The messages -/

/-- The four tags a log's messages start with. -/
def tags : List String := [Core.Site.GENESIS, Core.Site.SITE, Core.Registration.INFORMATION, Core.Registration.DECLARATION]

/-- A tag's bytes and the zero that ends them. -/
def tagBytes (t : String) : List UInt8 := (t.toUTF8.push 0).data.toList

theorem tag_inj {t u : String} (ht : t ∈ tags) (hu : u ∈ tags) {x y : ByteArray}
    (h : t.toUTF8.push 0 ++ x = u.toUTF8.push 0 ++ y) : t = u ∧ x = y := by
  have long : ∀ t ∈ tags, 20 < (tagBytes t).length := by decide +kernel
  have apart : ∀ t ∈ tags, ∀ u ∈ tags, (tagBytes t)[20]? = (tagBytes u)[20]? → t = u := by decide +kernel
  have h : tagBytes t ++ x.data.toList = tagBytes u ++ y.data.toList := by
    simpa [tagBytes, ByteArray.data_append] using congrArg (·.data.toList) h
  have same := congrArg (·[20]?) h
  simp only [List.getElem?_append_left (long t ht), List.getElem?_append_left (long u hu)] at same
  obtain rfl := apart t ht u hu same
  exact ⟨rfl, ByteArray.ext (Array.toList_inj.1 (List.append_cancel_left h))⟩

theorem format_mem (e : Entry) : e.format ∈ tags := by rcases e with ⟨_, _⟩ | _ | _ <;> simp [Entry.format, tags]

/-- **`Encodes`, proved.** -/
theorem encodes : Encodes := by
  refine ⟨fun e e' h => ?_, fun c e h => ?_⟩
  · obtain ⟨kind, text⟩ := tag_inj (format_mem e) (format_mem e') h
    obtain ⟨se, oe⟩ := printed_entry e
    obtain ⟨se', oe'⟩ := printed_entry e'
    cases he : Flock.canon e.toJson with
    | error => rw [he] at oe; cases oe
    | ok t =>
      cases he' : Flock.canon e'.toJson with
      | error => rw [he'] at oe'; cases oe'
      | ok t' =>
        obtain rfl : t = t' := String.toByteArray_inj.1 (by simpa [he, he', Except.toOption] using text)
        exact inj_entry e e' kind (Properties.Challenger.CanonLine.canon_inj se se' he he')
  · have := (tag_inj (by simp [tags]) (format_mem e) h).1
    rcases e with ⟨_, _⟩ | _ | _
    · exact absurd this (show Core.Site.GENESIS ≠ Core.Site.SITE by decide)
    · exact absurd this (show Core.Site.GENESIS ≠ Core.Registration.INFORMATION by decide)
    · exact absurd this (show Core.Site.GENESIS ≠ Core.Registration.DECLARATION by decide)

/-- **`HeadBinds`, proved**: a head names one accepted log, or two of its entries collide under SHA-512. -/
theorem head_binds : HeadBinds := headBinds encodes

end Verity.Constructions.Registration
