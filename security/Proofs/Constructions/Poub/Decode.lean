import Poub.P2Protocol
import Proofs.Flock.Claims.CanonLine
import Proofs.Flock.Claims.CanonWf
import Proofs.Flock.Claims.Complete.Json.Parse
import Batteries.Tactic.OpenPrivate

/-!
# PoUB (P2): a decoded line's request is a function of its bytes

The close signs each line's bytes (`canon j`), and the replay reads its request (`opOf j`).

* `op_of_bytes`: on sorted values (`Spot.sortedKeys`: every object's keys increase in its tree's order) equal bytes give
  equal requests. `canon` names a sorted value up to its trees' shapes (`CanonLine.canon_inj`), which no read sees.
* `same_bytes_two_ops`: on arbitrary `Lean.Json` values they don't.
* `decoded_of_evidence`: every line `decodeEvidence` returns is decoded from a sorted value, since `Core.canonicalJson`
  reads with `Flock.JsonParse.parse`, which builds only well-formed trees (`parse_wf`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub _root_.Poub.P2Protocol
open Lean (Json)
open Flock (V J.get J.has J.str J.nat J.arr J.asStr J.asInt J.asNat J.asArr)
open Spot (sortedKeys)
open FlockDeploy (JsonEquiv jsonForm)
open Properties.Challenger

open private hexOf? from Poub.P2Protocol
open private bytesOf hex hexes int opt originOf runsOf from Poub.Difftest

/-- Two sorted values with one form: what two canonical texts that are one text parse to. -/
structure Alike (a b : Json) : Prop where
  left : sortedKeys a = true
  right : sortedKeys b = true
  form : JsonEquiv a b

/-- Two reads that both succeed have results related by `R`. -/
def Agree {α β : Type} (R : α → β → Prop) (x : V α) (y : V β) : Prop := ∀ a b, x = .ok a → y = .ok b → R a b

namespace Agree
variable {α β γ δ : Type} {R : α → β → Prop} {S : γ → δ → Prop}

theorem bind {x : V α} {y : V β} {f : α → V γ} {g : β → V δ} (h : Agree R x y)
    (hf : ∀ a b, R a b → Agree S (f a) (g b)) : Agree S (x >>= f) (y >>= g) := by
  intro c d hc hd
  cases x with
  | error => cases hc
  | ok a => cases y with
    | error => cases hd
    | ok b => exact hf a b (h a b rfl rfl) c d hc hd

theorem map {x : V α} {y : V β} {f : α → γ} {g : β → δ} (h : Agree R x y) (hf : ∀ a b, R a b → S (f a) (g b)) :
    Agree S (f <$> x) (g <$> y) := by
  intro c d hc hd
  cases x with
  | error => cases hc
  | ok a => cases y with
    | error => cases hd
    | ok b => cases hc; cases hd; exact hf a b (h a b rfl rfl)

theorem pure {a : α} {b : β} (h : R a b) : Agree R (Pure.pure a : V α) (Pure.pure b) := by
  intro c d hc hd; cases hc; cases hd; exact h

theorem throw {y : V β} (s : String) : Agree R (MonadExcept.throw s : V α) y := by intro c d hc; cases hc

theorem of_eq {x y : V α} (h : x = y) : Agree Eq x y := by
  subst h; intro c d hc hd; exact Except.ok.inj (hc.symm.trans hd)

theorem mapM {l : List α} {l' : List β} {f : α → V γ} {g : β → V γ} (h : List.Forall₂ R l l')
    (hf : ∀ a b, R a b → Agree Eq (f a) (g b)) : Agree Eq (l.mapM f) (l'.mapM g) := by
  induction h with
  | nil => exact of_eq rfl
  | cons hab _ ih =>
    rw [List.mapM_cons, List.mapM_cons]
    refine (hf _ _ hab).bind fun _ _ h => ih.bind fun _ _ h' => ?_
    subst h; subst h'; exact of_eq rfl

theorem arrMapM {l : Array α} {l' : Array β} {f : α → V γ} {g : β → V γ} (h : List.Forall₂ R l.toList l'.toList)
    (hf : ∀ a b, R a b → Agree Eq (f a) (g b)) : Agree Eq (l.mapM f) (l'.mapM g) := by
  rw [Array.mapM_eq_mapM_toList, Array.mapM_eq_mapM_toList]
  exact (mapM h hf).map fun _ _ h => by rw [h]

end Agree

namespace Alike
variable {a b : Json}

theorem get? (h : Alike a b) (k : String) : Option.Rel Alike (a.getObjVal? k).toOption (b.getObjVal? k).toOption := by
  by_cases hA : ∃ m, a = .obj m
  · obtain ⟨m, rfl⟩ := hA
    obtain ⟨n, rfl⟩ := CanonRead.form_obj (Eq.trans (Eq.symm h.form) (FlockDeploy.jsonForm_obj m))
    have hf := h.form
    rw [JsonEquiv, FlockDeploy.jsonForm_obj, FlockDeploy.jsonForm_obj, FlockDeploy.JsonForm.obj.injEq,
      FlockDeploy.FieldForms.ofList_inj] at hf
    have hl := CanonRead.lookup_forms hf k
    have hs : ∀ {m : Std.TreeMap.Raw String Json}, sortedKeys (.obj m) = true → ∀ v, m.toList.lookup k = some v →
        sortedKeys v = true := fun {m} hm v hv => by
      have := CanonRead.lookup_toList hv
      rw [← Std.TreeMap.Raw.toList_toArray] at this
      exact (CanonRead.sortedKeys_obj.1 hm).2 _ (Array.mem_toList_iff.1 this)
    have e : ∀ {m : Std.TreeMap.Raw String Json}, sortedKeys (.obj m) = true →
        ((Json.obj m).getObjVal? k).toOption = m.toList.lookup k := fun {m} hm => by
      rw [← CanonRead.get?_lookup (CanonRead.sorted_toList hm)]
      unfold Json.getObjVal?; dsimp only; cases m.get? k <;> rfl
    rw [e h.left, e h.right]
    cases h1 : m.toList.lookup k <;> cases h2 : n.toList.lookup k <;> rw [h1, h2] at hl
    · exact .none
    · cases hl
    · cases hl
    · exact .some ⟨hs h.left _ h1, hs h.right _ h2, Option.some.inj hl⟩
  · have hB : ¬ ∃ n, b = .obj n := fun ⟨n, hn⟩ =>
      hA (CanonRead.form_obj (Eq.trans h.form (hn ▸ FlockDeploy.jsonForm_obj n)))
    have e : ∀ {c : Json}, (¬ ∃ m, c = .obj m) → (c.getObjVal? k).toOption = none := fun {c} hc => by
      cases c with
      | obj m => exact absurd ⟨m, rfl⟩ hc
      | _ => rfl
    rw [e hA, e hB]; exact .none

theorem get (h : Alike a b) (k c : String) : Agree Alike (J.get a k c) (J.get b k c) := by
  intro x y hx hy
  have := h.get? k
  unfold J.get at hx hy
  cases h1 : a.getObjVal? k <;> cases h2 : b.getObjVal? k <;> rw [h1] at hx <;> rw [h2] at hy <;> cases hx <;> cases hy
  rw [h1, h2] at this
  cases this; assumption

theorem has (h : Alike a b) (k : String) : J.has a k = J.has b k := by
  have := h.get? k
  unfold J.has
  cases h1 : a.getObjVal? k <;> cases h2 : b.getObjVal? k <;> rw [h1, h2] at this <;> first | rfl | cases this

/-- Alike values that aren't lists or objects are one. -/
theorem atom (h : Alike a b) : a = b ∨ (∃ x y, a = .arr x ∧ b = .arr y) ∨ ∃ x y, a = .obj x ∧ b = .obj y := by
  have hf := h.form
  unfold JsonEquiv at hf
  cases a <;> cases b <;>
    first
    | exact .inr (.inl ⟨_, _, rfl, rfl⟩)
    | exact .inr (.inr ⟨_, _, rfl, rfl⟩)
    | exact .inl rfl
    | (cases hf; done)
    | (cases hf; exact .inl rfl)

theorem asStr (h : Alike a b) (c : String) : J.asStr a c = J.asStr b c := by
  obtain rfl | ⟨x, y, rfl, rfl⟩ | ⟨x, y, rfl, rfl⟩ := h.atom <;> rfl

theorem asInt (h : Alike a b) (c : String) : J.asInt a c = J.asInt b c := by
  obtain rfl | ⟨x, y, rfl, rfl⟩ | ⟨x, y, rfl, rfl⟩ := h.atom <;> rfl

theorem asNat (h : Alike a b) (c : String) : J.asNat a c = J.asNat b c := by
  obtain rfl | ⟨x, y, rfl, rfl⟩ | ⟨x, y, rfl, rfl⟩ := h.atom <;> rfl

theorem asArr (h : Alike a b) (c : String) :
    Agree (fun x y => List.Forall₂ Alike x.toList y.toList) (J.asArr a c) (J.asArr b c) := by
  intro x y hx hy
  cases a <;> cases hx
  cases b <;> cases hy
  have hf := h.form
  rw [JsonEquiv, CanonRead.jsonForm_arr, CanonRead.jsonForm_arr, FlockDeploy.JsonForm.arr.injEq,
    FlockDeploy.JsonForms.ofList_inj] at hf
  have h1 := CanonRead.sortedKeys_arr.1 h.left
  have h2 := CanonRead.sortedKeys_arr.1 h.right
  simp only [← Array.mem_toList_iff] at h1 h2
  revert hf h1 h2
  generalize x.toList = l
  generalize y.toList = l'
  clear h
  induction l generalizing l' with
  | nil => intro hf _ _; cases l' with
    | nil => exact .nil
    | cons => cases hf
  | cons p l ih => intro hf h1 h2; cases l' with
    | nil => cases hf
    | cons q l' =>
      rw [List.map_cons, List.map_cons, List.cons.injEq] at hf
      exact .cons ⟨h1 _ List.mem_cons_self, h2 _ List.mem_cons_self, hf.1⟩
        (ih _ hf.2 (fun z hz => h1 z (List.mem_cons_of_mem _ hz)) fun z hz => h2 z (List.mem_cons_of_mem _ hz))

theorem str (h : Alike a b) (k c : String) : Agree Eq (J.str a k c) (J.str b k c) :=
  (h.get k c).bind fun _ _ h => .of_eq (h.asStr _)

theorem nat (h : Alike a b) (k c : String) : Agree Eq (J.nat a k c) (J.nat b k c) :=
  (h.get k c).bind fun _ _ h => .of_eq (h.asNat _)

theorem null (h : Alike a b) : a = .null ↔ b = .null := by
  obtain rfl | ⟨x, y, rfl, rfl⟩ | ⟨x, y, rfl, rfl⟩ := h.atom <;> simp

/-- Alike values are both null or neither. -/
theorem nullOr {γ : Type} {x y : V γ} {f g : Json → V γ} (h : Alike a b) (hx : Agree Eq x y) (hf : Agree Eq (f a) (g b)) :
    Agree Eq (match (generalizing := false) a with | .null => x | v => f v)
      (match (generalizing := false) b with | .null => y | v => g v) := by
  obtain rfl | ⟨_, _, rfl, rfl⟩ | ⟨_, _, rfl, rfl⟩ := h.atom
  · cases a <;> first | exact hf | exact hx
  · exact hf
  · exact hf

theorem bytes (h : Alike a b) (c : String) : Agree Eq (bytesOf a c) (bytesOf b c) :=
  .of_eq (by unfold bytesOf; rw [h.asStr])

theorem hexOf (h : Alike a b) (c : String) : Agree Eq (hexOf? a c) (hexOf? b c) :=
  .of_eq (by unfold hexOf?; rw [h.asStr])

theorem hexAt (h : Alike a b) (k : String) : Agree Eq (hex a k) (hex b k) :=
  (h.get k _).bind fun _ _ h => h.bytes _

theorem intAt (h : Alike a b) (k : String) : Agree Eq (int a k) (int b k) :=
  (h.get k _).bind fun _ _ h => .of_eq (h.asInt _)

theorem hexesAt (h : Alike a b) (k : String) : Agree Eq (hexes a k) (hexes b k) :=
  ((h.get k _).bind fun _ _ h => h.asArr _).bind fun _ _ h => .arrMapM h fun _ _ h => h.bytes _

theorem elem {x y : Array Json} (h : List.Forall₂ Alike x.toList y.toList) {i : Nat} (hi : i < x.size) :
    Alike x[i]! y[i]! := by
  have hs : x.size = y.size := h.length_eq
  rw [getElem!_pos x i hi, getElem!_pos y i (hs ▸ hi)]
  exact (List.forall₂_iff_get.1 h).2 i hi (by rw [Array.length_toList, ← hs]; exact hi)

theorem runs (h : Alike a b) (c : String) : Agree Eq (runsOf a c) (runsOf b c) := by
  refine (h.asArr c).bind fun _ _ h => .arrMapM h fun _ _ h => (h.asArr c).bind fun x y h => ?_
  have hs : x.size = y.size := h.length_eq
  rw [hs]
  split
  · exact .throw _
  · rename_i h2
    have h2 : y.size = 2 := Classical.not_not.1 h2
    exact Agree.of_eq (by rw [(elem h (i := 0) (by omega)).asInt, (elem h (i := 1) (by omega)).asInt])

theorem optAt (h : Alike a b) (k : String) : Agree (Option.Rel Alike) (opt a k) (opt b k) := by
  unfold opt
  rw [h.has]
  split
  · exact .pure .none
  · refine (h.get k _).bind fun x y h => ?_
    split <;> split
    · exact .pure .none
    · exact absurd (h.null.1 rfl) ‹_›
    · exact absurd (h.null.2 rfl) ‹_›
    · exact .pure (.some h)

theorem origin (h : Alike a b) : Agree Eq (originOf a) (originOf b) := by
  refine (h.optAt "origin").bind fun x y h => ?_
  cases h with
  | none => exact .of_eq rfl
  | some h =>
    change Agree Eq (if _ then _ else if _ then _ else _) (if _ then _ else if _ then _ else _)
    rw [h.has, h.has]
    split
    · exact (h.nat _ _).bind fun _ _ h => .of_eq (by rw [h])
    split
    · exact (h.nat _ _).bind fun _ _ h => .of_eq (by rw [h])
    · exact .throw _

theorem opening (h : Alike a b) : Agree Eq (Difftest.openingOf a) (Difftest.openingOf b) := by
  unfold Difftest.openingOf
  refine (h.intAt _).bind fun _ _ h1 => (h.intAt _).bind fun _ _ h2 => (h.hexAt _).bind fun _ _ h3 =>
    (h.hexAt _).bind fun _ _ h4 => (h.hexAt _).bind fun _ _ h5 => (h.hexesAt _).bind fun _ _ h6 =>
    (h.hexAt _).bind fun _ _ h7 => (h.hexesAt _).bind fun _ _ h8 => (h.hexAt _).bind fun _ _ h9 =>
    (h.hexAt _).bind fun _ _ h10 => (h.optAt _).bind fun _ _ h11 => ?_
  subst h1 h2 h3 h4 h5 h6 h7 h8 h9 h10
  cases h11 with
  | none => exact .of_eq rfl
  | some h => exact .of_eq (by simp only [Option.mapM_some, h.asNat])

theorem event (h : Alike a b) : Agree Eq (Difftest.eventOf a) (Difftest.eventOf b) := by
  unfold Difftest.eventOf
  refine (h.str _ _).bind fun k _ hk => ?_
  subst hk
  dsimp only
  split
  · exact (h.nat _ _).bind fun _ _ h => .of_eq (by rw [h])
  · exact (h.nat _ _).bind fun _ _ h => .of_eq (by rw [h])
  · refine (h.hexAt _).bind fun _ _ h1 => (h.intAt _).bind fun _ _ h2 => h.origin.bind fun _ _ h3 =>
      (h.optAt _).bind fun _ _ h4 => ?_
    subst h1 h2 h3
    cases h4 with
    | none => exact .of_eq rfl
    | some h => exact .of_eq (by simp only [Option.mapM_some, h.asNat])
  · exact (h.get _ _).bind fun _ _ h1 => (h1.runs _).bind fun _ _ h1 => (h.get _ _).bind fun _ _ h2 =>
      (h2.runs _).bind fun _ _ h2 => .of_eq (by rw [h1, h2])
  · have tail : ∀ r c, Agree Eq
        (do let q ← J.get a "step" "event"
            match q with
            | .null => do pure (Session.Event.receive (← int a "t") (← int a "i") (← hex a "root") r c none (← J.nat a "now" "input"))
            | v => do
              let x ← some <$> J.asInt v "step"
              pure (Session.Event.receive (← int a "t") (← int a "i") (← hex a "root") r c x (← J.nat a "now" "input")))
        (do let q ← J.get b "step" "event"
            match q with
            | .null => do pure (Session.Event.receive (← int b "t") (← int b "i") (← hex b "root") r c none (← J.nat b "now" "input"))
            | v => do
              let x ← some <$> J.asInt v "step"
              pure (Session.Event.receive (← int b "t") (← int b "i") (← hex b "root") r c x (← J.nat b "now" "input"))) := by
      intro r c
      have last : ∀ x, Agree Eq
          (do pure (Session.Event.receive (← int a "t") (← int a "i") (← hex a "root") r c x (← J.nat a "now" "input")))
          (do pure (Session.Event.receive (← int b "t") (← int b "i") (← hex b "root") r c x (← J.nat b "now" "input"))) := fun x =>
        (h.intAt _).bind fun _ _ h4 => (h.intAt _).bind fun _ _ h5 => (h.hexAt _).bind fun _ _ h6 =>
          (h.nat _ _).bind fun _ _ h7 => .of_eq (by rw [h4, h5, h6, h7])
      refine (h.get _ _).bind fun x y h3 => nullOr h3 (last none) ?_
      rw [h3.asInt]
      exact (Agree.of_eq rfl).bind fun _ _ h => h ▸ last _
    refine (h.get _ _).bind fun x y h1 => nullOr h1 ?_ (((h1.runs _).map (S := Eq) fun _ _ h => congrArg some h).bind
      fun _ _ hr => ?_)
    all_goals
      try subst hr
      refine (h.get _ _).bind fun x y h2 => nullOr h2 (tail _ _) ((h2.asArr _).bind fun u v h => ?_)
      have hs : u.size = v.size := h.length_eq
      rw [hs]
      split
      · exact .throw _
      · have h2 : v.size = 2 := Classical.not_not.1 ‹_›
        exact ((elem h (by omega)).runs _).bind fun _ _ e1 => ((elem h (by omega)).runs _).bind fun _ _ e2 => by
          subst e1 e2; exact tail _ _
  · exact (h.intAt _).bind fun _ _ h1 => (h.nat _ _).bind fun _ _ h2 => .of_eq (by rw [h1, h2])
  · rw [h.has]
    split
    · exact (h.intAt _).bind fun _ _ h1 => (h.hexesAt _).bind fun _ _ h2 => .of_eq (by rw [h1, h2])
    · exact (h.intAt _).bind fun _ _ h1 => ((h.get _ _).bind fun _ _ h => h.asArr _).bind fun _ _ h2 =>
        (Agree.arrMapM h2 fun _ _ h => h.opening).bind fun _ _ h2 => .of_eq (by rw [h1, h2])
  · exact .throw _

theorem op (h : Alike a b) : Agree Eq (opOf a) (opOf b) := by
  unfold opOf
  refine (h.str _ _).bind fun k _ hk => ?_
  subst hk
  dsimp only
  split
  · refine Agree.bind (R := fun _ _ => True) (fun _ _ _ _ => trivial) fun _ _ _ => (h.get _ _).bind fun _ _ h1 =>
      h1.event.bind fun _ _ h1 => (h.get _ _).bind fun x y h2 => nullOr h2
        (.of_eq (by rw [h1])) (((h2.hexOf _).map (S := Eq) fun _ _ h => congrArg some h).bind fun _ _ h2 => .of_eq (by rw [h1, h2]))
  · exact Agree.bind (R := fun _ _ => True) (fun _ _ _ _ => trivial) fun _ _ _ => (h.get _ _).bind fun _ _ h1 =>
      Agree.bind (R := Eq) (.of_eq (h1.asInt _)) fun _ _ h1 => (h.get _ _).bind fun _ _ h2 =>
      Agree.bind (R := Eq) (.of_eq (h2.asInt _)) fun _ _ h2 => (h.nat _ _).bind fun _ _ h3 =>
      (h.get _ _).bind fun _ _ h4 => (h4.hexOf _).bind fun _ _ h4 => .of_eq (by rw [h1, h2, h3, h4])
  · exact Agree.bind (R := fun _ _ => True) (fun _ _ _ _ => trivial) fun _ _ _ => (h.get _ _).bind fun _ _ h1 =>
      Agree.bind (R := Eq) (.of_eq (h1.asInt _)) fun _ _ h1 => (h.get _ _).bind fun _ _ h2 =>
      (h2.hexOf _).bind fun _ _ h2 => .of_eq (by rw [h1, h2])
  · exact Agree.bind (R := fun _ _ => True) (fun _ _ _ _ => trivial) fun _ _ _ => .of_eq rfl
  · exact .throw _

end Alike

/-- **A decoded line's request is a function of its bytes**, on sorted values. -/
theorem op_of_bytes {j j' : Json} {l l' : Line} (hs : sortedKeys j = true) (hs' : sortedKeys j' = true)
    (h : lineOf j = .ok l) (h' : lineOf j' = .ok l') (hb : l.bytes = l'.bytes) : l.op = l'.op := by
  have key : ∀ {j : Json} {l : Line}, lineOf j = .ok l →
      ∃ s, Flock.canon j = .ok s ∧ l.bytes = s.toUTF8 ∧ opOf j = .ok l.op := by
    intro j l h
    unfold lineOf at h
    cases hc : Flock.canon j with
    | error => rw [hc] at h; cases h
    | ok s => cases ho : opOf j with
      | error => rw [hc, ho] at h; cases h
      | ok o => rw [hc, ho] at h; cases h; exact ⟨s, rfl, rfl, rfl⟩
  obtain ⟨s, hc, hl, ho⟩ := key h
  obtain ⟨s', hc', hl', ho'⟩ := key h'
  obtain rfl : s = s' := String.toByteArray_inj.1 (hl.symm.trans (hb.trans hl'))
  exact (Alike.mk hs hs' (CanonLine.canon_inj hs hs' hc hc')).op _ _ ho ho'

/-! ## Without the order, false -/

/-- A start event as a tree out of order, with two fields `now`: the root's is 1 or 2, the canonical text's fields one. -/
def twoStarts (x : Bool) : Json :=
  .obj ⟨⟨if x then .inner 3 "now" (.num ⟨1, 0⟩) (.inner 1 "kind" (.str "start") .leaf .leaf) (.inner 1 "now" (.num ⟨2, 0⟩) .leaf .leaf)
    else .inner 3 "now" (.num ⟨2, 0⟩) (.inner 2 "now" (.num ⟨1, 0⟩) (.inner 1 "kind" (.str "start") .leaf .leaf) .leaf) .leaf⟩⟩

/-- The log entry of that event. -/
def twoLines (x : Bool) : Json :=
  .obj ⟨⟨.inner 3 "event" (twoStarts x) (.inner 1 "coin" .null .leaf .leaf) (.inner 1 "op" (.str "p2_event") .leaf .leaf)⟩⟩

/-- **Bytes alone don't name the request**: two `Json` values that `lineOf` decodes to equal bytes and different requests.
Their trees hold a key twice, out of the search's order, which `Flock.JsonParse.parse` never builds. -/
theorem same_bytes_two_ops : ∃ l l' : Line, lineOf (twoLines true) = .ok l ∧ lineOf (twoLines false) = .ok l' ∧
    l.bytes = l'.bytes ∧ l.op = .event (.start 1) none ∧ l'.op = .event (.start 2) none := by
  have hstr : ∀ s, Flock.canon (.str s) = .ok (Flock.canonStr s) := fun s => by rw [Flock.canon]; rfl
  have hnum : ∀ n, Flock.canon (.num ⟨n, 0⟩) = .ok (toString n) := fun n => by rw [Flock.canon]; rfl
  have hnull : Flock.canon .null = .ok "null" := by rw [Flock.canon]; rfl
  have inner : ∃ t, ∀ x, Flock.canon (twoStarts x) = .ok t := by
    refine ⟨?w, fun x => ?_⟩; rotate_left
    unfold twoStarts
    rw [CanonLine.canon_obj, show Std.TreeMap.Raw.toArray _ =
      #[("kind", Json.str "start"), ("now", .num ⟨1, 0⟩), ("now", .num ⟨2, 0⟩)] by cases x <;> rfl,
      Array.mapM_eq_mapM_toList]
    simp only [List.mapM_cons, List.mapM_nil, hstr, hnum]
    rfl
  obtain ⟨t, ht⟩ := inner
  have outer : ∃ u, ∀ x, Flock.canon (twoLines x) = .ok u := by
    refine ⟨?v, fun x => ?_⟩; rotate_left
    unfold twoLines
    rw [CanonLine.canon_obj, show Std.TreeMap.Raw.toArray _ =
      #[("coin", Json.null), ("event", twoStarts x), ("op", .str "p2_event")] from rfl, Array.mapM_eq_mapM_toList]
    simp only [List.mapM_cons, List.mapM_nil, hstr, hnull, ht]
    rfl
  obtain ⟨u, hu⟩ := outer
  refine ⟨⟨u.toUTF8, .event (.start 1) none⟩, ⟨u.toUTF8, .event (.start 2) none⟩, ?_, ?_, rfl, rfl, rfl⟩ <;>
    (unfold lineOf; rw [hu]; rfl)

/-! ## What the decoder gives -/

/-- Every line is one `P2Protocol.lineOf` decodes from a sorted value, as `decodeEvidence` makes every line
(`decoded_of_evidence`). -/
def Decoded (log : Array Line) : Prop := ∀ l ∈ log, ∃ j, sortedKeys j = true ∧ lineOf j = .ok l

/-- **The evidence's lines are decoded**, whatever bytes it is read from. -/
theorem decoded_of_evidence {b : ByteArray} {e : Evidence} (h : decodeEvidence b = .ok e) : Decoded e.log := by
  have bind_ok : ∀ {α β : Type} {x : V α} {f : α → V β} {b : β}, x >>= f = .ok b → ∃ a, x = .ok a ∧ f a = .ok b := by
    intro α β x f b h
    cases x with
    | error => cases h
    | ok a => exact ⟨a, rfl, h⟩
  have sorted : ∀ {b : ByteArray} {j : Json}, Core.canonicalJson b = .ok j → sortedKeys j = true := by
    intro b j h
    unfold Core.canonicalJson at h
    simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
    repeat' split at h
    all_goals first
      | (cases h; done)
      | (cases h; exact CanonRead.sortedKeys_of_wf _ (FlockComplete.JsonRT.parse_wf _ _ ‹_›))
  unfold decodeEvidence at h
  obtain ⟨j, hj, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨es, he, h⟩ := bind_ok h
  obtain ⟨log, hl, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  cases h
  have hs := sorted hj
  obtain ⟨v, hv, he⟩ := bind_ok he
  have ha := ((Alike.mk hs hs rfl).get "log" _ v v hv hv).asArr _ es es he he
  rw [Array.mapM_eq_mapM_toList] at hl
  intro l hmem
  cases hx : es.toList.mapM lineOf with
  | error => rw [hx] at hl; cases hl
  | ok ys =>
    rw [hx] at hl
    cases hl
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 (by simpa using hmem)
    have hf := List.forall₂_iff_get.1 (CanonRead.mapM_forall₂ hx)
    have hi' : i < es.toList.length := hf.1 ▸ hi
    exact ⟨_, ((List.forall₂_iff_get.1 ha).2 i hi' hi').left, hf.2 i hi' hi⟩

end Verity.Constructions.Poub
