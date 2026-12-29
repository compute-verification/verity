import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Claims.CanonRead
import Proofs.Flock.Claims.Complete.Json.Text
import Batteries.Tactic.OpenPrivate

/-!
# The honest record is in its canonical text

`record_check`: every record Core's verifier writes passes the canonical-text check. `canon` and that check's printer
differ on every character from `0x7f` on, so this rests on the setting's names and sample being printable ASCII.
-/

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockComplete (Tape printJ strJ hexJ)
open FlockComplete.JsonRT (Distinct)
open _root_.Flock (canon)
open Lean (Json)
open Rounds (Message)
open private hex4 from Base.Canon
open private chunk roundL linkL from Proofs.Flock.Argument.Run.Record

theorem PrintableJson.good : ∀ {j : Json}, PrintableJson j → Claims.Json.Good j := by
  intro j h
  induction h with
  | null => exact .null
  | bool b => exact .bool b
  | num m => exact .num m
  | str => exact .str _
  | arr _ ih => exact .arr ih
  | obj hm _ _ ih => exact .obj hm ih

/-- A printable character prints alike. -/
theorem esc_print {c : Char} (h : 0x20 ≤ c.toNat ∧ c.toNat < 0x7f) :
    FlockComplete.JsonRT.Ascii.esc c = (FlockComplete.escC c).toList := by
  unfold FlockComplete.JsonRT.Ascii.esc FlockComplete.escC
  have hv : c.val.toNat = c.toNat := rfl
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · exact absurd h.1 (by decide)
  · rename_i h1 h2 h3 h4 h5
    have h8 : (c.toNat == 8) = false := by simp; omega
    have h12 : (c.toNat == 12) = false := by simp; omega
    have hr : (decide (c.toNat < 0x20) || decide (0x7f ≤ c.toNat)) = false := by simp; omega
    have hval : 0x0020 ≤ c.val ∧ c.val ≤ 0x10ffff := by
      constructor <;> rw [UInt32.le_iff_toNat_le, hv] <;> simp <;> omega
    simp only [h8, h12, hr, Bool.false_eq_true, ↓reduceIte]
    rw [ite_eq_right (by simpa using h1), ite_eq_right (by simpa using h2), ite_eq_right (by simpa using h3),
      ite_eq_right (by simpa using h4), ite_eq_left hval]
    simp

/-- A string of printable ASCII prints alike. -/
theorem canonStr_print {x : String} (h : Printable x) : _root_.Flock.canonStr x = strJ x := by
  apply String.toList_inj.1
  rw [FlockComplete.JsonRT.Ascii.canonStr_toList]
  unfold strJ
  have : ∀ l : List Char, (∀ c ∈ l, 0x20 ≤ c.toNat ∧ c.toNat < 0x7f) →
      l.flatMap FlockComplete.JsonRT.Ascii.esc = (String.join (l.map FlockComplete.escC)).toList := by
    intro l hl
    induction l with
    | nil => rfl
    | cons c l ih =>
      rw [List.flatMap_cons, esc_print (hl c List.mem_cons_self), ih fun d hd => hl d (List.mem_cons_of_mem _ hd),
        List.map_cons, String.join_cons, String.toList_append]
  rw [this _ h]
  simp [String.toList_append]

/-- On printable ASCII, `canon` writes the canonical-text check's text. -/
theorem canon_print : ∀ {j : Json}, PrintableJson j → canon j = .ok (printJ j) := by
  intro j h
  induction h with
  | null => rw [canon]; rfl
  | bool b => rw [canon]; cases b <;> rfl
  | num m => rw [canon]; rfl
  | str h => rw [canon, canonStr_print h]; rfl
  | @arr a _ ih =>
    rw [canon, FlockComplete.array_mapM_ok _ (fun x : {x // x ∈ a} => printJ x.1) _ fun x _ => ih x.1 x.2]
    show Except.ok _ = _
    congr 1
    rcases a with ⟨l⟩
    rw [printJ, FlockComplete.itemsJ_map]
    congr 3
    rw [Array.toList_map, Array.toList_attach]
    simp
  | @obj m hm hk _ ih =>
    have hget : ∀ p ∈ m.toArray, m.get? p.1 = some p.2 := fun p hp => by
      have hp' : (p.1, p.2) ∈ m.toList := by
        rw [← Std.TreeMap.Raw.toList_toArray]
        exact Array.mem_toList_iff.2 hp
      rw [Std.TreeMap.Raw.get?_eq_getElem?]
      exact (Std.TreeMap.Raw.mem_toList_iff_getElem?_eq_some hm).1 hp'
    rw [canon, FlockComplete.array_mapM_ok _ (fun p : {p // p ∈ m.toArray} => (p.1.1, printJ p.1.2)) _ fun p _ => by
      rw [ih p.1.1 p.1.2 (hget p.1 p.2)]
      rfl]
    show Except.ok _ = _
    congr 1
    have hmap : (m.toArray.attach.map fun p : {p // p ∈ m.toArray} => (p.1.1, printJ p.1.2)) =
        m.toArray.map fun p => (p.1, printJ p.2) := by
      apply Array.ext (by simp)
      intro i h1 h2
      simp
    have hkeys : ((m.toArray.map fun p => (p.1, printJ p.2)).toList.map (·.1)).Pairwise (· < ·) := by
      have e : (m.toArray.map fun p => (p.1, printJ p.2)).toList.map (·.1) = m.keys := by
        rw [Array.toList_map, List.map_map, Std.TreeMap.Raw.toList_toArray, ← Std.TreeMap.Raw.map_fst_toList_eq_keys]
        rfl
      rw [e]
      exact (Std.TreeMap.Raw.ordered_keys hm).imp fun h => compare_lt_iff_lt.1 h
    rw [hmap]
    have hq := Properties.Challenger.CanonRead.qsort_keys hkeys
    unfold Properties.Challenger.CanonRead.keyLt at hq
    rw [hq]
    rcases m with ⟨⟨tm⟩⟩
    rw [printJ, FlockComplete.fieldsJ_toList]
    congr 3
    rw [Array.toList_map, List.map_map, Std.TreeMap.Raw.toList_toArray]
    apply List.map_congr_left
    intro p hp
    have hp' : p ∈ (⟨⟨tm⟩⟩ : Std.TreeMap.Raw String Json).toArray := by
      rw [← Array.mem_toList_iff, Std.TreeMap.Raw.toList_toArray]
      exact hp
    show _root_.Flock.canonStr p.1 ++ ":" ++ printJ p.2 = _
    rw [canonStr_print (hk p.1 p.2 (hget p hp'))]

theorem printable_append {a b : String} (ha : Printable a) (hb : Printable b) : Printable (a ++ b) :=
  FlockComplete.JsonRT.Ascii.all_append ha hb

theorem printable_lit {a : String} (h : (a.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true) :
    Printable a :=
  FlockComplete.JsonRT.Ascii.all_list (P := fun c => 0x20 ≤ c.toNat ∧ c.toNat < 0x7f) (fun _ => And.intro) h

theorem printable_nat (n : ℕ) : Printable (toString n) :=
  FlockComplete.JsonRT.Ascii.nat_all (P := fun c => 0x20 ≤ c.toNat ∧ c.toNat < 0x7f) (fun _ => And.intro) n

/-- `canon`'s text is printable ASCII. -/
theorem canon_printable {j : Json} {x : String} (h : canon j = .ok x) : Printable x :=
  FlockComplete.JsonRT.canon_all (P := fun c => 0x20 ≤ c.toNat ∧ c.toNat < 0x7f) (fun _ => And.intro) j h

theorem printable_hexJ (b : ByteArray) : PrintableJson (hexJ b) := by
  refine .str fun c hc => ?_
  have hd : ∀ n < 16, 0x20 ≤ (FlockComplete.JsonRT.hd n).toNat ∧ (FlockComplete.JsonRT.hd n).toNat < 0x7f := by
    decide
  rw [FlockComplete.JsonRT.hexOf_toList] at hc
  obtain ⟨x, -, hx⟩ := List.mem_flatMap.1 hc
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
  have h256 := x.toNat_lt
  rcases hx with rfl | rfl
  · exact hd _ (by omega)
  · exact hd _ (by omega)

theorem printable_mkObj {l : List (String × Json)} (hd : Distinct l)
    (h : ∀ p ∈ l, Printable p.1 ∧ PrintableJson p.2) : PrintableJson (.mkObj l) :=
  .obj Std.TreeMap.Raw.WF.ofList (fun _ _ hv => (h _ (FlockComplete.JsonRT.mem_of_get?_mkObj hd hv)).1)
    fun _ _ hv => (h _ (FlockComplete.JsonRT.mem_of_get?_mkObj hd hv)).2

theorem printable_nil : ∀ p ∈ ([] : List (String × Json)), Printable p.1 ∧ PrintableJson p.2 := fun _ h => by cases h

theorem printable_cons {k : String} {v : Json} {l : List (String × Json)}
    (hk : (k.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true) (hv : PrintableJson v)
    (hl : ∀ p ∈ l, Printable p.1 ∧ PrintableJson p.2) : ∀ p ∈ (k, v) :: l, Printable p.1 ∧ PrintableJson p.2 := by
  intro p hp
  rcases List.mem_cons.1 hp with rfl | hp
  · exact ⟨printable_lit hk, hv⟩
  · exact hl p hp

theorem printable_num (n : ℕ) : PrintableJson (Lean.toJson n) := .num n

theorem printable_elementsJ (b : ByteArray) : PrintableJson (elementsJ b) :=
  .arr fun x hx => by
    obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hx
    exact printable_hexJ _

theorem printable_mapIdx {α : Type} (a : Array α) (f : ℕ → α → Json) (h : ∀ k x, PrintableJson (f k x)) :
    PrintableJson (.arr (a.mapIdx f)) :=
  .arr fun x hx => by
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.1 hx
    rw [Array.getElem_mapIdx]
    exact h _ _

variable {s : Setting}

theorem printable_roundL (m : Array ByteArray) (r k n : ℕ) : PrintableJson (.mkObj (roundL s m r k n)) :=
  printable_mkObj (roundL_distinct s m r k n) (printable_cons (by decide) (printable_num _)
    (printable_cons (by decide) (printable_num _) (printable_cons (by decide) (printable_hexJ _)
    (printable_cons (by decide) (printable_num _) (printable_cons (by decide) (printable_hexJ _)
    (printable_cons (by decide) (printable_elementsJ _) printable_nil))))))

section

variable {t : _root_.Flock.Stmt} {tg : _root_.Flock.Tags} (B : Stated tg s t) (V : Written tg s)
include B V

omit B in
theorem printable_rep (r : ℕ) : Printable s!"{s.profile.files.tags.table}/rep{r}" := by
  show Printable (toString s.profile.files.tags.table ++ "/rep" ++ toString r)
  exact printable_append (printable_append V.table (printable_lit (by decide))) (printable_nat r)

theorem printable_streamL (m : Array ByteArray) (r : ℕ) : PrintableJson (.mkObj (streamL s m r)) := by
  have hdom : Printable (s.spec.domain s.profile.files.tags.table r) := by
    rw [B.spec_eq]
    show Printable (t.tags.domainPrefix ++ toString r)
    rw [B.tags_eq]
    exact printable_append V.domain (printable_nat r)
  exact printable_mkObj (streamL_distinct s m r) (printable_cons (by decide) (.str (printable_rep V r))
    (printable_cons (by decide) (.str (printable_lit (by decide))) (printable_cons (by decide) (.str hdom)
    (printable_cons (by decide) (printable_num 0) (printable_cons (by decide) (printable_hexJ _)
    (printable_cons (by decide) (printable_mapIdx _ _ fun k n => printable_roundL m r k n) printable_nil))))))

omit B in
theorem printable_one (b : ByteArray) : PrintableJson (.mkObj [(s.profile.files.tags.table, hexJ b)]) :=
  printable_mkObj (by simp) fun p hp => by
    obtain rfl := List.mem_singleton.1 hp
    exact ⟨V.table, printable_hexJ b⟩

omit B in
theorem printable_linkL (m : Array ByteArray) : PrintableJson (.mkObj (linkL s m)) := by
  have hn : PrintableJson (.mkObj []) := printable_mkObj (by simp) printable_nil
  exact printable_mkObj (linkL_distinct s m) (printable_cons (by decide) (.str (printable_lit (by decide)))
    (printable_cons (by decide) (printable_hexJ _) (printable_cons (by decide) (printable_one V _)
    (printable_cons (by decide) (printable_one V _) (printable_cons (by decide) (printable_hexJ _)
    (printable_cons (by decide) (printable_hexJ _) (printable_cons (by decide) hn (printable_cons (by decide) hn
    (printable_cons (by decide) (.arr (by simp [printable_elementsJ]))
    (printable_cons (by decide) (printable_elementsJ _) printable_nil))))))))))

omit B in
theorem printable_coinSpec :
    PrintableJson (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]).toJson := by
  refine printable_mkObj (by simp) (printable_cons (by decide) (printable_num _) (printable_cons (by decide)
    (printable_num _) (printable_cons (by decide) (.str (printable_lit (by decide))) (printable_cons (by decide)
    (.arr fun x hx => ?_) printable_nil))))
  obtain ⟨y, hy, rfl⟩ := Array.mem_map.1 hx
  refine .str ?_
  simp only [_root_.Flock.Zk.coinSpec, List.flatMap_toArray, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.append_toArray, List.mem_toArray, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil,
    or_false] at hy
  rcases hy with rfl | rfl | rfl
  · exact printable_lit (by decide)
  · exact printable_append V.table (printable_lit (by decide +kernel))
  · exact printable_append V.table (printable_lit (by decide +kernel))

theorem printable_recordL (m files : Array ByteArray) {hello : String} (hh : Printable hello) :
    PrintableJson (.mkObj (recordL s m files hello)) := by
  have hl : ∀ {a : String}, (a.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true →
      PrintableJson (.str a) := fun h => .str (printable_lit h)
  have htree : PrintableJson (.mkObj [("root", hexJ ((m.getD 1 .empty).extract 0 64)),
      ("key", hexJ ((m.getD 1 .empty).extract 64 320)), ("nonce", hexJ (m.getD 0 .empty)),
      ("spec", (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]).toJson)]) :=
    printable_mkObj (by simp) (printable_cons (by decide) (printable_hexJ _) (printable_cons (by decide)
      (printable_hexJ _) (printable_cons (by decide) (printable_hexJ _) (printable_cons (by decide)
      (printable_coinSpec V) printable_nil))))
  have hcfg : PrintableJson (.mkObj [("require_link", .bool true)]) :=
    printable_mkObj (by simp) (printable_cons (by decide) (.bool true) printable_nil)
  exact printable_mkObj (recordL_distinct s m files hello) (printable_cons (by decide) (hl (by decide))
    (printable_cons (by decide) .null (printable_cons (by decide) (.str hh) (printable_cons (by decide) htree
    (printable_cons (by decide) hcfg (printable_cons (by decide) (hl (by decide)) (printable_cons (by decide)
    (printable_linkL V m) (printable_cons (by decide) (printable_hexJ _) (printable_cons (by decide)
    (printable_mapIdx _ _ fun r b => printable_mkObj (by simp) (printable_cons (by decide) (.str (printable_rep V r))
      (printable_cons (by decide) (printable_hexJ _) printable_nil))) (printable_cons (by decide)
    (.arr (by simp [printable_streamL B V])) (printable_cons (by decide) V.sample printable_nil)))))))))))

/-- Any record Core's verifier writes, of a setting of printable ASCII, is in its canonical text. -/
theorem record_check {m files : Array ByteArray} {text : String} (h : record s m files = .ok text) :
    _root_.Flock.RecordText.check text = .ok () := by
  rw [record_eq] at h
  obtain ⟨hello, hh, h⟩ := bind_ok h
  have hp := printable_recordL B V m files (canon_printable hh)
  rw [canon_print hp] at h
  obtain rfl := Except.ok.inj h
  exact FlockComplete.check_printJ hp.good

omit B V in
/-- The honest record is in its canonical text. -/
theorem record_canonical (B : Built s t) (V : Served s) :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ (ω : Live s)
      (text : String), honestRecord s t w ρ ω first = .ok text → _root_.Flock.RecordText.check text = .ok () := fun _ _ _ _ _ _ _ h => record_check B.stated V.written h

end

end FlockArgument
