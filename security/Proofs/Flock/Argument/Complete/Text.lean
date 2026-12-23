import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Claims.CanonRead
import Proofs.Flock.Claims.Complete.Json.Text
import Batteries.Tactic.OpenPrivate

/-!
# The honest record is in its canonical text

`canon_print`: on a value of printable ASCII (`PrintableJson`), `canon` writes what the canonical-text check prints
(`FlockComplete.printJ`). They differ on every character from `0x7f` on, which `canon` escapes and the check does not.
`record_canonical`: so the honest record passes `RecordText.check`, for a setting whose names and sample are printable
ASCII (`Served`).
-/

set_option autoImplicit false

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

/-- **On printable ASCII, `canon` writes the canonical-text check's text.** -/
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

/-! ## `canon` writes printable ASCII -/

theorem printable_append {a b : String} (ha : Printable a) (hb : Printable b) : Printable (a ++ b) := by
  intro c hc
  rw [String.toList_append, List.mem_append] at hc
  exact hc.elim (ha c) (hb c)

theorem printable_lit {a : String} (h : (a.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true) :
    Printable a := fun c hc => by simpa using List.all_eq_true.1 h c hc

theorem printable_nat (n : ℕ) : Printable (toString n) := by
  intro c hc
  have hd := Nat.isDigit_of_mem_toDigits (b := 10) (n := n) (by decide) (by decide)
    (by simpa [toString, Nat.repr] using hc)
  simp only [Char.isDigit, Bool.and_eq_true, decide_eq_true_eq, UInt32.le_iff_toNat_le] at hd
  obtain ⟨h1, h2⟩ := hd
  have e1 : '0'.val.toNat = 48 := rfl
  have e2 : '9'.val.toNat = 57 := rfl
  have hv : c.val.toNat = c.toNat := rfl
  constructor <;> omega

theorem printable_int (m : ℤ) : Printable (toString m) := by
  cases m with
  | ofNat n => simpa [toString, Int.repr] using printable_nat n
  | negSucc n =>
    show Printable ("-" ++ toString (n + 1))
    exact printable_append (printable_lit (by decide)) (printable_nat _)

theorem ofNat_ge {n : ℕ} (h : 0x20 ≤ n) (h' : n < 0x7f) : 0x20 ≤ (Char.ofNat n).toNat := by
  have hv : n.isValidChar := Or.inl (by omega)
  rw [Char.ofNat, dite_eq_left_of_eq_true (eq_true hv)]
  simp [Char.ofNatAux, Char.toNat]
  omega

theorem hex4_ge (n : ℕ) : ∀ c ∈ (hex4 n).toList, 0x20 ≤ c.toNat := by
  unfold hex4
  intro c hc
  simp only [String.toList_ofList, List.mem_cons, List.not_mem_nil, or_false] at hc
  have hx : ∀ k, n >>> (4 * k) % 16 < 16 := fun _ => Nat.mod_lt _ (by decide)
  rcases hc with rfl | rfl | rfl | rfl
  all_goals (split <;> apply ofNat_ge <;> have := hx 0 <;> have := hx 1 <;> have := hx 2 <;> have := hx 3 <;> omega)

theorem escU_ge (n : ℕ) : ∀ c ∈ (_root_.Flock.escU n).toList, 0x20 ≤ c.toNat := by
  have hu : ∀ c ∈ "\\u".toList, 0x20 ≤ c.toNat := fun c hc => (printable_lit (by decide) c hc).1
  unfold _root_.Flock.escU
  intro c hc
  split at hc
  · rw [String.toList_append, List.mem_append] at hc
    exact hc.elim (hu c) (hex4_ge _ c)
  · simp only [String.toList_append, List.mem_append] at hc
    rcases hc with ((hc | hc) | hc) | hc
    exacts [hu c hc, hex4_ge _ c hc, hu c hc, hex4_ge _ c hc]

theorem esc_ge (c : Char) : ∀ x ∈ FlockComplete.JsonRT.Ascii.esc c, 0x20 ≤ x.toNat := by
  have hl : ∀ l : List Char, (l.all fun x => decide (0x20 ≤ x.toNat)) = true → ∀ x ∈ l, 0x20 ≤ x.toNat :=
    fun l h x hx => by simpa using List.all_eq_true.1 h x hx
  unfold FlockComplete.JsonRT.Ascii.esc
  split
  any_goals exact hl _ rfl
  split
  · exact hl _ rfl
  split
  · exact hl _ rfl
  split
  · exact escU_ge _
  · rename_i h
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Nat.not_lt] at h
    simp only [List.mem_singleton]
    rintro x rfl
    exact h.1

theorem canonStr_ge (x : String) : ∀ c ∈ (_root_.Flock.canonStr x).toList, 0x20 ≤ c.toNat := by
  intro c hc
  rw [FlockComplete.JsonRT.Ascii.canonStr_toList] at hc
  simp only [List.mem_cons, List.mem_append, List.mem_flatMap] at hc
  rcases hc with (rfl | ⟨d, -, hd⟩) | (rfl | hc)
  · decide
  · exact esc_ge d c hd
  · decide
  · simp at hc

theorem intercalate_ge {sep : String} (hs : ∀ c ∈ sep.toList, 0x20 ≤ c.toNat) {l : List String}
    (h : ∀ x ∈ l, ∀ c ∈ x.toList, 0x20 ≤ c.toNat) : ∀ c ∈ (sep.intercalate l).toList, 0x20 ≤ c.toNat := by
  intro c hc
  rw [String.toList_intercalate] at hc
  rcases FlockComplete.JsonRT.Ascii.mem_intercalate _ _ _ hc with hc | ⟨x, hx, hc⟩
  · exact hs c hc
  · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    exact h y hy c hc

/-- `canon` writes no control character. -/
theorem canon_ge : ∀ (k : ℕ) (j : Json) {x : String}, sizeOf j < k → canon j = .ok x →
    ∀ c ∈ x.toList, 0x20 ≤ c.toNat
  | 0, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | k + 1, j, x, hk, h => by
    have lit : ∀ {a : String}, (a.toList.all fun c => decide (0x20 ≤ c.toNat ∧ c.toNat < 0x7f)) = true →
        ∀ c ∈ a.toList, 0x20 ≤ c.toNat := fun h c hc => (printable_lit h c hc).1
    have app : ∀ {a b : String}, (∀ c ∈ a.toList, 0x20 ≤ c.toNat) → (∀ c ∈ b.toList, 0x20 ≤ c.toNat) →
        ∀ c ∈ (a ++ b).toList, 0x20 ≤ c.toNat := fun ha hb c hc => by
      rw [String.toList_append, List.mem_append] at hc
      exact hc.elim (ha c) (hb c)
    match j, h with
    | .null, h => rw [canon] at h; cases h; exact lit rfl
    | .bool b, h => rw [canon] at h; cases h; cases b <;> exact lit rfl
    | .num n, h =>
      rw [canon] at h
      split at h
      · cases h; exact fun c hc => (printable_int _ c hc).1
      · cases h
    | .str t, h => rw [canon] at h; cases h; exact canonStr_ge t
    | .arr a, h =>
      rw [canon] at h
      cases hp : a.attach.mapM (fun x => canon x.1) with
      | error e => rw [hp] at h; cases h
      | ok parts =>
        rw [hp] at h
        simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        refine app (app (lit rfl) (intercalate_ge (lit rfl) ?_)) (lit rfl)
        intro y hy
        obtain ⟨z, -, hz⟩ := FlockComplete.JsonRT.Ascii.array_mem_of_mapM_ok hp y (Array.mem_toList_iff.1 hy)
        have hlt := Array.sizeOf_lt_of_mem z.2
        simp only [Json.arr.sizeOf_spec] at hk
        exact canon_ge k z.1 (by omega) hz
    | .obj m, h =>
      rw [canon] at h
      cases hp : m.toArray.attach.mapM
          (fun p => do pure (p.1.1, ← canon p.1.2) : _ → _root_.Flock.V (String × String)) with
      | error e => rw [hp] at h; cases h
      | ok vals =>
        rw [hp] at h
        simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        refine app (app (lit rfl) (intercalate_ge (lit rfl) ?_)) (lit rfl)
        intro y hy
        obtain ⟨kv, hkv, rfl⟩ := List.mem_map.1 hy
        obtain ⟨p, -, hpv⟩ := FlockComplete.JsonRT.Ascii.array_mem_of_mapM_ok hp kv
          ((Spot.Sampling.SampleExec.mem_qsort _ _ _).1 (Array.mem_toList_iff.1 hkv))
        cases hc : canon p.1.2 with
        | error e => rw [hc] at hpv; cases hpv
        | ok v =>
          rw [hc] at hpv
          simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at hpv
          subst hpv
          have hlt := _root_.Flock.sizeOf_lt_of_mem_toArray p.2
          exact app (app (canonStr_ge _) (lit rfl)) (canon_ge k p.1.2 (by omega) hc)

/-- **`canon`'s text is printable ASCII.** -/
theorem canon_printable {j : Json} {x : String} (h : canon j = .ok x) : Printable x := fun c hc =>
  ⟨canon_ge _ j (Nat.lt_succ_self _) h c hc, FlockComplete.JsonRT.canon_ascii j h c hc⟩

/-! ## The record is of printable ASCII -/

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

/-- **A subset sample the executable writes is of printable ASCII.** -/
theorem printable_subset (n : ℕ) (ids : Array ℕ) : PrintableJson (Plain.subset n ids) :=
  printable_mkObj (by simp) (printable_cons (by decide) (printable_num _) (printable_cons (by decide)
    (.str (printable_lit (by decide))) (printable_cons (by decide) (printable_num _) (printable_cons (by decide)
    (.arr fun x hx => by obtain ⟨i, -, rfl⟩ := Array.mem_map.1 hx; exact printable_num i) printable_nil))))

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

/-- **Any record Core's verifier writes is in its canonical text.** -/
theorem record_check {m files : Array ByteArray} {text : String} (h : record s m files = .ok text) :
    _root_.Flock.RecordText.check text = .ok () := by
  rw [record_eq] at h
  obtain ⟨hello, hh, h⟩ := bind_ok h
  have hp := printable_recordL B V m files (canon_printable hh)
  rw [canon_print hp] at h
  obtain rfl := Except.ok.inj h
  exact FlockComplete.check_printJ hp.good

omit B V in
/-- **The honest record is in its canonical text**. -/
theorem record_canonical (B : Built s t) (V : Served s) :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ (ω : Live s)
      (text : String), honestRecord s t w ρ ω first = .ok text → _root_.Flock.RecordText.check text = .ok () := fun _ _ _ _ _ _ _ h => record_check B.stated V.written h

end

end FlockArgument
