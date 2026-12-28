import Proofs.Constructions.Pouw.Tied

/-!
# PoUW, what a version-2 window record holds a run to

`tieOf`'s accept, read off its two loops: the record's tied entries are the wanted ones, each holding the wanted fields.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)

/-- A record's entry of value `v`, where that is a string with a tie's prefix. -/
def tieKeyOf (v : Option Json) (e : Json) : Option (String × Json) :=
  match v with
  | some (.str v) => if TIE_PREFIXES.any (fun t => v.startsWith t) then some (v, e) else none
  | _ => none

/-- A record's entry as `tieOf` reads it: its value, where that is a string with a tie's prefix. -/
def tieKey (e : Json) : Option (String × Json) :=
  tieKeyOf (match e with | .obj _ => get? e "value" | _ => none) e

/-- An entry's field as `tieOf` compares it. -/
def heldField (e : Json) (k : String) : Json :=
  if k == "word_bits" then (get? e k).getD (.num ⟨REGISTERED_WORD_BITS, 0⟩) else (get? e k).getD .null

/-- **What `tieOf` accepts of a version-2 record**: its tied entries, in order (`got`), are each wanted or a dropped
round's call, and every wanted value has an entry holding each wanted field. -/
theorem tieOf_holds {w : Json} {passes : List (Json × Pass)} {rounds : Option (List ℕ)} {dropped : List ℕ}
    (hv : wVersion w = .ok W_VERSION) :
    Ret (fun _ => ∃ es want, get? w "registered" = some (.arr es) ∧ tieEntries passes rounds true = .ok want ∧
      (∀ v ∈ (es.toList.filterMap tieKey).map (·.1), (want.lookup v).isSome ∨ TIE_CALLS.any (fun t => v.startsWith t)) ∧
      ∀ vx ∈ want, ∃ e, (es.toList.filterMap tieKey).lookup vx.1 = some e ∧
        ∀ kw ∈ vx.2, kw.2.holds (heldField e kw.1) = true) (tieOf w passes rounds dropped) := by
  unfold tieOf
  rw [hv]
  split
  case h_2 => exact .error
  rename_i es hes
  split
  case isFalse => exact .error
  refine .bind fun regs hregs => .bind fun v hv' => ?_
  cases hv'
  cases hregs
  refine .bind fun got hgot => ?_
  have hgot' : got = es.toList.filterMap tieKey := by
    have := forIn_ok_through (fun L (g : List (String × Json)) => g = L.filterMap tieKey) _ (fun L a g s hI hs => ?_)
      es.toList [] [] got hgot rfl
    · simpa using this
    · subst hI
      rw [show (L ++ [a]).filterMap tieKey = L.filterMap tieKey ++ (tieKey a).toList by
        simp only [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
        cases tieKey a <;> rfl]
      have fin : ∀ v : Option Json,
          (match v with
            | some (Json.str v) =>
              if (TIE_PREFIXES.any fun t => v.startsWith t) = true then
                if (List.lookup v (List.filterMap tieKey L)).isSome = true then do
                  let __r ← (throw (toString "W registers " ++ toString v ++ toString " twice") : Except String Unit)
                  pure (ForInStep.yield (List.filterMap tieKey L ++ [(v, a)]))
                else pure (ForInStep.yield (List.filterMap tieKey L ++ [(v, a)]))
              else pure (ForInStep.yield (List.filterMap tieKey L))
            | _ => pure (ForInStep.yield (List.filterMap tieKey L))) = Except.ok s →
          ∃ g', s = ForInStep.yield g' ∧ g' = List.filterMap tieKey L ++ (tieKeyOf v a).toList := by
        intro v hs
        clear hgot
        split at hs
        · split at hs
          · rename_i hp
            split at hs
            · obtain ⟨_, h', -⟩ := bind_ok hs
              cases h'
            · cases hs
              exact ⟨_, rfl, by simp [tieKeyOf, hp]⟩
          · rename_i hp
            cases hs
            exact ⟨_, rfl, by simp [tieKeyOf, hp]⟩
        · cases hs
          rename_i hx
          refine ⟨_, rfl, ?_⟩
          unfold tieKeyOf
          split
          · exact absurd rfl (hx _)
          · simp
      cases a <;> first | exact fin none hs | exact fin (get? _ "value") hs
  subst hgot'
  clear hgot
  extract_lets -underBinder got jp
  intro a ha
  rw [ite_eq_right (by decide)] at ha
  dsimp (config := { zeta := false }) only [jp] at ha
  obtain ⟨want, hwant, ha⟩ := bind_ok ha
  extract_lets -underBinder skip extra jp2 at ha
  have hextra : extra = [] ∧ jp2 () = .ok a := by
    generalize hE : extra = E at ha
    cases E with
    | nil => exact ⟨rfl, ha⟩
    | cons x xs =>
      obtain ⟨_, h', -⟩ := bind_ok ha
      cases h'
  obtain ⟨hextra, ha⟩ := hextra
  dsimp (config := { zeta := false }) only [jp2] at ha
  extract_lets jp3 at ha
  have ha3 : jp3 () = .ok a := by
    split at ha
    · split at ha
      · obtain ⟨_, h', -⟩ := bind_ok ha
        cases h'
      · exact ha
    · exact ha
  dsimp (config := { zeta := false }) only [jp3] at ha3
  obtain ⟨u, hloop, -⟩ := bind_ok ha3
  refine ⟨es, want, hes, hwant, fun v hv => ?_, ?_⟩
  · have hno := List.filter_eq_nil_iff.1 hextra v hv
    by_cases hl : (want.lookup v).isSome = true
    · exact .inl hl
    · refine .inr ?_
      have hn : (want.lookup v).isNone = true := by
        cases h : want.lookup v with
        | none => rfl
        | some x => rw [h] at hl; exact absurd rfl hl
      by_contra hc
      have hc' : (TIE_CALLS.any fun t => v.startsWith t) = false := by simpa using hc
      refine hno ?_
      show ((want.lookup v).isNone && !((TIE_CALLS.any fun t => v.startsWith t) && _)) = true
      rw [hn, hc']
      rfl
  · have := forIn_ok_through (fun L (_ : PUnit) => ∀ vx ∈ L, ∃ e, got.lookup vx.1 = some e ∧
        ∀ kw ∈ vx.2, kw.2.holds (heldField e kw.1) = true) _ (fun L x g st hI hs => ?_) want [] _ u hloop (by simp)
    · simpa using this
    · obtain ⟨v, xs⟩ := x
      dsimp (config := { zeta := false }) only at hs
      split at hs
      · rename_i e he
        extract_lets held bad at hs
        split at hs
        · obtain ⟨_, h', -⟩ := bind_ok hs
          cases h'
        · rename_i hb
          cases hs
          refine ⟨_, rfl, fun vx hvx => ?_⟩
          rcases List.mem_append.1 hvx with h | h
          · exact hI vx h
          · obtain rfl := List.mem_singleton.1 h
            refine ⟨e, he, fun kw hkw => ?_⟩
            have hnil : bad = [] := by simpa using hb
            have := List.filterMap_eq_nil_iff.1 hnil kw hkw
            by_contra hc
            simp [held] at this
            exact hc (by simpa [heldField] using this)
      · obtain ⟨_, h', -⟩ := bind_ok hs
        cases h'

/-! ## The values' names -/

theorem operandPrefix : (toString "pearl-b/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'b', '/'] := by rfl
theorem activationPrefix : (toString "pearl-a/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'a', '/'] := by rfl
theorem outputPrefix : (toString "pearl-y/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'y', '/'] := by rfl

/-- A fixed operand's name names one operand. -/
theorem operand_inj {a b : ℕ} (h : s!"pearl-b/{a}" = s!"pearl-b/{b}") : a = b := by
  have h' : a.repr = b.repr := by simpa using h
  have := congrArg String.toNat? h'
  simpa [Nat.toNat?_repr] using this

theorem operand_not_call (a : ℕ) : (TIE_CALLS.any fun t => (s!"pearl-b/{a}").startsWith t) = false := by
  simp [TIE_CALLS, operandPrefix, List.cons_prefix_cons]

theorem operand_tied (a : ℕ) : (TIE_PREFIXES.any fun t => (s!"pearl-b/{a}").startsWith t) = true := by
  simp [TIE_PREFIXES, operandPrefix, List.cons_prefix_cons]

theorem operand_named (a : ℕ) : (s!"pearl-b/{a}").startsWith "pearl-b/" = true := by
  simp [operandPrefix]

theorem activation_not_operand (s c : ℕ) : (s!"pearl-a/{s}/{c}").startsWith "pearl-b/" = false := by
  simp [activationPrefix, List.cons_prefix_cons]

theorem output_not_operand (s c : ℕ) : (s!"pearl-y/{s}/{c}").startsWith "pearl-b/" = false := by
  simp [outputPrefix, List.cons_prefix_cons]

/-- **No call's entry is named as a fixed operand's.** -/
theorem go_calls : ∀ (ss : List ℕ) (passes : List (Json × Pass)) (out : List (String × TieEntry)),
    tieEntries.go ss passes = .ok out → ∀ kv ∈ out, kv.1.startsWith "pearl-b/" = false
  | [], [], out, h => by cases h; simp
  | [], _ :: _, out, h => by cases h
  | _ :: _, [], out, h => by cases h
  | s :: rs, (man, p) :: ps, out, h => by
    unfold tieEntries.go at h
    dsimp (config := { zeta := false }) only at h
    extract_lets -underBinder us out0 at h
    obtain ⟨calls, hcalls, h⟩ := bind_ok h
    obtain ⟨rest, hrest, h⟩ := bind_ok h
    cases h
    have ih := go_calls rs ps rest hrest
    have hc : ∀ kv ∈ calls, kv.1.startsWith "pearl-b/" = false := by
      have := forIn_ok_through (fun (_ : List (((UnitRecord × Json) × ℕ))) (o : List (String × TieEntry)) =>
        ∀ kv ∈ o, kv.1.startsWith "pearl-b/" = false) _ (fun L x g st hI hs => ?_) _ [] _ calls hcalls (by simp [out0])
      · exact this
      · obtain ⟨⟨r, rec⟩, c⟩ := x
        dsimp (config := { zeta := false }) only at hs
        extract_lets -underBinder u at hs
        split at hs
        · obtain ⟨da, -, hs⟩ := bind_ok hs
          obtain ⟨dy, -, hs⟩ := bind_ok hs
          cases hs
          refine ⟨_, rfl, fun kv hkv => ?_⟩
          rcases List.mem_append.1 hkv with h | h
          · exact hI kv h
          · rcases List.mem_cons.1 h with rfl | h
            · exact activation_not_operand s c
            · obtain rfl := List.mem_singleton.1 h
              exact output_not_operand s c
        · obtain ⟨_, h', -⟩ := bind_ok hs
          cases h'
    intro kv hkv
    rcases List.mem_append.1 hkv with h | h
    · exact hc kv h
    · exact ih kv h

/-- **Every fixed operand's entry `tieWeights` wants is named by an operand some pass's record reads.** -/
theorem tieWeights_named {ps : List (ℕ × Pass)} {out : List (String × TieEntry)} (h : tieWeights ps = .ok out) :
    ∀ kv ∈ out, ∃ sp ∈ ps, ∃ r ∈ sp.2.records, kv.1 = s!"pearl-b/{r.matmul.weight}" := by
  unfold tieWeights at h
  obtain ⟨out', h, he⟩ := bind_ok h
  cases he
  have := forIn_ok_through (fun L (out : List (String × TieEntry)) =>
    ∀ kv ∈ out, ∃ sp ∈ L, ∃ r ∈ sp.2.records, kv.1 = s!"pearl-b/{r.matmul.weight}") _ (by
      rintro L ⟨s, p⟩ g st hL hst
      dsimp only at hst
      obtain ⟨g', hin, hst⟩ := bind_ok hst
      cases hst
      have hJ := forIn_ok_through (fun (_ : List ℕ) (g' : List (String × TieEntry)) =>
        ∀ kv ∈ g', (∃ sp ∈ L, ∃ r ∈ sp.2.records, kv.1 = s!"pearl-b/{r.matmul.weight}") ∨
          ∃ r ∈ p.records, kv.1 = s!"pearl-b/{r.matmul.weight}") _ (by
          rintro D w o st h1 hst
          split at hst
          case h_2 hn =>
            cases hst
            exact ⟨_, rfl, h1⟩
          case h_1 u hu =>
          obtain ⟨d, -, hst⟩ := bind_ok hst
          split at hst
          · cases hst
            refine ⟨_, rfl, fun kv hkv => ?_⟩
            rcases List.mem_append.1 hkv with hkv | hkv
            · exact h1 kv hkv
            · obtain rfl := List.mem_singleton.1 hkv
              obtain ⟨r, hr, rfl⟩ := List.mem_map.1 (List.mem_of_find?_eq_some hu)
              have hw : r.matmul.weight = w := by simpa using List.find?_some hu
              exact .inr ⟨r, hr, by rw [hw]⟩
          · split at hst
            · cases hst
            cases hst
            exact ⟨_, rfl, h1⟩) _ [] g g' hin (fun kv hkv => .inl (hL kv hkv))
      refine ⟨_, rfl, fun kv hkv => ?_⟩
      rcases hJ kv hkv with ⟨sp, hsp, hr⟩ | ⟨r, hr, e⟩
      · exact ⟨sp, List.mem_append_left _ hsp, hr⟩
      · exact ⟨(s, p), List.mem_append_right _ (List.mem_singleton_self _), r, hr, e⟩) ps [] [] out h (by simp)
  simpa using this

end Verity.Constructions.Pouw
