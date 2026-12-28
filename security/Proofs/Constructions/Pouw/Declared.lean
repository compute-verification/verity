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

end Verity.Constructions.Pouw
