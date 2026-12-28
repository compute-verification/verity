import Proofs.Constructions.Pouw.Tiles
import Proofs.Constructions.Pouw.Declared

/-!
# PoUW, the fixed operand a declaration registers

A run tied to a version-2 record, of one pass that commits one fixed operand, has that operand and its root registered
by the record's declared part, and by no other entry of it (`declared_operand`). So two such runs on one declaration
commit the same operand under the same root (`Declares.unique`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)

theorem mem_of_lookup {β : Type} : ∀ {l : List (String × β)} {k : String} {v : β}, l.lookup k = some v → (k, v) ∈ l
  | [], _, _, h => by simp at h
  | (k', v') :: l, k, v, h => by
    rw [List.lookup_cons] at h
    split at h
    · rename_i hk
      cases h
      rw [beq_iff_eq.1 hk]
      exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (mem_of_lookup h)

/-- A value named as a fixed operand's is no call's. -/
theorem not_call_of_operand {v : String} (h : v.startsWith "pearl-b/" = true) :
    (TIE_CALLS.any fun t => v.startsWith t) = false := by
  simp [TIE_CALLS] at h ⊢
  constructor <;> intro h2 <;>
    · have := List.prefix_of_prefix_length_le h2 h (by simp)
      simp [List.cons_prefix_cons] at this

/-- The declared part's tied entries, as `tieOf` reads them. -/
def declaredTied (declared : Json) : List (String × Json) := (declaredEntries declared).toList.filterMap tieKey

/-- **The declaration registers the fixed operand `a` under the root `x`, and no other operand.** -/
def Declares (declared : Json) (a : ℕ) (x : ByteArray) : Prop :=
  (∃ e, (declaredTied declared).lookup s!"pearl-b/{a}" = some e ∧ get? e "root" = some (.str (hex x))) ∧
    ∀ kv ∈ declaredTied declared, kv.1.startsWith "pearl-b/" = true → kv.1 = s!"pearl-b/{a}"

/-- A declaration registers one operand under one root. -/
theorem Declares.unique {declared : Json} {a a' : ℕ} {x x' : ByteArray} (h : Declares declared a x)
    (h' : Declares declared a' x') : a = a' ∧ x = x' := by
  obtain ⟨⟨e, he, hr⟩, -⟩ := h
  obtain ⟨⟨e', he', hr'⟩, hall'⟩ := h'
  obtain rfl := operand_inj (hall' _ (mem_of_lookup he) (operand_named a))
  cases he.symm.trans he'
  have := hr.symm.trans hr'
  simp only [Option.some.injEq, Json.str.injEq] at this
  exact ⟨rfl, hex_inj this⟩

theorem go_length : ∀ (ss : List ℕ) (ps : List (Json × Pass)) (r : List (String × TieEntry)),
    tieEntries.go ss ps = .ok r → ss.length = ps.length
  | [], [], _, _ => rfl
  | [], _ :: _, _, h => by cases h
  | _ :: _, [], _, h => by cases h
  | _ :: ss, (_, _) :: ps, _, h => by
    obtain ⟨_, -, h⟩ := bind_ok h
    obtain ⟨r', h', -⟩ := bind_ok h
    exact congrArg (· + 1) (go_length ss ps r' h')

theorem registered_windowOf (declared : Json) (coins : EpochCoins) (manifests : List Json) (rounds : Option (List ℕ)) :
    get? (windowOf declared coins manifests rounds) "registered" =
      some (.arr ((windowCalls coins manifests rounds).toArray ++ declaredEntries declared)) := by
  unfold windowOf
  first
    | rfl
    | (simp [get?, Lean.Json.mkObj]; done)
    | (simp [get?, Lean.Json.mkObj, Std.TreeMap.Raw.get?_insert]; done)

/-- **A one-pass, one-operand run tied to a version-2 record: its operand is the declaration's.** The pass's every
record reads the operand `a`, which the pass commits under the root `x` and no other. -/
theorem declared_operand {i : Input} {pl : Plan} {declared : Json} {p : Pass} {a : ℕ} {x : ByteArray}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) (one : pl.passes = [p])
    (reads : ∀ u ∈ p.records, u.matmul.weight = a) (called : p.records ≠ []) (root : p.weightRoots = [(a, x)]) :
    Declares declared a x := by
  obtain ⟨t, ht⟩ := plan_tied hpl htie
  obtain ⟨t', ht, -⟩ := bind_ok ht
  obtain ⟨es, want, hreg, hwant, hE, hW⟩ := tieOf_holds ((wVersion_windowOf ..).trans version) t' ht
  have hes := Option.some.inj ((registered_windowOf ..).symm.trans hreg)
  simp only [Json.arr.injEq] at hes
  subst hes
  rw [Array.toList_append, List.filterMap_append, List.toList_toArray] at hE hW
  have hcallsGot : ∀ kv ∈ (windowCalls i.coins i.manifests i.rounds).filterMap tieKey,
      kv.1.startsWith "pearl-b/" = false := fun kv hkv => by
    obtain ⟨e, he, hk⟩ := List.mem_filterMap.1 hkv
    have := (List.mem_filter.1 he).2
    simpa [hk] using this
  unfold tieEntries at hwant
  obtain ⟨calls, hcalls, hwant⟩ := bind_ok hwant
  obtain ⟨out, hout, hw⟩ := bind_ok hwant
  cases hw
  have hload := (planMeans i pl hpl).2.1
  have hlen := (mapM_ok_get hload).1
  have hsnd : (i.manifests.zip pl.passes).map (·.2) = pl.passes := List.map_snd_zip hlen.le
  rw [hsnd] at hout
  have hss := (go_length _ _ _ hcalls).trans ((List.length_map _).symm.trans (congrArg List.length hsnd))
  have hzip : ∀ sp ∈ (i.rounds.getD (List.range (i.manifests.zip pl.passes).length)).zip pl.passes, sp.2 = p :=
    fun sp hsp => List.mem_singleton.1 (one ▸ (List.of_mem_zip hsp).2)
  obtain ⟨u, hu⟩ := List.exists_mem_of_ne_nil _ called
  have h0 : 0 < pl.passes.length := by rw [one]; simp
  have hm := List.mem_of_getElem? (List.getElem?_zip_eq_some (z := (_, pl.passes[0])).2
    ⟨List.getElem?_eq_getElem (hss ▸ h0), List.getElem?_eq_getElem h0⟩)
  have hp0 : pl.passes[0] = p := by simp [one]
  rw [hp0] at hm
  have hmem := List.mem_map_of_mem (f := (·.matmul)) hu
  obtain ⟨u', hu'⟩ := Option.isSome_iff_exists.1 ((List.find?_isSome (p := (·.weight == u.matmul.weight))).2
    ⟨_, hmem, beq_self_eq_true _⟩)
  obtain ⟨x', hx', hroot, -⟩ := tieWeights_holds hout _ hm u hu u' hu'
  rw [reads u hu] at hx' hroot
  have hrb : rootB p a = x := by simp [rootB, root]
  rw [hrb] at hroot
  obtain ⟨e, hgot, hf⟩ := hW _ (List.mem_append_right _ (mem_of_lookup hx'))
  have hnone : ((windowCalls i.coins i.manifests i.rounds).filterMap tieKey).lookup s!"pearl-b/{a}" = none := by
    cases hl : ((windowCalls i.coins i.manifests i.rounds).filterMap tieKey).lookup s!"pearl-b/{a}" with
    | none => rfl
    | some v =>
      have := hcallsGot _ (mem_of_lookup hl)
      rw [operand_named] at this
      cases this
  rw [List.lookup_append, hnone] at hgot
  refine ⟨⟨e, by simpa [declaredTied] using hgot, ?_⟩, fun kv hkv hsw => ?_⟩
  · have h := hf _ (mem_of_lookup hroot)
    cases hj : get? e "root" with
    | none => simp [heldField, hj, Want.holds, fieldIs] at h
    | some j =>
      cases j <;> simp [heldField, hj, Want.holds, fieldIs] at h
      rw [h]
  · rcases hE kv.1 (List.mem_map_of_mem (List.mem_append_right _ hkv)) with hl | hc
    · obtain ⟨x'', hx''⟩ := Option.isSome_iff_exists.1 hl
      rcases List.mem_append.1 (mem_of_lookup hx'') with hin | hin
      · have := go_calls _ _ _ hcalls _ hin
        rw [hsw] at this
        cases this
      · obtain ⟨sp, hsp, r, hr, e⟩ := tieWeights_named hout _ hin
        rw [hzip sp hsp] at hr
        rw [e, reads r hr]
    · rw [not_call_of_operand hsw] at hc
      cases hc

end Verity.Constructions.Pouw
