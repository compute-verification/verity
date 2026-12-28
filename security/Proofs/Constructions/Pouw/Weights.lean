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

/-- **A run tied to a version-2 record: its passes' operands are the declaration's.** Every operand a record of a
pass reads is registered by the declared part under that pass's root for it, and every operand the declared part
registers is read by a record of some pass. -/
theorem declared_operands_passes {i : Input} {pl : Plan} {declared : Json}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) :
    (∀ p ∈ pl.passes, ∀ u ∈ p.records, ∃ e, (declaredTied declared).lookup s!"pearl-b/{u.matmul.weight}" = some e ∧
      get? e "root" = some (.str (hex (rootB p u.matmul.weight)))) ∧
    ∀ kv ∈ declaredTied declared, kv.1.startsWith "pearl-b/" = true →
      ∃ p ∈ pl.passes, ∃ r ∈ p.records, kv.1 = s!"pearl-b/{r.matmul.weight}" := by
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
  refine ⟨fun p hp u hu => ?_, fun kv hkv hsw => ?_⟩
  · obtain ⟨a, ha, rfl⟩ := List.getElem_of_mem hp
    have hm := List.mem_of_getElem? (List.getElem?_zip_eq_some (z := (_, pl.passes[a])).2
      ⟨List.getElem?_eq_getElem (hss ▸ ha), List.getElem?_eq_getElem ha⟩)
    have hmem := List.mem_map_of_mem (f := (·.matmul)) hu
    obtain ⟨u', hu'⟩ := Option.isSome_iff_exists.1 ((List.find?_isSome (p := (·.weight == u.matmul.weight))).2
      ⟨_, hmem, beq_self_eq_true _⟩)
    obtain ⟨x', hx', hroot, -⟩ := tieWeights_holds hout _ hm u hu u' hu'
    obtain ⟨e, hgot, hf⟩ := hW _ (List.mem_append_right _ (mem_of_lookup hx'))
    have hnone : ((windowCalls i.coins i.manifests i.rounds).filterMap tieKey).lookup
        s!"pearl-b/{u.matmul.weight}" = none := by
      cases hl : ((windowCalls i.coins i.manifests i.rounds).filterMap tieKey).lookup
          s!"pearl-b/{u.matmul.weight}" with
      | none => rfl
      | some v =>
        have := hcallsGot _ (mem_of_lookup hl)
        rw [operand_named] at this
        cases this
    rw [List.lookup_append, hnone] at hgot
    refine ⟨e, by simpa [declaredTied] using hgot, ?_⟩
    have h := hf _ (mem_of_lookup hroot)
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
        exact ⟨sp.2, (List.of_mem_zip hsp).2, r, hr, e⟩
    · rw [not_call_of_operand hsw] at hc
      cases hc

/-- **A one-pass run tied to a version-2 record: its operands are the declaration's.** -/
theorem declared_operands {i : Input} {pl : Plan} {declared : Json} {p : Pass}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) (one : pl.passes = [p]) :
    (∀ u ∈ p.records, ∃ e, (declaredTied declared).lookup s!"pearl-b/{u.matmul.weight}" = some e ∧
      get? e "root" = some (.str (hex (rootB p u.matmul.weight)))) ∧
    ∀ kv ∈ declaredTied declared, kv.1.startsWith "pearl-b/" = true →
      ∃ r ∈ p.records, kv.1 = s!"pearl-b/{r.matmul.weight}" := by
  obtain ⟨h1, h2⟩ := declared_operands_passes hpl htie version
  refine ⟨h1 p (by rw [one]; exact List.mem_singleton_self p), fun kv hkv hsw => ?_⟩
  obtain ⟨q, hq, r, hr, e⟩ := h2 kv hkv hsw
  rw [one] at hq
  obtain rfl := List.mem_singleton.1 hq
  exact ⟨r, hr, e⟩

/-- **A one-pass, one-operand run tied to a version-2 record: its operand is the declaration's.** The pass's every
record reads the operand `a`, which the pass commits under the root `x` and no other. -/
theorem declared_operand {i : Input} {pl : Plan} {declared : Json} {p : Pass} {a : ℕ} {x : ByteArray}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) (one : pl.passes = [p])
    (reads : ∀ u ∈ p.records, u.matmul.weight = a) (called : p.records ≠ []) (root : p.weightRoots = [(a, x)]) :
    Declares declared a x := by
  obtain ⟨h1, h2⟩ := declared_operands hpl htie version one
  obtain ⟨u, hu⟩ := List.exists_mem_of_ne_nil _ called
  obtain ⟨e, he, hr⟩ := h1 u hu
  rw [reads u hu] at he hr
  have hrb : rootB p a = x := by simp [rootB, root]
  rw [hrb] at hr
  refine ⟨⟨e, he, hr⟩, fun kv hkv hsw => ?_⟩
  obtain ⟨r, hr', e'⟩ := h2 kv hkv hsw
  rw [e', reads r hr']
/-! ## Several operands -/

theorem mem_of_lookup_nat {β : Type} : ∀ {l : List (ℕ × β)} {k : ℕ} {v : β}, l.lookup k = some v → (k, v) ∈ l
  | [], _, _, h => by simp at h
  | (k', v') :: l, k, v, h => by
    rw [List.lookup_cons] at h
    split at h
    · rename_i hk
      cases h
      rw [beq_iff_eq.1 hk]
      exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (mem_of_lookup_nat h)

theorem lookup_of_mem {β : Type} : ∀ {l : List (ℕ × β)} {k : ℕ} {v : β}, (k, v) ∈ l → (l.map (·.1)).Nodup →
    l.lookup k = some v
  | (k', v') :: l, k, v, h, hd => by
    rw [List.map_cons, List.nodup_cons] at hd
    rw [List.lookup_cons]
    rcases List.mem_cons.1 h with e | ht
    · cases e
      simp
    · have hne : (k == k') = false := by
        rw [beq_eq_false_iff_ne]
        intro hkk
        exact hd.1 (List.mem_map.2 ⟨(k, v), ht, hkk⟩)
      rw [hne]
      exact lookup_of_mem ht hd.2

/-- The declared part registers the fixed operand `a` under the root `x`. -/
def Registers (declared : Json) (a : ℕ) (x : ByteArray) : Prop :=
  ∃ e, (declaredTied declared).lookup s!"pearl-b/{a}" = some e ∧ get? e "root" = some (.str (hex x))

/-- **The operands a one-pass run commits are exactly those its declaration registers**, each under the registered
root: the pass states a root for each operand a record reads and for no other, each once. -/
theorem mem_weightRoots_iff {i : Input} {pl : Plan} {declared : Json} {p : Pass}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) (one : pl.passes = [p])
    (read : ∀ ax ∈ p.weightRoots, ∃ u ∈ p.records, u.matmul.weight = ax.1)
    (committed : ∀ u ∈ p.records, (p.weightRoots.lookup u.matmul.weight).isSome)
    (distinct : (p.weightRoots.map (·.1)).Nodup) (a : ℕ) (x : ByteArray) :
    (a, x) ∈ p.weightRoots ↔ Registers declared a x := by
  obtain ⟨h1, h2⟩ := declared_operands hpl htie version one
  have fwd : ∀ a x, (a, x) ∈ p.weightRoots → Registers declared a x := fun a x hax => by
    obtain ⟨u, hu, hw⟩ := read _ hax
    obtain ⟨e, he, hr⟩ := h1 u hu
    have hw' : u.matmul.weight = a := hw
    rw [hw'] at he hr
    have hrb : rootB p a = x := by simp [rootB, lookup_of_mem hax distinct]
    rw [hrb] at hr
    exact ⟨e, he, hr⟩
  refine ⟨fwd a x, fun ⟨e, he, hr⟩ => ?_⟩
  obtain ⟨r, hr', hk⟩ := h2 _ (mem_of_lookup he) (operand_named a)
  obtain rfl := operand_inj hk
  obtain ⟨x₀, hx₀⟩ := Option.isSome_iff_exists.1 (committed r hr')
  have hmem := mem_of_lookup_nat hx₀
  obtain ⟨e₀, he₀, hr₀⟩ := fwd _ _ hmem
  cases he.symm.trans he₀
  have := hr.symm.trans hr₀
  simp only [Option.some.injEq, Json.str.injEq] at this
  rw [hex_inj this]
  exact hmem

/-- The fixed operands' root reads the stated roots as a set: it is one for two lists of the same roots, each operand
once. -/
theorem weightsRoot_perm {l l' : List (ℕ × ByteArray)} (hp : l.Perm l') (hd : (l.map (·.1)).Nodup) :
    PouwCommit.weightsRoot l = PouwCommit.weightsRoot l' := by
  have strict : ∀ m : List (ℕ × ByteArray), (m.map (·.1)).Nodup →
      (m.mergeSort fun a b => decide (a.1 ≤ b.1)).Pairwise fun a b => a.1 < b.1 := fun m hm => by
    have hle := List.pairwise_mergeSort (le := fun a b : ℕ × ByteArray => decide (a.1 ≤ b.1))
      (fun a b c h h' => by simp at h h' ⊢; omega) (fun a b => by simp; omega) m
    have hnd : ((m.mergeSort fun a b => decide (a.1 ≤ b.1)).map (·.1)).Nodup :=
      ((List.mergeSort_perm m _).map (·.1)).nodup_iff.2 hm
    have hne : (m.mergeSort fun a b => decide (a.1 ≤ b.1)).Pairwise fun a b => a.1 ≠ b.1 :=
      List.pairwise_map.1 hnd
    exact (hle.and hne).imp fun ⟨h, h'⟩ => lt_of_le_of_ne (by simpa using h) h'
  have hsort : (l.mergeSort fun a b => decide (a.1 ≤ b.1)) = l'.mergeSort fun a b => decide (a.1 ≤ b.1) :=
    List.Perm.eq_of_pairwise (fun a b _ _ h h' => absurd h (Nat.lt_asymm h')) (strict l hd)
      (strict l' ((hp.map (·.1)).nodup_iff.1 hd))
      ((List.mergeSort_perm l _).trans (hp.trans (List.mergeSort_perm l' _).symm))
  unfold PouwCommit.weightsRoot PouwCommit.foldRoots
  simp only [hsort]

end Verity.Constructions.Pouw
