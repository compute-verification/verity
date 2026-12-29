import Proofs.Constructions.Lists
import Proofs.Constructions.Pouw.Extract
import Proofs.Constructions.Pouw.Graph

/-!
# PoUW, what a version-2 window record holds a run to

`plan` with a window record W at version 2 holds every pass's fixed operands to W's one entry for each. Read off the
deployed loops: what `tieWeights` and `tieEntries` want of W (`tieEntries_holds`), and `tieOf`'s accept, that W's tied
entries are the wanted ones, each holding the wanted fields (`tieOf_holds`). So the operands a tied run's passes commit
are those the record's declared part registers, each under its root (`declared_operands_passes`), and their root reads
the stated roots as a set (`weightsRoot_perm`). A W that states no version ties the calls alone, and nothing here holds
of its fixed operands.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Lean (Json)

/-! ## The wanted entries -/

instance : LawfulBEq Want where
  rfl {a} := by cases a with
    | str s => exact beq_self_eq_true s
    | nat n => exact beq_self_eq_true n
  eq_of_beq {a b} h := by
    cases a <;> cases b <;> first | exact congrArg _ (beq_iff_eq.1 h) | cases h

theorem forIn_ok_through {ε α σ : Type} (I : List α → σ → Prop) (f : α → σ → Except ε (ForInStep σ))
    (hf : ∀ L a g s, I L g → f a g = .ok s → ∃ g', s = .yield g' ∧ I (L ++ [a]) g') :
    ∀ (l L : List α) (g r : σ), forIn l g f = .ok r → I L g → I (L ++ l) r
  | [], L, g, r, h, hI => by cases h; rwa [List.append_nil]
  | a :: l, L, g, r, h, hI => by
    rw [List.forIn_cons] at h
    obtain ⟨s, hs, h⟩ := bind_ok h
    obtain ⟨g', rfl, hI'⟩ := hf L a g s hI hs
    rw [List.append_cons]
    exact forIn_ok_through I f hf l _ g' r h hI'

theorem lookup_append_some {β : Type} {l l' : List (String × β)} {v : String} {x : β} (h : l.lookup v = some x) :
    (l ++ l').lookup v = some x := by
  rw [List.lookup_append, h]; rfl

/-- **What `tieWeights` wants**: for every fixed operand a pass's record reads, an entry with that pass's root for it, and
no entry of another name. -/
theorem tieWeights_holds {ps : List (ℕ × Pass)} {out : List (String × TieEntry)} (h : tieWeights ps = .ok out) :
    (∀ sp ∈ ps, ∀ r ∈ sp.2.records, ∃ x, out.lookup s!"pearl-b/{r.matmul.weight}" = some x ∧
      x.lookup "root" = some (.str (hex (rootB sp.2 r.matmul.weight)))) ∧
      ∀ kv ∈ out, ∃ sp ∈ ps, ∃ r ∈ sp.2.records, kv.1 = s!"pearl-b/{r.matmul.weight}" := by
  unfold tieWeights at h
  obtain ⟨out', h, he⟩ := bind_ok h
  cases he
  refine forIn_ok_through (fun L (out : List (String × TieEntry)) =>
    (∀ sp ∈ L, ∀ r ∈ sp.2.records, ∃ x, out.lookup s!"pearl-b/{r.matmul.weight}" = some x ∧
      x.lookup "root" = some (.str (hex (rootB sp.2 r.matmul.weight)))) ∧
      ∀ kv ∈ out, ∃ sp ∈ L, ∃ r ∈ sp.2.records, kv.1 = s!"pearl-b/{r.matmul.weight}") _ (by
      rintro L ⟨s, p⟩ g st ⟨hL, hN⟩ hst
      dsimp only at hst
      obtain ⟨g', hin, hst⟩ := bind_ok hst
      cases hst
      obtain ⟨keep, holds, named⟩ := forIn_ok_through (fun D (g' : List (String × TieEntry)) =>
        (∀ v x, g.lookup v = some x → g'.lookup v = some x) ∧
          (∀ w ∈ D, w ∈ p.records.map (·.matmul.weight) → ∃ x, g'.lookup s!"pearl-b/{w}" = some x ∧
            x.lookup "root" = some (.str (hex (rootB p w)))) ∧
          ∀ kv ∈ g', kv ∈ g ∨ ∃ r ∈ p.records, kv.1 = s!"pearl-b/{r.matmul.weight}") _ (by
          rintro D w o st ⟨h1, h2, h3⟩ hst
          split at hst
          case h_2 hn =>
            cases hst
            refine ⟨_, rfl, h1, List.forall_mem_append.2 ⟨h2, List.forall_mem_singleton.2 fun hw => ?_⟩, h3⟩
            obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hw
            obtain ⟨u, hu⟩ := Option.isSome_iff_exists.1 ((List.find?_isSome (p := (·.weight == r.matmul.weight))).2
              ⟨_, List.mem_map_of_mem (f := (·.matmul)) hr, beq_self_eq_true _⟩)
            exact absurd hu (hn u)
          case h_1 u hu =>
          obtain ⟨d, -, hst⟩ := bind_ok hst
          split at hst
          · rename_i hlk
            cases hst
            refine ⟨_, rfl, fun v x hv => lookup_append_some (h1 v x hv), List.forall_mem_append.2 ⟨fun w' hw' hr => ?_,
              List.forall_mem_singleton.2 fun _ => ⟨_, by rw [List.lookup_append, hlk]; simp; rfl, rfl⟩⟩,
              List.forall_mem_append.2 ⟨h3, List.forall_mem_singleton.2 (.inr ?_)⟩⟩
            · obtain ⟨x, hx, hx'⟩ := h2 w' hw' hr
              exact ⟨x, lookup_append_some hx, hx'⟩
            · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 (List.mem_of_find?_eq_some hu)
              exact ⟨r, hr, by rw [show r.matmul.weight = w by simpa using List.find?_some hu]⟩
          · rename_i y hlk
            split at hst
            · cases hst
            rename_i hne
            cases hst
            exact ⟨_, rfl, h1, List.forall_mem_append.2 ⟨h2, List.forall_mem_singleton.2 fun _ =>
              ⟨y, hlk, by rw [eq_of_not_bne hne]; rfl⟩⟩, h3⟩) _ [] g g' hin ⟨fun _ _ => id, by simp, fun _ => .inl⟩
      refine ⟨_, rfl, List.forall_mem_append.2 ⟨fun sp hsp r hr => ?_, List.forall_mem_singleton.2 fun r hr =>
        holds _ ?_ (List.mem_map_of_mem (f := (·.matmul.weight)) hr)⟩, fun kv hkv => ?_⟩
      · obtain ⟨x, hx, hx'⟩ := hL sp hsp r hr
        exact ⟨x, keep _ _ hx, hx'⟩
      · rw [List.nil_append, (Properties.Poub.qsort_toList_perm _ _).mem_iff, List.toList_toArray, List.mem_eraseDups]
        exact List.mem_map_of_mem (List.mem_map_of_mem hr)
      · rcases named kv hkv with hkv | hr
        · obtain ⟨sp, hsp, hr⟩ := hN kv hkv
          exact ⟨sp, List.mem_append_left _ hsp, hr⟩
        · exact ⟨(s, p), List.mem_append_right _ (List.mem_singleton_self _), hr⟩) ps [] [] out h (by simp)

/-! ### The values' names -/

theorem operandPrefix : (toString "pearl-b/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'b', '/'] := by rfl
theorem activationPrefix : (toString "pearl-a/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'a', '/'] := by rfl
theorem outputPrefix : (toString "pearl-y/").toList = ['p', 'e', 'a', 'r', 'l', '-', 'y', '/'] := by rfl

/-- A fixed operand's name names one operand. -/
theorem operand_inj {a b : ℕ} (h : s!"pearl-b/{a}" = s!"pearl-b/{b}") : a = b := by
  have h' : a.repr = b.repr := by simpa using h
  have := congrArg String.toNat? h'
  simpa [Nat.toNat?_repr] using this

theorem operand_named (a : ℕ) : (s!"pearl-b/{a}").startsWith "pearl-b/" = true := by
  simp [operandPrefix]

theorem activation_not_operand (s c : ℕ) : (s!"pearl-a/{s}/{c}").startsWith "pearl-b/" = false := by
  simp [activationPrefix, List.cons_prefix_cons]

theorem output_not_operand (s c : ℕ) : (s!"pearl-y/{s}/{c}").startsWith "pearl-b/" = false := by
  simp [outputPrefix, List.cons_prefix_cons]

/-- **No call's entry is named as a fixed operand's**, and each round has its pass. -/
theorem go_calls : ∀ (ss : List ℕ) (passes : List (Json × Pass)) (out : List (String × TieEntry)),
    tieEntries.go ss passes = .ok out →
      ss.length = passes.length ∧ ∀ kv ∈ out, kv.1.startsWith "pearl-b/" = false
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
          exact ⟨_, rfl, List.forall_mem_append.2 ⟨hI, List.forall_mem_cons.2 ⟨activation_not_operand s c,
            List.forall_mem_singleton.2 (output_not_operand s c)⟩⟩⟩
        · obtain ⟨_, h', -⟩ := bind_ok hs
          cases h'
    exact ⟨congrArg (· + 1) ih.1, List.forall_mem_append.2 ⟨hc, ih.2⟩⟩

/-- **The entries a version-2 record must hold**: the calls', then one of each fixed operand the passes read, under the
root of every pass that reads it. -/
theorem tieEntries_holds {passes : List (Json × Pass)} {rounds : Option (List ℕ)} {want : List (String × TieEntry)}
    (h : tieEntries passes rounds true = .ok want) :
    ∃ calls out, want = calls ++ out ∧ (∀ kv ∈ calls, kv.1.startsWith "pearl-b/" = false) ∧
      (∀ p ∈ passes.map (·.2), ∀ r ∈ p.records, ∃ x, out.lookup s!"pearl-b/{r.matmul.weight}" = some x ∧
        x.lookup "root" = some (.str (hex (rootB p r.matmul.weight)))) ∧
      ∀ kv ∈ out, ∃ p ∈ passes.map (·.2), ∃ r ∈ p.records, kv.1 = s!"pearl-b/{r.matmul.weight}" := by
  obtain ⟨calls, hcalls, h⟩ := bind_ok h
  obtain ⟨out, hout, h⟩ := bind_ok h
  cases h
  obtain ⟨holds, named⟩ := tieWeights_holds hout
  obtain ⟨len, hcalls⟩ := go_calls _ _ _ hcalls
  refine ⟨calls, out, rfl, hcalls, fun p hp r hr => ?_, fun kv hkv => ?_⟩
  · have hp : p ∈ ((rounds.getD (List.range passes.length)).zip (passes.map (·.2))).map (·.2) := by
      rwa [List.map_snd_zip (by simp [len])]
    obtain ⟨sp, hsp, rfl⟩ := List.mem_map.1 hp
    exact holds sp hsp r hr
  · obtain ⟨sp, hsp, hr⟩ := named kv hkv
    exact ⟨sp.2, (List.of_mem_zip hsp).2, hr⟩

/-! ## The tie -/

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
    by_contra hc
    rw [not_or, Option.not_isSome_iff_eq_none, Bool.not_eq_true] at hc
    exact hno (by simp [hc.1, hc.2])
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
          refine ⟨_, rfl, List.forall_mem_append.2 ⟨hI, List.forall_mem_singleton.2 ⟨e, he, fun kw hkw => ?_⟩⟩⟩
          have hnil : bad = [] := by simpa using hb
          have := List.filterMap_eq_nil_iff.1 hnil kw hkw
          by_contra hc
          simp [held] at this
          exact hc (by simpa [heldField] using this)
      · obtain ⟨_, h', -⟩ := bind_ok hs
        cases h'

/-- A plan's passes were tied to the W its input carries. -/
theorem plan_tied {i : Input} {pl : Plan} {w : Json} (h : plan i = .ok pl) (hw : i.tie = some w) :
    ∃ t, tieAt i.load w (i.manifests.zip pl.passes) i.rounds i.dropped = .ok t :=
  (plan_ok h).2.2.2.2.1 w hw

/-! ## The declared part's operands -/

/-- A value named as a fixed operand's is no call's. -/
theorem not_call_of_operand {v : String} (h : v.startsWith "pearl-b/" = true) :
    (TIE_CALLS.any fun t => v.startsWith t) = false := by
  simp [TIE_CALLS] at h ⊢
  constructor <;> intro h2 <;>
    · have := List.prefix_of_prefix_length_le h2 h (by simp)
      simp [List.cons_prefix_cons] at this

/-- The declared part's tied entries, as `tieOf` reads them. -/
def declaredTied (declared : Json) : List (String × Json) := (declaredEntries declared).toList.filterMap tieKey

/-- The assembled record states the version its declared part states. -/
theorem wVersion_windowOf (w : Lean.Json) (coins : EpochCoins) (manifests : List Lean.Json) (rounds : Option (List ℕ)) :
    wVersion (windowOf w coins manifests rounds) = wVersion w := by
  have h : get? (windowOf w coins manifests rounds) "window" = some ((get? w "window").getD .null) := by
    unfold windowOf
    rfl
  unfold wVersion
  rw [h]
  cases get? w "window" <;> rfl

theorem registered_windowOf (declared : Json) (coins : EpochCoins) (manifests : List Json) (rounds : Option (List ℕ)) :
    get? (windowOf declared coins manifests rounds) "registered" =
      some (.arr ((windowCalls coins manifests rounds).toArray ++ declaredEntries declared)) := by
  unfold windowOf
  rfl

/-- The declared part registers the fixed operand `a` under the root `x`. -/
def Registers (declared : Json) (a : ℕ) (x : ByteArray) : Prop :=
  ∃ e, (declaredTied declared).lookup s!"pearl-b/{a}" = some e ∧ get? e "root" = some (.str (hex x))

/-- **A run tied to a version-2 record: its passes' operands are the declaration's.** Every operand a record of a
pass reads is registered by the declared part under that pass's root for it, and every operand the declared part
registers is read by a record of some pass. -/
theorem declared_operands_passes {i : Input} {pl : Plan} {declared : Json}
    (hpl : plan i = .ok pl) (htie : i.tie = some (windowOf declared i.coins i.manifests i.rounds))
    (version : wVersion declared = .ok W_VERSION) :
    (∀ p ∈ pl.passes, ∀ u ∈ p.records, Registers declared u.matmul.weight (rootB p u.matmul.weight)) ∧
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
  obtain ⟨calls, out, rfl, hcalls, holds, named⟩ := tieEntries_holds hwant
  have hsnd : (i.manifests.zip pl.passes).map (·.2) = pl.passes :=
    List.map_snd_zip (mapM_ok_get (planMeans i pl hpl).2.1).1.le
  refine ⟨fun p hp u hu => ?_, fun kv hkv hsw => ?_⟩
  · obtain ⟨x', hx', hroot⟩ := holds p (hsnd.symm ▸ hp) u hu
    obtain ⟨e, hgot, hf⟩ := hW _ (List.mem_append_right _ (mem_of_lookup hx'))
    have hnone : ((windowCalls i.coins i.manifests i.rounds).filterMap tieKey).lookup
        s!"pearl-b/{u.matmul.weight}" = none := List.lookup_eq_none_iff.2 fun kv hkv => bne_iff_ne.2 fun e => by
      have := hcallsGot kv hkv
      rw [← e, operand_named] at this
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
      · have := hcalls _ hin
        rw [hsw] at this
        cases this
      · exact hsnd ▸ named _ hin
    · rw [not_call_of_operand hsw] at hc
      cases hc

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

theorem sorted_operands (l : List (ℕ × ByteArray)) :
    (l.mergeSort fun a b => decide (a.1 ≤ b.1)).Pairwise fun a b => a.1 ≤ b.1 :=
  (List.pairwise_mergeSort (fun a b c h h' => by simp at h h' ⊢; omega) (fun a b => by simp; omega) l).imp
    fun h => by simpa using h

/-- The fixed operands' root reads the stated roots as a set: it is one for two lists of the same roots, each operand
once. -/
theorem weightsRoot_perm {l l' : List (ℕ × ByteArray)} (hp : l.Perm l') (hd : (l.map (·.1)).Nodup) :
    PouwCommit.weightsRoot l = PouwCommit.weightsRoot l' := by
  have strict : ∀ m : List (ℕ × ByteArray), (m.map (·.1)).Nodup →
      (m.mergeSort fun a b => decide (a.1 ≤ b.1)).Pairwise fun a b => a.1 < b.1 := fun m hm =>
    ((sorted_operands m).and (List.pairwise_map.1 (((List.mergeSort_perm m _).map (·.1)).nodup_iff.2 hm))).imp
      fun ⟨h, h'⟩ => lt_of_le_of_ne h h'
  have hsort : (l.mergeSort fun a b => decide (a.1 ≤ b.1)) = l'.mergeSort fun a b => decide (a.1 ≤ b.1) :=
    List.Perm.eq_of_pairwise (fun a b _ _ h h' => absurd h (Nat.lt_asymm h')) (strict l hd)
      (strict l' ((hp.map (·.1)).nodup_iff.1 hd))
      ((List.mergeSort_perm l _).trans (hp.trans (List.mergeSort_perm l' _).symm))
  unfold PouwCommit.weightsRoot PouwCommit.foldRoots
  simp only [hsort]

end Verity.Constructions.Pouw
