module

public import Proofs.Constructions.Pouw.Relation
public import Proofs.Properties.Pouw.PearlPlus.Verdict

/-!
# PoUW, no call is in two records

`plan` holds every manifest call to its place (`passesPlaced`): a call's index is `round * 2^16 + position`, one round a
pass, no round twice. `load` keeps each call's index in its record (`load_shaped`). So an index names its pass and its
record (`indicesPlaced`).
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-! ## `load` keeps the indices -/

/-- What every value `x` returns satisfies. -/
def Ret {ε α : Type} (P : α → Prop) (x : Except ε α) : Prop := ∀ a, x = .ok a → P a

theorem Ret.bind {ε α β : Type} {P : β → Prop} {x : Except ε α} {f : α → Except ε β}
    (h : ∀ a, x = .ok a → Ret P (f a)) : Ret P (x >>= f) := fun b hb => by
  obtain ⟨a, ha, hb⟩ := bind_ok hb
  exact h a ha b hb

theorem Ret.error {ε α : Type} {P : α → Prop} {e : ε} : Ret P (.error e : Except ε α) := fun _ h => by cases h

theorem Ret.pure {ε α : Type} {P : α → Prop} {a : α} (h : P a) : Ret P (.ok a : Except ε α) := fun _ h' => by
  cases h'; exact h

theorem mapM_ok_get {ε α β : Type} {f : α → Except ε β} : ∀ {l : List α} {bs : List β}, l.mapM f = .ok bs →
    bs.length = l.length ∧ ∀ (j : ℕ) (b : β), bs[j]? = some b → ∃ a, l[j]? = some a ∧ f a = .ok b
  | [], bs, h => by cases h; exact ⟨rfl, fun j b h => by simp at h⟩
  | a :: l, bs, h => by
    rw [List.mapM_cons] at h
    obtain ⟨b, hb, h⟩ := bind_ok h
    obtain ⟨bs', hbs, h⟩ := bind_ok h
    cases h
    obtain ⟨h1, h2⟩ := mapM_ok_get hbs
    refine ⟨congrArg (· + 1) h1, fun j b' hj => ?_⟩
    cases j with
    | zero => cases hj; exact ⟨a, rfl, hb⟩
    | succ j => exact h2 j b' hj

/-- A pass's record `pos` is of its manifest's call `pos`, with that call's index. -/
def Indexed (man : Json) (p : Pass) : Prop :=
  ∀ us, get? man "matmuls" = some (.arr us) → ∀ (pos : ℕ) (r : UnitRecord), p.records[pos]? = some r →
    ∃ u j, us.toList[pos]? = some u ∧ get? u "index" = some j ∧ natOf? j = some r.matmul.index

theorem Ret.refuse {α β : Type} {P : β → Prop} {t w : String} {f : α → Except Refusal β} : Ret P (refuse t w >>= f) :=
  Ret.error

theorem Ret.ite {ε α : Type} {P : α → Prop} {c : Prop} [Decidable c] {x y : Except ε α} (hx : Ret P x) (hy : Ret P y) :
    Ret P (if c then x else y) := by split <;> assumption

theorem key_ok {j v : Json} {k : String} (h : key j k = .ok v) : get? j k = some v := by
  unfold key at h
  split at h
  · rename_i hv; cases h; exact hv
  · cases h

theorem matmulOf_index (u : Json) :
    Ret (fun mm => ∃ j, get? u "index" = some j ∧ natOf? j = some mm.index) (matmulOf u) := by
  unfold matmulOf
  refine .bind fun j hj => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => ?_
  refine .ite .refuse ?_
  dsimp only
  split
  · rename_i hi _
    exact .ite (.pure ⟨j, key_ok hj, hi⟩) .error
  · exact .error

/-- `load`'s records are of the manifest's calls (`Indexed`), and one fixed operand's calls have one shape
(`workloadReason`). -/
def Shaped (man : Json) (p : Pass) : Prop :=
  Indexed man p ∧ workloadReason (p.records.map (·.matmul)) = none

theorem shaped_of {man : Json} {us : Array Json} {mms : List Matmul} {p : Pass} {F : Json × Matmul → Except Refusal UnitRecord}
    (hm : key man "matmuls" = .ok (.arr us)) (hmms : us.toList.mapM matmulOf = .ok mms)
    (hr : (us.toList.zip mms).mapM F = .ok p.records) (hw : workloadReason mms = none)
    (hF : ∀ q, Ret (fun r => r.matmul = q.2) (F q)) : Shaped man p := by
  refine ⟨fun us' hus' pos r hpos => ?_, ?_⟩
  swap
  · obtain ⟨hl, hg⟩ := mapM_ok_get hr
    have hl' := (mapM_ok_get hmms).1
    rw [← hw]
    congr 1
    refine List.ext_getElem (by simp [hl, hl']) fun j h1 h2 => ?_
    obtain ⟨q, hq, hFq⟩ := hg j _ (List.getElem?_eq_getElem (by simpa using h1))
    rw [List.getElem_map, hF q _ hFq]
    exact Option.some.inj ((List.getElem?_zip_eq_some.1 hq).2.symm.trans (List.getElem?_eq_getElem h2))
  cases (key_ok hm).symm.trans hus'
  obtain ⟨⟨u, mm⟩, hq, hFq⟩ := (mapM_ok_get hr).2 pos r hpos
  obtain ⟨hu, hmm⟩ := List.getElem?_zip_eq_some.1 hq
  obtain ⟨u', hu', hmm'⟩ := (mapM_ok_get hmms).2 pos mm hmm
  cases hu.symm.trans hu'
  obtain ⟨j, hj, hj'⟩ := matmulOf_index u mm hmm'
  exact ⟨u, j, hu, hj, by rw [hj', hF _ r hFq]⟩

theorem none_of {α : Type} {o : Option α} (h : ∀ a, o = some a → False) : o = none :=
  Option.eq_none_iff_forall_not_mem.2 h

set_option maxHeartbeats 800000 in
theorem load_shaped (coins : EpochCoins) (man : Json) : Ret (Shaped man) (load coins man) := by
  unfold load throwRefusal
  refine .bind fun _ _ => ?_
  split
  · exact .error
  refine .bind fun _ _ => .bind fun _ hm => ?_
  dsimp only
  split
  case h_2 => exact .refuse
  refine .bind fun us hus => .bind fun mms hmms => .bind fun _ _ => ?_
  cases hus
  iterate 2 repeat' first
    | exact .error
    | exact .refuse
    | (refine .bind fun _ _ => ?_)
    | (refine .ite .refuse ?_)
    | exact .pure rfl
    | refine .pure (shaped_of hm hmms (by assumption) (none_of (by assumption)) fun q => ?_)
    | (refine .ite ?_ ?_)
    | split

/-! ## The places -/

/-- The calls of a pass's manifest, in round `s`, hold their places' indices. -/
def Placed (s : ℕ) (man : Json) : Prop := ∃ us, get? man "matmuls" = some (.arr us) ∧
  ∀ (c : ℕ) (u : Json), us.toList[c]? = some u →
    ∃ want, callPlace s c = .ok want ∧ (get? u "index" >>= jsonInt?) = some (want : ℤ)

/-- A search loop finds something, or goes through its list, each step keeping the invariant. -/
theorem forIn_through {α β γ : Type} (I : List α → γ → Prop)
    (f : α → Option (Option β) × γ → Id (ForInStep (Option (Option β) × γ)))
    (hf : ∀ L a g, I L g → (∃ g', f a (none, g) = .yield (none, g') ∧ I (L ++ [a]) g') ∨
      ∃ v g', f a (none, g) = .done (some (some v), g')) :
    ∀ (l L : List α) (g : γ) (res : Option (Option β) × γ), (forIn l (none, g) f : Id _) = res → I L g →
      (∃ v, res.1 = some (some v)) ∨ res.1 = none ∧ ∃ g', I (L ++ l) g'
  | [], L, g, _, hres, h => .inr ⟨congrArg Prod.fst hres.symm, g, by rwa [List.append_nil]⟩
  | a :: l, L, g, res, hres, h => by
    rw [List.forIn_cons] at hres
    rcases hf L a g h with ⟨g', he, hI⟩ | ⟨v, g', he⟩
    · rw [he] at hres
      rw [List.append_cons]
      exact forIn_through I f hf l (L ++ [a]) g' res hres hI
    · rw [he] at hres
      exact .inl ⟨v, congrArg Prod.fst hres.symm⟩

theorem passesPlaced_means {mans : List Json} {rounds : Option (List ℕ)} (h : passesPlaced mans rounds = none) :
    ∃ ss : List ℕ, ss.length = mans.length ∧ ss.Nodup ∧
      ∀ (a s : ℕ) (man : Json), ss[a]? = some s → mans[a]? = some man → Placed s man := by
  unfold passesPlaced at h
  dsimp only at h
  generalize rounds.getD (List.range mans.length) = ss at h
  split at h
  · cases h
  rename_i hlen
  have hlen : ss.length = mans.length := by simpa using hlen
  dsimp only [bind, Id.run] at h
  generalize hres : forIn (m := Id) (mans.zip ss).zipIdx _ _ = res at h
  rcases forIn_through (fun L (held : List (ℕ × ℕ)) => (∀ x ∈ L, held.lookup x.1.2 ≠ none) ∧
    (L.map (·.1.2)).Nodup ∧ ∀ x ∈ L, Placed x.1.2 x.1.1) _ (by
      rintro L ⟨⟨m, s⟩, p⟩ held ⟨h1, h2, h3⟩
      dsimp only
      split
      case h_2 => exact .inr ⟨_, _, rfl⟩
      rename_i us _ hus
      split
      case isFalse => exact .inr ⟨_, _, rfl⟩
      split
      · exact .inr ⟨_, _, rfl⟩
      rename_i hs
      have hs : held.lookup s = none := Option.eq_none_iff_forall_not_mem.2 hs
      generalize hin : forIn (m := Id) us.toList.zipIdx _ _ = r
      rcases forIn_through (fun (L : List (Json × ℕ)) (_ : Unit) => ∀ x ∈ L, ∃ want,
        callPlace s x.2 = .ok want ∧ (get? x.1 "index" >>= jsonInt?) = some (want : ℤ)) _ (by
          rintro L ⟨u, c⟩ _ hL
          dsimp only
          split
          · exact .inr ⟨_, _, rfl⟩
          · rename_i want hw
            split
            · exact .inr ⟨_, _, rfl⟩
            · rename_i hi
              refine .inl ⟨_, rfl, fun x hx => ?_⟩
              rcases List.mem_append.1 hx with hx | hx
              · exact hL x hx
              · obtain rfl := List.mem_singleton.1 hx
                exact ⟨want, hw, by simpa using hi⟩) _ [] () r hin (by simp) with ⟨v, hv⟩ | ⟨hv, -, hall⟩
      · rw [hv]; exact .inr ⟨_, _, rfl⟩
      rw [hv]
      refine .inl ⟨_, rfl, fun x hx => ?_, ?_, fun x hx => ?_⟩
      · rw [List.lookup_cons]
        split
        · simp
        · rename_i hne
          rcases List.mem_append.1 hx with hx | hx
          · exact h1 x hx
          · simp [List.mem_singleton.1 hx] at hne
      · rw [List.map_append, List.nodup_append]
        refine ⟨h2, by simp, fun a ha b hb hab => ?_⟩
        obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ha
        simp only [List.map_cons, List.map_nil, List.mem_singleton] at hb
        exact h1 x hx (hab.trans hb ▸ hs)
      · rcases List.mem_append.1 hx with hx | hx
        · exact h3 x hx
        · obtain rfl := List.mem_singleton.1 hx
          exact ⟨us, hus, fun c u hc => hall (u, c) (List.mem_zipIdx_iff_getElem?.2 hc)⟩) _ [] [] res hres
    (by simp) with ⟨v, hv⟩ | ⟨-, held, -, h2, h3⟩
  · rw [hv] at h; cases h
  refine ⟨ss, hlen, ?_, fun a s man hs hman => ?_⟩
  · have : ((mans.zip ss).zipIdx.map (·.1.2)) = ss := by
      apply List.ext_getElem <;> simp [hlen]
    simpa [this] using h2
  · exact h3 ((man, s), a) (List.mem_zipIdx_iff_getElem?.2 (List.getElem?_zip_eq_some.2 ⟨hman, hs⟩))

/-- `RunLayout.index_inj`, discharged: **no call is in two records** of a planned run. -/
theorem indicesPlaced {i : Input} {pl : Plan} (h : plan i = .ok pl) {a a' pos pos' : ℕ} {p p' : Pass} {r r' : UnitRecord}
    (hp : pl.passes[a]? = some p) (hr : p.records[pos]? = some r) (hp' : pl.passes[a']? = some p')
    (hr' : p'.records[pos']? = some r') (hi : r.matmul.index = r'.matmul.index) : a = a' ∧ pos = pos' := by
  obtain ⟨hplaced, hload, -⟩ := planMeans i pl h
  obtain ⟨ss, hlen, hnd, hall⟩ := passesPlaced_means hplaced
  have key : ∀ {a pos : ℕ} {p : Pass} {r : UnitRecord}, pl.passes[a]? = some p → p.records[pos]? = some r →
      ∃ s, ss[a]? = some s ∧ pos < 2 ^ 16 ∧ r.matmul.index = s * 2 ^ 16 + pos := fun {a pos p r} hp hr => by
    obtain ⟨man, hman, hl⟩ := (mapM_ok_get hload).2 a p hp
    have hlt : a < ss.length := hlen ▸ (List.getElem?_eq_some_iff.1 hman).1
    refine ⟨ss[a], List.getElem?_eq_getElem hlt, ?_⟩
    obtain ⟨us, hus, hc⟩ := hall a _ man (List.getElem?_eq_getElem hlt) hman
    obtain ⟨u, j, hu, hj, hn⟩ := (load_shaped _ man p hl).1 us hus pos r hr
    obtain ⟨want, hw, hidx⟩ := hc pos u hu
    unfold callPlace at hw
    split at hw
    · rename_i hlt
      cases hw
      rw [hj] at hidx
      have hj' : jsonInt? j = some _ := hidx
      unfold natOf? at hn
      rw [hj'] at hn
      rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hlt
      dsimp only at hn
      rw [ite_eq_left (Int.natCast_nonneg _), Int.toNat_natCast, Option.some.injEq] at hn
      exact ⟨hlt.2, hn.symm⟩
    · cases hw
  obtain ⟨s, hs, h1, h2⟩ := key hp hr
  obtain ⟨s', hs', h1', h2'⟩ := key hp' hr'
  obtain ⟨rfl, rfl⟩ : s = s' ∧ pos = pos' := by omega
  exact ⟨(List.Nodup.getElem?_inj (List.getElem?_eq_some_iff.1 hs).1 hnd).1 (hs.trans hs'.symm), rfl⟩

end Verity.Constructions.Pouw
