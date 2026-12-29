module

public import Proofs.Constructions.Pouw.Extract

/-!
# PoUW, the window record's tie makes each fixed operand one

`plan` with a window record W at version 2 holds every pass's fixed operands to W's one entry for each (`tieWeights`):
its root and its `n`. A W that states no version ties the
calls alone, and nothing here holds of its fixed operands.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-! ## `tieWeights` -/

instance : LawfulBEq Want where
  rfl {a} := by cases a with
    | str s => exact beq_self_eq_true s
    | nat n => exact beq_self_eq_true n
  eq_of_beq {a b} h := by
    cases a <;> cases b <;> first | exact congrArg _ (beq_iff_eq.1 h) | cases h

/-- W's one entry `x` for fixed operand `w`, as pass `p` whose call `u` reads it wants it: its root and its `n`. -/
def Wants (p : Pass) (w : ℕ) (u : Matmul) (x : TieEntry) : Prop :=
  x.lookup "root" = some (.str (hex (rootB p w))) ∧ x.lookup "leaves" = some (.nat u.n)

/-- `out` holds an entry pass `p` wants for fixed operand `w`. -/
def Holds (out : List (String × TieEntry)) (p : Pass) (w : ℕ) : Prop :=
  ∀ u, (p.records.map (·.matmul)).find? (·.weight == w) = some u → ∃ x, out.lookup s!"pearl-b/{w}" = some x ∧ Wants p w u x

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

theorem tieWeights_holds {ps : List (ℕ × Pass)} {out : List (String × TieEntry)} (h : tieWeights ps = .ok out) :
    ∀ sp ∈ ps, ∀ r ∈ sp.2.records, Holds out sp.2 r.matmul.weight := by
  unfold tieWeights at h
  obtain ⟨out', h, he⟩ := bind_ok h
  cases he
  have := forIn_ok_through (fun L (out : List (String × TieEntry)) =>
    ∀ sp ∈ L, ∀ r ∈ sp.2.records, Holds out sp.2 r.matmul.weight) _ (by
      rintro L ⟨s, p⟩ g st hL hst
      dsimp only at hst
      obtain ⟨g', hin, hst⟩ := bind_ok hst
      cases hst
      have hJ := forIn_ok_through (fun D (g' : List (String × TieEntry)) =>
        (∀ v x, g.lookup v = some x → g'.lookup v = some x) ∧ ∀ w ∈ D, Holds g' p w) _ (by
          rintro D w o st ⟨h1, h2⟩ hst
          split at hst
          case h_2 hn =>
            cases hst
            refine ⟨_, rfl, h1, fun w' hw' => ?_⟩
            rcases List.mem_append.1 hw' with hw' | hw'
            · exact h2 w' hw'
            · obtain rfl := List.mem_singleton.1 hw'
              intro u hu
              exact absurd hu (hn u)
          case h_1 u hu =>
          obtain ⟨d, -, hst⟩ := bind_ok hst
          split at hst
          · rename_i hlk
            cases hst
            refine ⟨_, rfl, fun v x hv => lookup_append_some (h1 v x hv), fun w' hw' => ?_⟩
            rcases List.mem_append.1 hw' with hw' | hw'
            · intro u' hu'
              obtain ⟨x, hx, hx'⟩ := h2 w' hw' u' hu'
              exact ⟨x, lookup_append_some hx, hx'⟩
            · obtain rfl := List.mem_singleton.1 hw'
              intro u' hu'
              rw [hu, Option.some.injEq] at hu'
              subst hu'
              exact ⟨_, by rw [List.lookup_append, hlk]; simp; rfl, rfl, rfl⟩
          · rename_i y hlk
            split at hst
            · cases hst
            rename_i hne
            cases hst
            refine ⟨_, rfl, h1, fun w' hw' => ?_⟩
            rcases List.mem_append.1 hw' with hw' | hw'
            · exact h2 w' hw'
            · obtain rfl := List.mem_singleton.1 hw'
              intro u' hu'
              rw [hu, Option.some.injEq] at hu'
              subst hu'
              exact ⟨y, hlk, by rw [eq_of_not_bne hne]; exact ⟨rfl, rfl⟩⟩) _ [] g g' hin ⟨fun _ _ => id, by simp⟩
      refine ⟨_, rfl, fun sp hsp r hr => ?_⟩
      rcases List.mem_append.1 hsp with hsp | hsp
      · intro u hu
        obtain ⟨x, hx, hx'⟩ := hL sp hsp r hr u hu
        exact ⟨x, hJ.1 _ _ hx, hx'⟩
      · obtain rfl := List.mem_singleton.1 hsp
        refine hJ.2 _ ?_
        rw [List.nil_append, (Properties.Poub.qsort_toList_perm _ _).mem_iff, List.toList_toArray, List.mem_eraseDups]
        exact List.mem_map_of_mem (List.mem_map_of_mem hr)) ps [] [] out h (by simp)
  simpa using this

/-! ## The tie of a plan -/

/-- A plan's passes were tied to the W its input carries. -/
theorem plan_tied {i : Input} {pl : Plan} {w : Json} (h : plan i = .ok pl) (hw : i.tie = some w) :
    ∃ t, tieAt i.load w (i.manifests.zip pl.passes) i.rounds i.dropped = .ok t :=
  (plan_ok h).2.2.2.2.1 w hw

end Verity.Constructions.Pouw
