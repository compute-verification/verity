module

public import Proofs.Constructions.Pouw.Extract

/-!
# PoUW, the window record's tie makes each fixed operand one

`plan` with a window record W at version 2 holds every pass's fixed operands to W's one entry for each (`tieWeights`):
its root and its `n`. So `OneOperand` holds of the plan's passes (`oneOperand_of_tie`). A W that states no version ties the
calls alone, and nothing here holds of its fixed operands.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open Lean PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-! ## One shape a fixed operand, within a pass -/

theorem workloadReason_none {us : List Matmul} (h : workloadReason us = none) :
    ∀ u ∈ us, ∀ v ∈ us, u.weight = v.weight → u.n = v.n := by
  unfold workloadReason at h
  dsimp only [bind, Id.run] at h
  split at h
  · cases h
  generalize hres : forIn (m := Id) us _ _ = res at h
  rcases forIn_through (fun L (dims : List (ℕ × ℕ × ℕ)) => ∀ x ∈ L, dims.lookup x.weight = some (x.n, x.k)) _ (by
      intro L u dims hL
      dsimp only
      split
      · rename_i d hd
        split
        · exact .inr ⟨_, _, rfl⟩
        · rename_i hne
          refine .inl ⟨_, rfl, fun x hx => ?_⟩
          rcases List.mem_append.1 hx with hx | hx
          · exact hL x hx
          · obtain rfl := List.mem_singleton.1 hx
            rw [hd, eq_of_not_bne hne]
      · rename_i hd
        refine .inl ⟨_, rfl, fun x hx => ?_⟩
        rw [List.lookup_cons]
        rcases List.mem_append.1 hx with hx | hx
        · have h := hL x hx
          split
          · rename_i he
            rw [beq_iff_eq.1 he, hd] at h
            cases h
          · exact h
        · obtain rfl := List.mem_singleton.1 hx
          simp) us [] [] res hres (by simp) with ⟨v, hv⟩ | ⟨-, dims, hall⟩
  · rw [hv] at h; cases h
  intro u hu v hv he
  have h1 := hall u (by simpa using hu)
  rw [he, hall v (by simpa using hv)] at h1
  exact (congrArg Prod.fst (Option.some.inj h1)).symm

/-! ## `tieWeights` -/

theorem digit_inj : ∀ a < 16, ∀ b < 16, Nat.digitChar a = Nat.digitChar b → a = b := by
  intro a _ b hb h
  interval_cases b <;> simpa only [
    Nat.digitChar_eq_zero.2 rfl, Nat.digitChar_eq_one.2 rfl, Nat.digitChar_eq_two.2 rfl, Nat.digitChar_eq_three.2
    rfl, Nat.digitChar_eq_four.2 rfl, Nat.digitChar_eq_five.2 rfl, Nat.digitChar_eq_six.2 rfl,
    Nat.digitChar_eq_seven.2 rfl, Nat.digitChar_eq_eight.2 rfl, Nat.digitChar_eq_nine.2 rfl, Nat.digitChar_eq_a.2
    rfl, Nat.digitChar_eq_b.2 rfl, Nat.digitChar_eq_c.2 rfl, Nat.digitChar_eq_d.2 rfl, Nat.digitChar_eq_e.2 rfl,
    Nat.digitChar_eq_f.2 rfl, Nat.digitChar_eq_zero, Nat.digitChar_eq_one, Nat.digitChar_eq_two,
    Nat.digitChar_eq_three, Nat.digitChar_eq_four, Nat.digitChar_eq_five, Nat.digitChar_eq_six,
    Nat.digitChar_eq_seven, Nat.digitChar_eq_eight, Nat.digitChar_eq_nine, Nat.digitChar_eq_a, Nat.digitChar_eq_b,
    Nat.digitChar_eq_c, Nat.digitChar_eq_d, Nat.digitChar_eq_e, Nat.digitChar_eq_f] using h

theorem hex_inj {a b : ByteArray} (h : hex a = hex b) : a = b := by
  have key : ∀ l l' : List UInt8,
      (l.flatMap fun x => [Nat.digitChar (x.toNat / 16), Nat.digitChar (x.toNat % 16)]) =
        (l'.flatMap fun x => [Nat.digitChar (x.toNat / 16), Nat.digitChar (x.toNat % 16)]) → l = l' := by
    intro l
    induction l with
    | nil => intro l' h; cases l' <;> simp_all
    | cons x l ih =>
      intro l' h
      cases l' with
      | nil => simp at h
      | cons y l' =>
        simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.cons.injEq] at h
        obtain ⟨h1, h2, h3⟩ := h
        have hx := x.toNat_lt
        have hy := y.toNat_lt
        have e1 := digit_inj _ (by omega) _ (by omega) h1
        have e2 := digit_inj _ (by omega) _ (by omega) h2
        rw [ih l' h3, UInt8.toNat_inj.1 (show x.toNat = y.toNat by omega)]
  have h := key _ _ (String.ofList_injective h)
  rw [_root_.Pouw.PearlPlus.Bridge.NoiseProofs.toList_eq, _root_.Pouw.PearlPlus.Bridge.NoiseProofs.toList_eq] at h
  exact ByteArray.ext (Array.toList_inj.1 h)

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

theorem tieOf_weights {w : Json} {passes : List (Json × Pass)} {rounds : Option (List ℕ)} {dropped : List ℕ}
    (hv : wVersion w = .ok W_VERSION) :
    Ret (fun _ => ∃ want, tieEntries passes rounds true = .ok want) (tieOf w passes rounds dropped) := by
  unfold tieOf
  rw [hv]
  split
  case h_2 => exact .error
  split
  case isFalse => exact .error
  refine .bind fun regs _ => .bind fun v hv' => ?_
  cases hv'
  refine .bind fun got _ => ?_
  dsimp (config := { zeta := false }) only
  extract_lets got' jp
  intro a ha
  rw [ite_eq_right (by decide)] at ha
  obtain ⟨want, h, -⟩ := bind_ok ha
  exact ⟨want, h⟩

/-- A plan's passes were tied to the W its input carries. -/
theorem plan_tied {i : Input} {pl : Plan} {w : Json} (h : plan i = .ok pl) (hw : i.tie = some w) :
    ∃ t, tieAt i.load w (i.manifests.zip pl.passes) i.rounds i.dropped = .ok t := by
  unfold plan at h
  extract_lets -underBinder j0 at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [j0] at h
  cases hd : passesPlaced i.manifests i.rounds with
  | some w => rw [throwRefusal.eq_def, hd] at h; cases h
  | none =>
  rw [throwRefusal.eq_def, hd] at h
  try dsimp (config := { zeta := false }) only at h
  obtain ⟨passes, -, h⟩ := bind_ok h
  try dsimp (config := { zeta := false }) only at h
  extract_lets -underBinder js at h
  split at h
  · cases h
  dsimp (config := { zeta := false }) only [js] at h
  extract_lets -underBinder jt at h
  obtain ⟨u, h⟩ : ∃ u : Unit, jt u = .ok pl := by
    split at h
    · split at h
      · cases h
      · exact ⟨(), h⟩
    · exact ⟨(), h⟩
  dsimp (config := { zeta := false }) only [jt] at h
  extract_lets -underBinder jtie at h
  rw [hw] at h
  dsimp (config := { zeta := false }) only at h
  split at h
  swap
  · cases h
  rename_i t ht
  obtain ⟨t', ht', h⟩ := bind_ok h
  dsimp (config := { zeta := false }) only [jtie] at h
  cases ha : afterTie i passes t' with
  | error r => rw [ha] at h; cases h
  | ok pl' =>
  rw [ha] at h
  cases h
  exact ⟨t, (afterTie_ok ha).1 ▸ ht⟩

/-- **A window record at version 2 makes each fixed operand one**: the passes of a plan tied to it hold one root and one `n`
for each. -/
theorem oneOperand_of_tie {i : Input} {pl : Plan} {w : Json} (h : plan i = .ok pl) (hw : i.tie = some w)
    (hv : wVersion w = .ok W_VERSION) : OneOperand pl.passes := by
  obtain ⟨t, ht⟩ := plan_tied h hw
  obtain ⟨t', ht, -⟩ := bind_ok ht
  obtain ⟨want, hwant⟩ := tieOf_weights hv t' ht
  obtain ⟨calls, hcalls, hwant⟩ := bind_ok hwant
  obtain ⟨out, hout, -⟩ := bind_ok hwant
  have hload := (planMeans i pl h).2.1
  have hlen := (mapM_ok_get hload).1
  have hsnd : (i.manifests.zip pl.passes).map (·.2) = pl.passes := List.map_snd_zip hlen.le
  have hgo : ∀ (ss : List ℕ) (ps : List (Json × Pass)) (r : List (String × TieEntry)),
      tieEntries.go ss ps = .ok r → ss.length = ps.length := by
    intro ss
    induction ss with
    | nil => intro ps r h; cases ps with
      | nil => rfl
      | cons => cases h
    | cons s ss ih => intro ps r h; cases ps with
      | nil => cases h
      | cons q ps =>
        obtain ⟨man, p⟩ := q
        obtain ⟨_, -, h⟩ := bind_ok h
        obtain ⟨r', h', -⟩ := bind_ok h
        exact congrArg (· + 1) (ih ps r' h')
  rw [hsnd] at hout
  have hss := (hgo _ _ _ hcalls).trans ((List.length_map _).symm.trans (congrArg List.length hsnd))
  have key : ∀ p ∈ pl.passes, ∀ r ∈ p.records, ∃ x, out.lookup s!"pearl-b/{r.matmul.weight}" = some x ∧
      Wants p r.matmul.weight r.matmul x := fun p hp r hr => by
    obtain ⟨a, ha, rfl⟩ := List.getElem_of_mem hp
    have hm := List.mem_of_getElem? (List.getElem?_zip_eq_some (z := (_, pl.passes[a])).2
      ⟨List.getElem?_eq_getElem (hss ▸ ha), List.getElem?_eq_getElem ha⟩)
    have hmem := List.mem_map_of_mem (f := (·.matmul)) hr
    obtain ⟨u, hu⟩ := Option.isSome_iff_exists.1 ((List.find?_isSome (p := (·.weight == r.matmul.weight))).2
      ⟨_, hmem, beq_self_eq_true _⟩)
    obtain ⟨x, hx, h1, h2⟩ := tieWeights_holds hout _ hm r hr u hu
    obtain ⟨man, -, hman⟩ := mapM_ok_mem hload _ hp
    refine ⟨x, hx, h1, ?_⟩
    rw [h2, workloadReason_none (load_shaped _ man _ hman).2 u (List.mem_of_find?_eq_some hu) _ hmem
      (by simpa using List.find?_some hu)]
  intro p hp p' hp' r hr r' hr' he
  obtain ⟨x, hx, h1, h2⟩ := key p hp r hr
  obtain ⟨x', hx', h1', h2'⟩ := key p' hp' r' hr'
  rw [← he] at hx' h1'
  cases hx.symm.trans hx'
  rw [h1] at h1'
  rw [h2] at h2'
  simp only [Option.some.injEq, Want.str.injEq, Want.nat.injEq] at h1' h2'
  exact ⟨h2', hex_inj h1'⟩

end Verity.Constructions.Pouw
