module

public import Proofs.Properties.Spec.ListWithOne
public import Proofs.Properties.Spec.ListPerm

/-!
# A list's soundness from an entry's where entries have attesters: the coins of a step

The coins of a step as independent bytes of a size per party (`sizesAvg`): the order the parties flip in changes
nothing (`sizesAvg_perm`), bytes no party reads average out (`sizesAvg_ignore`), and the bytes each honest party
of the list flips outside entry `k`, side by side in the prover's coin, are each party's own coin (`randOf_avg`).
Where each party's randomness is one of two families' or read by no move, two independent families are one
(`sizesAvg_merge`).
-/

@[expose] public section

namespace Core.Spec.ListWith

open Verity ListSim
open scoped ENNReal

section Sizes

/-- The average of `F` where each party `p` of `ps` in turn flips `sz p` bytes, where it flips any. -/
noncomputable def sizesAvg (sz : Party → Option Nat) :
    List Party → (Party → Nat → Option ByteArray) → ((Party → Nat → Option ByteArray) → ℝ≥0∞) → ℝ≥0∞
  | [], r, F => F r
  | p :: ps, r, F =>
    match sz p with
    | some n => Game.avg fun c : Flip n => sizesAvg sz ps (Function.update r p c.randomness) F
    | none => sizesAvg sz ps r F

/-- How many bytes a move flips, where it is a flip. -/
def flipSize : Move → Option Nat
  | .flip n => some n
  | _ => none

theorem flipsAvg_sizes (move : Party → (Nat → Option ByteArray) → Move) :
    ∀ ps r F, flipsAvg move ps r F = sizesAvg (fun p => flipSize (move p fun _ => none)) ps r F
  | [], _, _ => rfl
  | p :: ps, r, F => by
    simp only [flipsAvg, sizesAvg]
    generalize move p (fun _ => none) = m
    cases m with
    | flip n => exact congrArg Game.avg (funext fun c => flipsAvg_sizes move ps _ F)
    | send => exact flipsAvg_sizes move ps r F
    | output => exact flipsAvg_sizes move ps r F
    | abort => exact flipsAvg_sizes move ps r F
    | wait => exact flipsAvg_sizes move ps r F
    | done => exact flipsAvg_sizes move ps r F

/-- The average of `f` over a party's randomness where it flips `o` bytes, and at `cur` where it flips none. -/
noncomputable def avgOpt (o : Option Nat) (cur : Nat → Option ByteArray) (f : (Nat → Option ByteArray) → ℝ≥0∞) :
    ℝ≥0∞ :=
  match o with
  | some n => Game.avg fun c : Flip n => f c.randomness
  | none => f cur

theorem sizesAvg_cons (sz : Party → Option Nat) (p : Party) (ps : List Party) (r : Party → Nat → Option ByteArray)
    (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) :
    sizesAvg sz (p :: ps) r F = avgOpt (sz p) (r p) fun u => sizesAvg sz ps (Function.update r p u) F := by
  unfold avgOpt
  rcases h : sz p with _ | n
  · simp only [sizesAvg, h, Function.update_eq_self]
  · simp only [sizesAvg, h]

theorem avgOpt_const (o : Option Nat) (cur : Nat → Option ByteArray) (X : ℝ≥0∞) : avgOpt o cur (fun _ => X) = X := by
  cases o with
  | none => rfl
  | some n => exact Game.avg_const X

theorem avgOpt_avg (o : Option Nat) (cur : Nat → Option ByteArray) {C : Type} [Fintype C]
    (G : (Nat → Option ByteArray) → C → ℝ≥0∞) :
    avgOpt o cur (fun u => Game.avg fun c => G u c) = Game.avg fun c => avgOpt o cur fun u => G u c := by
  cases o with
  | none => rfl
  | some n => exact Game.avg_comm _

theorem sizesAvg_avgOpt (sz : Party → Option Nat) (o : Option Nat) (cur : Nat → Option ByteArray)
    (H : (Party → Nat → Option ByteArray) → (Nat → Option ByteArray) → ℝ≥0∞) :
    ∀ ps r, sizesAvg sz ps r (fun r' => avgOpt o cur (H r')) = avgOpt o cur fun v => sizesAvg sz ps r fun r' => H r' v
  | [], _ => rfl
  | p :: ps, r => by
    rw [sizesAvg_cons]
    simp only [sizesAvg_avgOpt sz o cur H ps, sizesAvg_cons sz p ps]
    cases o with
    | none => rfl
    | some n => exact avgOpt_avg _ _ _

theorem sizesAvg_update (sz : Party → Option Nat) {q : Party} (u : Nat → Option ByteArray) :
    ∀ ps, q ∉ ps → ∀ r (F : (Party → Nat → Option ByteArray) → ℝ≥0∞),
      sizesAvg sz ps (Function.update r q u) F = sizesAvg sz ps r fun s => F (Function.update s q u)
  | [], _, _, _ => rfl
  | p :: ps, hq, r, F => by
    have hpq : q ≠ p := fun h => hq (h ▸ List.mem_cons_self)
    have hq' : q ∉ ps := fun h => hq (List.mem_cons_of_mem _ h)
    rw [sizesAvg_cons, sizesAvg_cons, Function.update_of_ne hpq.symm]
    congr 1
    funext v
    rw [Function.update_comm hpq, sizesAvg_update sz u ps hq']

theorem sizesAvg_ignore (sz : Party → Option Nat) {q : Party} (ps : List Party) (hq : q ∉ ps)
    (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) (hF : ∀ ρ y, F (Function.update ρ q y) = F ρ)
    (r : Party → Nat → Option ByteArray) (u : Nat → Option ByteArray) :
    sizesAvg sz ps (Function.update r q u) F = sizesAvg sz ps r F := by
  rw [sizesAvg_update sz u ps hq]
  simp only [hF]

theorem sizesAvg_filter (sz : Party → Option Nat) (P : Party → Bool) :
    ∀ ps, (∀ p ∈ ps, P p = false → sz p = none) → ∀ r F, sizesAvg sz ps r F = sizesAvg sz (ps.filter P) r F
  | [], _, _, _ => rfl
  | p :: ps, h, r, F => by
    have h' : ∀ p' ∈ ps, P p' = false → sz p' = none := fun p' hp' => h p' (List.mem_cons_of_mem _ hp')
    by_cases hp : P p = true
    · rw [List.filter_cons_of_pos hp, sizesAvg_cons, sizesAvg_cons]
      simp only [sizesAvg_filter sz P ps h']
    · rw [List.filter_cons_of_neg hp]
      have hn : sz p = none := h p List.mem_cons_self (by simpa using hp)
      simp only [sizesAvg, hn]
      exact sizesAvg_filter sz P ps h' r F

/-- A move that flips `sz p` bytes where `sz p` is some, and else none. -/
def sizeMove (sz : Party → Option Nat) (p : Party) (_ : Nat → Option ByteArray) : Move :=
  match sz p with
  | some n => .flip n
  | none => .done none

theorem sizesAvg_perm (sz : Party → Option Nat) {ps ps' : List Party} (h : ps.Perm ps') (hn : ps.Nodup)
    (r : Party → Nat → Option ByteArray) (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) :
    sizesAvg sz ps r F = sizesAvg sz ps' r F := by
  have hs : (fun p => flipSize (sizeMove sz p fun _ => none)) = sz := by
    funext p
    unfold sizeMove
    cases sz p <;> rfl
  have := flipsAvg_perm (sizeMove sz) h hn r F
  rwa [flipsAvg_sizes, flipsAvg_sizes, hs] at this

/-- **Two independent families of randomness are one**, where each party's is the first family's (`L`), the
second's, or read by no move of `F`, and the sizes agree. -/
theorem sizesAvg_merge (a b nL : Party → Option Nat) (L : Party → Prop) [DecidablePred L]
    (F : (Party → Nat → Option ByteArray) → ℝ≥0∞) :
    ∀ qs : List Party, qs.Nodup →
      (∀ q ∈ qs, (L q ∧ a q = nL q) ∨ (¬ L q ∧ b q = nL q) ∨
        (¬ L q ∧ nL q = none ∧ ∀ ρ y, F (Function.update ρ q y) = F ρ)) →
      ∀ r s, sizesAvg a qs r (fun r' => sizesAvg b qs s fun s' => F fun q => if L q then r' q else s' q) =
        sizesAvg nL qs (fun q => if L q then r q else s q) F
  | [], _, _, _, _ => rfl
  | q :: qs, hn, hq, r, s => by
    have hqs : q ∉ qs := (List.nodup_cons.mp hn).1
    have ih := sizesAvg_merge a b nL L F qs (List.nodup_cons.mp hn).2
      (fun p hp => hq p (List.mem_cons_of_mem _ hp))
    have hm : ∀ u v, (fun p => if L p then Function.update r q u p else Function.update s q v p) =
        Function.update (fun p => if L p then r p else s p) q (if L q then u else v) := by
      intro u v
      funext p
      by_cases hp : p = q
      · subst hp; simp
      · simp [Function.update_of_ne hp]
    have hL : sizesAvg a (q :: qs) r (fun r' => sizesAvg b (q :: qs) s fun s' => F fun q => if L q then r' q else s' q) =
        avgOpt (a q) (r q) fun u => avgOpt (b q) (s q) fun v =>
          sizesAvg nL qs (Function.update (fun p => if L p then r p else s p) q (if L q then u else v)) F := by
      rw [sizesAvg_cons]
      congr 1
      funext u
      simp only [sizesAvg_cons b q qs]
      rw [sizesAvg_avgOpt]
      congr 1
      funext v
      rw [ih, hm]
    rw [hL, sizesAvg_cons]
    rcases hq q List.mem_cons_self with ⟨hl, ha⟩ | ⟨hl, hb⟩ | ⟨hl, hn', hF⟩
    · simp only [hl, ite_true, avgOpt_const, ha]
    · simp only [hl, ite_false, avgOpt_const, hb]
    · have hK : ∀ w, sizesAvg nL qs (Function.update (fun p => if L p then r p else s p) q w) F =
          sizesAvg nL qs (fun p => if L p then r p else s p) F :=
        fun w => sizesAvg_ignore nL qs hqs F hF _ w
      simp only [hK, avgOpt_const, hn']

end Sizes

section Coins

theorem back_back (B : ByteArray) (a M off n : Nat) (h : off + n ≤ M) :
    back (back B a M) off n = back B (a + off) n := by
  simp only [back]
  congr 1
  ext i hi₁ hi₂
  · simp
  · have hi : i < n := by simpa using hi₁
    simp [show off + i < M by omega, Nat.add_assoc]

theorem back_zero (B : ByteArray) (n : Nat) : back B 0 n = front B n := by
  simp [back, front]

theorem randOf_shift (need : Party → Nat) (B : ByteArray) (a M : Nat) :
    ∀ qs off, off + (qs.map need).sum ≤ M → randOf need B qs (a + off) = randOf need (back B a M) qs off
  | [], _, _ => rfl
  | q :: qs, off, h => by
    have h' : off + need q + (qs.map need).sum ≤ M := by simp at h; omega
    funext p n
    simp only [randOf]
    by_cases hp : p = q
    · simp only [hp, ite_true]
      rw [back_back B a M off (need q) (by omega)]
    · simp only [hp, ite_false]
      rw [← randOf_shift need B a M qs (off + need q) h', Nat.add_assoc]

theorem randOf_not_mem (need : Party → Nat) (B : ByteArray) {p : Party} :
    ∀ qs off, p ∉ qs → randOf need B qs off p = fun _ => none
  | [], _, _ => rfl
  | q :: qs, off, h => by
    have hpq : p ≠ q := fun e => h (e ▸ List.mem_cons_self)
    funext n
    simp only [randOf, hpq, ite_false]
    rw [randOf_not_mem need B qs _ (fun e => h (List.mem_cons_of_mem _ e))]

/-- **Each party's bytes, side by side in one coin, are each party's own coin.** -/
theorem randOf_avg (need : Party → Nat) :
    ∀ qs : List Party, qs.Nodup → ∀ X : (Party → Nat → Option ByteArray) → ℝ≥0∞,
      Game.avg (fun c : Flip (qs.map need).sum => X (randOf need c.bytes qs 0)) =
        sizesAvg (fun q => some (need q)) qs (fun _ _ => none) X
  | [], _, X => Game.avg_const (C := Flip 0) (X fun _ _ => none)
  | q :: qs, hn, X => by
    have hqs : q ∉ qs := (List.nodup_cons.mp hn).1
    show Game.avg (fun c : Flip (need q + (qs.map need).sum) => X (randOf need c.bytes (q :: qs) 0)) = _
    rw [avg_flip_add]
    have hsplit : ∀ (c₁ : Flip (need q)) (c₂ : Flip (qs.map need).sum),
        randOf need ((Flip.split _ _).symm (c₁, c₂)).bytes (q :: qs) 0 =
          Function.update (randOf need c₂.bytes qs 0) q c₁.randomness := by
      intro c₁ c₂
      funext p n
      by_cases hp : p = q
      · subst hp
        simp only [randOf, ite_true, Function.update_self, Flip.randomness]
        rw [back_zero, front_bytes, Equiv.apply_symm_apply]
      · simp only [randOf, hp, ite_false, Function.update_of_ne hp, Nat.zero_add]
        have := randOf_shift need ((Flip.split _ _).symm (c₁, c₂)).bytes (need q) ((qs.map need).sum) qs 0
          (by omega)
        rw [Nat.add_zero] at this
        rw [this, back_bytes, Equiv.apply_symm_apply]
    simp only [hsplit]
    rw [sizesAvg_cons]
    simp only [avgOpt]
    congr 1
    funext c₁
    rw [randOf_avg need qs (List.nodup_cons.mp hn).2 (fun s => X (Function.update s q c₁.randomness)),
      sizesAvg_update _ _ qs hqs]

end Coins

section Flip

theorem lastMove_not_flip (q : Party) (d : Device) (id : String) (check : View Unit → Flock.V Unit) (M : Log)
    (h : Held) (n : Nat) : lastMove q d id check M h ≠ .flip n := by
  unfold lastMove
  dsimp only
  split <;> split <;> simp

/-- A list party's walk flips only in an entry: where every entry's move passes, it is no flip. -/
theorem runs_walk_flip (d : Device) (check : View Unit → Flock.V Unit) (q : Party) (hq : q ≠ .prover) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statement specs) {W : Type}
      (input : W → Specs.Input specs) (sid : String) (parties : List Party) (g : q.Reads W) (M : Log) (h : Held)
      (w : Option Waits),
    ahead (((entries specs pps xs).zipIdx h.size).map fun (E, j) => (j, innerAt q hq g E j M d)) = none →
      ∀ n, (Specs.runs specs pps xs input (.last check)).walk q d sid parties g M h w ≠ .flip n
  | [], _, _, _, _, sid, parties, g, M, h, w => by
    intro _ n
    simp only [Specs.runs]
    rw [walk_last_of]
    rcases w with _ | ⟨wake, senders⟩
    · exact lastMove_not_flip q d sid check M h n
    · simp
  | S :: rest, (pp, pps), (x, xs), _, input, sid, parties, g, M, h, w => by
    intro hn n
    have hr : (Specs.runs (S :: rest) (pp, pps) (x, xs) input (.last check)).walk q d sid parties g M h w =
        (Order.run S.id (fun w _ => (input w).1) S.parties (S.order pp x)
          (Specs.runs rest pps xs (fun w => (input w).2) (.last check))).walk q d sid parties g M h w := rfl
    rw [walk_run_of, reads_map _ q hq] at hr
    have hms : ((entries (S :: rest) (pp, pps) (x, xs)).zipIdx h.size).map
        (fun (E, j) => (j, innerAt q hq g E j M d)) = (h.size, innerAt q hq g ⟨S, pp, x⟩ h.size M d) ::
        ((entries rest pps xs).zipIdx (h.size + 1)).map fun (E, j) => (j, innerAt q hq g E j (M.outside h.size) d) := by
      simp only [entries, List.zipIdx_cons, List.map_cons, List.cons.injEq, true_and]
      refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
      have : h.size + 1 ≤ j := (List.mem_zipIdx hE).1
      simp only [innerAt_outside q hq g E (show h.size ≠ j by omega)]
    have hin : innerAt q hq g ⟨S, pp, x⟩ h.size M d = (if S.parties.contains q then
        (S.order pp x).walk q d S.id S.parties (readsAt q hq g) (M.inside h.size) #[] none else .done none) := rfl
    rw [hms, ahead_cons] at hn
    rw [← hin] at hr
    rw [hr]
    generalize innerAt q hq g ⟨S, pp, x⟩ h.size M d = mv at hn ⊢
    rcases mv with _ | _ | _ | _ | ⟨wake, senders⟩ | bit
    rotate_left 4
    · simp only [passes, ite_true] at hn
      have ih := runs_walk_flip d check q hq rest pps xs (fun w => (input w).2) sid parties g (M.outside h.size)
        (h.push none) (some (Waits.and wake senders w))
      simp only [Array.size_push] at ih
      exact ih hn n
    · simp only [passes, ite_true] at hn
      have ih := runs_walk_flip d check q hq rest pps xs (fun w => (input w).2) sid parties g (M.outside h.size)
        (h.push bit) w
      simp only [Array.size_push] at ih
      exact ih hn n
    all_goals simp [passes] at hn

section Party

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (q : Party) (hq : q ≠ .prover) (σ : State) (turn : Turn)
  (hkl : k < (entries specs pp x).length)

include hq in
/-- Where every entry's move of party `q` passes, its move in the list is no flip. -/
theorem listMove_none_flip (r : Nat → Option ByteArray)
    (hA : ahead (movesOf specs pp x k device q σ turn.observed r (entryK specs pp x k device q σ turn hkl r)) = none) :
    ∀ n, listMove specs pp x device q σ turn r ≠ .flip n := by
  intro n
  obtain ⟨g, hg, hmv⟩ : ∃ g : q.Reads (Spec.list specs).Input, (∀ n, q = .attester n → HEq g (turn.observed n)) ∧
      listMove specs pp x device q σ turn r =
        build (Spec.list specs) pp q x g (holdsAt device σ q) (deviceAt device σ q r) := by
    cases q with
    | prover => exact absurd rfl hq
    | verifier => exact ⟨(), fun _ h => Party.noConfusion h, rfl⟩
    | attester n => exact ⟨turn.observed n, fun n' h => by injection h with h; subst h; rfl, rfl⟩
  have hms : ((entries specs pp x).zipIdx (#[] : Held).size).map
      (fun (E, j) => (j, innerAt q hq g E j (holdsAt device σ q) (deviceAt device σ q r))) =
      movesOf specs pp x k device q σ turn.observed r (entryK specs pp x k device q σ turn hkl r) := by
    simp only [Array.size_empty, movesOf, entryK]
    refine List.map_congr_left fun ⟨E, j⟩ hE => ?_
    rw [innerAt_eq E turn.observed j _ _ q hq g hg]
    by_cases hj : j = k
    · subst hj
      have := List.mem_zipIdx_iff_getElem?.mp hE
      rw [List.getElem?_eq_some_iff] at this
      obtain ⟨_, h2⟩ := this
      simp only [ite_true, h2]
    · simp only [hj, ite_false]
  have H := runs_walk_flip (deviceAt device σ q r) (fun view => if view.held.accepts then pure () else throw LIST) q hq
    specs pp x (fun input => input) (Spec.list specs).id (Spec.list specs).parties g (holdsAt device σ q) #[] none
  rw [hmv]
  exact H ((congrArg (fun l => ahead l = none) hms).mpr hA) n

include hq in
/-- Party `q`'s move in the list that is no flip reads no randomness. -/
theorem listMove_rand (h : ∀ n, listMove specs pp x device q σ turn (fun _ => none) ≠ .flip n)
    (r : Nat → Option ByteArray) :
    listMove specs pp x device q σ turn r = listMove specs pp x device q σ turn (fun _ => none) := by
  unfold listMove at h ⊢
  cases q with
  | prover => exact absurd rfl hq
  | verifier =>
    simp only [moveAt] at h ⊢
    rw [deviceAt_rand device σ _ r]
    exact walk_rand_of _ _ r _ _ _ _ _ _ _ h
  | attester n =>
    simp only [moveAt] at h ⊢
    rw [deviceAt_rand device σ _ r]
    exact walk_rand_of _ _ r _ _ _ _ _ _ _ h

theorem firstAt_lt_swap_of (o : String → ByteArray) (r : Nat → Option ByteArray) (mk mk' : Move) (j : Nat) (a : Move)
    (hj : j < k) (hf : firstAt (movesOf specs pp x k device q σ o r mk) = some (j, a)) :
    firstAt (movesOf specs pp x k device q σ o r mk') = some (j, a) := by
  obtain ⟨hjl, ha, hp, hbefore⟩ := (movesOf_some specs pp x k device q o σ r mk j a).mp hf
  refine (movesOf_some specs pp x k device q o σ r mk' j a).mpr ⟨hjl, ?_, hp, fun i hi => ?_⟩
  · rw [if_neg (by omega)] at ha ⊢; exact ha
  · have := hbefore i hi
    rw [if_neg (by omega)] at this ⊢; exact this

include hq in
/-- **A flip of party `q` in the list outside entry `k`'s is the simulation's**: where `q` moves in an entry before `k`,
or its move in entry `k` is no flip, a flip of its list move is the one it makes with entry `k`'s move waiting. -/
theorem partyMove_of_flip (hII : belowOf specs pp x k device q σ turn.observed = true ∨
      ∀ m, entryK specs pp x k device q σ turn hkl (fun _ => none) ≠ .flip m) (n : Nat)
    (hn : listMove specs pp x device q σ turn (fun _ => none) = .flip n) :
    partyMove specs pp x k device q σ turn.observed (fun _ => none) (.wait none []) = .flip n := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl (fun _ => none)
  cases hbq : belowOf specs pp x k device q σ turn.observed with
  | true =>
    have hb := hbq
    unfold belowOf at hb
    cases hf : firstAt (movesOf specs pp x k device q σ turn.observed (fun _ => none) (.wait none [])) with
    | none => rw [hf] at hb; cases hb
    | some ja =>
      obtain ⟨j, a⟩ := ja
      rw [hf] at hb
      have hj : j < k := of_decide_eq_true hb
      have hf' := firstAt_lt_swap_of specs pp x k device q σ turn.observed (fun _ => none) (.wait none [])
        (entryK specs pp x k device q σ turn hkl fun _ => none) j a hj hf
      have := LM.1 (a.under j) (by simp [ahead, hf'])
      rw [hn] at this
      simp [partyMove, ahead, hf, ← this]
  | false =>
    have hnf : ∀ m, entryK specs pp x k device q σ turn hkl (fun _ => none) ≠ .flip m := by
      rcases hII with h' | h'
      · rw [hbq] at h'; cases h'
      · exact h'
    by_cases hp : passes (entryK specs pp x k device q σ turn hkl fun _ => none) = true
    · have hsw := firstAt_swap_of specs pp x k device q turn.observed σ (fun _ => none)
        (entryK specs pp x k device q σ turn hkl fun _ => none) (.wait none []) hp rfl
      cases hf : firstAt (movesOf specs pp x k device q σ turn.observed (fun _ => none) (.wait none [])) with
      | none =>
        rw [hf] at hsw
        exact absurd hn (listMove_none_flip specs pp x k device q hq σ turn hkl _ (by simp [ahead, hsw]) n)
      | some ja =>
        obtain ⟨j, a⟩ := ja
        rw [hf] at hsw
        have := LM.1 (a.under j) (by simp [ahead, hsw])
        rw [hn] at this
        simp [partyMove, ahead, hf, ← this]
    · simp only [Bool.not_eq_true] at hp
      have hf := firstAt_k_of specs pp x k device q turn.observed σ hbq hkl (fun _ => none)
        (entryK specs pp x k device q σ turn hkl fun _ => none) hp
      have := LM.1 (Move.under k (entryK specs pp x k device q σ turn hkl fun _ => none)) (by simp [ahead, hf])
      rw [hn] at this
      revert this hnf
      cases entryK specs pp x k device q σ turn hkl (fun _ => none) <;> simp [Move.under]

include hq in
/-- Where party `q` moves in no entry before `k` and flips in entry `k`, its list move flips as many bytes. -/
theorem listMove_flip_of (hb : belowOf specs pp x k device q σ turn.observed = false) (m : Nat)
    (hm : entryK specs pp x k device q σ turn hkl (fun _ => none) = .flip m) :
    listMove specs pp x device q σ turn (fun _ => none) = .flip m := by
  have LM := listMove_of specs pp x k device q hq σ turn hkl (fun _ => none)
  refine LM.1 (.flip m) ?_
  rw [ahead, firstAt_k_of specs pp x k device q turn.observed σ hb hkl (fun _ => none)
    (entryK specs pp x k device q σ turn hkl fun _ => none) (by rw [hm]; rfl)]
  simp [hm, Move.under]

end Party

end Flip

theorem sizesAvg_congr {sz sz' : Party → Option Nat} :
    ∀ ps, (∀ p ∈ ps, sz p = sz' p) → ∀ r F, sizesAvg sz ps r F = sizesAvg sz' ps r F
  | [], _, _, _ => rfl
  | p :: ps, h, r, F => by
    rw [sizesAvg_cons, sizesAvg_cons, h p List.mem_cons_self]
    simp only [sizesAvg_congr ps (fun p' hp' => h p' (List.mem_cons_of_mem _ hp'))]

theorem flipSize_isSome {m : Move} (h : (flipSize m).isSome = true) : ∃ n, m = .flip n := by
  cases m <;> simp_all [flipSize]

theorem flipSize_none {m : Move} (h : ∀ n, m ≠ .flip n) : flipSize m = none := by
  cases m <;> simp_all [flipSize]

end Core.Spec.ListWith
