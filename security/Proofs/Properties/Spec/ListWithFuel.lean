module

public import Proofs.Properties.Spec.ListWithOne
public import Proofs.Properties.Spec.ListPerm
public import Proofs.Properties.Spec.ListInv

/-!
# A list's soundness from an entry's where entries have attesters

The coins of a step as independent bytes of a size per party (`sizesAvg`): the order the parties flip in changes
nothing (`sizesAvg_perm`), bytes no party reads average out (`sizesAvg_ignore`), and the bytes each honest party
of the list flips outside entry `k`, side by side in the prover's coin, are each party's own coin (`randOf_avg`).
Where each party's randomness is one of two families' or read by no move, two independent families are one
(`sizesAvg_merge`).

The list's step is an average over entry `k`'s coins (`prob_couple`), and `prob_le` is the induction over the fuel under
an invariant of the simulation (`Invariant`), which `InvW` is. Once entry `k`'s verifier has its bit, the list's game
has `EvL` no more (`doneW_le`). `listSoundWith` proves `ListSoundWith`, and `listSoundFor` `ListSoundFor`.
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

section Couple

variable (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
  (device : Party → Nat → Device) (P : Prover) (S : Spec) (ppS : S.Params) (xS : S.Statement) (G : Run → Prop)

/-- The list's game from `σ` for `fuel` steps against `P`: the probability of `EvL`. -/
noncomputable def probL (fuel : Nat) (σ : State) : ℝ≥0∞ :=
  Game.prob (EvL k G) (gameOf (Spec.list specs).parties (fun p g => build (Spec.list specs) pp p x g) device fuel σ)
    (playOf (Spec.list specs).parties (fun p g => build (Spec.list specs) pp p x g) device P fuel σ)

/-- The entry's game from `σ` for `fuel` steps against the prover against entry `k`: the probability of `EvS`. -/
noncomputable def probS (fuel : Nat) (σ : State) : ℝ≥0∞ :=
  Game.prob (EvS G) (gameOf S.parties (fun p g => build S ppS p xS g) device fuel σ)
    (playOf S.parties (fun p g => build S ppS p xS g) device (proverOf specs pp x k device P) fuel σ)

/-- The list's step at `σL` with each party's randomness `ρ`. -/
abbrev stepL (σL : State) (ρ : Party → Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σL (plan specs pp x k device P σL).turn) (plan specs pp x k device P σL).turn.first
    ((Spec.list specs).parties.map fun q => (q, moveAt (fun q g => build (Spec.list specs) pp q x g) device σL
      (plan specs pp x k device P σL).turn (ρ q) q)) σL.run

/-- The entry's step at `σS`, where the list's state is `σL`, with each party's randomness `ρ`. -/
abbrev stepS (σL σS : State) (ρ : Party → Nat → Option ByteArray) : Run ⊕ Run :=
  step (sendAt device σS (turnOf specs (plan specs pp x k device P σL)))
    (turnOf specs (plan specs pp x k device P σL)).first
    (S.parties.map fun q => (q, moveAt (fun q g => build S ppS q xS g) device σS
      (turnOf specs (plan specs pp x k device P σL)) (ρ q) q)) σS.run

/-- Party `q` flips in entry `k` at `σS` and moves in no entry before `k` at `σL`: its randomness in the list is
the entry's. -/
def fromEntry (σL σS : State) (q : Party) : Bool :=
  !belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed &&
    (flipSize (entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q)).isSome

/-- **The list's randomness the entry's coins give**: a party's in `fromEntry` is the entry's, `ρS`, and every other
party's is its bytes of the prover's coin `cb`. -/
def coupled (σL σS : State) (ρS : Party → Nat → Option ByteArray) (cb : ByteArray) : Party → Nat → Option ByteArray :=
  fun q => if fromEntry specs pp x k device P S ppS xS σL σS q = true then ρS q
    else randOf (plan specs pp x k device P σL).need cb (honest specs) 0 q

theorem nodup_honest : (honest specs).Nodup := (nodup_list_parties specs).filter _

variable {specs pp x k device P S ppS xS}

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩)
  (hSH : ∀ q ∈ S.parties, q ≠ .prover → q ∈ honest specs)
  {σL σS : State} (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS)

include hk h in
/-- **Each honest party's flip in the list**: where it is in `fromEntry`, entry `k`'s flip; else, where its list move
flips, the bytes the plan gives it. -/
theorem flip_cases (q : Party) (hq : q ∈ honest specs) :
    (fromEntry specs pp x k device P S ppS xS σL σS q = true ∧ ∃ m,
      entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q = .flip m ∧
      listMove specs pp x device q σL (plan specs pp x k device P σL).turn (fun _ => none) = .flip m) ∨
    (fromEntry specs pp x k device P S ppS xS σL σS q = false ∧ ∀ n,
      listMove specs pp x device q σL (plan specs pp x k device P σL).turn (fun _ => none) = .flip n →
        (plan specs pp x k device P σL).need q = n) := by
  have hqp : q ≠ .prover := fun e => prover_not_honest specs (e ▸ hq)
  have hkl := k_lt_of hk
  have hE : ∀ r, entryK specs pp x k device q σL (plan specs pp x k device P σL).turn hkl r =
      entryAt S ppS xS device σS (plan specs pp x k device P σL).turn r q :=
    fun r => entryK_eq hk h.shared h.count h.kept h.arrival hqp _ r
  cases hf : fromEntry specs pp x k device P S ppS xS σL σS q with
  | true =>
    left
    simp only [fromEntry, Bool.and_eq_true, Bool.not_eq_true'] at hf
    obtain ⟨m, hm⟩ := flipSize_isSome hf.2
    refine ⟨rfl, m, hm, listMove_flip_of specs pp x k device q hqp σL _ hkl hf.1 m (by rw [hE]; exact hm)⟩
  | false =>
    right
    refine ⟨rfl, fun n hn => ?_⟩
    have hII : belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed = true ∨
        ∀ m, entryK specs pp x k device q σL (plan specs pp x k device P σL).turn hkl (fun _ => none) ≠ .flip m := by
      cases hb : belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed with
      | true => exact .inl rfl
      | false =>
        refine .inr fun m hm => ?_
        rw [hE] at hm
        simp [fromEntry, hb, hm, flipSize] at hf
    have := partyMove_of_flip specs pp x k device q hqp σL _ hkl hII n hn
    show needOf specs pp x k device σL (plan specs pp x k device P σL).turn.observed q = n
    unfold needOf
    rw [this]

include hk h hSH in
/-- **The list's game as the entry's coins give it**: each honest party's randomness is entry `k`'s where it is in
`fromEntry`, and else its bytes of the front of the coin flipped for the prover against entry `k`; the list prover's
coin is the back of that coin. -/
theorem prob_couple (fuel : Nat) :
    probL specs pp x k device P G (fuel + 1) σL =
      flipsAvg (fun p r => moveAt (fun q g => build S ppS q xS g) device σS
          (turnOf specs (plan specs pp x k device P σL)) r p)
        (S.parties.eraseDups.filter (· != .prover)) (fun _ _ => none) fun ρS =>
        Game.avg fun c : Flip ((plan specs pp x k device P σL).needs specs + (plan specs pp x k device P σL).turn.flip) =>
          afterVal (EvL k G) (fun RL => probL specs pp x k device P G fuel
              (nextOf device σL (plan specs pp x k device P σL).turn RL
                (back c.bytes ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip)))
            (stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c.bytes)) := by
  have hnh := nodup_honest specs
  let T := (plan specs pp x k device P σL).turn
  let nL : Party → Option Nat := fun q => flipSize (listMove specs pp x device q σL T (fun _ => none))
  let a : Party → Option Nat := fun q => flipSize (entryAt S ppS xS device σS T (fun _ => none) q)
  let b : Party → Option Nat := fun q => some ((plan specs pp x k device P σL).need q)
  let L : Party → Prop := fun q => fromEntry specs pp x k device P S ppS xS σL σS q = true
  let F : (Party → Nat → Option ByteArray) → ℝ≥0∞ := fun ρL => Game.avg fun c : Flip T.flip =>
    afterVal (EvL k G) (fun RL => probL specs pp x k device P G fuel (nextOf device σL T RL c.bytes))
      (stepL specs pp x k device P σL ρL)
  have hperm : ((Spec.list specs).parties.eraseDups.filter (· != Party.prover)).Perm (honest specs) :=
    (List.perm_ext_iff_of_nodup ((nodup_eraseDups _ _ le_rfl).filter _) hnh).mpr fun p => by
      simp [List.mem_filter, List.mem_eraseDups, honest]
  have hl : probL specs pp x k device P G (fuel + 1) σL = sizesAvg nL (honest specs) (fun _ _ => none) F := by
    unfold probL
    rw [prob_step, flipsAvg_sizes]
    refine (sizesAvg_perm _ hperm ((nodup_eraseDups _ _ le_rfl).filter _) _ _).trans ?_
    congr 1
    funext ρL
    exact (avg_afterVal _ _ _).symm
  have hSperm : (S.parties.eraseDups.filter (· != Party.prover)).Perm
      ((honest specs).filter fun q => S.parties.contains q) :=
    (List.perm_ext_iff_of_nodup ((nodup_eraseDups _ _ le_rfl).filter _) (hnh.filter _)).mpr fun p => by
      simp only [List.mem_filter, List.mem_eraseDups, bne_iff_ne, ne_eq, List.contains_iff_mem]
      exact ⟨fun ⟨h1, h2⟩ => ⟨hSH p h1 h2, h1⟩, fun ⟨h1, h2⟩ => ⟨h2, (mem_honest.mp h1).2⟩⟩
  have hr : flipsAvg (fun p r => moveAt (fun q g => build S ppS q xS g) device σS
          (turnOf specs (plan specs pp x k device P σL)) r p)
        (S.parties.eraseDups.filter (· != .prover)) (fun _ _ => none) (fun ρS =>
        Game.avg fun c : Flip ((plan specs pp x k device P σL).needs specs + T.flip) =>
          afterVal (EvL k G) (fun RL => probL specs pp x k device P G fuel
              (nextOf device σL T RL (back c.bytes ((plan specs pp x k device P σL).needs specs) T.flip)))
            (stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c.bytes))) =
      sizesAvg a (honest specs) (fun _ _ => none) fun r => sizesAvg b (honest specs) (fun _ _ => none) fun s =>
        F fun q => if L q then r q else s q := by
    rw [flipsAvg_sizes]
    rw [sizesAvg_congr (sz' := a) _ (fun p hp => ?_)]
    · rw [sizesAvg_perm a hSperm ((nodup_eraseDups _ _ le_rfl).filter _),
        ← sizesAvg_filter a (fun q => S.parties.contains q) (honest specs) (fun p _ hp => by
          simp only [a, entryAt, hp, Bool.false_eq_true, ite_false, flipSize])]
      congr 1
      funext ρS
      rw [avg_flip_add]
      have hc : ∀ (c₁ : Flip ((plan specs pp x k device P σL).needs specs)) (c₂ : Flip T.flip),
          coupled specs pp x k device P S ppS xS σL σS ρS ((Flip.split _ _).symm (c₁, c₂)).bytes =
            fun q => if L q then ρS q else randOf (plan specs pp x k device P σL).need c₁.bytes (honest specs) 0 q := by
        intro c₁ c₂
        funext q
        simp only [coupled, L]
        congr 1
        have := randOf_shift (plan specs pp x k device P σL).need ((Flip.split _ _).symm (c₁, c₂)).bytes 0
          ((plan specs pp x k device P σL).needs specs) (honest specs) 0 (by simp [Plan.needs])
        rw [this, back_zero, front_bytes, Equiv.apply_symm_apply]
      simp only [hc, back_bytes, Equiv.apply_symm_apply]
      exact randOf_avg (plan specs pp x k device P σL).need (honest specs) hnh
        (fun s => F fun q => if L q then ρS q else s q)
    · have hpS : p ∈ S.parties := (List.mem_eraseDups.mp (List.mem_filter.mp hp).1)
      have hpp : p ≠ .prover := by simpa using (List.mem_filter.mp hp).2
      simp only [a]
      rw [entryAt_turn S ppS xS device σS (turn := T) (turn' := turnOf specs (plan specs pp x k device P σL)) rfl _ hpp]
      simp [entryAt, hpS]
  rw [hl, hr, sizesAvg_merge a b nL L F (honest specs) hnh ?_]
  · congr 1
    funext q
    by_cases hq : L q <;> simp [hq]
  intro q hq
  have hqp : q ≠ .prover := fun e => prover_not_honest specs (e ▸ hq)
  rcases flip_cases hk h q hq with ⟨hf, m, hm, hlm⟩ | ⟨hf, hn⟩
  · left
    refine ⟨hf, ?_⟩
    show flipSize (entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q) =
      flipSize (listMove specs pp x device q σL (plan specs pp x k device P σL).turn (fun _ => none))
    rw [hm, hlm]
  · right
    have hL : ¬ L q := by simp [L, hf]
    cases hlm : listMove specs pp x device q σL T (fun _ => none) with
    | flip n => exact .inl ⟨hL, by simp only [b, nL, hlm, flipSize, hn n hlm]⟩
    | _ =>
      refine .inr ⟨hL, by simp [nL, hlm, flipSize], fun ρ y => ?_⟩
      have hnf : ∀ n, listMove specs pp x device q σL T (fun _ => none) ≠ .flip n := by simp [hlm]
      have hrand := listMove_rand specs pp x device q hqp σL T hnf
      simp only [F, stepL]
      congr 3
      funext c
      congr 2
      refine List.map_congr_left fun q' _ => ?_
      by_cases hq' : q' = q
      · subst hq'
        simp only [Function.update_self]
        exact congrArg _ ((hrand y).trans (hrand (ρ q')).symm)
      · simp only [Function.update_of_ne hq']

end Couple

section Fuel

theorem flipsAvg_mono_of (move : Party → (Nat → Option ByteArray) → Move) :
    ∀ (ps : List Party), ps.Nodup → ∀ (r : Party → Nat → Option ByteArray)
      (f g : (Party → Nat → Option ByteArray) → ℝ≥0∞),
      (∀ ρ, (∀ p ∈ ps, ∀ n, move p (fun _ => none) = .flip n → (ρ p n).isSome) → (∀ q, q ∉ ps → ρ q = r q) →
        f ρ ≤ g ρ) → flipsAvg move ps r f ≤ flipsAvg move ps r g
  | [], _, r, _, _, h => h r (fun _ hp => absurd hp List.not_mem_nil) (fun _ _ => rfl)
  | p :: ps, hn, r, f, g, h => by
    have hp : p ∉ ps := (List.nodup_cons.mp hn).1
    have hn' := (List.nodup_cons.mp hn).2
    unfold flipsAvg
    split
    · rename_i n hm
      refine Game.avg_mono fun c => flipsAvg_mono_of move ps hn' _ f g fun ρ hH hr => h ρ ?_ ?_
      · intro p' hp' n' hn''
        rcases List.mem_cons.mp hp' with heq | hp'
        · rw [heq] at hn'' ⊢
          rw [hm] at hn''
          cases hn''
          rw [hr p hp, Function.update_self]
          simp [Flip.randomness]
        · exact hH p' hp' n' hn''
      · intro q hq
        rw [hr q (fun h' => hq (List.mem_cons_of_mem _ h')),
          Function.update_of_ne (fun e => hq (by rw [e]; exact List.mem_cons_self))]
    · rename_i hm
      refine flipsAvg_mono_of move ps hn' r f g fun ρ hH hr => h ρ ?_ ?_
      · intro p' hp' n' hn''
        rcases List.mem_cons.mp hp' with heq | hp'
        · rw [heq] at hn''
          exact absurd hn'' (hm n')
        · exact hH p' hp' n' hn''
      · intro q hq
        exact hr q (fun h' => hq (List.mem_cons_of_mem _ h'))

/-- **The coins of a step only grow a bound that holds wherever each party's randomness has the bytes it flips.** -/
theorem flipsAvg_mono (move : Party → (Nat → Option ByteArray) → Move) (ps : List Party) (hn : ps.Nodup)
    (f g : (Party → Nat → Option ByteArray) → ℝ≥0∞)
    (h : ∀ ρ, (∀ p ∈ ps, ∀ n, move p (fun _ => none) = .flip n → (ρ p n).isSome) → f ρ ≤ g ρ) :
    flipsAvg move ps (fun _ _ => none) f ≤ flipsAvg move ps (fun _ _ => none) g :=
  flipsAvg_mono_of move ps hn _ f g fun ρ hH _ => h ρ hH

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} {S : Spec} {ppS : S.Params} {xS : S.Statement} (G : Run → Prop)

include G in
/-- **The entry's game, one step**, against the prover against entry `k`, whose turn is the one its plan at the list's
state gives. -/
theorem probS_succ {σL σS : State} (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS)
    (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)
    (fuel : Nat) :
    probS specs pp x k device P S ppS xS G (fuel + 1) σS =
      flipsAvg (fun p r => moveAt (fun q g => build S ppS q xS g) device σS
          (turnOf specs (plan specs pp x k device P σL)) r p)
        (S.parties.eraseDups.filter (· != .prover)) (fun _ _ => none) fun ρS =>
        afterVal (EvS G) (fun RS => Game.avg fun c : Flip (turnOf specs (plan specs pp x k device P σL)).flip =>
            probS specs pp x k device P S ppS xS G fuel
              (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c.bytes))
          (stepS specs pp x k device P S ppS xS σL σS ρS) := by
  have ht : (proverOf specs pp x k device P).turn device σS = turnOf specs (plan specs pp x k device P σL) := by
    show turnOf specs (plan specs pp x k device P (replay specs pp x k device P (seenAt device σS :: σS.seen))) = _
    rw [plan_agree specs pp x k device P h.replay hdisj (fun hp => hp.2 rfl)]
  unfold probS
  rw [prob_step, ht]

section Induction

variable (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hP : Party.prover ∈ S.parties)
  (hLP : Party.prover ∈ (Spec.list specs).parties) (hSH : ∀ q ∈ S.parties, q ≠ .prover → q ∈ honest specs)
  (hdisj : ∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i)

/-- **An invariant of the simulation** against entry `k`, where entry `k` is `S`: where it holds and the simulation
relates the states, entry `k`'s verifier is not done and the list verifier does not accept; the simulation goes on
with it; and where the entry's run ends, the list's game has `EvL` with probability at most the entry's end has `EvS`.
The randomness the entry's coins give is `coupled`, each party of `S` having the bytes it flips. -/
structure Invariant (J : State → State → Prop) : Prop where
  nd : ∀ σL σS, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    ∀ b, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) .verifier ≠ .done b
  bit : ∀ σL σS, J σL σS → σL.run.bit = false
  acc : ∀ σL σS, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    ∀ r place (result : Flock.V Unit), listMove specs pp x device .verifier σL (plan specs pp x k device P σL).turn r =
      .output [] place result → result.isOk = false
  next : ∀ σL σS ρS (c : ByteArray) RS RL, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    (∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn
      (fun _ => none) q = .flip n → (ρS q n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρS = .inr RS →
    stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c) = .inr RL →
    J (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c)
  stop : ∀ σL σS ρS (c : ByteArray) RS RL, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    (∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn
      (fun _ => none) q = .flip n → (ρS q n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρS = .inl RS →
    stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c) = .inl RL →
    EvL k G RL → EvS G RS
  after : ∀ σL σS ρS (c : ByteArray) RS RL, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    (∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn
      (fun _ => none) q = .flip n → (ρS q n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρS = .inl RS →
    stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c) = .inr RL →
    ∀ fuel, probL specs pp x k device P G fuel (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip)) ≤
      Game.prob (EvS G) (.ret RS) PUnit.unit

variable {J : State → State → Prop} (hJ : @Invariant specs pp x k device P S ppS xS G J)

include hk hP hLP hSH hdisj hJ in
/-- **The induction over the fuel**: from states the simulation relates and at which an invariant holds, the list's
game has `EvL` with probability at most the entry's game has `EvS`. -/
theorem prob_le : ∀ fuel σL σS, J σL σS → Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    probL specs pp x k device P G fuel σL ≤ probS specs pp x k device P S ppS xS G fuel σS
  | 0, σL, σS, hJσ, _ => by
    have hb := hJ.bit σL σS hJσ
    simp [probL, gameOf, playOf, Game.prob, EvL, hb]
  | fuel + 1, σL, σS, hJσ, h => by
    have hnd := hJ.nd σL σS hJσ h
    have hkl := k_lt_of hk
    rw [prob_couple G hk hSH h, probS_succ G h hdisj]
    refine flipsAvg_mono _ _ ((nodup_eraseDups _ _ le_rfl).filter _) _ _ fun ρS hρ => ?_
    have hρS : ∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn
        (fun _ => none) q = .flip n → (ρS q n).isSome := by
      intro q hq hqp n hn
      refine hρ q (List.mem_filter.mpr ⟨List.mem_eraseDups.mpr hq, by simpa using hqp⟩) n ?_
      rw [← hn, entryAt_turn S ppS xS device σS (turn := (plan specs pp x k device P σL).turn)
        (turn' := turnOf specs (plan specs pp x k device P σL)) rfl _ hqp]
      simp [entryAt, hq]
    cases hs : stepS specs pp x k device P S ppS xS σL σS ρS with
    | inl RS =>
      refine (Game.avg_mono fun c => ?_).trans (Game.avg_const _).le
      cases hl : stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c.bytes) with
      | inl RL =>
        have hE := hJ.stop σL σS ρS c.bytes RS RL hJσ h hρS hs hl
        by_cases hEv : EvL k G RL
        · simp [afterVal, Game.prob, hEv, hE hEv]
        · simp [afterVal, Game.prob, hEv]
      | inr RL => exact hJ.after σL σS ρS c.bytes RS RL hJσ h hρS hs hl fuel
    | inr RS =>
      refine Game.avg_mono fun c => ?_
      cases hl : stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c.bytes) with
      | inl RL =>
        have hb : RL.bit = false := by
          rcases step_inl_out hl with hb | ⟨place, result, hp, hb⟩
          · rw [hb]; exact hJ.bit σL σS hJσ
          · have hm := pickOf_mem hp
            obtain ⟨q, _, hq⟩ := List.mem_map.mp hm
            simp only [Prod.mk.injEq] at hq
            obtain ⟨rfl, hmv⟩ := hq
            rw [hb]
            exact hJ.acc σL σS hJσ h _ place result hmv
        simp [afterVal, Game.prob, EvL, hb]
      | inr RL =>
        have hcoup := fun q => coupled specs pp x k device P S ppS xS σL σS ρS c.bytes q
        refine prob_le fuel _ _ (hJ.next σL σS ρS c.bytes RS RL hJσ h hρS hs hl) ?_
        refine one_step S ppS xS hk hP hLP hSH h hdisj hnd ρS
          (coupled specs pp x k device P S ppS xS σL σS ρS c.bytes) c.bytes hρS ?_ ?_ ?_ RS RL hs hl
        · intro q hq n hn
          rcases flip_cases hk h q hq with ⟨hf, m, hm, hlm⟩ | ⟨hf, hneed⟩
          · rw [hlm] at hn
            cases hn
            have hqp : q ≠ .prover := fun e => prover_not_honest specs (e ▸ hq)
            have hqS : q ∈ S.parties := by
              by_contra hc
              simp [entryAt, hc] at hm
            simp only [coupled, hf, ite_true]
            exact hρS q hqS hqp _ hm
          · simp only [coupled, hf, Bool.false_eq_true, ite_false]
            rw [← hneed n hn]
            exact randOf_some _ _ _ 0 q hq
        · intro q hq hb n hn
          simp [coupled, fromEntry, hb, hn, flipSize]
        · intro q hq hII
          have hf : fromEntry specs pp x k device P S ppS xS σL σS q = false := by
            rcases hII with hb | hnf
            · simp [fromEntry, hb]
            · cases he : entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q <;>
                simp_all [fromEntry, flipSize]
          simp [coupled, hf]

end Induction

end Fuel

section Sound

theorem rel_empty_with (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat)
    (S : Spec) (uses : String → Prop) (device : Party → Nat → Device) (P : Prover) :
    Rel specs pp x k S uses device P {} {} where
  shared := by simp [Log.inside]
  count := rfl
  kept := fun _ _ _ _ _ => rfl
  arrival := fun _ _ _ _ => rfl
  replay := ⟨by simp [replay], rfl, fun _ _ _ => rfl, rfl, rfl, rfl⟩

/-- Where entry `k` holds the prover and the verifier, and no other entry uses an id it uses, an invariant of the
simulation holds from the start, against every list prover. -/
def InvariantWith : Prop :=
  ∀ (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat) (S : Spec)
    (ppS : S.Params) (xS : S.Statement) (device : Party → Nat → Device) (P : Prover) (G : Run → Prop),
    (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩ → Party.prover ∈ S.parties → Party.verifier ∈ S.parties →
    (∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i) →
    ∃ J : State → State → Prop, J {} {} ∧ @Invariant specs pp x k device P S ppS xS G J

/-- Where entry `k` does not hold the verifier, the list's run is never accepted while `G` fails of entry `k`'s run
inside it. -/
def RejectsWithout : Prop :=
  ∀ (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat) (S : Spec)
    (ppS : S.Params) (xS : S.Statement) (device : Party → Nat → Device) (fuel : Nat) (P : Prover) (G : Run → Prop),
    (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩ → Party.verifier ∉ S.parties →
    Game.prob (fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k)))
      ((Spec.list specs).game pp x device fuel) ((Spec.list specs).play pp x device fuel P) = 0

/-- **A list is sound for what an entry is sound for, where entries have attesters**, wherever an invariant of the
simulation holds from the start and a list whose entry `k` lacks the verifier never accepts. -/
theorem listSoundWith_of (hI : InvariantWith) (hR : RejectsWithout) : ListSoundWith := by
  intro specs pp x k G δ
  refine (all_iff _ specs pp x 0).mpr fun j hj hjk hP hS hall device fuel => ?_
  rw [Nat.zero_add] at hjk
  subst hjk
  have hk : (entries specs pp x)[j]? =
      some ⟨(entries specs pp x)[j].1, (entries specs pp x)[j].2.1, (entries specs pp x)[j].2.2⟩ :=
    List.getElem?_eq_getElem hj
  have hdisj : ∀ E j', (E, j') ∈ (entries specs pp x).zipIdx → j' ≠ j → ∀ i, Uses E.1 E.2.1 E.2.2 i →
      ¬ Uses (entries specs pp x)[j].1 (entries specs pp x)[j].2.1 (entries specs pp x)[j].2.2 i := by
    intro E j' hE hj'
    have hE' := List.mem_zipIdx_iff_getElem?.mp hE
    have hj'l : j' < (entries specs pp x).length := by
      by_contra hc
      rw [List.getElem?_eq_none (by omega)] at hE'
      cases hE'
    rw [List.getElem?_eq_getElem hj'l] at hE'
    cases Option.some.inj hE'
    have := (all_iff _ specs pp x 0).mp hall j' hj'l
    exact this (by omega)
  rw [soundFor_iff]
  intro P
  by_cases hv : Party.verifier ∈ (entries specs pp x)[j].1.parties
  · obtain ⟨J, h0, hJ⟩ := hI specs pp x j _ _ _ device P G hk hP hv hdisj
    have hSmem : (entries specs pp x)[j].1 ∈ specs := by
      have := List.mem_map_of_mem (f := Sigma.fst) (List.getElem_mem hj)
      rwa [entries_fst specs pp x] at this
    have hLP : Party.prover ∈ (Spec.list specs).parties :=
      (mem_list_parties specs _).mpr (.inr ⟨_, hSmem, hP⟩)
    have hSH : ∀ q ∈ (entries specs pp x)[j].1.parties, q ≠ .prover → q ∈ honest specs := fun q hq hqp =>
      mem_honest.mpr ⟨(mem_list_parties specs q).mpr (.inr ⟨_, hSmem, hq⟩), hqp⟩
    have hle := prob_le G hk hP hLP hSH hdisj hJ fuel {} {} h0 (rel_empty_with _ _ _ _ _ _ _ _)
    exact hle.trans ((soundFor_iff _ _ _ device fuel _ δ).mp (hS device fuel) _)
  · rw [hR specs pp x j _ _ _ device fuel P G hk hv]
    exact zero_le

end Sound

section Reject

open Properties.Spec.Loop

/-- Where the walk over the runs of a list accepts, every entry holds the verifier. -/
theorem runs_accept_all (d : Device) (id : String) (parties : List Party) (check : View Unit → Flock.V Unit)
    (hc : ∀ view, check view = .ok () → Held.accepts (view.held.extract 0 view.held.size) = true) :
    ∀ (specs : List Spec) (pps : Specs.Params specs) (xs : Specs.Statement specs) {W : Type}
      (input : W → Specs.Input specs) (L : Log) (h : Held) (w : Option Waits) (q : Nat),
    (Specs.runs specs pps xs input (.last check)).walk .verifier d id parties () L h w = .output [] q (.ok ()) →
      ∀ E ∈ entries specs pps xs, Party.verifier ∈ E.1.parties
  | [], _, _, _, _, _, _, _, _, _ => fun E hE => by simp [entries] at hE
  | S :: rest, (pp, pps), (x, xs), W, input, L, h, w, q, hw => by
    simp only [Specs.runs, Spec.run] at hw
    rw [walk_run] at hw
    intro E hE
    simp only [entries, List.mem_cons] at hE
    rcases hE with rfl | hE
    · by_contra hv
      have hv' : S.parties.contains .verifier = false :=
        Bool.eq_false_iff.mpr fun hc' => hv (List.contains_iff_mem.mp hc')
      have hin : innerOf d S.id S.parties (S.order pp x) (L.inside h.size) = .done none := by
        unfold innerOf
        simp only [hv', Bool.false_eq_true, ite_false]
      rw [hin] at hw
      have ha := (runs_accept d id parties check 0 hc rest pps xs _ _ _ w q (by simp) hw).2
      rw [extract_push_size h none 0 (Nat.zero_le _), accepts_push] at ha
      simp at ha
    · generalize innerOf d S.id S.parties (S.order pp x) (L.inside h.size) = x0 at hw
      cases x0 with
      | done bit => exact runs_accept_all d id parties check hc rest pps xs _ _ _ w q hw E hE
      | wait wake senders => exact runs_accept_all d id parties check hc rest pps xs _ _ _ _ q hw E hE
      | _ => simp [Move.under] at hw

/-- Where entry `k` does not hold the verifier, the list verifier never accepts. -/
theorem list_rejects {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
    {S : Spec} {ppS : S.Params} {xS : S.Statement} (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩)
    (hv : Party.verifier ∉ S.parties) (L : Log) (d : Device) (q : Nat) :
    build (Spec.list specs) pp .verifier x () L d ≠ .output [] q (.ok ()) := by
  intro hw
  have hc : ∀ view : View Unit,
      (if view.held.accepts then pure () else throw LIST : Flock.V Unit) = .ok () →
      Held.accepts (view.held.extract 0 view.held.size) = true := by
    intro view hv
    rw [Array.extract_eq_self_of_le (Nat.le_refl _)]
    by_cases ha : view.held.accepts = true
    · exact ha
    · simp [ha, throw, throwThe, MonadExceptOf.throw] at hv
  exact hv (runs_accept_all d (Spec.list specs).id (Spec.list specs).parties _ hc specs pp x (fun i => i) L #[] none q
    hw _ (List.mem_of_getElem? hk))

theorem sizesAvg_const (sz : Party → Option Nat) :
    ∀ ps r (X : ℝ≥0∞), sizesAvg sz ps r (fun _ => X) = X
  | [], _, _ => rfl
  | p :: ps, r, X => by
    rw [sizesAvg_cons]
    simp only [sizesAvg_const sz ps]
    exact avgOpt_const _ _ _

/-- **A list whose entry `k` lacks the verifier is never accepted.** -/
theorem rejects_without : RejectsWithout := by
  intro specs pp x k S ppS xS device fuel P G hk hv
  refine le_antisymm ?_ zero_le
  suffices H : ∀ fuel σ, σ.run.bit = false →
      Game.prob (fun run => run.bit = true ∧ ¬ G (resultOf (run.log.inside k)))
        (gameOf (Spec.list specs).parties (fun p g => build (Spec.list specs) pp p x g) device fuel σ)
        (playOf (Spec.list specs).parties (fun p g => build (Spec.list specs) pp p x g) device P fuel σ) ≤ 0 from
    H fuel {} rfl
  intro fuel
  induction fuel with
  | zero => intro σ hb; simp [gameOf, playOf, Game.prob, hb]
  | succ fuel ih =>
    intro σ hb
    rw [prob_step]
    refine (flipsAvg_mono _ _ ((nodup_eraseDups _ _ le_rfl).filter _) _ (fun _ => 0) fun ρ _ => ?_).trans
      (by rw [flipsAvg_sizes, sizesAvg_const])
    cases hs : step (sendAt device σ (P.turn device σ)) (P.turn device σ).first
        ((Spec.list specs).parties.map fun p => (p, moveAt (fun p g => build (Spec.list specs) pp p x g) device σ
          (P.turn device σ) (ρ p) p)) σ.run with
    | inl R =>
      have hR : R.bit = false := by
        rcases step_inl_out hs with hb' | ⟨place, result, hp, hb'⟩
        · rw [hb', hb]
        · have hm := pickOf_mem hp
          obtain ⟨q, _, hq⟩ := List.mem_map.mp hm
          simp only [Prod.mk.injEq] at hq
          obtain ⟨rfl, hmv⟩ := hq
          rw [hb']
          cases result with
          | error e => rfl
          | ok u => exact absurd hmv (list_rejects hk hv _ _ place)
      simp [afterVal, Game.prob, hR]
    | inr R =>
      exact (Game.avg_mono fun c => ih _ ((step_inr_bit hs).trans hb)).trans (Game.avg_const 0).le

/-- **A list is sound for what an entry is sound for, where entries have attesters**, wherever an invariant of the
simulation holds from the start. -/
theorem listSoundWith_of_invariant (hI : InvariantWith) : ListSoundWith := listSoundWith_of hI rejects_without

end Reject

section InvW

open Properties.Spec.Loop

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {device : Party → Nat → Device} {P : Prover} (S : Spec) (ppS : S.Params) (xS : S.Statement)

/-- **The invariant of the simulation**: the list's run has bit 0, every entry of either run is before its count, and
every message entry `k`'s verifier holds that it sends to no one in the run itself is before `reach`. -/
def InvW (device : Party → Nat → Device) (σL σS : State) : Prop :=
  σL.run.bit = false ∧ (∀ e ∈ σL.run.log, e.time < σL.run.log.size + σL.run.waits) ∧
    (∀ e ∈ σS.run.log, e.time < σS.run.log.size + σS.run.waits) ∧
    Fresh S.parties (S.order ppS xS) (holdsAt device σS .verifier)

theorem invW_empty : InvW S ppS xS device {} {} :=
  ⟨rfl, fun _ he => by simp at he, fun _ he => by simp at he, fun _ he => by simp [holdsAt, Log.of] at he⟩

variable {S ppS xS} (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩) (hv : Party.verifier ∈ S.parties)

/-- Where the invariant holds, entry `k`'s verifier is never done, on any randomness. -/
theorem invW_walk {σS : State} (hF : Fresh S.parties (S.order ppS xS) (holdsAt device σS .verifier))
    (r : Nat → Option ByteArray) (b : Option Stamped) :
    build S ppS .verifier xS () (holdsAt device σS .verifier) (deviceAt device σS .verifier r) ≠ .done b :=
  fresh_not_done S.parties (S.order ppS xS) _ hF _ S.id b

include hv in
theorem invW_nd {σS : State} (hF : Fresh S.parties (S.order ppS xS) (holdsAt device σS .verifier)) (turn : Turn)
    (r : Nat → Option ByteArray) (b : Option Stamped) : entryAt S ppS xS device σS turn r .verifier ≠ .done b := by
  have hc : S.parties.contains .verifier = true := List.contains_iff_mem.mpr hv
  simp only [entryAt, hc, ite_true, moveAt]
  exact invW_walk hF r b

include hk hv in
/-- Where the invariant holds, the list verifier never sends the bit of the list's run. -/
theorem invW_acc {σL σS : State} (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS)
    (hF : Fresh S.parties (S.order ppS xS) (holdsAt device σS .verifier)) (turn : Turn) (r : Nat → Option ByteArray)
    (place : Nat) (result : Flock.V Unit) : listMove specs pp x device .verifier σL turn r ≠ .output [] place result := by
  intro hout
  have hc : S.parties.contains .verifier = true := List.contains_iff_mem.mpr hv
  have LM := list_move specs pp x k device S ppS xS hk hc σL σS h.shared (h.arrival _ hv (by decide)) h.count
    (h.kept _ hv (by decide)) r turn turn
  simp only [moveAt] at LM
  unfold listMove at hout
  simp only [moveAt] at hout
  have hnd := invW_walk (device := device) hF r
  generalize build S ppS .verifier xS () (holdsAt device σS .verifier) (deviceAt device σS .verifier r) = mS at LM hnd
  cases hA : ahead (movesWith specs pp x k device σL r mS) with
  | some m' =>
    have h1 := LM.1 m' hA
    unfold ahead at hA
    obtain ⟨⟨j, a⟩, -, rfl⟩ := Option.map_eq_some_iff.mp hA
    exact under_output_nil (h1.symm.trans hout)
  | none =>
    have hf : firstAt (movesWith specs pp x k device σL r mS) = none := by
      unfold ahead at hA
      exact Option.map_eq_none_iff.mp hA
    have hp := (movesWith_none specs pp x k device σL r _).mp hf k (k_lt S ppS xS hk)
    simp only [ite_true] at hp
    have hw : ∃ w s, mS = .wait w s := by
      rcases mS with _ | _ | _ | _ | ⟨w, s⟩ | b
      all_goals first | exact ⟨_, _, rfl⟩ | exact (hnd _ rfl).elim | simp [passes] at hp
    obtain ⟨w, s, hws⟩ := LM.2.1 hA hw
    rw [hws] at hout
    cases hout

/-- **The invariant goes on with the simulation.** -/
theorem invW_next {σL σS : State} (hJ : InvW S ppS xS device σL σS) (ρS : Party → Nat → Option ByteArray)
    (c : ByteArray) (RS RL : Run)
    (hs : stepS specs pp x k device P S ppS xS σL σS ρS = .inr RS)
    (hl : stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c) = .inr RL) :
    InvW S ppS xS device (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip))
      (nextOf device σS (turnOf specs (plan specs pp x k device P σL)) RS c) := by
  obtain ⟨hbit, htL, ht, hF⟩ := hJ
  refine ⟨(step_inr_bit hl).trans hbit, times_next htL hl, times_next ht hs, ?_⟩
  have HN := holdsAt_next device σS (turnOf specs (plan specs pp x k device P σL)) RS c .verifier ht
  rcases step_inr_log hs with ⟨hlog, -⟩ | ⟨q, mv, e, hp, hlog, -, -, hq, hpu⟩
  · rw [HN.1 hlog]; exact hF
  · obtain ⟨e', hr, hpl, hsd, hrc, -, hH0, hH1⟩ := HN.2 e hlog
    cases hb : (e.sender == Party.verifier || e.receivers.contains .verifier)
    · rw [hH0 hb]; exact hF
    · rw [hH1 hb]
      by_cases ho : Own e'
      · have hoe : Own e := ⟨hr ▸ ho.1, hsd ▸ ho.2.1, hrc ▸ ho.2.2⟩
        have hqv : q = .verifier := hq.symm.trans hoe.2.1
        subst hqv
        rcases hpu with ⟨rs, bytes, s, pg, kp, hmv⟩ | ⟨hne, -⟩
        · obtain ⟨q', -, hq'⟩ := List.mem_map.mp (pickOf_mem hp)
          simp only [Prod.mk.injEq] at hq'
          obtain ⟨rfl, hm⟩ := hq'
          rw [hmv, hoe.1] at hm
          exact fresh_push_own S.parties (S.order ppS xS) _ hF _ S.id e.place rs bytes s pg kp hm e'
            (hr.trans hoe.1) hpl
        · exact absurd hoe.1 hne
      · exact fresh_push_other S.parties (S.order ppS xS) _ hF e' ho

include hk hv in
/-- Where the invariant holds, a list's step that ends the run leaves it rejected. -/
theorem invW_stop {σL σS : State} (G : Run → Prop) (hJ : InvW S ppS xS device σL σS)
    (h : Rel specs pp x k S (Uses S ppS xS) device P σL σS) (ρ : Party → Nat → Option ByteArray) (RL : Run)
    (hl : stepL specs pp x k device P σL ρ = .inl RL) : ¬ EvL k G RL := by
  rintro ⟨hb1, -⟩
  rcases step_inl_out hl with hb | ⟨place, result, hp, -⟩
  · rw [hb, hJ.1] at hb1; cases hb1
  · obtain ⟨q', -, hq'⟩ := List.mem_map.mp (pickOf_mem hp)
    simp only [Prod.mk.injEq] at hq'
    obtain ⟨rfl, hm⟩ := hq'
    exact invW_acc hk hv h hJ.2.2.2 _ _ place result hm

end InvW

section DoneW

open Properties.Spec.Loop

variable {specs : List Spec} {pp : (Spec.list specs).Params} {x : (Spec.list specs).Statement} {k : Nat}
  {S : Spec} {ppS : S.Params} {xS : S.Statement} (hk : (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩)

theorem resultOf_push_ne (L : Log) (e : Entry) (hs : e.sender ≠ .verifier) : resultOf (L.push e) = resultOf L := by
  have h1 : toBit (shared (L.push e)) = toBit (shared L) := by
    rw [shared_push]
    split
    · exact toBit_push _ _ (by simp [hs])
    · rfl
  simp only [resultOf, h1]

include hk in
theorem doneW_next {device : Party → Nat → Device} {G : Run → Prop} {σ : State} (hD : Done S ppS xS k device G σ)
    (turn : Turn) (ρ : Party → Nat → Option ByteArray) (R : Run) (c : ByteArray)
    (hs : step (sendAt device σ turn) turn.first ((Spec.list specs).parties.map fun q =>
      (q, moveAt (fun q g => build (Spec.list specs) pp q x g) device σ turn (ρ q) q)) σ.run = .inr R) :
    Done S ppS xS k device G (nextOf device σ turn R c) := by
  obtain ⟨hbit, ht, b, hb, hG⟩ := hD
  have HN := holdsAt_next device σ turn R c .verifier ht
  have hlogN : (nextOf device σ turn R c).run.log = R.log := rfl
  rcases step_inr_log hs with ⟨hlog, -⟩ | ⟨q, mv, e, hp, hlog, -, -, hq, hpu⟩
  · refine ⟨(step_inr_bit hs).trans hbit, times_next ht hs, b, ?_, ?_⟩
    · rw [HN.1 hlog]; exact hb
    · rw [hlogN, hlog]; exact hG
  · have hnotk : q = .verifier → e.run.head? ≠ some k := by
      intro hqv hhd
      subst hqv
      obtain ⟨q', -, hq'⟩ := List.mem_map.mp (pickOf_mem hp)
      simp only [Prod.mk.injEq] at hq'
      obtain ⟨rfl, hm⟩ := hq'
      have hpos := Pushed.position hpu
      have htop : Entry.top e = k := by
        obtain ⟨r', hr'⟩ := run_cons_of_head hhd
        unfold Entry.top; rw [hr']; rfl
      rw [← hm, htop] at hpos
      have hu := (list_track hk _ _).2 hpos
      rw [hb] at hu
      have hmd : mv = .done b := hm.symm.trans (by simp only [Move.under] at hu; exact hu)
      rcases hpu with ⟨_, _, _, _, _, h1⟩ | ⟨_, _, h1⟩ <;> rw [hmd] at h1 <;> cases h1
    obtain ⟨e', hr, -, -, -, -, hH0, hH1⟩ := HN.2 e hlog
    refine ⟨(step_inr_bit hs).trans hbit, times_next ht hs, b, ?_, ?_⟩
    · have key : ∀ M : Log, (∀ d, build S ppS .verifier xS () (M.inside k) d = .done b) →
          ∀ d, build S ppS .verifier xS () (Log.inside (M.push e') k) d = .done b := by
        intro M hM d
        by_cases hhd : e'.run.head? = some k
        · obtain ⟨r', hr'⟩ := run_cons_of_head hhd
          rw [Log.inside_push_self e' hr']
          exact (walk_done_stable d (S.order ppS xS) S.id S.parties _ #[] none b (hM d) d).2 _
        · rw [Log.inside_push_ne e' hhd]; exact hM d
      cases hc : (e.sender == Party.verifier || e.receivers.contains .verifier)
      · rw [hH0 hc]; exact hb
      · rw [hH1 hc]; exact key _ hb
    · intro t hbt
      rw [hlogN, hlog]
      by_cases hhd : e.run.head? = some k
      · obtain ⟨r', hr'⟩ := run_cons_of_head hhd
        rw [Log.inside_push_self e hr']
        have hqv : e.sender ≠ .verifier := fun he => hnotk (hq.symm.trans he) hhd
        rw [resultOf_push_ne _ { e with run := r' } hqv]
        exact hG t hbt
      · rw [Log.inside_push_ne e hhd]; exact hG t hbt

include hk in
/-- **Once entry `k`'s verifier has its bit**, the list's game never has `EvL`. -/
theorem doneW_le (device : Party → Nat → Device) (P : Prover) (G : Run → Prop) :
    ∀ fuel σ, Done S ppS xS k device G σ → probL specs pp x k device P G fuel σ ≤ 0
  | 0, σ, hD => by simp [probL, gameOf, playOf, Game.prob, EvL, hD.1]
  | fuel + 1, σ, hD => by
    unfold probL
    rw [prob_step]
    refine (flipsAvg_mono _ _ ((nodup_eraseDups _ _ le_rfl).filter _) _ (fun _ => 0) fun ρ _ => ?_).trans
      (by rw [flipsAvg_sizes, sizesAvg_const])
    cases hs : step (sendAt device σ (P.turn device σ)) (P.turn device σ).first
        ((Spec.list specs).parties.map fun p => (p, moveAt (fun p g => build (Spec.list specs) pp p x g) device σ
          (P.turn device σ) (ρ p) p)) σ.run with
    | inl R =>
      have hE : ¬ EvL k G R := by
        rintro ⟨hb1, hng⟩
        rcases step_inl_log hs with hb | ⟨place, result, hp, hb, hlog⟩
        · rw [hb, hD.1] at hb1; cases hb1
        · obtain ⟨q', -, hq'⟩ := List.mem_map.mp (pickOf_mem hp)
          simp only [Prod.mk.injEq] at hq'
          obtain ⟨rfl, hm⟩ := hq'
          rw [hb1] at hb
          cases result with
          | error _ => simp [Except.isOk, Except.toBool] at hb
          | ok u =>
            obtain ⟨t, ht⟩ := (list_track hk _ _).1 place hm
            obtain ⟨-, -, b, hbD, hG⟩ := hD
            rw [hbD] at ht
            injection ht with ht'
            rw [hlog, Log.inside_push_ne _ (by simp)] at hng
            exact hng (hG t ht')
      simp [afterVal, Game.prob, hE]
    | inr R =>
      refine (Game.avg_mono fun c => ?_).trans (Game.avg_const 0).le
      exact doneW_le device P G fuel _ (doneW_next hk hD _ ρ R c.bytes hs)

end DoneW


section After

open Properties.Spec.Loop

/-- **Once entry `k`'s run ends while the list's goes on**, the list's game has `EvL` with probability at most the
entry's end has `EvS`, from states the simulation relates and at which `InvW` holds. -/
def AfterWith : Prop :=
  ∀ (specs : List Spec) (pp : (Spec.list specs).Params) (x : (Spec.list specs).Statement) (k : Nat) (S : Spec)
    (ppS : S.Params) (xS : S.Statement) (device : Party → Nat → Device) (P : Prover) (G : Run → Prop),
    (entries specs pp x)[k]? = some ⟨S, ppS, xS⟩ → Party.prover ∈ S.parties → Party.verifier ∈ S.parties →
    (∀ E j, (E, j) ∈ (entries specs pp x).zipIdx → j ≠ k → ∀ i, Uses E.1 E.2.1 E.2.2 i → ¬ Uses S ppS xS i) →
    ∀ σL σS ρS (c : ByteArray) RS RL, InvW S ppS xS device σL σS →
    Rel specs pp x k S (Uses S ppS xS) device P σL σS →
    (∀ q ∈ S.parties, q ≠ .prover → ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn
      (fun _ => none) q = .flip n → (ρS q n).isSome) →
    stepS specs pp x k device P S ppS xS σL σS ρS = .inl RS →
    stepL specs pp x k device P σL (coupled specs pp x k device P S ppS xS σL σS ρS c) = .inr RL →
    ∀ fuel, probL specs pp x k device P G fuel (nextOf device σL (plan specs pp x k device P σL).turn RL
        (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip)) ≤
      Game.prob (EvS G) (.ret RS) PUnit.unit

theorem invariantWith_of (hA : AfterWith) : InvariantWith := by
  intro specs pp x k S ppS xS device P G hk hP hv hdisj
  refine ⟨InvW S ppS xS device, invW_empty S ppS xS, ?_⟩
  exact {
    nd := fun _ _ hJ _ b => invW_nd hv hJ.2.2.2 _ _ b
    bit := fun _ _ hJ => hJ.1
    acc := fun _ _ hJ h r place result hout => absurd hout (invW_acc hk hv h hJ.2.2.2 _ r place result)
    next := fun _ _ ρS c RS RL hJ _ _ hs hl => invW_next hJ ρS c RS RL hs hl
    stop := fun _ _ _ _ _ RL hJ h _ _ hl hE => absurd hE (invW_stop hk hv G hJ h _ RL hl)
    after := fun σL σS ρS c RS RL hJ h hρ hs hl fuel =>
      hA specs pp x k S ppS xS device P G hk hP hv hdisj σL σS ρS c RS RL hJ h hρ hs hl fuel }

/-- **A list is sound for what an entry is sound for, where entries have attesters**, wherever a list's game that goes
on past entry `k`'s run's end has `EvL` no more often than that end has `EvS`. -/
theorem listSoundWith_of_after (hA : AfterWith) : ListSoundWith :=
  listSoundWith_of_invariant (invariantWith_of hA)

/-- **Once entry `k`'s run ends while the list's goes on**, the list's game has `EvL` no more often than that end has
`EvS`. -/
theorem after_with : AfterWith := by
  intro specs pp x k S ppS xS device P G hk hP hv hdisj σL σS ρS c RS RL hJ h hρS hs hl fuel
  have hSmem : S ∈ specs := by
    have := List.mem_map_of_mem (f := Sigma.fst) (List.mem_of_getElem? hk)
    rwa [entries_fst specs pp x] at this
  have hLP : Party.prover ∈ (Spec.list specs).parties := (mem_list_parties specs _).mpr (.inr ⟨_, hSmem, hP⟩)
  have hSH : ∀ q ∈ S.parties, q ≠ .prover → q ∈ honest specs := fun q hq hqp =>
    mem_honest.mpr ⟨(mem_list_parties specs q).mpr (.inr ⟨_, hSmem, hq⟩), hqp⟩
  have hnd := invW_nd (device := device) hv hJ.2.2.2 (plan specs pp x k device P σL).turn (fun _ => none)
  by_cases hE : EvS G RS
  · exact (Game.prob_le_one _ _ _).trans (by simp [Game.prob, hE])
  refine (doneW_le hk device P G fuel _ ?_).trans (by simp)
  have hρL : ∀ q ∈ honest specs, ∀ n, listMove specs pp x device q σL (plan specs pp x k device P σL).turn
      (fun _ => none) = .flip n → (coupled specs pp x k device P S ppS xS σL σS ρS c q n).isSome := by
    intro q hq n hn
    rcases flip_cases hk h q hq with ⟨hf, m, hm, hlm⟩ | ⟨hf, hneed⟩
    · rw [hlm] at hn
      cases hn
      have hqp : q ≠ .prover := fun e => prover_not_honest specs (e ▸ hq)
      have hqS : q ∈ S.parties := by
        by_contra hc
        simp [entryAt, hc] at hm
      simp only [coupled, hf, ite_true]
      exact hρS q hqS hqp _ hm
    · simp only [coupled, hf, Bool.false_eq_true, ite_false]
      rw [← hneed n hn]
      exact randOf_some _ _ _ 0 q hq
  have hρ1 : ∀ q ∈ honest specs, belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed = false →
      ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q = .flip n →
        coupled specs pp x k device P S ppS xS σL σS ρS c q = ρS q := by
    intro q hq hb n hn
    simp [coupled, fromEntry, hb, hn, flipSize]
  have hρ2 : ∀ q ∈ honest specs, (belowOf specs pp x k device q σL (plan specs pp x k device P σL).turn.observed = true ∨
      ∀ n, entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q ≠ .flip n) →
        coupled specs pp x k device P S ppS xS σL σS ρS c q =
          randOf (plan specs pp x k device P σL).need c (honest specs) 0 q := by
    intro q hq hII
    have hf : fromEntry specs pp x k device P S ppS xS σL σS q = false := by
      rcases hII with hb | hnf
      · simp [fromEntry, hb]
      · cases he : entryAt S ppS xS device σS (plan specs pp x k device P σL).turn (fun _ => none) q <;>
          simp_all [fromEntry, flipSize]
    simp [coupled, hf]
  obtain ⟨place, result, hout, hbS, hlogS, hlogL⟩ := one_end S ppS xS hk hP hLP hSH h hdisj hnd ρS
    (coupled specs pp x k device P S ppS xS σL σS ρS c) c hρS hρL hρ1 hρ2 RS RL hs hl
  have hout' : build S ppS .verifier xS () (holdsAt device σS .verifier)
      (deviceAt device σS .verifier (ρS .verifier)) = .output [] place result := by
    have hc : S.parties.contains .verifier = true := List.contains_iff_mem.mpr hv
    simpa [entryAt, hc, hv, moveAt] using hout
  have HN := holdsAt_next device σL (plan specs pp x k device P σL).turn RL
    (back c ((plan specs pp x k device P σL).needs specs) (plan specs pp x k device P σL).turn.flip) .verifier
    hJ.2.1
  obtain ⟨e', hr, hpl, hsd, hrc, hby, -, hH1⟩ := HN.2 _ hlogL
  refine ⟨(step_inr_bit hl).trans hJ.1, times_next hJ.2.1 hl, some ⟨e'.bytes, e'.time⟩, fun d => ?_, ?_⟩
  · rw [hH1 (by simp), Log.inside_push_self e' (r := []) hr,
      ← holdsAt_entry device σL σS k h.shared (h.arrival _ hv (by decide))]
    have hw := walk_bit _ (S.order ppS xS) S.id S.parties _ #[] none place result { e' with run := [] } rfl hpl hsd hrc
      hout'
    exact (walk_done_stable _ (S.order ppS xS) S.id S.parties _ #[] none _ hw d).1
  · intro t hbt
    simp only [Option.some.injEq, Stamped.mk.injEq] at hbt
    have hacc : (if result.isOk then ACCEPT else REJECT) = ACCEPT := hby.symm.trans hbt.1
    have hok : result.isOk = true := by
      cases hr' : result.isOk
      · rw [hr'] at hacc
        simp [ACCEPT, REJECT] at hacc
      · rfl
    have hG : G (resultOf RS.log) := by
      by_contra hn
      exact hE ⟨hbS.trans hok, hn⟩
    have hin : RL.log.inside k = (σL.run.log.inside k).push ⟨[], place, .verifier, [],
        if result.isOk then ACCEPT else REJECT, σS.run.log.size + σS.run.waits⟩ := by
      rw [hlogL]; exact Log.inside_push_self _ rfl
    show G (resultOf (RL.log.inside k))
    rw [hin, ← resultOf_push_congr _ _ _ h.shared, ← hlogS]
    exact hG

/-- **A list is sound for what an entry is sound for, where entries have attesters.** -/
theorem listSoundWith : ListSoundWith := listSoundWith_of_after after_with

/-- **A list is sound for what an entry is sound for**, where entry `k`'s parties are the verifier and the prover. -/
theorem listSoundFor : ListSoundFor := by
  intro specs pp x k G δ _
  refine (all_iff _ specs pp x 0).mpr fun j hj hjk hparts hS hall => ?_
  exact (all_iff _ specs pp x 0).mp (listSoundWith specs pp x k G δ) j hj hjk (hparts.mem_iff.mpr (by simp)) hS hall

end After

end Core.Spec.ListWith
