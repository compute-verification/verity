import security.Proofs.Counting

/-! The sampling argument as a count, with no protocol in it: sequences of t tickets out of W, a set of
    b wrong tickets, and the sequences that land on it at most x times. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Verity

/-- Every sequence of t tickets below W. -/
def seqs (W : Nat) : Nat → List (List Nat)
  | 0 => [[]]
  | t+1 => (List.range W).flatMap fun n => (seqs W t).map (n :: ·)

/-- The sequences of t tickets out of W that land at most x times on a set of b tickets:
    Σ_{i ≤ x} C(t, i) · b^i · (W − b)^(t − i). -/
def miss (W b : Nat) : Nat → Nat → Nat
  | 0, _ => 1
  | t+1, 0 => (W - b) * miss W b t 0
  | t+1, x+1 => (W - b) * miss W b t (x+1) + b * miss W b t x

theorem miss_zero (W b : Nat) : ∀ t, miss W b t 0 = (W - b) ^ t
  | 0 => rfl
  | t+1 => by rw [miss, miss_zero W b t, Nat.pow_succ, Nat.mul_comm]

theorem miss_mono (W b : Nat) : ∀ t x, miss W b t x ≤ miss W b t (x+1)
  | 0, _ => Nat.le_refl _
  | t+1, 0 => Nat.le_trans (Nat.mul_le_mul_left _ (miss_mono W b t 0)) (Nat.le_add_right _ _)
  | t+1, x+1 => Nat.add_le_add (Nat.mul_le_mul_left _ (miss_mono W b t (x+1)))
      (Nat.mul_le_mul_left _ (miss_mono W b t x))

private theorem hits_congr {R : Type} (l : List R) {a c : R → Prop} (same : ∀ w ∈ l, a w ↔ c w) :
    hits l a = hits l c :=
  Nat.le_antisymm (hits.mono_mem l fun w m => (same w m).mp) (hits.mono_mem l fun w m => (same w m).mpr)

private theorem hits_map {A R : Type} (l : List A) (f : A → R) (event : R → Prop) :
    hits (l.map f) event = hits l fun a => event (f a) := by
  unfold hits
  rw [List.countP_map]
  rfl

private theorem hits_one {R : Type} (w : R) {event : R → Prop} (yes : event w) : hits [w] event = 1 :=
  hits.all [w] fun _ m => by rw [List.mem_singleton.mp m]; exact yes

private theorem hits_none {R : Type} (w : R) {event : R → Prop} (no : ¬event w) : hits [w] event = 0 :=
  hits.zero [w] fun _ m => by rw [List.mem_singleton.mp m]; exact no

/-- A sum whose terms take one value on the wrong tickets and another on the rest. -/
private theorem sum_two (bad : Nat → Prop) (f : Nat → Nat) (X Y : Nat) : ∀ l : List Nat,
    (∀ n ∈ l, bad n → f n = X) → (∀ n ∈ l, ¬bad n → f n = Y) →
    (l.map f).sum = hits l bad * X + hits l (fun n => ¬bad n) * Y
  | [], _, _ => by simp [hits]
  | n :: l, yes, no => by
    have ih := sum_two bad f X Y l (fun m h => yes m (List.mem_cons_of_mem _ h))
      (fun m h => no m (List.mem_cons_of_mem _ h))
    rw [List.map_cons, List.sum_cons, hits.cons n l bad, hits.cons n l fun n => ¬bad n, ih]
    by_cases h : bad n
    · rw [yes n List.mem_cons_self h, hits_one n h, hits_none n (fun c : ¬bad n => c h)]
      simp only [Nat.add_mul, Nat.one_mul, Nat.zero_add]; omega
    · rw [no n List.mem_cons_self h, hits_none n h, hits_one n h]
      simp only [Nat.add_mul, Nat.one_mul, Nat.zero_add]; omega

private theorem hits_compl (bad : Nat → Prop) : ∀ l : List Nat,
    hits l bad + hits l (fun n => ¬bad n) = l.length
  | [] => by simp [hits]
  | n :: l => by
    rw [hits.cons n l bad, hits.cons n l fun n => ¬bad n, List.length_cons]
    have ih := hits_compl bad l
    by_cases h : bad n
    · rw [hits_one n h, hits_none n (fun c : ¬bad n => c h)]; omega
    · rw [hits_none n h, hits_one n h]; omega

/-- **The count of a sample.** COUNT over the sequences of t tickets out of W: with b wrong tickets,
    exactly `miss W b t x` sequences land on them at most x times. -/
theorem count_miss (W b : Nat) (bad : Nat → Prop) (wrong : hits (List.range W) bad = b) : ∀ t x,
    hits (seqs W t) (fun s => hits s bad ≤ x) = miss W b t x
  | 0, x => hits_one [] (by simp [hits])
  | t+1, x => by
    have rest : hits (List.range W) (fun n => ¬bad n) = W - b := by
      have := hits_compl bad (List.range W)
      rw [List.length_range] at this; omega
    have head : ∀ n (s : List Nat), bad n → hits (n :: s) bad = hits s bad + 1 := fun n s h => by
      rw [hits.cons, hits_one n h]; omega
    have skip : ∀ n (s : List Nat), ¬bad n → hits (n :: s) bad = hits s bad := fun n s h => by
      rw [hits.cons, hits_none n h]; omega
    rw [seqs, hits.flatMap]
    cases x with
    | zero =>
      rw [sum_two bad _ 0 (miss W b t 0) (List.range W)
        (fun n _ h => by
          rw [hits_map]
          exact hits.zero _ fun s _ => by rw [head n s h]; omega)
        (fun n _ h => by
          rw [hits_map, ← count_miss W b bad wrong t 0]
          exact hits_congr _ fun s _ => by rw [skip n s h]), rest, miss]
      omega
    | succ x =>
      rw [sum_two bad _ (miss W b t x) (miss W b t (x+1)) (List.range W)
        (fun n _ h => by
          rw [hits_map, ← count_miss W b bad wrong t x]
          exact hits_congr _ fun s _ => by rw [head n s h]; omega)
        (fun n _ h => by
          rw [hits_map, ← count_miss W b bad wrong t (x+1)]
          exact hits_congr _ fun s _ => by rw [skip n s h]), rest, wrong, miss]
      omega

/-- **A larger share of wrong tickets is missed less often**, across totals: if b of W is at least k of
    g, the sequences over W that miss b are at most as large a share as those over g that miss k. -/
theorem miss_scale (W b g k : Nat) (positive : 0 < W) (inside : b ≤ W) (share : k * W ≤ b * g) : ∀ t x,
    miss W b t x * g ^ t ≤ miss g k t x * W ^ t := by
  have top : (W - b) * g + b * g = W * g := by rw [← Nat.add_mul, Nat.sub_add_cancel inside]
  have low : k ≤ g := by
    refine Nat.le_of_mul_le_mul_right (Nat.le_trans share ?_) positive
    rw [Nat.mul_comm g W]; exact Nat.mul_le_mul_right g inside
  have bottom : (g - k) * W + k * W = g * W := by rw [← Nat.add_mul, Nat.sub_add_cancel low]
  have comm := Nat.mul_comm g W
  have slack : (W - b) * g ≤ (g - k) * W := by omega
  intro t
  induction t with
  | zero => intro x; simp [miss]
  | succ t ih =>
    intro x
    cases x with
    | zero =>
      have step := Nat.mul_le_mul slack (ih 0)
      calc miss W b (t+1) 0 * g ^ (t+1) = (W - b) * g * (miss W b t 0 * g ^ t) := by
            rw [miss, Nat.pow_succ]; ac_rfl
        _ ≤ (g - k) * W * (miss g k t 0 * W ^ t) := step
        _ = miss g k (t+1) 0 * W ^ (t+1) := by rw [miss, Nat.pow_succ]; ac_rfl
    | succ x =>
      -- with e the excess b·g − k·W: (W−b)·g·A₁ + (k·W + e)·A₀ ≤ ((W−b)·g + e)·A₁ + k·W·A₀
      have a01 : miss W b t x * g ^ t ≤ miss W b t (x+1) * g ^ t := Nat.mul_le_mul_right _ (miss_mono W b t x)
      have one := Nat.mul_le_mul_left (b * g - k * W) a01
      have two := Nat.mul_le_mul slack (ih (x+1))
      have three := Nat.mul_le_mul_left (k * W) (ih x)
      have left : miss W b (t+1) (x+1) * g ^ (t+1) =
          (W - b) * g * (miss W b t (x+1) * g ^ t) + b * g * (miss W b t x * g ^ t) := by
        rw [miss, Nat.pow_succ, Nat.add_mul]; congr 1 <;> ac_rfl
      have right : miss g k (t+1) (x+1) * W ^ (t+1) =
          (g - k) * W * (miss g k t (x+1) * W ^ t) + k * W * (miss g k t x * W ^ t) := by
        rw [miss, Nat.pow_succ, Nat.add_mul]; congr 1 <;> ac_rfl
      have cut : b * g * (miss W b t x * g ^ t) =
          k * W * (miss W b t x * g ^ t) + (b * g - k * W) * (miss W b t x * g ^ t) := by
        rw [← Nat.add_mul, Nat.add_sub_cancel' share]
      have grow : (W - b) * g * (miss W b t (x+1) * g ^ t) + (b * g - k * W) * (miss W b t (x+1) * g ^ t) ≤
          (g - k) * W * (miss W b t (x+1) * g ^ t) := by
        rw [← Nat.add_mul]
        exact Nat.mul_le_mul_right _ (by omega)
      have lift := Nat.mul_le_mul_left ((g - k) * W) (ih (x+1))
      rw [left, right, cut]
      omega

/-- The largest value of d among the listed runs that satisfy `ok`. -/
theorem greatest {R : Type} (d : R → Nat) (ok : R → Prop) : ∀ runs : List R, (∃ r ∈ runs, ok r) →
    ∃ r ∈ runs, ok r ∧ ∀ s ∈ runs, ok s → d s ≤ d r
  | [], ⟨_, m, _⟩ => nomatch m
  | a :: l, ex => by
    by_cases later : ∃ r ∈ l, ok r
    · obtain ⟨r, m, good, most⟩ := greatest d ok l later
      by_cases above : ok a ∧ d r < d a
      · exact ⟨a, List.mem_cons_self, above.1, fun s ms gs => by
          rcases List.mem_cons.mp ms with rfl | ms
          · exact Nat.le_refl _
          · exact Nat.le_trans (most s ms gs) (Nat.le_of_lt above.2)⟩
      · exact ⟨r, List.mem_cons_of_mem _ m, good, fun s ms gs => by
          rcases List.mem_cons.mp ms with rfl | ms
          · exact Nat.le_of_not_gt fun lt => above ⟨gs, lt⟩
          · exact most s ms gs⟩
    · obtain ⟨r, m, good⟩ := ex
      rcases List.mem_cons.mp m with rfl | m
      · exact ⟨r, List.mem_cons_self, good, fun s ms gs => by
          rcases List.mem_cons.mp ms with rfl | ms
          · exact Nat.le_refl _
          · exact absurd ⟨s, ms, gs⟩ later⟩
      · exact absurd ⟨r, m, good⟩ later

/-- **The sample is within η of uniform**, at W tickets: over the listed sources, every event of the t
    tickets drawn holds on at most η sources more than its share of the sequences of t tickets. The
    function that draws the tickets from the source is the idealized primitive, and η its error term:
    η = 0 is a sample uniform over the sequences, and η the number of sources holds of every function. -/
def Within {Src : Type} (draw : Src → List Nat) (t : Nat) (sources : List Src) (W η : Nat) : Prop :=
  ∀ E : List Nat → Prop, hits sources (fun c => E (draw c)) * W ^ t ≤
    hits (seqs W t) E * sources.length + η * W ^ t

/-- **The sampling argument.** COUNT over the sources. Fix W > 0 tickets and a set of wrong tickets
    (`bad`), before the source is drawn. Let each source's run, when it is one of those counted (`ok`),
    land on wrong tickets at most `over` times (`caught`). Then the counted runs whose own share
    `num over / den` the wrong tickets reach are at most `cap` of den^t and η sources, where `cap`
    bounds the misses at every share of the schedule. Idealized: the sample (`Within`), error η. -/
theorem sampled {Src : Type} (draw : Src → List Nat) (t : Nat) (sources : List Src) (W η : Nat)
    (positive : 0 < W) (within : Within draw t sources W η) (bad : Nat → Prop)
    (ok : Src → Prop) (over : Src → Nat) (caught : ∀ c ∈ sources, ok c → hits (draw c) bad ≤ over c)
    (num : Nat → Nat) (den cap : Nat) (small : ∀ x, num x ≤ den → miss den (num x) t x ≤ cap) :
    hits sources (fun c => ok c ∧ num (over c) * W ≤ hits (List.range W) bad * den) * den ^ t ≤
      cap * sources.length + η * den ^ t := by
  by_cases any : ∃ c ∈ sources, ok c ∧ num (over c) * W ≤ hits (List.range W) bad * den
  · obtain ⟨m, _, ⟨_, heavy⟩, most⟩ := greatest over _ sources any
    have inside : hits (List.range W) bad ≤ W := by
      have := hits_compl bad (List.range W)
      rw [List.length_range] at this; omega
    have fits : num (over m) ≤ den := by
      refine Nat.le_of_mul_le_mul_right (Nat.le_trans heavy ?_) positive
      rw [Nat.mul_comm den W]; exact Nat.mul_le_mul_right den inside
    have few : hits sources (fun c => ok c ∧ num (over c) * W ≤ hits (List.range W) bad * den) ≤
        hits sources (fun c => hits (draw c) bad ≤ over m) :=
      hits.mono_mem sources fun c mem h => Nat.le_trans (caught c mem h.1) (most c mem h)
    have uniform := within fun s => hits s bad ≤ over m
    rw [count_miss W _ bad rfl t (over m)] at uniform
    have scale := miss_scale W _ den (num (over m)) positive inside heavy t (over m)
    have bound := small (over m) fits
    -- hits · W^t · den^t ≤ cap · W^t · |sources| + η · W^t · den^t, and W^t > 0
    refine Nat.le_of_mul_le_mul_left (c := W ^ t) ?_ (Nat.pow_pos positive)
    calc W ^ t * (hits sources (fun c => ok c ∧ num (over c) * W ≤ hits (List.range W) bad * den) * den ^ t)
        ≤ hits sources (fun c => hits (draw c) bad ≤ over m) * W ^ t * den ^ t := by
          rw [Nat.mul_comm (W ^ t), Nat.mul_assoc, Nat.mul_comm (den ^ t), ← Nat.mul_assoc]
          exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ few)
      _ ≤ (miss W (hits (List.range W) bad) t (over m) * sources.length + η * W ^ t) * den ^ t :=
          Nat.mul_le_mul_right _ uniform
      _ = miss W (hits (List.range W) bad) t (over m) * den ^ t * sources.length + η * W ^ t * den ^ t := by
          rw [Nat.add_mul]; congr 1; ac_rfl
      _ ≤ cap * W ^ t * sources.length + η * W ^ t * den ^ t :=
          Nat.add_le_add_right (Nat.mul_le_mul_right _
            (Nat.le_trans scale (Nat.mul_le_mul_right _ bound))) _
      _ = W ^ t * (cap * sources.length + η * den ^ t) := by rw [Nat.mul_add]; congr 1 <;> ac_rfl
  · rw [hits.zero sources fun c mem h => any ⟨c, mem, h⟩]
    simp

end Constructions.PearlPlus
