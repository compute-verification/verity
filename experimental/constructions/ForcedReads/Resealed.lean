import constructions.ForcedReads.Runs

/-! The headline under the resealing rules: the memory is every sequence of words, and the device's
    hardware, the run's writer and the declared schedule are all it rests on beyond the two idealized
    primitives. Each pass is counted on each class of memories that fix the words off the pass's
    pairs in use, where `under_rules` gives `whole` and `fixed`, and the classes are summed
    (`count_classes`). COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

/-! Sums over lists. -/

private theorem sum_add {A : Type} (u v : A → Nat) : ∀ l : List A,
    (l.map fun x => u x + v x).sum = (l.map u).sum + (l.map v).sum
  | [] => rfl
  | x :: l => by simp only [List.map_cons,List.sum_cons,sum_add u v l]; omega

private theorem sum_zero {A : Type} : ∀ l : List A, (l.map fun _ => (0 : Nat)).sum = 0
  | [] => rfl
  | _ :: l => by simp only [List.map_cons,List.sum_cons,sum_zero l]

private theorem sum_swap {A B : Type} (f : A → B → Nat) (bs : List B) : ∀ as : List A,
    (as.map fun a => (bs.map fun b => f a b).sum).sum = (bs.map fun b => (as.map fun a => f a b).sum).sum
  | [] => by simp only [List.map_nil,List.sum_nil]; exact (sum_zero bs).symm
  | a :: as => by
    simp only [List.map_cons,List.sum_cons,sum_swap f bs as]
    exact (sum_add (fun b => f a b) (fun b => (as.map fun a => f a b).sum) bs).symm

private theorem sum_le {A : Type} (u v : A → Nat) : ∀ l : List A, (∀ x ∈ l, u x ≤ v x) →
    (l.map u).sum ≤ (l.map v).sum
  | [], _ => Nat.le_refl _
  | x :: l, le => by
    simp only [List.map_cons,List.sum_cons]
    exact Nat.add_le_add (le x List.mem_cons_self) (sum_le u v l fun y m => le y (List.mem_cons_of_mem _ m))

private theorem sum_mul {A : Type} (u : A → Nat) (k : Nat) : ∀ l : List A,
    (l.map fun x => u x * k).sum = (l.map u).sum * k
  | [] => by simp
  | x :: l => by simp only [List.map_cons,List.sum_cons,sum_mul u k l,Nat.add_mul]

private theorem sum_mul' {A : Type} (u : A → Nat) (k : Nat) : ∀ l : List A,
    (l.map fun x => k * u x).sum = k * (l.map u).sum
  | [] => by simp
  | x :: l => by simp only [List.map_cons,List.sum_cons,sum_mul' u k l,Nat.mul_add]

private theorem sum_const {A : Type} (c : Nat) : ∀ l : List A, (l.map fun _ => c).sum = l.length * c
  | [] => by simp
  | _ :: l => by simp only [List.map_cons,List.sum_cons,sum_const c l,List.length_cons,Nat.succ_mul]; omega

private theorem sum_filter {A : Type} (p : A → Bool) (u : A → Nat) : ∀ l : List A,
    ((l.filter p).map u).sum = (l.map fun x => if p x then u x else 0).sum
  | [] => rfl
  | x :: l => by
    rw [List.filter_cons]
    cases h : p x <;> simp [h,sum_filter p u l]

private theorem rows_sum {A Y : Type} (ys : List Y) (P : A × Y → Bool) : ∀ l : List A,
    (l.flatMap fun M => ys.map (Prod.mk M)).countP P = (l.map fun M => ys.countP fun y => P (M,y)).sum
  | [] => rfl
  | M :: l => by
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.map_cons,List.sum_cons,rows_sum ys P l]
    rfl

/-! The classes of memories. -/

section
variable {m q : Nat}

/-- The words a memory ω fixes off the live slots. -/
def offLive (live : Fin m → Bool) (ω : Fin m → Fin q) : Fin m → Option (Fin q) :=
  fun s => if live s then none else some (ω s)

/-- The class of ω: the memories that hold ω's words off the live slots. -/
def classOf (live : Fin m → Bool) (ω : Fin m → Fin q) : List (Fin m → Fin q) :=
  (tables m q).filter (agrees (offLive live ω))

theorem agrees_comm (live : Fin m → Bool) (ω M : Fin m → Fin q) :
    agrees (offLive live ω) M = agrees (offLive live M) ω := by
  unfold agrees offLive
  congr 1; funext s
  cases live s
  · simp only [Bool.false_eq_true,↓reduceIte]
    exact Bool.eq_iff_iff.mpr ⟨fun h => by simp_all,fun h => by simp_all⟩
  · rfl

/-- **A count over every memory from its count on each class.** If on every class an event holds on
    at most a share c/k of the class, it holds on at most c/k of all memories: each memory is in the
    same number of classes. -/
theorem count_classes {Y : Type} (live : Fin m → Bool) (ys : List Y) (P : (Fin m → Fin q) × Y → Bool) (k c : Nat)
    (each : ∀ ω, ((classOf live ω).flatMap fun M => ys.map (Prod.mk M)).countP P * k ≤ c * (classOf live ω).length) :
    ((tables m q).flatMap fun M => ys.map (Prod.mk M)).countP P * k ≤ c * (tables m q).length := by
  let g (M : Fin m → Fin q) : Nat := ys.countP fun y => P (M,y)
  let mult (M : Fin m → Fin q) : Nat := (tables m q).countP fun ω => agrees (offLive live ω) M
  have same : ∀ M, mult M * q^(defined (offLive live M)) = q^m := fun M => by
    have := count_agrees m q (offLive live M)
    simp only [mult]
    rw [← this]
    congr 1
    exact List.countP_congr fun ω _ => by rw [agrees_comm]
  have defs : ∀ M M' : Fin m → Fin q, defined (offLive live M) = defined (offLive live M') := fun M M' => by
    unfold defined offLive
    congr 1; funext s; cases live s <;> rfl
  rcases Nat.eq_zero_or_pos (q^m) with z | pos
  · have : (tables m q).length = 0 := by rw [length_tables]; exact z
    rw [List.eq_nil_of_length_eq_zero this]; simp
  obtain ⟨M0,_⟩ := List.exists_mem_of_length_pos (by rw [length_tables]; exact pos : 0 < (tables m q).length)
  let μ := mult M0
  have mconst : ∀ M, mult M = μ := fun M => by
    have a := same M; have b := same M0
    rw [defs M M0] at a
    have qd : 0 < q^(defined (offLive live M0)) := by
      rcases Nat.eq_zero_or_pos q with rfl | qp
      · rcases Nat.eq_zero_or_pos m with rfl | mp
        · simp [defined]
        · simp [Nat.zero_pow mp] at pos
      · exact Nat.pow_pos qp
    exact Nat.eq_of_mul_eq_mul_right qd (a.trans b.symm)
  have μpos : 0 < μ := by
    have b := same M0
    rcases Nat.eq_zero_or_pos μ with h | h
    · simp only [μ] at h; rw [h,Nat.zero_mul] at b; omega
    · exact h
  have cls : ∀ ω (u : (Fin m → Fin q) → Nat), ((classOf live ω).map u).sum =
      ((tables m q).map fun M => if agrees (offLive live ω) M then u M else 0).sum := fun ω u => sum_filter _ u _
  have swap : ∀ u : (Fin m → Fin q) → Nat, ((tables m q).map fun ω => ((classOf live ω).map u).sum).sum = ((tables m q).map u).sum * μ :=
    fun u => by
      simp only [cls]
      rw [sum_swap (fun ω M => if agrees (offLive live ω) M then u M else 0) (tables m q) (tables m q),← sum_mul]
      congr 1
      refine List.map_congr_left fun M _ => ?_
      rw [← mconst M]
      simp only [mult]
      rw [List.countP_eq_length_filter,Nat.mul_comm,← sum_const (u M),sum_filter]
  have lhs := swap g
  have rhs := swap fun _ => 1
  have le : ((tables m q).map fun ω => ((classOf live ω).map g).sum * k).sum ≤
      ((tables m q).map fun ω => c * (classOf live ω).length).sum :=
    sum_le _ _ _ fun ω _ => by rw [← rows_sum]; exact each ω
  rw [sum_mul,lhs] at le
  have one : ∀ l : List (Fin m → Fin q), (l.map fun _ => 1).sum = l.length := fun l => by
    rw [sum_const]; exact Nat.mul_one _
  have rr : ((tables m q).map fun ω => c * (classOf live ω).length).sum = c * ((tables m q).length * μ) := by
    have := congrArg (c * ·) rhs
    simp only [one] at this
    rw [← this,← sum_mul']
  rw [rr] at le
  rw [rows_sum]
  refine Nat.le_of_mul_le_mul_right (c := μ) ?_ μpos
  calc ((tables m q).map g).sum * k * μ = ((tables m q).map g).sum * μ * k := by ac_rfl
    _ ≤ c * ((tables m q).length * μ) := le
    _ = c * (tables m q).length * μ := by ac_rfl

end

/-! The headline under the rules. -/

/-- Pair σ is under the key in use of a block at time t: the key of the block's latest write or
    re-key at or before t. -/
def Current (es : Timed) (t : Nat) {m : Nat} (n : Nat) (σ : Fin m) : Prop :=
  ∃ y ∈ blocks es, ∃ k b, keyTime es y t = some k ∧
    (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧ σ.val % n = keyCount ((es.map (·.2)).take b)

/-- **R2, as the verifier credits**: pair σ's key is a key of the write that committed the data a
    block holds at t, and that data has been committed for P (`Credited`). -/
def Waited (P : Nat) (es : Timed) (t : Nat) {m : Nat} (n : Nat) (σ : Fin m) : Prop :=
  ∃ x d a, Credited P es x t ∧ dataTime es x t = some d ∧ es[a]? = some (d,Event.write x) ∧
    origin (es.map (·.2)) (σ.val % n) = keyCount ((es.map (·.2)).take a)

/-- Key number u is in use at t: the key of a block's latest write or re-key at or before t. -/
def inUse (es : Timed) (t u : Nat) : Bool :=
  (List.range es.length).any fun b => match es[b]? with
    | some (k,.write y) | some (k,.rekey y) =>
      (blocks es).contains y && keyTime es y t == some k && u == keyCount ((es.map (·.2)).take b)
    | _ => false

/-- Key number u is a key of a write whose data has been committed for P at t, the data its block
    holds at t. -/
def waited (P : Nat) (es : Timed) (t u : Nat) : Bool :=
  (List.range es.length).any fun a => match es[a]? with
    | some (d,.write x) => dataTime es x t == some d && decide (d + P ≤ t) && origin (es.map (·.2)) u == keyCount ((es.map (·.2)).take a)
    | _ => false

/-- **The verifier's credit, from the declared schedule**: in pass p, pair σ is credited when its key is
    in use at the pass's time and is a key of a write whose data has been committed for P. -/
def declaredCredit (P n : Nat) (sched : Nat → Timed) (time : Nat → Nat) (p : Nat) {m : Nat} (σ : Fin m) : Bool :=
  inUse (sched p) (time p) (σ.val % n) && waited P (sched p) (time p) (σ.val % n)

theorem inUse_current {es : Timed} {t n m : Nat} {σ : Fin m} (h : inUse es t (σ.val % n) = true) : Current es t n σ := by
  simp only [inUse,List.any_eq_true,List.mem_range] at h
  obtain ⟨b,_,hb⟩ := h
  split at hb
  · next k y e =>
    simp only [Bool.and_eq_true,beq_iff_eq,List.contains_iff_mem] at hb
    exact ⟨y,hb.1.1,k,b,hb.1.2,.inl e,hb.2⟩
  · next k y e =>
    simp only [Bool.and_eq_true,beq_iff_eq,List.contains_iff_mem] at hb
    exact ⟨y,hb.1.1,k,b,hb.1.2,.inr e,hb.2⟩
  · cases hb

theorem waited_waits {P : Nat} {es : Timed} {t n m : Nat} {σ : Fin m} (h : waited P es t (σ.val % n) = true) :
    Waited P es t n σ := by
  simp only [waited,List.any_eq_true,List.mem_range] at h
  obtain ⟨a,_,ha⟩ := h
  split at ha
  · next d x e =>
    simp only [Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at ha
    exact ⟨x,d,a,⟨d,ha.1.1,ha.1.2⟩,ha.1.1,e,ha.2⟩
  · cases ha

/-- `current`, of the declared credit. ONE schedule; no assumption. -/
theorem declared_current {P n : Nat} (sched : Nat → Timed) (time : Nat → Nat) (p : Nat) {m : Nat} (σ : Fin m)
    (c : declaredCredit P n sched time p σ = true) : Current (sched p) (time p) n σ :=
  inUse_current (Bool.and_eq_true _ _ ▸ c).1

/-- `waits`, of the declared credit. ONE schedule; no assumption. -/
theorem declared_waits {P n : Nat} (sched : Nat → Timed) (time : Nat → Nat) (p : Nat) {m : Nat} (σ : Fin m)
    (c : declaredCredit P n sched time p σ = true) : Waited P (sched p) (time p) n σ :=
  waited_waits (Bool.and_eq_true _ _ ▸ c).2

section
variable {N n R Z Q D k Load space b : Nat}

/-- **The headline under the resealing rules, for any credit of pairs in use that waited.** The headline's count, over every memory (each word
    uniform) and each pass's coins, with `whole` and `fixed` derived (`under_rules`) and the writer's
    part of `Causal` and `Timed` derived from the run (`history_causal`, `timed_of_run`).
    The protocol: each pass's events have declared times (`sched`, `time`), and its credit is the
    verifier's: under R1 (`expire`: up to the horizon T every key in use was drawn less than P ago, a
    property of the declared re-keys) and R2 (`waits`: a credited pair's block's data has been
    committed for P), of pairs under keys in use (`current`). Hardware: `Hardware` of each pass's
    device (`hard`: what it carries in varies only with the words under keys drawn before the pass,
    and what a load or forward call tells it only with the words under keys drawn by then), at most F
    forward calls (`work`), fewer than 2^a steps a pass (`count`); each pass's writer is the run's
    (`writer`), which restricts no device. Idealized primitive, the codec: a uniform permutation per
    key, whose decode calls answered with a pair's data are of pairs in use (`decodable`), at most Y a
    pass; any other decode call is answered by `away`. Idealized primitive, H: as in `headline`. -/
theorem headline_credited (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
    (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (samples coins C O : Nat) (slots : 0 < N*n)
    (credit : Nat → Fin (N*n) → Bool) (K F a e s : Nat)
    (sched : Nat → Timed) (scheduled : ∀ p, (sched p).map (·.2) = upTo events p)
    (sorted : ∀ p, (sched p).Pairwise fun x y => x.1 ≤ y.1) {P T : Nat} (time : Nat → Nat) (horizon : ∀ p, time p ≤ T)
    (expire : ∀ p, KeysExpire (sched p) P T)
    (current : ∀ p σ, credit p σ = true → Current (sched p) (time p) n σ)
    (waits : ∀ p σ, credit p σ = true → Waited P (sched p) (time p) n σ)
    (hard : ∀ h, (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^a)
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots)
    (decodable : ∀ h, ∀ σ ∈ (dev h).opens, Current (sched h.length) (time h.length) n σ)
    (Y : Nat) (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (starts : events.flatten.head? ≠ some .read) (word : 2^K ≤ Q) (seeds : 0 < Z) (digests : 0 < D) (pos : 0 < b) :
    ((tables (N*n) Q).flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots (fun h => credit h.length) K F a e s w.1 w.2) *
        (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * ((tables (N*n) Q).length * D^R * Z^R) := by
  refine headline_of events dev H0 commit reveal samples coins C O slots (fun h => credit h.length) K F a e s
    (tables (N*n) Q) Y (fun h => ?_) reads room count
  have causal := history_causal events dev H0 reveal slots hard writer reads room starts seeds digests h
  rw [← scheduled] at causal
  let live : Fin (N*n) → Bool := fun σ => credit h.length σ || decide (σ ∈ (dev h).opens)
  have each := count_classes live (passes R Z D coins) (fun w =>
      shortPass (dev h) w.2.1 H0 samples (upTo events h.length) slots (credit h.length) K F a e s ((w.1,w.2.2.1),w.2.2.2))
    (D * 2^s * Z) ((((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a + R * R) * (D * 2^s) * coins) * (D^R * Z^R)) fun ω => by
      have rules := under_rules (dev h) (sched h.length) (sorted _) (expire _) (horizon _) causal live (credit h.length) ω
        (fun σ c => by simp [live,c])
        (fun σ l => by
          cases c : credit h.length σ
          · simp only [live,c,Bool.false_or,decide_eq_true_eq] at l; exact decodable h σ l
          · exact current _ σ c)
        (fun σ _ c => waits _ σ c)
        (fun σ m _ => by simp [live,m])
      rw [scheduled] at rules
      have := pass_bound events dev H0 samples coins slots (fun h => credit h.length) K F a e s h (classOf live ω)
        rules.1 rules.2 (timed_of_run events dev H0 reveal slots writer seeds digests h) Y (opened h) (work h) word
        (count h) digests pos
      exact Nat.le_trans this (Nat.le_of_eq (by ac_rfl))
  exact Nat.le_trans each (Nat.le_of_eq (by ac_rfl))

/-- **The headline under the resealing rules.** The headline's count, over every memory (each word
    uniform) and each pass's coins, the verifier crediting from the declared schedule
    (`declaredCredit`: a pair whose key is in use at the pass's time and whose data has been committed
    for P). The protocol: each pass's events have declared times (`sched`, `time`, `scheduled`,
    `sorted`, `horizon`) and the declared re-keys meet R1 (`expire`: up to the horizon T every key in
    use was drawn less than P ago). Hardware: `Hardware` of each pass's device (`hard`: what it
    carries in varies only with the words under keys drawn before the pass, and what a load or forward
    call made when so many words are out tells it only with the words under keys drawn by then), at
    most F forward calls (`work`), fewer than 2^a steps a pass (`count`). No assumption: each pass's
    writer is the run's (`writer`), which restricts no device. Idealized primitive, the codec: a
    uniform permutation per key, whose decode calls answered with a pair's data are of pairs in use
    (`decodable`), at most Y a pass; any other decode call is answered by `away`. Idealized primitive,
    H: as in `headline`. COUNT. -/
theorem headline_rules (events : List (List Event)) (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b)
    (H0 : Fin Z × Fin Q → Fin D) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat) (samples coins C O : Nat) (slots : 0 < N*n)
    (K F a e s : Nat)
    (sched : Nat → Timed) (scheduled : ∀ p, (sched p).map (·.2) = upTo events p)
    (sorted : ∀ p, (sched p).Pairwise fun x y => x.1 ≤ y.1) {P T : Nat} (time : Nat → Nat) (horizon : ∀ p, time p ≤ T)
    (expire : ∀ p, KeysExpire (sched p) P T)
    (hard : ∀ h, (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^a)
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots)
    (decodable : ∀ h, ∀ σ ∈ (dev h).opens, Current (sched h.length) (time h.length) n σ)
    (Y : Nat) (opened : ∀ h, (dev h).opens.length ≤ Y)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (starts : events.flatten.head? ≠ some .read) (word : 2^K ≤ Q) (seeds : 0 < Z) (digests : 0 < D) (pos : 0 < b) :
    ((tables (N*n) Q).flatMap fun M => (seqs (passes R Z D coins) events.length).map (Prod.mk M)).countP (fun w =>
        runShort events dev H0 commit reveal samples coins C O slots (fun h => declaredCredit P n sched time h.length) K F a e s
          w.1 w.2) * (D * 2^s * Z) ≤
      events.length * ((Z^R * (D^R * coins))^(events.length-1) *
        (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
          (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins)) * ((tables (N*n) Q).length * D^R * Z^R) :=
  headline_credited events dev H0 commit reveal samples coins C O slots (fun p σ => declaredCredit P n sched time p σ) K F a e s sched
    scheduled sorted time horizon expire (fun p σ => declared_current sched time p σ) (fun p σ => declared_waits sched time p σ) hard work count writer
    decodable Y opened reads room starts word seeds digests pos

end

end Constructions.ForcedReads
