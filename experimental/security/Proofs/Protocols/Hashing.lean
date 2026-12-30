module

public import security.Definitions.Protocols.Hashing
public import security.Proofs.Protocols.Transfer
public import security.Proofs.Correspondence

/-! From verified digests to actual query inputs on a large common
    family. No re-execution, extraction of a new prover, or conditioning
    on eventual success is involved. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Hashing
variable {X H D : Type} {N : Nat} {xs : List X} {hs : List H}
    {hash : H → D → Fin N} {target : X → D} {query : X → Option D}
    {respond : X → Option (Fin N) → Option (Fin N)}

private theorem partition (f : H → Fin N) (E : H → Prop)
    (bound : ∀ d, N * hits hs (fun h => f h = d ∧ E h) ≤ hits hs (fun h => f h = d)) :
    N * hits hs E ≤ hs.length := by
  have aux (ds : List (Fin N)) (nd : ds.Nodup) :
      N * hits hs (fun h => f h ∈ ds ∧ E h) ≤ hits hs (fun h => f h ∈ ds) := by
    induction ds with
    | nil => simp [hits]
    | cons d ds ih =>
      obtain ⟨out,nd⟩ := List.nodup_cons.mp nd
      have eq : hits hs (fun h => f h ∈ d::ds) =
          hits hs (fun h => f h = d) + hits hs (fun h => f h ∈ ds) := by
        clear ih bound
        induction hs with
        | nil => simp [hits]
        | cons h hs step =>
          simp only [hits,List.countP_cons,decide_eq_true_eq,List.mem_cons] at *
          by_cases e : f h = d <;> simp [e,out] at step ⊢ <;> omega
      rw [eq]
      refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.split hs (b := fun h => f h = d ∧ E h) (c := fun h => f h ∈ ds ∧ E h) ?_)) ?_
      · exact fun h y => (List.mem_cons.mp y.1).imp (fun e => ⟨e,y.2⟩) (fun e => ⟨e,y.2⟩)
      · rw [Nat.mul_add]
        exact Nat.add_le_add (bound d) (ih nd)
  have full := aux (List.finRange N) (List.nodup_finRange N)
  have eq : (fun h => f h ∈ List.finRange N ∧ E h) = E := by funext h; simp
  rw [eq] at full
  simpa [hits] using full

/-- If the target was missed, any postprocessing of the one observed
    answer still succeeds on at most a 1/N fraction of the seeds. -/
theorem Fresh.miss (fresh : Fresh hs hash) {x : X} (miss : query x ≠ some (target x)) :
    N * hits hs (fun h => Correct hash target query respond (x,h)) ≤ hs.length := by
  cases eq : query x with
  | none =>
    cases reply : respond x none with
    | none => simp [Correct,answer,eq,reply,hits]
    | some e =>
      refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono hs ?_)) (fresh.uniform (target x) e)
      intro h ok
      simpa [Correct,answer,eq,reply,eq_comm] using ok
  | some q =>
    apply partition (fun h => hash h q)
    intro d
    cases reply : respond x (some d) with
    | none =>
      have no (h) : ¬ (hash h q = d ∧ Correct hash target query respond (x,h)) := by
        rintro ⟨hd,ok⟩
        simp [Correct,answer,eq,hd,reply] at ok
      simp [hits,no]
    | some e =>
      refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono hs ?_))
        (fresh.pair q (target x) (by rintro rfl; contradiction) d e)
      rintro h ⟨hd,ok⟩
      exact ⟨hd,by simpa [Correct,answer,eq,hd,reply,eq_comm] using ok⟩

/-- A base run counts only if at least one of its *actual* trials
    survived. This allows arbitrary further checks and selective aborts. -/
private theorem rows (E : X × H → Prop) (good : X → Prop)
    (row : ∀ x ∈ xs, N * hits hs (fun h => E (x,h)) ≤
      (1 + (N-1) * hits [x] good) * hs.length) :
    N * hits (trials xs hs) E ≤ (xs.length + (N-1) * hits xs good) * hs.length := by
  induction xs with
  | nil => simp [trials,hits]
  | cons x xs ih =>
    rw [List.forall_mem_cons] at row
    have add := Nat.add_le_add row.1 (ih row.2)
    simp only [trials,List.flatMap_cons,hits,List.countP_append,List.countP_map,Function.comp_def,
      List.length_cons,List.countP_cons,List.countP_nil,Nat.mul_add,Nat.add_mul,Nat.one_mul,
      Nat.zero_add] at add ⊢
    omega

variable {A B : X × H → Prop} {δ k : Nat}

/-- Charge missed queries only on base runs without a surviving hit.
    A union bound charging 1/N on every run would lose sharpness. -/
theorem support_bound (positive : 0 < N) (fresh : Fresh hs hash)
    (transfer : Transfers (trials xs hs) δ A B)
    (checked : ∀ w, A w → B w → Correct hash target query respond w) :
    let E := fun w => w ∈ trials xs hs ∧ A w ∧ B w ∧ query w.1 = some (target w.1)
    let good := fun x => ∃ h, E (x,h)
    N * hits (trials xs hs) A ≤
      N * δ + (xs.length + (N-1) * hits xs good) * hs.length := by
  classical
  intro E good
  have split : hits (trials xs hs) A ≤ δ + hits (trials xs hs) (fun w => A w ∧ B w) := by
    refine Nat.le_trans (hits.split _ ?_) (Nat.add_le_add transfer (Nat.le_refl _))
    intro w a
    exact (Classical.em (B w)).symm.imp (fun b => ⟨a,b⟩) (fun b => ⟨a,b⟩)
  refine Nat.le_trans (Nat.mul_le_mul_left N split) ?_
  rw [Nat.mul_add]
  refine Nat.add_le_add_left (rows _ _ ?_) _
  intro x mem
  by_cases hit : good x
  · have eq : 1 + (N-1) * hits [x] good = N := by simp [hits,hit]; omega
    rw [eq]
    exact Nat.mul_le_mul_left N List.countP_le_length
  have bad : hits [x] good = 0 := by simp [hits,hit]
  rw [bad,Nat.mul_zero,Nat.add_zero,Nat.one_mul]
  by_cases eq : query x = some (target x)
  · have zero : hits hs (fun h => A (x,h) ∧ B (x,h)) = 0 := by
      rw [hits.restrict]
      have no (h) : ¬ (h ∈ hs ∧ A (x,h) ∧ B (x,h)) := by
        rintro ⟨m,a,b⟩
        exact hit ⟨h,List.mem_flatMap.mpr ⟨x,mem,List.mem_map_of_mem m⟩,a,b,eq⟩
      simp [hits,no]
    simp [zero]
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono hs (fun h t => checked (x,h) t.1 t.2)))
      (fresh.miss eq)

/-- Above the exact threshold, the same eligible query inputs work
    across more than k base runs. The trace may itself depend on the
    seed. We need fixed positions only on surviving target queries. -/
theorem correspondence {J G : Type} (bits : D → J → Bool)
    {τ : X × H → G → Bool} {eligible : G → Prop} {src : J → Option G}
    (positive : 0 < N) (fresh : Fresh hs hash)
    (transfer : Transfers (trials xs hs) δ A B)
    (checked : ∀ w, A w → B w → Correct hash target query respond w)
    (inside : ∀ i g, src i = some g → eligible g)
    (seen : ∀ w ∈ trials xs hs, A w → B w → ∀ q, query w.1 = some q →
      Materialized (τ w) (bits q) src)
    (many : N * δ + (xs.length + (N-1) * k) * hs.length < N * hits (trials xs hs) A) :
    ∃ E : X × H → Prop,
      (∀ w, E w → w ∈ trials xs hs ∧ A w ∧ B w ∧ query w.1 = some (target w.1)) ∧
      k < hits xs (fun x => ∃ h, E (x,h)) ∧
      Matches E τ (fun w => bits (target w.1)) eligible (fun _ => True) := by
  classical
  let E := fun w => w ∈ trials xs hs ∧ A w ∧ B w ∧ query w.1 = some (target w.1)
  have lots : k < hits xs (fun x => ∃ h, E (x,h)) := by
    apply Nat.lt_of_not_le
    intro small
    exact Nat.not_le_of_gt many (Nat.le_trans (support_bound positive fresh transfer checked)
      (Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.add_le_add_left
        (Nat.mul_le_mul_left _ small) _)) _))
  refine ⟨E,fun _ t => t,lots,match_inputs inside ?_ ?_⟩
  · apply Classical.byContradiction
    intro empty
    have no (x : X) : ¬ ∃ h, E (x,h) := fun ⟨h,t⟩ => empty ⟨(x,h),t⟩
    simp [hits,no] at lots
  · rintro w ⟨m,a,b,eq⟩
    exact seen w m a b _ eq


/-- Recursion may change every prover message. It suffices that on
    surviving executions, equal observations before the proof force
    equal target digests. No private digest wire is required. -/
theorem of_observation {J G : Type} (bits : D → J → Bool)
    {τ : X × H → G → Bool} {eligible : G → Prop} {src : J → Option G}
    (positive : 0 < N) (fresh : Fresh hs hash)
    (transfer : Transfers (trials xs hs) δ A B)
    (same : ∀ x h h', (x,h) ∈ trials xs hs → (x,h') ∈ trials xs hs →
      A (x,h) → A (x,h') → B (x,h) → B (x,h') →
      (query x).map (hash h) = (query x).map (hash h') →
      hash h (target x) = hash h' (target x))
    (inside : ∀ i g, src i = some g → eligible g)
    (seen : ∀ w ∈ trials xs hs, A w → B w → ∀ q, query w.1 = some q →
      Materialized (τ w) (bits q) src)
    (many : N * δ + (xs.length + (N-1) * k) * hs.length < N * hits (trials xs hs) A) :
    ∃ E : X × H → Prop,
      (∀ w, E w → w ∈ trials xs hs ∧ A w ∧ B w ∧ query w.1 = some (target w.1)) ∧
      k < hits xs (fun x => ∃ h, E (x,h)) ∧
      Matches E τ (fun w => bits (target w.1)) eligible (fun _ => True) := by
  let C := fun w => w ∈ trials xs hs ∧ B w
  have step : Transfers (trials xs hs) δ A C := transfer.map (fun _ m _ b => ⟨m,b⟩)
  have factors := factors_iff (fun w => A w ∧ C w)
    (fun w => (w.1,(query w.1).map (hash w.2))) (fun w => hash w.2 (target w.1))
  have witness := factors.mpr (by
    rintro ⟨x,h⟩ ⟨y,h'⟩ ⟨a,m,b⟩ ⟨a',m',b'⟩ eq
    obtain ⟨rfl,obs⟩ := Prod.mk.inj eq
    exact same _ _ _ m m' a a' b b' obs)
  obtain ⟨post,ok⟩ := witness
  obtain ⟨E,sub,lots,matchE⟩ := correspondence bits (respond := fun x d => post (x,d))
    (target := target) (query := query) positive fresh step
    (fun w a c => ok w ⟨a,c⟩) inside (fun w m a c => seen w m a c.2) many
  refine ⟨E,?_,lots,matchE⟩
  intro w e
  obtain ⟨m,a,⟨_,b⟩,q⟩ := sub w e
  exact ⟨m,a,b,q⟩

end Verity.Security.Hashing
