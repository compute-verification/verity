import security.Proofs.InputComplexity

/-! A cut in the order of the copies. The output already emitted and the
    still pending deliveries suffice for all choices of the later inputs. -/
set_option autoImplicit false
namespace Verity.InputComplexity
open Program
variable {F : Description} {r : Result} {c : Nat} {xs ys : List Word}

private theorem assoc (xs ys zs : List Word) :
    deliver (deliver xs ys) zs = deliver xs (deliver ys zs) := by
  induction xs generalizing ys zs with
  | nil => rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      cases zs with
      | nil => rfl
      | cons => simp [deliver,ih]

private theorem number_mono (m : Nat) (n : Nat) (h : m ≤ n) :
    (number m).length ≤ (number n).length := by
  induction n using Nat.strongRecOn generalizing m with
  | ind n ih =>
    cases n with
    | zero =>
      have : m = 0 := by omega
      simp [this]
    | succ n =>
      cases m with
      | zero => simp [number]
      | succ m =>
        have le := ih (n/2) (by omega) (m/2) (by omega)
        simp only [number,List.length_cons]
        omega

private theorem frame_join (x y : Word) :
    (frame (x ++ y)).length ≤ (frame x).length + (frame y).length := by
  simp only [frame,List.length_append]
  cases hx : x.length with
  | zero => simp
  | succ a =>
    cases hy : y.length with
    | zero => simp
    | succ b =>
      rw [Nat.add_succ,number]
      simp only [List.length_cons]
      rcases Nat.le_total a b with le | le
      · have hi := number_mono ((a+1+b)/2) (b+1) (by omega)
        have lo : 2 ≤ (number (a+1)).length := by simp [number]
        omega
      · have hi := number_mono ((a+1+b)/2) (a+1) (by omega)
        have lo : 2 ≤ (number (b+1)).length := by simp [number]
        omega

private def width (xs : List Word) := (xs.flatMap frame).length

private theorem join (xs ys : List Word) :
    width (deliver xs ys) ≤ width xs + width ys := by
  induction xs generalizing ys with
  | nil => simp [deliver,width]
  | cons x xs ih =>
    cases ys with
    | nil => simp [deliver,width]
    | cons y ys =>
      have a := ih ys
      have b := frame_join x y
      simp only [width,deliver,List.flatMap_cons,List.length_append] at a ⊢
      omega

private theorem drop_join (xs ys : List Word) (i : Nat) :
    (deliver xs ys).drop i = deliver (xs.drop i) (ys.drop i) := by
  induction i generalizing xs ys with
  | zero => simp
  | succ i ih =>
    cases xs <;> cases ys <;> simp [deliver,deliver_nil,ih]

private theorem skip (xs : List Word) (i : Nat) :
    width (xs.drop i) ≤ width xs - i := by
  induction i generalizing xs with
  | zero => simp
  | succ i ih =>
    cases xs with
    | nil => simp [width]
    | cons a xs =>
      have pos : 0 < (frame a).length := by cases h : a.length <;> simp [frame,h,number]
      simp only [List.drop_succ_cons]
      apply Nat.le_trans (ih xs)
      simp only [width,List.flatMap_cons,List.length_append]
      omega

/-- A sender at distance j ≥ 1 pays for an answer field and j-1 skipped
    destinations. At most c-j bits can reach this cut from that sender. -/
def crossingBits (c : Nat) := (c-1)*c/2

private theorem crossing_step (c : Nat) :
    crossingBits (c-1) + (c-1) = crossingBits c := by
  cases c with
  | zero => rfl
  | succ c =>
    cases c with
    | zero => rfl
    | succ n =>
      simp only [crossingBits,Nat.add_sub_cancel,Nat.succ_mul,Nat.mul_succ]
      omega

/-- After skipping any i inboxes, the rest fit the budget for distance i+1. -/
private def Within (c : Nat) (xs : List Word) :=
  ∀ i, width (xs.drop i) ≤ crossingBits (c-i)

private theorem advance {c : Nat} {xs ys : List Word} (h : Within c xs)
    (step : width ys ≤ c-1) : Within c (deliver xs.tail ys) := by
  intro i
  rw [drop_join]
  apply Nat.le_trans (join _ _)
  have prev := h (i+1)
  rw [show xs.tail.drop i = xs.drop (i+1) from by cases xs <;> simp]
  rw [← crossing_step (c-i)]
  apply Nat.add_le_add
  · simpa only [Nat.sub_sub] using prev
  · have eq : c-i-1 = c-1-i := by omega
    rw [eq]
    exact Nat.le_trans (skip _ _) (Nat.sub_le_sub_right step _)

/-- Take one successful execution as a reference. Other continuations may
    cost more or even abort. Every one that finishes has the same prefix. -/
private theorem cutFrom (front : List Word) (pending : List Word)
    (bound : Within c pending)
    (run : Executes F (deliver (front ++ ys) pending) r)
    (work : r.cost.cLoc ≤ c) :
    ∃ (sent : Word) (left : List Word), (left.flatMap frame).length ≤ crossingBits c ∧
      ∀ tail result, Executes F (deliver (front ++ tail) pending) result →
        ∃ rest, Executes F (deliver tail left) rest ∧ result.output = sent ++ rest.output := by
  induction front generalizing pending r with
  | nil =>
    exact ⟨[],pending,(by simpa [width] using bound 0),
      fun _ s ok => ⟨s,ok,rfl⟩⟩
  | cons a front ih =>
    have expand (tail : List Word) :
        deliver (a :: front ++ tail) pending =
          (a ++ pending.headD []) :: deliver (front ++ tail) pending.tail := by
      cases pending <;> simp [deliver,deliver_nil]
    rw [expand] at run
    cases run with
    | @step x xs h out msgs rest ran sent next =>
      simp only [Result.prepend,Cost.prepend,Nat.max_le] at work
      have paid : width msgs ≤ c-1 := by
        have first := work.1
        unfold History.work at first
        rw [sent] at first
        exact Nat.le_trans (skip (out :: msgs) 1) (Nat.sub_le_sub_right (by unfold width; omega) 1)
      rw [assoc] at next
      obtain ⟨pre,left,size,after⟩ := ih _ (advance bound paid) next work.2
      refine ⟨out ++ pre,left,size,?_⟩
      intro tail result other
      rw [expand] at other
      cases other with
      | step ran' sent' next' =>
        obtain rfl := Option.some.inj (ran.symm.trans ran')
        obtain ⟨rfl,rfl⟩ := List.cons.inj (frames_injective (sent.symm.trans sent'))
        rw [assoc] at next'
        obtain ⟨last,ok,eq⟩ := after _ _ next'
        exact ⟨last,ok,by simp [Result.prepend,eq]⟩

/-- Cut between two groups of ports. For every continuation that finishes,
    the earlier copies contribute the same answer prefix and the same
    pending messages. Only these messages can influence later copies. -/
theorem Executes.cut (front : List Word) (run : Executes F (front ++ ys) r)
    (work : r.cost.cLoc ≤ c) :
    ∃ (sent : Word) (left : List Word), (left.flatMap frame).length ≤ crossingBits c ∧
      ∀ tail result, Executes F (front ++ tail) result →
        ∃ rest, Executes F (deliver tail left) rest ∧ result.output = sent ++ rest.output := by
  have start : Within c [] := by intro i; simp [width]
  simpa only [deliver_nil] using cutFrom (ys := ys) (F := F) (r := r) front [] start
    (by rwa [deliver_nil]) work

private theorem options (k : Nat) : (words k).length + 1 = 2^(k+1) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Nat.pow_succ _ (k+1)]
    simp only [words,List.length_cons,List.length_append,List.length_map]
    omega

variable {A B : Type}

/-- Every row that is not completely correct loses at least one draw. -/
theorem hits_rows (rows : List A) (queries : List B) (win : A × B → Prop) :
    hits (rows.flatMap fun a => queries.map (Prod.mk a)) win ≤
      rows.length * (queries.length - 1) + hits rows (fun a => ∀ q ∈ queries, win (a,q)) := by
  classical
  induction rows with
  | nil => simp [hits]
  | cons x xs ih =>
    let test := fun q => decide (win (x,q))
    have row : queries.countP test ≤ queries.length - 1 +
        (if ∀ q ∈ queries, win (x,q) then 1 else 0) := by
      have bound : queries.countP test ≤ queries.length := List.countP_le_length
      split
      · omega
      · rename_i bad
        have ne : queries.countP test ≠ queries.length := by
          intro eq
          exact bad (fun q mem => of_decide_eq_true (List.countP_eq_length.mp eq q mem))
        omega
    unfold hits at *
    rw [List.flatMap_cons,List.countP_append,List.countP_map,List.length_cons,Nat.succ_mul,
      List.countP_cons]
    simp only [Function.comp_def,decide_eq_true_eq] at *
    unfold test at row
    omega

/-- The same first inputs must admit all the requested continuations.
    No answer bit can be emitted before the cut when a later input can
    still flip the answer. Distinct rows then require distinct inboxes. -/
theorem lookup_bound (F : Description) (rows : List A) (distinct : rows.Nodup)
    (E : A → Prop) (front : A → List Word) (back : B → List Word) (answer : A → B → Bool)
    (changes : ∀ a, E a → ∃ i j, answer a i ≠ answer a j)
    (separates : ∀ a, E a → ∀ b, E b → (∀ i, answer a i = answer b i) → a = b)
    (works : ∀ a, E a → ∀ i, ∃ r, Executes F (front a ++ back i) r ∧
      r.cost.cLoc ≤ c ∧ r.output = [answer a i]) :
    hits rows E ≤ 2^(crossingBits c+1)-1 := by
  classical
  let good (a : A) (m : List Word) := (m.flatMap frame).length ≤ crossingBits c ∧
    ∀ i, ∃ r, Executes F (deliver (back i) m) r ∧ r.output = [answer a i]
  have ex (a : A) : ∃ m, E a → good a m := by
    by_cases ha : E a
    · obtain ⟨i,j,diff⟩ := changes a ha
      obtain ⟨u,run,w,out⟩ := works a ha i
      obtain ⟨pre,m,size,next⟩ := run.cut (front a) w
      have empty : pre = [] := by
        obtain ⟨v,other,_,out'⟩ := works a ha j
        obtain ⟨_,_,first⟩ := next _ _ run
        obtain ⟨_,_,second⟩ := next _ _ other
        cases pre with
        | nil => rfl
        | cons p ps =>
          rw [out,List.cons_append] at first
          rw [out',List.cons_append] at second
          exact False.elim (diff ((List.cons.inj first).1.trans (List.cons.inj second).1.symm))
      refine ⟨m,fun _ => ⟨size,?_⟩⟩
      intro q
      obtain ⟨_,ok,_,eq⟩ := works a ha q
      obtain ⟨_,rest,preEq⟩ := next _ _ ok
      exact ⟨_,rest,by simpa [empty] using preEq.symm.trans eq⟩
    · exact ⟨[],fun h => False.elim (ha h)⟩
  let m := fun a => (ex a).choose
  have spec (a : A) (h : E a) : good a (m a) := (ex a).choose_spec h
  have finite : Accounting.possibilities E (fun a => (m a).flatMap frame)
      (2^(crossingBits c+1)-1) := by
    refine ⟨words (crossingBits c),?_,fun a h => mem_words_of_length_le (spec a h).1⟩
    rw [← options]
    omega
  apply finite.count rows distinct
  intro a b ha hb slots
  have same : m a = m b := frames_injective slots
  apply separates a ha b hb
  intro i
  obtain ⟨_,ra,oa⟩ := (spec a ha).2 i
  obtain ⟨_,rb,ob⟩ := (spec b hb).2 i
  rw [same] at ra
  rw [ra.deterministic rb,ob] at oa
  exact (List.cons.inj oa).1.symm

/-- A fixed port boundary also splits the advice at a fixed position.
    The port contents may change without shifting that position. -/
theorem initial_split (z : List Word) (n : Nat) (x y : List Word)
    (enough : n ≤ z.length) (size : x.length = n) :
    initial z (x ++ y) = initial (z.take n) x ++ initial (z.drop n) y := by
  induction n generalizing z x with
  | zero =>
    obtain rfl := List.eq_nil_of_length_eq_zero size
    simp [initial,deliver]
  | succ n ih =>
    cases z with
    | nil => simp at enough
    | cons a z =>
      cases x with
      | nil => simp at size
      | cons b x =>
        simp only [List.length_cons,Nat.succ_le_succ_iff,Nat.succ.injEq] at enough size
        simpa only [initial,List.cons_append,List.map_cons,List.take_succ_cons,List.drop_succ_cons,
          deliver,List.cons.injEq,true_and] using ih z x enough size

end Verity.InputComplexity
