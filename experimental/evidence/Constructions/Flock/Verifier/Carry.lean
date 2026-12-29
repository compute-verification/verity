import evidence.Constructions.Flock.Verifier.Flow

/-! Loops that thread a state. The deployed verifier writes them as `for`
    over a range, Core as a loop whose bodies pass a carry on: both are the
    fold of one step over the positions. -/
set_option autoImplicit false
namespace Verity.Local
variable {m : Type → Type} [Monad m] [LawfulMonad m] {σ τ : Type}

/-- The step at each position below n, in order. -/
def steps (step : Nat → σ → m σ) (n : Nat) (s : σ) : m σ :=
  (List.range' 0 n).foldlM (fun s i => step i s) s

/-- A `for` over a range that never leaves early is the fold of its body. -/
theorem forIn_steps (n : Nat) (s : σ) (body : Nat → σ → m (ForInStep σ)) (step : Nat → σ → m σ)
    (each : ∀ i s, body i s = ForInStep.yield <$> step i s) :
    forIn [0:n] s body = steps step n s := by
  have : body = fun i s => ForInStep.yield <$> step i s := by funext i s; exact each i s
  rw [this,Std.Legacy.Range.forIn_eq_forIn_range',steps]
  simp

omit [LawfulMonad m] in
/-- A fold in a state monad folds the pair of its state and the monad's. -/
theorem steps_run (step : Nat → σ → StateT τ m σ) (n : Nat) (s : σ) (t : τ) :
    (steps step n s).run t = steps (fun i (p : σ × τ) => (step i p.1).run p.2) n (s,t) := by
  unfold steps
  induction List.range' 0 n generalizing s t with
  | nil => rfl
  | cons i l ih =>
    simp only [List.foldlM_cons,StateT.run_bind]
    exact bind_congr fun p => ih p.1 p.2

/-- A fold whose states correspond under `f` step by step. -/
theorem steps_map {ρ : Type} (f : σ → ρ) (n : Nat) (s : σ) (g : Nat → σ → m σ) (h : Nat → ρ → m ρ)
    (same : ∀ i s, h i (f s) = f <$> g i s) : steps h n (f s) = f <$> steps g n s := by
  unfold steps
  induction List.range' 0 n generalizing s with
  | nil => simp
  | cons i l ih =>
    simp only [List.foldlM_cons,same,map_eq_pure_bind,bind_assoc,pure_bind]
    exact bind_congr fun s => by rw [ih s,map_eq_pure_bind]

/-- A `for` over an array's items is the fold over their places. -/
theorem forIn_places {α : Type} [Inhabited α] (xs : Array α) (s : σ)
    (body : α → σ → m (ForInStep σ)) (step : α → σ → m σ) (each : ∀ a s, body a s = ForInStep.yield <$> step a s) :
    forIn xs s body = steps (fun i => step xs[i]!) xs.size s := by
  have : body = fun a s => ForInStep.yield <$> step a s := by funext a s; exact each a s
  rw [this,← Array.forIn_toList]
  simp only [List.forIn_yield_eq_foldlM,steps]
  suffices ∀ (l : List α) (k : Nat) (s : σ), xs.toList.drop k = l →
      l.foldlM (fun s a => step a s) s = (List.range' k l.length).foldlM (fun s i => step xs[i]! s) s by
    simpa using this xs.toList 0 s rfl
  intro l
  induction l with
  | nil => intro k s _; rfl
  | cons a l ih =>
    intro k s h
    have here : xs[k]! = a := by
      have := congrArg List.head? h
      simp only [List.head?_drop,List.head?_cons,Array.getElem?_toList] at this
      simp [getElem!_def,this]
    have next : xs.toList.drop (k+1) = l := by rw [← List.drop_drop,h]; rfl
    simp only [List.length_cons,List.range'_succ,List.foldlM_cons,here]
    exact bind_congr fun s => ih (k+1) s next

/-- A `for` whose state keeps, beside that of a fold, what the position fixes. -/
theorem forIn_follow {ρ : Type} (f : Nat → σ → ρ) (n : Nat) (s : σ) (body : Nat → ρ → m (ForInStep ρ))
    (step : Nat → σ → m σ)
    (each : ∀ i s, i < n → body i (f i s) = (fun s => ForInStep.yield (f (i+1) s)) <$> step i s) :
    forIn [0:n] (f 0 s) body = f n <$> steps step n s := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range',steps]
  simp only [Std.Legacy.Range.size,Nat.sub_zero,Nat.add_sub_cancel,Nat.div_one]
  suffices ∀ j k s, k + j = n → forIn (List.range' k j) (f k s) body =
      f n <$> (List.range' k j).foldlM (fun s i => step i s) s from this n 0 s (by omega)
  intro j
  induction j with
  | zero => intro k s e; simp at e; simp [e]
  | succ j ih =>
    intro k s e
    simp only [List.range'_succ,List.forIn_cons,List.foldlM_cons,each k s (by omega),map_eq_pure_bind,bind_assoc,pure_bind]
    exact bind_congr fun s => by rw [ih (k+1) s (by omega),map_eq_pure_bind]

/-- A fold of pure steps is a value. -/
theorem steps_pure (g : Nat → σ → σ) (n : Nat) (s : σ) :
    steps (m := m) (fun i s => pure (g i s)) n s = pure ((List.range' 0 n).foldl (fun s i => g i s) s) := by
  simp [steps]

variable {S X V : Type}

/-- Core's loop with a carry and no item results is the fold of its body,
    when `wires` lays the state out on the carry's wires. -/
theorem iterate_steps (wires : σ → S → V) (n : Nat) (step : Nat → σ → m σ)
    (body : Fin n → (S ⊕ X → V) → m (S ⊕ Empty → V)) (x : Dataflow.Batch S n X → V) (s : σ)
    (start : x ∘ Sum.inl = wires s)
    (each : ∀ i s, body i (Sum.elim (wires s) fun a => x (.inr (i,a))) =
      (fun s => Sum.elim (wires s) Empty.elim) <$> step i.val s) :
    Dataflow.iterateM body x = (fun s => Sum.elim (wires s) fun z => z.2.elim) <$> steps step n s := by
  have ends : ∀ {n : Nat} (s : σ) (y : Dataflow.Batch S n Empty → V), y ∘ Sum.inl = wires s →
      y = Sum.elim (wires s) fun z => z.2.elim := by
    intro n s y h
    funext i
    cases i with
    | inl i => exact congrFun h i
    | inr z => exact z.2.elim
  suffices h : ∀ (k n : Nat) (body : Fin n → (S ⊕ X → V) → m (S ⊕ Empty → V)) (x : Dataflow.Batch S n X → V)
      (s : σ), x ∘ Sum.inl = wires s →
      (∀ i s, body i (Sum.elim (wires s) fun a => x (.inr (i,a))) =
        (fun s => Sum.elim (wires s) Empty.elim) <$> step (k + i.val) s) →
      Dataflow.iterateM body x = (fun s => Sum.elim (wires s) fun z => z.2.elim) <$>
        (List.range' k n).foldlM (fun s i => step i s) s from
    h 0 n body x s start (by simpa using each)
  clear each start s x body n
  intro k n
  induction n generalizing k with
  | zero =>
    intro body x s start _
    simp only [Dataflow.iterateM,List.range'_zero,List.foldlM_nil,map_pure]
    exact congrArg pure (ends s _ start)
  | succ n ih =>
    intro body x s start each
    have first : (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a))) =
        Sum.elim (wires s) fun a => x (.inr (0,a)) := by
      rw [← start]; rfl
    simp only [Dataflow.iterateM,first,each,List.range'_succ,List.foldlM_cons,Fin.val_zero,Nat.add_zero,
      map_eq_pure_bind,bind_assoc,pure_bind,Sum.elim_inl]
    refine bind_congr fun s' => ?_
    rw [ih (k+1) (fun i => body i.succ) _ s' rfl (fun i s => by
      have := each i.succ s
      simpa [Nat.add_assoc,Nat.add_comm 1] using this)]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    exact bind_congr fun e => congrArg pure (ends e _ rfl)

section Rounds
variable {K : Type} {ty : K → Type} {I J O : Type}

/-- Run one indexed body n times over a carry S, whose wires in scope are
    `carry` and which the rest reads back through `back`. A body reads the
    carry and any wire in scope. -/
def Flow.rounds [DecidableEq I] {n : Nat} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) : Flow ty I O :=
  Flow.loop (S := S) (X := I) (Y := Empty)
    (fun i => (Dataflow.ret (Sum.elim id Empty.elim)).comp ((body i).rewire reads))
    (Sum.elim carry Prod.snd) (fun i => (back i).map Sum.inl) rest

theorem Flow.eval_rounds [DecidableEq I] {n : Nat} (truth : Val ty → Option Bool) (wires : σ → S → Val ty)
    (step : Nat → σ → Except String σ) (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) (x : I → Val ty) (s : σ) (start : x ∘ carry = wires s)
    (each : ∀ i s, Flow.eval truth (body i) (Sum.elim (wires s) x ∘ reads) = wires <$> step i.val s) :
    Flow.eval truth (Flow.rounds body reads carry back rest) x =
      steps step n s >>= fun s => Flow.eval truth rest fun i => match back i with
        | some c => wires s c
        | none => x i := by
  unfold Flow.rounds
  rw [Flow.eval_loop,iterate_steps wires n step _ _ s start]
  · simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    refine bind_congr fun s => ?_
    congr 1
    funext i
    cases back i <;> rfl
  · intro i s
    have h := each i s
    simp only [Flow.eval] at h ⊢
    rw [Dataflow.foldActions_comp,Dataflow.foldActions_rewire]
    have e : (Sum.elim (wires s) fun a => (x ∘ Sum.elim carry Prod.snd) (Sum.inr (i,a))) ∘ reads =
        Sum.elim (wires s) x ∘ reads := rfl
    rw [e,h]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    refine bind_congr fun s => congrArg pure ?_
    funext c
    cases c with
    | inl c => rfl
    | inr c => exact c.elim

/-- Every body has the same steps, once per position. -/
theorem names_rounds [DecidableEq I] {n : Nat} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) (each : List String) (same : ∀ i, Flow.names (body i) = each) :
    Flow.names (Flow.rounds body reads carry back rest) = (List.replicate n each).flatten ++ Flow.names rest := by
  have h : ∀ i, List.map (fun s : (k : Nat) × Step ty k => s.2.name) (body i).actions = each := same
  simp only [Flow.names,Flow.rounds,Flow.loop,Dataflow.actions_loop,Dataflow.actions_comp,Dataflow.actions_ret,Dataflow.actions_rewire,
    List.append_nil,List.map_append,List.map_flatMap,h]
  congr 1
  rw [List.flatMap_def,List.map_const',List.length_finRange]

end Rounds

end Verity.Local
