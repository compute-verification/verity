import evidence.Constructions.Flock.Verifier.Runs

/-! Loops over named wires: a body that reads the wires it is run among, a
    fold on one wire, and a body repeated as often as a wire says. Core fixes
    a loop's count when the graph is built, so the last repeats its body a
    usual number of times, each under a test, and one step takes what is
    left. At an honest message's count nothing is. -/
set_option autoImplicit false
namespace Verity.Local
variable {K : Type} {ty : K → Type} {I O S : Type}

/-- Where a loop's body reads: the carry on the wires it leaves on, and any other wire in scope. -/
def fed (leaves : I → Option S) (i : I) : S ⊕ I := match leaves i with
  | some s => .inl s
  | none => .inr i

section Bounded
variable {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type}

/-- The steps from `usual` up to n: none when a list is as long as usual. -/
def surplus (step : Nat → σ → m σ) (usual n : Nat) (s : σ) : m σ :=
  (List.range' usual (n - usual)).foldlM (fun s i => step i s) s

/-- n steps are a fixed number of guarded ones, then the surplus. -/
theorem steps_upTo (step : Nat → σ → m σ) (usual n : Nat) (s : σ) :
    steps step n s = steps (fun i s => if i < n then step i s else pure s) usual s >>= surplus step usual n := by
  unfold steps surplus
  have low : ∀ (l : List Nat) (s : σ), (∀ i ∈ l, i < n) → l.foldlM (fun s i => if i < n then step i s else pure s) s =
      l.foldlM (fun s i => step i s) s := by
    intro l
    induction l with
    | nil => intro s _; rfl
    | cons i l ih =>
      intro s h
      simp only [List.foldlM_cons,h i (by simp),↓reduceIte]
      exact bind_congr fun s => ih s fun i mem => h i (by simp [mem])
  have high : ∀ (l : List Nat) (s : σ), (∀ i ∈ l, n ≤ i) →
      l.foldlM (fun s i => if i < n then step i s else pure s) s = pure s := by
    intro l
    induction l with
    | nil => intro s _; rfl
    | cons i l ih =>
      intro s h
      rw [List.foldlM_cons,ite_eq_right (Nat.not_lt.mpr (h i (by simp))),pure_bind]
      exact ih s fun i mem => h i (by simp [mem])
  have parts : ∀ a b, List.range' 0 (a + b) = List.range' 0 a ++ List.range' a b := fun a b => by
    simpa using (List.range'_append_1 (s := 0) (m := a) (n := b)).symm
  by_cases le : usual ≤ n
  · rw [low _ s fun i h => by have := List.mem_range'_1.mp h; omega,← List.foldlM_append,← parts,Nat.add_sub_cancel' le]
  · have le : n ≤ usual := by omega
    rw [← Nat.add_sub_cancel' le,parts,List.foldlM_append,low _ s fun i h => by have := List.mem_range'_1.mp h; omega,
      Nat.sub_eq_zero_of_le (Nat.le_add_right ..),funext fun s => high _ s fun i h => (List.mem_range'_1.mp h).1]
    simp

/-- A `for` over an array's items, whose state is laid out from a fold's
    over their places, then the rest. -/
theorem forIn_places_follow {α ρ β : Type} [Inhabited α] (f : σ → ρ) (xs : Array α) (s : σ)
    {body : α → ρ → m (ForInStep ρ)} (step : Nat → σ → m σ) {K : ρ → m β} {r : ρ} (start : r = f s)
    (each : ∀ k s, k < xs.size → body xs[k]! (f s) = (fun s => ForInStep.yield (f s)) <$> step k s) :
    (forIn xs r body >>= K) = steps step xs.size s >>= fun s => K (f s) := by
  suffices h : forIn xs (f s) body = forIn [0:xs.size] (f s) fun k => body xs[k]! by
    rw [start,h,forIn_follow (fun _ => f) xs.size s (fun k => body xs[k]!) step each]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]
  rw [Std.Legacy.Range.forIn_eq_forIn_range',← Array.forIn_toList]
  simp only [Std.Legacy.Range.size,Nat.sub_zero,Nat.add_sub_cancel,Nat.div_one]
  suffices ∀ (l : List α) (k : Nat) (r : ρ), xs.toList.drop k = l →
      forIn l r body = forIn (List.range' k l.length) r fun k => body xs[k]! by simpa using this xs.toList 0 (f s) rfl
  intro l
  induction l with
  | nil => intro k r _; rfl
  | cons a l ih =>
    intro k r h
    have here : xs[k]! = a := by
      have := congrArg List.head? h
      simp only [List.head?_drop,List.head?_cons,Array.getElem?_toList] at this
      simp [getElem!_def,this]
    have next : xs.toList.drop (k+1) = l := by rw [← List.drop_drop,h]; rfl
    simp only [List.length_cons,List.range'_succ,List.forIn_cons,here]
    refine bind_congr fun r => ?_
    cases r with
    | done => rfl
    | yield r => exact ih (k+1) r next

/-- Items that are values from their places are an array of values. -/
theorem mapM_range {α : Type} (n : Nat) (f : Nat → m α) (g : Nat → α) (each : ∀ i, i < n → f i = pure (g i)) :
    (Array.range n).mapM f = pure ((Array.range n).map g) := by
  rw [Array.mapM_eq_mapM_toList,Array.toList_range]
  have : ∀ l : List Nat, (∀ i ∈ l, i < n) → l.mapM f = pure (l.map g) := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons i l ih =>
      intro h
      rw [List.mapM_cons,each i (h i (by simp)),pure_bind,ih fun i mem => h i (by simp [mem]),pure_bind]
      rfl
  rw [this _ fun i mem => by simpa using mem,map_pure]
  exact congrArg pure (Array.ext' (by simp))

/-- Items that may refuse, at a state: they leave it as it was. -/
theorem mapM_lift {α β C : Type} (f : α → Except String β) (xs : Array α) (c : C) :
    (xs.mapM fun a => (liftM (f a) : StateT C (Except String) β)).run c = xs.mapM f >>= fun ys => pure (ys,c) := by
  rw [Array.mapM_eq_mapM_toList,Array.mapM_eq_mapM_toList]
  have each : ∀ l : List α, (l.mapM fun a => (liftM (f a) : StateT C (Except String) β)).run c =
      l.mapM f >>= fun ys => pure (ys,c) := by
    intro l
    induction l with
    | nil => rfl
    | cons a l ih =>
      rw [List.mapM_cons,List.mapM_cons]
      cases h : f a with
      | error => rfl
      | ok b =>
        change ((l.mapM fun a => (liftM (f a) : StateT C (Except String) β)) >>= fun bs => pure (b :: bs)).run c = _
        rw [StateT.run_bind,ih]
        change _ = (l.mapM f >>= fun bs => pure (b :: bs)) >>= _
        simp only [bind_assoc,pure_bind]
        rfl
  simp only [map_eq_pure_bind,StateT.run_bind,each,bind_assoc,pure_bind]
  rfl
end Bounded

variable [DecidableEq I]

/-- The one result of a subgraph or a loop is wire w. -/
def onto (w i : I) : Option Unit := if i = w then some () else none

/-- Run one body per position, each on the wire w the last one left. -/
def Flow.fold {n : Nat} (w : I) (body : Fin n → Flow ty I Unit) (rest : Flow ty I O) : Flow ty I O :=
  Flow.rounds body (fed (onto w)) (fun _ => w) (onto w) rest

theorem Flow.eval_fold {n : Nat} (truth : Val ty → Option Bool) (w : I) (k : K) (step : Nat → ty k → Except String (ty k))
    (body : Fin n → Flow ty I Unit) (rest : Flow ty I O) (x : I → Val ty) (s : ty k) (start : x w = ⟨k,s⟩)
    (each : ∀ i s, Flow.eval truth (body i) (bound x w ⟨k,s⟩) = (fun s _ => ⟨k,s⟩) <$> step i.val s) :
    Flow.eval truth (Flow.fold w body rest) x = steps step n s >>= fun s => Flow.eval truth rest (bound x w ⟨k,s⟩) := by
  unfold Flow.fold
  rw [Flow.eval_rounds truth (fun s (_ : Unit) => (⟨k,s⟩ : Val ty)) step _ _ _ _ _ _ s (funext fun _ => start) fun i s => by
    rw [← each i s]
    congr 1
    funext j
    by_cases h : j = w <;> simp [fed,onto,bound,h]]
  refine bind_congr fun s => congrArg _ (funext fun j => ?_)
  by_cases h : j = w <;> simp [onto,bound,h]

variable [DecidableEq K] (k : K) (w : I)

/-- n steps that change nothing. They fill a conditional's shorter arm, so
    that how many steps run does not depend on the arm. -/
def Flow.idle : Nat → Flow ty I Unit
  | 0 => .ret fun _ => w
  | n+1 => Flow.bind w (.unary "idle" k k pure) #v[w] (idle n)

theorem Flow.idle_eval (truth : Val ty → Option Bool) (s : ty k) (n : Nat) (x : I → Val ty) (hx : x w = ⟨k,s⟩) :
    Flow.eval truth (Flow.idle k w n) x = .ok fun _ => ⟨k,s⟩ := by
  induction n generalizing x with
  | zero => simp only [idle,Flow.eval_ret,Function.comp_def,hx]
  | succ n ih =>
    evaluate [idle,hx]
    exact ih _ (by simp [bound])

theorem Flow.idle_work (n : Nat) : workOf (Flow.idle (ty := ty) k w n) = n ∧ Even (Flow.idle (ty := ty) k w n) := by
  induction n with
  | zero => exact ⟨rfl,trivial⟩
  | succ n ih => exact ⟨by rw [idle,work_bind,ih.1,Nat.add_comm],by rw [idle,even_bind]; exact ih.2⟩

/-- Repeat a body on wire w as often as wire `count` says: `usual` bodies,
    body i under the test `more i` on wire `test`, then `last`, which takes
    the steps left. -/
def Flow.loopUpTo (test count : I) (more : Nat → Step ty 1) (usual : Nat) {a : Nat} (last : Step ty a) (reads : Vector I a)
    (body : Nat → Flow ty I Unit) (rest : Flow ty I O) : Flow ty I O :=
  Flow.fold (n := usual) w (fun i =>
    Flow.bind test (more i.val) #v[count] <|
    Flow.choose w test (body i.val) (Flow.idle k w (workOf (body i.val))) <|
    .ret fun _ => w) <|
  Flow.bind w last reads rest

theorem Flow.eval_loopUpTo (truth : Val ty → Option Bool) (test count : I) (apart : w ≠ test ∧ count ≠ w)
    (more : Nat → Step ty 1) (usual : Nat) {a : Nat} (last : Step ty a) (reads : Vector I a) (step : Nat → ty k → Except String (ty k))
    (body : Nat → Flow ty I Unit) (rest : Flow ty I O) (n : Nat) (bit : Bool → Val ty) (bits : ∀ b, truth (bit b) = some b)
    (s : ty k) (x : I → Val ty) (hs : x w = ⟨k,s⟩)
    (tests : ∀ i, (more i).run (fun _ => x count) = .ok (bit (decide (i < n))))
    (each : ∀ i s b, Flow.eval truth (body i) (bound (bound x w ⟨k,s⟩) test b) = (fun s _ => ⟨k,s⟩) <$> step i s)
    (left : ∀ s, last.run (bound x w ⟨k,s⟩ ∘ reads.get) = Sigma.mk k <$> surplus step usual n s) :
    Flow.eval truth (Flow.loopUpTo k w test count more usual last reads body rest) x =
      steps step n s >>= fun s => Flow.eval truth rest (bound x w ⟨k,s⟩) := by
  unfold Flow.loopUpTo
  rw [Flow.eval_fold truth w k (fun i s => if i < n then step i s else pure s) _ _ x s hs,steps_upTo step usual,bind_assoc]
  · refine bind_congr fun s => ?_
    rw [Flow.eval_bind,left s]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    refine bind_congr fun s => congrArg _ (funext fun i => ?_)
    unfold bound
    split <;> rfl
  · intro i s
    have asked : (bound x w ⟨k,s⟩ ∘ (#v[count]).get) = fun _ => x count := by
      funext j
      rw [Fin.fin_one_eq_zero j]
      exact bound_other x _ apart.2
    rw [Flow.eval_bind,asked,tests]
    simp only [ok_bind]
    rw [Flow.eval_choose _ _ _ _ _ _ _ (decide (i.val < n)) (by rw [bound_self,bits])]
    by_cases more : i.val < n
    · simp only [more,decide_true,↓reduceIte,each,map_eq_pure_bind,bind_assoc,pure_bind,Flow.eval_ret,Function.comp_def,bound_self]
      rfl
    · simp only [more,decide_false,Bool.false_eq_true,↓reduceIte]
      rw [Flow.idle_eval k w truth s _ _ (by rw [bound_other _ _ apart.1,bound_self])]
      simp only [ok_bind,Flow.eval_ret,Function.comp_def,bound_self]
      rfl

theorem Flow.loopUpTo_work (test count : I) (more : Nat → Step ty 1) (usual : Nat) {a : Nat} (last : Step ty a)
    (reads : Vector I a) (body : Nat → Flow ty I Unit) (rest : Flow ty I O) (even : ∀ i, Even (body i)) :
    workOf (Flow.loopUpTo k w test count more usual last reads body rest) =
        1 + ((List.finRange usual).map fun i => workOf (body i.val) + 1).sum + workOf rest ∧
      (Even (Flow.loopUpTo k w test count more usual last reads body rest) ↔ Even rest) := by
  constructor
  · simp only [Flow.loopUpTo,Flow.fold,work_rounds,work_bind,work_choose,work_ret,(Flow.idle_work k w _).1,Nat.max_self,
      Nat.add_zero,Nat.add_comm 1]
    omega
  · simp only [Flow.loopUpTo,Flow.fold,even_rounds,even_bind,even_choose,even_ret,Flow.idle_work,even,implies_true,and_self,
      true_and]

end Verity.Local
