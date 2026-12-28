import evidence.Constructions.Flock.Verifier.Variant
import evidence.Constructions.Flock.Verifier.Runs

/-! Repeating a body as often as a wire says. Core fixes a loop's count
    when the graph is built, so the graph repeats the body a fixed number of
    times, each under a test, and one last step takes what is left. The
    fixed number is the one an honest message has, so there nothing is. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

section Bounded
variable {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type}

/-- The steps from `usual` up to n: none when a list is as long as usual. -/
def surplus (step : Nat → σ → m σ) (usual n : Nat) (s : σ) : m σ :=
  (List.range' usual (n - usual)).foldlM (fun s i => step i s) s

/-- n steps are a fixed number of guarded ones, then the surplus. -/
theorem steps_upTo (step : Nat → σ → m σ) (usual n : Nat) (s : σ) :
    steps step n s = steps (fun i s => if i < n then step i s else pure s) usual s >>= surplus step usual n := by
  unfold steps surplus
  have low : ∀ (k : Nat) (s : σ), k ≤ n → (List.range' 0 k).foldlM (fun s i => if i < n then step i s else pure s) s =
      (List.range' 0 k).foldlM (fun s i => step i s) s := by
    intro k
    induction k with
    | zero => intro s _; rfl
    | succ k ih =>
      intro s le
      rw [List.range'_1_concat,List.foldlM_append,List.foldlM_append,ih s (by omega)]
      simp only [List.foldlM_cons,List.foldlM_nil,Nat.zero_add,show k < n by omega,↓reduceIte]
  have high : ∀ (l : List Nat) (s : σ), (∀ i ∈ l, n ≤ i) →
      l.foldlM (fun s i => if i < n then step i s else pure s) s = pure s := by
    intro l
    induction l with
    | nil => intro s _; rfl
    | cons i l ih =>
      intro s h
      rw [List.foldlM_cons,ite_eq_right (by have := h i (by simp); omega),pure_bind]
      exact ih s fun i mem => h i (by simp [mem])
  by_cases le : usual ≤ n
  · rw [low usual s le,← List.foldlM_append]
    congr 1
    have := List.range'_append_1 (s := 0) (m := usual) (n := n - usual)
    rw [Nat.zero_add] at this
    rw [this]
    congr 1
    omega
  · have split : List.range' 0 usual = List.range' 0 n ++ List.range' n (usual - n) := by
      have := List.range'_append_1 (s := 0) (m := n) (n := usual - n)
      rw [Nat.zero_add] at this
      rw [this]
      congr 1
      omega
    rw [split,List.foldlM_append,low n s (Nat.le_refl _),show n - usual = 0 by omega]
    simp only [List.range'_zero,List.foldlM_nil]
    rw [show (fun s => (List.range' n (usual - n)).foldlM (fun s i => if i < n then step i s else pure s) s) = pure from
      funext fun s => high _ s fun i mem => (List.mem_range'_1.mp mem).1]
    simp
end Bounded

/-- The wires of a graph that reads a list. -/
inductive PartWire where
  | from_ | first | second | bit | count | list | got
  deriving DecidableEq

variable (v : Variant)

/-- The result of a subgraph is wire w. -/
def onto {I : Type} [DecidableEq I] (w : I) (i : I) : Option Unit := if i = w then some () else none

/-- w steps that change nothing. They fill a conditional's shorter arm, so
    that how many steps run does not depend on the arm. -/
def idle (k : Kind) : Nat → Flow (Kind.type v) PartWire Unit
  | 0 => .ret fun _ => .list
  | w+1 => Flow.bind .list (.unary "idle" k k pure) #v[.list] (idle k w)

theorem idle_eval (k : Kind) (s : Kind.type v k) (w : Nat) (x : PartWire → Val (Kind.type v)) (hx : x .list = ⟨k,s⟩) :
    Flow.eval (truth v) (idle v k w) x = .ok fun _ => ⟨k,s⟩ := by
  induction w generalizing x with
  | zero => simp only [idle,Flow.eval_ret,Function.comp_def,hx]
  | succ w ih =>
    evaluate [idle,hx]
    exact ih _ (by rfl)

/-- Repeat a body on wire `list` as often as wire `count` says: `usual`
    guarded bodies, then `last`, which takes the steps left. -/
def upToFlow (k : Kind) (usual : Nat) (work : Nat → Nat) {n : Nat} (last : Step (Kind.type v) n) (reads : Vector PartWire n)
    (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit) :
    Flow (Kind.type v) PartWire Unit :=
  Flow.rounds (S := Unit) (n := usual)
    (fun i =>
      Flow.bind .bit (.unary "one more" .index .bit fun n => pure (decide (i.val < n))) #v[.count] <|
      Flow.choose .list .bit (body i.val) (idle v k (work i.val)) <|
      .ret fun _ => .list)
    (fun | .list => .inl () | w => .inr w) (fun _ => .list) (onto .list) <|
  Flow.bind .list last reads rest

/-- y is x but for the list and the test. -/
def Beside (x y : PartWire → Val (Kind.type v)) : Prop := ∀ w, w ≠ .list → w ≠ .bit → y w = x w

theorem upToFlow_eval (k : Kind) (usual : Nat) (work : Nat → Nat) {arity : Nat} (last : Step (Kind.type v) arity)
    (reads : Vector PartWire arity) (step : Nat → Kind.type v k → V (Kind.type v k))
    (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit) (n : Nat) (s : Kind.type v k)
    (x : PartWire → Val (Kind.type v)) (hc : x .count = ⟨.index,n⟩) (hs : x .list = ⟨k,s⟩)
    (each : ∀ i s y, y .list = ⟨k,s⟩ → Beside v x y →
      Flow.eval (truth v) (body i) y = (fun s _ => ⟨k,s⟩) <$> step i s)
    (left : ∀ s y, y .list = ⟨k,s⟩ → Beside v x y → last.run (y ∘ reads.get) = Sigma.mk k <$> surplus step usual n s) :
    Flow.eval (truth v) (upToFlow v k usual work last reads body rest) x =
      steps step n s >>= fun s => Flow.eval (truth v) rest (bound x .list ⟨k,s⟩) := by
  unfold upToFlow
  rw [Flow.eval_rounds (truth v) (fun s (_ : Unit) => (⟨k,s⟩ : Val (Kind.type v)))
    (fun i s => if i < n then step i s else pure s) _ _ _ _ _ _ s (by funext _; exact hs),steps_upTo step usual,bind_assoc]
  · refine bind_congr fun s => ?_
    rw [Flow.eval_bind,left s _ (by simp [onto]) fun w a _ => by simp [onto,a]]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind]
    refine bind_congr fun s => ?_
    congr 1
    funext w
    unfold bound
    split
    · rfl
    · rename_i h; simp [onto,h]
  · intro i s
    simp only [Flow.eval_bind,Step.unary,Function.comp_def,get_one,hc,Sum.elim_inr,Val.as_mk,pure_bind,map_eq_pure_bind]
    rw [Flow.eval_choose _ _ _ _ _ _ _ (decide (i.val < n)) (by simp [bound,truth])]
    by_cases more : i.val < n
    · simp only [more,decide_true,↓reduceIte]
      rw [each i.val s _ (by simp [bound]) fun w a b => by cases w <;> simp_all [bound]]
      simp only [map_eq_pure_bind,bind_assoc,pure_bind]
      rfl
    · simp only [more,decide_false,Bool.false_eq_true,↓reduceIte]
      rw [idle_eval v k s _ _ (by simp [bound])]
      rfl

theorem idle_work (k : Kind) (w : Nat) : workOf (idle v k w) = w ∧ Even (idle v k w) := by
  induction w with
  | zero => exact ⟨rfl,trivial⟩
  | succ w ih => exact ⟨by rw [idle,work_bind,ih.1,Nat.add_comm],by rw [idle,even_bind]; exact ih.2⟩

theorem upToFlow_work (k : Kind) (usual : Nat) (work : Nat → Nat) {arity : Nat} (last : Step (Kind.type v) arity)
    (reads : Vector PartWire arity) (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit)
    (each : ∀ i, workOf (body i) = work i ∧ Even (body i)) :
    workOf (upToFlow v k usual work last reads body rest) =
        1 + ((List.finRange usual).map fun i => work i.val + 1).sum + workOf rest ∧
      (Even (upToFlow v k usual work last reads body rest) ↔ Even rest) := by
  constructor
  · simp only [upToFlow,work_rounds,work_bind,work_choose,work_ret,(idle_work v _ _).1,(each _).1,Nat.max_self,Nat.add_zero,
      Nat.add_comm 1]
    omega
  · simp only [upToFlow,even_rounds,even_bind,even_choose,even_ret,idle_work,(each _).1,(each _).2,implies_true,and_self,
      true_and]

end Verity.Flock.Argument.Verifier
