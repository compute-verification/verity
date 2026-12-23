import security.Proofs.Protocols.Normalize
import security.Proofs.Protocols.SPOT

/-! Invert the actual SPOT verifier on arbitrary prover messages.
    A cut is the part of the transcript still unread at one index. -/
set_option autoImplicit false
namespace Rounds.Normalize
open Verity Dataflow
variable {I : Inputs} {p v : Party} {X Y Z : Type} {n : Nat}

private theorem plugged (g : Interaction I p v X Y) (k : Interaction I p v (X ⊕ Y) Z)
    (x : X → Message) :
    replay (g.plug k) x = (replay g x >>= fun y => replay k (Sum.elim x y)) := by
  unfold replay
  rw [foldM_plug]

private theorem wired (g : Interaction I p v X Y) (f : X → Z) (x : Z → Message) :
    replay (g.rewire f) x = replay g (x ∘ f) := by
  unfold replay
  rw [foldM_rewire]

private theorem computed (f : (Fin n → Message) → Message) (args : Fin n → X)
    (g : Interaction I p v (X ⊕ Unit) Y) (x : X → Message) :
    replay (.apply (.compute f) args g) x =
      replay g (Sum.elim x (fun _ => f (x ∘ args))) := by
  simp only [replay,foldM]
  rfl

private theorem returned (f : Y → X) (x : X → Message) :
    replay (I := I) (p := p) (v := v) (.ret f) x = pure (x ∘ f) := by
  simp only [replay,foldM]

private theorem iteration (g : Fin n → Interaction I p v (Fin 0 ⊕ X) (Fin 0 ⊕ Y))
    (x : Batch (Fin 0) n X → Message) :
    replay (scanIndexed g) x = iterateM (fun i => replay (g i)) x := by
  unfold replay
  rw [foldM_scanIndexed]

private theorem noCarry (x : Fin 0 ⊕ X → Message) :
    Sum.elim Fin.elim0 (fun j => x (.inr j)) = x := by
  funext i
  cases i with
  | inl i => exact Fin.elim0 i
  | inr j => rfl

private theorem cuts {σ : Type}
    (f : Fin n → ((Fin 0 ⊕ X) → Message) → StateT σ Option ((Fin 0 ⊕ Y) → Message))
    (x : Batch (Fin 0) n X → Message) {y : Batch (Fin 0) n Y → Message} {ts rest : σ}
    (run : (iterateM f x).run ts = some (y,rest)) :
    ∃ t : Fin (n+1) → σ, t 0 = ts ∧ t (Fin.last n) = rest ∧ ∀ i : Fin n,
      (f i (Sum.elim Fin.elim0 (fun j => x (.inr (i,j))))).run (t i.castSucc) =
        some (Sum.elim Fin.elim0 (fun j => y (.inr (i,j))), t i.succ) := by
  induction n generalizing ts with
  | zero =>
    simp [iterateM] at run
    exact ⟨fun _ => ts,rfl,run.2, fun i => Fin.elim0 i⟩
  | succ n ih =>
    simp only [iterateM,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at run
    obtain ⟨⟨a,u⟩,ha,⟨b,w⟩,hb,last⟩ := run
    simp only [StateT.run_pure, Option.pure_def,Option.some.injEq,Prod.mk.injEq] at last
    obtain ⟨rfl,rfl⟩ := last
    obtain ⟨t,h₀,h₁,steps⟩ := ih (fun i => f i.succ) _ hb
    refine ⟨Fin.cases (motive := fun _ => σ) ts t,rfl,?_,?_⟩
    · rw [← Fin.succ_last, Fin.cases_succ,h₁]
    intro i
    cases i using Fin.cases with
    | zero =>
      simp only [Fin.castSucc_zero,Fin.cases_zero,Fin.cases_succ,h₀]
      have e : (fun i => x (.inl i)) = (Fin.elim0 : Fin 0 → Message) :=
        funext fun i => Fin.elim0 i
      rw [e, ← noCarry a] at ha
      exact ha
    | succ i =>
      simp only [Fin.castSucc_succ,Fin.cases_succ]
      exact steps i

private theorem branch {k : Nat} (i : X) (yes no : Interaction I p v X (Fin k))
    (rest : Interaction I p v (X ⊕ Fin k) Y) (x : X → Message) :
    replay (.cond i yes no rest) x =
      ((match x i with
        | [true] => replay yes x
        | [false] => replay no x
        | _ => fun _ => none) >>= fun y => replay rest (Sum.elim x y)) := by
  simp only [replay,foldM]
  generalize x i = bits
  match bits with
  | [] => rfl
  | [true] | [false] => rfl
  | b :: c :: l => cases b <;> rfl

private theorem mapped {k : Nat} (count : (Fin k → Message) → Option Nat)
    (body : Fin n → Interaction I p v (Fin k) (Fin 1)) (x : Fin k → Message)
    {ts rest : Transcript I v} {y : Fin n → Message}
    (run : (replay (Move.map n id count (fun _ => id) body [true]) x).run ts = some (y,rest)) :
    ∃ size, count x = some size ∧ size ≤ n ∧
      ∃ t : Fin (n+1) → Transcript I v, t 0 = ts ∧ t (Fin.last n) = rest ∧
        ∀ i : Fin n, if i.val < size then
          (replay (body i) x).run (t i.castSucc) = some (fun _ => y i,t i.succ)
        else t i.castSucc = t i.succ := by
  simp only [Move.map,Move.scan,plugged,computed,branch,Function.comp_id,
    Sum.elim_inr] at run
  cases h : count x with
  | none => simp only [h,Option.any_none,Bool.false_eq_true,ite_false] at run; contradiction
  | some size =>
    by_cases fits : size ≤ n
    · refine ⟨size,rfl,fits,?_⟩
      simp only [h, Option.any_some,decide_eq_true fits,ite_true,plugged,wired,
        iteration,returned,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff,
        StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at run
      obtain ⟨_,⟨_,⟨⟨out,u⟩,loop,rfl⟩,rfl⟩,rfl,rfl⟩ := run
      obtain ⟨t,start,stop,steps⟩ := cuts _ _ loop
      refine ⟨t,start,stop,?_⟩
      intro i
      specialize steps i
      simp only [computed,branch,Sum.elim_inr] at steps
      simp only [Function.comp_def, Sum.elim_inl, Sum.elim_inr,id_eq,h,Option.getD_some] at steps
      split
      · rename_i hi
        simp only [decide_eq_true hi,wired,returned,StateT.run_bind,Option.bind_eq_bind,
          Option.bind_eq_some_iff,StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at steps
        obtain ⟨⟨z,t'⟩,act,eq,rfl⟩ := steps
        have e : z = fun _ => out (.inr (i,())) := by
          funext j
          have := congrFun eq (.inr ())
          rw [show j = 0 by omega]
          exact this
        rw [e] at act
        simp only [Function.comp_apply,Sum.elim_inr,Fin.addCases_right]
        exact act
      · rename_i hi
        simp only [decide_eq_false hi,wired,computed,returned,pure_bind,StateT.run_pure,
          Option.pure_def,Option.some.injEq,Prod.mk.injEq] at steps
        exact steps.2
    · simp only [h,Option.any_some,decide_eq_false fits,Bool.false_eq_true,ite_false] at run; contradiction

/-- The active arguments consume consecutive parts of this very transcript.
    An unused slot consumes nothing. -/
def Calls (argument : Fin n → Interaction I p v (Fin 1) (Fin 1))
    (ms : List Message) (ts : Transcript I v) : Prop :=
  ms.length ≤ n ∧ ∃ t : Fin (n+1) → Transcript I v, t 0 = ts ∧ t (Fin.last n) = [] ∧
    ∀ i : Fin n, match ms[i.val]? with
    | none => t i.castSucc = t i.succ
    | some m => (replay (argument i) (fun _ => m)).run (t i.castSucc) =
        some (fun _ => [true],t i.succ)

private theorem invoked (select : (Fin 4 → Message) → Option (List Message))
    (argument : Fin n → Interaction I p v (Fin 1) (Fin 1))
    (x : Fin 4 → Message) (ts : Transcript I v)
    (yes : (replay (checkStatements select n argument) x).run ts = some (fun _ => [true],[])) :
    ∃ ms, select x = some ms ∧ Calls argument ms ts := by
  simp only [checkStatements,plugged,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff,
    computed,returned,StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at yes
  obtain ⟨⟨ys,tail⟩,run,ok,rfl⟩ := yes
  have all := congrFun ok ()
  change [decide (0 < n) && (List.ofFn ys).all (· == [true])] = [true] at all
  simp only [List.cons.injEq,and_true,Bool.and_eq_true_iff,List.all_eq_true,
    beq_iff_eq,List.mem_ofFn] at all
  obtain ⟨size,sz,le,t,a,b,steps⟩ := mapped _ _ _ run
  obtain ⟨ms,someMs,rfl⟩ := Option.map_eq_some_iff.mp sz
  refine ⟨ms,someMs,le,t,a,b,?_⟩
  intro i
  specialize steps i
  by_cases hi : i.val < ms.length
  · rw [List.getElem?_eq_getElem hi]
    rw [ite_eq_left hi] at steps
    have valid : ys i = [true] := all.2 _ ⟨i,rfl⟩
    simp only [plugged,computed,returned,pure_bind,wired,Function.comp_id,someMs,Option.bind_some,
      List.getElem?_eq_getElem hi,Option.getD_some,valid] at steps
    exact steps
  · rw [List.getElem?_eq_none (by omega)]
    rw [ite_eq_right hi] at steps
    exact steps

open Classical in
private theorem stages {A : Type} (first second : I v Message × Nat)
    (width : Nat) (witness : I p A) (commit : A → (Fin 2 → Message) → Option Message)
    (d a t r : Message) (ts : Transcript I v)
    {out : Fin 4 → Message} {rest : Transcript I v}
    (run : (replay (spotStages (Op := Move I p v)
      (.challenge first) (.reply width witness commit) (.challenge second)) (fun _ => d)).run
        ((some first,a) :: (none,t) :: (some second,r) :: ts) = some (out,rest)) :
    out = #v[d,a,t,r].get ∧ rest = ts := by
  simp only [spotStages,step,replay,foldM,foldM_rewire,StateT.run_bind,
    Option.bind_eq_bind,Option.bind_eq_some_iff,StateT.run_pure,Option.pure_def,
    Option.some.injEq,Prod.mk.injEq] at run
  have read (tag : Option (I v Message × Nat)) (w : Nat) (m : Message) (tail : Transcript I v)
      (z : Message × Transcript I v)
      (h : (do guard (tag = tag ∧ m.length = w); some (m,tail)) = some z) :
      z = (m,tail) := by
    simp [guard] at h
    split at h
    · exact (Option.some.inj h).symm
    · contradiction
  obtain ⟨x,hx,y,hy,z,hz,h,eq⟩ := run
  have X := read (some first) first.2 a ((none,t) :: (some second,r) :: ts) x hx
  subst x
  have Y := read none width t ((some second,r) :: ts) y hy
  subst y
  have Z := read (some second) second.2 r ts z hz
  subst z
  refine ⟨h.symm.trans ?_,eq.symm⟩
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

/-- From one accepting SPOT replay to the exact calls of its abstract
    argument. No assumption on the computation of the prover reply. -/
theorem spot_calls {A R B : Type} {children : B → Nat} (s : SPOT.SamplingDesign A R children)
    {witness : I p X} {first second : I v Message × Nat} {width : Nat}
    {commit : X → A → List B → Option Message}
    {design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → Nat → Option Message}
    {argument : Fin n → Interaction I p v (Fin 1) (Fin 1)} {pack : Option Nat}
    {d x t y : Message} {a : A} {r : R} {ts : Transcript I v}
    (fixed : design d = some ⟨children,s⟩)
    (one : decode₁ x = some a) (two : decode₂ y = some r)
    (yes : (replay (spot witness first second width commit design decode₁ decode₂
      encode n argument pack) (fun _ => d)).run
        ((some first,x) :: (none,t) :: (some second,y) :: ts) = some (fun _ => [true],[])) :
    ∃ ms qs, s.statements a r (fun b k => encode d t a b k.val) = some ms ∧
      requests pack ms = some qs ∧ Calls argument qs ts := by
  simp only [spot,plugged,wired,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at yes
  obtain ⟨⟨out,rest⟩,init,run⟩ := yes
  obtain ⟨rfl,rfl⟩ := stages first second width witness _ d x t y ts init
  obtain ⟨qs,eq,calls⟩ := invoked _ _ _ _ run
  simp only [Function.comp_apply,Sum.elim_inr,show #v[d,x,t,y].get 0 = d from rfl,
    show #v[d,x,t,y].get 1 = x from rfl,show #v[d,x,t,y].get 2 = t from rfl,
    show #v[d,x,t,y].get 3 = y from rfl, fixed,one,two,Option.bind_some,Option.bind_eq_some_iff] at eq
  obtain ⟨ms,hm,req⟩ := eq
  exact ⟨ms,qs,hm,req,calls⟩
end Rounds.Normalize
