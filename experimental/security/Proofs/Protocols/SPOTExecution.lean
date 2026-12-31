module

public import security.Proofs.Protocols.Normalize
public import security.Proofs.Protocols.SPOT

/-! Invert the actual SPOT verifier on arbitrary prover messages.
    A cut is the part of the transcript still unread at one index. -/

@[expose] public section
set_option autoImplicit false
namespace Rounds.Normalize
open Verity Dataflow Verity.Dataflow.Program
variable {I : Inputs} {p v : Party} {X Y Z : Type} {n : Nat}

private theorem replay_comp (g : Protocol (Send I p v) X Y) (k : Protocol (Send I p v) Y Z)
    (x : X → Message) :
    replay (g ≫ k) x = (replay g x >>= fun y => replay k y) := by
  unfold replay
  exact foldActions_comp _ _ _ k g x

private theorem wired (g : Protocol (Send I p v) X Y) (f : X → Z) (x : Z → Message) :
    replay (g.rewire f) x = replay g (x ∘ f) := by
  unfold replay
  rw [foldActions_rewire]

private theorem returned (f : Y → X) (x : X → Message) :
    replay (I := I) (p := p) (v := v) (.ret f) x = pure (x ∘ f) := by
  simp only [replay,foldActions_ret]

private theorem iteration (g : Fin n → Protocol (Send I p v) (Fin 0 ⊕ X) (Fin 0 ⊕ Y))
    (x : Batch (Fin 0) n X → Message) :
    replay (scanIndexed g) x = iterateM (fun i => replay (g i)) x := by
  unfold replay
  rw [foldActions_scanIndexed]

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

private theorem branch {k : Nat} (i : X) (yes no : Protocol (Send I p v) X (Fin k))
    (rest : Protocol (Send I p v) (X ⊕ Fin k) Y) (x : X → Message) :
    replay (.cond i yes no rest) x =
      ((match x i with
        | [true] => replay yes x
        | [false] => replay no x
        | _ => fun _ => none) >>= fun y => replay rest (Sum.elim x y)) := by
  simp only [replay,foldActions_cond]
  generalize x i = bits
  match bits with
  | [] => rfl
  | [true] | [false] => rfl
  | b :: c :: l => cases b <;> rfl

private theorem prepared {K : Type} (f : WireFn n K) (args : Fin n → X)
    (g : Protocol (Send I p v) (X ⊕ K) Y) (x : X → Message) :
    replay (.letOp (.compute f) args g) x = replay g (Sum.elim x (f (x ∘ args)).get) := by
  simp only [replay,foldActions_compute]
  rfl

private theorem computed {K : Type} (f : WireFn n K) (x : Fin n → Message) :
    replay (I := I) (p := p) (v := v) (.prim (.compute f)) x = pure (f x).get := rfl

/-- The list supplied to map fixes the arguments in order. Invalid
    selection and overflow fail before any argument can consume a reply. -/
private theorem mapped {k : Nat} (prepare : (Fin k → Message) → Option (List Message))
    (body : Fin n → Protocol (Send I p v) (Fin 1) (Fin 1)) (x : Fin k → Message)
    {ts rest : Transcript I v} {y : Fin n → Message}
    (run : (replay (Protocol.mapActive n id prepare body [true]) x).run ts = some (y,rest)) :
    ∃ ms, prepare x = some ms ∧ ms.length ≤ n ∧
      ∃ t : Fin (n+1) → Transcript I v, t 0 = ts ∧ t (Fin.last n) = rest ∧
        ∀ i : Fin n, match ms[i.val]? with
        | none => t i.castSucc = t i.succ
        | some m => (replay (body i) (fun _ => m)).run (t i.castSucc) = some (fun _ => y i,t i.succ) := by
  simp only [Protocol.mapActive,Protocol.enabled,prepared,Thunk.get,Thunk.pure,comp,replay_comp,branch,
    Function.comp_id,Function.comp_apply,Sum.elim_inr,Protocol.inputs,Sum.elim_inl,Protocol.controls] at run
  cases h : prepare x with
  | none => simp only [h,Option.map_none,Option.any_none,Bool.false_eq_true,ite_false] at run; contradiction
  | some ms =>
    by_cases fits : ms.length ≤ n
    · refine ⟨ms,rfl,fits,?_⟩
      simp only [h,Option.map_some,Option.any_some,decide_eq_true fits,ite_true,wired,
        iteration,returned,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff,
        StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at run
      obtain ⟨_,⟨_,⟨⟨out,u⟩,loop,rfl⟩,rfl⟩,rfl,rfl⟩ := run
      obtain ⟨t,start,stop,steps⟩ := cuts _ _ loop
      refine ⟨t,start,stop,?_⟩
      intro i
      specialize steps i
      simp only [branch,Function.comp_def,Sum.elim_inl,Sum.elim_inr,Protocol.controls,
        Option.getD_some,List.getElem?_toArray] at steps
      by_cases hi : i.val < ms.length
      · rw [List.getElem?_eq_getElem hi]
        simp only [decide_eq_true hi,wired,returned,StateT.run_bind,Option.bind_eq_bind,
          Option.bind_eq_some_iff,StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq,
          Function.comp_def,Sum.map_inr,Sum.elim_inr,List.getElem?_eq_getElem hi,Option.getD_some] at steps
        obtain ⟨⟨z,t'⟩,act,eq,rfl⟩ := steps
        have e : z = fun _ => out (.inr (i,())) := by
          funext j
          have := congrFun eq (.inr ())
          rw [show j = 0 by omega]
          exact this
        rw [e] at act
        simp only [Function.comp_apply,Sum.elim_inr,Fin.addCases_right]
        exact act
      · rw [List.getElem?_eq_none (by omega)]
        simp only [decide_eq_false hi,prepared,WireFn.single,Thunk.pure,Thunk.get,returned,pure_bind,StateT.run_pure,
          Option.pure_def,Option.some.injEq,Prod.mk.injEq] at steps
        exact steps.2
    · simp only [h,Option.map_some,Option.any_some,decide_eq_false fits,Bool.false_eq_true,ite_false] at run
      contradiction

/-- The active arguments consume consecutive parts of this very transcript.
    An unused slot consumes nothing. -/
def Calls (argument : Fin n → Protocol (Send I p v) (Fin 1) (Fin 1))
    (ms : List Message) (ts : Transcript I v) : Prop :=
  ms.length ≤ n ∧ ∃ t : Fin (n+1) → Transcript I v, t 0 = ts ∧ t (Fin.last n) = [] ∧
    ∀ i : Fin n, match ms[i.val]? with
    | none => t i.castSucc = t i.succ
    | some m => (replay (argument i) (fun _ => m)).run (t i.castSucc) =
        some (fun _ => [true],t i.succ)

/-- An accepting replay calls the base argument on the selected statements,
    for any number of preceding messages. -/
theorem checkStatements_calls {k : Nat} (select : (Fin k → Message) → Option (List Message))
    (argument : Fin n → Protocol (Send I p v) (Fin 1) (Fin 1))
    (x : Fin k → Message) (ts : Transcript I v)
    (yes : (replay (checkStatements select n argument) x).run ts = some (fun _ => [true],[])) :
    ∃ ms, select x = some ms ∧ Calls argument ms ts := by
  simp only [checkStatements,computed,replay_comp,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff,
    WireFn.single,Thunk.pure,Thunk.get,StateT.run_pure,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at yes
  obtain ⟨⟨ys,tail⟩,run,ok,rfl⟩ := yes
  have all := congrFun ok ()
  change [decide (0 < n) && (List.ofFn ys).all (· == [true])] = [true] at all
  simp only [List.cons.injEq,and_true,Bool.and_eq_true_iff,List.all_eq_true,
    beq_iff_eq,List.mem_ofFn] at all
  obtain ⟨ms,selected,le,t,a,b,steps⟩ := mapped _ _ _ run
  refine ⟨ms,selected,le,t,a,b,?_⟩
  intro i
  have valid : ys i = [true] := all.2 _ ⟨i,rfl⟩
  specialize steps i
  rw [valid] at steps
  exact steps

open Classical in
/-- Any successful replay of one send consumes exactly the next transcript entry.
    Its tag and width have already been checked by replay. -/
theorem replay_step {i k : Nat} (op : Send I p v Nat k) (args : Vector (Fin i) k)
    (rest : Protocol (Send I p v) (Fin (i + 1)) Y) (x : Fin i → Message)
    {tag : Option (I v Message × Nat)} {m : Message} {ts : Transcript I v}
    {out : Y → Message} {left : Transcript I v}
    (run : (replay (.step op args rest) x).run ((tag, m) :: ts) = some (out, left)) :
    (replay rest (fun j => if h : j.val < i then x ⟨j.val,h⟩ else m)).run ts = some (out, left) := by
  simp only [step, replay, foldActions_action, foldActions_rewire, StateT.run_bind,
    Option.bind_eq_bind, Option.bind_eq_some_iff] at run
  obtain ⟨a, read, run⟩ := run
  have : a = (m, ts) := by
    have consumed (t : Option (I v Message × Nat)) (w : Nat)
        (h : (do guard (tag = t ∧ m.length = w); some (m, ts)) = some a) : a = (m, ts) := by
      simp [guard] at h
      split at h
      · exact (Option.some.inj h).symm
      · contradiction
    cases op <;> exact consumed _ _ read
  subst a
  have eq : Sum.elim x (fun _ : Unit => m) ∘ (fun j : Fin (i+1) =>
      if h : j.val < i then Sum.inl ⟨j.val,h⟩ else Sum.inr ()) =
      (fun j => if h : j.val < i then x ⟨j.val,h⟩ else m) := by
    funext j
    simp only [Function.comp_apply]
    split <;> rfl
  rw [eq] at run
  exact run

private theorem stages {A : Type} (first second : I v Message × Nat)
    (width : Nat) (witness : I p A) (commit : A → (Fin 2 → Message) → Option Message)
    (d a t r : Message) (ts : Transcript I v)
    {out : Fin 4 → Message} {rest : Transcript I v}
    (run : (replay (spotStages (Op := Send I p v)
      (.verifier first) (.prover width witness commit) (.verifier second)) (fun _ => d)).run
        ((some first,a) :: (none,t) :: (some second,r) :: ts) = some (out,rest)) :
    out = #v[d,a,t,r].get ∧ rest = ts := by
  unfold spotStages at run
  have done := replay_step _ _ _ _ (replay_step _ _ _ _ (replay_step _ _ _ _ run))
  rw [returned] at done
  obtain ⟨h, eq⟩ := Prod.mk.inj (Option.some.inj done)
  refine ⟨h.symm.trans ?_, eq.symm⟩
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

/-- From one accepting SPOT replay to the exact calls of its abstract
    argument. No assumption on the computation of the prover reply. -/
theorem spot_calls {A R B : Type}
    {witness : I p X} {first second : I v Message × Nat} {width : Nat}
    {commit : X → A → List B → Option Message}
    {design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → Nat → Option Message}
    {argument : Fin n → Protocol (Send I p v) (Fin 1) (Fin 1)} {pack : Option Nat}
    {d x t y : Message} {ts : Transcript I v}
    (yes : (replay (spot witness first second width commit design decode₁ decode₂
      encode n argument pack) (fun _ => d)).run
        ((some first,x) :: (none,t) :: (some second,y) :: ts) = some (fun _ => [true],[])) :
    ∃ qs, spotRequests design decode₁ decode₂ encode pack d x t y = some qs ∧
      Calls argument qs ts := by
  simp only [spot,replay_comp,StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at yes
  obtain ⟨⟨out,rest⟩,init,run⟩ := yes
  obtain ⟨rfl,rfl⟩ := stages first second width witness _ d x t y ts init
  exact checkStatements_calls _ _ _ _ run

end Rounds.Normalize
