module

public import security.Proofs.Dataflow
public import verity.runtime.Endpoint

/-! Endpoint projection preserves values and the ordered deliveries of accepted graphs. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
universe u
variable {L V I O A B J α β : Type} {Op : Type → Type → Type u}

structure Endpoint.Delivery (L V : Type) where
  src : L
  dst : L
  value : V

namespace Endpoint
/-- Project a global rendezvous schedule down to exactly the communications of one peer. -/
inductive Follows (l : L) : Endpoint L V α → List (Delivery L V) → α → Prop where
  | done (x) : Follows l (.done x) [] x
  | send {d v p t x} : l ≠ d → Follows l p t x → Follows l (.send d v p) (⟨l,d,v⟩ :: t) x
  | recv {s v k t x} : l ≠ s → Follows l (k v) t x → Follows l (.recv s k) (⟨s,l,v⟩ :: t) x
  | skip {s d v p t x} : l ≠ s → l ≠ d → Follows l p t x → Follows l p (⟨s,d,v⟩ :: t) x

theorem Follows.bind {l : L} {p : Endpoint L V α} {s t : List (Delivery L V)} {a : α} {b : β}
    {k : α → Endpoint L V β} (h : Follows l p s a) (g : Follows l (k a) t b) :
    Follows l (p >>= k) (s ++ t) b := by
  induction h with
  | done => exact g
  | send ne _ ih => exact .send ne (ih g)
  | recv ne _ ih => exact .recv ne (ih g)
  | skip ns nd _ ih => exact .skip ns nd (ih g)

theorem Follows.map {l : L} {p : Endpoint L V α} {s : List (Delivery L V)} {a : α}
    {k : α → Endpoint L V β} {b : β} (h : Follows l p s a) (g : k a = .done b) :
    Follows l (p >>= k) s b := by
  simpa using h.bind (k := k) (t := []) (b := b) (by rw [g]; exact .done _)

end Endpoint
namespace Dataflow
section
variable {m : Type → Type} [Monad m] [LawfulMonad m]
  (eval : ∀ {X Y}, Op X Y → (X → V) → m (Y → V)) (test : V → Bool)

theorem run_comp (g : Dataflow Op J O) (f : Dataflow Op I J) (x : I → V) :
    (f ≫ g).run eval test x = (f.run eval test x >>= g.run eval test) :=
  foldM_comp _ _ _ _ _

omit [LawfulMonad m] in
theorem run_rewire (f : Dataflow Op I O) (a : I → J) (x : J → V) :
    (f.rewire a).run eval test x = f.run eval test (x ∘ a) :=
  foldM_rewire _ _ _ _ _

theorem run_keep (f : Dataflow Op I O) (x : I → V) :
    f.withInput.run eval test x = (f.run eval test x >>= fun y => pure (Sum.elim x y)) :=
  foldM_withInput _ _ _ _

omit [LawfulMonad m] in
theorem run_ret (r : O → I) (x : I → V) : (ret r).run eval test x = pure (x ∘ r) := rfl

theorem run_let (op : Op A B) (a : A → I) (t : Dataflow Op (I ⊕ B) O) (x : I → V) :
    (letOp op a t).run eval test x =
      (eval op (x ∘ a) >>= fun y => t.run eval test (Sum.elim x y)) := by
  simp only [run, foldM, bind_assoc, pure_bind, Thunk.get, Thunk.pure]

omit [LawfulMonad m] in
theorem run_cond {k : Nat} (b : I) (y n : Dataflow Op I (Fin k)) (t : Dataflow Op (I ⊕ Fin k) O)
    (x : I → V) : (cond b y n t).run eval test x =
      ((if test (x b) then y else n).run eval test x >>= fun z => t.run eval test (Sum.elim x z)) := by
  cases h : test (x b) <;> simp only [run, foldM, h] <;> rfl

theorem run_unroll (f : Dataflow Op I O) (x : I → V) :
    f.unrollLoops.run eval test x = f.run eval test x :=
  foldM_unrollLoops _ _ _ _

end
open Endpoint
namespace Projection
variable (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
def value (g : Dataflow (Placed L Op) I O) (x : I → V) : O → V :=
  (g.expand Placed.body).run (m := Id) eval test x

private theorem copied (f : Dataflow Op I O) (x : I → V) :
    (f.expand (Other := LocalOp L Op) fun op => atom (.op op)).run (Endpoint.handle eval) test x =
      .done (f.run (m := Id) eval test x) := by
  have aux {X Y : Type} (g : Dataflow Op X Y) (a : X → V) (hg : g.Flat) :
      (g.expand (Other := LocalOp L Op) fun op => atom (.op op)).run (Endpoint.handle eval) test a =
        .done (g.run (m := Id) eval test a) := by
    induction g with
    | ret => rfl
    | letOp op args rest ih =>
      simp only [expand, run_comp, run_keep, run_rewire, atom, run_let, run_ret, handle]
      exact ih _ hg
    | cond b y n t iy ineg it =>
      obtain ⟨uy,un,ut⟩ := hg
      rw [expand,run_cond,run_cond]
      split
      · rw [iy _ uy]; exact it _ ut
      · rw [ineg _ un]; exact it _ ut
    | loop => exact False.elim hg
  let lift : ∀ {X Y}, Op X Y → (X → V) → Endpoint L V (Y → V) :=
    fun op a => .done (eval op a)
  have hom {X Y : Type} (g : Dataflow Op X Y) (a : X → V) :
      (g.expand (Other := LocalOp L Op) fun op => atom (.op op)).run (Endpoint.handle eval) test a =
        g.run lift test a := by
    unfold run
    rw [foldM_expand (source := fun op xs => pure (.pure (eval op xs))) (step := by intros; rfl)]
    rfl
  rw [hom, ←run_unroll lift, ←hom, aux _ _ (flat_unrollLoops f), run_unroll]

theorem value_eq (g : Dataflow (Placed L Op) I O) (x : I → V) :
    value eval test g x =
      g.run (m := Id) (fun f a => f.body.run (m := Id) eval test a) test x := by
  unfold value run
  rw [foldM_expand (source := fun f xs => pure (.pure (f.body.run (m := Id) eval test xs)))
    (step := by intros; rfl)]
  rfl

private theorem collected {n : Nat} {keep : Fin n → Prop}
    (f : (i : Fin n) → Dataflow (LocalOp L Op) I {_u : Unit // keep i})
    (x : I → V) (l : L) (t : Fin n → List (Delivery L V)) (v : Fin n → V)
    (h : ∀ i, Follows l ((f i).run (handle eval) test x) (t i) (fun _ => v i)) :
    Follows l ((gather n keep f).run (handle eval) test x)
      ((List.finRange n).flatMap t) (fun i => v i.val) := by
  induction n with
  | zero =>
    rw [gather, run_ret]
    have e : (x ∘ (fun i : {i : Fin 0 // keep i} => Fin.elim0 i.val)) =
        fun i => v i.val := funext fun i => Fin.elim0 i.val
    rw [e]
    exact .done _
  | succ n ih =>
    have tail := ih (keep := fun i => keep i.succ) (fun i => f i.succ)
      (fun i => t i.succ) (fun i => v i.succ) (fun i => h i.succ)
    simp only [gather, both, run_comp, run_keep, run_rewire, run_ret, bind_assoc, pure_bind,
      Sum.elim_comp_inl, List.finRange_succ, List.flatMap_cons, List.flatMap_map]
    apply (h 0).bind
    apply tail.map
    congr 1
    funext ⟨i, hi⟩
    cases i using Fin.cases <;> rfl

variable [DecidableEq L]

def packet (s d : L) (v : V) : List (Delivery L V) :=
  if s = d then [] else [⟨s,d,v⟩]

def deliveries [num : Numbering I] (src dst : I → L) (x : I → V) :=
  (List.finRange num.size).flatMap fun j =>
    let i := num.name j
    packet (src i) (dst i) (x i)

private theorem transfer_ok [num : Numbering I] (src dst : I → L) (x : I → V) (l : L) :
    Follows l ((transfer src dst l).run (handle eval) test (localValues src x l))
      (deliveries src dst x) (localValues dst x l) := by
  unfold transfer deliveries
  dsimp only
  rw [run_comp]
  refine Follows.map (collected eval test _ _ _ _ (x ∘ num.name) ?_) ?_
  rotate_left
  · rw [run_ret]
    congr 1
    funext i
    simp [num.name_index, localValues]
  intro j
  dsimp only [Function.comp_apply]
  generalize num.name j = i
  by_cases hs : src i = l <;> by_cases hd : dst i = l
  · rw [dite_eq_left hs,dite_eq_left hd,packet,ite_eq_left (hs.trans hd.symm)]
    exact .done _
  · rw [dite_eq_left hs,dite_eq_right hd,packet,ite_eq_right (fun e => hd (e.symm.trans hs)),hs]
    apply Follows.send (Ne.symm hd)
    have empty {D : Type} (a b : {_u : Unit // dst i = l} → D) : a = b :=
      funext fun j => False.elim (hd j.property)
    apply (show ∀ a b : {_u : Unit // dst i = l} → V, Follows l (.done a) [] b from
      fun a b => by rw [empty a b]; exact .done _)
  · rw [dite_eq_right hs,dite_eq_left hd,packet,ite_eq_right (fun e => hs (e.trans hd)),hd]
    apply Follows.recv (Ne.symm hs)
    exact .done _
  · rw [dite_eq_right hs,dite_eq_right hd,run_ret,packet]
    have e : (localValues src x l ∘ (fun j : {_u : Unit // dst i = l} => False.elim (hd j.property))) =
        fun _ => x i := funext fun j => False.elim (hd j.property)
    rw [e]
    split
    · exact .done _
    · exact .skip (Ne.symm hs) (Ne.symm hd) (.done _)

private theorem step_ok (src : I → L) (f : Placed L Op A B) (args : A → I) (l : L) (x : I → V) :
    Follows l ((stepHere src f args l).run (handle eval) test (localValues src x l))
      (@deliveries L V A _ f.ports (src ∘ args) (fun _ => f.location) (x ∘ args))
      (localValues (fun _ => f.location) (f.body.run (m := Id) eval test (x ∘ args)) l) := by
  letI := f.ports
  have tr := transfer_ok eval test (src ∘ args) (fun _ => f.location) (x ∘ args) l
  unfold stepHere
  dsimp only
  split
  · rw [run_comp,run_rewire]
    apply tr.map
    rw [run_comp,run_rewire,copied]; rfl
  · rename_i h
    rw [run_comp,run_rewire]
    apply tr.map
    rw [run_ret]
    congr 1
    exact funext fun j => False.elim (h j.property)

omit [DecidableEq L] in
private theorem bind_ok {src : I → L} {dst : B → L} {l : L}
    (f : Dataflow (LocalOp L Op) (Here src l) (Here dst l))
    (rest : Dataflow (LocalOp L Op) (Here (Sum.elim src dst) l) O)
    {x : I → V} {y : B → V} {z : O → V} {s t : List (Delivery L V)}
    (h : Follows l (f.run (handle eval) test (localValues src x l)) s (localValues dst y l))
    (g : Follows l (rest.run (handle eval) test
      (localValues (Sum.elim src dst) (Sum.elim x y) l)) t z) :
    Follows l ((bindAt f rest).run (handle eval) test (localValues src x l)) (s ++ t) z := by
  simp only [bindAt,run_comp,run_keep,run_rewire,bind_assoc,pure_bind]
  apply h.bind
  generalize he : Sum.elim (localValues src x l) (localValues dst y l) ∘ _ = w
  have eq : w = localValues (Sum.elim src dst) (Sum.elim x y) l := by
    rw [← he]
    funext ⟨i, hi⟩
    cases i <;> rfl
  rw [eq]; exact g

omit [DecidableEq L] in
private theorem at_end {a : α} {p : Endpoint L V α} {l : L}
    (h : Follows l p [] a) : p = .done a := by cases h; rfl

private theorem branch_ok {k : Nat} (src : I → L) (b : I) {ys ns : Fin k → L}
    (yes : Network Op src ys) (no : Network Op src ns)
    (ok : (∀ i, ys i = src b) ∧ (∀ i, ns i = src b)) (l : L)
    {x : I → V} {y n : Fin k → V}
    (hy : Follows l ((yes l).run (handle eval) test (localValues src x l)) [] (localValues ys y l))
    (hn : Follows l ((no l).run (handle eval) test (localValues src x l)) [] (localValues ns n l)) :
    Follows l ((branchHere src b yes no ok l).run (handle eval) test (localValues src x l)) []
      (localValues (fun _ => src b) (if test (x b) then y else n) l) := by
  unfold branchHere
  split
  · rw [run_cond]
    by_cases h : test (x b) = true
    · simp only [localValues,h,↓reduceIte,run_comp]
      rw [at_end hy]; exact .done _
    · simp only [localValues,h,Bool.false_eq_true,↓reduceIte,run_comp]
      rw [at_end hn]; exact .done _
  · rename_i h
    rw [run_ret]
    apply (show ∀ a z : Here (fun _ : Fin k => src b) l → V, Follows l (.done a) [] z from
      fun a z => by rw [show a = z from funext fun j => False.elim (h j.property)]; exact .done _)

/-- Declared input deliveries in source order, followed by final delivery.
    Apply after loop expansion. Both arms of an accepted branch are local. -/
def plan {I O : Type} (g : Dataflow (Placed L Op) I O) (src : I → L) (x : I → V)
    (out : Option (O → L)) [Numbering O] : List (Delivery L V) :=
  match g with
  | .ret r => match out with
    | none => []
    | some dst => deliveries (src ∘ r) dst (x ∘ r)
  | .letOp f args rest =>
    letI := f.ports
    deliveries (src ∘ args) (fun _ => f.location) (x ∘ args) ++
      plan rest (Sum.elim src (fun _ => f.location))
        (Sum.elim x (f.body.run (m := Id) eval test (x ∘ args))) out
  | .cond b y n rest =>
    plan rest (Sum.elim src (fun _ => src b))
      (Sum.elim x (value eval test (if test (x b) then y else n) x)) out
  | .loop .. => []

private theorem build_ok [num : Numbering O] (g : Dataflow (Placed L Op) I O) (src : I → L) (x : I → V)
    (inside : Option L) (dst : O → L) (net : Network Op src dst)
    (h : build g src inside = some ⟨dst, net⟩) :
    (∀ l, Follows l ((net l).run (handle eval) test (localValues src x l))
      (plan eval test g src x none) (localValues dst (value eval test g x) l)) ∧
    (inside.isSome → plan eval test g src x none = []) ∧
    ∀ out, plan eval test g src x (some out) =
      plan eval test g src x none ++ deliveries dst out (value eval test g x) := by
  induction g generalizing inside num with
  | ret r =>
    rw [build] at h
    cases h
    exact ⟨fun _ => .done _,fun _ => rfl,fun _ => rfl⟩
  | letOp f args rest ih =>
    rw [build] at h
    split at h
    · rename_i localOnly
      obtain ⟨⟨last, net'⟩, built, he⟩ := Option.bind_eq_some_iff.mp h
      cases he
      letI := f.ports
      obtain ⟨run, quiet, ends⟩ := ih _ (Sum.elim x (f.body.run (m := Id) eval test (x ∘ args))) _ _ _ built
      have he : value eval test (letOp f args rest) x =
          value eval test rest (Sum.elim x (f.body.run (m := Id) eval test (x ∘ args))) := by
        rw [value_eq,run_let,value_eq]; rfl
      rw [he]
      simp only [plan]
      refine ⟨fun l => bind_ok eval test _ _ (step_ok eval test src f args l x) (run l),?_,?_⟩
      · intro active
        rw [quiet active,List.append_nil]
        obtain ⟨q,hq⟩ := Option.isSome_iff_exists.mp active
        have e := (Option.all_eq_true ..).mp localOnly q hq
        simp only [Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,
          forall_const] at e
        simp [deliveries,packet,e.1,e.2]
      · intro out
        rw [ends, List.append_assoc]
    · contradiction
  | cond b y n t iy ine it =>
    rw [build] at h
    split at h
    · contradiction
    obtain ⟨⟨ys,yes⟩,byes,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨ns,no⟩,bno,h⟩ := Option.bind_eq_some_iff.mp h
    dsimp only at h
    split at h
    · rename_i ok
      obtain ⟨⟨last,net'⟩,built,he⟩ := Option.bind_eq_some_iff.mp h
      cases he
      let z := value eval test (if test (x b) then y else n) x
      have he : value eval test (cond b y n t) x = value eval test t (Sum.elim x z) := by
        unfold z
        rw [value_eq,run_cond,value_eq,value_eq]; rfl
      rw [he]
      simp only [plan]
      obtain ⟨run,quiet,ends⟩ := it _ (Sum.elim x z) _ _ _ built
      refine ⟨fun l => ?_,quiet,ends⟩
      obtain ⟨hy,qy,_⟩ := iy _ x _ _ _ byes
      obtain ⟨hn,qn,_⟩ := ine _ x _ _ _ bno
      rw [qy rfl] at hy
      rw [qn rfl] at hn
      have r := branch_ok eval test src b yes no ok l (hy l) (hn l)
      rw [← apply_ite (fun g => value eval test g x)] at r
      exact bind_ok eval test _ _ r (run l)
    · contradiction
  | loop => simp [build] at h

end Projection
open Projection

/-- For every accepted graph, each endpoint follows exactly its part of the
    declared deliveries and returns the corresponding outputs of the erased graph. -/
theorem project_correct [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Dataflow (Placed L Op) I O} {net : Network Op src out}
    (h : project? src out g = some net) (x : I → V) (l : L) :
    Follows l ((net l).run (handle eval) test (localValues src x l))
      (plan eval test g.unrollLoops src x (some out))
      (localValues out ((g.expand Placed.body).run (m := Id) eval test x) l) := by
  unfold project? at h
  obtain ⟨⟨last, programs⟩, built, he⟩ := Option.bind_eq_some_iff.mp h
  cases he
  obtain ⟨run,_,ends⟩ := build_ok eval test _ _ x _ _ _ built
  have eq : value eval test g x = value eval test g.unrollLoops x := by
    rw [value_eq,value_eq,run_unroll]
  rw [ends, run_comp, ← eq]
  rw [← eq] at run
  exact (run l).bind (transfer_ok eval test _ _ _ l)

end Dataflow
end Verity
