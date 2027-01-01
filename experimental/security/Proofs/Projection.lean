module

public import security.Proofs.Foundations
public import verity.runtime.Endpoint

/-! Endpoint projection preserves values and the ordered deliveries of accepted graphs. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
universe u
variable {L V I O A B J α β : Type} {Op : Type → Type → Type u}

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
open Endpoint
namespace Projection
variable (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)

private theorem copied_scan {S X Y : Type} {n : Nat}
    (f : (S ⊕ X → V) → Endpoint L V (S ⊕ Y → V))
    (g : (S ⊕ X → V) → S ⊕ Y → V) (h : ∀ x, f x = .done (g x))
    (x : Batch S n X → V) :
    iterateM (n := n) (fun _ => f) x =
      .done (iterateM (m := Id) (n := n) (fun _ => g) x) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have done_bind {A B : Type} (a : A) (k : A → Endpoint L V B) :
        (Endpoint.done a >>= k) = k a := rfl
    simp only [iterateM,h,done_bind,ih]
    rfl

private theorem copied {Tag : Type} (p : Program Op Tag I O) (x : I → V) :
    (p.expand (Other := LocalOp L Op) fun op => .prim (.op op)).run (handle eval) test x =
      .done (p.run (m := Id) eval test x) := by
  induction p with
  | prim | ret => rfl
  | «let» p a t hp ht =>
    rw [Program.expand,Program.run_let,hp]
    exact ht _
  | branch b y n hy hn =>
    rw [Program.expand, Program.run_branch, Program.run_branch]
    split
    · exact hy _
    · exact hn _
  | scan n p ih =>
    rw [Program.expand, Program.run_iterate, Program.run_iterate]
    exact copied_scan _ _ ih x
  | annotate l p ih => exact ih _

theorem run_expose (g : Program Op L I O) (d : g.Orders) :
    (expose g d).1.run (m := Id) eval test = g.run (m := Id) eval test := by
  induction g with
  | prim | ret | annotate => rfl
  | «let» p a t hp ht =>
    funext x
    simp only [expose,Program.run_let,hp,ht]
  | branch b y n hy hn =>
    funext x
    simp only [expose,Program.run_branch,hy,hn]
  | scan n p ih =>
    funext x
    simp only [expose, Program.run_scanIndexed, Program.run_iterate]
    rw [ih d]

private theorem collected {n : Nat} {keep : Fin n → Prop}
    (f : (i : Fin n) → Program (LocalOp L Op) Empty I {_u : Unit // keep i})
    (x : I → V) (l : L) (t : Fin n → List (Delivery L V)) (v : Fin n → V)
    (h : ∀ i, Follows l ((f i).run (handle eval) test x) (t i) (fun _ => v i)) :
    Follows l ((gather n keep f).run (handle eval) test x)
      ((List.finRange n).flatMap t) (fun i => v i.val) := by
  induction n with
  | zero =>
    rw [gather, Program.run_ret]
    have e : (x ∘ (fun i : {i : Fin 0 // keep i} => Fin.elim0 i.val)) =
        fun i => v i.val := funext fun i => Fin.elim0 i.val
    rw [e]
    exact .done _
  | succ n ih =>
    have tail := ih (keep := fun i => keep i.succ) (fun i => f i.succ)
      (fun i => t i.succ) (fun i => v i.succ) (fun i => h i.succ)
    simp only [gather, both, Program.run_seq, Program.run_let, Program.run_ret, bind_assoc, pure_bind, Function.comp_id,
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

theorem deliveries_self [Numbering I] (s : I → L) (x : I → V) :
    deliveries s s x = [] := by simp [deliveries, packet]

/-- Bundles arrive in order, even when only some wires cross the boundary. -/
theorem deliveries_bundles {X Y : Type} [a : Numbering X] [b : Numbering Y]
    (s : X → L) (t : Y → L) (u : X → L) (v : Y → L) (x : X → V) (y : Y → V) :
    deliveries (Sum.elim s t) (Sum.elim u v) (Sum.elim x y) =
      deliveries s u x ++ deliveries t v y := by
  have split : List.finRange (a.size + b.size) =
      (List.finRange a.size).map (Fin.castAdd b.size) ++ (List.finRange b.size).map (Fin.natAdd a.size) := by
    apply List.ext_getElem
    · simp
    intro i h hi
    simp [List.getElem_append]
    omega
  have left (i : Fin a.size) :
      (instNumberingSum (A := X) (B := Y)).name (i.castAdd b.size) = .inl (a.name i) :=
    Fin.addCases_left i
  have right (i : Fin b.size) :
      (instNumberingSum (A := X) (B := Y)).name (i.natAdd a.size) = .inr (b.name i) :=
    Fin.addCases_right i
  unfold deliveries
  change (List.finRange (a.size + b.size)).flatMap _ = _
  rw [split,List.flatMap_append,List.flatMap_map,List.flatMap_map]
  simp [left,right]

theorem deliveries_sum {X Y : Type} [a : Numbering X] [b : Numbering Y]
    (s : X → L) (t : Y → L) (d : L) (x : X → V) (y : Y → V) :
    deliveries (Sum.elim s t) (fun _ => d) (Sum.elim x y) =
      deliveries s (fun _ => d) x ++ deliveries t (fun _ => d) y := by
  simpa only [Sum.elim_lam_const_lam_const] using
    deliveries_bundles s t (fun _ => d) (fun _ => d) x y

private theorem transfer_ok [num : Numbering I] (src dst : I → L) (x : I → V) (l : L) :
    Follows l ((transfer src dst l).run (handle eval) test (localValues src x l))
      (deliveries src dst x) (localValues dst x l) := by
  unfold transfer deliveries
  dsimp only
  rw [Program.run_seq]
  refine Follows.map (collected eval test _ _ _ _ (x ∘ num.name) ?_) ?_
  rotate_left
  · rw [Program.run_ret]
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
  · rw [dite_eq_right hs,dite_eq_right hd,Program.run_ret,packet]
    have e : (localValues src x l ∘ (fun j : {_u : Unit // dst i = l} => False.elim (hd j.property))) =
        fun _ => x i := funext fun j => False.elim (hd j.property)
    rw [e]
    split
    · exact .done _
    · exact .skip (Ne.symm hs) (Ne.symm hd) (.done _)

private theorem step_ok [Numbering I] (src : I → L) (q : L) (p : Program Op L I O)
    (l : L) (x : I → V) :
    Follows l ((stepHere src q p l).run (handle eval) test (localValues src x l))
      (deliveries src (fun _ => q) x)
      (localValues (fun _ => q) (p.run (m := Id) eval test x) l) := by
  have tr := transfer_ok eval test src (fun _ => q) x l
  unfold stepHere
  dsimp only
  split
  · rw [Program.run_seq]
    apply tr.map
    rw [Program.run_seq,Program.run_rewire,Program.run_filterMapAnnotations,copied]
    rfl
  · rename_i h
    rw [Program.run_seq]
    apply tr.map
    rw [Program.run_ret]
    congr 1
    exact funext fun j => False.elim (h j.property)

omit [DecidableEq L] in
private theorem bind_ok {src : I → L} {dst : B → L} {l : L}
    (f : Program (LocalOp L Op) Empty (Here src l) (Here dst l))
    (rest : Program (LocalOp L Op) Empty (Here (Sum.elim src dst) l) O)
    {x : I → V} {y : B → V} {z : O → V} {s t : List (Delivery L V)}
    (h : Follows l (f.run (handle eval) test (localValues src x l)) s (localValues dst y l))
    (g : Follows l (rest.run (handle eval) test
      (localValues (Sum.elim src dst) (Sum.elim x y) l)) t z) :
    Follows l ((bindAt f rest).run (handle eval) test (localValues src x l)) (s ++ t) z := by
  simp only [bindAt, Program.run_let, Program.run_rewire, Function.comp_id]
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

private theorem branch_ok (src : I → L) (b : I) {ys ns : O → L}
    (yes : Network Op src ys) (no : Network Op src ns)
    (ok : (∀ i, ys i = src b) ∧ (∀ i, ns i = src b)) (l : L)
    {x : I → V} {y n : O → V}
    (hy : Follows l ((yes l).run (handle eval) test (localValues src x l)) [] (localValues ys y l))
    (hn : Follows l ((no l).run (handle eval) test (localValues src x l)) [] (localValues ns n l)) :
    Follows l ((branchHere src b yes no ok l).run (handle eval) test (localValues src x l)) []
      (localValues (fun _ => src b) (if test (x b) then y else n) l) := by
  unfold branchHere
  split
  · rw [Program.run_branch]
    by_cases h : test (x b) = true
    · simp only [localValues,h,↓reduceIte,Program.run_seq]
      rw [at_end hy]; exact .done _
    · simp only [localValues,h,Bool.false_eq_true,↓reduceIte,Program.run_seq]
      rw [at_end hn]; exact .done _
  · rename_i h
    rw [Program.run_ret]
    apply (show ∀ a z : Here (fun _ : O => src b) l → V, Follows l (.done a) [] z from
      fun a z => by rw [show a = z from funext fun j => False.elim (h j.property)]; exact .done _)

/-- Locations of the results and deliveries at each declared boundary.
    A branch never communicates in an accepted projection. -/
def describe : {I O : Type} → (g : Program Op L I O) → g.Orders → (I → L) →
    (I → V) → Option ((O → L) × List (Delivery L V))
  | _, _, .prim _, _, _, _ | _, _, .scan .., _, _, _ => none
  | _, _, .ret r, _, src, _ => some (src ∘ r, [])
  | _, _, .annotate q _, d, src, x =>
    letI := d.1
    some (fun _ => q, deliveries src (fun _ => q) x)
  | _, _, .branch b _ _, _, src, _ => some (fun _ => src b, [])
  | _, _, .let p args t, d, src, x => do
    let (mid, before) ← describe p d.1 (src ∘ args) (x ∘ args)
    let y := p.run (m := Id) eval test (x ∘ args)
    let (dst, after) ← describe t d.2 (Sum.elim src mid) (Sum.elim x y)
    return (dst, before ++ after)

/-- All declared input deliveries followed by the optional final delivery. -/
def plan (g : Program Op L I O) (src : I → L) (x : I → V)
    (out : Option (O → L)) [Numbering O] (orders : g.Orders := by deriveOrders) :
    List (Delivery L V) :=
  let p := expose g orders
  match describe eval test p.1 p.2 src x with
  | none => []
  | some (dst, t) =>
    match out with
    | none => t
    | some last => t ++ deliveries dst last (g.run (m := Id) eval test x)

private theorem build_ok (g : Program Op L I O) (d : g.Orders) (src : I → L) (x : I → V)
    (inside : Option L) (dst : O → L) (net : Network Op src dst)
    (h : build g d src inside = some ⟨dst, net⟩) :
    ∃ t, describe eval test g d src x = some (dst, t) ∧
      (∀ l, Follows l ((net l).run (handle eval) test (localValues src x l))
        t (localValues dst (g.run (m := Id) eval test x) l)) ∧
      (inside.isSome → t = []) := by
  induction g generalizing inside with
  | prim | scan => rw [build] at h; contradiction
  | ret r =>
    rw [build] at h
    cases h
    exact ⟨[],rfl,fun _ => .done _,fun _ => rfl⟩
  | annotate q p ih =>
    rw [build] at h
    split at h
    · rename_i ok
      cases h
      letI := d.1
      refine ⟨deliveries src (fun _ => q) x,rfl,fun l => step_ok eval test src q p l x,?_⟩
      intro active
      obtain ⟨r,hr⟩ := Option.isSome_iff_exists.mp active
      have e := (Option.all_eq_true ..).mp (Bool.and_eq_true_iff.mp ok).1 r hr
      simp only [Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,
        forall_const] at e
      simp [deliveries,packet,e.1,e.2]
    · contradiction
  | «let» p args t ip it =>
    rw [build] at h
    obtain ⟨⟨mid, first⟩, hp, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨last, rest⟩, ht, h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    obtain ⟨before,dp,rp,qp⟩ := ip _ _ (x ∘ args) _ _ _ hp
    obtain ⟨after,dt,rt,qt⟩ := it _ _
      (Sum.elim x (p.run (m := Id) eval test (x ∘ args))) _ _ _ ht
    refine ⟨before ++ after, ?_, fun l => ?_, fun active => ?_⟩
    · simp only [describe,dp,dt,Bind.bind,Option.bind]
      rfl
    · apply bind_ok eval test _ _ _ (rt l)
      rw [Program.run_rewire]
      exact rp l
    · rw [qp active, qt active]; rfl
  | branch b y n iy ine =>
    rw [build] at h
    split at h
    · contradiction
    obtain ⟨⟨ys,yes⟩,byes,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨ns,no⟩,bno,h⟩ := Option.bind_eq_some_iff.mp h
    dsimp only at h
    split at h
    · rename_i ok
      cases h
      refine ⟨[],rfl, fun l => ?_, fun _ => rfl⟩
      obtain ⟨_,_,hy,qy⟩ := iy _ _ x _ _ _ byes
      obtain ⟨_,_,hn,qn⟩ := ine _ _ x _ _ _ bno
      rw [qy rfl] at hy
      rw [qn rfl] at hn
      rw [Program.run_branch]
      exact branch_ok eval test src b yes no ok l (hy l) (hn l)
    · contradiction

end Projection

section
universe v
variable {G : Type → Type → Type u} {H : Type → Type → Type v}
variable (eval : ∀ {A B}, G A B → (A → V) → B → V)
  (impl : ∀ {A B}, H A B → (A → V) → B → V)
  (test : V → Bool) (r : ∀ {A B}, G A B → Program H Empty A B)

/-- Equality includes continuations on *all* received inputs, even when the
    peer deviates. The implementation law must cover all port assignments. -/
theorem run_local_expand
    (correct : ∀ {A B} (g : G A B) x, (r g).run (m := Id) impl test x = eval g x)
    (p : Program (LocalOp L G) Empty I O) :
    (p.expand (LocalOp.expand r)).run (handle impl) test = p.run (handle eval) test := by
  rw [Program.run_expand]
  have eq : (fun {A B} (op : LocalOp L G A B) =>
      (LocalOp.expand r op).run (handle impl) test) = @handle L V G eval := by
    funext A B op x
    cases op with
    | send | recv => rfl
    | op g =>
      simp only [LocalOp.expand, Projection.copied, correct, handle]
  rw [eq]

namespace Projection

private theorem gather_congr {n : Nat} {keep : Fin n → Prop}
    (p : (i : Fin n) → Program (LocalOp L G) Empty I {_u : Unit // keep i})
    (q : (i : Fin n) → Program (LocalOp L H) Empty I {_u : Unit // keep i})
    (h : ∀ i, (p i).run (handle eval) test = (q i).run (handle impl) test) :
    (gather n keep p).run (handle eval) test = (gather n keep q).run (handle impl) test := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have tail := ih (keep := fun i => keep i.succ) (fun i => p i.succ)
      (fun i => q i.succ) (fun i => h i.succ)
    funext x
    simp only [gather, both, Program.run_seq, Program.run_let, Program.run_ret, h, tail]
    rfl

variable [DecidableEq L] [Numbering I]

private theorem transfer_congr (src dst : I → L) (l : L) :
    (transfer src dst l).run (handle eval) test =
    (transfer src dst l).run (handle impl) test := by
  unfold transfer
  dsimp only
  funext x
  rw [Program.run_seq, Program.run_seq]
  congr 1
  · apply congrFun
    apply gather_congr
    intro i
    split <;> split <;> rfl

/-- Inside a fixed placement the implementation may change basis or internal
    control flow. Equality on every input preserves the endpoint for every peer,
    including its continuations on arbitrary incoming values. -/
theorem run_stepHere_congr (src : I → L) (owner l : L)
    (p : Program G L I O) (q : Program H L I O)
    (same : p.run (m := Id) eval test = q.run (m := Id) impl test) :
    (stepHere src owner p l).run (handle eval) test =
    (stepHere src owner q l).run (handle impl) test := by
  funext x
  unfold stepHere
  dsimp only
  split <;> rw [Program.run_seq, Program.run_seq, transfer_congr eval impl test] <;> congr 1
  funext y
  simp only [Program.run_seq, Program.run_rewire, Program.run_filterMapAnnotations, copied, same]
  rfl

end Projection
end

open Projection

/-- Each endpoint follows the declared deliveries and returns its outputs
    of the original program. -/
theorem project_correct [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Program Op L I O} {orders : g.Orders}
    {net : Network Op src out} (h : project? src out g orders = some net)
    (x : I → V) (l : L) :
    Follows l ((net l).run (handle eval) test (localValues src x l))
      (plan eval test g src x (some out) orders)
      (localValues out (g.run (m := Id) eval test x) l) := by
  unfold project? at h
  obtain ⟨⟨last, programs⟩, built, he⟩ := Option.bind_eq_some_iff.mp h
  cases he
  obtain ⟨t,desc,run,_⟩ := build_ok eval test _ _ _ x _ _ _ built
  rw [run_expose] at run
  simp only [plan,desc,Program.run_seq]
  exact (run l).bind (transfer_ok eval test _ _ _ l)

namespace Projection
variable {src : I → L} {dst : O → L} (yes no : Network Op src dst)
    (guard : ∀ l, Option (Here src l))
    (shared : ∀ l, guard l = none → yes l = no l)

/-- The local branch preserves every effect of the chosen arm. A peer with
    no guard does the same work for either choice. -/
theorem run_branch {m : Type → Type} [Monad m]
    (eval : ∀ {X Y}, LocalOp L Op X Y → (X → V) → m (Y → V)) (test : V → Bool)
    (l : L) (x : Here src l → V) (b : Bool)
    (agree : ∀ i, guard l = some i → test (x i) = b) :
    (branch yes no guard shared l).run eval test x =
      ((if b then yes else no) l).run eval test x := by
  unfold branch
  cases h : guard l with
  | none => cases b <;> simp [shared l h]
  | some i => cases b <;> simp [Program.run_branch, agree i h]

/-- Agreement on the decision gives exactly the selected network,
    including its later sends, receives and refusals. -/
theorem start_branch
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    (x : I → V) (b : Bool) (agree : ∀ l i, guard l = some i → test (x i.val) = b) :
    start (branch yes no guard shared) eval test x =
      start (if b then yes else no) eval test x := by
  funext l
  exact run_branch yes no guard shared (Endpoint.handle eval) test l (localValues src x l) b (agree l)

end Projection
end Dataflow
end Verity
