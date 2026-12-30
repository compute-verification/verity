module

public import security.Proofs.Projection

/-! Every maximal sequence of synchronous rendezvous completes with the prescribed results. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V : Type} {A : L → Type}

/-- Exactly two endpoints advance. Each knows only its own continuation. -/
structure Step (p q : (∀ l, Endpoint L V (A l))) (e : Delivery L V) : Prop where
  ne : e.src ≠ e.dst
  sender : p e.src = .send e.dst e.value (q e.src)
  receiver : ∃ k, p e.dst = .recv e.src k ∧ k e.value = q e.dst
  other : ∀ l, l ≠ e.src → l ≠ e.dst → p l = q l

inductive Completes (y : ∀ l, A l) : Nat → ((∀ l, Endpoint L V (A l))) → Prop where
  | done {p} : (∀ l, p l = .done (y l)) → Completes y 0 p
  | more {p n} : (∃ e q, Step p q e) →
      (∀ e q, Step p q e → Completes y n q) → Completes y (n+1) p

private theorem send_inv {a b : L} {v : V} {α} {p : Endpoint L V α} {z : α}
    {e : Delivery L V} {t} (h : Follows a (.send b v p) (e :: t) z) :
    (e = ⟨a,b,v⟩ ∧ Follows a p t z) ∨
      (a ≠ e.src ∧ a ≠ e.dst ∧ Follows a (.send b v p) t z) := by
  cases h with
  | send _ g => exact .inl ⟨rfl,g⟩
  | skip s d g => exact .inr ⟨s,d,g⟩

private theorem recv_inv {a b : L} {α} {k : V → Endpoint L V α} {z : α}
    {e : Delivery L V} {t} (h : Follows b (.recv a k) (e :: t) z) :
    (e.src = a ∧ e.dst = b ∧ Follows b (k e.value) t z) ∨
      (b ≠ e.src ∧ b ≠ e.dst ∧ Follows b (.recv a k) t z) := by
  cases h with
  | recv _ g => exact .inl ⟨rfl,rfl,g⟩
  | skip s d g => exact .inr ⟨s,d,g⟩

/-- Keep all and only this endpoint's sends and receives, in order. -/
def traffic [DecidableEq L] (l : L) (t : List (Delivery L V)) :=
  t.filter fun e => decide (l = e.src ∨ l = e.dst)

private theorem step?_iff [DecidableEq L] {p q : ∀ l, Endpoint L V (A l)} {e : Delivery L V} :
    step? p e.src = some (e, q) ↔ Step p q e := by
  obtain ⟨a,b,v⟩ := e
  constructor
  · intro r
    simp only [step?] at r
    split at r <;> try contradiction
    split at r <;> try contradiction
    split at r <;> try contradiction
    rename_i hdst h
    obtain ⟨neq,rfl⟩ := h
    cases r
    refine ⟨neq,?_,⟨_,hdst,?_⟩,?_⟩
    · simp; assumption
    · simp [Ne.symm neq]
    · intro l ls ld
      simp only at ls ld
      simp [ls,ld]
  · rintro ⟨ne,send,⟨k,recv,hk⟩,other⟩
    simp only at *
    simp [step?, send, recv, ne]

    funext l
    split
    · subst l; rfl
    split
    · subst l; exact hk
    · exact other l (by assumption) (by assumption)

private theorem advance [DecidableEq L] {p q : (∀ l, Endpoint L V (A l))} {e : Delivery L V} {t} {y : ∀ l, A l}
    (h : ∀ l, Follows l (p l) t (y l)) (s : Step p q e) :
    ∃ u, t.length = u.length + 1 ∧
      (∀ l, traffic l t = traffic l (e :: u)) ∧ ∀ l, Follows l (q l) u (y l) := by
  induction t generalizing p q with
  | nil =>
    have a := h e.src
    rw [s.sender] at a
    cases a
  | cons f t ih =>
    have a := h e.src
    have b := h e.dst
    obtain ⟨k,hk,eq⟩ := s.receiver
    rw [s.sender] at a
    rw [hk] at b
    rcases send_inv a with ⟨rfl,ha⟩ | ⟨as',ad,ha⟩
    · refine ⟨t,rfl,fun _ => rfl,fun l => ?_⟩
      by_cases hs : l = e.src
      · subst l; exact ha
      by_cases hd : l = e.dst
      · subst l
        rcases recv_inv b with ⟨_,_,hb⟩ | ⟨_,ne,_⟩
        · rw [←eq]; exact hb
        · exact False.elim (ne rfl)
      rw [←s.other l hs hd]
      specialize h l
      generalize p l = proc at h ⊢
      cases h with
      | send => contradiction
      | recv => contradiction
      | skip _ _ g => exact g
    rcases recv_inv b with ⟨bs,_,_⟩ | ⟨bs,bd,hb⟩
    · exact False.elim (as' bs.symm)
    let p' : (∀ l, Endpoint L V (A l)) := fun l =>
      if l = f.src ∨ l = f.dst then
        match p l with
        | .send _ _ r => r
        | .recv _ r => r f.value
        | .done v => .done v
      else p l
    let q' : (∀ l, Endpoint L V (A l)) := fun l => if l = f.src ∨ l = f.dst then p' l else q l
    have tail (l) : Follows l (p' l) t (y l) := by
      specialize h l
      unfold p'
      generalize p l = proc at h ⊢
      cases h with
      | send _ g => simpa using g
      | recv _ g => simpa using g
      | skip ns nd g => simpa [ns,nd] using g
    have moved : Step p' q' e := by
      refine ⟨s.ne,?_,⟨k,?_,?_⟩,?_⟩
      · simp [p',q',as',ad,s.sender]
      · simp [p',bs,bd,hk]
      · simp [q',bs,bd,eq]
      intro l i j
      unfold q'
      split
      · rfl
      · unfold p'; split
        · contradiction
        · exact s.other l i j
    obtain ⟨u,len,order,run⟩ := ih tail moved
    refine ⟨f :: u,by simp [len],?_,fun l => ?_⟩
    · intro l
      specialize order l
      unfold traffic at *
      rw [List.filter_cons, order, List.filter_cons, List.filter_cons, List.filter_cons]
      by_cases h₁ : l = e.src
      · simp [h₁,as',ad]
      by_cases h₂ : l = e.dst
      · simp [h₂,bs,bd]
      simp [h₁,h₂]
    have g := run l
    have old := h l
    by_cases ls : l = f.src
    · rw [←s.other l (ls.symm ▸ as'.symm) (ls.symm ▸ bs.symm)]
      simp only [q', p', ls, true_or, ↓reduceIte] at g
      generalize p l = proc at old g ⊢
      cases old with
      | send ne _ => exact .send ne g
      | recv ne _ => contradiction
      | skip ns _ _ => contradiction
    by_cases ld : l = f.dst
    · rw [←s.other l (ld.symm ▸ ad.symm) (ld.symm ▸ bd.symm)]
      simp only [q',p',ld, or_true, ↓reduceIte] at g
      generalize p l = proc at old g ⊢
      cases old with
      | send ne _ => contradiction
      | recv ne _ => exact .recv ne g
      | skip _ nd _ => contradiction
    exact .skip ls ld (by simpa [q',ls,ld] using g)

private theorem start {a b : L} {v : V} {α} {p : Endpoint L V α} {z : α}
    {t} (h : Follows a p (⟨a,b,v⟩ :: t) z) : a ≠ b ∧ ∃ k, p = .send b v k := by
  cases h with
  | send ne _ => exact ⟨ne,_,rfl⟩
  | recv => contradiction
  | skip => contradiction

private theorem finish {a b : L} {v : V} {α} {p : Endpoint L V α} {z : α}
    {t} (h : Follows b p (⟨a,b,v⟩ :: t) z) : ∃ k, p = .recv a k := by
  cases h with
  | send => contradiction
  | recv => exact ⟨_,rfl⟩
  | skip => contradiction

section
variable [DecidableEq L] {p : ∀ l, Endpoint L V (A l)} {y : ∀ l, A l}
  {s t : List (Delivery L V)}

private theorem local_traffic {l : L} {α} {a : Endpoint L V α} {x : α}
    (h : Follows l a t x) : Follows l a (traffic l t) x := by
  induction h with
  | done => exact .done _
  | send ne _ ih => simpa [traffic] using Follows.send ne ih
  | recv ne _ ih => simpa [traffic] using Follows.recv ne ih
  | skip ns nd _ ih => simpa [traffic,ns,nd] using ih

private theorem ready {e : Delivery L V} (h : ∀ l, Follows l (p l) s (y l))
    (order : ∀ l, traffic l (e :: t) = traffic l s) :
    ∃ q, Step p q e := by
  obtain ⟨a,b,v⟩ := e
  have ha := local_traffic (h a)
  have hb := local_traffic (h b)
  rw [← order a] at ha
  rw [← order b] at hb
  simp only [traffic, List.filter_cons, true_or, or_true, decide_true, ↓reduceIte] at ha hb
  obtain ⟨neq,k,send⟩ := start ha
  obtain ⟨j,recv⟩ := finish hb
  refine ⟨fun l => if i : l = a then i.symm ▸ k else if i : l = b then i.symm ▸ j v else p l,
    step?_iff.mp ?_⟩
  simp [step?,send,recv,neq]

private theorem execute_cons {e : Delivery L V} {r : ∀ l, Endpoint L V (A l)} :
    execute p ((e :: t).map Delivery.src) = some (e :: t, r) ↔
      ∃ q, Step p q e ∧ execute q (t.map Delivery.src) = some (t,r) := by
  simp only [execute, List.map_cons, ← step?_iff]
  cases h : step? p e.src with
  | none => simp
  | some pair =>
    obtain ⟨f,q⟩ := pair
    simp [and_assoc, exists_and_left]
    cases execute q (t.map Delivery.src) <;> simp [and_assoc, Prod.ext_iff]

/-- A complete execution exists exactly for the interleavings preserving
    each endpoint's ordered deliveries. A sender choice cannot change the
    recipient, payload, or result at any location. -/
theorem execute_iff (h : ∀ l, Follows l (p l) s (y l)) (t : List (Delivery L V)) (z : ∀ l, A l) :
    execute p (t.map Delivery.src) = some (t, fun l => .done (z l)) ↔
      (∀ l, traffic l t = traffic l s) ∧ z = y := by
  induction t generalizing p s with
  | nil =>
    cases s with
    | nil =>
      have endp : p = fun l => .done (y l) := by
        funext l
        specialize h l
        generalize p l = a at h ⊢
        cases h; rfl
      simp [execute,endp,funext_iff,eq_comm]
    | cons e s =>
      obtain ⟨_,k,hk⟩ := start (h e.src)
      constructor
      · simp only [List.map_nil,execute,Option.some.injEq,Prod.mk.injEq]
        rintro ⟨_,rfl⟩
        contradiction
      · rintro ⟨same,_⟩
        simpa [traffic] using same e.src
  | cons e t ih =>
    rw [execute_cons]
    have tail {q} (step : Step p q e) :
        execute q (t.map Delivery.src) = some (t, fun l => .done (z l)) ↔
          (∀ l, traffic l (e :: t) = traffic l s) ∧ z = y := by
      obtain ⟨u,_,order,run⟩ := advance h step
      rw [ih run]
      apply and_congr_left'
      apply forall_congr'
      intro l
      rw [order]
      simp only [traffic,List.filter_cons]
      split <;> simp
    exact ⟨fun ⟨_,step,exec⟩ => (tail step).mp exec,fun ok =>
      let ⟨q,step⟩ := ready h ok.1
      ⟨q,step,(tail step).mpr ok⟩⟩

end

theorem completes [DecidableEq L] {p : ∀ l, Endpoint L V (A l)} {t : List (Delivery L V)}
    {y : ∀ l, A l} (h : ∀ l, Follows l (p l) t (y l)) :
    Completes y t.length p := by
  generalize size : t.length = n
  induction n generalizing t p with
  | zero =>
    have nil := List.eq_nil_of_length_eq_zero size
    subst t
    apply Completes.done
    intro l
    specialize h l
    generalize p l = a at h ⊢
    cases h; rfl
  | succ n ih =>
    cases t with
    | nil => contradiction
    | cons e t =>
      apply Completes.more
      · exact ⟨e, ready h (fun _ => rfl)⟩
      · intro e q step
        obtain ⟨u,len,_,tail⟩ := advance h step
        exact ih tail (Nat.succ.inj (len.symm.trans size))

section
variable [DecidableEq L] {α : Type} {l : L} {p : Endpoint L V α}

/-- A local history records received values and counts the endpoint's own sends.
    No information about other peers' exchanges is needed. -/
def history (l : L) (t : List (Delivery L V)) : List (Option V) :=
  t.filterMap fun e =>
    if l = e.src then some none else if l = e.dst then some (some e.value) else none

private def resume : Endpoint L V α → List (Option V) → Option (Endpoint L V α)
  | p, [] => some p
  | .send _ _ k, none :: t => resume k t
  | .recv _ k, some v :: t => resume (k v) t
  | _, _ => none

private theorem before_send {b : L} {v : V} {x : α} {s t : List (Delivery L V)}
    (h : Follows l p (s ++ ⟨l,b,v⟩ :: t) x) :
    ∃ k, resume p (history l s) = some (.send b v k) := by
  induction s generalizing p with
  | nil =>
    obtain ⟨_,k,rfl⟩ := start h
    exact ⟨k,rfl⟩
  | cons e s ih =>
    rw [List.cons_append] at h
    cases h with
    | send _ rest => simpa [history, resume] using ih rest
    | recv ne rest => simpa [history, ne, resume] using ih rest
    | skip a b rest => simpa [history, a, b] using ih rest

/-- Fix any endpoint, including its private state and randomness. Identical local
    histories force the same next destination and value, even against different peers. -/
theorem next_send {b c : L} {v w : V} {x y : α} {s t u r : List (Delivery L V)}
    (h : Follows l p (s ++ ⟨l,b,v⟩ :: t) x) (g : Follows l p (u ++ ⟨l,c,w⟩ :: r) y)
    (same : history l s = history l u) : b = c ∧ v = w := by
  obtain ⟨k,hk⟩ := before_send h
  obtain ⟨j,hj⟩ := before_send g
  rw [same,hj] at hk
  cases hk
  exact ⟨rfl,rfl⟩

end

/-- Read the delivered prefix of a schedule, stopping before the first refused value. -/
def delivered {α β : Type} (allow : V → Bool) (x : α) (y : β) :
    List (Delivery L V) → List (L × V) × Option (α × β)
  | [] => ([], some (x,y))
  | e :: t =>
    if allow e.value then
      let (ms, result) := delivered allow x y t
      ((e.src,e.value) :: ms, result)
    else ([], none)

/-- A two-party driver implements exactly the declared schedule up to refusal. -/
theorem connect_eq [DecidableEq L] {a b : L} {α β : Type}
    {p : Endpoint L V α} {q : Endpoint L V β} {x : α} {y : β} {t : List (Delivery L V)}
    (allow : V → Bool) (hp : Follows a p t x) (hq : Follows b q t y)
    (pair : ∀ e ∈ t, (e.src = a ∧ e.dst = b) ∨ (e.src = b ∧ e.dst = a)) :
    connect a b p q allow = delivered allow x y t := by
  induction t generalizing p q with
  | nil => cases hp; cases hq; rfl
  | cons e t ih =>
    obtain ⟨s,d,v⟩ := e
    rw [List.forall_mem_cons] at pair
    obtain ⟨h,rest⟩ := pair
    simp only at h
    rcases h with ⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · cases hp with
      | send ne hp =>
        cases hq with
        | recv _ hq => simp [connect, delivered, ne, ih hp hq rest]
        | send => contradiction
        | skip => contradiction
      | recv => contradiction
      | skip => contradiction
    · cases hp with
      | recv ne hp =>
        cases hq with
        | send _ hq => simp [connect, delivered, ne, ih hp hq rest]
        | recv => contradiction
        | skip => contradiction
      | send => contradiction
      | skip => contradiction

end Verity.Endpoint

namespace Verity.Dataflow
open Projection Endpoint
universe u

/-- No schedule of enabled rendezvous can deadlock an honest projected network. -/
theorem project_completes {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Program Op L I O} {orders : g.Orders} {net : Network Op src out}
    (h : project? src out g orders = some net) (x : I → V) :
    Completes (localValues out (g.run (m := Id) eval test x))
      (plan eval test g src x (some out) orders).length
      (Projection.start net eval test x) :=
  completes (project_correct eval test h x)

/-- Exact execution law for honest endpoints. The order in the graph is
    observable at each location. Disjoint deliveries can interleave freely. -/
theorem project_execute_iff {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Program Op L I O} {orders : g.Orders}
    {net : Network Op src out} (h : project? src out g orders = some net) (x : I → V)
    (t : List (Delivery L V)) (z : ∀ l, Here out l → V) :
    execute (Projection.start net eval test x) (t.map Delivery.src) =
      some (t, fun l => .done (z l)) ↔
      (∀ l, traffic l t = traffic l (plan eval test g src x (some out) orders)) ∧
      z = localValues out (g.run (m := Id) eval test x) :=
  execute_iff (project_correct eval test h x) t z

/-- Vary any inputs owned elsewhere. If the sender has the same local
    history up to its next send, the recipient and message agree. -/
theorem project_next_send {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Program Op L I O} {orders : g.Orders} {net : Network Op src out}
    (h : project? src out g orders = some net) {x y : I → V} {l b c : L} {v w : V}
    {s t u r : List (Delivery L V)}
    (inputs : ∀ i, src i = l → x i = y i)
    (left : plan eval test g src x (some out) orders = s ++ ⟨l,b,v⟩ :: t)
    (right : plan eval test g src y (some out) orders = u ++ ⟨l,c,w⟩ :: r)
    (same : history l s = history l u) : b = c ∧ v = w := by
  have hx := project_correct eval test h x l
  have hy := project_correct eval test h y l
  have eq : localValues src x l = localValues src y l := funext fun i => inputs i.val i.property
  rw [left, eq] at hx
  rw [right] at hy
  exact next_send hx hy same

theorem runPair_eq {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O] (a b : L) (src : I → L) (out : O → L)
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    (g : Program Op L I O) {orders : g.Orders} (x : I → V) (allow : V → Bool)
    (ok : (project? src out g orders).isSome)
    (pair : ∀ e ∈ plan eval test g src x (some out) orders,
      (e.src = a ∧ e.dst = b) ∨ (e.src = b ∧ e.dst = a)) :
    runPair a b src out eval test g x allow orders =
      let y := g.run (m := Id) eval test x
      delivered allow (localValues out y a) (localValues out y b)
        (plan eval test g src x (some out) orders) := by
  obtain ⟨net,h⟩ := Option.isSome_iff_exists.mp ok
  unfold runPair
  rw [h]
  exact connect_eq allow (project_correct eval test h x a) (project_correct eval test h x b) pair

end Verity.Dataflow
