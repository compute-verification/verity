module

public import security.Proofs.Projection
public import security.Definitions.Causality

/-! Every maximal sequence of synchronous rendezvous completes with the prescribed results. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V A B C : Type} [DecidableEq L]

theorem runAgainst_bind (a b : L) (q : Endpoint L V B) (f : B → Endpoint L V C)
    (p : Endpoint L V A) :
    runAgainst a b (q >>= f) p =
      (runAgainst a b q p).bind fun x => runAgainst a b (f x.1) x.2 := by
  change runAgainst a b (Endpoint.bind q f) p = _
  induction q generalizing p with
  | done => rfl
  | send l x q ih =>
    cases p <;> simp only [Endpoint.bind, runAgainst, Option.bind_none]
    split <;> simp [ih]
  | recv l g ih =>
    cases p <;> simp only [Endpoint.bind, runAgainst, Option.bind_none]
    split <;> simp [ih]

/-- Core's two-sided completion additionally requires that the peer has returned. -/
theorem connect_result (a b : L) (q : Endpoint L V B) (p : Endpoint L V A) :
    (connect a b q p).2 = (runAgainst a b q p).bind fun
      | (x,.done y) => some (x,y)
      | _ => none := by
  induction q generalizing p with
  | done => cases p <;> rfl
  | send l x q ih =>
    cases p <;> simp only [connect, runAgainst, and_true, Option.bind_none]
    split <;> simp [ih]
  | recv l g ih =>
    cases p <;> simp only [connect, runAgainst, and_true, Option.bind_none]
    split <;> simp [ih]

end Verity.Endpoint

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

/-- A concrete step succeeds exactly on a permitted rendezvous of this sender. -/
theorem step?_iff [DecidableEq L] {p q : ∀ l, Endpoint L V (A l)} {e : Delivery L V}
    {a : L} {allow : Delivery L V → Bool} :
    step? p a allow = some (e, q) ↔ a = e.src ∧ allow e ∧ Step p q e := by
  constructor
  · intro r
    simp only [step?] at r
    split at r <;> try contradiction
    split at r <;> try contradiction
    split at r <;> try contradiction
    rename_i hdst h
    obtain ⟨neq,rfl,ok⟩ := h
    cases r
    refine ⟨rfl,ok,neq,?_,⟨_,hdst,?_⟩,?_⟩
    · simp; assumption
    · simp [Ne.symm neq]
    · intro l ls ld
      simp only at ls ld
      simp [ls,ld]
  · obtain ⟨s,d,v⟩ := e
    rintro ⟨rfl,ok,ne,send,⟨k,recv,hk⟩,other⟩
    simp only at *
    simp [step?, send, recv, ne, ok]
    funext l
    split
    · subst l; rfl
    split
    · subst l; exact hk
    · exact other l (by assumption) (by assumption)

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

private theorem restore_traffic {l : L} {α} {a : Endpoint L V α} {x : α}
    (h : Follows l a (traffic l t) x) : Follows l a t x := by
  induction t generalizing a with
  | nil => exact h
  | cons e t ih =>
    simp only [traffic,List.filter_cons] at h
    split at h
    · cases h with
      | send ne h => exact .send ne (ih h)
      | recv ne h => exact .recv ne (ih h)
      | skip ns nd _tail =>
        rename_i seen
        simp [ns,nd] at seen
    · rename_i skipped
      simp only [decide_eq_true_eq, not_or] at skipped
      exact .skip skipped.1 skipped.2 (ih h)

/-- A matching send and receive can pass exactly the unrelated deliveries
    that precede them. Neither endpoint participates in those deliveries. -/
private theorem move_first {a b : L} {α β} {v : V} {k : Endpoint L V α}
    {j : V → Endpoint L V β} {x : α} {z : β}
    (send : Follows a (.send b v k) t x) (recv : Follows b (.recv a j) t z) :
    ∃ u, t.length = u.length + 1 ∧ ∀ l, traffic l t = traffic l (⟨a,b,v⟩ :: u) := by
  induction t with
  | nil => cases send
  | cons f t ih =>
    cases send with
    | send => exact ⟨t,rfl,fun _ => rfl⟩
    | @skip source dest value _ _ _ sa da next =>
      cases recv with
      | recv => contradiction
      | skip sb db rest =>
        obtain ⟨u,len,order⟩ := ih next rest
        refine ⟨⟨source,dest,value⟩ :: u,by simp [len],fun l => ?_⟩
        specialize order l
        unfold traffic at *
        rw [List.filter_cons,order,List.filter_cons,List.filter_cons,List.filter_cons]
        by_cases ha : l = a
        · simp [ha,sa,da]
        by_cases hb : l = b
        · simp [hb,sb,db]
        simp [ha,hb]

private theorem advance {q : ∀ l, Endpoint L V (A l)} {e : Delivery L V}
    (h : ∀ l, Follows l (p l) t (y l)) (s : Step p q e) :
    ∃ u, t.length = u.length + 1 ∧
      (∀ l, traffic l t = traffic l (e :: u)) ∧ ∀ l, Follows l (q l) u (y l) := by
  have a := h e.src
  have b := h e.dst
  obtain ⟨k,hk,eq⟩ := s.receiver
  rw [s.sender] at a
  rw [hk] at b
  obtain ⟨u,len,order⟩ := move_first a b
  refine ⟨u,len,order,fun l => ?_⟩
  have seen := local_traffic (h l)
  rw [order l] at seen
  have old := restore_traffic seen
  by_cases hs : l = e.src
  · subst l
    rw [s.sender] at old
    cases old with
    | send _ next => exact next
    | skip => contradiction
  by_cases hd : l = e.dst
  · subst l
    rw [hk] at old
    cases old with
    | recv _ next => rw [← eq]; exact next
    | skip => contradiction
  rw [← s.other l hs hd]
  generalize p l = proc at old ⊢
  cases old with
  | send => contradiction
  | recv => contradiction
  | skip _ _ next => exact next

private theorem ready {e : Delivery L V} (h : ∀ l, Follows l (p l) s (y l))
    (order : ∀ l, traffic l (e :: t) <+: traffic l s) :
    ∃ q, Step p q e := by
  obtain ⟨a,b,v⟩ := e
  have ha := local_traffic (h a)
  have hb := local_traffic (h b)
  obtain ⟨_,sa⟩ := order a
  obtain ⟨_,sb⟩ := order b
  rw [← sa] at ha
  rw [← sb] at hb
  simp only [traffic, List.filter_cons, true_or, or_true, decide_true, ↓reduceIte, List.cons_append] at ha hb
  obtain ⟨neq,k,send⟩ := start ha
  obtain ⟨j,recv⟩ := finish hb
  let q := fun l => if i : l = a then i.symm ▸ k else if i : l = b then i.symm ▸ j v else p l
  have seen : step? p a = some (⟨a,b,v⟩, q) := by simp [step?,send,recv,neq,q]
  exact ⟨q,(step?_iff.mp seen).2.2⟩

variable {r : ∀ l, Endpoint L V (A l)} {allow : Delivery L V → Bool}

private theorem prefix_cons {a : L} {senders : List L} {e : Delivery L V} :
    executePrefix p (a :: senders) allow = (e :: t,r) ↔
      ∃ q, step? p a allow = some (e,q) ∧ executePrefix q senders allow = (t,r) := by
  rw [executePrefix]
  cases step? p a allow with
  | none => simp
  | some pair =>
    obtain ⟨f,q⟩ := pair
    simp [Prod.ext_iff, and_assoc]

private theorem execute_cons {e : Delivery L V} :
    execute p ((e :: t).map Delivery.src) = some (e :: t, r) ↔
      ∃ q, Step p q e ∧ execute q (t.map Delivery.src) = some (t,r) := by
  have exact_length (p : ∀ l, Endpoint L V (A l)) (t : List (Delivery L V)) :
      execute p (t.map Delivery.src) = some (t,r) ↔ executePrefix p (t.map Delivery.src) = (t,r) := by
    dsimp only [execute]
    split
    · simp
    · rename_i h
      constructor
      · simp
      · intro ok; simp [ok] at h
  simp only [exact_length]
  simp only [List.map_cons, prefix_cons, step?_iff, true_and]

/-- An attempted run always returns an executable prefix. All its deliveries
    are allowed. If choices remain, their first sender is blocked or refused. -/
theorem executePrefix_iff {senders : List L} :
    executePrefix p senders allow = (t,r) ↔
      (∃ rest, senders = t.map Delivery.src ++ rest ∧
        ∀ a tail, rest = a :: tail → step? r a allow = none) ∧
      (∀ e ∈ t, allow e) ∧ execute p (t.map Delivery.src) = some (t,r) := by
  induction t generalizing p senders with
  | nil =>
    cases senders with
    | nil => simp [execute,executePrefix]
    | cons a tail =>
      simp [execute,executePrefix]
      cases h : step? p a allow with
      | none => simp [← eq_comm (a := r)]; rintro rfl; exact h
      | some pair =>
        obtain ⟨e,q⟩ := pair
        simp only [Prod.mk.injEq,List.cons_ne_nil,false_and]
        simp only [false_iff,not_and]
        rintro blocked rfl
        rw [h] at blocked; contradiction
  | cons e t ih =>
    rw [execute_cons]
    cases senders with
    | nil => simp [executePrefix]
    | cons a senders =>
      simp only [prefix_cons,step?_iff,ih,List.map_cons,List.cons_append,List.cons.injEq,List.forall_mem_cons]
      constructor
      · rintro ⟨q,⟨ha,ok,step⟩,⟨rest,h,stop⟩,permitted,ran⟩
        exact ⟨⟨rest,⟨ha,h⟩,stop⟩,⟨ok,permitted⟩,q,step,ran⟩
      · rintro ⟨⟨rest,⟨ha,h⟩,stop⟩,⟨ok,permitted⟩,q,step,ran⟩
        exact ⟨q,⟨ha,ok,step⟩,⟨rest,h,stop⟩,permitted,ran⟩

/-- On a possible run, the guard cuts the delivery list immediately before
    the first refusal. It never filters a message out and continues. -/
theorem executePrefix_takeWhile (ran : execute p (t.map Delivery.src) = some (t,r))
    (allow : Delivery L V → Bool) :
    (executePrefix p (t.map Delivery.src) allow).1 = t.takeWhile allow := by
  induction t generalizing p with
  | nil => rfl
  | cons e t ih =>
    obtain ⟨q,step,tail⟩ := execute_cons.mp ran
    have guard : step? p e.src allow = (step? p e.src).filter (fun a => allow a.1) := by
      apply Option.ext
      rintro ⟨f,q⟩
      simp [Option.filter_eq_some_iff,step?_iff,and_comm,and_left_comm]
    have ok : step? p e.src = some (e,q) := step?_iff.mpr ⟨rfl,rfl,step⟩
    rw [List.map_cons,executePrefix,guard,ok,List.takeWhile_cons]
    cases accepted : allow e <;> simp [Option.filter,accepted,ih tail]

/-- A finite prefix can be delivered exactly when every local history is
    a prefix of that endpoint's schedule. Disjoint peers can stop at different
    points in the global order. -/
theorem prefix_iff (h : ∀ l, Follows l (p l) s (y l)) (t : List (Delivery L V)) :
    (∃ q, execute p (t.map Delivery.src) = some (t,q)) ↔
      ∀ l, traffic l t <+: traffic l s := by
  induction t generalizing p s with
  | nil => simp [execute,executePrefix,traffic]
  | cons e t ih =>
    have tail {q} (step : Step p q e) :
        (∃ r, execute q (t.map Delivery.src) = some (t,r)) ↔
          ∀ l, traffic l (e :: t) <+: traffic l s := by
      obtain ⟨u,_,order,run⟩ := advance h step
      rw [ih run]
      apply forall_congr'
      intro l
      rw [order]
      simp only [traffic,List.filter_cons]
      split <;> simp
    simp only [execute_cons]
    constructor
    · rintro ⟨r,q,step,exec⟩
      exact (tail step).mp ⟨r,exec⟩
    · intro ok
      obtain ⟨q,step⟩ := ready h ok
      obtain ⟨r,exec⟩ := (tail step).mpr ok
      exact ⟨r,q,step,exec⟩

/-- Interrupt the prescribed execution after any number of transfers. -/
theorem executePrefix_take {u : List (Delivery L V)} (h : ∀ l, Follows l (p l) u (y l)) (n : Nat) :
    (executePrefix p ((u.map Delivery.src).take n)).1 = u.take n := by
  have localPrefix : ∀ l, traffic l (u.take n) <+: traffic l u := by
    intro l
    refine ⟨traffic l (u.drop n), ?_⟩
    rw [traffic, traffic, ← List.filter_append, List.take_append_drop]
    rfl
  obtain ⟨q, ran⟩ := (prefix_iff h _).mpr localPrefix
  rw [← List.map_take]
  simp only [execute] at ran
  split at ran
  · exact congrArg Prod.fst (Option.some.inj ran)
  · contradiction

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
      simp [execute,executePrefix,endp,funext_iff,eq_comm]
    | cons e s =>
      obtain ⟨_,k,hk⟩ := start (h e.src)
      constructor
      · simp [execute,executePrefix]
        rintro rfl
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
      let ⟨q,step⟩ := ready h (fun l => by rw [ok.1 l]; exact List.prefix_refl _)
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
      · exact ⟨e, ready h (fun _ => List.prefix_refl _)⟩
      · intro e q step
        obtain ⟨u,len,_,tail⟩ := advance h step
        exact ih tail (Nat.succ.inj (len.symm.trans size))

section
variable [DecidableEq L] {α : Type} {l : L} {p : Endpoint L V α}

/-- Run one fixed endpoint on a stream of received values. It chooses its
own recipients and replies. Stop at the first unavailable input. -/
def repliesTo : Endpoint L V α → List V → List (L × V)
  | .done _, _ => []
  | .send b v k, xs => (b,v) :: repliesTo k xs
  | .recv _ _, [] => []
  | .recv _ k, x :: xs => repliesTo (k x) xs

def receivedBy (l : L) (t : List (Delivery L V)) : List V :=
  t.filterMap fun e => if l = e.dst then some e.value else none

def sentBy (l : L) (t : List (Delivery L V)) : List (L × V) :=
  t.filterMap fun e => if l = e.src then some (e.dst,e.value) else none

/-- A single response function works for every rerun. Its input consists
only of received values, without markers for the prover's own sends.
A refusal can leave further sends pending, so keep the residual endpoint. -/
theorem repliesTo_prefix {net r : ∀ l, Endpoint L V (A l)}
    {senders : List L} {allow : Delivery L V → Bool} {t : List (Delivery L V)}
    (ran : executePrefix net senders allow = (t,r)) (l : L) (xs : List V) :
    repliesTo (net l) (receivedBy l t ++ xs) = sentBy l t ++ repliesTo (r l) xs := by
  have ok := (executePrefix_iff.mp ran).2.2
  clear ran
  induction t generalizing net with
  | nil =>
    simp [execute,executePrefix] at ok
    subst r
    rfl
  | cons e t ih =>
    obtain ⟨q,step,rest⟩ := execute_cons.mp ok
    have tail := ih rest
    by_cases src : l = e.src
    · subst l
      simpa [receivedBy,sentBy,step.ne,step.sender,repliesTo] using
        congrArg (List.cons (e.dst,e.value)) tail
    by_cases dst : l = e.dst
    · subst l
      obtain ⟨k,recv,eq⟩ := step.receiver
      simpa [receivedBy,sentBy,src,recv,repliesTo,eq] using tail
    simpa [receivedBy,sentBy,src,dst,step.other l src dst] using tail

/-- Even if a later run receives more challenges, every reply delivered
in both prefixes agrees up through the earlier challenge boundary. -/
theorem same_replies {left right r s : ∀ l, Endpoint L V (A l)}
    {as bs : List L} {f g : Delivery L V → Bool} {t u : List (Delivery L V)}
    (a : executePrefix left as f = (t,r)) (b : executePrefix right bs g = (u,s))
    (initial : left l = right l) (same : receivedBy l t <+: receivedBy l u)
    {n : Nat} (ht : n ≤ (sentBy l t).length) (hu : n ≤ (sentBy l u).length) :
    (sentBy l t).take n = (sentBy l u).take n := by
  obtain ⟨xs,h⟩ := same
  have eq := repliesTo_prefix a l xs
  rw [initial,h,← List.append_nil (receivedBy l u),repliesTo_prefix b] at eq
  simpa only [List.take_append_of_le_length ht,List.take_append_of_le_length hu] using
    congrArg (List.take n) eq.symm

/-- Read back the first sends at any earlier delivery boundary. -/
theorem repliesTo_before {net r : ∀ l, Endpoint L V (A l)}
    {senders : List L} {allow : Delivery L V → Bool} {t u : List (Delivery L V)}
    (ran : executePrefix net senders allow = (t ++ u,r)) (l : L) :
    sentBy l t <+: repliesTo (net l) (receivedBy l t) := by
  have ok := (executePrefix_iff.mp ran).2.2
  clear ran
  have cut : ∃ q, execute net (t.map Delivery.src) = some (t,q) := by
    induction t generalizing net with
    | nil => exact ⟨net,rfl⟩
    | cons e t ih =>
      rw [List.cons_append] at ok
      obtain ⟨q,step,rest⟩ := execute_cons.mp ok
      obtain ⟨s,head⟩ := ih rest
      exact ⟨s,execute_cons.mpr ⟨q,step,head⟩⟩
  obtain ⟨q,head⟩ := cut
  have h : executePrefix net (t.map Delivery.src) = (t,q) :=
    executePrefix_iff.mpr ⟨⟨[],by simp,by simp⟩,fun _ _ => rfl,head⟩
  exact ⟨repliesTo (q l) [],by simpa using (repliesTo_prefix h l []).symm⟩

private theorem replay_execute {net r : ∀ l, Endpoint L V (A l)} {t : List (Delivery L V)}
    (ran : execute net (t.map Delivery.src) = some (t,r)) (l : L) :
    replay l (net l) (history l t) = some (traffic l t,r l) := by
  induction t generalizing net with
  | nil =>
    simp [execute,executePrefix] at ran
    subst r; simp [history,traffic,replay]
  | cons e t ih =>
    obtain ⟨q,step,rest⟩ := execute_cons.mp ran
    have after := ih rest
    by_cases src : l = e.src
    · subst l
      simp [history,traffic,replay,step.sender] at after ⊢
      rw [after]
    by_cases dst : l = e.dst
    · subst l
      obtain ⟨k,recv,eq⟩ := step.receiver
      simp [history,traffic,replay,recv,src,eq] at after ⊢
      rw [after]
    simpa [history,traffic,src,dst,step.other _ src dst] using after

/-- The endpoint already contains the continuation at every interruption. -/
theorem replay_prefix {net r : ∀ l, Endpoint L V (A l)}
    {as : List L} {allow : Delivery L V → Bool} {t : List (Delivery L V)}
    (ran : executePrefix net as allow = (t,r)) (l : L) :
    replay l (net l) (history l t) = some (traffic l t,r l) :=
  replay_execute (executePrefix_iff.mp ran).2.2 l

section
variable [DecidableEq V]

/-- At every interruption, querying the local transcript gives the actual
    next offer, wait or return. This includes a refusal by either peer. -/
theorem next?_prefix {net r : ∀ l, Endpoint L V (A l)}
    {as : List L} {allow : Delivery L V → Bool} {t : List (Delivery L V)}
    (ran : executePrefix net as allow = (t,r)) (l : L) :
    next? l (net l) (traffic l t) = some (r l).head := by
  have distinct : ∀ e ∈ t, e.src ≠ e.dst := by
    have complete := (executePrefix_iff.mp ran).2.2
    clear ran
    induction t generalizing net with
    | nil => simp
    | cons e t ih =>
      obtain ⟨q,step,rest⟩ := execute_cons.mp complete
      exact List.forall_mem_cons.mpr ⟨step.ne,ih rest⟩
  have localOnly : history l (traffic l t) = history l t := by
    simp [history,traffic,List.filter_filter]
  have good : ∀ e ∈ traffic l t, e.src ≠ e.dst :=
    fun e he => distinct e (List.mem_filter.mp he).1
  simp [next?,localOnly,replay_prefix ran]
  exact good

/-- Exactly when all replies available from the received inputs have
been delivered. A refused send is still observable as a pending offer. -/
theorem repliesTo_eq_sentBy_iff {net r : ∀ l, Endpoint L V (A l)}
    {as : List L} {allow : Delivery L V → Bool} {t : List (Delivery L V)}
    (ran : executePrefix net as allow = (t,r)) (l : L) :
    repliesTo (net l) (receivedBy l t) = sentBy l t ↔
      ∀ b v, next? l (net l) (traffic l t) ≠ some (.send b v) := by
  have h := repliesTo_prefix ran l []
  rw [List.append_nil] at h
  rw [h, next?_prefix ran]
  cases r l <;> simp [head, repliesTo]

theorem next?_send {b : L} (ne : l ≠ b) (v : V) (h : List (Delivery L V)) :
    next? l (.send b v p) (⟨l,b,v⟩ :: h) = next? l p h := by
  unfold next?
  have eq : history l (⟨l,b,v⟩ :: h) = none :: history l h := by simp [history,traffic]
  rw [eq,replay]
  cases replay l p (history l h) <;> simp [ne]

theorem next?_recv {a : L} (ne : l ≠ a) (v : V) (k : V → Endpoint L V α)
    (h : List (Delivery L V)) :
    next? l (.recv a k) (⟨a,l,v⟩ :: h) = next? l (k v) h := by
  unfold next?
  have eq : history l (⟨a,l,v⟩ :: h) = some v :: history l h := by simp [history,traffic,ne]
  rw [eq,replay]
  cases replay l (k v) (history l h) <;> simp [Ne.symm ne]

/-- The runtime only transfers between distinct locations. -/
def NoSelf (l : L) : Endpoint L V α → Prop
  | .done _ => True
  | .send b _ k => l ≠ b ∧ NoSelf l k
  | .recv a k => l ≠ a ∧ ∀ v, NoSelf l (k v)

/-- Equality at the boundary includes every possible reply, even those
    never given by the other projected endpoints. -/
theorem next?_eq_iff (ok : p.NoSelf l) (q : Endpoint L V α) :
    (∀ h, next? l p h = next? l q h) ↔ p = q := by
  refine ⟨?_, by rintro rfl _; rfl⟩
  induction p generalizing q with
  | done y =>
    intro eq
    have h := eq []
    cases q <;> simp [next?,history,traffic,replay,head] at h
    exact congrArg Endpoint.done h
  | send b v k ih =>
    intro eq
    have h := eq []
    cases q <;> simp [next?,history,traffic,replay,head] at h
    rcases h with ⟨rfl,rfl⟩
    congr 1
    apply ih ok.2
    intro rest
    simpa only [next?_send ok.1] using eq (⟨l,b,v⟩ :: rest)
  | recv a k ih =>
    intro eq
    have h := eq []
    cases q <;> simp [next?,history,traffic,replay,head] at h
    cases h
    congr 1
    funext v
    apply ih v (ok.2 v)
    intro rest
    simpa only [next?_recv ok.1] using eq (⟨a,l,v⟩ :: rest)

end

/-- With one endpoint fixed, a local history determines its entire remaining
    computation, even when its peers, scheduler and stopping policy change. -/
theorem same_state {left right r s : ∀ l, Endpoint L V (A l)}
    {as bs : List L} {f g : Delivery L V → Bool} {t u : List (Delivery L V)}
    (a : executePrefix left as f = (t,r)) (b : executePrefix right bs g = (u,s))
    (initial : left l = right l) (same : history l t = history l u) : r l = s l := by
  have x := replay_prefix a l
  have y := replay_prefix b l
  rw [initial,same,y] at x
  exact (Prod.mk.inj (Option.some.inj x)).2.symm

/-- Given the starting endpoint, its compact history recovers all its
    traffic and remaining computation. Peers and schedules may vary. -/
theorem local_fixed {Ω : Type} (l : L) (start : Ω → ∀ l, Endpoint L V (A l))
    (schedule : Ω → List L) (allow : Ω → Delivery L V → Bool) :
    let run := fun w => executePrefix (start w) (schedule w) (allow w)
    Verity.Determines (fun w => (start w l,history l (run w).1))
      (fun w => (traffic l (run w).1,(run w).2 l)) := by
  intro run u v eq
  have recover (w : Ω) : replay l (start w l) (history l (run w).1) =
      some (traffic l (run w).1,(run w).2 l) :=
    replay_prefix (show executePrefix (start w) (schedule w) (allow w) =
      ((run w).1,(run w).2) from rfl) l
  apply Option.some.inj
  rw [← recover u,← recover v,(Prod.mk.inj eq).1,(Prod.mk.inj eq).2]

private theorem before_send {b : L} {v : V} {x : α} {s t : List (Delivery L V)}
    (h : Follows l p (s ++ ⟨l,b,v⟩ :: t) x) :
    ∃ k, replay l p (history l s) = some (traffic l s,.send b v k) := by
  induction s generalizing p with
  | nil =>
    obtain ⟨_,k,rfl⟩ := start h
    exact ⟨k,rfl⟩
  | cons e s ih =>
    rw [List.cons_append] at h
    cases h with
    | send _ rest =>
      obtain ⟨k,r⟩ := ih rest
      exact ⟨k,by simp [history,traffic,replay] at r ⊢; rw [r]⟩
    | recv ne rest =>
      obtain ⟨k,r⟩ := ih rest
      exact ⟨k,by simp [history,traffic,ne,replay] at r ⊢; rw [r]⟩
    | skip a b rest => simpa [history,traffic,a,b] using ih rest

/-- Fix any endpoint, including its private state and randomness. Identical local
    histories force the same next destination and value, even against different peers. -/
theorem next_send {b c : L} {v w : V} {x y : α} {s t u r : List (Delivery L V)}
    (h : Follows l p (s ++ ⟨l,b,v⟩ :: t) x) (g : Follows l p (u ++ ⟨l,c,w⟩ :: r) y)
    (same : history l s = history l u) : b = c ∧ v = w := by
  obtain ⟨k,hk⟩ := before_send h
  obtain ⟨j,hj⟩ := before_send g
  rw [same,hj] at hk
  cases (Prod.mk.inj (Option.some.inj hk)).2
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

section
variable {I O L V : Type} {Op : Type → Type → Type u}
    [DecidableEq L] [Numbering O]
    (eval : ∀ {X Y}, Op X Y → (X → V) → Y → V) (test : V → Bool)
    {src : I → L} {out : O → L} {g : Program Op L I O} {orders : g.Orders} {net : Network Op src out}
    (h : project? src out g orders = some net)
include h

/-- No schedule of enabled rendezvous can deadlock an honest projected network. -/
theorem project_completes (x : I → V) :
    Completes (localValues out (g.run (m := Id) eval test x))
      (plan eval test g src x (some out) orders).length
      (Projection.start net eval test x) :=
  completes (project_correct eval test h x)

/-- Exact execution law for honest endpoints. The order in the graph is
    observable at each location. Disjoint deliveries can interleave freely. -/
theorem project_execute_iff (x : I → V)
    (t : List (Delivery L V)) (z : ∀ l, Here out l → V) :
    execute (Projection.start net eval test x) (t.map Delivery.src) =
      some (t, fun l => .done (z l)) ↔
      (∀ l, traffic l t = traffic l (plan eval test g src x (some out) orders)) ∧
      z = localValues out (g.run (m := Id) eval test x) :=
  execute_iff (project_correct eval test h x) t z

/-- A requested prefix occurs exactly when each endpoint sees an initial
    segment of its own declared traffic and every delivery is permitted. -/
theorem project_prefix_iff (x : I → V)
    (t : List (Delivery L V)) (allow : Delivery L V → Bool) :
    (executePrefix (Projection.start net eval test x) (t.map Delivery.src) allow).1 = t ↔
      (∀ e ∈ t, allow e) ∧ (∀ l, traffic l t <+: traffic l (plan eval test g src x (some out) orders)) := by
  rw [← prefix_iff (project_correct eval test h x) t]
  constructor
  · intro ok
    obtain ⟨_,permitted,ran⟩ := executePrefix_iff.mp (Prod.ext ok rfl)
    exact ⟨permitted,_,ran⟩
  · rintro ⟨permitted,r,ran⟩
    have ok := executePrefix_iff (allow := allow) (senders := t.map Delivery.src) |>.mpr
      ⟨⟨[],by simp,by simp⟩,permitted,ran⟩
    exact congrArg Prod.fst ok

/-- For the graph's own order, the network stops at precisely the first
    refused delivery. This also covers a refusal before any value arrives. -/
theorem project_delivered (x : I → V) (allow : Delivery L V → Bool) :
    let t := plan eval test g src x (some out) orders
    (executePrefix (Projection.start net eval test x) (t.map Delivery.src) allow).1 =
      t.takeWhile allow := by
  apply executePrefix_takeWhile (r := fun l => .done (localValues out (g.run (m := Id) eval test x) l))
  exact (project_execute_iff eval test h x _ _).mpr ⟨fun _ => rfl,rfl⟩

/-- Vary any inputs owned elsewhere. If the sender has the same local
    history up to its next send, the recipient and message agree. -/
theorem project_next_send {x y : I → V} {l b c : L} {v w : V}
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

end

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
