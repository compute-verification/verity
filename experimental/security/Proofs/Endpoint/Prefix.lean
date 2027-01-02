module

public import security.Proofs.Rendezvous

/-! Recover an interrupted two-party run from its unrestricted log.
Other endpoints must be idle. Neither peer has to return. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V : Type} [DecidableEq L] {A : L → Type}

/-- Run two endpoints in the ordinary network. Every other location is idle. -/
def peers {X Y : Type} {a b : L} (_ : a ≠ b) (p : Endpoint L V X) (q : Endpoint L V Y) :
    ∀ l : L, Endpoint L V (if l = a then X else if l = b then Y else Unit) :=
  fun l => if h : l = a then by rw [ite_eq_left h]; exact p
    else if k : l = b then by rw [ite_eq_right h,ite_eq_left k]; exact q
    else .done (by rw [ite_eq_right h,ite_eq_right k]; exact ())

theorem peers_idle {X Y : Type} {a b : L} (ne : a ≠ b) (p : Endpoint L V X) (q : Endpoint L V Y)
    (l : L) (h : l ≠ a) (k : l ≠ b) : ∃ x, peers ne p q l = .done x := by
  simp [peers,h,k]

/-- In a two-party log the sender determines the recipient. -/
def between (a b : L) (e : L × V) : Delivery L V :=
  ⟨e.1, if e.1 = a then b else a, e.2⟩

/-- Keep transfers up to the first refused value or unavailable sender. -/
def permitted (senders : List L) (allow : Delivery L V → Bool) (log : List (Delivery L V)) :=
  ((senders.zip log).takeWhile fun e => decide (e.1 = e.2.src) && allow e.2).map Prod.snd

variable {a b : L} {net next : ∀ l, Endpoint L V (A l)}
  {allow : Delivery L V → Bool} {sender : L}

private theorem ready {v : V} {p : Endpoint L V (A a)} {k : V → Endpoint L V (A b)}
    (ne : a ≠ b) (s : net a = .send b v p) (r : net b = .recv a k)
    (ok : allow ⟨a,b,v⟩) : step? net a allow ≠ none := by
  simp [step?,s,r,ne,ok]

private theorem blocked (stop : step? net sender allow = none) (ss : List L) :
    permitted (sender :: ss) allow ((connect a b (net a) (net b)).1.map (between a b)) = [] := by
  cases pa : net a <;> cases pb : net b <;> try rfl
  · rename_i dst v p src k
    rw [connect]
    split
    · rename_i h
      obtain ⟨ne,h₁,h₂,_⟩ := h
      subst dst src
      by_cases eq : sender = a
      · subst sender
        have denied : ¬allow ⟨a,b,v⟩ := fun ok => ready ne pa pb ok stop
        simp [permitted,between,denied]
      · simp [permitted,between,eq]
    · rfl
  · rename_i src k dst v p
    rw [connect]
    split
    · rename_i h
      obtain ⟨ne,h₁,h₂,_⟩ := h
      subst dst src
      by_cases eq : sender = b
      · subst sender
        have denied : ¬allow ⟨b,a,v⟩ := fun ok => ready (Ne.symm ne) pb pa ok stop
        simp [permitted,between,Ne.symm ne,denied]
      · simp [permitted,between,eq]
    · rfl

private theorem transferred {e : Delivery L V} (step : Step net next e)
    (pair : (e.src = a ∧ e.dst = b) ∨ (e.src = b ∧ e.dst = a)) :
    (connect a b (net a) (net b)).1.map (between a b) =
      e :: (connect a b (next a) (next b)).1.map (between a b) := by
  obtain ⟨s,d,x⟩ := e
  obtain ⟨ne,send,⟨k,recv,after⟩,_⟩ := step
  simp only at pair ne send recv after
  rcases pair with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  · rw [send,recv,connect,ite_eq_left ⟨ne,rfl,rfl,rfl⟩,after]
    simp [between]
  · rw [send,recv,connect,ite_eq_left ⟨Ne.symm ne,rfl,rfl,rfl⟩,after]
    simp [between,ne]

omit [DecidableEq L] in
theorem Step.pair {e : Delivery L V} (step : Step net next e)
    (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x) :
    ((e.src = a ∧ e.dst = b) ∨ (e.src = b ∧ e.dst = a)) ∧
    (∀ l, l ≠ a → l ≠ b → ∃ x, next l = .done x) := by
  have src : e.src = a ∨ e.src = b := by
    refine Classical.byContradiction fun h => ?_
    have bad := not_or.mp h
    obtain ⟨_,no⟩ := idle _ bad.1 bad.2
    rw [step.sender] at no
    contradiction
  have dst : e.dst = a ∨ e.dst = b := by
    refine Classical.byContradiction fun h => ?_
    have bad := not_or.mp h
    obtain ⟨_,no⟩ := idle _ bad.1 bad.2
    obtain ⟨_,recv,_⟩ := step.receiver
    rw [recv] at no
    contradiction
  have pair : (e.src = a ∧ e.dst = b) ∨ (e.src = b ∧ e.dst = a) := by
    have := step.ne
    grind
  have rest : ∀ l, l ≠ a → l ≠ b → ∃ x, next l = .done x := by
    intro l ha hb
    rw [← step.other l (by grind) (by grind)]
    exact idle l ha hb
  exact ⟨pair,rest⟩

/-- Resuming from any interruption gives the same local result and the
same remaining peer. The scheduler may stop on a refused delivery. -/
theorem runAgainst_prefix (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (ss : List L) (guard : Delivery L V → Bool) :
    let r := (executePrefix net ss guard).2
    runAgainst a b (r a) (r b) = runAgainst a b (net a) (net b) := by
  induction ss generalizing net with
  | nil => rfl
  | cons s ss ih =>
    rw [executePrefix]
    cases h : step? net s guard with
    | none => rfl
    | some z =>
      obtain ⟨⟨src,dst,x⟩,q⟩ := z
      obtain ⟨_,_,step⟩ := step?_iff.mp h
      obtain ⟨pair,rest⟩ := step.pair idle
      change runAgainst _ _ ((executePrefix q ss guard).2 a) ((executePrefix q ss guard).2 b) = _
      rw [ih rest]
      obtain ⟨ne,send,⟨k,recv,after⟩,_⟩ := step
      simp only at pair ne send recv after
      rcases pair with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
      · rw [send,recv,runAgainst,ite_eq_left ⟨ne,rfl,rfl⟩,after]
      · rw [send,recv,runAgainst,ite_eq_left ⟨Ne.symm ne,rfl,rfl⟩,after]

private theorem rendezvous {v : V} {p : Endpoint L V (A a)} {k : V → Endpoint L V (A b)}
    (ne : a ≠ b) (s : net a = .send b v p) (r : net b = .recv a k) :
    ∃ q, step? net a = some (⟨a,b,v⟩,q) ∧ q a = p ∧ q b = k v := by
  simp [step?,s,r,ne,Ne.symm ne]

private theorem scheduled {p : Endpoint L V (A a)} {q : Endpoint L V (A b)}
    {x : A a} {rest : Endpoint L V (A b)}
    (ok : runAgainst a b p q = some (x,rest)) (pa : net a = p) (pb : net b = q) :
    ∃ ss, (executePrefix net ss).2 a = .done x ∧ (executePrefix net ss).2 b = rest := by
  induction p generalizing q net with
  | done y =>
    simp only [runAgainst,Option.some.injEq,Prod.mk.injEq] at ok
    exact ⟨[],pa.trans (congrArg Endpoint.done ok.1),pb.trans ok.2⟩
  | send l v p ih =>
    cases q <;> rw [runAgainst] at ok <;> try contradiction
    split at ok <;> try contradiction
    rename_i h
    obtain ⟨ne,rfl,rfl⟩ := h
    obtain ⟨u,step,left,right⟩ := rendezvous ne pa pb
    obtain ⟨ss,finished⟩ := ih ok left right
    exact ⟨_ :: ss,by rw [executePrefix,step]; exact finished⟩
  | recv l k ih =>
    cases q <;> rw [runAgainst] at ok <;> try contradiction
    split at ok <;> try contradiction
    rename_i h
    obtain ⟨ne,rfl,rfl⟩ := h
    obtain ⟨u,step,left,right⟩ := rendezvous (Ne.symm ne) pb pa
    obtain ⟨ss,finished⟩ := ih _ ok right left
    exact ⟨_ :: ss,by rw [executePrefix,step]; exact finished⟩

/-- Exactly the locally completed executions. Requiring the peer to
return as well would exclude a prover with unused trailing messages. -/
theorem runAgainst_iff (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (x : A a) (rest : Endpoint L V (A b)) :
    runAgainst a b (net a) (net b) = some (x,rest) ↔
      ∃ ss, (executePrefix net ss).2 a = .done x ∧ (executePrefix net ss).2 b = rest := by
  constructor
  · exact fun h => scheduled h rfl rfl
  rintro ⟨ss,ha,hb⟩
  rw [← runAgainst_prefix idle ss (fun _ => true),ha,hb]
  rfl

/-- Exactly the local results obtainable by a scheduler. The peer can
have work left, and the scheduler may refuse any delivery. -/
theorem runAgainst_return_iff (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x) (x : A a) :
    (runAgainst a b (net a) (net b)).map Prod.fst = some x ↔
      ∃ (ss : List L) (guard : Delivery L V → Bool), (executePrefix net ss guard).2 a = .done x := by
  constructor
  · intro h
    obtain ⟨⟨y,q⟩,ran,rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨ss,returned,_⟩ := (runAgainst_iff idle y q).mp ran
    exact ⟨ss,fun _ => true,returned⟩
  · rintro ⟨ss,guard,returned⟩
    rw [← runAgainst_prefix idle ss guard,returned]
    rfl

/-- Even if the peers never complete, arbitrary scheduling and delivery
permissions only cut the two-party log. No third party participates. -/
theorem executePrefix_pair (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (senders : List L) (allow : Delivery L V → Bool) :
    (executePrefix net senders allow).1 =
      permitted senders allow ((connect a b (net a) (net b)).1.map (between a b)) := by
  induction senders generalizing net with
  | nil => rfl
  | cons s ss ih =>
    rw [executePrefix]
    cases h : step? net s allow with
    | none => exact (blocked h ss).symm
    | some z =>
      obtain ⟨e,q⟩ := z
      obtain ⟨rfl,ok,step⟩ := step?_iff.mp h
      obtain ⟨pair,rest⟩ := step.pair idle
      rw [transferred step pair]
      change e :: (executePrefix q ss allow).1 = _
      rw [ih rest]
      simp [permitted,ok]


/-- Replay only the delivered transfers. After a refusal the receiver
is still waiting and the sender still has its unsent value. -/
def replayPair {B : Type} (a b : L) (q : Endpoint L V B) (ss : List L) (guard : Delivery L V → Bool)
    (log : List (L × V)) :=
  let t := permitted ss guard (log.map (between a b))
  (t, (replay b q (history b t)).map Prod.snd)

theorem replayPair_eq (idle : ∀ l, l ≠ a → l ≠ b → ∃ x, net l = .done x)
    (senders : List L) (guard : Delivery L V → Bool) :
    replayPair a b (net b) senders guard (connect a b (net a) (net b)).1 =
      let r := executePrefix net senders guard
      (r.1, some (r.2 b)) := by
  unfold replayPair
  rw [← executePrefix_pair idle]
  generalize h : executePrefix net senders guard = r
  obtain ⟨t,p⟩ := r
  dsimp only
  rw [replay_prefix h b]
  rfl

theorem connect_senders (a b : L) {X Y : Type} (p : Endpoint L V X) (q : Endpoint L V Y) :
    ∀ e ∈ (connect a b p q).1, e.1 = b ∨ e.1 = a := by
  induction p generalizing q with
  | done => cases q <;> simp [connect]
  | send l x p ih =>
    cases q <;> simp only [connect] <;> try solve | simp
    split
    · simp only [List.forall_mem_cons]
      exact ⟨Or.inr trivial,ih _⟩
    · simp
  | recv l k ih =>
    cases q <;> simp only [connect] <;> try solve | simp
    split
    · simp only [List.forall_mem_cons]
      exact ⟨Or.inl trivial,ih _ _⟩
    · simp

/-- Keep the sender of each transfer but erase one party's payloads. -/
def hidePayload (sender : L) (x : L × V) : L × Option V :=
  (x.1, if x.1 = sender then none else some x.2)

/-- Apply the actual delivery rule before hiding the second party's values. -/
def publicPrefix (a b : L) (ss : List L) (guard : Delivery L V → Bool) (log : List (L × V)) :=
  (permitted ss guard (log.map (between a b))).map fun e => hidePayload b (e.src,e.value)

private theorem publicPrefix_cons (a b s : L) (ss : List L) (guard : Delivery L V → Bool)
    (x : L × V) (xs : List (L × V)) :
    publicPrefix a b (s :: ss) guard (x :: xs) =
      if decide (s = x.1) && guard (between a b x) then
        hidePayload b x :: publicPrefix a b ss guard xs else [] := by
  simp only [publicPrefix,permitted,List.map_cons,List.zip_cons_cons,List.takeWhile_cons]
  rw [show (between a b x).src = x.1 from rfl]
  split <;> rfl

/-- Hiding payloads before interruption loses no information about the
visible prefix exactly when the guard is constant on those payloads.
One attempted transfer witnesses necessity. -/
theorem publicPrefix_iff (a b : L) (ne : a ≠ b) (guard : Delivery L V → Bool) :
    (∀ ss (xs ys : List (L × V)), xs.map (hidePayload b) = ys.map (hidePayload b) →
      publicPrefix a b ss guard xs = publicPrefix a b ss guard ys) ↔
    ∀ x y, guard ⟨b,a,x⟩ = guard ⟨b,a,y⟩ := by
  constructor
  · intro h x y
    have one := h [b] [(b,x)] [(b,y)] (by simp [hidePayload])
    simp only [publicPrefix_cons,between,Ne.symm ne,ite_false,decide_true,Bool.true_and] at one
    cases hx : guard ⟨b,a,x⟩ <;> cases hy : guard ⟨b,a,y⟩ <;> simp [hx,hy] at one ⊢
  · intro blind ss
    induction ss with
    | nil => intros; rfl
    | cons s ss ih =>
      rintro (_|⟨⟨u,x⟩,xs⟩) (_|⟨⟨v,y⟩,ys⟩) eq
      · rfl
      · contradiction
      · contradiction
      obtain ⟨first,rest⟩ := List.cons.inj eq
      have same : u = v := congrArg Prod.fst first
      subst v
      rw [publicPrefix_cons,publicPrefix_cons,first,ih xs ys rest]
      by_cases h : u = b
      · subst u
        simp only [between,Ne.symm ne,ite_false,blind x y]
      · simp [hidePayload,h] at first
        rw [first]

theorem publicPrefix_eq {a b : L} (ne : a ≠ b) {guard : Delivery L Bool → Bool}
    (blind : guard ⟨b,a,false⟩ = guard ⟨b,a,true⟩)
    (ss : List L) {xs ys : List (L × Bool)}
    (same : xs.map (hidePayload b) = ys.map (hidePayload b)) :
    publicPrefix a b ss guard xs = publicPrefix a b ss guard ys :=
  (publicPrefix_iff a b ne guard).mpr
    (by intro x y; cases x <;> cases y <;> simp [blind]) ss xs ys same

end Verity.Endpoint
