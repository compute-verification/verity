module

public import security.Proofs.Rendezvous
public import Proofs.Core.Game.StatClose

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
    by_contra! bad
    obtain ⟨_,no⟩ := idle _ bad.1 bad.2
    rw [step.sender] at no
    contradiction
  have dst : e.dst = a ∨ e.dst = b := by
    by_contra! bad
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

open Game
open scoped ENNReal

/-- The auditor chooses its own behaviour, the list of attempted senders
and the delivery test using its tape. The simulation retains its entire
continuation at the cut, including a pending send or a local return. -/
theorem prefix_private {Ω T : Type} (a b : L)
    (ps : Ω → ∀ l, Endpoint L V (A l)) (q : T → Endpoint L V (A b)) (tape : Ω → T)
    (ss : T → List L) (guard : T → Delivery L V → Bool)
    (fixed : ∀ ω, ps ω b = q (tape ω))
    (idle : ∀ ω l, l ≠ a → l ≠ b → ∃ x, ps ω l = .done x)
    {real : PMF Ω} {sim : PMF (T × List (L × V))} {ε : ℝ≥0∞}
    (close : StatClose ε (real.map fun ω =>
      (tape ω, (connect a b (ps ω a) (q (tape ω))).1)) sim) :
    StatClose ε (real.map fun ω =>
      let r := executePrefix (ps ω) (ss (tape ω)) (guard (tape ω))
      (tape ω, r.1, some (r.2 b)))
      (sim.map fun x => (x.1, replayPair a b (q x.1) (ss x.1) (guard x.1) x.2)) := by
  have h := close.map fun x => (x.1, replayPair a b (q x.1) (ss x.1) (guard x.1) x.2)
  rw [PMF.map_comp] at h
  have eq (ω : Ω) := replayPair_eq (idle ω) (ss (tape ω)) (guard (tape ω))
  simp only [fixed] at eq
  simp only [Function.comp_def,eq] at h
  exact h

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

end Verity.Endpoint
