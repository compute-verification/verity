module
public import verity.protocols.proof.Challenges
public import Proofs.Constructions.EndpointGuess
public import Proofs.Constructions.EndpointInput

/-! Framing for checked challenges. The verifier requests one reply with
a zero, or sends a one, a challenge bit and a fixed-width opening. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
open checkChallenges (handleRequest readRequest)
variable {L W X Y : Type} [DecidableEq L] (a b : L)

variable (start : Bool → Endpoint L Bool (Option (Bool × W)))
  (check : Nat → Bool → W → Bool)

/-- Group the verifier's outgoing bits with the same reader. A request
for a reply must be followed by a receive from the prover. -/
def groupOffers : Endpoint L Bool Y → L → (Bool → Endpoint L Bool (Option (Bool × W))) →
    Endpoint L (Bool × W) Unit
  | .send t x q, l, k =>
    if t = a ∧ l = b then
      match k x with
      | .recv s h => groupOffers q s h
      | .done (some pair) => .send a pair (groupOffers q b start)
      | .done none =>
        match q with
        | .recv s f => .recv s fun z => groupOffers (f z.1) b start
        | _ => .done ()
      | .send .. => .done ()
    else .done ()
  | _, _, _ => .done ()

def followLog : List (L × Bool) → Endpoint L Bool Unit
  | [] => .done ()
  | (l,x)::xs => if l = a then .send b x (followLog xs) else .recv b fun _ => followLog xs

private theorem checkChallenges_log_aux (pad : W) (ne : a ≠ b)
    (reads : ∀ v, Sends (fun _ => True) (start v) 0)
    (q : Endpoint L Bool Y) (l : L) (k : Bool → Endpoint L Bool (Option (Bool × W)))
    (only : ∀ v, Sends (fun _ => True) (k v) 0)
    (p : Endpoint L Bool X) (n : Nat) :
    let log := (connect a b p (checkedOffers pad check (groupOffers a b start q l k) n)).1
    (connect a b (.recv l fun v => (k v).bind (handleRequest b start check p n)) q).1 =
    (connect a b (.recv l fun v => (k v).bind (handleRequest b start check (followLog a b log) n)) q).1 := by
  induction q, l, k using groupOffers.induct a b start generalizing p n with
  | case1 t x q l k h s f eq ih =>
    have rd := only x
    rw [eq] at rd
    rw [groupOffers.eq_def]
    simp only [ite_eq_left h,eq]
    simpa [h.1,h.2,connect,ne,eq,bind] using
      ih (fun v => rd v) p n
  | case2 t x q l k h pair eq ih =>
    obtain ⟨v,w⟩ := pair
    rw [groupOffers.eq_def]
    simp only [ite_eq_left h,eq]
    simp [connect,h.1,h.2,ne,eq,bind,checkedOffers]
    by_cases ok : check n v w = true
    · cases p with
      | done => simp [ok,connect,followLog,handleRequest]
      | send => simp [ok,connect,followLog,handleRequest]
      | recv u f =>
        by_cases hu : u = b
        · simpa [ok,hu,ite_true,connect,ne,and_true,true_and,followLog,ite_eq_right ne.symm,handleRequest,
            List.cons.injEq] using ih reads (f v) (n+1)
        · simp [ok,hu,connect,ne,followLog,handleRequest]
    · cases p <;> simp [ok,connect,followLog,handleRequest]
  | case3 t x l k h eq s f ih =>
    rw [groupOffers.eq_def]
    simp only [ite_eq_left h,eq]
    simp [connect,h.1,h.2,ne,eq,bind,checkedOffers]
    cases p with
    | done => simp [connect,followLog,handleRequest]
    | recv => simp [connect,followLog,handleRequest]
    | send u v p =>
      by_cases good : u = b ∧ s = a
      · simpa [good.1,good.2,connect,ne,and_true,true_and,ite_true,followLog,handleRequest,List.cons.injEq]
          using ih (v,pad) reads p n
      · simp [connect,ne,good,handleRequest,followLog]
  | case4 t x q l k h eq no =>
    cases q with
    | recv => exact (no _ _ rfl).elim
    | _ => cases p <;> simp [connect,h.1,h.2,ne,eq,bind,handleRequest,groupOffers,checkedOffers,followLog]
  | case5 t x q l k h u v r eq =>
    have rd := only x
    rw [eq,Sends] at rd
    exact (Nat.lt_irrefl _ rd.1).elim
  | case6 t x q l k h => simp [connect,ne,h]
  | case7 q l k no =>
    cases q with
    | send => exact (no _ _ _ rfl).elim
    | _ => rfl

/-- Reconstruct the wire deliveries from the checked log. This is the
reader for replayView, including frames interrupted before validation. -/
def frameLog (width : Nat) (checkBit : Nat → Bool → List Bool → Bool)
    (q : Endpoint L Bool Y) (log : List (L × Bool)) :=
  (connect a b (checkChallenges b width checkBit (followLog a b log) 0) q).1

/-- A raw bit verifier can send malformed frames, stop mid-frame or
switch direction early. Its entire delivery log can be replayed using
only the checked inner log, with no access to prover state. -/
theorem checkChallenges_log (ne : a ≠ b) (width : Nat) (checkBit : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool Y) :
    let read := readRequest b width
    let peer := checkedOffers [] checkBit (groupOffers a b read q b read) 0
    let log := (connect a b p peer).1
    (connect a b (checkChallenges b width checkBit p 0) q).1 =
      frameLog a b width checkBit q log := by
  have reads : ∀ v, Sends (fun _ => True) (readRequest b width v) 0 := by
    intro v
    cases v with
    | false => exact fun _ => rfl
    | true => exact fun x => sends_receiveFixed b (fun w => some (x,w)) width
  exact checkChallenges_log_aux a b (readRequest b width) checkBit [] ne reads q b _ reads p 0


section
variable (cert : Nat → List Bool)

private theorem openChallenges_send (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool Y) (n : Nat) (v : Bool)
    (len : (cert n).length = size) :
    let read := readRequest b size
    runAgainst b a (openChallenges cert (.send a v q) n) (checkChallenges b size test p n) =
      runAgainst b a (openChallenges cert q (n+1)) (handleRequest b read test p n (some (v,cert n))) := by
  subst size
  dsimp only
  rw [openChallenges,checkChallenges,runAgainst,ite_eq_left ⟨ne.symm,rfl,rfl⟩,readRequest,bind,
    runAgainst,ite_eq_left ⟨ne.symm,rfl,rfl⟩,runAgainst_bind]
  have h := sendAll_receiveFixed ne.symm (cert n) (fun w => some (v,w))
    (handleRequest b (readRequest b (cert n).length) test p n)
  simp only [Bind.bind] at h
  rw [h]
  rfl

private theorem openChallenges_stopped (q : Endpoint L Bool (Option Y)) (n : Nat)
    (h : (fromInputs a q []).join = none) :
    (runAgainst b a (openChallenges cert q n) (.done ())).bind Prod.fst = none := by
  cases q with
  | done => exact h
  | _ => rfl

/-- Correct openings preserve the whole optional result, including
suspension. The final-input condition excludes success just after a send:
even a refused opening can finish crossing the wire. -/
theorem openChallenges_result (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool (Option Y)) (n : Nat) (xs : List Bool)
    (valid : ∀ i v, xs[i]? = some v →
      (cert (n+i)).length = size ∧ test (n+i) v (cert (n+i)) = true)
    (last : LastInput a (supply none q xs)) :
    let peer := supply none q xs
    (runAgainst b a (openChallenges cert peer n) (checkChallenges b size test p n)).bind Prod.fst =
      (runAgainst b a peer p).bind Prod.fst := by
  induction q generalizing xs p n with
  | done => rfl
  | recv l k ih =>
    by_cases eq : l = a
    · subst l
      cases p with
      | done | recv => simp [supply,openChallenges,checkChallenges,runAgainst,ne.symm,readRequest,bind,handleRequest]
      | send m v p =>
        by_cases em : m = b
        · subst m
          simpa [supply,openChallenges,checkChallenges,runAgainst,ne.symm,readRequest,bind,handleRequest] using
            ih v p n xs valid (last rfl v)
        · simp [supply,openChallenges,checkChallenges,runAgainst,ne.symm,em,readRequest,bind,handleRequest]
    · cases p <;> simp [supply,openChallenges,checkChallenges,runAgainst,eq]
  | send l x q ih =>
    cases xs with
    | nil => rfl
    | cons v vs =>
      by_cases eq : l = a
      · subst l
        have ok := valid 0 v rfl
        rw [Nat.add_zero] at ok
        obtain ⟨stop,tail⟩ := last rfl
        simp only [supply]
        rw [openChallenges_send a b cert ne size test p _ n v ok.1]
        cases p with
        | done | send => exact openChallenges_stopped a b cert _ _ stop
        | recv m k =>
          by_cases em : m = b
          · subst m
            have rest (i w) (h : vs[i]? = some w) := valid (i+1) w h
            simpa [runAgainst,ne.symm,handleRequest,ok.2,checkChallenges] using
              ih (k v) (n+1) vs (by simpa [Nat.add_assoc,Nat.add_comm 1] using rest) tail
          · simpa [handleRequest,em,runAgainst] using openChallenges_stopped a b cert _ (n+1) stop
      · cases p <;> simp [supply,openChallenges,checkChallenges,runAgainst,eq]

omit [DecidableEq L] in
theorem openChallenges_return (q : Endpoint L Bool Y) (n : Nat) (f : Y → Bool) :
    openChallenges cert (q >>= fun y => .done (f y)) n =
      (openChallenges cert q n >>= fun y => .done (f y)) := by
  induction q generalizing n with
  | done => rfl
  | recv l k ih => simp [openChallenges,Bind.bind,bind]; exact funext fun v => ih v n
  | send l x q ih =>
    change openChallenges cert (.send l x (q >>= fun y => .done (f y))) n = _
    rw [openChallenges,openChallenges,ih]
    simp only [Bind.bind,bind]
    exact congrArg (fun r => Endpoint.send l true (.send l x r))
      (bind_assoc (sendAll l (cert n)) (fun _ => openChallenges cert q (n+1)) (fun y => .done (f y))).symm

/-- Computing the verdict locally after reading preserves the same
equality. Missing replies and a negative verdict both count as failure. -/
theorem openChallenges_verdict (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool (Option Y)) (xs : List Bool)
    (valid : ∀ i v, xs[i]? = some v → (cert i).length = size ∧ test i v (cert i) = true)
    (last : LastInput a (supply none q xs)) (judge : Y → Bool) :
    let peer := supply none q xs >>= fun y => .done (y.any judge)
    (runAgainst b a (openChallenges cert peer 0) (checkChallenges b size test p 0)).any Prod.fst =
      (runAgainst b a peer p).any Prod.fst := by
  have h := openChallenges_result a b cert ne size test p q 0 xs (by simpa using valid) last
  dsimp only at h ⊢
  rw [openChallenges_return,runAgainst_bind,runAgainst_bind]
  have verdict {Z : Type} (r : Option (Option Y × Endpoint L Bool Z)) :
      (r.bind fun z => runAgainst b a (.done (z.1.any judge)) z.2).any Prod.fst =
        (r.bind Prod.fst).any judge := by cases r <;> rfl
  rw [verdict,verdict,h]


end
section
variable (opening : List Bool → List Bool)

/-- Run an arbitrary wire prover behind the public verifier template.
The opening function sees exactly the challenges delivered so far,
including the current bit. It has no access to the verifier tape. -/
def unframe : Endpoint L Bool Y → Endpoint L Bool X → List Bool → Endpoint L Bool Unit
  | .done _, _, _ => .done ()
  | .send l _ q, p, seen => .recv b fun x =>
    let prefixBits := seen ++ [x]
    match runAgainst b a (sendAll l (true :: x :: opening prefixBits)) p with
    | none => .done ()
    | some (_,r) => unframe q r prefixBits
  | .recv l k, p, seen =>
    match runAgainst b a (.send l false (.recv l fun v => .done v)) p with
    | none => .done ()
    | some (v,r) => .send b v (unframe (k v) r seen)

private theorem incoming_sendAll (ne : a ≠ b) (xs : List Bool) (p : Endpoint L Bool X) :
    incoming b a (sendAll a xs) p = [] := by
  induction xs generalizing p with
  | nil => cases p <;> rfl
  | cons x xs ih =>
    cases p with
    | recv l k =>
      by_cases h : l = b
      · simpa [incoming,sendAll,connect,h,ne.symm,sentValues] using ih (k x)
      · simp [incoming,sendAll,connect,h,sentValues]
    | _ => rfl

/-- One unframed prover reproduces every delivered reply, including
partial replies before a refusal, on every compatible challenge tape. -/
theorem incoming_openChallenges (ne : a ≠ b) (cert : Nat → List Bool)
    (q : Endpoint L Bool Y) (p : Endpoint L Bool X) (stop : Y)
    (xs seen : List Bool) (n : Nat)
    (causal : ∀ i, i < xs.length → cert (n+i) = opening (seen ++ xs.take (i+1))) :
    incoming b a (openChallenges cert (supply stop q xs) n) p =
      incoming b a (supply stop q xs) (unframe a b opening q p seen) := by
  induction q generalizing p xs seen n with
  | done => cases p <;> rfl
  | recv l k ih =>
    by_cases e : l = a
    · subst l
      cases p with
      | done | send => rfl
      | recv m f =>
        by_cases em : m = b
        · subst m
          cases h : f false with
          | done | recv => simp [incoming,supply,openChallenges,unframe,connect,runAgainst,ne.symm,h,sentValues]
          | send j v r =>
            by_cases ej : j = b
            · subst j
              simpa [incoming,supply,openChallenges,unframe,connect,runAgainst,ne.symm,h,sentValues] using
                ih v r xs seen n causal
            · simp [incoming,supply,openChallenges,unframe,connect,runAgainst,ne.symm,h,sentValues,ej]
        · simp [incoming,supply,openChallenges,unframe,connect,runAgainst,em,sentValues]
    · cases p <;> simp [incoming,supply,openChallenges,unframe,connect,runAgainst,e,sentValues]
  | send l x q ih =>
    cases xs with
    | nil => cases p <;> rfl
    | cons v vs =>
      by_cases e : l = a
      · subst l
        have first := causal 0 (by simp)
        simp at first
        have rest (i : Nat) (hi : i < vs.length) :
            cert (n+1+i) = opening ((seen ++ [v]) ++ vs.take (i+1)) := by
          simpa [Nat.add_assoc,Nat.add_comm 1] using causal (i+1) (by simpa)
        let msg := true :: v :: opening (seen ++ [v])
        have frame : openChallenges cert (supply stop (.send a x q) (v::vs)) n =
            (sendAll a msg >>= fun _ => openChallenges cert (supply stop q vs) (n+1)) := by
          rw [supply,openChallenges,first]
          rfl
        rw [frame]
        unfold incoming
        rw [connect_bind_log,sentValues,List.filterMap_append]
        have no := incoming_sendAll a b ne msg p
        unfold incoming sentValues at no
        rw [no,List.nil_append]
        simp only [supply,unframe,connect,and_true,ite_eq_left ne.symm,sentValues,List.filterMap_cons,
          ite_eq_right ne.symm]
        unfold msg
        cases h : runAgainst b a (sendAll a (true :: v :: opening (seen ++ [v]))) p with
        | none => cases supply stop q vs <;> rfl
        | some z => obtain ⟨u,r⟩ := z; exact ih r vs (seen ++ [v]) (n+1) rest
      · cases p <;> simp [incoming,supply,openChallenges,unframe,connect,e,sentValues]

end

private theorem fromInputs_sendAll (xs ys : List Bool) (q : Endpoint L Bool Y) :
    fromInputs a (sendAll a xs >>= fun _ => q) ys = fromInputs a q ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change fromInputs a (.send a x (sendAll a xs >>= fun _ => q)) ys = _
    rw [fromInputs,ite_eq_left rfl,ih]

theorem fromInputs_openChallenges (cert : Nat → List Bool) (q : Endpoint L Bool Y)
    (n : Nat) (xs : List Bool) :
    fromInputs a (openChallenges cert q n) xs = fromInputs a q xs := by
  induction q generalizing n xs with
  | done => rfl
  | recv l f ih =>
    cases xs <;> by_cases h : l = a <;> simp [openChallenges,fromInputs,h,ih]
  | send l x q ih =>
    by_cases h : l = a
    · subst l
      rw [openChallenges,fromInputs,ite_eq_left rfl,fromInputs,ite_eq_left rfl,fromInputs_sendAll,
        ih,fromInputs,ite_eq_left rfl]
    · simp [openChallenges,fromInputs,h]

theorem LastInput.openChallenges (cert : Nat → List Bool) {q : Endpoint L Bool (Option Y)}
    (last : LastInput a q) (n : Nat) : LastInput a (Endpoint.openChallenges cert q n) := by
  induction q generalizing n with
  | done => trivial
  | recv l f ih =>
    exact fun h => ⟨rfl,fun _ v => ih v (last h v) n⟩
  | send l x q ih =>
    rw [Endpoint.openChallenges,LastInput]
    intro h
    subst l
    obtain ⟨stop,tail⟩ := last rfl
    have k := LastInput.bind a (sendAll a (cert n)) (fun _ => Endpoint.openChallenges cert q (n+1))
      (fun _ => ⟨ih tail _,by rw [fromInputs_openChallenges,stop]⟩)
    exact ⟨by rw [fromInputs,ite_eq_left rfl]; exact k.2,fun _ => ⟨k.2,k.1⟩⟩

/-- The verdict can be read from the wire prover’s actual replies.
In particular an incomplete transfer cannot be replayed as a success. -/
theorem openChallenges_replay (ne : a ≠ b) (cert : Nat → List Bool)
    {q : Endpoint L Bool (Option Y)} (last : LastInput a q) (judge : Y → Bool)
    (n : Nat) (p : Endpoint L Bool X) :
    let peer := openChallenges cert (q >>= fun y => .done (y.any judge)) n
    (runAgainst b a peer p).any Prod.fst =
      (fromInputs a q (incoming b a peer p)).join.any judge := by
  dsimp only
  rw [openChallenges_return,← fromInputs_openChallenges a cert q n,LastInput.read ne.symm (last.openChallenges a cert n),
    runAgainst_bind]
  cases runAgainst b a (openChallenges cert q n) p <;> rfl

end Verity.Endpoint
