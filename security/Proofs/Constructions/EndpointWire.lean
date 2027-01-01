module
public import Proofs.Constructions.EndpointGuess
public import Proofs.Constructions.EndpointInput

/-! Framing for checked challenges. The verifier requests one reply with
a zero, or sends a one, a challenge bit and a fixed-width opening. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L W X Y : Type} [DecidableEq L] (a b : L)

def readOffer (width : Nat) : Bool → Endpoint L Bool (Option (Bool × List Bool))
  | false => .done none
  | true => .recv b fun v => receiveFixed b (fun w => some (v,w)) width

variable (start : Bool → Endpoint L Bool (Option (Bool × W)))
  (check : Nat → Bool → W → Bool)

def respond : Endpoint L Bool X → Nat → Option (Bool × W) → Endpoint L Bool Unit
  | .send l x p, n, none => .send l x (.recv b fun v => (start v).bind (respond p n))
  | .recv l k, n, some (x,w) =>
    if l = b ∧ check n x w then .recv b fun v => (start v).bind (respond (k x) (n+1))
    else .done ()
  | _, _, _ => .done ()

/-- Always read a request before inspecting the prover. Even a finished
prover can buffer one last request, without releasing another reply. -/
def serve (p : Endpoint L Bool X) (n : Nat) : Endpoint L Bool Unit :=
  .recv b fun v => (start v).bind (respond b start check p n)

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

private theorem serve_log_aux (pad : W) (ne : a ≠ b)
    (reads : ∀ v, Sends (fun _ => True) (start v) 0)
    (q : Endpoint L Bool Y) (l : L) (k : Bool → Endpoint L Bool (Option (Bool × W)))
    (only : ∀ v, Sends (fun _ => True) (k v) 0)
    (p : Endpoint L Bool X) (n : Nat) :
    let log := (connect a b p (checkedOffers pad check (groupOffers a b start q l k) n)).1
    (connect a b (.recv l fun v => (k v).bind (respond b start check p n)) q).1 =
    (connect a b (.recv l fun v => (k v).bind (respond b start check (followLog a b log) n)) q).1 := by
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
      | done => simp [ok,connect,followLog,respond]
      | send => simp [ok,connect,followLog,respond]
      | recv u f =>
        by_cases hu : u = b
        · simpa [ok,hu,ite_true,connect,ne,and_true,true_and,followLog,ite_eq_right ne.symm,respond,
            List.cons.injEq] using ih reads (f v) (n+1)
        · simp [ok,hu,connect,ne,followLog,respond]
    · cases p <;> simp [ok,connect,followLog,respond]
  | case3 t x l k h eq s f ih =>
    rw [groupOffers.eq_def]
    simp only [ite_eq_left h,eq]
    simp [connect,h.1,h.2,ne,eq,bind,checkedOffers]
    cases p with
    | done => simp [connect,followLog,respond]
    | recv => simp [connect,followLog,respond]
    | send u v p =>
      by_cases good : u = b ∧ s = a
      · simpa [good.1,good.2,connect,ne,and_true,true_and,ite_true,followLog,respond,List.cons.injEq]
          using ih (v,pad) reads p n
      · simp [connect,ne,good,respond,followLog]
  | case4 t x q l k h eq no =>
    cases q with
    | recv => exact (no _ _ rfl).elim
    | _ => cases p <;> simp [connect,h.1,h.2,ne,eq,bind,respond,groupOffers,checkedOffers,followLog]
  | case5 t x q l k h u v r eq =>
    have rd := only x
    rw [eq,Sends] at rd
    exact (Nat.lt_irrefl _ rd.1).elim
  | case6 t x q l k h => simp [connect,ne,h]
  | case7 q l k no =>
    cases q with
    | send => exact (no _ _ _ rfl).elim
    | _ => rfl

/-- A raw bit verifier can send malformed frames, stop mid-frame or
switch direction early. Its entire delivery log can be replayed using
only the checked inner log, with no access to prover state. -/
theorem serve_log (ne : a ≠ b) (width : Nat) (checkBit : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool Y) :
    let read := readOffer b width
    let peer := checkedOffers [] checkBit (groupOffers a b read q b read) 0
    let log := (connect a b p peer).1
    (connect a b (serve b read checkBit p 0) q).1 =
      (connect a b (serve b read checkBit (followLog a b log) 0) q).1 := by
  have reads : ∀ v, Sends (fun _ => True) (readOffer b width v) 0 := by
    intro v
    cases v with
    | false => exact fun _ => rfl
    | true => exact fun x => sends_receiveFixed b (fun w => some (x,w)) width
  exact serve_log_aux a b (readOffer b width) checkBit [] ne reads q b _ reads p 0


section
variable (cert : Nat → List Bool)

/-- Frame each challenge with its opening. A receive requests one bit.
The verifier returns locally as soon as its original endpoint returns. -/
def ask : Endpoint L Bool Y → Nat → Endpoint L Bool Y
  | .done y, _ => .done y
  | .recv l f, n => .send l false (.recv l fun x => ask (f x) n)
  | .send l x q, n => .send l true (.send l x
      (sendAll l (cert n) >>= fun _ => ask q (n+1)))

private theorem ask_send (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool Y) (n : Nat) (v : Bool)
    (len : (cert n).length = size) :
    let read := readOffer b size
    runAgainst b a (ask cert (.send a v q) n) (serve b read test p n) =
      runAgainst b a (ask cert q (n+1)) (respond b read test p n (some (v,cert n))) := by
  subst size
  dsimp only
  rw [ask,serve,runAgainst,ite_eq_left ⟨ne.symm,rfl,rfl⟩,readOffer,bind,
    runAgainst,ite_eq_left ⟨ne.symm,rfl,rfl⟩,runAgainst_bind]
  have h := sendAll_receiveFixed ne.symm (cert n) (fun w => some (v,w))
    (respond b (readOffer b (cert n).length) test p n)
  simp only [Bind.bind] at h
  rw [h]
  rfl

private theorem ask_stopped (q : Endpoint L Bool (Option Y)) (n : Nat)
    (h : (fromInputs a q []).join = none) :
    (runAgainst b a (ask cert q n) (.done ())).bind Prod.fst = none := by
  cases q with
  | done => exact h
  | _ => rfl

/-- Correct openings preserve the whole optional result, including
suspension. The final-input condition excludes success just after a send:
even a refused opening can finish crossing the wire. -/
theorem ask_serve (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool (Option Y)) (n : Nat) (xs : List Bool)
    (valid : ∀ i v, xs[i]? = some v →
      (cert (n+i)).length = size ∧ test (n+i) v (cert (n+i)) = true)
    (last : LastInput a (supply none q xs)) :
    let peer := supply none q xs
    (runAgainst b a (ask cert peer n) (serve b (readOffer b size) test p n)).bind Prod.fst =
      (runAgainst b a peer p).bind Prod.fst := by
  induction q generalizing xs p n with
  | done => rfl
  | recv l k ih =>
    by_cases eq : l = a
    · subst l
      cases p with
      | done | recv => simp [supply,ask,serve,runAgainst,ne.symm,readOffer,bind,respond]
      | send m v p =>
        by_cases em : m = b
        · subst m
          simpa [supply,ask,serve,runAgainst,ne.symm,readOffer,bind,respond] using
            ih v p n xs valid (last rfl v)
        · simp [supply,ask,serve,runAgainst,ne.symm,em,readOffer,bind,respond]
    · cases p <;> simp [supply,ask,serve,runAgainst,eq]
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
        rw [ask_send a b cert ne size test p _ n v ok.1]
        cases p with
        | done | send => exact ask_stopped a b cert _ _ stop
        | recv m k =>
          by_cases em : m = b
          · subst m
            have rest (i w) (h : vs[i]? = some w) := valid (i+1) w h
            simpa [runAgainst,ne.symm,respond,ok.2,serve] using
              ih (k v) (n+1) vs (by simpa [Nat.add_assoc,Nat.add_comm 1] using rest) tail
          · simpa [respond,em,runAgainst] using ask_stopped a b cert _ (n+1) stop
      · cases p <;> simp [supply,ask,serve,runAgainst,eq]

omit [DecidableEq L] in
private theorem ask_return (q : Endpoint L Bool Y) (n : Nat) (f : Y → Bool) :
    ask cert (q >>= fun y => .done (f y)) n =
      (ask cert q n >>= fun y => .done (f y)) := by
  induction q generalizing n with
  | done => rfl
  | recv l k ih => simp [ask,Bind.bind,bind]; exact funext fun v => ih v n
  | send l x q ih =>
    change ask cert (.send l x (q >>= fun y => .done (f y))) n = _
    rw [ask,ask,ih]
    simp only [Bind.bind,bind]
    exact congrArg (fun r => Endpoint.send l true (.send l x r))
      (bind_assoc (sendAll l (cert n)) (fun _ => ask cert q (n+1)) (fun y => .done (f y))).symm

/-- Computing the verdict locally after reading preserves the same
equality. Missing replies and a negative verdict both count as failure. -/
theorem ask_verdict (ne : a ≠ b) (size : Nat) (test : Nat → Bool → List Bool → Bool)
    (p : Endpoint L Bool X) (q : Endpoint L Bool (Option Y)) (xs : List Bool)
    (valid : ∀ i v, xs[i]? = some v → (cert i).length = size ∧ test i v (cert i) = true)
    (last : LastInput a (supply none q xs)) (judge : Y → Bool) :
    let peer := supply none q xs >>= fun y => .done (y.any judge)
    (runAgainst b a (ask cert peer 0) (serve b (readOffer b size) test p 0)).any Prod.fst =
      (runAgainst b a peer p).any Prod.fst := by
  have h := ask_serve a b cert ne size test p q 0 xs (by simpa using valid) last
  dsimp only at h ⊢
  rw [ask_return,runAgainst_bind,runAgainst_bind]
  have verdict {Z : Type} (r : Option (Option Y × Endpoint L Bool Z)) :
      (r.bind fun z => runAgainst b a (.done (z.1.any judge)) z.2).any Prod.fst =
        (r.bind Prod.fst).any judge := by cases r <;> rfl
  rw [verdict,verdict,h]


end
end Verity.Endpoint
