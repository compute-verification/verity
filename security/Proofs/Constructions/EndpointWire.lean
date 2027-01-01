module
public import Proofs.Constructions.EndpointGuess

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

end Verity.Endpoint
