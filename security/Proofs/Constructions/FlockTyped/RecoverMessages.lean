module
public import Proofs.Constructions.FlockTyped.BitView
public import Proofs.Constructions.EndpointPrefix

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds
variable {A : Type}

/-- Replay a message auditor on just the incoming bits. The auditor
itself supplies the challenges. A zero-length message can still cause
a state transition. -/
def rebuild : Endpoint Party Message Unit → List Nat → Message → List (Party × Message)
  | .done _, _, _ => []
  | .send _ d q, ns, bs => (verifier,d) :: rebuild q ns bs
  | .recv _ _, [], _ => []
  | .recv _ f, n :: ns, bs =>
    if n ≤ bs.length then (prover,bs.take n) :: rebuild (f (bs.take n)) ns (bs.drop n)
    else []

/-- Once we supply the outgoing bits, only the reply widths (including
refusals) can affect what the peer does next. -/
theorem supply_serve (f g : Nat → List Message → Option Message)
    (width : ∀ i xs ys, (f i xs).map List.length = (g i ys).map List.length)
    (ts : List Move) (i : Nat) (xs ys : List Message) (bs : Message) :
    supply none (sendFrames (serve f ts i xs) (drawWidths ts)) bs =
      supply none (sendFrames (serve g ts i ys) (drawWidths ts)) bs := by
  induction ts generalizing i xs ys bs with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      have same := width i xs ys
      rw [serve,serve]
      cases fx : f i xs <;> cases gy : g i ys <;> simp only [fx,gy,Option.map_none,
        Option.map_some,Option.some.injEq] at same
      · rfl
      · contradiction
      · contradiction
      · dsimp only
        rw [sendFrames,sendFrames,drawWidths]
        exact supply_sendAll_congr _ _ same (fun zs => ih _ _ _ zs) bs
    | draw n =>
      rw [serve,serve,drawWidths,sendFrames,sendFrames,
        (sends_receiveFixed verifier some n).supply_input,
        (sends_receiveFixed verifier some n).supply_input]
      congr 1
      funext m
      cases m with
      | none => rfl
      | some => exact ih _ _ _ _

private theorem payload_send (m : Message) (ys : List (Party × Bool)) :
    sentValues prover (m.map (Prod.mk prover) ++ ys) = m ++ sentValues prover ys := by
  induction m <;> simp_all [sentValues]

private theorem payload_draw (d : Message) (ys : List (Party × Bool)) :
    sentValues prover (d.map (Prod.mk verifier) ++ ys) = sentValues prover ys := by
  induction d <;> simp_all [sentValues,verifier_ne_prover]

private theorem rebuild_send (m : Message) (q : Message → Endpoint Party Message Unit)
    (ns : List Nat) (bs : Message) :
    rebuild (.recv prover q) (m.length :: ns) (m ++ bs) =
      (prover,m) :: rebuild (q m) ns bs := by
  simp [rebuild]

/-- A second bit auditor finishes buffering each reply before running
the original auditor. Its incoming bits suffice to recover even the
suffix that the original auditor may decline to read. -/
theorem rebuild_auditor (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message) (ns : List Nat)
    (width : ∀ i ys, (f (k+i) ys).map List.length = ns[i]?) :
    let audit := messageAuditor ts q
    let p := serve f ts k xs
    rebuild audit ns (sentValues prover (connect prover verifier (sendFrames p (drawWidths ts))
      (sendFrames audit ns)).1) = (connect prover verifier p audit).1 := by
  induction ts generalizing k xs ns q with
  | nil => rfl
  | cons t ts ih =>
    dsimp only
    cases t with
    | send =>
      rw [serve,messageAuditor]
      cases h : f k xs with
      | none =>
        have stop := width 0 xs
        rw [Nat.add_zero,h,Option.map_none] at stop
        cases ns with
        | nil => rfl
        | cons => contradiction
      | some m =>
        have len := width 0 xs
        rw [Nat.add_zero,h,Option.map_some] at len
        cases ns with
        | nil => contradiction
        | cons n ns =>
          have eq : m.length = n := Option.some.inj len
          subst n
          rw [sendFrames,sendFrames,connect_frame (Ne.symm verifier_ne_prover),payload_send,rebuild_send,connect,ite_eq_left (by decide)]
          have rest : ∀ i ys, (f (k+1+i) ys).map List.length = ns[i]? := by
            intro i ys
            rw [show k+1+i = k+(i+1) by omega,width,List.getElem?_cons_succ]
          dsimp only [drawWidths]
          cases runAgainst prover verifier (sendAll verifier m) q with
          | none => cases serve f ts (k+1) (xs ++ [m]) <;> rfl
          | some v =>
            obtain ⟨_,r⟩ := v
            exact congrArg ((prover,m) :: ·) (ih r _ _ ns rest)
    | draw n =>
      rw [serve,messageAuditor]
      cases h : runAgainst prover verifier (receiveFixed verifier some n) q with
      | none => rfl
      | some v =>
        obtain ⟨_|d,r⟩ := v
        · rfl
        obtain ⟨xs,widthD,eq⟩ := receiveFixed_result n q _ h
        have len : d.length = n := (Option.some.inj eq) ▸ widthD
        rw [drawWidths,sendFrames,sendFrames,← len,connect_swap_log prover verifier,
          connect_frame verifier_ne_prover,connect_swap_log verifier prover,payload_draw,rebuild,connect,
          ite_eq_left (by decide)]
        exact congrArg ((verifier,d) :: ·) (ih r _ _ ns width)

end Constructions.FlockTyped.Phase
