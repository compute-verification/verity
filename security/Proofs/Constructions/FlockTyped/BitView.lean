module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Core.Game.StatClose
public import security.Proofs.Transmission

@[expose] public section
set_option autoImplicit false

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds Rounds.Execution Common
variable {A : Type}

/-- Run a bit auditor behind a whole-message interface. It sees each
reply one bit at a time. It releases a challenge to the message prover
only if it has supplied every bit. -/
def messageAuditor : List Move → Endpoint Party Bool A → Endpoint Party Message Unit
  | [], _ => .done ()
  | .send :: ts, q => .recv prover fun m =>
    match runAgainst prover verifier (sendAll verifier m) q with
    | some (_,r) => messageAuditor ts r
    | none => .done ()
  | .draw n :: ts, q =>
    match runAgainst prover verifier (receiveFixed verifier some n) q with
    | some (some d,r) => .send prover d (messageAuditor ts r)
    | _ => .done ()

/-- The whole replies are independent of how consecutive challenge
bits are grouped. The peer may stop in either direction. -/
theorem offered_request (reply : Nat → Message → Option Message)
    (all ts : List Move) (ds xs : List Message) (bs : Message) (i : Nat)
    (q : Endpoint Party Bool A)
    (widths : ds.map List.length = drawWidths ts)
    (past : ∀ ys, (split all (xs ++ ys)).2.flatten = bs ++ (split ts ys).2.flatten) :
    offered prover verifier reply (request ts ds) q i bs =
      sentValues prover (connect prover verifier
        (serve (fun j ms => reply j (split all ms.tail).2.flatten) ts i ([] :: xs)) (messageAuditor ts q)).1 := by
  induction ts generalizing ds xs bs i q with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      have now : (split all xs).2.flatten = bs := by simpa [split] using past []
      simp only [request,offered,serve,List.tail_cons,now,messageAuditor]
      cases reply i bs with
      | none => rfl
      | some m =>
        simp only [connect,sentValues]
        cases runAgainst prover verifier (sendAll verifier m) q with
        | none => cases serve _ ts (i+1) ([] :: xs ++ [m]) <;> rfl
        | some pair =>
          obtain ⟨_,r⟩ := pair
          refine congrArg (m :: ·) (ih ds (xs ++ [m]) bs (i+1) r widths ?_)
          intro ys
          simpa only [List.append_assoc,List.singleton_append,split] using past (m :: ys)
    | draw n =>
      cases ds with
      | nil => contradiction
      | cons d ds =>
        simp only [List.map_cons,drawWidths,List.cons.injEq] at widths
        simp only [request,offered,serve,widths.1,messageAuditor]
        cases runAgainst prover verifier (receiveFixed verifier some n) q with
        | none => rfl
        | some pair =>
          obtain ⟨_|m,r⟩ := pair
          · rfl
          rw [connect,ite_eq_left (by decide)]
          simp only [sentValues,List.filterMap_cons,ite_eq_right verifier_ne_prover]
          refine ih ds (xs ++ [m]) (bs ++ m) i r widths.2 ?_
          intro ys
          simpa only [List.append_assoc,List.singleton_append,split,List.flatten_cons] using past (m :: ys)

/-- A recorded answer can be longer than the part consumed by the bit auditor.
Running that auditor again determines precisely the delivered prefix. -/
def bitView (ts : List Move) (q : Endpoint Party Bool A) (log : List (Party × Message)) :=
  let answers := sentValues prover log
  (connect prover verifier (sendFrames (serve (fun i _ => answers[i]?) ts 0 [[]]) (drawWidths ts)) q).1

private theorem replay_log (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message)
    (g : Nat → List Message → Option Message) (j : Nat) (ys : List Message)
    {B : Type} (r : Endpoint Party Message B)
    (pre : (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 <+:
      (connect prover verifier (serve f ts k xs) r).1)
    (recorded : ∀ i zs, g (j+i) zs = (sentValues prover
      (connect prover verifier (serve f ts k xs) r).1)[i]?) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      (connect prover verifier (sendFrames (serve g ts j ys) (drawWidths ts)) q).1 := by
  induction ts generalizing q k xs j ys r with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [serve,messageAuditor] at pre
      rw [serve] at recorded
      rw [serve,serve]
      cases h : f k xs with
      | none =>
        have stop := recorded 0 ys
        rw [Nat.add_zero,h] at stop
        rw [stop]
        cases r <;> rfl
      | some m =>
        rw [h,connect,ite_eq_left (by decide)] at pre
        cases r with
        | done | send => simp [connect] at pre
        | recv l r =>
          rw [connect] at pre
          by_cases ok : l = prover
          · subst l
            rw [ite_eq_left (by decide)] at pre
            rw [h,connect,ite_eq_left (by decide)] at recorded
            simp only [sentValues,List.filterMap_cons,ite_true] at recorded
            have now := recorded 0 ys
            rw [Nat.add_zero,List.getElem?_cons_zero] at now
            rw [now,drawWidths,sendFrames,sendFrames,connect_bind_log,connect_bind_log]
            cases step : runAgainst prover verifier (sendAll verifier m) q with
            | none => rfl
            | some v =>
              obtain ⟨_,next⟩ := v
              rw [step] at pre
              refine congrArg (_ ++ ·) (ih next _ _ _ _ (r m) (List.cons_prefix_cons.mp pre).2 ?_)
              intro i zs
              have tail := recorded (i+1) zs
              rw [List.getElem?_cons_succ] at tail
              rw [Nat.add_assoc,Nat.add_comm 1]
              exact tail
          · simp [ok] at pre
    | draw n =>
      rw [serve,messageAuditor] at pre
      rw [serve,serve,drawWidths,sendFrames,sendFrames,connect_bind_log,connect_bind_log]
      cases step : runAgainst prover verifier (receiveFixed verifier some n) q with
      | none => rfl
      | some v =>
        obtain ⟨_|d,next⟩ := v
        · rfl
        rw [step,connect,ite_eq_left (by decide)] at pre
        cases r with
        | done | recv => simp [connect] at pre
        | send l w r =>
          rw [connect] at pre
          by_cases ok : l = prover
          · subst l
            rw [ite_eq_left (by decide)] at pre
            obtain ⟨same,tail⟩ := List.cons_prefix_cons.mp pre
            cases Prod.mk.inj same |>.2
            rw [serve,connect,ite_eq_left (by decide)] at recorded
            simp only [sentValues,List.filterMap_cons,ite_eq_right verifier_ne_prover] at recorded
            exact congrArg (_ ++ ·) (ih next _ _ _ _ r tail recorded)
          · simp [ok] at pre

/-- A message transcript can include more replies than the bit auditor
read. The replay consumes exactly the delivered prefix. -/
theorem bitView_of_prefix {B : Type} (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message)
    (r : Endpoint Party Message B)
    (pre : (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 <+:
      (connect prover verifier (serve f ts k xs) r).1) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      bitView ts q (connect prover verifier (serve f ts k xs) r).1 := by
  unfold bitView
  exact replay_log ts q f k xs _ _ _ _ pre (fun i _ => by rw [Nat.zero_add])

theorem bitView_eq (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      bitView ts q (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 :=
  bitView_of_prefix ts q f k xs _ (List.prefix_refl _)

/-- When the challenge bits actually delivered form a prefix of the
fixed vector, every message seen by the bit auditor's proxy is part of
the exchange at that vector. A refused challenge can be partially delivered. -/
theorem messageAuditor_prefix (ts : List Move) (ds : List Message) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message)
    (widths : ds.map List.length = drawWidths ts)
    (pre : sentValues verifier (connect prover verifier
      (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 <+: ds.flatten) :
    (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 <+:
      (connect prover verifier (serve f ts k xs) (request ts ds)).1 := by
  induction ts generalizing ds q k xs with
  | nil => exact List.nil_prefix
  | cons t ts ih =>
    cases t with
    | send =>
      rw [serve,messageAuditor,request]
      cases h : f k xs with
      | none => exact List.nil_prefix
      | some m =>
        rw [connect,ite_eq_left (by decide),connect,ite_eq_left (by decide)]
        refine List.cons_prefix_cons.mpr ⟨rfl,?_⟩
        cases step : runAgainst prover verifier (sendAll verifier m) q with
        | none => cases serve f ts (k+1) (xs ++ [m]) <;> exact List.nil_prefix
        | some pair =>
          obtain ⟨_,r⟩ := pair
          rw [serve,h,drawWidths,sendFrames,connect_bind_log,step,sendAll_log m q r step,
            sentValues_frame,ite_eq_right verifier_ne_prover.symm,List.nil_append] at pre
          exact ih ds r _ _ widths pre
    | draw n =>
      cases ds with
      | nil => contradiction
      | cons d ds =>
        simp only [List.map_cons,drawWidths,List.cons.injEq] at widths
        rw [serve,messageAuditor,request]
        cases step : runAgainst prover verifier (receiveFixed verifier some n) q with
        | none => exact List.nil_prefix
        | some pair =>
          obtain ⟨_|m,r⟩ := pair
          · exact List.nil_prefix
          obtain ⟨u,len,h,log⟩ := receiveFixed_log n q _ step
          cases Option.some.inj h
          rw [serve,drawWidths,sendFrames,connect_bind_log,step,log,sentValues_frame,
            ite_eq_left rfl,List.flatten_cons] at pre
          obtain ⟨tail,eq⟩ := pre
          rw [List.append_assoc] at eq
          have same : d = m := List.append_inj_left eq.symm (widths.1.trans len.symm)
          subst d
          rw [connect,ite_eq_left (by decide),connect,ite_eq_left (by decide)]
          exact List.cons_prefix_cons.mpr ⟨rfl,ih ds r _ _ widths.2 ⟨tail,List.append_cancel_left eq⟩⟩

open Game
open scoped ENNReal

/-- Any joint simulation of the message auditor's tape and transcript
gives the same statistical error for the adaptive bit auditor. The
postprocessing uses only the auditor and the public schedule. -/
theorem bit_private {Ω T : Type} {ts : List Move}
    (q : T → Endpoint Party Bool A) (tape : Ω → T)
    (f : Ω → Nat → List Message → Option Message)
    {real : PMF Ω} {sim : PMF (T × List (Party × Message))} {ε : ℝ≥0∞}
    (close : StatClose ε (real.map fun ω =>
      (tape ω, (connect prover verifier (serve (f ω) ts 0 [[]])
        (messageAuditor ts (q (tape ω)))).1)) sim) :
    StatClose ε (real.map fun ω =>
      (tape ω, (connect prover verifier (sendFrames (serve (f ω) ts 0 [[]]) (drawWidths ts))
        (q (tape ω))).1))
      (sim.map fun x => (x.1, bitView ts (q x.1) x.2)) := by
  have h := close.map fun x => (x.1, bitView ts (q x.1) x.2)
  rw [PMF.map_comp] at h
  simp only [bitView_eq]
  exact h

end Constructions.FlockTyped.Phase
