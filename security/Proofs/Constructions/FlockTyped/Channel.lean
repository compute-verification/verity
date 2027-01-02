module

public import constructions.FlockTyped.Channel
public import Proofs.Constructions.FlockTyped.HonestRun
public import Proofs.Constructions.FlockTyped.PhaseLaw

/-! Any fixed peer on the message channel is one prover across all
challenges. The peer need not follow the schedule. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds Rounds.Execution Common
variable {A : Type}

/-- Fix a request before any challenge. At a draw the endpoint supplies
the actual value. The placeholder can also specify the width of a frame. -/
def blankRequest {V : Type} (ts : List Move) (sample : V) :=
  request ts (List.replicate (drawCount ts) sample)

theorem send_replies (ts : List Move) (p : Endpoint Party Message A) (ds : List Message) :
    replies (.send :: ts) p ds =
      match p with
      | .send l m q => if l = verifier then m :: replies ts q ds else []
      | _ => [] := by
  cases p with
  | send l m q =>
    by_cases h : l = verifier <;>
      simp [replies,Endpoint.sentValues,request,Endpoint.connect,h,Ne.symm verifier_ne_prover]
  | done | recv => rfl

theorem draw_replies (n : Nat) (ts : List Move) (p : Endpoint Party Message A)
    (d : Message) (ds : List Message) :
    replies (.draw n :: ts) p (d :: ds) =
      match p with
      | .recv l q => if l = verifier then replies ts (q d) ds else []
      | _ => [] := by
  cases p with
  | recv l q =>
    by_cases h : l = verifier <;>
      simp [replies,Endpoint.sentValues,request,Endpoint.connect,h,Ne.symm verifier_ne_prover,verifier_ne_prover]
  | done | send => rfl

theorem no_challenge (n : Nat) (ts : List Move) (p : Endpoint Party Message A) :
    replies (.draw n :: ts) p [] = [] := by cases p <;> rfl

theorem replies_length (ts : List Move) (p : Endpoint Party Message A) (ds : List Message) :
    (replies ts p ds).length ≤ sendCount ts := by
  induction ts generalizing p ds with
  | nil => cases p <;> exact Nat.le_refl 0
  | cons t ts ih =>
    cases t with
    | send =>
      rw [send_replies,sendCount_send]
      split
      · split
        · exact Nat.succ_le_succ (ih _ _)
        · exact Nat.zero_le _
      · exact Nat.zero_le _
    | draw n =>
      rw [sendCount_draw]
      cases ds with
      | nil => rw [no_challenge]; exact Nat.zero_le _
      | cons d ds =>
        rw [draw_replies]
        split
        · split
          · exact ih _ _
          · exact Nat.zero_le _
        · exact Nat.zero_le _

/-- Replaying only the challenges available at a send recovers its
message, including absence after a failed rendezvous. -/
theorem reply_prefix (a b : List Move) (p : Endpoint Party Message A) (ds : List Message) :
    (replies (a ++ .send :: b) p (ds.take (drawCount a)))[sendCount a]? =
      (replies (a ++ .send :: b) p ds)[sendCount a]? := by
  induction a generalizing p ds with
  | nil =>
    simp only [List.nil_append,send_replies]
    cases p with
    | send l m q => by_cases h : l = verifier <;> simp [h,sendCount]
    | done | recv => rfl
  | cons t a ih =>
    cases t with
    | send =>
      simp only [List.cons_append,send_replies,sendCount_send,drawCount_send]
      cases p with
      | send l m q => by_cases h : l = verifier <;> simp [h,ih]
      | done | recv => rfl
    | draw n =>
      cases ds with
      | nil => simp
      | cons d ds =>
        simp only [List.cons_append,drawCount_draw,sendCount_draw,List.take_succ_cons,draw_replies]
        cases p with
        | recv l q => by_cases h : l = verifier <;> simp [h,ih]
        | done | send => rfl

/-- One prover for the peer, fixed before the verifier draws. -/
def strategy (ts : List Move) (p : Endpoint Party Message A) : Strategy :=
  Strategy.turns fun k xs => (replies ts p (split ts xs.tail).2)[k]?

theorem parsed {R : Type} (f : Nat → List Message → Option Message)
    (ts : List Move) (ms ds : List Message) (reader : Replies R) (takes : Takes reader (sendCount ts))
    (bound : ms.length ≤ sendCount ts) (hd : ds.length = drawCount ts)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits)
    (answer : ∀ a b, ts = a ++ .send :: b → sendCount a ≤ ms.length →
      f (sendCount a) ([] :: weave a ms ds) = ms[sendCount a]?) :
    ((chainMessages ts (Strategy.turns f) ds).mapM id).bind (fun xs => reader.all (split ts xs).1) =
      reader.all ms := by
  by_cases full : ms.length = sendCount ts
  · have run := (chain_weave f ts ms ds (Nat.le_of_eq full.symm) (Nat.le_of_eq hd.symm)
      (fun a b e => answer a b e (by rw [full,e,sendCount_append]; omega))
      sized ts [] [] rfl (by simp [said,weave]) (by simp [Execution.delivered]; rfl)).1
    change chainMessages ts (Strategy.turns f) ds = _ at run
    rw [run,mapM_map_some,Option.bind_some,split_weave _ _ _ full hd]
  · have short : ms.length < sendCount ts := Nat.lt_of_le_of_ne bound full
    obtain ⟨a,b,e,n⟩ := exists_send ts ms.length short
    have miss := chain_stop f ms ds a b (Nat.le_of_eq n) (by rw [hd,e,drawCount_append]; omega)
      (fun u v hu => answer u (v ++ .send :: b) (by rw [e,hu]; simp)
        (by rw [← n,hu,sendCount_append]; omega))
      (fun u v bits hu => sized u (v ++ .send :: b) bits (by rw [e,hu]; simp))
      (by rw [answer a b e (Nat.le_of_eq n),n,List.getElem?_eq_none (Nat.le_refl _)])
    rw [← e] at miss
    have failed : (chainMessages ts (Strategy.turns f) ds).mapM id = none := by
      cases h : (chainMessages ts (Strategy.turns f) ds).mapM id with
      | none => rfl
      | some xs => rw [eq_map_some h] at miss; simp at miss
    rw [failed,Option.bind_none]
    unfold Replies.all
    split
    · next h => exact False.elim (Nat.not_le.mpr short (takes _ _ _ h).1)
    · rfl

/-- A missing message and a malformed message both reject. No hypothesis
on the peer or on whether its messages are canonical is required. -/
theorem strategy_replies {R : Type} (ts : List Move) (p : Endpoint Party Message A)
    (ds : List Message) (reader : Replies R) (takes : Takes reader (sendCount ts))
    (hd : ds.length = drawCount ts)
    (sized : ∀ a b bits, ts = a ++ .draw bits :: b → (ds[drawCount a]?).map List.length = some bits) :
    ((chainMessages ts (strategy ts p) ds).mapM id).bind (fun xs => reader.all (split ts xs).1) =
      reader.all (replies ts p ds) := by
  let ms := replies ts p ds
  let f := fun (k : Nat) (xs : List Message) => (replies ts p (split ts xs.tail).2)[k]?
  have answer (a b : List Move) (e : ts = a ++ .send :: b) (h : sendCount a ≤ ms.length) :
      f (sendCount a) ([] :: weave a ms ds) = ms[sendCount a]? := by
    have le : drawCount a ≤ ds.length := by rw [hd,e,drawCount_append]; omega
    unfold f
    rw [List.tail_cons,e,split_weave_prefix _ _ _ _ h le]
    exact e ▸ reply_prefix a b p ds
  exact parsed f ts ms ds reader takes (replies_length ts p ds) hd sized answer

/-- One peer works across the entire phase, with only the challenge
codec and challenge shape constrained. -/
theorem strategy_exchange {R C : Type} (phase : Phase R C) (p : Endpoint Party Message A)
    (c : C) (back : phase.Backs False) (fit : phase.Fits c) :
    ((chainMessages phase.turns (strategy phase.turns p) (phase.draws c)).mapM id).bind
      (fun xs => phase.reply.all (split phase.turns xs).1) = phase.exchange p c :=
  strategy_replies _ p _ _ phase.takes (phase.length_draws c fit) (widths_at (phase.widths back c fit))

end Constructions.FlockTyped.Phase
