import security.Proofs.Examples.Link
import security.Proofs.Examples.Sampling

namespace Verity.Example
open Party Salted
variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)

/-- Only the sampler's own messages determine the index. -/
def picked (t : Transcript commit child) : Fin 4 :=
  let q := SPOT.messages (Period.messages t).audit
  index (q.group 0) (q.member 0)

section
variable (sends : ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (s : Bool) (i j : Fin 4)

/-- Hold the send functions and salt fixed. Remaining inputs are the
    proof coins, reported frames and local clocks for this play. -/
def sample (later : Bits (Schedule.challengeBits child.order) × Bits (13*k) × Memory.Clocks) :=
  let (coins,frames,time) := later
  observe commit child sends (choices s i coins) frames time

variable (u v : Bits (Schedule.challengeBits child.order) × Bits (13*k) × Memory.Clocks)

/-- The two verifier coins determine the sample even for arbitrary senders. -/
theorem picked_play :
    picked commit child (sample commit child sends s i u) = i := by
  change index (decide (i.val ≥ 2)) (i.val % 2 == 1) = i
  revert i
  decide

/-- The declaration cannot depend on either sample bit. The two internal
    commitments may depend on the group and cannot see the member. -/
theorem before_sample :
    let a := Period.messages (sample commit child sends s i u)
    let b := Period.messages (sample commit child sends s j v)
    a.declaration = b.declaration ∧
      ((SPOT.messages a.audit).group = (SPOT.messages b.audit).group →
       (SPOT.messages a.audit).commitment = (SPOT.messages b.audit).commitment) := by
  intro a b
  let announce := fun salt : Bits 1 => (salt,((sends .prover).1.2 salt rfl ()).get)
  have prior : a.declaration = b.declaration := by
    refine congrArg announce (show a.declaration.1 = b.declaration.1 from ?_)
    funext n
    obtain rfl : n = 0 := Subsingleton.elim ..
    rfl
  refine ⟨prior,fun group => ?_⟩
  -- Reduce this one send and discard projections introduced by composition.
  -- Its only variable arguments are the prior messages and the group.
  apply congrArg Message.get
  conv => lhs; whnf
  conv => rhs; whnf
  dsimp only
  apply congrFun
  apply congrFun
  try apply congrArg Prod.fst
  apply congr
  · repeat first | apply congrArg Prod.fst | apply congrArg Prod.snd
    exact congrArg (sends .prover).2 (show _ from prior)
  · exact group
end

def frames (t : Transcript commit child) : Bits (13*k) := (Period.messages t).network

/-- Two independent obligations on this run. Early commitments fix the
    trace bits, and the child proves the statement derived on this path. -/
def supports (d : Declaration k) (t : Transcript commit child) (τ : Bits 19) : Prop :=
  let q := SPOT.messages (Period.messages t).audit
  fixed commit d τ ∧ establishes child.verify (hasWitness (relation commit)) (derive d q.group q.commitment q.member) q.proof

/-- These decisions all concern this invocation and its one declaration.
    Resource lower bounds need independent measurement assumptions. -/
def decisions (d : Declaration k) (t : Transcript commit child) : Prop :=
  let m := Period.messages t
  validProducts paths d = true ∧
    (Memory.storage (Net := Bits (13*k)) 2).verify () m.storage = true ∧
    (Memory.bandwidth (Net := Bits (13*k))).verify () m.bandwidth = true

/-- Every selected product uses the common left input. A supported sample
    provides an opening of that input even if its producer was unsampled. -/
theorem readPeriod (reg : Option (Bits k)) (t : Transcript commit child)
    (ok : (system commit child 2).verify (reg,()) t = true) :
    ∃ d, (system commit child 2).result verifier (reg,()) t = some d ∧
      reg = some d.left ∧ decisions commit child d t ∧
      Traffic.check slots k d.sent (frames commit child t) = true ∧
      ∀ τ, supports commit child d t τ →
        (∃ u, (commit u).get = d.left) ∧ ¬ M τ (picked commit child t) := by
  obtain ⟨d,dec,regEq,work,sel,store,band,net⟩ := outcome commit child 2 paths reg t ok
  refine ⟨d,dec,regEq,⟨work,store,band⟩,net,?_⟩
  intro τ support
  let q := SPOT.messages (Period.messages t).audit
  obtain ⟨z,hz⟩ := sel support.2
  refine ⟨?_,(forced commit d τ support.1 q.group q.member q.commitment z hz).2⟩
  obtain ⟨st,eq,h⟩ := hz
  have opens := (checked commit st z h).1
  cases Option.some.inj eq
  exact ⟨z 0,opens 0⟩

/-- An opened input agrees with its producer even when that producer
    was never sampled. No correctness of the produced bit follows. -/
theorem shared {d e : Declaration k} {τ σ : Bits 19} (j : Fin 4)
    (old : fixed commit d τ) (new : fixed commit e σ)
    (eq : e.left = resultCommitment d.sent j) (opened : ∃ u, (commit u).get = e.left) :
    σ 0 = τ (resultGate j) := by
  obtain ⟨u,opens⟩ := opened
  have prev := old.2.2 (resultSlot j)
  rw [early_resultSlot] at prev
  change Opening.fixes commit (resultCommitment d.sent j) (τ (resultGate j)) at prev
  rw [← eq] at prev
  exact Opening.agree new.2.1 prev u opens

/-- Both declarations account for their observed frames once. The period
    distinguishes equal lane numbers. A physical count also needs the
    attester to associate those labels with distinct releases. -/
def linkedTraffic (d e : Declaration k) (a b : Transcript commit child) :=
  Traffic.accounting 2 slots k (fun i => (if i == 0 then d else e).sent)
    (fun i => frames commit child (if i == 0 then a else b))

#guard !(slots ++ slots).Nodup

/-- The earlier commitment is the next input. The two invocations need
    only establish their own claims, even if they sample different products. -/
theorem continuity (j : Fin 4) (reg : Option (Bits k))
    (first second : Transcript commit child)
    (ok : (linked commit child j).verify reg (first,second) = true) :
    ∃ d e, (system commit child 2).result verifier (reg,()) first = some d ∧
      (system commit child 2).result verifier (some (resultCommitment d.sent j),()) second = some e ∧
      (reg = some d.left ∧ e.left = resultCommitment d.sent j ∧
        decisions commit child d first ∧ decisions commit child e second ∧
        linkedTraffic commit child d e first second) ∧
      ∀ τ σ, supports commit child d first τ → supports commit child e second σ →
        σ 0 = τ (resultGate j) ∧ ¬ M τ (picked commit child first) ∧
          ¬ M σ (picked commit child second) := by
  obtain ⟨firstOK,secondOK⟩ := (linked_iff commit child j reg first second).mp ok
  obtain ⟨d,res,registered,checks,net,firstGood⟩ := readPeriod commit child reg first firstOK
  rw [res] at secondOK
  obtain ⟨e,next,root,more,net₂,secondGood⟩ :=
    readPeriod commit child (some (resultCommitment d.sent j)) second secondOK
  have eq := Option.some.inj root
  refine ⟨d,e,res,next,⟨registered,eq.symm,checks,more,?_⟩,?_⟩
  · unfold linkedTraffic
    apply Traffic.periods
    intro i
    match i with
    | ⟨0,_⟩ => exact net
    | ⟨1,_⟩ => exact net₂
  intro τ σ old new
  obtain ⟨opens,late⟩ := secondGood σ new
  exact ⟨shared commit j old.1 new.1 eq.symm opens,(firstGood τ old).2,late⟩

end Verity.Example
