import security.Proofs.Accounting.Pass
import security.Proofs.Accounting.Memory
import security.Proofs.Examples.Pebbling
import evidence.Examples.Agreement

/-! A two-bit store under Core's `poub`, run by Core's runtime, and the
    premises of the pass theorems that cannot be removed. -/
set_option autoImplicit false
namespace Verity.Example.Pass
open Rounds (Protocol)
open Properties Properties.PoUB

inductive Ask : Rounds.Inputs where
  | store : Ask "A" (Bool × Bool)
  | witness : Ask "P" (Bool × Bool)
  | seed : Ask "A" Rounds.Message
  | sample : Ask "A" Bool
  | clock : Ask "A" Nat

def tag (d : Bool × Bool) (s : Bool) : Rounds.Message := [d.1 != s,d.2 != s]
def cell (d : Bool × Bool) (q : Bool) : Bool := if q then d.2 else d.1

/-- The receipt masks both cells with the seed. The check compares the
    receipt and the opening with the store at the sampled cell only. A
    loose check never looks at the opening. -/
def pass (loose : Bool) : Pass Ask (Bool × Bool) Bool Nat where
  prover := "P"
  attester := "A"
  verifier := "V"
  witness := .witness
  seed := .seed
  sample := .sample
  measurement := .clock
  receipt := fun d s => match s with
    | [s] => some (tag d s)
    | _ => none
  position := fun q _ _ => some [q]
  opening := fun d _ q => match q with
    | [q] => some [cell d q]
    | _ => none
  check := fun time xs => match xs with
    | [[a,b],[s],[r,u],[q],[o]] =>
      decide (time ≤ 1) && (cell (r,u) q == (cell (a,b) q != s)) && (loose || o == cell (a,b) q)
    | _ => false

def publish (d : Bool × Bool) : Rounds.Message := [d.1,d.2]

/-- Core's `connect` puts the attester's store statement at index zero. -/
def closed (loose : Bool) : Protocol Ask :=
  ((Rounds.source "A" Ask.store publish).connect 1 (pass loose).rounds).toOption.get
    (by cases loose <;> rfl)

theorem placed (loose : Bool) : (pass loose).Placed (closed loose) id := by
  intro j r h
  match j with
  | 0 | 1 | 2 | 3 | 4 | 5 => cases Option.some.inj h; exact ⟨_,rfl⟩
  | _+6 => simp [Pass.rounds,Rounds.poub] at h

/-- One run: the attester's answers and an arbitrary table of replies. -/
def inputs (d : Bool × Bool) (s q : Bool) (time : Nat) (receipt opening : Rounds.Message) :
    RunInputs Ask 0 where
  initial := Fin.elim0
  fresh := fun _ => []
  input := fun _ _ _ request => match request with
    | .store => some d
    | .witness => some d
    | .seed => some [s]
    | .sample => some q
    | .clock => some time
  reply := fun i => if i == 2 then some receipt else if i == 4 then some opening else none

/-- Core's runtime accepts the reference prover on every store, seed and
    position, so the theorems below are about a verdict that occurs. -/
theorem honest (d : Bool × Bool) (s q : Bool) :
    ∃ m, (pass false).Accepts (closed false) id (inputs d s q 1 (tag d s) [cell d q]) m := by
  obtain ⟨a,b⟩ := d
  cases a <;> cases b <;> cases s <;> cases q <;> exact ⟨_,rfl,rfl⟩

def table (store seed : Rounds.Message) : Rounds.Message :=
  match store, seed with
  | [a,b], [s] => tag (a,b) s
  | _, _ => []

private theorem shape {loose : Bool} {k : Statement} {o : Rounds.Message}
    (h : (pass loose).opens k o) :
    ∃ a b s r u q v, k = ⟨[a,b],[s],[r,u],[q]⟩ ∧ o = [v] ∧
      cell (r,u) q = (cell (a,b) q != s) ∧ (loose = true ∨ v = cell (a,b) q) := by
  obtain ⟨time,ok⟩ := h
  obtain ⟨store,seed,receipt,position⟩ := k
  dsimp only [pass] at ok
  split at ok
  · rename_i a b s r u q v eq
    simp only [List.cons.injEq,and_true] at eq
    obtain ⟨rfl,rfl,rfl,rfl,rfl⟩ := eq
    simp only [Bool.and_eq_true,Bool.or_eq_true,beq_iff_eq,decide_eq_true_eq] at ok
    exact ⟨a,b,s,r,u,q,v,rfl,rfl,ok.1.2,ok.2⟩
  · contradiction

/-- Opening both cells commits the receipt to the store's table. -/
theorem commits : (pass false).Commits [[false],[true]] table := by
  intro store seed receipt all
  obtain ⟨_,first⟩ := all [false] (by simp)
  obtain ⟨_,second⟩ := all [true] (by simp)
  obtain ⟨a,b,s,r,u,q,_,key,_,left,_⟩ := shape first
  obtain ⟨a',b',s',r',u',q',_,key',_,right,_⟩ := shape second
  cases key
  cases key'
  simp only [cell,Bool.false_eq_true,↓reduceIte] at left right
  simp [table,tag,left,right]

/-- One sampled cell does not: a receipt wrong at the other cell passes.
    The table is fixed only on the event that every position would open. -/
theorem one_position : ¬(pass false).Commits [[false]] table := by
  intro h
  have bad := h [true,true] [false] [true,false] (by
    intro q mem
    cases List.mem_singleton.mp mem
    exact ⟨[true],0,rfl⟩)
  contradiction

/-- The strict check is binding in Core's sense, at every statement. -/
theorem binding : Commitment.Binding (pass false).opens := by
  intro k u v first second
  obtain ⟨a,b,s,r,w,q,x,key,rfl,_,ok⟩ := shape first
  obtain ⟨_,_,_,_,_,_,y,key',rfl,_,ok'⟩ := shape second
  cases key
  cases key'
  simp_all

/-- The loose check is not. The exceptional event of `binds` occurs in
    Core's runtime: two accepted runs with the same replies and answers
    before the sample, the same position and different openings. -/
theorem collides :
    let t := inputs (true,true) false false 1 [true,true] [true]
    let u := inputs (true,true) false false 1 [true,true] [false]
    Agree 3 t u ∧ (∃ m, (pass true).Accepts (closed true) id t m) ∧
      (∃ m, (pass true).Accepts (closed true) id u m) ∧
      ¬Commitment.Binding (pass true).opens := by
  refine ⟨fun i lt => ⟨?_,fun _ => rfl⟩,⟨_,rfl,rfl⟩,⟨_,rfl,rfl⟩,fun h => ?_⟩
  · match i with
    | 0 | 1 | 2 => rfl
  · have eq := h ⟨[true,true],[false],[true,true],[false]⟩ [true] [false] ⟨0,rfl⟩ ⟨0,rfl⟩
    contradiction

/-- The check passes only within one unit of the attester's clock. -/
theorem timed (loose : Bool) : (pass loose).Timed id 1 := by
  intro time xs ok
  dsimp only [pass] at ok
  split at ok
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    exact ok.1.1
  · contradiction

/-- Without a shared index, agreement fails. The pass reads the attester's
    statement at round zero. A second verdict reads the prover's own
    statement at round seven. Both are one on different stores. -/
def split : Protocol Ask :=
  closed false ++ [⟨"P",[],.ask .witness,fun d _ => some (publish d),false⟩,
    Rounds.verdict "V" [7] (Rounds.onStatement some fun d _ => d == [false,false])]

theorem disagree :
    let t : RunInputs Ask 0 := { inputs (true,true) false false 1 [true,true] [true] with
      reply := fun i => if i == 2 then some [true,true] else if i == 4 then some [true]
        else if i == 7 then some [false,false] else none }
    ∃ m, (pass false).Accepts split id t m ∧ m[8]?.join = some [true] ∧
      m[0]?.join = some [true,true] ∧ m[7]?.join = some [false,false] :=
  ⟨_,⟨rfl,rfl⟩,rfl,rfl,rfl⟩

end Verity.Example.Pass

namespace Verity.Example.SharedWork
open Accounting

private def perSeed (d : Bits 8) (i : Fin 8) : Bits 3 :=
  fun j => if j == 0 then d i else false

private def second : source.Gate := (2 : Fin 5)

private theorem inBlock : placement.block chip queryWindow second := by
  unfold Placement.block
  dsimp only [chip,placement,queryWindow]
  decide

/-- The term for late deliveries cannot be dropped. In Core's placed
    circuit an off-chip device that knows the seed delivers one bit per
    pass. The receipts of eight seeds take 2^8 values and every premise of
    `seeds_required` holds, yet nothing is resident and one bit arrives. -/
theorem seed_aware_sender :
    let q := schedule true
    (q.resident chip queryWindow.lower).length + q.delivered chip queryWindow + 0 = 1 ∧
    8 ≤ (q.resident chip queryWindow.lower).length + q.delivered chip queryWindow +
      (q.later chip queryWindow).length*7 + 0 := by
  intro q
  obtain ⟨zero,incoming,_,answer,_⟩ := remote_help
  refine ⟨by rw [incoming]; exact congrArg (· + 1 + 0) zero,?_⟩
  apply PoUB.seeds_required q chip queryWindow Binary.eval (legal true)
    (fun d i => delivered (perSeed d i)) (fun _ => (Fin.elim0 : Bits 0))
    (fun _ _ _ early => absurd early (Nat.not_lt_zero _))
    (by
      intro u v _ i g supply
      match g with
      | ⟨0,_⟩ => have bad : Device.memory = Device.chip := supply.2.1; contradiction
      | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => rfl)
    (fun _ values => [values ⟨second,inBlock⟩]) (fun d i => [d i])
  · intro d i
    have bit : actual (perSeed d i) second = d i := by
      rw [values]
      change xor (d i) false = d i
      simp
    exact congrArg (fun b => [b]) bit.symm
  · intro N cap
    refine byte_states (m := 1) cap (fun u => u 0) fun u v same => ?_
    funext j
    obtain rfl : j = 0 := Subsingleton.elim ..
    funext i
    exact List.head_eq_of_cons_eq (congrFun same i)

/-- The clock premise of `window_traffic` cannot be dropped. The same
    schedule fits a link of one bit per tick and delivers one bit in a
    window of three ticks. A reading of zero ticks would bound it by zero. -/
theorem unmeasured_window :
    (schedule true).Fits (fun _ => 1) rate ∧ Mediated chip rate .memory .chip ∧
    ¬(schedule true).delivered chip queryWindow ≤ 0 * rate .memory .chip := by
  obtain ⟨_,incoming,_⟩ := remote_help
  refine ⟨fits_one true,⟨by change Device.memory ≠ Device.chip; decide,rfl,?_⟩,?_⟩
  · intro x y
    cases x <;> cases y <;> simp [chip,rate]
  · rw [incoming]
    decide

end Verity.Example.SharedWork

namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Properties.PoUB

/-- The pass Core's four-party period runs. -/
def pass : Pass Input Store.Data (Bits 1) (Nat × Nat × Nat) where
  prover := "P"
  attester := "A"
  verifier := "V"
  witness := .witness
  seed := .seed
  sample := .position
  measurement := .pass
  receipt := fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get
  position := fun q _ _ => some (List.ofFn q)
  opening := fun x s q => do
    let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
    return List.ofFn (Store.opening x i).get
  check := fun times => onStatement readStore (checkPass times)

def slot : Nat → Nat
  | 0 => 5 | 1 => 14 | 2 => 20 | 3 => 25 | 4 => 27 | 5 => 29 | _ => 31

set_option maxRecDepth 4096 in
/-- Core's compiled period holds the pass at these rounds, so every
    theorem about a placed pass applies to its verdict. -/
theorem period_holds_pass : pass.Placed direct slot := by
  intro j r h
  match j with
  | 0 | 1 | 2 | 3 | 4 | 5 => cases Option.some.inj h; exact ⟨_,by with_unfolding_all rfl⟩
  | _+6 => simp [Pass.rounds,Rounds.poub] at h

set_option maxRecDepth 2048 in
/-- A positive verdict of Core's period, against any prover program and
    replies, is an accepted pass with its seed, position and measurement
    drawn by the attester at rounds 14, 25 and 29. -/
theorem period_pass {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : Properties.RunInputs Input n)
    (yes : (Properties.observe eval direct "P" "V" 0 P t).verdict = some true) :
    ∃ m x y z, pass.Run slot t m x y z := by
  obtain ⟨j,m,atDecision,ran,one⟩ := Properties.positive eval P t yes
  have pos : Properties.decision direct "P" "V" 0 = some 36 := by with_unfolding_all rfl
  obtain rfl : j = 36 := Option.some.inj (atDecision.symm.trans pos)
  have v : ("V" : Party) ≠ "P" := by decide
  have top := Properties.conjuncts t ran v (ids := [1,8,11,21,24,35]) (label := true)
    (by with_unfolding_all rfl) one
  have memoryOk := Properties.conjuncts t ran v (ids := [31,33,34]) (label := false)
    (by with_unfolding_all rfl) (top 35 (by decide))
  obtain ⟨x,y,z,run⟩ := accepted_pass period_holds_pass (by decide) v
    ⟨ran,memoryOk 31 (by decide)⟩
  exact ⟨m,x,y,z,run⟩

private theorem unpack_eq {n : Nat} {xs : Message} {x : Bits n} (h : unpack n xs = some x) :
    xs = List.ofFn x := by
  unfold unpack at h
  dsimp only at h
  split at h
  · rename_i size
    cases Option.some.inj h
    apply List.ext_getElem
    · simpa using size
    · intro i _ _
      simp
  · contradiction

private theorem each (store seed receipt : Message)
    (all : ∀ q ∈ [[false],[true]], ∃ o, pass.opens ⟨store,seed,receipt,q⟩ o) (b : Bool) :
    ∃ rows s table times v, readStore store = some rows ∧
      unpack 8 seed = some s ∧ unpack 146 receipt = some table ∧
      Store.checkPass (Store.audit rows) times s table (fun _ => b) v = true := by
  obtain ⟨o,z,ok⟩ := all [b] (by cases b <;> simp)
  change onStatement readStore (checkPass z) [store,seed,receipt,[b],o] = true at ok
  simp only [onStatement,Option.any_eq_true] at ok
  obtain ⟨rows,read,ok⟩ := ok
  have bit : unpack 1 [b] = some (fun _ => b) := unpack_ofFn (n := 1) (fun _ => b)
  unfold checkPass at ok
  cases a : unpack 8 seed <;> cases c : unpack 146 receipt <;> cases d : unpack 32 o <;>
    simp only [a,c,d,bit,bind,Option.bind,pure,Option.getD,Bool.false_eq_true] at ok
  exact ⟨rows,_,_,_,_,read,rfl,rfl,ok⟩

/-- Core's executable check is an instance: a receipt that opens at both
    positions is the table of the store the attester published. -/
theorem period_commits : pass.Commits [[false],[true]] (fun store seed =>
    match readStore store, unpack 8 seed with
    | some rows, some s => List.ofFn (Store.receipts rows s).get
    | _, _ => []) := by
  intro store seed receipt all
  obtain ⟨rows,s,table,t,v,read,a,c,first⟩ := each store seed receipt all false
  obtain ⟨rows',s',table',t',v',read',a',c',second⟩ := each store seed receipt all true
  cases Option.some.inj (read.symm.trans read')
  cases Option.some.inj (a.symm.trans a')
  cases Option.some.inj (c.symm.trans c')
  have eq := Store.receipts_fixed (Store.audit rows) s table
    (fun b => match b with | false => t | true => t')
    (fun b => match b with | false => v | true => v')
    (fun b => match b with | false => first | true => second)
  simp only [Store.audit] at eq
  simp only [read,a]
  rw [unpack_eq c,eq]

end Rounds.Examples.Matrix
