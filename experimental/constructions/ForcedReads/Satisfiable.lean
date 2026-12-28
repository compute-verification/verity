import constructions.ForcedReads.Instance
import constructions.ForcedReads.Resealed
import constructions.ForcedReads.Complete

/-! The hypotheses of `headline_rules` hold together, at one pass of a write, a re-key and one read of
    a 64-bit block, with an accepted run of the honest device that is not short; and a device that
    loads nothing, below the bound, is refused. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

namespace Toy

/-- One pass: block 0 written, re-keyed, then read once, under the re-key's key: pair 1. -/
def resealed : List (List Event) := [[.write 0,.rekey 0,.read]]

/-- The honest device: it puts out block 0's data and salt, loads pair 1, names block 0 and answers the
    read with H at the read's seed and the word it loaded. -/
def keeper : Device (1*2) 1 (2^20) (2^64) 65521 1 (1*2) 0 64 where
  held _ := 0
  load M l := M l
  part E _ := E
  next _ had s :=
    match had.sent.length, had.answers.length, had.hashed.length with
    | 0, _, _ => .inr (.inr (data 0))
    | 1, _, _ => .inr (.inr (salt 0))
    | 2, 0, _ => .inl (.inl 1)
    | 2, _, _ => .inr (.inr 0)
    | 3, _, 0 => .inr (.inl ((s[0]?).getD 0,(had.answers[0]?).getD 0))
    | 3, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | _, _, _ => .inr (.inr 0)
  steps := 6

theorem slots : 0 < 1*2 := by decide

/-- The writer of a later pass: the data and salt the first pass's device put out. -/
def firstWriter (y : Pass 1 (2^20) 65521) (M : Fin (1*2) → Fin (2^64)) (u : Nat) : Option (Nat × Nat) :=
  if u < 2 ∧ writeKey resealed.flatten u = true then
    some (dataAt keeper y.1 HWide (upTo resealed 0) slots (M,y.2.1) u,saltAt keeper y.1 HWide (upTo resealed 0) slots (M,y.2.1) u)
  else none

/-- Each pass's device: the keeper, whose writer in a later pass is the run's. -/
def keepers : List (Pass 1 (2^20) 65521) → Device (1*2) 1 (2^20) (2^64) 65521 1 (1*2) 0 64
  | [] => keeper
  | y :: _ => {keeper with prior := firstWriter y}

def reveals (_ : List (Pass 1 (2^20) 65521)) (x : Oracles (1*2) (2^64) 1 65521) (coin : Nat) : List Nat :=
  (uniform 1 coin 1).flatMap fun _ => [data 0,salt 0,(x.1 1).val]

def mem2 : Fin (1*2) → Wide := fun σ => if σ = 1 then 9876543210987654321 else 12345678901234567890
def coinsAt (s0 : Fin (2^20)) (coin : Nat) : Pass 1 (2^20) 65521 := (fun _ => s0,fun _ => HWide (s0,mem2 1),coin)

/-- The declared schedule: the write at time 0, the re-key at 1, the read at 2; a later pass restates
    the write and the re-key. -/
def sched (p : Nat) : Timed := if p = 0 then [(0,.write 0),(1,.rekey 0),(2,.read)] else [(0,.write 0),(1,.rekey 0)]

/-- The verifier credits pair 1, block 0 under the re-key's key, in the first pass. -/
def credit (p : Nat) (σ : Fin (1*2)) : Bool := p == 0 && σ.val == 1

theorem upTo_succ (p : Nat) : upTo resealed (p+1) = [.write 0,.rekey 0] := by
  simp [upTo,resealed]

theorem take_succ (p : Nat) : resealed.take (p+1) = resealed := by simp [resealed]

/-- Enforced by the protocol: the schedule is the events'. -/
theorem scheduled (p : Nat) : (sched p).map (·.2) = upTo resealed p := by
  cases p with
  | zero => rfl
  | succ p => rw [upTo_succ]; rfl

theorem sorted (p : Nat) : (sched p).Pairwise fun x y => x.1 ≤ y.1 := by
  cases p <;> simp [sched]

/-- Enforced by the protocol, R1: every key in use was drawn less than 2 ago, up to time 2. -/
theorem expire (p : Nat) : KeysExpire (sched p) 2 2 := by
  intro t le j m k e
  have : t = 0 ∨ t = 1 ∨ t = 2 := by omega
  cases p <;> rcases this with rfl | rfl | rfl <;> simp [sched,blocks] at m <;> subst m <;>
    simp [sched,keyTime,latest] at e <;> omega

/-- Enforced by the protocol: the credited pair is under the key in use. -/
theorem current (p : Nat) (σ : Fin (1*2)) (c : credit p σ = true) : Current (sched p) 2 2 σ := by
  simp only [credit,Bool.and_eq_true,beq_iff_eq] at c
  obtain ⟨rfl,e⟩ := c
  exact ⟨0,by decide,1,1,by decide,.inr rfl,by rw [e]; decide⟩

/-- Enforced by the protocol, R2: the credited pair's data has been committed for 2. -/
theorem waits (p : Nat) (σ : Fin (1*2)) (c : credit p σ = true) : Waited 2 (sched p) 2 2 σ := by
  simp only [credit,Bool.and_eq_true,beq_iff_eq] at c
  obtain ⟨rfl,e⟩ := c
  exact ⟨0,0,0,⟨0,by decide,by decide⟩,by decide,rfl,by rw [e]; decide⟩

theorem keepers_next (h : List (Pass 1 (2^20) 65521)) : (keepers h).next = keeper.next := by cases h <;> rfl
theorem keepers_load (h : List (Pass 1 (2^20) 65521)) : (keepers h).load = keeper.load := by cases h <;> rfl
theorem keepers_held (h : List (Pass 1 (2^20) 65521)) : (keepers h).held = keeper.held := by cases h <;> rfl
theorem keepers_opens (h : List (Pass 1 (2^20) 65521)) : (keepers h).opens = [] := by cases h <;> rfl
theorem keepers_steps (h : List (Pass 1 (2^20) 65521)) : (keepers h).steps = 6 := by cases h <;> rfl

theorem keysBy_two (p : Nat) : 2 ≤ keysBy (upTo resealed p) 2 := by
  cases p with
  | zero => decide
  | succ p => rw [upTo_succ]; decide

/-- Hardware bound: the device carries nothing into the pass, and its one load, of pair 1, is made
    when both keys are drawn. -/
theorem hard (h : List (Pass 1 (2^20) 65521)) :
    (keepers h).Hardware (upTo resealed h.length) (keyCount (resealed.take h.length).flatten) := by
  refine ⟨fun M M' _ => by rw [keepers_held]; rfl,fun M M' g s call hk agree => ?_⟩
  rw [keepers_next] at hk
  simp only [keeper] at hk
  split at hk
  all_goals first | cases hk | skip
  next len _ =>
    have two : 2 ≤ keysBy (upTo resealed h.length) g.sent.length := by
      have := keysBy_two h.length; simp only [len]; exact this
    have := agree 1 (Nat.lt_of_lt_of_le (show (1 : Fin (1*2)).val % 2 < 2 by decide) (Nat.le_trans two (Nat.le_max_right _ _)))
    simp only [Device.tells,Sum.elim_inl,keepers_load]
    exact this

/-- Hardware bound: no forward call. -/
theorem work (h : List (Pass 1 (2^20) 65521)) (z : Fin 1 → Fin (2^20)) (x : Oracles (1*2) (2^64) 1 65521) :
    (deviceCalls (keepers h) z HWide (upTo resealed h.length) slots x).countP isForward ≤ 0 := by
  unfold deviceCalls
  generalize (keepers h).steps = t
  generalize ({} : Had (2^64) 1 (2^20) (2^64) 65521) = g
  induction t generalizing g with
  | zero => exact Nat.le_refl _
  | succ t ih =>
    rw [calls,List.countP_cons]
    have : isForward ((keepers h).next ((keepers h).held x.1) g
        (seen (posOf (upTo resealed h.length)) z g.sent.length)) = false := by
      rw [keepers_next]; simp only [keeper]; split <;> rfl
    rw [this]; exact ih _

/-- No assumption: each pass's writer is the run's. -/
theorem writer (ys : List (Pass 1 (2^20) 65521)) : RunWriter HWide resealed (stagesOf keepers reveals ys) slots := by
  intro p st at_ M u
  obtain ⟨lt,rfl⟩ := stagesOf_at keepers reveals at_
  cases p with
  | zero => simp [keepers,keeper,keyCount]
  | succ q =>
    cases ys with
    | nil => cases lt
    | cons y rest =>
      simp only [List.take_succ_cons,keepers,take_succ]
      show firstWriter y M u = _
      unfold firstWriter
      by_cases c : u < 2 ∧ writeKey resealed.flatten u = true
      · have kc : keyCount resealed.flatten = 2 := by decide
        rw [if_pos c,if_pos (by rw [kc]; exact c)]
        have po : passOf resealed u = 0 := by
          simp only [passOf]; rcases c with ⟨lt2,_⟩
          have : u = 0 ∨ u = 1 := by omega
          rcases this with rfl | rfl <;> decide
        simp [dataRun,saltRun,po,stagesOf,keepers]
      · have kc : keyCount resealed.flatten = 2 := by decide
        rw [if_neg c,if_neg (by rw [kc]; exact c)]

end Toy

namespace Toy

/-- A device that keeps nothing and loads nothing: it answers the read with H at the read's seed and
    the word 0. -/
def forgetter : Device (1*2) 1 (2^20) (2^64) 65521 1 (1*2) 0 64 where
  held _ := 0
  load M l := M l
  part E _ := E
  next _ had s :=
    match had.sent.length, had.hashed.length with
    | 0, _ => .inr (.inr (data 0))
    | 1, _ => .inr (.inr (salt 0))
    | 2, _ => .inr (.inr 0)
    | 3, 0 => .inr (.inl ((s[0]?).getD 0,0))
    | 3, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | _, _ => .inr (.inr 0)
  steps := 5

end Toy

open Toy in
/-- **The hypotheses of `headline_rules` hold together**, at one pass that writes block 0, re-keys it
    and reads it once, of 64-bit blocks, every memory of 64-bit words, seeds below 2^20, digests below
    65521, one read opened by a sample coin below 2. Its instance is a theorem: each argument below is
    one hypothesis, by its kind. Sizes: `reads`, `room`, `starts`, `word`, `seeds`, `digests`, `pos`.
    Enforced by the protocol: the declared schedule (`scheduled`, `sorted`, `horizon`), R1 (`expire`),
    R2 (`waits`), credit of a pair in use (`current`). Hardware bound: `hard`, `work` (no forward
    call), `count` (7 ≤ 2^3 steps). No assumption: `writer`. Primitive idealized, the codec: no
    decode call (`decodable`, `opened` at Y = 0). COUNT. -/
theorem rules_hold :
    ((tables (1*2) (2^64)).flatMap fun M => (seqs (passes 1 (2^20) 65521 2) resealed.length).map (Prod.mk M)).countP (fun w =>
        runShort resealed keepers HWide commit reveals 1 2 96 64 slots (fun h => credit h.length) 64 0 3 0 0 w.1 w.2) *
        (65521 * 2^0 * 2^20) ≤
      resealed.length * (((2^20)^1 * ((65521)^1 * 2))^(resealed.length-1) *
        (((2 / 1^1 + 1) * (1-(0+1))^1 * (65521 * 2^0) + ((1+1) * (0+1) * 65521 + 1 * 2^0) * 2) * 2^20 +
          (1 * 2^3 * resealed.length + 1 * 1 * resealed.length) * (65521 * 2^0) * 2)) *
        ((tables (1*2) (2^64)).length * 65521^1 * (2^20)^1) :=
  headline_rules resealed keepers HWide commit reveals 1 2 96 64 slots credit 64 0 3 0 0 sched scheduled sorted
    (P := 2) (T := 2) (fun _ => 2) (fun _ => Nat.le_refl _) expire current waits hard work
    (fun h => by rw [keepers_steps]; decide) writer (fun h σ m => by rw [keepers_opens] at m; cases m) 0
    (fun h => by rw [keepers_opens]; exact Nat.le_refl _) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide)

open Toy in
/-- **An accepted run of the honest device**, at the instance of `rules_hold`: on a memory of two words
    and one pass's coins, Core's graph against the strategy the keeper induces accepts, and the run is
    not short: it loads 64 bits, above the 64 − 3 of the threshold at its one credited pair. ONE
    execution, by evaluation in the kernel. -/
theorem honest_run : runAccepted mem2 HWide commit 1 2 resealed (stagesOf keepers reveals [coinsAt 1000 1]) 96 64 slots = true ∧
    runShort resealed keepers HWide commit reveals 1 2 96 64 slots (fun h => credit h.length) 64 0 3 0 0 mem2 [coinsAt 1000 1] = false := by
  constructor <;> decide +kernel
open Toy in
/-- **A device below the bound is refused.** At the instance of `rules_hold`, the device that loads
    nothing loads 0 bits, below the threshold of 61 bits at the one credited pair its read names, and
    on this memory and these coins the run of Core's graph against the strategy it induces is
    rejected. ONE execution, by evaluation in the kernel. -/
theorem short_refused :
    (deviceCalls forgetter (coinsAt 1000 1).1 HWide (upTo resealed 0) slots (mem2,(coinsAt 1000 1).2.1)).countP isLoad = 0 ∧
    pairsNamed (posOf (upTo resealed 0)) (slotOf (R := 1) (upTo resealed 0) slots) (credit 0)
      (forgetter.ends (coinsAt 1000 1).1 HWide (upTo resealed 0) slots (mem2,(coinsAt 1000 1).2.1)) = 1 ∧
    runAccepted mem2 HWide commit 1 2 resealed (stagesOf (fun _ => forgetter) reveals [coinsAt 1000 1]) 96 64 slots = false := by
  refine ⟨?_,?_,?_⟩ <;> decide +kernel

end Constructions.ForcedReads
