module

import all Init.Data.Range.Basic

public import Proofs.Core.Interaction.Prefix
public import Proofs.Constructions.FlockTyped.ChallengeFields
public import Proofs.Constructions.FlockTyped.RawTape
public import security.Proofs.Transmission
public import Proofs.Constructions.FlockTyped.StatementOut
public import Proofs.Constructions.FlockTyped.VerifyEqual
public import Proofs.Constructions.FlockTyped.MaskedVerifyEqual
public import Proofs.Flock.Claims.DeployCode
public import Proofs.Flock.Claims.Complete.Json.Goals
import Proofs.Flock.Soundness.Discharge.HiddenExec.Accepts
import Proofs.Flock.Soundness.Discharge.Hidden.Spec
import Proofs.Flock.Soundness.ExecSetup
import Proofs.Flock.Soundness.ExecTemplate

/-! A single table at the record verifier's own setup. Replay uses the
typed check on its actual rows. The verifier also checks that the record
describes precisely the challenges issued and the messages sent. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds
open _root_.Flock
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge
open FlockDeploy (Ins Coin Final setupOf act checks sha512)

variable {zk : Bool} {x : Hash.Msg} {s : Ins} {spec : SessionSpec} {st : Stmt}

/-- Setup supplies the range and slot conditions needed by both typed checks.
It always supplies a pin in a circuit with a non-mask range. -/
theorem single_setup (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none) :
    spec = st.spec ∧ StmtWF st ∧ RegionsWF st ∧
    (∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) ∧ HmRow.pin st.c = .ok st.pin := by
  have built := Ins.setup_read (FlockDeploy.setupOf_some ok).2
  unfold Readable.Read.setup at built
  rw [ports] at built
  rcases HiddenExec.setupTables_okAny built with ⟨_, t, make, rfl, eq⟩ | ⟨lt, sz, _⟩
  · have same : st = t := by simpa using congrArg Array.toList eq
    subst t
    unfold HiddenExec.setupOne at make
    split at make
    · have e := setup_wf (.inr make)
      exact ⟨rfl, e.1, e.2, setup_slots (.inr make), (Hidden.setupHidden_spec' make).pin⟩
    · have e := setup_wf (.inl make)
      refine ⟨rfl, e.1, e.2, setup_slots (.inl make), ?_⟩
      cases ht : s.read.tags.typed
      · exact (setupH_spec ht make).2.1
      · exact (setupH_spec_typed ht make).2.1
  · simp at sz
    omega

/-- A real setup can only be compared with the adapter through its parsed constraints. -/
theorem single_ne_stmtOut (S : Constraints) (ok : setupOf zk x = some (s, spec, #[st]))
    (ports : s.read.publicInputs = none) : st ≠ stmtOut S := by
  obtain ⟨r, mem, _⟩ := (hm_pin_ok (single_setup ok ports).2.2.2.2).2
  rintro rfl
  simp [stmtOut_ranges] at mem

/-- The entire decision on any sequence of messages, including bad tags,
a missing final record, or a record that disagrees with the live rounds. -/
theorem decision_iff (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none)
    (scheme : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true)
    (narrow : zk = true → st.wideLeaf = false) (ms : List Hash.Msg) (cs : List Coin) :
    let wf := single_setup ok ports
    ((FlockDeploy.next zk x ms cs).eval sha512).1 = .acc ↔
      ∃ link first rest f, act zk x ms cs = .decide s spec #[st] link first rest f ∧
        checks zk s spec x link first rest f = .ok () ∧
        (if zk then maskedVerifyBytes st wf.2.1 wf.2.2.1 else verifyBytes st wf.2.1 wf.2.2.1)
          f.record f.proofs = true := by
  intro wf
  cases a : act zk x ms cs with
  | rej => simp [FlockDeploy.next_rej sha512 a]
  | coin c => simp [FlockDeploy.next_coin sha512 a]
  | decide s' spec' sts link first rest f =>
    have eq := ok.symm.trans (FlockDeploy.act_decide a)
    cases eq
    rw [FlockDeploy.next_decide_sha512 a]
    have he : spec = st.spec := wf.1
    subst spec
    have tabs : FlockDeploy.tabsOf #[st] = #[Setup.ofCircuit st] := by simp [FlockDeploy.tabsOf]
    rw [tabs]
    have same : (if zk then Zk.verify st.spec #[Setup.ofCircuit st] f.record f.proofs
        else _root_.Flock.verify st.spec #[Setup.ofCircuit st] f.record f.proofs) = .ok () ↔
        (if zk then maskedVerifyBytes st wf.2.1 wf.2.2.1 else verifyBytes st wf.2.1 wf.2.2.1)
          f.record f.proofs = true := by
      cases zk
      · exact (verifyBytes_iff st _ _ wf.2.2.2.1 scheme retain _ _).symm
      · exact (maskedVerifyBytes_iff st _ _ wf.2.2.2.1 scheme retain (narrow rfl) _ _).symm
    rw [same]
    constructor
    · exact fun h => ⟨link, first, rest, f, rfl, h.2, h.1⟩
    · rintro ⟨_, _, _, _, eq, live, valid⟩
      cases eq
      exact ⟨valid, live⟩

/-- The same prover can be run on any prefix of the challenges. Stopping
immediately before the next send includes exactly the replies received so far.
At full length this gives the unmodified live record. -/
theorem incoming_tape {A : Type} (zk : Bool) (S : Constraints) (limit : ℕ)
    (p : Endpoint Party Bool A) {xs tape : Message} (pre : xs <+: tape)
    (len : tape.length = if zk then maskedChallengeBits S else challengeBits S) :
    let request := if zk then projectedMaskedSession S limit (zeroMaskedCoins S)
      else projectedSession S limit (zeroCoins S)
    let live := (if zk then maskedTapeVerifier S limit else tapeVerifier S limit) tape
    incoming verifier prover (supply none request xs) p =
      incoming verifier prover (if xs = tape then live else limitSends false live xs.length) p := by
  cases zk
  · change tape.length = challengeBits S at len
    simp only [Bool.false_eq_true, ↓reduceIte, tapeVerifier, len]
    split
    · subst xs
      unfold incoming
      rw [connect_return_log]
    · exact incoming_supply_prefix verifier prover none (projectedSession S limit (zeroCoins S))
        p (fun ms => ms.any (verifyMessages S tape)) pre
  · change tape.length = maskedChallengeBits S at len
    simp only [↓reduceIte, maskedTapeVerifier, len]
    split
    · subst xs
      unfold incoming
      rw [connect_return_log]
    · exact incoming_supply_prefix verifier prover none (projectedMaskedSession S limit (zeroMaskedCoins S))
        p (fun ms => ms.any (verifyMaskedMessages S tape)) pre

/-- One prover for every reset. Only issued challenges and already
delivered bits are available to the writer. It supplies the body of each
intermediate message and the entire final message, possibly empty. -/
def recordProver {A : Type} (zk : Bool) (S : Constraints) (limit n : ℕ) (p : Endpoint Party Bool A)
    (write : List Coin → Message → Claims.OC Hash.Msg) : Claims.Prover Unit :=
  let request := if zk then projectedMaskedSession S limit (zeroMaskedCoins S)
    else projectedSession S limit (zeroCoins S)
  ⟨fun _ hist _ =>
    let cs : List Coin := hist.map fun t i => FlockComplete.coinOf t.2 i.val
    let bits := (unpackBlocks zk S cs).flatten
    let received := incoming verifier prover (supply none request bits) p
    (write cs received).bind fun m => .ret (if cs.length < n then 0 :: m else m)⟩

/-- The record verifier sees exactly the messages built from the live
prefixes. Its last message determines every column used for extraction.
Acceptance still requires the independent checks on the earlier messages. -/
theorem record_replay {A : Type} (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none)
    (scheme : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true)
    (narrow : zk = true → st.wideLeaf = false)
    (low : (if zk then 25 else 22) ≤ st.m) (high : st.m ≤ 35)
    (limit : ℕ) (p : Endpoint Party Bool A) (write : List Coin → Message → Claims.OC Hash.Msg)
    (r : Fin ((FlockDeploy.V zk).k x) → Coin) :
    let wf := single_setup ok ports
    let S := constraintsOf st wf.2.1 wf.2.2.1
    let n := 1 + FlockDeploy.rounds zk spec #[st]
    let prior := fun j => (List.range j).map (Claims.coinSeq r)
    let bits := fun cs => (unpackBlocks zk S cs).flatten
    let tape := bits (prior n)
    let live := (if zk then maskedTapeVerifier S limit else tapeVerifier S limit) tape
    let delivered := fun xs : Message =>
      incoming verifier prover (if xs = tape then live else limitSends false live xs.length) p
    let send := fun j =>
      let m := ((write (prior j) (delivered (bits (prior j)))).eval sha512).1
      if j < n then 0 :: m else m
    let tr := Claims.run sha512 (recordProver zk S limit n p write) (FlockDeploy.V zk) x () r
    FlockDeploy.lastFinal tr.seen = FlockDeploy.finalOf (send n) ∧
    (tr.out = .acc ↔
      ∃ link first rest f,
        act zk x ((List.range (n+1)).map send) (prior (n+1)) = .decide s spec #[st] link first rest f ∧
        checks zk s spec x link first rest f = .ok () ∧
        (if zk then maskedVerifyBytes st wf.2.1 wf.2.2.1 else verifyBytes st wf.2.1 wf.2.2.1)
          f.record f.proofs = true) := by
  intro wf S n prior bits tape live delivered send tr
  have rounds : FlockDeploy.repRounds zk spec st = drawCount
      (if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128) + 1 := by
    have two : spec.points = 2 := by rw [wf.1]; rfl
    have regions : S.regions.length = st.regions.size := by
      simpa using (constraintsOf_regions st wf.2.1 wf.2.2.1).length_eq
    have plain {m : ℕ} (lo : 22 ≤ m) (hi : m ≤ 35) : ∃ sch, fast100 m = some sch := by
      apply Option.isSome_iff_exists.mp
      interval_cases m <;> decide +kernel
    have masked {m : ℕ} (lo : 25 ≤ m) (hi : m ≤ 35) : ∃ sch pad, Zk.schedule false m = .ok (sch, pad) := by
      have good : (Zk.schedule false m).toOption.isSome = true := by
        interval_cases m <;> decide +kernel
      cases h : Zk.schedule false m with
      | error e => rw [h] at good; cases good
      | ok pair => exact ⟨pair.1, pair.2, rfl⟩
    cases zk
    · obtain ⟨sch, ok⟩ := plain low high
      exact plain_repRounds_eq S spec st two (constraintsOf_m st _ _) rfl regions low high ok
    · obtain ⟨sch, pad, ok⟩ := masked low high
      exact repRounds_eq S spec st two (constraintsOf_m st _ _) rfl regions (narrow rfl) low high ok
  have len : tape.length = if zk then maskedChallengeBits S else challengeBits S := by
    apply unpackBlocks_length
    simp [prior, n, FlockDeploy.rounds, rounds]
  have pre (j : ℕ) (hj : j ≤ n) : bits (prior j) <+: tape := by
    apply unpackBlocks_prefix
    unfold prior
    have h : List.range j <+: List.range n := by
      rw [← Nat.add_sub_of_le hj, List.range_add]
      exact List.prefix_append _ _
    exact h.map _
  let ask := fun ms : List Hash.Msg => FlockDeploy.next zk x ms (prior ms.length)
  let challenge := fun j => (Claims.coinSeq r j).bytes
  have count : (FlockDeploy.V zk).k x = n + 1 := by
    simp only [FlockDeploy.V, ok, n]
    omega
  have step (j : ℕ) (hj : j < n) :
      ((ask ((List.range (j + 1)).map send)).eval sha512).1 = .msg (challenge j) := by
    have tag : ∃ body, send j = 0 :: body := ⟨_, ite_eq_left hj⟩
    obtain ⟨body, tag⟩ := tag
    apply congrArg Prod.fst (FlockDeploy.next_coin sha512 (c := Claims.coinSeq r j) ?_)
    rw [List.length_map, List.length_range]
    simp only [FlockDeploy.act, ok, prior, List.range_succ,
      List.map_append, List.map_singleton, List.getLast?_concat, tag]
  let decode : Hash.Msg × Hash.Msg → Coin := fun p i => FlockComplete.coinOf p.2 i.val
  have used (j : ℕ) :
      ((List.range j).map fun i => (send i, challenge i)).map decode = prior j := by
    rw [List.map_map]
    unfold prior
    apply List.map_congr_left
    intro i _
    funext k
    dsimp only [Function.comp_apply, decode, challenge]
    rw [FlockComplete.JsonRT.coinOf_bytes]
    simp [Coin.at, k.isLt]
  let model := recordProver zk S limit n p write
  have run (j : ℕ) (hj : j ≤ n) :
      ((model.next x ((List.range j).map fun i => (send i, challenge i)) ()).eval sha512).1 = send j := by
    let request := if zk then projectedMaskedSession S limit (zeroMaskedCoins S)
      else projectedSession S limit (zeroCoins S)
    let cs := ((List.range j).map fun i => (send i, challenge i)).map decode
    change (((write cs (incoming verifier prover (supply none request (bits cs)) p)).bind
      fun m => .ret (if cs.length < n then 0 :: m else m)).eval sha512).1 = send j
    have received : incoming verifier prover (supply none request (bits (prior j))) p =
        delivered (bits (prior j)) := incoming_tape zk S limit p (pre j hj) len
    have size : (prior j).length = j := by simp [prior]
    rw [show cs = prior j from used j, received, size, Claims.OC.eval_bind]
    rfl
  have replay := Claims.stepWith_last sha512 model x () ask send challenge n run
    step ⟨[], [], [], .rej⟩
  have expand : tr = Claims.stepWith sha512 model x () ask (n + 1)
      [] [] ⟨[], [], [], .rej⟩ := by rw [← count]; rfl
  rw [expand]
  refine ⟨?_, replay.2.trans ?_⟩
  · have last := congrArg (fun opt => opt.bind FlockDeploy.finalOf) replay.1
    simp only [Option.bind_map, Option.bind_some] at last
    exact last
  · simp only [ask, List.length_map, List.length_range]
    exact decision_iff ok ports scheme retain narrow _ _

end Constructions.FlockTyped.Deployed

namespace FlockDeploy
open Flock FlockSoundness

/-- The deployed readers only need the accepted final record.
No equalities about the earlier messages are required of the extractor. -/
theorem cols_congr (rel : Readable.Parsed → Readable.Relation) (u v : Claims.Seen) (e : lastFinal u = lastFinal v) :
    (deployPlainTrim rel).cols u = (deployPlainTrim rel).cols v ∧
    (deployZkTrim rel).cols u = (deployZkTrim rel).cols v := by
  have eq (zk : Bool) (j : ℕ) : cols zk u j = cols zk v j := by
    unfold cols runOf
    rw [e]
  constructor
  · funext j
    change ((plainTableCols u j).map fun p => (p.1, trimCol p.2)) =
      ((plainTableCols v j).map fun p => (p.1, trimCol p.2))
    unfold plainTableCols
    rw [eq]
  · funext j
    change ((cols true u j).map fun p => (p.1, trimCol p.2)) =
      ((cols true v j).map fun p => (p.1, trimCol p.2))
    rw [eq]

end FlockDeploy
