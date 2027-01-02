module

import all Init.Data.Range.Basic

public import Proofs.Core.Interaction.Prefix
public import Proofs.Constructions.FlockTyped.ClaimTransfer
public import Proofs.Constructions.FlockTyped.ChallengeFields
public import Proofs.Constructions.FlockTyped.RawTape
public import security.Proofs.Endpoint.View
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

/-- Reconstruct the prefix available to the writer from the verifier's saved
bits. No peer access or observation of its final state is needed. -/
theorem incoming_tape {A : Type} (zk : Bool) (S : Constraints) (limit : ℕ)
    (p : Endpoint Party Bool A) {xs tape : Message} (pre : xs <+: tape)
    (len : tape.length = if zk then maskedChallengeBits S else challengeBits S) :
    let request := if zk then projectedMaskedSession S limit (zeroMaskedCoins S)
      else projectedSession S limit (zeroCoins S)
    let live := (if zk then maskedTapeVerifier S limit else tapeVerifier S limit) tape
    let data := (xs.length, incoming verifier prover live p)
    incoming verifier prover (supply none request xs) p =
      sentValues prover (recover prover verifier live (readDelivery prover verifier data)) := by
  intro request live data
  rw [show data = (xs.length, incoming verifier prover live p) from rfl,
    recover_incoming verifier prover (by decide) false]
  cases zk
  · change tape.length = challengeBits S at len
    simp only [request, live, Bool.false_eq_true, ↓reduceIte, tapeVerifier, len]
    exact incoming_supply_prefix verifier prover none (projectedSession S limit (zeroCoins S))
      p (fun ms => ms.any (verifyMessages S tape)) pre
  · change tape.length = maskedChallengeBits S at len
    simp only [request, live, ↓reduceIte, maskedTapeVerifier, len]
    exact incoming_supply_prefix verifier prover none (projectedMaskedSession S limit (zeroMaskedCoins S))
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

/-- Recreate one message locally from a rerun. The writer sees the
issued prefix, including the unused blocks, and the delivered bits. -/
def recordMessage (zk : Bool) (S : Constraints) (limit n : ℕ)
    (write : List Coin → Message → Claims.OC Hash.Msg)
    (r : ℕ → Coin) (log : Message × Message) (j : ℕ) : Hash.Msg :=
  let cs := (List.range j).map r
  let sent := (unpackBlocks zk S cs).flatten.length
  let live := (if zk then maskedTapeVerifier S limit else tapeVerifier S limit) log.1
  let received := sentValues prover (recover prover verifier live (readDelivery prover verifier (sent, log.2)))
  let m := ((write cs received).eval sha512).1
  if j < n then 0 :: m else m

/-- The old extractor's entire view, computed from its own chosen
challenge vector and one call to the actual bit endpoints. -/
def readRecord (zk : Bool) (x : Hash.Msg) (S : Constraints) (limit n : ℕ)
    (write : List Coin → Message → Claims.OC Hash.Msg)
    (r : ℕ → Coin) (log : Message × Message) : Claims.Seen :=
  let send := recordMessage zk S limit n write r log
  let out := ((FlockDeploy.next zk x ((List.range (n+1)).map send)
    ((List.range (n+1)).map r)).eval sha512).1
  ⟨(List.range n).map (fun j => (send j, .msg (r j).bytes)) ++ [(send n, out)],
    if out = .acc then .acc else .rej⟩

/-- The typed file check accounts for the last message. The independent
checks bind the record to the peer's earlier messages and challenges. -/
theorem readRecord_iff (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none)
    (scheme : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true)
    (narrow : zk = true → st.wideLeaf = false) (limit : ℕ)
    (write : List Coin → Message → Claims.OC Hash.Msg) (r : ℕ → Coin) (log : Message × Message) :
    let wf := single_setup ok ports
    let S := constraintsOf st wf.2.1 wf.2.2.1
    let n := 1 + FlockDeploy.rounds zk spec #[st]
    let send := recordMessage zk S limit n write r log
    (readRecord zk x S limit n write r log).out = .acc ↔
      ∃ link first rest f,
        act zk x ((List.range (n+1)).map send) ((List.range (n+1)).map r) =
          .decide s spec #[st] link first rest f ∧
        checks zk s spec x link first rest f = .ok () ∧
        (if zk then maskedVerifyBytes st wf.2.1 wf.2.2.1 else verifyBytes st wf.2.1 wf.2.2.1)
          f.record f.proofs = true := by
  intro wf S n send
  have finish (out : Claims.Out) : (if out = .acc then Claims.Out.acc else .rej) = .acc ↔
      out = .acc := by cases out <;> simp
  exact (finish _).trans (decision_iff ok ports scheme retain narrow
    ((List.range (n+1)).map send) ((List.range (n+1)).map r))

/-- Recover all messages and the verdict on every rerun, including when
the peer refuses. This does not depend on what the verifier checks. -/
theorem record_replay {A : Type} {V : Claims.Verifier Coin} (protocol : V = FlockDeploy.V zk)
    (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none)
    (narrow : zk = true → st.wideLeaf = false)
    (low : (if zk then 25 else 22) ≤ st.m) (high : st.m ≤ 35)
    (limit : ℕ) (p : Endpoint Party Bool A) (write : List Coin → Message → Claims.OC Hash.Msg)
    (r : Fin (V.k x) → Coin) :
    let wf := single_setup ok ports
    let S := constraintsOf st wf.2.1 wf.2.2.1
    let n := 1 + FlockDeploy.rounds zk spec #[st]
    let prior := fun j => (List.range j).map (Claims.coinSeq r)
    let bits := fun cs => (unpackBlocks zk S cs).flatten
    let tape := bits (prior n)
    let v := if zk then maskedTapeVerifier S limit else tapeVerifier S limit
    let log := recordTape verifier prover (fun _ : Unit => v) p tape ()
    let tr := Claims.run sha512 (recordProver zk S limit n p write) V x () r
    tr.seen = readRecord zk x S limit n write (Claims.coinSeq r) log := by
  subst V
  intro wf S n prior bits tape v log tr
  let send := recordMessage zk S limit n write (Claims.coinSeq r) log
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
        sentValues prover (recover prover verifier (v log.1)
          (readDelivery prover verifier ((bits (prior j)).length, log.2))) :=
      incoming_tape zk S limit p (pre j hj) len
    have size : (prior j).length = j := by simp [prior]
    rw [show cs = prior j from used j, received, size, Claims.OC.eval_bind]
    rfl
  have replay := Claims.stepWith_last sha512 model x () ask send challenge n run
    step ⟨[], [], [], .rej⟩
  have expand : tr = Claims.stepWith sha512 model x () ask (n + 1)
      [] [] ⟨[], [], [], .rej⟩ := by rw [← count]; rfl
  rw [expand]
  simp only [ask, List.length_map, List.length_range, List.nil_append] at replay
  exact replay

open Verity.Security (KnowledgeSound)
open Claims.Flock (Deploy ListWithin)

/-- For either mode the old bound needs just one implementation fact.
Each positive live execution must give a positive record. On rejection
the writer is free to produce anything. Reruns query only the bit endpoint.
The initial challenge distribution here is the image of the old blocks. -/
theorem record_knowledge_sound {A Col T : Type} [DecidableEq Col] [Zero Col]
    {D : Deploy Coin Col T} (protocol : D.V = FlockDeploy.V zk)
    (bound : Claims.Flock.Bits sha512 D) (b : ℝ)
    (enough : b ≤ Claims.lamOf (Claims.Flock.κ D x) (Claims.Flock.γ D x))
    (decoder : List (ℕ × Col) → List T) (within : ListWithin D.len D.enc D.θ decoder)
    (ok : setupOf zk x = some (s, spec, #[st])) (ports : s.read.publicInputs = none)
    (narrow : zk = true → st.wideLeaf = false)
    (low : (if zk then 25 else 22) ≤ st.m) (high : st.m ≤ 35)
    (limit : ℕ) (write : List Coin → Message → Claims.OC Hash.Msg) :
    let wf := single_setup ok ports
    let S := constraintsOf st wf.2.1 wf.2.2.1
    let n := 1 + FlockDeploy.rounds zk spec #[st]
    let model := fun p : Endpoint Party Bool A => recordProver zk S limit n p write
    let send := fun r : Fin (D.V.k x) → Coin =>
      (unpackBlocks zk S ((List.range n).map (Claims.coinSeq r))).flatten
    let v := if zk then maskedTapeVerifier S limit else tapeVerifier S limit
    let play := fun p : Endpoint Party Bool A => fun tape =>
      recordTape verifier prover (fun _ : Unit => v) p tape ()
    let read := fun r : Fin (D.V.k x) → Coin => readRecord zk x S limit n write (Claims.coinSeq r)
    let extract := Claims.extractWaits sha512 D.V D.waits D.k D.cap (fun seen => [D.cols seen])
      (Claims.Flock.assemble D.parse D.table decoder D.read) (Claims.Flock.check D.parse) x
    (∀ p r, verifyTape prover v (play p (send r)) = true → (read r (play p (send r))).out = .acc) →
    KnowledgeSound (Statement := Unit) (fun _ => Claims.Flock.R D.parse x) id (fun p tape _ => play p tape)
      (fun _ log => verifyTape prover v log = true)
      (fun E => E = fun _ ρ => (extract ρ).mapQueries send read)
      (fun p _ bad => ∀ t : ℕ, 1 ≤ t →
        (∀ r, let tr := Claims.run sha512 (model p) D.V x () r
              tr.pLog.length + tr.vLog.length ≤ t) →
        (∀ hk : 0 < D.V.k x, Claims.StrictBirthday sha512 (Claims.B sha512 D.V (model p) x hk)) →
        Claims.Pr (fun u : Unit × (Fin (D.V.k x) → Coin) × _ =>
          bad (send u.2.1, u.2.2)) ≤ t * (2 : ℝ) ^ (-b)) := by
  intro wf S n model send v play read extract positive
  have same (p : Endpoint Party Bool A) (r : Fin (D.V.k x) → Coin) :
      (Claims.run sha512 (model p) D.V x () r).seen = read r (play p (send r)) :=
    record_replay protocol ok ports narrow low high limit p write r
  apply bound.replay x b enough decoder within model send play _ read
  · intro p r live
    exact (congrArg Claims.Seen.out (same p r)).trans (positive p r live)
  · intro p r
    rw [← same]
    rfl
  · intro p r _
    rw [same]

end Constructions.FlockTyped.Deployed
