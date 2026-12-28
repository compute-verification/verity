import NetworkVerifier.Records
import verity.protocols.accounting.Attestation
import security.Proofs.Protocols.Execution

/-!
# Network accounting: the records check as Core's graph

    declaration : the frames and clock syncs the developer states for each egress link
    report      = attester.observe()                 -- it reads no message
    verifier.check(declaration, report)

The graph is `Rounds.network` and its test the deployed records check (`NetworkVerifier.Records.protocol.check`). The check's parameters `p` (the
links, the grids, the windows, the attester's key and session) are the verifier's own, fixed before the declaration.
`Boundary` reads each message as the value the check takes, and `attested_accepted` says what an accepted run is.

The deployed check takes the opening, the declared frames and clock syncs, as evidence beside the records, at check time: its
accept does not establish that the declaration was fixed before the traffic. The graph fixes the declaration before the
report. No event of the graph marks when the traffic happened, so an accepted run does not establish it either.
-/

set_option autoImplicit false

namespace Verity.Constructions.Network

open Rounds Rounds.Execution
open NetworkVerifier.Check (Params)
open NetworkVerifier.Records (ByteEvidence Commitment protocol)

/-- Each message of the graph as the deployed check's value: the declaration as the opening of the egress links, the
report as the published records. -/
structure Boundary where
  opening : Message → Option ByteEvidence
  records : Message → Option Commitment

/-- The deployed check accepts these records under this opening. -/
def recordsAccept (p : Params) (opening : ByteEvidence) (c : Commitment) : Bool :=
  match protocol.check p c opening with
  | .accept .. => true
  | _ => false

theorem recordsAccept_iff {p : Params} {opening : ByteEvidence} {c : Commitment} :
    recordsAccept p opening c = true ↔ ∃ pub prof, protocol.check p c opening = .accept pub prof := by
  unfold recordsAccept
  split <;> simp_all

/-! ## The messages as the deployed bytes -/

/-- A message of whole bytes, each byte's first bit its least significant (`Verity.bytesOfBits`), read in one pass. -/
def bytes? (m : Message) : Option ByteArray :=
  let bit (b : Bool) (i : Nat) : Nat := if b then 2 ^ i else 0
  let rec go : List Bool → ByteArray → Option ByteArray
    | [], acc => some acc
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest, acc =>
      go rest (acc.push (UInt8.ofNat
        (bit b0 0 + bit b1 1 + bit b2 2 + bit b3 3 + bit b4 4 + bit b5 5 + bit b6 6 + bit b7 7)))
    | _, _ => none
  go m (ByteArray.emptyWithCapacity (m.length / 8))

/-- **The deployed boundary**: the check's own decoders of its evidence and its commitment. -/
def Boundary.bytes : Boundary where
  opening m := do (NetworkVerifier.Records.protocol.evidence (← bytes? m)).toOption
  records m := do (NetworkVerifier.Records.protocol.commitment (← bytes? m)).toOption

variable {I : Inputs} {X : Type}

/-- **The records check as Core's network graph.** The attester sends `observe` of its own observation, and the verifier
tests it against the opening it reads in the declaration. -/
def attested (B : Boundary) (p : Params) (attester v : Party) (input : I attester X) (observe : X → Message) : Graph I 1 :=
  Rounds.network attester v input observe B.opening fun opening r => (B.records r).any (recordsAccept p opening)

/-! ## An accepted run -/

/-- The run's deliveries: the attester sends its report having read no message, and the verifier reads the declaration and
the report. -/
def deliveries (attester v : Party) (d report : Message) (i j : Nat) : Log :=
  [.turn i attester (some []) (some report), .turn j v (some [d, report]) (some [true])]

/-- A numbered step's turn: it reads its arguments in the scope, and the rest runs in the scope with its reply appended. -/
theorem played_step {a : Answers I} {i n : Nat} {O : Type} {op : Action I n} {args : Vector (Fin i) n}
    {rest : Dataflow (Action I) WireFn (Fin (i + 1)) O} {x : Fin i → Option Message} {h : Log}
    {y : O → Option Message} (ran : Played a (Dataflow.step op args rest) x h y) :
    ∃ j tail, h = .turn j op.party ((List.ofFn (x ∘ args.get)).mapM id)
        (answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) :: tail ∧
      Played a rest (fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) tail y := by
  obtain ⟨j, tail, rfl, r⟩ := Played.step.mp ran
  refine ⟨j, tail, rfl, ?_⟩
  have r := Played.rewire.mp r
  have e : ((Sum.elim x fun _ => answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) ∘ fun k : Fin (i + 1) =>
      if lt : k.val < i then Sum.inl ⟨k.val, lt⟩ else Sum.inr ()) = fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id) := by
    funext k
    simp only [Function.comp]
    split <;> rfl
  exact e ▸ r

/-- Where the report comes from: `observe` of the attester's input, or, where the adversary answers for the attester, any
message. -/
def Sent (a : Answers I) (attester : Party) (input : I attester X) (observe : X → Message) (i : Nat) (report : Message) :
    Prop :=
  (attester ≠ a.prover → ∃ x, a.input i input = some x ∧ observe x = report) ∧
    (attester = a.prover → a.reply i = some report)

/-- **An accepted run of `Rounds.network` is one report the test accepted**, against any prover that is not the verifier. -/
theorem network_accepted {S : Type} {attester v : Party} {input : I attester X} {observe : X → Message}
    {select : Message → Option S} {check : S → Message → Bool} {a : Answers I} (hv : v ≠ a.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played a (Rounds.network attester v input observe select check) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ s report i j, select d = some s ∧ check s report = true ∧ h = deliveries attester v d report i j ∧
      Sent a attester input observe i report := by
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold Rounds.network at ran
  obtain ⟨i, t0, rfl, r0⟩ := played_step ran
  generalize h0 : answer a i _ _ = m0 at r0
  obtain ⟨j, t1, rfl, r1⟩ := played_step r0
  generalize h1 : answer a j _ _ = m1 at r1
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r1
  clear ran r0 r1
  simp +decide [List.ofFn_succ, Vector.get] at h0 h1 yes
  subst yes
  cases m0 with
  | none => simp [answer] at h1
  | some report =>
    simp [answer, hvb, Action.test, Action.respond, PrivateInput.respond, onStatement] at h1
    obtain ⟨s, hs, ok⟩ := (Option.any_eq_true _ _).1 (List.cons.inj (Option.some.inj h1)).1
    refine ⟨s, report, i, j, hs, ok, rfl, fun other => ?_, fun same => ?_⟩
    · have : (attester == a.prover) = false := beq_eq_false_iff_ne.mpr other
      simp [answer, this, Action.source, Action.respond, PrivateInput.respond] at h0
      change ((a.input i input).bind fun x => some (observe x)) = some report at h0
      obtain ⟨x, hx, h0⟩ := Option.bind_eq_some_iff.mp h0
      exact ⟨x, hx, Option.some.inj h0⟩
    · simpa [answer, same, Action.source] using h0

/-- **An accepted run of the graph is an accept of the deployed check** on the opening its declaration holds and the records
its report holds, the declaration being the run's input and the report the one message sent before the verdict. -/
theorem attested_accepted {B : Boundary} {p : Params} {attester v : Party} {input : I attester X} {observe : X → Message}
    {a : Answers I} (hv : v ≠ a.prover) {d : Message} {h : Log} {out : Unit → Option Message}
    (ran : Played a (attested B p attester v input observe) (fun _ => some d) h out) (yes : out () = some [true]) :
    ∃ opening c report i j, B.opening d = some opening ∧ B.records report = some c ∧
      (∃ pub prof, protocol.check p c opening = .accept pub prof) ∧ h = deliveries attester v d report i j ∧
      Sent a attester input observe i report := by
  obtain ⟨opening, report, i, j, hd, ok, hh, sent⟩ := network_accepted hv ran yes
  obtain ⟨c, hc, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨opening, c, report, i, j, hd, hc, recordsAccept_iff.1 ok, hh, sent⟩

end Verity.Constructions.Network
