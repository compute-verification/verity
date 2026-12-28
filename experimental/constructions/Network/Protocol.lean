import verity.protocols.accounting.Attestation

/-! Network accounting, by attested records: the messages, the verifier's check of one period, and
    the protocol as a graph of Core's.

    A period is a sequence of windows of one link. The developer declares a registration for each
    window; the attester signs, for each window, a certificate of each of the link's three records and
    the head of the rows it committed in each direction; the verifier holds each signed head to the
    window's registration.

    Core's `Rounds.network` fixes the declaration before the report. Here the registrations name the
    roots the attester signed, so the report is first; the graph is built from Core's actions, and
    Core lacks no primitive. -/
set_option autoImplicit false
namespace Constructions.Network
open Rounds

/-- An end of the link a record is of: the requests', the responses', the refused connections'. -/
inductive End where
  | ingress
  | egress
  | fails
  deriving DecidableEq, Repr

/-- What a signature of the attester is for: a session of its key, an end of the link, and the
    window in that session's own numbers. -/
structure Stamp (Word : Type) where
  session : Word
  «end» : End
  window : Nat
  deriving DecidableEq

/-- What a deployment fixes. Words are digests, roots and sessions; a registration is the developer's
    record of what a window's audited circuit reads. The primitives: the attester's signature of a
    digest under a stamp (`verify`), the digest of a rows head (`head`: the stamp, the schedule, the
    wiring, the root), the domain of a window's rows (`domain`: the stamp, the schedule), the
    commitment to a window's rows, one sequence of bits a tick (`commit`), a registration's digest
    (`id`) and whether it names a root under a domain (`names`). No law is taken: each failure of a
    primitive is a break a theorem returns. -/
structure Scheme where
  Word : Type
  Key : Type
  Sig : Type
  Reg : Type
  [eq : DecidableEq Word]
  verify : Key → Stamp Word → Word → Sig → Bool
  head : Stamp Word → Word → Word → Word → Word
  domain : Stamp Word → Word → Word
  commit : List (List Bool) → Word
  id : Reg → Word
  names : Reg → Word → Word → Bool

attribute [instance] Scheme.eq

variable (S : Scheme)

/-- A session of the attester's key: it signs the windows from `start` up to the next entry's. -/
structure Entry where
  key : S.Key
  session : S.Word
  start : Nat

/-- What is fixed before any message: the attester's entries in order of their starts, the period's
    first window and how many it has, the schedule's digest, and the units of a window's audit. -/
structure Params where
  entries : List (Entry S)
  first : Nat
  windows : Nat
  schedule : S.Word
  units : Nat

/-- The developer's declaration: a registration for each window and for each compute audit. -/
structure Declaration where
  windows : List S.Reg
  audits : List S.Reg

/-- A certificate of a record: its digest, which the check opens nowhere, and the signature. -/
structure Certificate where
  digest : S.Word
  signature : S.Sig

/-- The signed head of the rows of one direction: their root, the wiring digest, the signature. -/
structure Rows where
  root : S.Word
  wiring : S.Word
  signature : S.Sig

/-- The attester's report of one window: the certificates of the ingress, egress and fails records,
    then the rows of ingress and of egress. -/
structure Phase where
  certificates : List (Certificate S)
  rows : List (Rows S)

/-- An audit's answer as the check reads it: the registration it is for, its verdict, its units. -/
structure Answer where
  of : S.Word
  accept : Bool
  units : Nat

/-- The answers: one for each window's audit and one for each compute audit. -/
structure Answers where
  windows : List (Answer S)
  audits : List (Answer S)

variable {S}

/-- The entry a window picks: the last whose start is at most the window. -/
def entryAt (p : Params S) (w : Nat) : Option (Entry S) := (p.entries.filter (·.start ≤ w)).getLast?

/-- The stamp of an end at window `w` of the period, under the entry the window picks. -/
def Entry.stamp (e : Entry S) (d : End) (w : Nat) : Stamp S.Word := ⟨e.session, d, w - e.start⟩

/-- The certificate is the entry's key's for this end and window, over its own digest. -/
def certified (e : Entry S) (w : Nat) (d : End) (c : Certificate S) : Bool :=
  S.verify e.key (e.stamp d w) c.digest c.signature

/-- **The rows clause**: the entry's key signed the head of these rows for this direction and window
    under the schedule, and the registration names their root under that window's domain. -/
def held (p : Params S) (e : Entry S) (w : Nat) (reg : S.Reg) (d : End) (r : Rows S) : Bool :=
  S.verify e.key (e.stamp d w) (S.head (e.stamp d w) p.schedule r.wiring r.root) r.signature &&
    S.names reg r.root (S.domain (e.stamp d w) p.schedule)

/-- The answer is for this registration, accepts, and where a number of units is asked, has it. -/
def answered (reg : S.Reg) (units : Option Nat) (a : Answer S) : Bool :=
  a.of == S.id reg && a.accept && units.all (· == a.units)

/-- The check of window `w`: three certificates, the rows of ingress and egress held to the
    registration, and the answer of the window's audit. -/
def window (p : Params S) (w : Nat) (reg : S.Reg) (x : Phase S) (a : Answer S) : Bool :=
  (entryAt p w).any fun e =>
    (match x.certificates with
      | [i, o, f] => certified e w .ingress i && certified e w .egress o && certified e w .fails f
      | _ => false) &&
    (match x.rows with
      | [i, o] => held p e w reg .ingress i && held p e w reg .egress o
      | _ => false) &&
    answered reg (some p.units) a

/-- The windows in order, the first at `w`. -/
def windowsFrom (p : Params S) : Nat → List S.Reg → List (Phase S) → List (Answer S) → Bool
  | _, [], [], [] => true
  | w, reg :: regs, x :: xs, a :: as => window p w reg x a && windowsFrom p (w + 1) regs xs as
  | _, _, _, _ => false

/-- Each compute audit's answer is for its registration and accepts. -/
def audits : List S.Reg → List (Answer S) → Bool
  | [], [] => true
  | reg :: regs, a :: as => answered reg none a && audits regs as
  | _, _ => false

/-- **The verifier's check of a period.** -/
def accepts (p : Params S) (d : Declaration S) (r : List (Phase S)) (a : Answers S) : Bool :=
  d.windows.length == p.windows && windowsFrom p p.first d.windows r a.windows && audits d.audits a.audits

/-- How each message of the graph is read. The deployed bytes are one such reading. -/
structure Wire (S : Scheme) where
  declaration : Message → Option (Declaration S)
  report : Message → Option (List (Phase S))
  answers : Message → Option (Answers S)

/-- The verifier's test on the report, the declaration and the answers. -/
def verdict (K : Wire S) (p : Params S) : List Message → Bool
  | [r, d, a] => (K.report r).any fun r => (K.declaration d).any fun d => (K.answers a).any (accepts p d r)
  | _ => false

variable {I : Inputs} {X Y : Type}

/-- **The protocol**, in the order of a deployment. The attester sends its report, having read no
    message. The prover declares its registrations, which name the report's roots. The verifier
    flips the coins of the audits, which this check does not read: they mark that the declaration
    is fixed before them. The prover sends the audits' answers, and the verifier tests the report,
    the declaration and the answers. -/
def graph (K : Wire S) (p : Params S) (attester prover v : Party) (seen : I attester X) (observe : X → Message)
    (work : I prover Y) (declare : Y → Message → Option Message) (coin : I v Message × Nat)
    (answer : Y → List Message → Option Message) : Graph I 0 :=
  .step (.source attester seen observe) #v[] <|
  .step (.reply prover work declare) #v[0] <|
  .step (.challenge v coin) #v[1] <|
  .step (.ofFn prover (.ask work) fun y xs => answer y (List.ofFn xs)) #v[0,1,2] <|
  .step (.test v (verdict K p)) #v[0,1,3] (.ret fun _ => 4)

end Constructions.Network
