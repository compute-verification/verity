import verity.protocols.accounting.compute.PoUW
import security.Proofs.Protocols.Execution
import verity.protocols.Encoding
import PouwPearlPlus.Protocol
import Proofs.Constructions.Pouw.Coins

/-!
# PoUW, the algorithm: Pearl+ as Core's proof-of-useful-work graph

Pearl+ is `Rounds.pouw` with the deployed check as its test. The order of the five steps is Core's:

    salt     = verifier.challenge()                      -- after the declaration: the epoch's coins
    ticket   = prover.commit(salt)                       -- the retained passes' manifests
    sample   = verifier.challenge(after = ticket)
    openings = prover.open(salt, sample)
    verifier.check(declaration, salt, ticket, sample, openings)

`Declaration` is what the check reads in the declaration, `Params` the check's own parameters, `Boundary` how each
message is the deployed check's value, and `accepts` the deployed `check` on them. `Transcript` is an accepted run's five messages, and `accepted` gives it from a run
of the graph against any prover.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus
open Lean (Json)

/-- What the check reads in the declaration: the window record's declared part, its header and the entries that
register the fixed operands (none: the run's operands are declared nowhere, and its accept ties them to nothing), the rounds the passes are, the dropped rounds and
the window's class. -/
structure Declaration where
  window : Option Json := none
  rounds : Option (List Nat) := none
  dropped : List Nat := []
  load : Option LoadClass := none

/-- The check's own parameters, fixed with the graph and declared by no message: the number of samples, and whether the
passes are read as a test instance's, which credits nothing. -/
structure Params where
  draws : Nat
  testInstance : Bool := false

/-- The prover's openings of the tiles asked for, (pass, tile). They may read the ticket's manifests and the plan, as the
deployed opener does. -/
abbrev Opener := List Json → Plan → Nat → Nat → Except String TileOpening

/-- Each message of the graph as the deployed check's value. -/
structure Boundary where
  coins : Message → Option EpochCoins
  manifests : Message → Option (List Json)
  source : Message → Option ByteArray
  opener : Message → Option Opener

/-- A registered value's entry, as a window record holds it. -/
def registered (value : String) (e : TieEntry) : Json :=
  Json.mkObj (("value", .str value) ::
    e.map fun (k, x) => (k, match x with | .str s => .str s | .nat n => .num ⟨n, 0⟩))

/-- A record's entry of value `v`, where that is a string with a tie's prefix. -/
def tieKeyOf (v : Option Json) (e : Json) : Option (String × Json) :=
  match v with
  | some (.str v) => if TIE_PREFIXES.any (fun t => v.startsWith t) then some (v, e) else none
  | _ => none

/-- A record's entry as `tieOf` reads it: its value, where that is a string with a tie's prefix. -/
def tieKey (e : Json) : Option (String × Json) :=
  tieKeyOf (match e with | .obj _ => get? e "value" | _ => none) e

/-- The calls' entries the boundary computes: the deployed `tieEntries` on the ticket's manifests as loaded under the
coins, less any that `tieOf` would read as a fixed operand's. -/
def windowCalls (coins : EpochCoins) (manifests : List Json) (rounds : Option (List Nat)) : List Json :=
  (((do
    let passes ← manifests.mapM fun m => (load coins m).toOption.map (m, ·)
    (tieEntries passes rounds false).toOption).getD []).map fun (v, e) => registered v e).filter fun e =>
      !((tieKey e).any fun (kv : String × Json) => kv.1.startsWith "pearl-b/")

/-- The entries a declaration's record registers. -/
def declaredEntries (declared : Json) : Array Json :=
  match get? declared "registered" with | some (.arr es) => es | _ => #[]

/-- **The window record the check reads, assembled by the boundary.** The declaration carries the record's header and
its fixed operands' entries (`pearl-b/`), all free of the salt. The calls' entries (`pearl-a/`, `pearl-y/`) are computed
here by the deployed `tieEntries` from the ticket's manifests, loaded under the coins (`windowCalls`); nothing the
ticket sends is read as an entry, and no computed entry as a fixed operand's.

**A change to the protocol's boundary, by name: the record is assembled.** A call's entry hashes the salt and holds the
ticket's roots (`Tie.lean:140`, `Tie.lean:141`), so no record with calls precedes the first challenge; and `tieOf`
(`Tie.lean:158`) cannot tell who supplied an entry, so a record joined from entries the ticket sends would accept a fixed
operand first stated after the salt. The deployed record's header also holds the salt; this one omits it, and its digest
is not the deployed record's. -/
def windowOf (declared : Json) (coins : EpochCoins) (manifests : List Json) (rounds : Option (List Nat)) : Json :=
  Json.mkObj [("format", (get? declared "format").getD .null), ("window", (get? declared "window").getD .null),
    ("registered", .arr ((windowCalls coins manifests rounds).toArray ++ declaredEntries declared))]

/-- The deployed check's input: its parameters, the declaration's fields, the salt's coins, the ticket's manifests and
the sample's source, the window record assembled from the declaration's part (`windowOf`). -/
def inputOf (P : Params) (s : Declaration) (coins : EpochCoins) (manifests : List Json) (source : ByteArray) : Input :=
  { coins, manifests, draws := P.draws, source := some source,
    tie := s.window.map (windowOf · coins manifests s.rounds), load := s.load, rounds := s.rounds, dropped := s.dropped,
    testInstance := P.testInstance }

/-- An accepted run's messages as the deployed check read them. -/
structure Decoded (B : Boundary) (P : Params) (s : Declaration) (salt ticket sample openings : Message) where
  coins : EpochCoins
  manifests : List Json
  source : ByteArray
  opener : Opener
  plan : Plan
  salt_eq : B.coins salt = some coins
  ticket_eq : B.manifests ticket = some manifests
  sample_eq : B.source sample = some source
  openings_eq : B.opener openings = some opener
  planned : PouwVerifier.PearlPlus.plan (inputOf P s coins manifests source) = .ok plan
  accept : (check (inputOf P s coins manifests source) (opener manifests plan)).accept = true

/-- The verifier's test: the deployed `check` accepts the decoded messages. -/
def Boundary.accepts (B : Boundary) (P : Params) (s : Declaration) : List Message → Bool
  | [salt, ticket, sample, openings] =>
    (B.coins salt).any fun c => (B.manifests ticket).any fun m => (B.source sample).any fun src =>
      (B.opener openings).any fun o =>
        match plan (inputOf P s c m src) with
        | .ok pl => (check (inputOf P s c m src) (o m pl)).accept
        | .error _ => false
  | _ => false

theorem Boundary.decoded {B : Boundary} {P : Params} {s : Declaration} {salt ticket sample openings : Message}
    (h : B.accepts P s [salt, ticket, sample, openings] = true) :
    Nonempty (Decoded B P s salt ticket sample openings) := by
  obtain ⟨c, hc, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨m, hm, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨src, hs, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨o, ho, h⟩ := (Option.any_eq_true _ _).1 h
  split at h
  · rename_i pl hpl
    exact ⟨⟨c, m, src, o, pl, hc, hm, hs, ho, hpl, h⟩⟩
  · cases h

/-! ## The messages as the real prover's bytes -/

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

/-- Byte strings in sequence, each after its length as eight big-endian bytes. -/
def frames? (b : ByteArray) : Option (List ByteArray) :=
  let rec go (fuel at_ : Nat) : Option (List ByteArray) :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
      if at_ = b.size then some [] else
      if at_ + 8 ≤ b.size then
        let n := (b.extract at_ (at_ + 8)).foldl (fun n x => n * 256 + x.toNat) 0
        if at_ + 8 + n ≤ b.size then (go fuel (at_ + 8 + n)).map (b.extract (at_ + 8) (at_ + 8 + n) :: ·) else none
      else none
  go (b.size + 1) 0

/-- **The deployed boundary.** The first challenge is the verifier's 224 uniform bytes for epoch 0's salt coin and its
hiding bytes (`Coins.ofChallenge?`), from which the boundary derives the coin commitment the deployed check reads; the
prover, holding the challenge, forms the salt coin's opening its manifests carry (`Coins.opening`). The ticket is the
canonical JSON list of the retained passes' manifests, the sample the source of the sample's key, and the openings the
deployed evidence (`Protocol.evidenceOf`) followed by the blobs it names (`Protocol.opener`).

**A change to the protocol's boundary, by name: the challenge reveals the salt coin.** The deployed challenger
publishes the commitment and opens the salt coin after the fixed operands' root; here the prover reads the salt coin at
the first challenge. The check and the bytes a prover sends do not change. The sampling coin's leaf is of zero bytes: no
Pearl+ run opens it, since with no coin record held and no verdict of record the sample's key is `drawKey` of the source
the second challenge gives (`afterTie`, `Check.lean`: `i.source` where `i.held` is `none`), and `PouwCommit.drawCoin` is
not called. -/
def Boundary.bytes : Boundary where
  coins m := do some (.inproc ((← Coins.ofChallenge? (← bytes? m)).commitment 0))
  manifests m := do
    match ← (Core.canonicalJson (← bytes? m)).toOption with
    | .arr ms => if ms.isEmpty then none else some ms.toList
    | _ => none
  source := bytes?
  opener m := do
    match ← frames? (← bytes? m) with
    | [] => none
    | e :: blobs =>
      let e ← (Protocol.evidenceOf e).toOption
      some fun manifests pl => Protocol.opener
        { manifests, record := .empty, window := .null, windowDigest := .empty, rounds := none, dropped := [],
          bytes := .empty } e (Core.Blobs.ofArray blobs.toArray) pl

variable {I : Inputs} {X : Type}

/-- **Pearl+**: Core's five steps, the test the deployed check on what `select` reads in the declaration. -/
def pearl (B : Boundary) (P : Params) (select : Message → Option Declaration) (p v : Party) (witness : I p X)
    (salt sample : I v Message × Nat) (commit : X → Message → Option Message)
    (open_ : X → Message → Message → Option Message) : Graph I 1 :=
  Rounds.pouw p v witness salt sample commit open_ (onStatement select (B.accepts P))

/-- The five messages of a run, in the order sent. -/
structure Transcript where
  declaration : Message
  salt : Message
  ticket : Message
  sample : Message
  openings : Message

/-- The run's deliveries: each turn's party, what it had read, and what it sent. The ticket's turn reads the salt and not
the sample, which is drawn at the next turn. -/
def Transcript.log (t : Transcript) (p v : Party) (i : Fin 5 → Nat) : Log :=
  [.turn (i 0) v (some [t.declaration]) (some t.salt),
   .turn (i 1) p (some [t.salt]) (some t.ticket),
   .turn (i 2) v (some [t.ticket]) (some t.sample),
   .turn (i 3) p (some [t.salt, t.sample]) (some t.openings),
   .turn (i 4) v (some [t.declaration, t.salt, t.ticket, t.sample, t.openings]) (some [true])]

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

/-- **An accepted run of `Rounds.pouw` is its five messages**, against any prover: the salt and the sample are the
verifier's own inputs at their widths, the ticket and the openings the prover's replies, and the test holds of them. -/
theorem pouw_accepted {p v : Party} {witness : I p X} {salt sample : I v Message × Nat}
    {form : X → Message → Option Message} {opening : X → Message → Message → Option Message}
    {test : List Message → Bool} {a : Answers I} (hp : p = a.prover) (hv : v ≠ a.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played a (Rounds.pouw p v witness salt sample form opening test) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (t : Transcript) (i : Fin 5 → Nat), t.declaration = d ∧ h = t.log p v i ∧
      a.input (i 0) salt.1 = some t.salt ∧ t.salt.length = salt.2 ∧ a.reply (i 1) = some t.ticket ∧
      a.input (i 2) sample.1 = some t.sample ∧ t.sample.length = sample.2 ∧ a.reply (i 3) = some t.openings ∧
      test [d, t.salt, t.ticket, t.sample, t.openings] = true := by
  subst hp
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold Rounds.pouw at ran
  obtain ⟨i0, t0, rfl, r0⟩ := played_step ran
  generalize h0 : answer a i0 _ _ = m0 at r0
  obtain ⟨i1, t1, rfl, r1⟩ := played_step r0
  generalize h1 : answer a i1 _ _ = m1 at r1
  obtain ⟨i2, t2, rfl, r2⟩ := played_step r1
  generalize h2 : answer a i2 _ _ = m2 at r2
  obtain ⟨i3, t3, rfl, r3⟩ := played_step r2
  generalize h3 : answer a i3 _ _ = m3 at r3
  obtain ⟨i4, t4, rfl, r4⟩ := played_step r3
  generalize h4 : answer a i4 _ _ = m4 at r4
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r4
  clear ran r0 r1 r2 r3 r4
  simp +decide [List.ofFn_succ, Vector.get] at h0 h1 h2 h3 h4 yes ⊢
  subst yes
  cases m0 <;> cases m1 <;> cases m2 <;> cases m3 <;>
    simp [answer, hvb, Action.test, Action.challenge, Action.reply, Action.reply₂, Action.ofFn, Action.respond,
      PrivateInput.respond] at h0 h1 h2 h3 h4
  rename_i s tk c o
  change Option.bind (a.input i0 salt.1) _ = _ at h0
  change Option.bind (a.input i2 sample.1) _ = _ at h2
  change some [test _] = some [true] at h4
  obtain ⟨s', e0, h0⟩ := Option.bind_eq_some_iff.mp h0
  obtain ⟨c', e2, h2⟩ := Option.bind_eq_some_iff.mp h2
  split at h0 <;> cases h0
  split at h2 <;> cases h2
  exact ⟨⟨d, s, tk, c, o⟩, rfl, (fun | 0 => i0 | 1 => i1 | 2 => i2 | 3 => i3 | 4 => i4), rfl, e0, ‹_›, h1, e2, ‹_›, h3,
    by simpa using h4⟩

/-- An accepted run of Pearl+: its messages, what `select` reads in its declaration, and the check's reading of them. -/
structure AcceptedRun (B : Boundary) (P : Params) (select : Message → Option Declaration) where
  transcript : Transcript
  declared : Declaration
  selected : select transcript.declaration = some declared
  decoded : Decoded B P declared transcript.salt transcript.ticket transcript.sample transcript.openings

namespace AcceptedRun

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} (r : AcceptedRun B P select)

/-- The deployed check's input and openings in the run. -/
def input : Input := inputOf P r.declared r.decoded.coins r.decoded.manifests r.decoded.source
def opener : Nat → Nat → Except String TileOpening := r.decoded.opener r.decoded.manifests r.decoded.plan

/-- The retained passes the ticket commits, as the check loads them under the salt's coins. -/
def passes : List Pass := r.decoded.plan.passes

end AcceptedRun

/-- **An accepted run of the graph is an accepted run of Pearl+**, against any prover. -/
theorem pearl_accepted {B : Boundary} {P : Params} {select : Message → Option Declaration} {p v : Party} {witness : I p X}
    {salt sample : I v Message × Nat} {commit : X → Message → Option Message}
    {open_ : X → Message → Message → Option Message} {a : Answers I} (hp : p = a.prover) (hv : v ≠ a.prover)
    {d : Message} {h : Log} {out : Unit → Option Message}
    (ran : Played a (pearl B P select p v witness salt sample commit open_) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (r : AcceptedRun B P select) (i : Fin 5 → Nat), r.transcript.declaration = d ∧ h = r.transcript.log p v i ∧
      a.input (i 0) salt.1 = some r.transcript.salt ∧ a.reply (i 1) = some r.transcript.ticket ∧
      a.input (i 2) sample.1 = some r.transcript.sample ∧ a.reply (i 3) = some r.transcript.openings := by
  obtain ⟨t, i, rfl, hh, hs, -, ht, hc, -, ho, ok⟩ := pouw_accepted hp hv ran yes
  obtain ⟨s, hsel, ok⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨D⟩ := Boundary.decoded ok
  exact ⟨⟨t, s, hsel, D⟩, i, rfl, hh, hs, ht, hc, ho⟩

end Verity.Constructions.Pouw
