import Flock.RecVStar
import Flock.With.Verify
import evidence.Constructions.Flock.Plain
import evidence.Constructions.Flock.Rounds

/-! The verifier of the interaction in Rounds. It fixes the statement and
    the schedule before the first message, writes the session record from
    the messages it received and its own coins, and applies Plain.check,
    which runs `_root_.Flock.verify`. Nothing here reads a recorded session. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open _root_.Flock
open Lean (Json)

/-- The shape of the interaction. It depends on the registered circuit and
    the number of sampled blocks, not on which blocks or on any message. -/
structure Schedule where
  /-- the F128 coins of each round of one repetition -/
  plan : List Nat
  points : Nat
  /-- coordinates of one link point -/
  mPts : Nat
  /-- the bytes of one proof frame -/
  bound : Nat
  deriving BEq, Repr

/-- What the verifier fixes before the interaction. -/
structure Setting where
  profile : Plain.Profile
  sample : Json
  spec : SessionSpec
  /-- the verifier's Hello, without the prover's nonce -/
  hello : Json
  schedule : Schedule

/-- The bytes of one level's openings: q rows of the given width, their
    sibling digests of H bytes and their salts. -/
def levelBytes (H : Nat) (salt : Option Nat) (l : Level) (width : Nat) : Nat :=
  16 + l.q*(8 + 16*width + H*(l.d - l.cap)) + match salt with
    | none => 0
    | some n => 8 + l.q*n

/-- The most bytes a proof file of a shape takes. Every field's length is the
    shape's but the PCS parameters', which take at most 41. -/
def proofBytes (sh : Shape) : Nat :=
  let R := sh.sched.levels.size - 1
  let level := fun i => sh.sched.levels.getD i default
  let cap := fun i => 8 + 2^(level i).cap*sh.hashLen
  let opened := fun i width => levelBytes sh.hashLen sh.saltLen (level i) width
  -- the root's cap, the parameters, the zerocheck, the lincheck and the ring switches
  let outer := cap 0 + 42 + (2120 + 32*(sh.m - 6)) + (1040 + 32*(sh.kLog - 6)) + (8 + 2064*sh.claims)
  -- Ligerito's caps, openings, last word, messages, nonces and values
  let caps := cap 0 + ((List.range R).map fun i => cap (i+1)).sum
  let openings := opened 0 (2^(level 0).lanes) +
    ((List.range (R - 1)).map fun i => opened (i+1) 16).sum + opened R 16
  outer + caps + openings + 16*2^(sh.sched.ext + 1) + 64*(sh.sched.k0 + 8 + 7*(R - 1)) + 72*R + 160

/-- The bytes of one proof frame of a statement: its tag, the table's name, the
    repetition, two lengths and the proof file. -/
def frameBytes (p : Plain.Profile) (spec : SessionSpec) (t : Stmt) : Nat :=
  13 + p.files.tags.table.toUTF8.size + proofBytes
    (repFileShape (Setup.ofCircuit t) ((fast100 t.m).getD default) (spec.points*t.regions.size))

/-- What a profile of Flock is at Core's rounds: the operations in which the
    plain and the masked one differ. -/
structure Ops where
  setup : Plain.Profile → Json → V (SessionSpec × Stmt)
  verify : Plain.Profile → Json → String → Array ByteArray → V Unit
  /-- the rounds of one repetition, given the number of claims -/
  repRounds : Stmt → Nat → Option (Array RecVStar.SchedRound)
  /-- the bytes of one proof frame -/
  frameBytes : Plain.Profile → SessionSpec → Stmt → Nat

def _root_.Verity.Flock.Plain.ops : Ops :=
  ⟨Plain.setup,Plain.verify,fun t claims => RecVStar.repRounds t.m t.c.kLog claims,frameBytes⟩

def settingWith (o : Ops) (p : Plain.Profile) (sample : Json) (bound : Nat) : V Setting := do
  let (spec,t) ← o.setup p sample
  let hello ← JsonParse.parse spec.hello
  let some rounds := o.repRounds t (2 + spec.points*t.regions.size)
    | throw "no round schedule"
  return ⟨p,sample,spec,hello,⟨((rounds.map (·.1)).filter (· != 0)).toList,spec.points,spec.mPts,bound⟩⟩

def setting (p : Plain.Profile) (sample : Json) (bound : Nat) : V Setting :=
  inlined% settingWith Plain.ops p sample bound

theorem setting_eq : setting = settingWith Plain.ops := rfl

/-- The setting whose proof frames are as long as its circuit's proofs need.
    Core's rounds fix every message's length before the interaction, so a
    proof is sent in a frame of fixed length and padded to it. The length is
    the circuit's and the number of sampled blocks', not the witness's. -/
def fittedWith (o : Ops) (p : Plain.Profile) (sample : Json)
    (setting : Plain.Profile → Json → Nat → V Setting := settingWith o) : V Setting := do
  let (spec,t) ← o.setup p sample
  unless o.frameBytes p spec t < 2^32 do throw "the proof frame is too long"
  setting p sample (o.frameBytes p spec t)

def fitted (p : Plain.Profile) (sample : Json) : V Setting := inlined% fittedWith Plain.ops p sample setting

theorem fitted_eq (p : Plain.Profile) (sample : Json) : fitted p sample = fittedWith Plain.ops p sample := rfl

/-- Positions 0 to 4 are the nonce, the coin tree's root and key, the
    commitment root_B, the link points and the link values. The verifier
    refuses a key whose last bit is set, so position 1 draws every bit but
    that one. No opening of the coin tree is checked here, so the message at
    position 1 binds no later coin. Then come the
    rounds of repetition 0, those of repetition 1 and the two proof frames. -/
def Schedule.turns (s : Schedule) : List Turn :=
  let rep := s.plan.flatMap fun n => [Turn.reply,.coins (128*n)]
  [.reply,.coins (8*320-1),.reply,.coins (128*(s.points*s.mPts)),.reply] ++ rep ++ rep ++
    [.reply,.reply]

/-- The position of repetition r's round k. Its coins follow it. -/
def Schedule.place (s : Schedule) (r k : Nat) : Nat := 5 + 2*(r*s.plan.length + k)


/-- The verifier's coin turns: the position and the width of each. -/
def Schedule.coinTurns (s : Schedule) : List (Nat × Nat) :=
  s.turns.zipIdx.filterMap fun
    | (.coins bits,i) => some (i,bits)
    | _ => none

/-- The coins of one run: for each coin turn, as many bits as it draws. -/
abbrev Coins (s : Schedule) := (k : Fin s.coinTurns.length) → Bits (s.coinTurns.get k).2

/-- The coins drawn at a position. None where the schedule draws none. -/
def Coins.at {s : Schedule} (c : Coins s) (position : Nat) : Option Rounds.Message :=
  (List.finRange s.coinTurns.length).findSome? fun k =>
    if (s.coinTurns.get k).1 = position then some (List.ofFn (c k)) else none

/-- The verifier's answers in a run with these coins, when the
    interaction starts at `start`. The prover's requests get none. -/
def Coins.provide {s : Schedule} (c : Coins s) (start : Nat := 0) {p : Rounds.Party} {α : Type} : Ask p α → Option α
  | .coins i => if start ≤ i then c.at (i - start) else none
  | .reply _ => none

def hex (b : ByteArray) : Json := .str (hexOf b)
def digest (b : ByteArray) : Json := hex (Sha512.hash b)
/-- A message carries a field element as 16 little-endian bytes. The record
    writes its hexadecimal digits from the most significant one. -/
def elements (b : ByteArray) : Json :=
  .arr ((Array.range (b.size/16)).map fun i => hex ⟨(b.extract (16*i) (16*i+16)).data.reverse⟩)

/-- The session record in the form `Record.decode` reads. Σ and the sample
    are the verifier's own. Every other field is a message or its digest. -/
def record (s : Setting) (m : Array ByteArray) (proofs : Array ByteArray) : V String := do
  let get := fun i => m.getD i .empty
  let t := s.profile.files.tags.table
  let tree : CoinTree.Spec := Zk.coinSpec #[t]
  let root := get 2
  let half := 16*s.spec.mPts
  let streams := #[0,1].map fun r => Json.mkObj [("stream",.str s!"{t}/rep{r}"),("parent",.str ""),
    ("label",.str (s.spec.domain t r)),("at",Lean.toJson 0),("root_sha512",digest root),
    ("rounds",.arr (s.schedule.plan.toArray.mapIdx fun k n =>
      let msg := get (s.schedule.place r k)
      Json.mkObj [("k",Lean.toJson k),("n",Lean.toJson n),("msg",hex msg),("msg_len",Lean.toJson msg.size),
        ("msg_sha512",digest msg),("coins",elements (get (s.schedule.place r k + 1)))]))]
  let own := (s.hello.getObjVal? "coins").toOption.getD .null
  let hello ← canon (s.hello.setObjVal! "coins" (own.setObjVal! "nonce" (hex (get 0))))
  canon (.mkObj [("kind",.str "flock-live-session/v1"),("aborted",.null),("hello",.str hello),
    ("coin_tree",.mkObj [("root",hex ((get 1).extract 0 64)),("key",hex ((get 1).extract 64 320)),
      ("nonce",hex (get 0)),("spec",tree.toJson)]),
    ("config",.mkObj [("require_link",.bool true)]),("link_mode",.str "exchange"),
    ("link",.mkObj [("mode",.str "exchange"),("sigma",hex s.spec.sigma),
      ("root_b",.mkObj [(t,hex root)]),("root_b_sha512",.mkObj [(t,digest root)]),
      ("root_f",hex s.spec.sigma),("root_f_sha512",digest s.spec.sigma),
      ("publics",.mkObj []),("publics_sha512",.mkObj []),
      ("points",.arr #[elements ((get 3).extract 0 half),elements ((get 3).extract half (2*half))]),
      ("y",elements (get 4))]),
    ("link_sha512",digest (s.spec.sigma ++ root ++ get 3 ++ get 4)),
    ("proof_sha512",.arr (proofs.mapIdx fun r b =>
      .mkObj [("stream",.str s!"{t}/rep{r}"),("sha512",digest b)])),
    ("streams",.arr streams),("unit_draw",s.sample)])

/-- Every message as bytes. The key's last bit, which position 1 does not
    draw, is zero. -/
def bytes (messages : List Rounds.Message) : Option (List ByteArray) :=
  (messages.modify 1 (· ++ [false])).mapM toBytes

/-- The verifier's decision on every message of the interaction, in order.
    The record needs the decoded proofs, so this decodes the frames once and
    continues with the profile's verifier. -/
def decisionWith (o : Ops) (s : Setting) (messages : List Rounds.Message) : V Unit := do
  let some m := bytes messages | throw "a message is not a whole number of bytes"
  let m := m.toArray
  let a := m.getD (s.schedule.place 2 0) .empty
  let b := m.getD (s.schedule.place 2 0 + 1) .empty
  if h : 8*a.size = 8*s.schedule.bound ∧ 8*b.size = 8*s.schedule.bound then
    let frames : Bits (8*s.schedule.bound) × Bits (8*s.schedule.bound) :=
      (bitsOfBytes a ∘ Fin.cast h.1.symm,bitsOfBytes b ∘ Fin.cast h.2.symm)
    let proofs ← Plain.decode s.profile frames
    o.verify s.profile s.sample (← record s m proofs) proofs
  else throw "frame length"

/-- Continues as Plain.check does. See `checked`. -/
def decision (s : Setting) (messages : List Rounds.Message) : V Unit := inlined% decisionWith Plain.ops s messages

theorem decision_eq : decision = decisionWith Plain.ops := rfl

/-- One statement's interaction, then a verdict, as a Core protocol. -/
def protocolWith (o : Ops) (s : Setting) (decision : Setting → List Rounds.Message → V Unit := decisionWith o) :
    Rounds.Protocol Ask := argument s.schedule.turns fun ms => (decision s ms).isOk

/-- Flock for one statement as a Core protocol. -/
def protocol (s : Setting) : Rounds.Protocol Ask := inlined% protocolWith Plain.ops s decision

theorem protocol_eq (s : Setting) : protocol s = protocolWith Plain.ops s := rfl

section Laws
variable {s : Setting}

theorem bind_ok {α β : Type} {x : V α} {f : α → V β} {b : β} (h : (x >>= f) = .ok b) :
    ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error => cases h
  | ok a => exact ⟨a,rfl,h⟩

/-- After decoding, Plain.check is the call `decision` makes. -/
theorem checked {p : Plain.Profile} {sample : Json} {text : String} {n : Nat}
    {frames : Bits (8*n) × Bits (8*n)} {proofs : Array ByteArray} (h : Plain.decode p frames = .ok proofs) :
    Plain.check p sample text frames = Plain.verify p sample text proofs := by
  unfold Plain.check
  rw [h]
  rfl

private theorem verify_ok {p : Plain.Profile} {sample : Json} {text : String} {proofs : Array ByteArray}
    (h : Plain.verify p sample text proofs = .ok ()) :
    ∃ spec t, Plain.setup p sample = .ok (spec,t) ∧
      _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  unfold Plain.verify at h
  dsimp only at h
  split at h
  case isFalse => cases h
  obtain ⟨⟨spec,t⟩,ready,h⟩ := bind_ok h
  obtain ⟨_,verified,_⟩ := bind_ok h
  exact ⟨spec,t,ready,verified⟩

/-- The repository's verifier accepted the table set up for this statement,
    on the record written from these messages. -/
def Accepts (s : Setting) (messages : List Rounds.Message) : Prop :=
  ∃ m proofs text spec t, bytes messages = some m ∧
    record s m.toArray proofs = .ok text ∧
    Plain.setup s.profile s.sample = .ok (spec,t) ∧
    _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok ()

theorem decision_ok {messages : List Rounds.Message} (h : (decision s messages).isOk = true) :
    Accepts s messages := by
  cases e : decision s messages with
  | error => rw [e] at h; cases h
  | ok =>
    unfold decision at e
    split at e
    case h_2 => cases e
    rename_i m parsed
    dsimp only at e
    split at e
    case isFalse => cases e
    obtain ⟨proofs,_,e⟩ := bind_ok e
    obtain ⟨text,written,e⟩ := bind_ok e
    obtain ⟨spec,t,ready,verified⟩ := verify_ok e
    exact ⟨m,proofs,text,spec,t,parsed,written,ready,verified⟩

/-- Any prover: its replies are arbitrary and the verifier follows the
    protocol. A verdict of one means every message arrived and Flock's
    verifier accepted them. -/
theorem protocol_accepted {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact (protocol s) reply = .ok h)
    (one : h[s.schedule.turns.length]?.join = some [true]) :
    ∃ messages, (List.range s.schedule.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      Accepts s messages := by
  unfold protocol argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran one ⊢
  obtain ⟨messages,arrived,ok⟩ := (Rounds.verdict_one_of honest ran).mp one
  exact ⟨messages,arrived,decision_ok ok⟩

/-- One omitted reply or one missing coin leaves the verdict absent. -/
theorem protocol_absent {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact (protocol s) reply = .ok h)
    {i : Nat} (lt : i < s.schedule.turns.length) (omitted : h[i]?.join = none) :
    h[s.schedule.turns.length]?.join = none := by
  unfold protocol argument at ran
  rw [← interaction_length (turns := s.schedule.turns) [] 0] at ran lt ⊢
  exact Rounds.verdict_absent_of honest ran (List.mem_range.mpr lt) omitted

end Laws
end Verity.Flock.Argument
