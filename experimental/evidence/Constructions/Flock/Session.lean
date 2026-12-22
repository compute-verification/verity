import Flock.RecVStar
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

/-- What the verifier fixes before the interaction. -/
structure Setting where
  profile : Plain.Profile
  sample : Json
  spec : SessionSpec
  /-- the verifier's Hello, without the prover's nonce -/
  hello : Json
  /-- the F128 coins of each round of one repetition -/
  plan : List Nat
  /-- the bytes of one proof frame -/
  bound : Nat

def setting (p : Plain.Profile) (sample : Json) (bound : Nat := 5*2^17) : V Setting := do
  let (spec,t) ← Plain.setup p sample
  let hello ← JsonParse.parse spec.hello
  let some rounds := RecVStar.repRounds t.m t.c.kLog (2 + spec.points*t.regions.size)
    | throw "no round schedule"
  return ⟨p,sample,spec,hello,((rounds.map (·.1)).filter (· != 0)).toList,bound⟩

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

def Setting.schedule (s : Setting) : Schedule := ⟨s.plan,s.spec.points,s.spec.mPts,s.bound⟩

/-- Positions 0 to 4 are the nonce, the coin tree's root and key, the
    commitment root_B, the link points and the link values. Then come the
    rounds of repetition 0, those of repetition 1 and the two proof frames. -/
def Schedule.turns (s : Schedule) : List Turn :=
  let rep := s.plan.flatMap fun n => [Turn.reply,.coins (128*n)]
  [.reply,.coins (8*320),.reply,.coins (128*(s.points*s.mPts)),.reply] ++ rep ++ rep ++
    [.reply,.reply]

/-- The position of repetition r's round k. Its coins follow it. -/
def Schedule.place (s : Schedule) (r k : Nat) : Nat := 5 + 2*(r*s.plan.length + k)

def Setting.turns (s : Setting) : List Turn := s.schedule.turns
def Setting.place (s : Setting) (r k : Nat) : Nat := s.schedule.place r k

private def hex (b : ByteArray) : Json := .str (hexOf b)
private def digest (b : ByteArray) : Json := hex (Sha512.hash b)
/-- A message carries a field element as 16 little-endian bytes. The record
    writes its hexadecimal digits from the most significant one. -/
private def elements (b : ByteArray) : Json :=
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
    ("rounds",.arr (s.plan.toArray.mapIdx fun k n =>
      let msg := get (s.place r k)
      Json.mkObj [("k",Lean.toJson k),("n",Lean.toJson n),("msg",hex msg),("msg_len",Lean.toJson msg.size),
        ("msg_sha512",digest msg),("coins",elements (get (s.place r k + 1)))]))]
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

/-- The verifier's decision on every message of the interaction, in order.
    The record needs the decoded proofs, so this decodes the frames once and
    continues as Plain.check does. See `checked`. -/
def decision (s : Setting) (messages : List Rounds.Message) : V Unit := do
  let some m := messages.mapM toBytes | throw "a message is not a whole number of bytes"
  let m := m.toArray
  let a := m.getD (s.place 2 0) .empty
  let b := m.getD (s.place 2 0 + 1) .empty
  if h : 8*a.size = 8*s.bound ∧ 8*b.size = 8*s.bound then
    let frames : Bits (8*s.bound) × Bits (8*s.bound) :=
      (bitsOfBytes a ∘ Fin.cast h.1.symm,bitsOfBytes b ∘ Fin.cast h.2.symm)
    let proofs ← Plain.decode s.profile frames
    Plain.verify s.profile s.sample (← record s m proofs) proofs
  else throw "frame length"

/-- Flock for one statement as a Core protocol. -/
def protocol (s : Setting) : Rounds.Protocol Ask := argument s.turns fun ms => (decision s ms).isOk

section Laws
variable {s : Setting}

private theorem bind_ok {α β : Type} {x : V α} {f : α → V β} {b : β} (h : (x >>= f) = .ok b) :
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

/-- If the verifier accepts, the repository's verifier accepted the table
    set up for this statement, on the record written from these messages. -/
theorem decision_ok {messages : List Rounds.Message} (h : (decision s messages).isOk = true) :
    ∃ m proofs text spec t, messages.mapM toBytes = some m ∧
      record s m.toArray proofs = .ok text ∧
      Plain.setup s.profile s.sample = .ok (spec,t) ∧
      _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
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

private theorem length (turns : List Turn) : (interaction turns).length = turns.length := by
  simp [interaction, interactionFrom]

/-- Any prover, honest or not, whose messages Core's runtime carries. `g` is
    the interaction with its rounds possibly replaced. A verdict of one
    means every message arrived and `_root_.Flock.verify` accepted them. -/
theorem accepted {I : Rounds.Inputs} (g : Rounds.Protocol I) (v : Rounds.Party)
    {answer : ∀ {p : Rounds.Party} {α : Type}, I p α → Option α} {h : Rounds.History}
    (valid : (g ++ [Rounds.verdict v (List.range g.length) fun ms => (decision s ms).isOk] :
      Rounds.Protocol I).valid = true)
    (run : play (g ++ [Rounds.verdict v (List.range g.length) fun ms => (decision s ms).isOk]) answer = .ok h)
    (one : h[g.length]?.join = some [true]) :
    ∃ messages m proofs text spec t,
      (List.range g.length).mapM (fun i => h[i]?.join) = some messages ∧
      messages.mapM toBytes = some m ∧ record s m.toArray proofs = .ok text ∧
      Plain.setup s.profile s.sample = .ok (spec,t) ∧
      _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  obtain ⟨messages,arrived,ok⟩ := (verdict_one g v valid run).mp one
  obtain ⟨m,proofs,text,spec,t,rest⟩ := decision_ok ok
  exact ⟨messages,m,proofs,text,spec,t,arrived,rest⟩

/-- The same for the protocol as written. -/
theorem protocol_accepted {answer : ∀ {p : Rounds.Party} {α : Type}, Ask p α → Option α}
    {h : Rounds.History} (run : play (protocol s) answer = .ok h)
    (one : h[s.turns.length]?.join = some [true]) :
    ∃ messages m proofs text spec t,
      (List.range s.turns.length).mapM (fun i => h[i]?.join) = some messages ∧
      messages.mapM toBytes = some m ∧ record s m.toArray proofs = .ok text ∧
      Plain.setup s.profile s.sample = .ok (spec,t) ∧
      _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  have valid := argument_valid (turns := s.turns) (check := fun ms => (decision s ms).isOk)
  unfold protocol argument at run
  unfold argument at valid
  rw [← length s.turns] at run valid one ⊢
  exact accepted _ _ valid run one

/-- One omitted reply or one missing coin leaves the verdict absent. -/
theorem protocol_absent {answer : ∀ {p : Rounds.Party} {α : Type}, Ask p α → Option α}
    {h : Rounds.History} (run : play (protocol s) answer = .ok h)
    {i : Nat} (lt : i < s.turns.length) (omitted : h[i]?.join = none) :
    h[s.turns.length]?.join = none := by
  have valid := argument_valid (turns := s.turns) (check := fun ms => (decision s ms).isOk)
  unfold protocol argument at run
  unfold argument at valid
  rw [← length s.turns] at run valid lt ⊢
  exact verdict_absent _ _ valid run lt omitted

end Laws
end Verity.Flock.Argument
