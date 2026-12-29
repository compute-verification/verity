import constructions.FlockTyped.Values
import constructions.Common.Chain
import security.Definitions.Argument
import security.Definitions.Finite

/-! Flock's phases as arguments, one repetition and the session composed of them, the protocol in Core's form,
    and the statements the headlines are. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- The honest prover's private input: the table, and its random bits (the leaves' salts; masked, the pads). -/
structure Witness (S : Statement) where
  table : Table S
  tape : List Bool

variable {F Inner : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]

/-! ## The phases, each twice: the honest prover's side and the verifier's. -/

-- The prover: what it holds and the coins so far ↦ its messages, and what it holds next.
variable
  (commit : (S : Statement) → Witness S → Root)
  (proveZerocheck : (S : Statement) → Witness S → ZerocheckCoins F S → ZerocheckMessages F S × Images F S × Claim F S)
  (proveLincheck : (S : Statement) → Witness S → Images F S → LincheckCoins F S → LincheckMessages F S × Claim F S)
  (proveRingSwitch : (S : Statement) → Witness S → (Fin S.claims → Claim F S) → RingSwitchCoins F S →
    RingSwitchMessages F S × Batched F S)
  (proveOpening : (S : Statement) → Witness S → Batched F S → OpeningCoins F → OpeningMessages F × Openings F)
  (proveInner : (S : Statement) → Witness S → List (Equation F) → Inner)

-- Both: the link claims the link points make of the regions.
variable (link : (S : Statement) → LinkPoints F S → Fin (2 * S.regions.length) → Claim F S)

-- The verifier: claim in, messages, coins ↦ claim out, or refusal. The opening leaves a check on the openings.
variable
  (checkZerocheck : (S : Statement) → ZerocheckMessages F S → ZerocheckCoins F S → Check F (Images F S × Claim F S))
  (checkLincheck : (S : Statement) → Images F S → LincheckMessages F S → LincheckCoins F S → Check F (Claim F S))
  (checkRingSwitch : (S : Statement) → (Fin S.claims → Claim F S) → RingSwitchMessages F S → RingSwitchCoins F S →
    Check F (Batched F S))
  (checkOpening : (S : Statement) → Root → Batched F S → OpeningMessages F → OpeningCoins F → Check F (Openings F → Bool))
  (settle : Inner → List (Equation F) → Bool)

/-! ## One repetition, and the session -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {S : Statement} (ab c : Claim F S) (links : Fin (2 * S.regions.length) → Claim F S) (i : Fin S.claims) :
    Claim F S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Statement.claims at this; omega⟩

def proveRepetition (S : Statement) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim F S)
    (c : RepetitionCoins F S) : RepetitionMessages F S × Openings F :=
  let (zm, ab, cc) := proveZerocheck S w c.zerocheck
  let (lm, ab') := proveLincheck S w ab c.lincheck
  let (sm, batched) := proveRingSwitch S w (gather ab' cc links) c.ringSwitch
  let (om, opened) := proveOpening S w batched c.opening
  (⟨zm, lm, sm, om⟩, opened)

def checkRepetition (S : Statement) (root : Root) (links : Fin (2 * S.regions.length) → Claim F S)
    (m : RepetitionMessages F S) (c : RepetitionCoins F S) : Check F (Openings F → Bool) := do
  let (ab, cc) ← checkZerocheck S m.zerocheck c.zerocheck
  let ab' ← checkLincheck S ab m.lincheck c.lincheck
  let batched ← checkRingSwitch S (gather ab' cc links) m.ringSwitch c.ringSwitch
  checkOpening S root batched m.opening c.opening

/-- Both repetitions on the one root and the same link claims; each accepts on its openings. -/
def checkSession (S : Statement) {I : Type} (m : SessionMessages F S I) (c : SessionCoins F S) : Check F Bool := do
  let links := link S c.points
  let first ← checkRepetition checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links m.first c.first
  let second ← checkRepetition checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links m.second c.second
  return first m.openings.1 && second m.openings.2

/-- **The verifier's test**: both repetitions accept and the inner proof settles the equations they recorded. -/
def accepts (S : Statement) (m : SessionMessages F S Inner) (c : SessionCoins F S) : Bool :=
  match (checkSession link checkZerocheck checkLincheck checkRingSwitch checkOpening S m c).run [] with
  | some (true, recorded) => settle m.inner recorded
  | _ => false

/-- Flock settles by deciding each equation; masked Flock's `settle` checks its inner proof. -/
def settlePlain [DecidableEq F] (_ : Unit) (recorded : List (Equation F)) : Bool :=
  recorded.all fun e => decide (e.1 = e.2)

/-- **The honest prover**: the commitment reads no coin; the inner proof is on the equations its own
    messages leave, which it computes as the verifier does. -/
def proveSession (S : Statement) (w : Witness S) (c : SessionCoins F S) : SessionMessages F S Inner :=
  let links := link S c.points
  let (first, o₁) := proveRepetition proveZerocheck proveLincheck proveRingSwitch proveOpening S w links c.first
  let (second, o₂) := proveRepetition proveZerocheck proveLincheck proveRingSwitch proveOpening S w links c.second
  let shown : SessionMessages F S Unit := ⟨commit S w, first, second, (o₁, o₂), ()⟩
  let recorded := ((checkSession link checkZerocheck checkLincheck checkRingSwitch checkOpening S shown c).run []).map (·.2)
  { shown with inner := proveInner S w (recorded.getD []) }

/-! ## The protocol in Core's form -/

/-- A speech: the prover sends, or the verifier draws coins of so many bits. -/
inductive Speech where
  | send (what : String)
  | draw (what : String) (bits : Nat)

-- The bits of one value of F on the wire, and the opening's turns, which its schedule fixes.
variable (width : Nat) (openingTurns : Statement → List Speech)

def sumcheckTurns (rounds : Nat) : List Speech :=
  (List.range rounds).flatMap fun _ => [.send "round's quadratic", .draw "round's coin" width]

def repetitionTurns (S : Statement) : List Speech :=
  [.draw "outer point" (width * (S.m - 13)), .send "rows ab and c", .draw "skip point" width] ++
    sumcheckTurns width (S.m - 6) ++ [.send "a and b", .draw "α and β" (2 * width)] ++
    sumcheckTurns width (S.kLog - 6) ++ [.send "row", .draw "last coin" width] ++
    (List.range S.claims).flatMap (fun _ => [.send "128 slices", .draw "seven coins" (7 * width)]) ++
    [.draw "batching coins" (S.claims * width)] ++ openingTurns S

/-- **Who sends what, in order.** -/
def order (S : Statement) : List Speech :=
  [.send "root", .draw "link points" (2 * S.m * width)] ++ repetitionTurns width openingTurns S ++
    repetitionTurns width openingTurns S ++ [.send "openings of both repetitions", .send "inner proof"]

/-- The private inputs: the verifier's coins at each draw, and the honest prover's witness. -/
inductive Ask (S : Statement) : Inputs where
  | coins (draw : Nat) : Ask S "verifier" Message
  | witness : Ask S "prover" (Witness S)

-- The typed values on Core's wires: the sends and the draws in order, and their reading from the wires.
variable
  (encode : (S : Statement) → SessionMessages F S Inner → List Message)
  (encodeCoins : (S : Statement) → SessionCoins F S → List Message)
  (decode : (S : Statement) → List Message → SessionMessages F S Inner × SessionCoins F S)

/-- The wires of a session: each turn's message, in order. -/
def wires : List Speech → List Message → List Message → List Message
  | .send _ :: ts, m :: ms, ds => m :: wires ts ms ds
  | .draw _ _ :: ts, ms, d :: ds => d :: wires ts ms ds
  | _, _, _ => []

/-- **The law the encoding needs**: the wires read back as the messages and the coins. -/
def Reads : Prop := ∀ S m c, decode S (wires (order width openingTurns S) (encode S m) (encodeCoins S c)) = (m, c)

/-- Each turn as Core's move. A send is the honest session's message on the coins read off the wires before it. -/
def moves (S : Statement) : List Speech → Nat → Nat → List (∀ n, Move (Ask S) "prover" "verifier" Unit n)
  | [], _, _ => []
  | .draw _ bits :: ts, s, d => (fun _ => .challenge (.coins d, bits)) :: moves S ts s (d + 1)
  | .send _ :: ts, s, d => (fun _ => .reply () .witness fun w xs =>
      (encode S (proveSession commit proveZerocheck proveLincheck proveRingSwitch proveOpening proveInner link
        checkZerocheck checkLincheck checkRingSwitch checkOpening S w (decode S (List.ofFn xs).tail).2))[s]?) ::
      moves S ts (s + 1) d

/-- **The protocol**: the turns in order, then the verifier's test on every message. -/
def graph (S : Statement) : Graph (Ask S) 1 :=
  Interaction.live (history (out := 0 + 1 + _) 0 (moves commit proveZerocheck proveLincheck proveRingSwitch proveOpening
      proveInner link checkZerocheck checkLincheck checkRingSwitch checkOpening encode decode S
      (order width openingTurns S) 0 0) rfl)
    fun xs => let (m, c) := decode S xs.tail
      accepts link checkZerocheck checkLincheck checkRingSwitch checkOpening settle S m c

/-! ## The headlines, as statements on the program above. Each is per statement S, which fixes every size. -/

/-- The coins as the provider of the verifier's draws, and the witness as the honest prover's. -/
def provided (S : Statement) (w : Option (Witness S)) (c : SessionCoins F S) : Nat → Provider (Ask S) Id :=
  fun _ _ _ request => match request with
    | .coins d => (encodeCoins S c)[d]?
    | .witness => w

local notation "G" => graph commit proveZerocheck proveLincheck proveRingSwitch proveOpening proveInner link
  checkZerocheck checkLincheck checkRingSwitch checkOpening settle width openingTurns encode decode

/-- A run against the prover σ on the verifier's coins: the verdict and every message. Honest: σ is no party. -/
def run (S : Statement) (σ : Strategy) (p : Party) (w : Option (Witness S)) (c : SessionCoins F S) :
    Option Message × List (Option Message) :=
  let r := (σ.play p (provided encodeCoins S w c) (G S) fun _ => some []).run []
  (r.1 (), said r.2)

/-- **Completeness**: on a satisfying table the honest run is accepted on all but ε of the draws. -/
def Completeness (S : Statement) (draws : List (SessionCoins F S)) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (Tape := Unit) (fun _ (w : Witness S) => Satisfies S w.table) (fun _ w _ => w) id
    (fun w c _ => (run commit proveZerocheck proveLincheck proveRingSwitch proveOpening proveInner link checkZerocheck
      checkLincheck checkRingSwitch checkOpening settle width openingTurns encode encodeCoins decode S
      (fun _ => none) "nobody" (some w) c).1)
    (fun _ verdict => verdict = some [true]) (fun _ _ E => hits (draws.map ((), ·)) E ≤ ε)

/-- The error of knowledge soundness, one term per phase, as counts over the session's draws. -/
structure Errors where
  link : Nat
  zerocheck : Nat
  lincheck : Nat
  ringSwitch : Nat
  opening : Nat

/-- **Knowledge soundness**: for any prover, the draws on which it is accepted and the extractor returns no
    table that satisfies S are at most the phases' errors and `broken σ`, the commitment's break found from σ. -/
def KnowledgeSoundness (S : Statement) {Seed : Type} (draws : List (SessionCoins F S × Seed))
    (efficient : (Unit → Seed → Extractor (SessionCoins F S) (Option Message × List (Option Message)) (Table S)) → Prop)
    (e : Errors) (broken : Strategy → Nat) : Prop :=
  KnowledgeSound (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) id
    (fun σ c _ => run commit proveZerocheck proveLincheck proveRingSwitch proveOpening proveInner link checkZerocheck
      checkLincheck checkRingSwitch checkOpening settle width openingTurns encode encodeCoins decode S σ "prover" none c)
    (fun _ t => t.1 = some [true]) efficient
    (fun σ _ E => hits draws E ≤ e.link + e.zerocheck + e.lincheck + e.ringSwitch + e.opening + broken σ)

/-- **Simulation** (masked Flock): given the coins and no table, one simulator gives the honest run's messages. -/
def Simulation (S : Statement) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins F S → Dist (List (Option Message))) → Prop)
    (close : Dist (List (Option Message)) → Dist (List (Option Message)) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) (fun _ z t => (⟨z, t⟩ : Witness S)) id
    (fun w c _ => (run commit proveZerocheck proveLincheck proveRingSwitch proveOpening proveInner link checkZerocheck
      checkLincheck checkRingSwitch checkOpening settle width openingTurns encode encodeCoins decode S
      (fun _ => none) "nobody" (some w) c).2) tape efficient close

/-! ## The phases' statements, which the headlines are assembled from. "Passes" is: refuses nothing and
    records only true equations. Messages are fixed before the phase's coins; see the entry. -/

def Passes {α : Type} (x : Check F α) (P : α → Prop) : Prop := ∃ out es, x.run [] = some (out, es) ∧ (∀ e ∈ es, e.1 = e.2) ∧ P out

def ZerocheckHonest : Prop := ∀ S (w : Witness S) c, Satisfies S w.table →
  let r := proveZerocheck S w c
  Passes (checkZerocheck S r.1 c) fun out => out = r.2 ∧ out.1.Holds w.table ∧ out.2.Holds w.table

def ZerocheckSound (draws : (S : Statement) → List (ZerocheckCoins F S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) m, ¬Satisfies S z →
    hits (draws S) (fun c => Passes (checkZerocheck S m c) fun out => out.1.Holds z ∧ out.2.Holds z) ≤ ε

def LincheckHonest : Prop := ∀ S (w : Witness S) (ab : Images F S) c, ab.Holds w.table →
  let r := proveLincheck S w ab c
  Passes (checkLincheck S ab r.1 c) fun out => out = r.2 ∧ out.Holds w.table

def LincheckSound (draws : (S : Statement) → List (LincheckCoins F S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) (ab : Images F S) m, ¬ab.Holds z →
    hits (draws S) (fun c => Passes (checkLincheck S ab m c) fun out => out.Holds z) ≤ ε

variable (pack : (Fin 128 → Bool) → F)

def RingSwitchHonest : Prop := ∀ S (w : Witness S) (cs : Fin S.claims → Claim F S) c, (∀ i, (cs i).Holds w.table) →
  let r := proveRingSwitch S w cs c
  Passes (checkRingSwitch S cs r.1 c) fun out => out = r.2 ∧ out.Holds pack w.table

def RingSwitchSound (draws : (S : Statement) → List (RingSwitchCoins F S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) (cs : Fin S.claims → Claim F S) m, (∃ i, ¬(cs i).Holds z) →
    hits (draws S) (fun c => Passes (checkRingSwitch S cs m c) fun out => out.Holds pack z) ≤ ε

/-- The openings are chosen after the coins: the event lets them be any. -/
def OpeningHonest : Prop := ∀ S (w : Witness S) (b : Batched F S) c, b.Holds pack w.table →
  let r := proveOpening S w b c
  Passes (checkOpening S (commit S w) b r.1 c) fun leftover => leftover r.2 = true

def OpeningSound (draws : List (OpeningCoins F)) (ε : Nat) : Prop :=
  ∀ S (w : Witness S) (b : Batched F S) m, ¬b.Holds pack w.table →
    hits draws (fun c => Passes (checkOpening S (commit S w) b m c) fun leftover => ∃ o, leftover o = true) ≤ ε

def LinkHonest : Prop := ∀ S (z : Table S) points i, Satisfies S z → (link S points i).Holds z

def LinkSound (draws : (S : Statement) → List (LinkPoints F S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S), (∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i) → (∀ o, z o S.pin = true) →
    ¬Satisfies S z → hits (draws S) (fun points => ∀ i, (link S points i).Holds z) ≤ ε

end Constructions.FlockTyped
