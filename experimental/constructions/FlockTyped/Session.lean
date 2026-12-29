import constructions.FlockTyped.Values
import constructions.Common.Chain
import constructions.Common.Response
import security.Definitions.Argument
import security.Definitions.Finite

/-! Flock's phases as arguments, one repetition and the session composed of them, the protocol in Core's form,
    and the statements the headlines are. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- The prover's private input: the table, and its random bits (the leaves' salts; masked, the pads). -/
structure Witness (S : Statement) where
  table : Table S
  tape : List Bool

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-! ## The phases. Each is one computation, (what the next phase needs, the response), and one check of a
    response, (the claim after, the equations that must hold), at any numbers A the coins E act on. -/

variable
  (root : {S : Statement} → List Bool → Table S → Root)
  (lagrange : E → Fin 64 → E)
  (link : (S : Statement) → LinkPoints E S → Fin (2 * S.regions.length) → Claim E E S)
  (zerocheck : (S : Statement) → Table S → ZerocheckCoins E S → Evaluations E E S × ZerocheckResponse E S)
  (lincheck : (S : Statement) → Table S → Evaluations E E S → LincheckCoins E S → Claim E E S × LincheckResponse E S)
  (ringSwitch : (S : Statement) → Table S → (Fin S.claims → Claim E E S) → RingSwitchCoins E S →
    Batched E E S × RingSwitchResponse E S)
  (opening : (S : Statement) → Witness S → Batched E E S → OpeningCoins E → Openings E × OpeningResponse E)
variable
  (checkZerocheck : ∀ {A} [Sent E A] (S : Statement), ZerocheckResponse A S → ZerocheckCoins E S →
    Evaluations E A S × List (Equation A))
  (checkLincheck : ∀ {A} [Sent E A] (S : Statement), Evaluations E A S → LincheckResponse A S → LincheckCoins E S →
    Claim E A S × List (Equation A))
  (checkRingSwitch : ∀ {A} [Sent E A] (S : Statement), (Fin S.claims → Claim E A S) → RingSwitchResponse A S →
    RingSwitchCoins E S → Batched E A S × List (Equation A))
  (checkOpening : ∀ {A} [Sent E A] (S : Statement), Root → Batched E A S → OpeningResponse A → OpeningCoins E →
    Openings A → List (Equation A) × Bool)

/-! ## One repetition, and the session: ordinary composition. -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Statement} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Statement.claims at this; omega⟩

/-- The table is sent as its root. -/
def commitment {S : Statement} (w : Witness S) : Witness S × Root :=
  (w, w.table) |> mapResponse (root w.tape)

def repetition (S : Statement) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) : Openings E × RepetitionResponse E S :=
  let (ev, zr) := zerocheck S w.table c.zerocheck
  let (ab, lr) := lincheck S w.table ev c.lincheck
  let (b, sr) := ringSwitch S w.table (gather ab (ev.cClaim lagrange) links) c.ringSwitch
  let (o, or) := opening S w b c.opening
  (o, ⟨zr, lr, sr, or⟩)

def session (S : Statement) (w : Witness S) (c : SessionCoins E S) : SessionResponse E S :=
  let (w, r) := commitment root w
  let (o₁, first) := repetition lagrange zerocheck lincheck ringSwitch opening S w (link S c.points) c.first
  let (o₂, second) := repetition lagrange zerocheck lincheck ringSwitch opening S w (link S c.points) c.second
  ⟨r, first, second, (o₁, o₂)⟩

def checkRepetition {A : Type} [Sent E A] (S : Statement) (r : Root) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse A S) (c : RepetitionCoins E S) : List (Equation A) × (Openings A → List (Equation A) × Bool) :=
  let (ev, e₁) := checkZerocheck S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (e₁ ++ e₂ ++ e₃, checkOpening S r b m.opening c.opening)

/-- Every equation of both repetitions, and whether every opening's paths verify. -/
def equations {A : Type} [Sent E A] (S : Statement) (m : SessionResponse A S) (c : SessionCoins E S) :
    List (Equation A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (e₁, open₁) := checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links m.first c.first
  let (e₂, open₂) := checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links m.second c.second
  let (f₁, ok₁) := open₁ m.openings.1
  let (f₂, ok₂) := open₂ m.openings.2
  (e₁ ++ e₂ ++ f₁ ++ f₂, ok₁ && ok₂)

/-- **Flock** decides every equation. -/
def flock [DecidableEq E] (S : Statement) (m : SessionResponse E S) (c : SessionCoins E S) : Bool :=
  let (es, ok) := equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S m c
  ok && es.all fun e => decide (e.1 = e.2)

section Masked
-- P: affine forms in the pads. `mask` adds each number's pad (and commits the padded table); `read` takes a
-- received number to its form; `inner` makes and `settle` checks the inner proof of the equations.
variable {P Inner : Type} [Sent E P]
  (mask : (S : Statement) → Witness S → SessionResponse E S → SessionResponse E S)
  (read : (S : Statement) → SessionResponse E S → SessionResponse P S)
  (inner : (S : Statement) → Witness S → List (Equation P) → Inner)
  (settle : Inner → List (Equation P) → Bool)

/-- **Masked Flock, the prover**: the same computation, its response masked, and the inner proof sent last. -/
def maskedSession (S : Statement) (w : Witness S) (c : SessionCoins E S) : Inner × SessionResponse E S :=
  let m := session root lagrange link zerocheck lincheck ringSwitch opening S w c |> mask S w
  (inner S w (equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S (read S m) c).1, m)

/-- **Masked Flock, the verifier**: the same checks at the forms; the inner proof settles their equations. -/
def maskedFlock (S : Statement) (proof : Inner) (m : SessionResponse E S) (c : SessionCoins E S) : Bool :=
  let (es, ok) := equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S (read S m) c
  ok && settle proof es
end Masked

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
  (encode : (S : Statement) → SessionResponse E S → List Message)
  (encodeCoins : (S : Statement) → SessionCoins E S → List Message)
  (decode : (S : Statement) → List Message → SessionResponse E S × SessionCoins E S)

/-- The wires of a session: each turn's message, in order. -/
def wires : List Speech → List Message → List Message → List Message
  | .send _ :: ts, m :: ms, ds => m :: wires ts ms ds
  | .draw _ _ :: ts, ms, d :: ds => d :: wires ts ms ds
  | _, _, _ => []

/-- **The law the encoding needs**: the wires read back as the messages and the coins. -/
def Reads : Prop := ∀ S m c, decode S (wires (order width openingTurns S) (encode S m) (encodeCoins S c)) = (m, c)

/-- Each turn as Core's move. A send is the session's response on the coins read off the wires before it. -/
def moves (S : Statement) : List Speech → Nat → Nat → List (∀ n, Move (Ask S) "prover" "verifier" Unit n)
  | [], _, _ => []
  | .draw _ bits :: ts, s, d => (fun _ => .challenge (.coins d, bits)) :: moves S ts s (d + 1)
  | .send _ :: ts, s, d => (fun _ => .reply () .witness fun w xs =>
      (encode S (session root lagrange link zerocheck lincheck ringSwitch opening S w (decode S (List.ofFn xs).tail).2))[s]?) ::
      moves S ts (s + 1) d

/-- **The protocol**: the turns in order, then the verifier's test on every message. -/
def graph [DecidableEq E] (S : Statement) : Graph (Ask S) 1 :=
  Interaction.live (history (out := 0 + 1 + _) 0 (moves root lagrange link zerocheck lincheck ringSwitch opening encode
      decode S (order width openingTurns S) 0 0) rfl)
    fun xs => let (m, c) := decode S xs.tail
      flock lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S m c

/-! ## The headlines, as statements on the program above. Each is per statement S, which fixes every size. -/

/-- The coins as the provider of the verifier's draws, and the witness as the prover's. -/
def provided (S : Statement) (w : Option (Witness S)) (c : SessionCoins E S) : Nat → Provider (Ask S) Id :=
  fun _ _ _ request => match request with
    | .coins d => (encodeCoins S c)[d]?
    | .witness => w

variable [DecidableEq E]

/-- A run against the prover σ on the verifier's coins: the verdict and every message. Honest: σ is no party. -/
def run (S : Statement) (σ : Strategy) (p : Party) (w : Option (Witness S)) (c : SessionCoins E S) :
    Option Message × List (Option Message) :=
  let r := (σ.play p (provided encodeCoins S w c) (graph root lagrange link zerocheck lincheck ringSwitch opening
    checkZerocheck checkLincheck checkRingSwitch checkOpening width openingTurns encode decode S) fun _ => some []).run []
  (r.1 (), said r.2)

local notation "runOf" => run root lagrange link zerocheck lincheck ringSwitch opening checkZerocheck checkLincheck
  checkRingSwitch checkOpening width openingTurns encode encodeCoins decode

/-- **Completeness**: on a satisfying table the honest run is accepted on all but ε of the draws. -/
def Completeness (S : Statement) (draws : List (SessionCoins E S)) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (Tape := Unit) (fun _ (w : Witness S) => Satisfies S w.table) (fun _ w _ => w) id
    (fun w c _ => (runOf S (fun _ => none) "nobody" (some w) c).1)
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
def KnowledgeSoundness (S : Statement) {Seed : Type} (draws : List (SessionCoins E S × Seed))
    (efficient : (Unit → Seed → Extractor (SessionCoins E S) (Option Message × List (Option Message)) (Table S)) → Prop)
    (e : Errors) (broken : Strategy → Nat) : Prop :=
  KnowledgeSound (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) id
    (fun σ c _ => runOf S σ "prover" none c) (fun _ t => t.1 = some [true]) efficient
    (fun σ _ E => hits draws E ≤ e.link + e.zerocheck + e.lincheck + e.ringSwitch + e.opening + broken σ)

/-- **Simulation** (masked Flock): given the coins and no table, one simulator gives the masked responses. -/
def Simulation {P Inner : Type} [Sent E P] (mask : (S : Statement) → Witness S → SessionResponse E S → SessionResponse E S)
    (read : (S : Statement) → SessionResponse E S → SessionResponse P S)
    (inner : (S : Statement) → Witness S → List (Equation P) → Inner)
    (S : Statement) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins E S → Dist (Inner × SessionResponse E S)) → Prop)
    (close : Dist (Inner × SessionResponse E S) → Dist (Inner × SessionResponse E S) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) (fun _ z t => (⟨z, t⟩ : Witness S)) id
    (fun w c _ => maskedSession root lagrange link zerocheck lincheck ringSwitch opening checkZerocheck checkLincheck
      checkRingSwitch checkOpening mask read inner S w c) tape efficient close

/-! ## The phases' laws. "Correct" is in the form of `noisyMatmul_correct`: the check of the computation's own
    response returns its first component, with equations that hold, and a true claim in gives a true claim out.
    "Sound": for responses fixed before the phase's coins, a false claim stays false but on ε of them. -/

def ZerocheckCorrect : Prop := ∀ S (z : Table S) c, Satisfies S z →
  let r := zerocheck S z c
  (checkZerocheck S r.2 c).1 = r.1 ∧ Hold (checkZerocheck S r.2 c).2 ∧ r.1.Holds lagrange z

def ZerocheckSound (draws : (S : Statement) → List (ZerocheckCoins E S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) m, ¬Satisfies S z →
    hits (draws S) (fun c => Hold (checkZerocheck S m c).2 ∧ (checkZerocheck S m c).1.Holds lagrange z) ≤ ε

def LincheckCorrect : Prop := ∀ S (z : Table S) ev c, ev.Holds lagrange z →
  let r := lincheck S z ev c
  (checkLincheck S ev r.2 c).1 = r.1 ∧ Hold (checkLincheck S ev r.2 c).2 ∧ r.1.Holds z

def LincheckSound (draws : (S : Statement) → List (LincheckCoins E S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) ev m, ¬ev.Holds lagrange z →
    hits (draws S) (fun c => Hold (checkLincheck S ev m c).2 ∧ (checkLincheck S ev m c).1.Holds z) ≤ ε

variable (pack : (Fin 128 → Bool) → E)

def RingSwitchCorrect : Prop := ∀ S (z : Table S) cs c, (∀ i, (cs i).Holds z) →
  let r := ringSwitch S z cs c
  (checkRingSwitch S cs r.2 c).1 = r.1 ∧ Hold (checkRingSwitch S cs r.2 c).2 ∧ r.1.Holds pack z

def RingSwitchSound (draws : (S : Statement) → List (RingSwitchCoins E S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S) cs m, (∃ i, ¬(cs i).Holds z) →
    hits (draws S) (fun c => Hold (checkRingSwitch S cs m c).2 ∧ (checkRingSwitch S cs m c).1.Holds pack z) ≤ ε

/-- The openings, the opening's first component, are checked after every coin. -/
def OpeningCorrect : Prop := ∀ S (w : Witness S) b c, b.Holds pack w.table →
  let r := opening S w b c
  Hold (checkOpening S (root w.tape w.table) b r.2 c r.1).1 ∧ (checkOpening S (root w.tape w.table) b r.2 c r.1).2 = true

/-- The openings are chosen after the coins: the event lets them be any. -/
def OpeningSound (draws : List (OpeningCoins E)) (ε : Nat) : Prop :=
  ∀ S (w : Witness S) b m, ¬b.Holds pack w.table →
    hits draws (fun c => ∃ o, Hold (checkOpening S (root w.tape w.table) b m c o).1 ∧
      (checkOpening S (root w.tape w.table) b m c o).2 = true) ≤ ε

def LinkCorrect : Prop := ∀ S (z : Table S) points i, Satisfies S z → (link S points i).Holds z

def LinkSound (draws : (S : Statement) → List (LinkPoints E S)) (ε : Nat) : Prop :=
  ∀ S (z : Table S), (∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i) → (∀ o, z o S.pin = true) →
    ¬Satisfies S z → hits (draws S) (fun points => ∀ i, (link S points i).Holds z) ≤ ε

end Constructions.FlockTyped
