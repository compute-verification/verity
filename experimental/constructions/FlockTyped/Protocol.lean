import constructions.FlockTyped.Session
import constructions.Common.Chain

/-! Flock in Core's form: who sends what, in order; the session's typed values on Core's wires; the graph; and
    knowledge soundness, for any prover, on it. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- A speech: the prover sends, or the verifier draws coins of so many bits. -/
inductive Speech where
  | send (what : String)
  | draw (what : String) (bits : Nat)

-- The bits of one coin on the wire, and the opening's turns, which its schedule fixes.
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
    repetitionTurns width openingTurns S ++ [.send "openings of both repetitions"]

/-- The private inputs: the verifier's coins at each draw, and the prover's witness. -/
inductive Ask (S : Statement) : Inputs where
  | coins (draw : Nat) : Ask S "verifier" Message
  | witness : Ask S "prover" (Witness S)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]
-- The two ordinary functions the graph runs, and the typed values on Core's wires: the sends and the draws in
-- order, and their reading from the wires.
variable
  (proveSession : (S : Statement) → Witness S → SessionCoins E S → SessionResponse E S)
  (flock : (S : Statement) → SessionResponse E S → SessionCoins E S → Bool)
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

/-- Each turn as Core's move. A send is computed by reading the coins before it off the wires and filling the
    later ones: to be replaced by one function per send once the lincheck slice settles their form. -/
def moves (S : Statement) : List Speech → Nat → Nat → List (∀ n, Move (Ask S) "prover" "verifier" Unit n)
  | [], _, _ => []
  | .draw _ bits :: ts, s, d => (fun _ => .challenge (.coins d, bits)) :: moves S ts s (d + 1)
  | .send _ :: ts, s, d => (fun _ => .reply () .witness fun w xs =>
      (encode S (proveSession S w (decode S (List.ofFn xs).tail).2))[s]?) :: moves S ts (s + 1) d

/-- **Each send reads only the coins before it in `order`**: two draws that agree there give it the same message. -/
def Causal : Prop := ∀ S (w : Witness S) (c c' : SessionCoins E S) (k : Nat),
  let ws := fun c => wires (order width openingTurns S) (encode S (proveSession S w c)) (encodeCoins S c)
  (ws c).take k = (ws c').take k → (ws c)[k]? = (ws c')[k]? ∨ ∃ what bits, (order width openingTurns S)[k]? = some (.draw what bits)

/-- **The protocol**: the turns in order, then Flock's test on every message. -/
def graph (S : Statement) : Graph (Ask S) 1 :=
  Interaction.live (history (out := 0 + 1 + _) 0 (moves (proveSession := proveSession) (encode := encode) (decode := decode) S
      (order width openingTurns S) 0 0) rfl)
    fun xs => let (m, c) := decode S xs.tail; flock S m c

/-- The coins as the provider of the verifier's draws. -/
def provided (S : Statement) (c : SessionCoins E S) : Nat → Provider (Ask S) Id :=
  fun _ _ _ request => match request with
    | .coins d => (encodeCoins S c)[d]?
    | .witness => none

/-- A run against the prover σ on the verifier's coins: the verdict and every message. -/
def run (S : Statement) (σ : Strategy) (c : SessionCoins E S) : Option Message × List (Option Message) :=
  let r := (σ.play "prover" (provided encodeCoins S c) (graph (width := width) (openingTurns := openingTurns) (proveSession := proveSession) (flock := flock)
    (encode := encode) (decode := decode) S)
    fun _ => some []).run []
  (r.1 (), said r.2)

/-- **Knowledge soundness**, for any prover σ, counted over the link points, two independent repetitions' coins
    and the extractor's seeds: the link's error, plus the product of the repetitions', plus the commitment's
    break and the extractor's failures that σ gives, each count scaled to the whole product of draws. -/
def KnowledgeSoundness (S : Statement) {Seed : Type} (points : List (LinkPoints E S))
    (repetitions : List (RepetitionCoins E S)) (seeds : List Seed)
    (efficient : (Unit → Seed → Extractor (SessionCoins E S) (Option Message × List (Option Message)) (Table S)) → Prop)
    (e : Errors) (broken lost : Strategy → Nat) : Prop :=
  let draws := (Transfer.pairs (Transfer.pairs points (Transfer.pairs repetitions repetitions)) seeds).map
    fun ((p, r₁, r₂), s) => ((⟨p, r₁, r₂⟩ : SessionCoins E S), s)
  KnowledgeSound (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) id
    (fun σ c _ => run (width := width) (openingTurns := openingTurns) (proveSession := proveSession) (flock := flock)
      (encode := encode) (encodeCoins := encodeCoins) (decode := decode) S σ c)
    (fun _ t => t.1 = some [true]) efficient
    (fun σ _ E => hits draws E ≤ (e.link * repetitions.length ^ 2 + e.repetition ^ 2 * points.length) * seeds.length +
      broken σ + lost σ)

end Constructions.FlockTyped
