module

public import CoreProtocol.Build
public import Definitions.Core.Game.Seq
public import Definitions.Model.Argument
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Logic.Function.Basic

/-!
# A spec's order as a game

`Spec.game` is the run of a spec (`Core.interaction` over `build`) as a `Verity.Game` whose result is the run
(`Core.Run`). The prover is the one adversary: at each step of the loop it sends its turn (`Turn`), its move, whether
that move is made ahead of every other party's, when that move's message reaches each receiver on the receiver's clock,
what each attester observes, its device's functions, and how many bytes its device flips for it before its next turn.
The verifier and every attester play the algorithm `build` gives them, and each random string one of them flips is a
coin of the game, uniform over strings of that many bytes (`Flip`); so are the bytes flipped for the prover.
Each step then goes on as `interaction.go`'s does (`step`).

A strategy of the game may read every coin. A prover (`Prover`) is a turn for each thing it can have had of a run at
its turns, the messages it holds and the bytes flipped for it among them, so its strategy (`playOf`) reads another
party's coin only once a message sent to it holds it.

`Spec.HonestPlays` states that the game is the loop: against the honest prover's strategy, every run the game ends
with is the honest run (`Spec.honest`) on devices that give the honest parties the coins the game flipped.
`Spec.interactionOf` and `Spec.layer` are the spec's run and verdict as the model reads them (`Verity.Interaction`,
`Verity.Layer`), its provers the `Prover`s, and `Spec.SecureAt` is the model's `Guarantees.Secure` at the spec's layer.
-/

@[expose] public section

namespace Core.Spec

open Flock (V)
open Verity (Game)
open scoped ENNReal

/-- **A random string of `n` bytes**, as a coin of the game. -/
abbrev Flip (n : Nat) : Type := Fin n → Fin 256

def Flip.bytes {n : Nat} (c : Flip n) : ByteArray := ⟨Array.ofFn fun j => (c j).val.toUInt8⟩

/-- The randomness a device gives where it flipped the `n` bytes `c`: those bytes for `n` of them, and none else. -/
def Flip.randomness {n : Nat} (c : Flip n) : Nat → Option ByteArray := fun k => if k = n then some c.bytes else none

/-- **The prover's turn** at a step: its move; whether that move is made ahead of every other party's (`first`);
when the message of a `send` reaches each receiver, on that receiver's clock, where a time before the receiver's
reading at the step is that reading; what each attester observes (`Party.Reads`); and its device's functions
(`Device.program`). -/
structure Turn where
  move : Move
  /-- The prover's move, where it sends, gives a bit or aborts, is the step's, wherever it is in the order: on the
  runtime a prover sends when it chooses, and a receiver holds a message that arrives before the order reaches it. -/
  first : Bool
  /-- How many fresh bytes the prover's device flips for it before its next turn, which no other party reads. -/
  flip : Nat
  arrival : Party → Nat
  observed : String → ByteArray
  program : String → String → ByteArray → V ByteArray

/-- **What the prover has of the run at one of its turns**: the messages it holds, on its own clock; how many messages
and how many waits the run has had; what its device has stored, by spec; and the bytes its device flipped for it since
its last turn. -/
structure Seen where
  held : Log
  messages : Nat
  waits : Nat
  kept : String → Option ByteArray
  coins : ByteArray

/-- What the game holds between steps: the run so far; at each step the prover sent a message, when it reaches each
receiver (`Turn.arrival`); what the prover had at each of its turns before, the newest first; and the bytes flipped for
the prover since its last turn. -/
structure State where
  run : Run := {}
  arrival : Nat → Party → Nat := fun _ _ => 0
  seen : List Seen := []
  coins : ByteArray := .empty

section Loop

variable {W : Type} (parties : List Party) (alg : (p : Party) → p.Reads W → Algorithm)
  (device : Party → Nat → Device)

/-- **What party `p` holds of the run**, on its own clock, as `interaction.holds`, but a message the prover sent
reaches another party at the time the prover's turn named for it, or at that party's reading at the step, whichever is
later. -/
def holdsAt (st : State) (p : Party) : Log :=
  (st.run.log.of p).map fun e =>
    { e with time := if e.sender == .prover && p != .prover then max (st.arrival e.time p) (device p e.time).now
                     else (device p e.time).now }

/-- **Party `p`'s device at the step**, as `interaction.now`, with the randomness `r`. -/
def deviceAt (st : State) (p : Party) (r : Nat → Option ByteArray) : Device :=
  let d := device p (st.run.log.size + st.run.waits)
  { d with
    randomness := r
    kept := fun id => ((st.run.kept.find? fun k => k.1 == p && k.2.1 == id).map (·.2.2)).or (d.kept id) }

/-- **Party `p`'s move at the step**: the prover's turn's, and any other party's the algorithm `alg` gives it on what it
holds, its device with the randomness `r`, and, for an attester, what the turn says it observes. -/
def moveAt (st : State) (turn : Turn) (r : Nat → Option ByteArray) : Party → Move
  | .prover => turn.move
  | .verifier => alg .verifier () (holdsAt device st .verifier) (deviceAt device st .verifier r)
  | .attester n => alg (.attester n) (turn.observed n) (holdsAt device st (.attester n)) (deviceAt device st (.attester n) r)

/-- The bytes party `p` sends a message of the spec `spec` as: the function `program` names of its device (the prover's
turn's, for the prover), or the bytes. -/
def sendAt (st : State) (turn : Turn) (p : Party) (spec : String) : Option String → ByteArray → V ByteArray
  | some name, bytes =>
    (if p = .prover then turn.program else (device p (st.run.log.size + st.run.waits)).program) spec name bytes
  | none, bytes => pure bytes

/-- The move a step makes: of the parties that move, the one earliest in the order, the first in `moves` of those. -/
def firstOf (moves : List (Party × Move)) : Option (Party × Move) :=
  let movers := moves.filter fun (_, move) =>
    match move with
    | .flip _ | .wait _ _ | .done _ => false
    | _ => true
  movers.foldl (init := none) fun first next =>
    match first with
    | some earlier => if next.2.position < earlier.2.position then some next else some earlier
    | none => some next

/-- The move a step makes where the prover asks to move first (`first`): the prover's, where it moves, and else the
one `firstOf` picks. -/
def pickOf (first : Bool) (moves : List (Party × Move)) : Option (Party × Move) :=
  (if first then firstOf (moves.filter fun (p, _) => p == .prover) else none).or (firstOf moves)

/-- Some party waits for its clock. -/
def waiting (moves : List (Party × Move)) : Bool := moves.any fun (_, move) => move matches .wait (some _) _

/-- **One step of the run**, `interaction.go`'s where `first` is false, once every party's move (`moves`) is known:
the move `pickOf` picks is made, and `send` gives the bytes its message is sent as. `.inl` is the run it ends with,
and `.inr` the run that goes on. -/
def step (send : Party → String → Option String → ByteArray → V ByteArray) (first : Bool)
    (moves : List (Party × Move)) (run : Run) : Run ⊕ Run :=
  match pickOf first moves with
  | some (p, .send path place receivers bytes spec program kept) =>
    match send p spec program bytes with
    | .ok sent =>
      .inr { run with
        log := run.log.push ⟨path, place, p, receivers, sent, run.log.size + run.waits⟩
        kept := if kept then (p, spec, sent) :: run.kept else run.kept }
    | .error reason => .inl { run with refusals := run.refusals.push ⟨path, p, reason⟩ }
  | some (.verifier, .output path place result) =>
    let run := { run with
      log := run.log.push
        ⟨path, place, .verifier, [], if result.isOk then ACCEPT else REJECT, run.log.size + run.waits⟩
      refusals := match result with
        | .error reason => run.refusals.push ⟨path, .verifier, reason⟩
        | .ok _ => run.refusals }
    if path.isEmpty then .inl { run with bit := result.isOk } else .inr run
  | some (p, .output path _ _) => .inl { run with refusals := run.refusals.push ⟨path, p, OUTPUT⟩ }
  | some (p, .abort path _ reason) => .inl { run with refusals := run.refusals.push ⟨path, p, reason⟩ }
  | _ =>
    if waiting moves then .inr { run with waits := run.waits + 1 }
    else .inl { run with refusals := run.refusals.push ⟨[], .verifier, STOPPED⟩ }

/-- Where party `p`'s move is to flip `n` bytes, the game flips them, and `k` goes on with `p`'s randomness those
bytes; else `k` goes on with `r`. -/
def flipThen {α : Type} (r : Party → Nat → Option ByteArray) (p : Party)
    (k : (Party → Nat → Option ByteArray) → Game α) : Move → Game α
  | .flip n => .coin (Flip n) fun c => k (Function.update r p c.randomness)
  | _ => k r

/-- **The coins of a step**: each party of `ps` in turn whose move with no randomness (`move p none`) is to flip `n`
bytes flips them, and the result is each party's randomness. -/
def flips (move : Party → (Nat → Option ByteArray) → Move) :
    List Party → (Party → Nat → Option ByteArray) → Game (Party → Nat → Option ByteArray)
  | [], r => .ret r
  | p :: ps, r => flipThen r p (flips move ps) (move p fun _ => none)

/-- The run once a step is made: the run it ended with, or `g` of the run that goes on. -/
def after (g : Run → Game Run) : Run ⊕ Run → Game Run
  | .inl run => .ret run
  | .inr run => g run

/-- What the prover has of the run at `st`. -/
def seenAt (st : State) : Seen where
  held := interaction.holds device st.run .prover
  messages := st.run.log.size
  waits := st.run.waits
  kept id := (st.run.kept.find? fun k => k.1 == Party.prover && k.2.1 == id).map (·.2.2)
  coins := st.coins

/-- **The run among `parties` as a game**, from `st`, for at most `fuel` steps, the honest parties playing `alg` on
the devices `device` but for their randomness. At each step the prover sends its turn; each honest party, once each,
flips the coins its move asks for (`flips`); every party moves (`moveAt`) and the step is made (`step`), first the
prover's where its turn asks, the prover's message reaching each receiver when its turn says; where the run goes on,
the bytes the turn asks for are flipped for the prover. -/
def gameOf : Nat → State → Game Run
  | 0, st => .ret st.run
  | fuel + 1, st => .send Turn fun turn =>
    (flips (fun p r => moveAt alg device st turn r p) (parties.eraseDups.filter (· != Party.prover)) fun _ _ => none).bind fun r =>
      after (fun run => .coin (Flip turn.flip) fun c => gameOf fuel
          ⟨run, fun t q => if t = st.run.log.size + st.run.waits then turn.arrival q else st.arrival t q,
            seenAt device st :: st.seen, c.bytes⟩)
        (step (sendAt device st turn) turn.first (parties.map fun p => (p, moveAt alg device st turn (r p) p))
          st.run)

def flipThenStrategy {α : Type} (r : Party → Nat → Option ByteArray) (p : Party)
    (k : (Party → Nat → Option ByteArray) → Game α) (s : (r' : _) → (k r').Strategy) :
    (m : Move) → (flipThen r p k m).Strategy
  | .flip _ => fun _ => s _
  | .send .. => s r
  | .output .. => s r
  | .abort .. => s r
  | .wait .. => s r
  | .done _ => s r

/-- A step's coins have no message of the prover's. -/
def flipsStrategy (move : Party → (Nat → Option ByteArray) → Move) :
    (ps : List Party) → (r : Party → Nat → Option ByteArray) → (flips move ps r).Strategy
  | [], _ => PUnit.unit
  | p :: ps, r => flipThenStrategy r p (flips move ps) (flipsStrategy move ps) (move p fun _ => none)

def coinStrategy {α C : Type} [Fintype C] [Nonempty C] {k : C → Game α} (s : (c : C) → (k c).Strategy) :
    (Game.coin C k).Strategy := s

def afterStrategy (g : Run → Game Run) (s : (run : Run) → (g run).Strategy) : (o : Run ⊕ Run) → (after g o).Strategy
  | .inl _ => PUnit.unit
  | .inr run => s run

/-- **The honest prover's turn** at `st`: its move by its algorithm, on what it holds and its device as
`interaction.now` gives it, never ahead of the order, its messages reaching each receiver at once, each attester
observing what `given` gives it, and its device's functions. -/
def honestTurn (given : (p : Party) → p.Reads W) (st : State) : Turn where
  move := alg .prover (given .prover) (interaction.holds device st.run .prover) (interaction.now device st.run .prover)
  first := false
  flip := 0
  arrival _ := 0
  observed n := given (.attester n)
  program := (interaction.now device st.run .prover).program

/-- **The honest prover's strategy** in `gameOf`: its turn at every step (`honestTurn`). -/
def honestOf (given : (p : Party) → p.Reads W) : (fuel : Nat) → (st : State) → (gameOf parties alg device fuel st).Strategy
  | 0, _ => PUnit.unit
  | fuel + 1, st =>
    ⟨honestTurn alg device given st,
      Game.Strategy.bind _ _ (flipsStrategy _ _ _) fun _ => afterStrategy _ (fun _ => coinStrategy fun _ => honestOf given fuel _) _⟩

/-- **A prover**: its turn as a function of what it had of the run at each of its turns, the newest first (`Seen`).
It reads a coin of the verifier or an attester only through a message sent to it, and every byte flipped for it. -/
abbrev Prover : Type := List Seen → Turn

/-- The prover `P`'s turn at `st`, on what it has had of the run. -/
def Prover.turn (P : Prover) (st : State) : Turn := P (seenAt device st :: st.seen)

/-- **The prover `P`'s strategy** in `gameOf`: at every step, its turn on what it has of the run (`Prover.turn`). -/
def playOf (P : Prover) : (fuel : Nat) → (st : State) → (gameOf parties alg device fuel st).Strategy
  | 0, _ => PUnit.unit
  | fuel + 1, st =>
    ⟨P.turn device st,
      Game.Strategy.bind _ _ (flipsStrategy _ _ _) fun _ => afterStrategy _ (fun _ => coinStrategy fun _ => playOf P fuel _) _⟩

/-- **The honest prover**: at every step, the honest prover's turn (`honestTurn`). -/
def honestProver (given : (p : Party) → p.Reads W) : Prover := fun seen =>
  let now := seen.headD ⟨#[], 0, 0, fun _ => none, .empty⟩
  let d := device .prover (now.messages + now.waits)
  { move := alg .prover (given .prover) now.held { d with kept := fun id => (now.kept id).or (d.kept id) }
    first := false
    flip := 0
    arrival := fun _ => 0
    observed := fun n => given (.attester n)
    program := d.program }

end Loop

variable (S : Spec)

/-- **The game of `S`'s order** at `pp`, on the statement `x`, for at most `fuel` steps of the loop: the run of `S`'s
parties (`interaction`), the prover the adversary, the verifier and every attester playing `build`'s algorithm on the
devices `device` but for their randomness, which the game flips. The result is the run, whose bit is the verifier's.

One step: the prover sends its turn (`Turn`): its move, whether it moves first, when its message reaches each receiver
on the receiver's clock, what each attester observes and its device's functions. Each honest party whose move is to
flip `n` bytes (`Move.flip`) gets `n` bytes uniform and independent of everything before, once a step. Every party then
moves, and of those that move, the prover where it asked to move first, and else the one earliest in the order, does
(`step`); where none can and one waits for its clock, that is a wait. Where the run goes on, the prover's device then
flips the bytes its turn asks for, which it alone reads at its next turn. -/
def game (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat) : Game Run :=
  gameOf S.parties (fun p given => build S pp p x given) device fuel {}

/-- **The honest prover's strategy** in `S.game`: its algorithm by `build`, on what `given` gives it and its device in
`device`, with the attesters observing what `given` gives them. -/
def honestStrategy (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input)
    (device : Party → Nat → Device) (fuel : Nat) : (S.game pp x device fuel).Strategy :=
  honestOf S.parties (fun p given => build S pp p x given) device given fuel {}

/-- **The devices `device` with the honest parties' randomness `rand`**: party `p`'s device after `i` messages and
waits gives `rand p i`, and the prover's gives its own. -/
def withCoins (device : Party → Nat → Device) (rand : Party → Nat → Nat → Option ByteArray) : Party → Nat → Device :=
  fun p i => { device p i with randomness := if p = .prover then (device p i).randomness else rand p i }

/-- **The game is the loop.** For every spec, parameters, statement, what each party is given, devices and fuel:
against the honest prover's strategy, every run of the game satisfies each property of runs that the honest run
(`Spec.honest`) satisfies on the devices `device` with every randomness of the honest parties (`withCoins`). That is,
over the coins the game flips, the run `S.game` ends with is, with probability 1, `Spec.honest`'s on devices giving the
honest parties those coins. -/
def HonestPlays : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input)
    (device : Party → Nat → Device) (fuel : Nat) (Ev : Run → Prop),
    (∀ rand, Ev (S.honest pp x given (withCoins device rand) fuel)) →
      Game.prob Ev (S.game pp x device fuel) (S.honestStrategy pp x given device fuel) = 1

/-- **The prover `P`'s strategy** in `S.game`. -/
def play (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat) (P : Prover) :
    (S.game pp x device fuel).Strategy :=
  playOf S.parties (fun p given => build S pp p x given) device P fuel {}

/-- **The run of `S` as the model reads it** (`Verity.Interaction`): its game, the provers (`Prover`), each playing on
what it has of the run alone, and `circuit` the actual computation of a prover at a run, which a spec does not hold.
A strategy of the game may read every coin; a prover reads those it is sent. -/
def interactionOf {C : Type*} (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat)
    (circuit : Prover → Run → C) : Verity.Interaction Run C where
  game := S.game pp x device fuel
  Program := Prover
  play := S.play pp x device fuel
  circuit := circuit

/-- **The layer of a spec** on its runs: its verdict is the run's bit, with the enforced set `enforced` and the error
`error`. -/
def layer {C : Type*} (enforced : Run → Set C) (error : ℝ≥0∞) : Verity.Layer Run C :=
  ⟨fun run => run.bit = true, enforced, error⟩

/-- **The model's security argument at a spec's layer** (`Verity.Guarantees.Secure`): where the run of `S` is sound
for its layer's set and, at every run whose bit is 1, no feasible computation in the set is prohibited, the protocol
whose one subprotocol is `S` is secure: for every prover, the probability over the game's coins that the run's bit is 1
while the prover's computation is feasible and prohibited is at most the layer's error. -/
def SecureAt : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat) {C : Type}
    (circuit : Prover → Run → C) (enforced : Run → Set C) (error : ℝ≥0∞)
    (feasible : Set C) (prohibited : Run → Set C),
    (Spec.layer enforced error).Enforces (S.interactionOf pp x device fuel circuit) →
    (∀ run, run.bit = true → ∀ M ∈ enforced run, M ∈ feasible → M ∉ prohibited run) →
    Verity.Parameters.Secure ⟨[Spec.layer enforced error], feasible, prohibited⟩ (S.interactionOf pp x device fuel circuit)

end Core.Spec
