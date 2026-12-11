module

public import CoreProtocol.Build

/-!
A party as its subparties, each a device that runs the party in some of the spec's runs. It is a layer over `build`:
a spec names no subparty, and no run's value reads one.
-/

@[expose] public section

namespace Core

/-- Runs, by where they are: in each order from the outermost, a place, or every place (`none`). -/
abbrev Runs := List (Option Nat)

namespace Runs

/-- `run` is one of the runs. -/
def has : Runs → Path → Bool
  | [], [] => true
  | place :: runs, first :: run => place.all (· == first) && has runs run
  | _, _ => false

/-- `run` is one of the runs or inside one. -/
def over (runs : Runs) (run : Path) : Bool := has runs (run.take runs.length)

/-- One of the runs is inside `run`. -/
def under (runs : Runs) (run : Path) : Bool := run.length < runs.length && has (runs.take run.length) run

end Runs

/-- **A party's subparties.** Subparty 0 is the party in the run itself. Subparty `k + 1` is the party in the runs
that entry `k` names and in the runs inside them. Where two name runs that hold a run, the run is the one's that
names the innermost, and the earlier one's where they name the same. -/
abbrev Subparties := List (List Runs)

namespace Subparties

/-- The subparty that makes the party's moves in `run`. -/
def owner (parts : Subparties) (run : Path) : Nat :=
  let named := parts.zipIdx.flatMap fun (runs, k) => (runs.filter (·.over run)).map fun r => (r.length, k + 1)
  (named.foldl (fun best next => if best.1 < next.1 then next else best) (0, 0)).2

/-- One of subparty `k`'s runs is inside `run`. -/
def within (parts : Subparties) : Nat → Path → Bool
  | 0, _ => false
  | k + 1, run => (parts.getD k []).any (·.under run)

/-- Subparty `k` holds the party's messages of `run`: the run is one of its runs or inside one, or one of its runs
is inside the run. The first subparty holds every message of the party. -/
def holds (parts : Subparties) : Nat → Path → Bool
  | 0, _ => true
  | k + 1, run => (parts.getD k []).any fun runs => runs.over run || runs.under run

/-- The party's other subparties that hold a message of `run`, which subparty `k` shares with them. -/
def shares (parts : Subparties) (k : Nat) (run : Path) : List Nat :=
  (List.range (parts.length + 1)).filter fun j => j != k && parts.holds j run

end Subparties

/-- Where a run is to a subparty's own runs: one of them or inside one (`own`), around one (`above`), or another
subparty's inside one (`below`). -/
inductive Side where
  | own
  | above
  | below
  deriving DecidableEq, Repr

/-- Where `run` is to subparty `k`'s own runs, a run inside one that is `outer` to them; none where the subparty
reads nothing of the run. -/
def Subparties.side (parts : Subparties) (k : Nat) (run : Path) (outer : Side) : Option Side :=
  if parts.owner run == k then some .own
  else match outer with
    | .above => if parts.within k run then some .above else none
    | .own | .below => some .below

/-- **The loop, as a subparty runs it**: subparty `k` of party `p`, where `parts` are the party's and `path` is the
run the order is of. In a run of its own it is the loop (`Order.walk`): the same step at a round and the same last
move. In any other run it makes no move: it holds a round's message once the subparty that makes the party's moves
there shares it, and waits for that subparty until then. It passes a run it reads nothing of. In a run of another
subparty inside one of its own, the verifier's bit is the bit that subparty shares. -/
def Order.subparty {W : Type} (p : Party) (device : Capabilities) (parts : Subparties) (k : Nat) :
    Order W → String → List Party → p.Reads W → Log → Held → (path : Path) → Side → (waits : Option Waits) → Move
  | .round m next, id, parties, given, log, held, path, mode, waits =>
    let place := held.size
    if !m.holds p then (next none).subparty p device parts k id parties given log (held.push none) path mode waits
    else if let some (wake, senders) := waits then .wait wake senders
    else if mode == .own then
      match m.step p device id parties given log held with
      | .move move => move
      | .on read log held => (next read).subparty p device parts k id parties given log held path mode none
    else
      match log.message place with
      | some e =>
        (next (if m.read parties then some e.bytes else none)).subparty p device parts k id parties given
          (log.without place) (held.push (some ⟨e.bytes, e.time⟩)) path mode none
      | none => .wait none [p]
  | .run inner input inside order next, id, parties, given, log, held, path, mode, waits =>
    let place := held.size
    let here := path ++ [place]
    match (match (if inside.contains p then parts.side k here mode else none) with
      | some mode =>
        order.subparty p device parts k inner inside (Party.Reads.map (input · held) p given) (log.inside place) #[] here mode none
      | none => .done none) with
    | .done bit => next.subparty p device parts k id parties given (log.outside place) (held.push bit) path mode waits
    | .wait wake senders =>
      next.subparty p device parts k id parties given (log.outside place) (held.push none) path mode
        (some (Waits.and wake senders waits))
    | move => move.under place
  | .last check, id, _, _, log, held, _, mode, waits =>
    if let some (wake, senders) := waits then .wait wake senders
    else match mode with
      | .own => lastMove p device id check log held
      | .above => .done none
      | .below =>
        if p != .verifier then .done none
        else match log.find? fun e => e.run.isEmpty && e.place == held.size && e.sender == p with
          | some bit => .done (some ⟨bit.bytes, bit.time⟩)
          | none => .wait none [p]

/-- **Subparty `k` of party `p`'s algorithm**, where `parts` are the party's: `build`'s, on what the subparty holds
of the party's messages (`Subparties.holds`), making only the moves in its own runs. -/
def subparty (S : Spec) (pp : S.Params) (p : Party) (x : S.Statement) (given : p.Reads S.Input)
    (parts : Subparties) (k : Nat) : Algorithm :=
  fun log device =>
    (S.order pp x).subparty p device parts k S.id S.parties given log #[] [] (if k == 0 then .own else .above) none

/-- With no other subparty, the first one's loop is the loop. -/
theorem Order.subparty_walk {W : Type} (p : Party) (device : Capabilities) (order : Order W) :
    ∀ (id : String) (parties : List Party) (given : p.Reads W) (log : Log) (held : Held) (path : Path)
      (waits : Option Waits),
      order.subparty p device [] 0 id parties given log held path .own waits
        = order.walk p device id parties given log held waits := by
  induction order with
  | round m next ih =>
    intro id parties given log held path waits
    unfold Order.subparty Order.walk
    simp only [ih, beq_self_eq_true, ite_true]
    split
    · rfl
    · cases waits
      · cases m.step p device id parties given log held <;> rfl
      · rfl
  | run inner input inside order next ihOrder ihNext =>
    intro id parties given log held path waits
    have own : Subparties.side [] 0 (path ++ [held.size]) .own = some .own := rfl
    unfold Order.subparty Order.walk
    by_cases h : inside.contains p <;> simp only [h, own, ihOrder, ihNext, ite_true] <;> rfl
  | last check =>
    intro id parties given log held path waits
    unfold Order.subparty Order.walk
    cases waits <;> rfl

/-- **A party with no other subparty is the party**: its one subparty's algorithm is `build`'s. -/
theorem subparty_build (S : Spec) (pp : S.Params) (p : Party) (x : S.Statement) (given : p.Reads S.Input) :
    subparty S pp p x given [] 0 = build S pp p x given := by
  funext log device
  simp [subparty, build, Order.subparty_walk]

namespace Subparties

/-- The party's messages `log`, as subparty `k` holds them. -/
def held (parts : Subparties) (k : Nat) (log : Log) : Log := log.filter fun e => parts.holds k e.run

/-- **A party's subparties run together** as one algorithm of the party, where each holds a message as soon as
another makes it: of those with a message to send or a bit to give, the earliest in the order; else one that needs
fresh bytes; else the first one's wait, or the run's end. -/
def together (parts : Subparties) (each : Nat → Algorithm) : Algorithm := fun log device =>
  let moves := (List.range (parts.length + 1)).map fun k => each k (parts.held k log) device
  let made := moves.filter fun
    | .flip _ | .wait _ _ | .done _ => false
    | _ => true
  match made.foldl (init := none) fun (first : Option Move) next =>
      match first with
      | some earlier => if next.position < earlier.position then some next else some earlier
      | none => some next with
  | some move => move
  | none =>
    match moves.find? (· matches .flip _) with
    | some flip => flip
    | none => moves.headD (.done none)

end Subparties

end Core
