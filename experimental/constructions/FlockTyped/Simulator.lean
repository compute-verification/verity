module

public import constructions.FlockTyped.MaskedSession

/-! Masked Flock's simulator: from the statement and the coins alone, what the masked session sends. It runs the
honest prover's phases on a dummy table, the public regions' bits with the mask slot filled, and keeps its hidden
commitment, its level-0 openings, its blinded word and the levels after; it draws fresh the masked claims' slices, every
covered number, ρ, σ, Y and the opened pads columns; it solves τ and the opened mask columns from the verifier's replay
of the inner rows, and commits zero columns at the pads' positions it does not show. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-- **The public table**: each region position's bit, the region's; every other bit zero. -/
def publicTable (S : Constraints) : Table S := fun o c =>
  S.regions.any fun R => (List.finRange (2 ^ R.free.length)).any fun i =>
    (List.finRange S.kLog).all (fun j => c.val.testBit j.val == R.bitAt i.val j) && R.bits o i

/-- What the simulator draws fresh for one repetition: the covered numbers at their slots, the repeated c's
    included; the two masked claims' slices (ab, c); ρ and σ; Y; at every pads-code column the value of `C_h` and a salt;
    and τ's salt. -/
structure SimRepetition (E : Type) (S : Constraints) (saltBits : Nat) where
  (covered : Fin (padCount S) → E)
  (slices : Fin 2 → Fin 128 → E)
  (ρ σ : E)
  (y : Fin (padCount S + innerPadding) → E)
  (columns : Fin (2 ^ innerDepth (padCount S)) → E)
  (salts : Fin (2 ^ innerDepth (padCount S)) → Fin saltBits → Bool)
  (tauSalt : Fin saltBits → Bool)

/-- **The simulator's tape**: the dummy run's tape, and each repetition's fresh numbers. -/
structure SimTape (E : Type) (S : Constraints) (saltBits : Nat) where
  (dummy : MaskedTape E S)
  (reps : Fin 2 → SimRepetition E S saltBits)

/-- **Its finite window**: the dummy run's window, and each repetition's fresh numbers. -/
structure SimWindow (E : Type) (S : Constraints) (sl : MaskSlot) (saltBits : Nat) where
  (dummy : Window E S sl saltBits)
  (reps : Fin 2 → SimRepetition E S saltBits)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E) (padding : E)
  {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- The simulator's tape from its window. -/
def simWindow {S : Constraints} {sl : MaskSlot} (t : SimWindow E S sl saltBits) : SimTape E S saltBits :=
  ⟨window t.dummy, t.reps⟩

/-- The pads columns a repetition shows as columns, `innerQueries` of them where the code has as many: the columns
    the column coins choose, in order, then the first others. Both repetitions show as many. -/
def padsShown (k : Nat) (low : E → Nat) (coins : List E) : List Nat :=
  let js := columnsAt (k := k) low coins
  let opened := (List.range (2 ^ innerDepth k)).filter fun j => js.contains j
  opened ++ ((List.range (2 ^ innerDepth k)).filter fun j => !js.contains j).take (innerQueries - opened.length)

/-- **One simulated repetition** `rep` on the dummy witness `w`, at the fresh numbers `f`: the dummy run's first three
    phases and hidden opening; its messages with the masked claims' slices and every covered number fresh; the inner
    argument's τ and opened mask columns solved from the verifier's replay of the rows, and the pads' tree with the
    simulated columns at the shown positions (`padsShown`) and zero columns elsewhere. It reads β's inverse, so it is
    the prover's only where β is not zero. The hidden opening opens the session's level-0 commitment `cm`. -/
def simRepetition [Inhabited Digest] (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E)
    (rep : Nat) (links : Fin (2 * S.regions.length) → Claim E E S) (f : SimRepetition E S saltBits)
    (c : MaskedCoins E S) :
    MaskedOpenings Digest E × MaskedResponse Digest E S :=
  let (ev, zr) := zerocheck lagrange skip pinned S w.table c.plain.zerocheck
  let (ab, lr) := lincheck lagrange S w.table ev c.plain.lincheck
  let (b, sr) := ringSwitch packing S w.table (gather ab (ev.cClaim lagrange) links) c.plain.ringSwitch
  let (o, r) := hiddenOpening ω node leaf low saltBits packing.pack packing.bit S w cm bl rep b c.opening
  let sr' : RingSwitchResponse E S := ⟨fun k v => if h : k.val < 2 then f.slices ⟨k.val, h⟩ v else sr.slices k v⟩
  let m := (⟨zr, lr, sr', r⟩ : MaskedMessages Digest E E S).over (fun s _ => f.covered s.index) id
  let cin := f.covered (Slot.c : Slot S).index
  let (b', _, rows) := maskedFront lagrange skip pinned packing S links m cin c.plain
  let hand := handOver (laneClaim b'.total (read m).opening c.plain.opening) (read m).opening.handOver c.pair
  let l := batchRows ((rows ++ hand) ++ tripleRows (S := S) c.inner.sacrifice f.ρ f.σ) c.inner.batch
  let y := List.ofFn f.y
  let τ := (padDot l.coeff y + l.const) * c.inner.β⁻¹
  let js := columnsAt (k := padCount S) low c.inner.columns
  let ch := extendFin 0 f.columns
  let cm := fun j => (codeAt y (point j) + ch j) * c.inner.β⁻¹
  let salt := extendFin [] fun j => List.ofFn (f.salts j)
  let shown := padsShown (padCount S) low c.inner.columns
  let leafAt := fun j => if shown.contains j then leaf [packing.bit (ch j), packing.bit (cm j)] (salt j)
    else leaf [packing.bit 0, packing.bit 0] (salt j)
  let layers := layersUp node (innerDepth (padCount S)) ((List.range (2 ^ innerDepth (padCount S))).map leafAt)
  (⟨o, ⟨τ, List.ofFn f.tauSalt, js.map fun j => (ch j, cm j), js.map salt,
      js.map (siblings layers (innerDepth (padCount S)))⟩⟩,
    ⟨(layers.getLastD []).getD 0 default, m, ⟨cin, f.ρ, f.σ, tauLeaf (packing.bit τ) (List.ofFn f.tauSalt), y⟩⟩)

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

/-- **The simulator's answer at any coins**: the public table with the dummy tape's slot, committed hidden once under
    the dummy tape's salts and blinds, and both simulated repetitions on it. -/
def simResponse [Inhabited Digest] (s : DecidedStatement D commit) (r : SimTape E (constraints s) saltBits)
    (c : MaskedSessionCoins E (constraints s)) : MaskedSessionResponse Digest E (constraints s) :=
  let w : Witness (constraints s) := ⟨fillSlot (slot s) r.dummy.slot (publicTable (constraints s)), r.dummy.salts⟩
  let committed := hiddenCommit ω padding node leaf saltBits packing.pack packing.bit _ w r.dummy.blinds
  let run := fun (k : Fin 2) => simRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low
    (constraints s) (w.repetition saltBits k) committed.1 r.dummy.blinds k (link (constraints s) c.points) (r.reps k)
  let a₁ := run 0 c.first
  let a₂ := run 1 c.second
  ⟨committed.2, a₁.2, a₂.2, (a₁.1, a₂.1)⟩

/-- **The simulator**: its answer, or none exactly where the masked prover stops at the coins alone
    (`MaskedSessionCoins.stops`). -/
def simulate [Inhabited Digest] (s : DecidedStatement D commit) (r : SimTape E (constraints s) saltBits)
    (c : MaskedSessionCoins E (constraints s)) : Option (MaskedSessionResponse Digest E (constraints s)) :=
  if c.stops packing pinned (slot s) then none
  else some (simResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
    slot s r c)

end Constructions.FlockTyped
