module

public import constructions.Common.Commit
public import constructions.PearlPlus.Matmul
meta import constructions.PearlPlus.Matmul
public import constructions.PearlPlus.Correct
public import constructions.PearlPlus.Complete
public import constructions.PearlPlus.Matches
meta import constructions.Common.Commit
meta import constructions.PearlPlus.Correct
meta import constructions.PearlPlus.Complete
meta import constructions.PearlPlus.Matches

/-! A complete example over the integers modulo 2^16. Both the honest and
    forged prover run through the projected endpoints. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity
namespace Toy

open Common.Toy (mix positional)

/-- The toy ring: the integers modulo 2^16. A row is its entries and then one blind word. -/
def entries (row : List Nat) : List Nat := row.dropLast

/-- The noise `tileWords` adds to entry l of a row of A, and of the row of B at position j. -/
def noiseA (salt rootB : Nat) (ra : List Nat) (l : Nat) : Nat := mix [salt, mix ra, rootB, l] % 4
def noiseB (salt rootB j l : Nat) : Nat := mix [salt, rootB, j, l] % 4

/-- The columns retain their positions in the full right operand. -/
abbrev Cell := List Nat × Nat × List Nat

def cells (x : Operands) : List Cell :=
  Common.product x.a (x.tile.cols.zip x.b)

/-- An opening supplies lists. Use the common prefix of the two rows,
    after removing their blinds. Shape validity is a separate condition. -/
def withEntries (cell : Cell) (f : ∀ {k : Nat}, (Fin k → UInt16) → (Fin k → UInt16) → UInt16) : UInt16 :=
  let z := (entries cell.1).zip (entries cell.2.2)
  f (k := z.length) (fun i => UInt16.ofNat (z.get i).1) (fun i => UInt16.ofNat (z.get i).2)

def leftMask (c rootB : Nat) (a : List Nat) {k : Nat} (i : Fin k) : UInt16 :=
  UInt16.ofNat (noiseA c rootB a i.val)

def rightMask (c rootB j : Nat) {k : Nat} (i : Fin k) : UInt16 :=
  UInt16.ofNat (noiseB c rootB j i.val)

/-- The verifier needs only the second output of each masked product. -/
def tileWords (c : Nat) (x : Operands) : List Nat :=
  (cells x).map fun cell =>
    (withEntries cell fun a b =>
      Modular.maskedDot (leftMask c x.rootB cell.1) (rightMask c x.rootB cell.2.1) a b).toNat

/-- A call of shape [m, n, k]: m rows of A, n rows of B, depth k. Tiles are 2 by 2, each of k tickets. -/
def layout : List Nat → List Tile
  | [m, n, _] => (List.range (m / 2)).flatMap fun i => (List.range (n / 2)).map fun j =>
      ⟨[2 * i, 2 * i + 1], [2 * j, 2 * j + 1]⟩
  | _ => []

/-- Toy parameters. The commitment is Common's toy one. The inert-work bound: at most one word in four is
    zero. Three tickets are drawn. -/
def scheme : Scheme where
  width := 32
  Product := List Nat
  salt coin roots := mix (coin :: roots)
  commit := (positional 0).commit
  path := (positional 0).path
  opens _ := (positional 0).opens
  digest := mix
  layout := layout
  tickets shape _ := shape[2]?.getD 0
  product c x := some (tileWords c x)
  rule _ _ ws := ws.all (· < 65536)
  within _ _ ws := decide (ws.count 0 * 4 ≤ ws.length)
  sample source _ tickets := (List.range 3).map fun j => mix [source, j] % tickets

/-- Two different depths require two fixed operands. Each row ends in its blind. -/
def work : Witness where
  operands := [
    [[1, 2, 3, 91], [4, 5, 6, 92], [7, 8, 9, 93], [10, 11, 12, 94]],
    [[1, 2, 3, 4, 5, 95], [2, 3, 4, 5, 6, 96], [3, 4, 5, 6, 7, 97], [4, 5, 6, 7, 8, 98]]]
  calls := [(0, [4, 4, 3], [[3, 1, 4, 81], [1, 5, 9, 82], [2, 6, 5, 83], [3, 5, 8, 84]]),
    (1, [2, 4, 5], [[9, 7, 9, 3, 2, 85], [3, 8, 4, 6, 2, 86]])]
  blind u := [1000 + u]

-- List.zip truncates to the shorter input, so check both depths independently.
#guard (work.inputs scheme).all fun x =>
  (x.a ++ x.b).all fun row => x.shape[2]? == some (entries row).length

def d : Message := work.declaration scheme
def c1 : Message := word 32 2024
def c2 : Message := word 32 6

-- An honest run is accepted, at these challenges and at others.
#guard verdict scheme 32 32 (honest scheme work) d c1 c2 = some [true]
#guard verdict scheme 32 32 (honest scheme work) d (word 32 5) (word 32 123456) = some [true]

-- The ticket lays out six tiles of 3, 3, 3, 3, 5 and 5 tickets; the sample draws tiles 3, 3 and 4.
#guard weights scheme (work.ticket scheme 0) = [3, 3, 3, 3, 5, 5]
#guard picks scheme (work.ticket scheme 0) (unword c2) = [3, 3, 4]

/-- A prover whose ticket commits a leaf that is not the digest of tile 0's words, and is honest
    otherwise. -/
def forged : Strategy := fun dl =>
  let salt := scheme.salt (unword ((dl.head?.bind List.head?).getD [])) (work.operands.map scheme.commit)
  let leaves := (work.leaves scheme salt).set 0 [0, 1000]
  let T : Ticket := {work.ticket scheme salt with root := scheme.commit leaves}
  match dl with
  | [_] => some (enc 32 T.words)
  | [_, [_, c2]] => ((picks scheme T (unword c2)).mapM fun u => (work.opening scheme salt u).map fun o =>
      {o with path := scheme.path leaves u}.words).map fun os => enc 32 (unframes os)
  | _ => none

-- It is accepted when the sample misses tile 0, and rejected when the sample draws it.
#guard verdict scheme 32 32 forged d c1 c2 = some [true]
#guard picks scheme (work.ticket scheme 0) 1 = [0, 0, 1]
#guard verdict scheme 32 32 forged d c1 (word 32 1) = some [false]

-- A ticket on an operand the declaration does not register is rejected.
#guard verdict scheme 32 32 (honest scheme work) (enc 32 [5]) c1 c2 = some [false]

-- A challenge of the wrong width ends the run with no verdict.
#guard verdict scheme 32 32 (honest scheme work) d (word 31 2024) c2 = none


def plain (x : Operands) : List Nat :=
  (cells x).map fun cell => (withEntries cell (fun a b => Modular.dot a b)).toNat

def removeNoise (c : Nat) (x : Operands) (T : List Nat) : List Nat :=
  List.zipWith (fun w cell =>
    let d := withEntries cell fun a b =>
      Modular.correction (leftMask c x.rootB cell.1) (rightMask c x.rootB cell.2.1) a b
    (UInt16.ofNat w - d).toNat) T (cells x)

/-- The same pointwise law covers packed matrices and arbitrary openings. -/
theorem denoises : scheme.Denoises removeNoise fun _ x _ y => y = plain x := by
  intro c x T e
  rw [← Option.some.inj e]
  simp only [removeNoise, plain, tileWords, List.zipWith_map_left, List.zipWith_self]
  refine List.map_congr_left fun cell _ => ?_
  simp only [withEntries, UInt16.ofNat_toNat, Modular.unmask]

/-- The first tile of the first call of `work`. -/
def operands : Operands := (work.inputs scheme)[0]'(by decide)

-- At two salts the useful output is the same and the additional values differ.
#guard plain operands = [17, 41, 38, 83]
#guard (scheme.decodedProduct removeNoise 5 operands).map (·.1) = (scheme.decodedProduct removeNoise 6 operands).map (·.1)
#guard ((scheme.decodedProduct removeNoise 5 operands).map Prod.snd : Option (List Nat)) != (scheme.decodedProduct removeNoise 6 operands).map Prod.snd


/-- The toy sample draws below the total. -/
theorem sampleBelow : SampleBelow scheme := by
  intro source words W hW n hn
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hn
  exact Nat.mod_lt _ hW

/-- The sources on which a prover's run is accepted, of the first 64. -/
def acceptedSources (σ : Rounds.Execution.Strategy) : Nat :=
  ((List.range 64).filter fun s => verdict scheme 32 32 σ d c1 (word 32 s) == some [true]).length

-- The honest prover is accepted on every source.
#guard acceptedSources (honest scheme work) = 64

-- The forged ticket holds 22 tickets, 3 of them on tile 0. It is accepted on 50 sources: exactly
-- those whose three draws miss tile 0.
#guard total scheme (work.ticket scheme 0) = 22
#guard acceptedSources forged = 50
#guard ((List.range 64).filter fun s => (picks scheme (work.ticket scheme 0) s).all (· != 0)).length = 50

-- Uniform tickets would miss tile 0 on 19^3 of 22^3 sequences, 41.2 sources of 64. The toy sampler is
-- not uniform: on this event it is 9 sources away, and the headline holds of it with η no less.
#guard miss 22 3 3 0 = 19 ^ 3
#guard 50 * 22 ^ 3 ≤ miss 22 3 3 0 * 64 + 9 * 22 ^ 3
#guard ¬(50 * 22 ^ 3 ≤ miss 22 3 3 0 * 64 + 8 * 22 ^ 3)

/-- The runs of the instance: the first challenges 2024 and 5, the second challenge 6. -/
def runs : Bool → Message := fun w => if w then word 32 2024 else word 32 5

/-- Every slot of the first draw, of each side, row and word of the toy tile, and its first bit. -/
def slots : List (Nat × Position) :=
  (List.range 2).flatMap fun r => (List.range 4).flatMap fun e => [(0, (false, r, e, 0)), (0, (true, r, e, 0))]

theorem passes : ∀ w, verdict scheme 32 32 (honest scheme work) d (runs w) c2 = some [true] := by
  intro w
  rw [verdict_eq]
  cases w <;> decide +kernel

theorem drawn : ∀ w, draws scheme (ticketMsg (honest scheme work) (runs w)) c2 = [3, 3, 4] := by
  intro w; cases w <;> decide +kernel

/-- **The handoff is not vacuous.** A FAMILY of two executions of the honest prover, the first challenge
    and with it the salt varying, the sample's source fixed. Both are accepted (`passes`, by evaluation); the
    trace is the bits the verifier reads at the slots of the first draw, so `wire` holds with each slot its
    own gate; tile 3 is drawn first at draw 0 in both runs (`drawn`), so its bits are `Selected`. -/
theorem instance_matches :
    Matches (fun _ : Bool => True)
        (fun w (i : Fin slots.length) =>
          sent scheme (ticketMsg (honest scheme work) (runs w)) c2 (openingsMsg (honest scheme work) (runs w) c2)
            (slots.get i))
        (fun w => PearlPlus.operands scheme (ticketMsg (honest scheme work) (runs w)) c2 (openingsMsg (honest scheme work) (runs w) c2))
        (fun _ => True)
        (Selected (fun _ => True) (fun w => draws scheme (ticketMsg (honest scheme work) (runs w)) c2) slots.get) ∧
      Selected (fun _ => True) (fun w => draws scheme (ticketMsg (honest scheme work) (runs w)) c2) slots.get
        (3, (false, 0, 0, 0)) :=
  ⟨(matches_operands (honest scheme work) (fun _ => d) runs (fun _ => c2) (fun w _ => passes w) slots.get
      (fun i => some i) (fun _ _ _ => trivial) ⟨true, trivial⟩ (fun _ _ _ => rfl)).1,
    ⟨⟨0, by decide⟩, 0, rfl, fun w _ => by simp only [drawn w]; decide⟩⟩

end Toy
end Constructions.PearlPlus
