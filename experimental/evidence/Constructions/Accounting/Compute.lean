module

public import evidence.legacy.Verity
public import verity.protocols.Encoding
public import PouwPearlPlus.Tile

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

open PouwVerifier.PearlPlus PouwCommit

/- One position in each of three HM96 trees. Keep the actual inner dimension
   and use a single output to exercise the arithmetic on CPU. -/
namespace Verity.PearlPlus

abbrev k := 1024
private abbrev rowBytes := 4*k + HM96_SALT
abbrev size := rowBytes*2 + 64 + HM96_SALT

/-- The verifier builds the single-tile pass from the salt and the three
    published roots. No file manifest or choice of noise from the prover. -/
structure Roots where
  salt : ByteArray
  a : ByteArray
  b : ByteArray
  transcript : ByteArray

private def statement (x : Roots) : Except String Pass := do
  let ⟨salt,ra,rb,root⟩ := x
  unless [ra,rb,root].all (·.size == 64) do throw "root width"
  let weights ← weightsRoot [(0,rb)]
  let records : List UnitRecord := [{matmul := ⟨0,1,k,1,0⟩, realRows := 1, kKept := k}]
  return ⟨{tileM := 1, tileN := 1}, salt, [(0,rb)], weights, records,
    [ra], root, 1, recordsRoot salt weights [] records, [none]⟩

def prepare (salt a b blindA blindB blindT : ByteArray) : Except String (Roots × ByteArray) := do
  unless [blindA,blindB,blindT].all (·.size == HM96_SALT) do throw "blind width"
  let bv := b ++ blindB
  let rb ← (← rowsDomain (weightBinding 0) (-2) 1 HM96 false).root ROW_SCHEMA #[bv]
  let weights ← weightsRoot [(0,rb)]
  let av := a ++ blindA
  let ra ← (← rowsDomain (activationBinding salt 0) 0 1 HM96 false).root ROW_SCHEMA #[av]
  let ops ← Words.encode salt rb (← Words.fixedNoise salt rb k) 0 k [0] [a] [0] [b]
  let value := Words.leaf (← Words.checked ops) ++ blindT
  let root ← (← transcriptDomain salt weights 1 HM96).root TILE_SCHEMA #[value]
  return (⟨salt,ra,rb,root⟩, av ++ bv ++ value)

/-- Link both opened operands to the caller's ordered rows. The tile
    check separately verifies each opening against its own commitment. -/
def opens (wire a b : ByteArray) : Bool :=
  wire.size == size && wire.extract 0 (4*k) == a &&
    wire.extract rowBytes (rowBytes+4*k) == b

def verifyTile (p : Roots) (b : ByteArray) : TileOutcome := Id.run do
  let .ok fixed := statement p | return .fail "statement"
  if b.size != size then return .fail "opening length"
  let o : TileOpening := {
    a := [⟨0,b.extract 0 rowBytes,[]⟩],
    b := [⟨0,b.extract rowBytes (2*rowBytes),[]⟩], leaf := ⟨0,b.extract (2*rowBytes) size,[]⟩ }
  return checkTile fixed (Words.fixedNoise fixed.salt p.b k) 0 o

/-- The parent can check the opened bytes against other claims without
    asking the prover to send a second copy. -/
def proveTile {I : Exchange.Inputs} (p : Roots)
    (opening : I Exchange.prover → Bits (8*size)) (bind : ByteArray → Bool) :
    Exchange.Script I Unit :=
  discard <| Exchange.checkedMessage Exchange.prover (pure fun w => .pure (opening w)) (pure fun b _ =>
    let wire := Bits.toBytes b
    bind wire && verifyTile p wire == .pass)

end Verity.PearlPlus
