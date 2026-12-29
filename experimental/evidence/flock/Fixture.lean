import Base.Bytes
import Lean.Data.Json
import evidence.Constructions.Flock.Frames

/-! What a stage's and a session's files hold, for the programs that play them back. -/
namespace Fixture
open Verity
open Lean (Json)
open _root_.Flock (V unhex)

def readFiles (base : System.FilePath) : IO (Array (String × ByteArray)) :=
  #[("circuit","circuit.txt"),("public","pub-32.bin"),
    ("partition","partition.json"),("program","program.json")].mapM fun (key,path) => do
      return (key, ← IO.FS.readBinFile (base / path))

def send (bound : Nat) (table : String) (i : Nat) (payload : ByteArray) : IO (Bits (8 * bound)) := do
  let some padded := Verity.Flock.encodeProof bound table i payload | throw (IO.userError "proof too large")
  return padded

/-! ## The recorded messages -/

def field (j : Json) (path : List String) : V Json := path.foldlM (fun j k => j.getObjVal? k) j
def bytes (j : Json) (path : List String) : V ByteArray := do unhex (← (← field j path).getStr?)
/-- Field elements in the byte order of a message. -/
def join (j : Json) : V ByteArray := do
  (← j.getArr?).foldlM (fun b x => return b ++ ⟨(← unhex (← x.getStr?)).data.reverse⟩) .empty

/-- One message per turn, with the number of coins the record lists per round. -/
def recorded (table : String) (bound : Nat) (j : Json) (proofs : Array ByteArray) :
    V (Array ByteArray × List Nat) := do
  let mut m := #[← bytes j ["coin_tree","nonce"],
    (← bytes j ["coin_tree","root"]) ++ (← bytes j ["coin_tree","key"]),
    ← bytes j ["link","root_b",table]]
  let points ← (← (← field j ["link","points"]).getArr?).mapM join
  m := m.push (points.foldl (· ++ ·) .empty) |>.push (← join (← field j ["link","y"]))
  let mut plan := []
  for s in ← (← field j ["streams"]).getArr? do
    let rounds ← (← field s ["rounds"]).getArr?
    plan ← rounds.toList.mapM fun r => do (← field r ["n"]).getNat?
    for r in rounds do
      m := m.push (← bytes r ["msg"]) |>.push (← join (← field r ["coins"]))
  for (proof,r) in proofs.zipIdx do
    let some frame := Verity.Flock.encodeProof bound table r proof | throw "proof too large"
    m := m.push (Bits.toBytes frame)
  return (m,plan)

end Fixture
