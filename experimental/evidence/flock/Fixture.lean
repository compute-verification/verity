import evidence.Constructions.Flock.Frames

namespace Fixture
open Verity

def readFiles (base : System.FilePath) : IO (Array (String × ByteArray)) :=
  #[("circuit","circuit.txt"),("public","pub-32.bin"),
    ("partition","partition.json"),("program","program.json")].mapM fun (key,path) => do
      return (key, ← IO.FS.readBinFile (base / path))

def send (bound : Nat) (table : String) (i : Nat) (payload : ByteArray) : IO (Bits (8 * bound)) := do
  let some padded := Verity.Flock.encodeProof bound table i payload | throw (IO.userError "proof too large")
  return padded

end Fixture
