import Flock.ZkServer.Session
import Rows

namespace Fixture
open Connect VStar Verity

def readFiles (base : System.FilePath) : IO (Array (String × ByteArray)) :=
  #[("circuit","circuit.txt"),("public","pub-32.bin"),
    ("partition","partition.json"),("program","program.json")].mapM fun (key,path) => do
      return (key, ← IO.FS.readBinFile (base / path))

def send (i : Nat) (payload : ByteArray) : IO (Bits (8 * bound)) := do
  let table := FlockRun.table params
  let some padded := Verity.Flock.encodeProof bound table i payload | throw (IO.userError "proof too large")
  let reference := _root_.Flock.ZkServer.Session.proofFrame table i payload
  let bytes := bytesOfBits padded
  unless bytes.extract 0 reference.size == reference do throw (IO.userError "proof encoding")
  return padded

end Fixture
