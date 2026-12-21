-- Append to security/Proofs/Examples/Parity.lean for access to its private example definitions.
namespace Verity.Example.SharedWork

private def playPair (w : T) :=
  runLinked root child 0 (reg w.1) (wit (w.1 0)) (wit (w.1 0))
    (choices (w.1 1) w.2.1 Fin.elim0) (choices (w.1 2) w.2.2 Fin.elim0)
    (declaration w.1 false).sent (declaration w.1 true).sent
    (Memory.clocks true) (Memory.clocks true)

#eval do
  let yes := trials.filter playPair
  let joint := yes.countP fun (w : T) =>
    actual w.1 (source.output first) == xor (w.1 1) (w.1 2)
  IO.println s!"Trials {trials.length}, verdict one {yes.length}, verdict one and parity {joint}"
  unless (trials.length, yes.length, joint) == (128, 128, 64) do
    throw (IO.userError "unexpected count")
  IO.println "initial  salt1  salt2  output1  output2"
  for w in runs do
    let out := actual w ∘ source.output
    IO.println s!"{w 0}  {w 1}  {w 2}  {out first}  {out ⟨1, by decide⟩}"
end Verity.Example.SharedWork
