# Sourced by `run.sh`, `converse.sh` and `masked.sh`: builds the example, and `evaluate` runs the Lean file on its
# standard input with the library's modules compiled.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
lake build Proofs.Constructions.FlockTyped.Example.Run Proofs.Constructions.FlockTyped.Example.Converse \
  Proofs.Constructions.FlockTyped.Example.Masked constructions.FlockTyped.MaskedSession:dynlib \
  constructions.FlockTyped.Example.Toy:dynlib constructions.FlockTyped.Conversation:dynlib \
  constructions.FlockTyped.Digests:dynlib Flock.Piop:dynlib Flock.Merkle:dynlib | tail -1
verity=$(realpath ../../verity) experimental=$(realpath ../../experimental)/.lake/build/lib
native=(-Dinterpreter.prefer_native=true)
load() { native+=("--load-dynlib=$1"); }
load "$verity/circuits/base/.lake/build/lib/libcore__base_Base.so"
load "$verity/commitments/lean/.lake/build/lib/libcore__commitments_Commitments.so"
# Each library after the ones it imports.
for m in Bytes Hash Hm96 Merkle Schedule Transcript Proof Piop; do
  load "$verity/protocols/proof/flock/verifier/.lake/build/lib/lean/flock__verifier_Flock_$m.so"
done
for l in ExperimentalDefinitions ExperimentalClaims Common; do load "$experimental/libverity__experimental_$l.so"; done
for m in Memo Values TableRounds Lincheck Zerocheck Link RingSwitch Front OpeningSchedule OpeningPaths Opening OpeningProver \
    Extractor Session Turns Phase OpeningPhase Conversation Digests Hidden Statement Example_Toy \
    OpeningHidden OpeningHiddenProver Masked Pads MaskedFront Inner MaskedRepetition Columns MaskedSession; do
  load "$experimental/lean/verity__experimental_constructions_FlockTyped_$m.so"
done
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
evaluate() {
  cat > "$work/Example.lean"
  lake env lean "${native[@]}" "$work/Example.lean"
}
