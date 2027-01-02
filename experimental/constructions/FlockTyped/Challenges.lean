module

public import constructions.FlockTyped.Format
public import constructions.FlockTyped.OpeningSchedule

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

section formats
variable {E Digest : Type}

def Format.number (coin : Codec E) (numberBits : Nat) : Format E := .fixed coin numberBits

theorem Format.width_number (coin : Codec E) (w : Nat) : Format.Width (Format.number coin w).read w :=
  Format.width_fixed coin w

def Format.wide (f : Format E) : Format (Wide E) := (f.pair f).map (fun p => ⟨p.1, p.2⟩) fun w => (w.c0, w.c1)

def Format.said (f : Format E) : Format (Said E) := f.wide.pair f.wide

end formats

namespace Draws
variable {E : Type} (f : Format E)

def zerocheck (S : Constraints) : Draws (ZerocheckCoins E S) := do
  let outer ← next (f.vector (S.m - 13))
  let z ← next f
  let rounds ← vectorM (next f) (S.m - 6)
  return ⟨outer,z,rounds⟩

def lincheck (S : Constraints) : Draws (LincheckCoins E S) := do
  let α ← next f
  let β ← next f
  let rounds ← vectorM (next f) (S.kLog - 6)
  let last ← next f
  return ⟨α,β,last,rounds⟩

def ringSwitch (S : Constraints) : Draws (RingSwitchCoins E S) := do
  let points ← vectorM (next (f.vector 7)) S.claims
  let batch ← next (f.vector S.claims)
  return ⟨points,batch⟩

def lanes (k : Nat) : Draws (List (Wide E)) := do
  let first ← next f.wide
  let rest ← vectorM (next f.wide) (k - 1)
  return first :: List.ofFn rest

def sample (cols : Nat) : Draws (List E × E) := do
  let point ← next (f.vector (cols + 4))
  return (List.ofFn point, ← next f)

def query (q : Nat) : Draws (QueryCoins E) := do
  let indices ← next (f.vector q)
  let alpha ← next (f.vector (Nat.log2 (q - 1) + 1))
  return ⟨List.ofFn indices,List.ofFn alpha,← next f⟩

def fold (m l : Nat) : Draws (FoldCoins E) := do
  let rounds ← lanes f (lanesAt m l)
  let samples ← vectorM (sample f (levelAt m (l + 1)).cols) 2
  return ⟨rounds,List.ofFn samples,← query f (levelAt m l).queries⟩

/-- After the first masked level the ordinary folds and final query resume. -/
def levels (m : Nat) (is : List Nat) : Draws (List (FoldCoins E) × List (Wide E) × QueryCoins E) := do
  let last := levelsAt m - 1
  let folds ← is.mapM (fold f m)
  let rounds ← lanes f (lanesAt m last)
  return (folds,rounds,← query f (levelAt m last).queries)

def opening (m : Nat) : Draws (OpeningCoins E) := do
  let point ← next (f.vector (m - 7))
  let batch ← next f
  let (folds,rounds,q) ← levels f m (List.range (levelsAt m - 1))
  return ⟨List.ofFn point,batch,folds,rounds,q⟩

def repetition (S : Constraints) : Draws (RepetitionCoins E S) := do
  return ⟨← zerocheck f S,← lincheck f S,← ringSwitch f S,← opening f S.m⟩

def twice {R X : Type} (S : Constraints) (rep : Draws R)
    (join : (Fin 2 → Fin (24 + S.blocksLog) → E) → R → R → X) : Draws X := do
  let points ← next ((f.vector (24 + S.blocksLog)).vector 2)
  return join points (← rep) (← rep)

/-- Decode one session from a challenge tape. The reader leaves any
suffix for its caller. Use Draws.all to require exact consumption. -/
def session (S : Constraints) : Draws (SessionCoins E S) :=
  twice f S (repetition f S) SessionCoins.mk

end Draws

def readSessionCoins {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) : Draws (SessionCoins E S) :=
  Draws.session (Format.number coin bits) S

variable {E : Type} [OfNat E 0]

def zeroOpeningCoins (m : Nat) : OpeningCoins E :=
  let zeros := fun n => List.replicate n (0 : E)
  let wides := fun n => List.replicate n (⟨0, 0⟩ : Wide E)
  let query := fun (lv : Level) => (⟨zeros lv.queries, zeros (Nat.log2 (lv.queries - 1) + 1), 0⟩ : QueryCoins E)
  ⟨zeros (m - 7), 0, (List.range (levelsAt m - 1)).map fun l =>
      ⟨wides (lanesAt m l), [(zeros ((levelAt m (l + 1)).cols + 4), 0), (zeros ((levelAt m (l + 1)).cols + 4), 0)],
        query (levelAt m l)⟩,
    wides (lanesAt m (levelsAt m - 1)), query (levelAt m (levelsAt m - 1))⟩

/-- Public challenge shape for both repetitions. The live receiver supplies the actual bits. -/
def zeroCoins (S : Constraints) : SessionCoins E S :=
  let rep : RepetitionCoins E S := ⟨⟨fun _ => 0, 0, fun _ => 0⟩, ⟨0, 0, 0, fun _ => 0⟩, ⟨fun _ _ => 0, fun _ => 0⟩,
    zeroOpeningCoins (E := E) S.m⟩
  ⟨fun _ _ => 0, rep, rep⟩

end Constructions.FlockTyped
