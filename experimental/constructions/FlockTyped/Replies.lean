module

public import constructions.FlockTyped.Challenges
public import constructions.FlockTyped.Framing

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section formats
variable {E Digest : Type}

/-- A level's answers to its queries: the rows, the salts and the paths, each a list of lists. -/
def Format.queried (paths : Format (List (List Digest))) : Format (Queried Digest) :=
  (Format.rows.pair (Format.salts.pair paths)).map
    (fun p => ⟨p.1, p.2.1, p.2.2⟩) fun q => (q.rows, q.salts, q.paths)

def Format.queries (c : Codec Digest) (w : Nat) : Format (List (Queried Digest)) :=
  Format.framed (.list (.queried (.paths c w))) (Frame.queries w)
    (Frame.advances_queries w)
    (by
      apply Format.Tracks.list
      unfold Format.queried
      apply Format.Tracks.map
      exact (Format.tracks_blocks _ _ _).pair
        ((Format.tracks_blocks _ _ _).pair (Format.tracks_blocks _ _ _)))

theorem Format.queries_eq (c : Codec Digest) (w : Nat) :
    Format.queries c w = .list (.queried (.paths c w)) := by
  erw [Format.queries, Format.framed_eq]

end formats

namespace Replies
variable {E D : Type} (f : Format E)

def zerocheck (S : Constraints) : Replies (ZerocheckResponse E S) := do
  let row := f.vector 64
  let (ab,c) ← next (row.pair row)
  let rounds ← vectorM (next (f.pair f)) (S.m - 6)
  let (a,b) ← next (f.pair f)
  return ⟨ab,c,rounds,a,b⟩

def lincheck (S : Constraints) : Replies (LincheckResponse E S) := do
  let rounds ← vectorM (next (f.pair f)) (S.kLog - 6)
  return ⟨rounds,← next (f.vector 64)⟩

def ringSwitch (S : Constraints) : Replies (RingSwitchResponse E S) := do
  return ⟨← vectorM (next (f.vector 128)) S.claims⟩

/-- The last lanes share a frame with the next cap or the final word. -/
def lanes {X : Type} (k : Nat) (last : Format X) : Replies (List (Said E) × X) := do
  let head ← vectorM (next f.said) (k - 1)
  let (tail,x) ← next ((Format.list f.said).pair last)
  return (List.ofFn head ++ tail,x)

def fold (cap : Format (List D)) (m l : Nat) : Replies (Fold D E) := do
  let (rounds,root) ← lanes f (lanesAt m l) cap
  let samples ← vectorM (next (f.pair f.said)) 2
  return ⟨rounds,root,List.ofFn samples,← next f.said⟩

variable (coin : Codec E) (bits : Nat) (digest : Codec D) (db : Nat)
local notation "num" => Format.number coin bits
local notation "cap" => Format.fixedList digest db

def opening (m : Nat) : Replies (OpeningResponse D E) := do
  let value ← next num
  let first ← next (num).said
  let folds ← (List.range (levelsAt m - 1)).mapM (fold num cap m)
  let (last,word) ← lanes num (lanesAt m (levelsAt m - 1))
    ((num).fields bits (Format.width_number coin bits))
  return ⟨value,first,folds,last,word⟩

def repetition (S : Constraints) : Replies (RepetitionResponse D E E S) := do
  return ⟨← zerocheck num S,← lincheck num S,← ringSwitch num S,← opening coin bits digest db S.m⟩

def session (S : Constraints) : Replies (SessionResponse D E E S) := do
  let root ← next cap
  let first ← repetition coin bits digest db S
  let second ← repetition coin bits digest db S
  let answers := next (Format.queries digest db)
  return ⟨root,first,second,(← answers,← answers)⟩

end Replies

namespace Messages
variable {E D : Type} (f : Format E)

def front {S : Constraints} (z : ZerocheckResponse E S) (l : LincheckResponse E S)
    (r : RingSwitchResponse E S) : List Message :=
  let row := f.vector 64
  let pair := (f.pair f).write
  (row.pair row).write (z.rowAB,z.rowC) ::
    (List.ofFn fun i => pair (z.rounds i)) ++ [pair (z.a,z.b)] ++
    (List.ofFn fun i => pair (l.rounds i)) ++ [row.write l.row] ++
    (List.ofFn fun i => (f.vector 128).write (r.slices i))

def lanes {X : Type} (k : Nat) (last : Format X) (rounds : List (Said E)) (pad : Said E)
    (x : X) : List Message :=
  let head := List.ofFn fun i : Fin (k - 1) => f.said.write (rounds.getD i.val pad)
  head ++ [((Format.list f.said).pair last).write (rounds.drop (k - 1),x)]

def fold (cap : Format (List D)) (m l : Nat) (r : Fold D E) : List Message :=
  let samples := List.ofFn fun i : Fin 2 =>
    (f.pair f.said).write (r.samples.getD i.val (r.batch.1.c0,r.batch))
  lanes f (lanesAt m l) cap r.rounds r.batch r.cap ++ samples ++ [f.said.write r.batch]

variable (coin : Codec E) (bits : Nat) (digest : Codec D) (db : Nat)
local notation "num" => Format.number coin bits
local notation "cap" => Format.fixedList digest db

def opening (m : Nat) (r : OpeningResponse D E) : List Message :=
  let folds := ((List.range (levelsAt m - 1)).zip r.folds).flatMap fun (l,v) => fold num cap m l v
  (num).write r.value :: (num).said.write r.first :: folds ++
    lanes num (lanesAt m (levelsAt m - 1)) ((num).fields bits (Format.width_number coin bits))
      r.last r.first r.word

def repetition {S : Constraints} (r : RepetitionResponse D E E S) : List Message :=
  front num r.zerocheck r.lincheck r.ringSwitch ++ opening coin bits digest db S.m r.opening

def session {S : Constraints} (r : SessionResponse D E E S) : List Message :=
  let answers := (Format.queries digest db).write
  (cap).write r.root :: repetition coin bits digest db r.first ++
    repetition coin bits digest db r.second ++ [answers r.openings.1,answers r.openings.2]

end Messages
end Constructions.FlockTyped
