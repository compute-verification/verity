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

namespace Format

/-- Exactly one message. Decoding must exhaust the message. -/
def frame {X : Type} (f : Format X) : Format X Message where
  write x := [f.write x]
  read := Replies.next f

theorem flatten_ofFn_single {X : Type _} {n : Nat} (f : Fin n → X) :
    (List.ofFn fun i => [f i]).flatten = List.ofFn f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.ofFn_succ, List.flatten_cons, ih, List.singleton_append]

def frames {X : Type} (f : Format X) (n : Nat) : Format (Fin n → X) Message where
  write v := List.ofFn fun i => f.write (v i)
  read := vectorM (Replies.next f) n

/-- The public indices select the format of each consecutive block. -/
def indexed {I X : Type} (is : List I) (f : I → Format X Message) : Format (List X) Message where
  write xs := (is.zip xs).flatMap fun (i,x) => (f i).write x
  read := is.mapM (m := Replies) fun i => (f i).read

def parse {X B : Type} (f : Format X B) : StateT (List B) Option X := f.read

section
variable {X Y B : Type}

theorem parse_pair (f : Format X B) (g : Format Y B) :
    (f.pair g).parse = (do pure (← f.parse, ← g.parse)) := by
  funext m
  simp [parse,pair,StateT.bind,StateT.pure,Bind.bind,Pure.pure,Option.bind]
  cases f.read m <;> simp
  split <;> simp_all

theorem parse_map (f : Format X B) (pack : X → Y) (back : Y → X) :
    (f.map pack back).parse = (do pure (pack (← f.parse))) := by
  funext m
  simp [parse,map,StateT.bind,StateT.pure,Bind.bind,Pure.pure,Option.bind]
  cases f.read m <;> rfl

theorem parse_frame (f : Format X) : f.frame.parse = Replies.next f := rfl

theorem parse_frames (f : Format X) (n : Nat) :
    (f.frames n).parse = vectorM (Replies.next f) n := rfl

theorem parse_indexed {I : Type} (is : List I) (f : I → Format X Message) :
    (indexed is f).parse = is.mapM (fun i => (f i).parse) := rfl

theorem write_pair (f : Format X B) (g : Format Y B) (p : X × Y) :
    (f.pair g).write p = f.write p.1 ++ g.write p.2 := rfl

theorem write_map (f : Format X B) (pack : X → Y) (back : Y → X) (y : Y) :
    (f.map pack back).write y = f.write (back y) := rfl
end

variable {E D : Type} (f : Format E)

def zerocheck (S : Constraints) : Format (ZerocheckResponse E S) Message :=
  let row := f.vector 64
  let pair := f.pair f
  ((row.pair row).frame.pair ((pair.frames (S.m - 6)).pair pair.frame)).map
    (fun ((ab,c),rounds,a,b) => ⟨ab,c,rounds,a,b⟩)
    (fun z => ((z.rowAB,z.rowC),z.rounds,z.a,z.b))

def lincheck (S : Constraints) : Format (LincheckResponse E S) Message :=
  (((f.pair f).frames (S.kLog - 6)).pair (f.vector 64).frame).map
    (fun (rounds,row) => ⟨rounds,row⟩) (fun l => (l.rounds,l.row))

def ringSwitch (S : Constraints) : Format (RingSwitchResponse E S) Message :=
  ((f.vector 128).frames S.claims).map (fun slices => ⟨slices⟩) (·.slices)

def front (S : Constraints) :=
  (f.zerocheck S).pair ((f.lincheck S).pair (f.ringSwitch S))

/-- The last lanes share a frame with the next cap or the final word. -/
def lanes {X : Type} (k : Nat) (last : Format X) :=
  (f.said.frames (k - 1)).pair ((list f.said).pair last).frame

def fold (cap : Format (List D)) (m l : Nat) : Format (Fold D E) Message :=
  let k := lanesAt m l
  ((f.lanes k cap).pair (((f.pair f.said).frames 2).pair f.said.frame)).map
    (fun ((head,tail,root),samples,batch) => ⟨List.ofFn head ++ tail,root,List.ofFn samples,batch⟩)
    (fun r => ((fun i => r.rounds.getD i.val r.batch,r.rounds.drop (k-1),r.cap),
      fun i => r.samples.getD i.val (r.batch.1.c0,r.batch),r.batch))

variable (coin : Codec E) (bits : Nat) (digest : Codec D) (db : Nat)
local notation "num" => number coin bits
local notation "cap" => fixedList digest db

def levels (m : Nat) (is : List Nat) :=
  let last := lanes num (lanesAt m (levelsAt m - 1)) ((num).fields bits (width_number coin bits))
  (indexed is (fold num cap m)).pair last

def opening (m : Nat) : Format (OpeningResponse D E) Message :=
  let k := lanesAt m (levelsAt m - 1)
  let rest := levels coin bits digest db m (List.range (levelsAt m - 1))
  ((num).frame.pair ((num).said.frame.pair rest)).map
    (fun (value,first,fs,head,tail,word) => ⟨value,first,fs,List.ofFn head ++ tail,word⟩)
    (fun r => (r.value,r.first,r.folds,fun i => r.last.getD i.val r.first,r.last.drop (k-1),r.word))

def repetition (S : Constraints) : Format (RepetitionResponse D E E S) Message :=
  ((front num S).pair (opening coin bits digest db S.m)).map
    (fun ((z,l,r),o) => ⟨z,l,r,o⟩) (fun r => ((r.zerocheck,r.lincheck,r.ringSwitch),r.opening))

/-- Commit once, repeat twice, then open both repetitions. -/
def twice {R O : Type} (root : Format (List D)) (rep : Format R Message) (owed : Format O) :=
  root.frame.pair (rep.pair (rep.pair (owed.frame.pair owed.frame)))

def session (S : Constraints) : Format (SessionResponse D E E S) Message :=
  (twice cap (repetition coin bits digest db S) (queries digest db)).map
    (fun (root,first,second,opens) => ⟨root,first,second,opens⟩)
    (fun r => (r.root,r.first,r.second,r.openings))

end Format
end Constructions.FlockTyped
