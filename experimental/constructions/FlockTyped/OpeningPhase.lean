module

public import constructions.FlockTyped.Phase
public import constructions.FlockTyped.Values
public import constructions.FlockTyped.OpeningSchedule

/-! **The opening as one phase**: a level below the last, and the opening, whose levels below the last are a list of
phases, one a level. A list the schedule gives the length of is read by index, past its end a number of its own. -/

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

/-- Level l's lanes, the schedule's at m. -/
def lanesAt (m l : Nat) : Nat := (levelAt m l).lanes

theorem getD_ofFn_append {X : Type} {n : Nat} (f : Fin n → X) (l : List X) (x : X) :
    (fun i : Fin n => (List.ofFn f ++ l).getD i.val x) = f := by
  funext i
  simp [List.getD_eq_getElem?_getD, List.getElem?_append]

theorem getD_ofFn {X : Type} {n : Nat} (f : Fin n → X) (x : X) :
    (fun i : Fin n => (List.ofFn f).getD i.val x) = f := by simp

theorem getD_cons {X : Type} {n : Nat} (y : X) (f : Fin n → X) (x : X) :
    (fun i : Fin n => (y :: List.ofFn f).getD (i.val + 1) x) = f := getD_ofFn f x

theorem drop_ofFn_append {X : Type} {n : Nat} (f : Fin n → X) (l : List X) : (List.ofFn f ++ l).drop n = l := by
  simp

section
variable {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)

/-- A level's k lanes: the first lane's coins; then, for each further lane, the message after the lane before and that
lane's coins. -/
def lanesPhase (k : Nat) : Phase (Unit × (Fin (k - 1) → Said E)) (Wide E × (Fin (k - 1) → Wide E)) :=
  let n := Format.number coin bits
  .append (.draw (2 * bits) n.wide) (.rounds (k - 1) n.said (2 * bits) n.wide)

/-- An out-of-domain point of a table of zcols columns, its value and message, and its batching coin. -/
def samplePhase (zcols : Nat) : Phase (E × Said E) (List E × E) :=
  let n := Format.number coin bits
  .via (.append (.draw ((zcols + 4) * bits) (.vector n (zcols + 4))) <| .append (.send (n.pair n.said)) <| .draw bits n)
    (fun (_, value, _) => value) (fun value => ((), value, ())) (fun (point, _, β) => (List.ofFn point, β))
    (fun c => (fun i => c.1.getD i.val c.2, (), c.2)) (coins := fun x => by simp only [getD_ofFn])

/-- A level's close below the last, at q queries and the next table's zcols columns: the message of format f that opens
it; that table's two samples; the queries, their consistency coins, the batch's message and its coin. -/
def closePhase {T : Type} (f : Format T) (q zcols : Nat) :=
  let n := Format.number coin bits
  let a := Nat.log2 (q - 1) + 1
  Phase.append (.send f) <| .append (.each 2 (samplePhase coin bits zcols)) <|
    .append (.draw (q * bits) (.vector n q)) <| .append (.draw (a * bits) (.vector n a)) <|
    .append (.send n.said) <| .draw bits n

/-- **Level l below the last**: its lanes; the message after them, with the next table's cap; that table's two samples;
the queries, their consistency coins, the batch's message and its coin. -/
def foldPhase (m l : Nat) : Phase (Fold Digest E) (FoldCoins E) :=
  let n := Format.number coin bits
  let k := lanesAt m l
  .via (.append (lanesPhase coin bits k) <|
      closePhase coin bits ((Format.list n.said).pair (.fixedList digest digestBits)) (levelAt m l).queries
        (levelAt m (l + 1)).cols)
    (fun ((_, head), (tail, cap), samples, _, _, batch, _) => ⟨List.ofFn head ++ tail, cap, List.ofFn samples, batch⟩)
    (fun f => (((), fun i => f.rounds.getD i.val f.batch), (f.rounds.drop (k - 1), f.cap),
      fun i => f.samples.getD i.val (f.batch.1.c0, f.batch), (), (), f.batch, ()))
    (fun ((first, rest), _, samples, queries, alpha, _, batch) =>
      ⟨first :: List.ofFn rest, List.ofFn samples, List.ofFn queries, List.ofFn alpha, batch⟩)
    (fun c => let β := c.query.batch
      ((c.rounds.getD 0 ⟨β, β⟩, fun i => c.rounds.getD (i.val + 1) ⟨β, β⟩), (), fun i => c.samples.getD i.val ([], β),
        fun i => c.query.queries.getD i.val β, fun i => c.query.alpha.getD i.val β, (), β))
    (reply := fun x => by simp only [getD_ofFn_append, getD_ofFn, drop_ofFn_append])
    (coins := fun x => by simp only [getD_ofFn, getD_cons, List.getD_cons_zero])

/-- The last level: its lanes, its last message with the last word, its queries, their consistency coins and the batch's
coin. -/
def lastPhase (m : Nat) :=
  let n := Format.number coin bits
  let q := (levelAt m (levelsAt m - 1)).queries
  let a := Nat.log2 (q - 1) + 1
  Phase.append (lanesPhase coin bits (lanesAt m (levelsAt m - 1))) <|
    .append (.send ((Format.list n.said).pair (.fields n bits (Format.width_number coin bits)))) <|
    .append (.draw (q * bits) (.vector n q)) <| .append (.draw (a * bits) (.vector n a)) <| .draw bits n

/-- **The opening**: its point; level 0's value and its batching coin; level 0's first message; the levels below the
last; the last level. -/
def openingPhase (m : Nat) : Phase (OpeningResponse Digest E) (OpeningCoins E) :=
  let n := Format.number coin bits
  let k := lanesAt m (levelsAt m - 1)
  .via (.append (.draw ((m - 7) * bits) (.vector n (m - 7))) <| .append (.send n) <| .append (.draw bits n) <|
      .append (.send n.said) <|
      .append (.list (List.range (levelsAt m - 1)) (foldPhase coin bits digest digestBits m)) <|
      lastPhase coin bits m)
    (fun (_, value, _, first, folds, (_, head), (tail, word), _) => ⟨value, first, folds, List.ofFn head ++ tail, word⟩)
    (fun o => ((), o.value, (), o.first, o.folds, ((), fun i => o.last.getD i.val o.first), (o.last.drop (k - 1), o.word),
      (), (), ()))
    (fun (point, _, batch, _, folds, (lane, lanes), _, queries, alpha, β) =>
      ⟨List.ofFn point, batch, folds, lane :: List.ofFn lanes, List.ofFn queries, List.ofFn alpha, β⟩)
    (fun c => let β := c.batch
      (fun i => c.point.getD i.val β, (), β, (), c.folds,
        (c.rounds.getD 0 ⟨β, β⟩, fun i => c.rounds.getD (i.val + 1) ⟨β, β⟩), (), fun i => c.query.queries.getD i.val β,
        fun i => c.query.alpha.getD i.val β, c.query.batch))
    (reply := fun x => by simp only [getD_ofFn_append, drop_ofFn_append])
    (coins := fun x => by simp only [getD_ofFn, getD_cons, List.getD_cons_zero])

end

end Constructions.FlockTyped
