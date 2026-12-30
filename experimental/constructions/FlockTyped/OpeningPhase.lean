import constructions.FlockTyped.Conversation

/-! **The opening as one phase**: a level's lanes, a level below the last, and the opening, whose levels below the last
are a list of phases, one a level. Lists of a length the schedule gives are read by index, z past their end. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

theorem getD_ofFn_append {X : Type} {n : Nat} (f : Fin n → X) (l : List X) (x : X) :
    (fun i : Fin n => (List.ofFn f ++ l).getD i.val x) = f := by
  funext i
  simp [List.getD_eq_getElem?_getD, List.getElem?_append]

theorem getD_ofFn {X : Type} {n : Nat} (f : Fin n → X) (x : X) :
    (fun i : Fin n => (List.ofFn f).getD i.val x) = f := by simp

theorem drop_ofFn_append {X : Type} {n : Nat} (f : Fin n → X) (l : List X) : (List.ofFn f ++ l).drop n = l := by
  simp

section
variable {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat) (z : E)

/-- A draw of k numbers, a list. -/
def numbersPhase (k : Nat) : Phase Unit (List E) :=
  .via (.draw (k * bits) (.vector (.number coin bits) k)) id id List.ofFn (fun c i => c.getD i.val z)
    (coins := fun x => getD_ofFn x z)

/-- **A level's lanes**, k of them: the first lane's coins; then, for each further lane, the message after the lane
before and that lane's coins. -/
def lanesPhase (k : Nat) : Phase (Fin (k - 1) → Said E) (List (Wide E)) :=
  let n := Format.number coin bits
  .via (.append (.draw (2 * bits) n.wide) (.rounds (k - 1) n.said (2 * bits) n.wide)) Prod.snd ((), ·)
    (fun (first, rest) => first :: List.ofFn rest) (fun c => (c.getD 0 ⟨z, z⟩, fun i => c.getD (i.val + 1) ⟨z, z⟩))
    (coins := fun x => Prod.ext rfl (getD_ofFn x.2 _))

/-- An out-of-domain point of a table of zcols columns, its value and message, and its batching coin. -/
def samplePhase (zcols : Nat) : Phase (E × Said E) (List E × E) :=
  let n := Format.number coin bits
  .via (.append (numbersPhase coin bits z (zcols + 4)) <| .append (.send (n.pair n.said)) <| .draw bits n)
    (fun (_, value, _) => value) (fun value => ((), value, ())) (fun (point, _, β) => (point, β))
    (fun c => (c.1, (), c.2))

/-- **Level l below the last**: its lanes; the message after them, with the next table's cap; that table's two samples;
the queries, their consistency coins, the batch's message and its coin. -/
def foldPhase (m l : Nat) : Phase (Fold Digest E) (FoldCoins E) :=
  let n := Format.number coin bits
  let q := (levelAt m l).queries
  let a := Nat.log2 (q - 1) + 1
  .via (.append (lanesPhase coin bits z (lanesAt m l)) <|
      .append (.send ((Format.list n.said).pair (.list (.fixed digest digestBits)))) <|
      .append (.each 2 (samplePhase coin bits z (levelAt m (l + 1)).cols)) <|
      .append (numbersPhase coin bits z q) <| .append (numbersPhase coin bits z a) <|
      .append (.send n.said) <| .draw bits n)
    (fun (head, (tail, cap), samples, _, _, batch, _) => ⟨List.ofFn head ++ tail, cap, List.ofFn samples, batch⟩)
    (fun f => (fun i => f.rounds.getD i.val (⟨z, z⟩, ⟨z, z⟩), (f.rounds.drop (lanesAt m l - 1), f.cap),
      fun i => f.samples.getD i.val (z, ⟨z, z⟩, ⟨z, z⟩), (), (), f.batch, ()))
    (fun (lanes, _, samples, queries, alpha, _, batch) => ⟨lanes, List.ofFn samples, queries, alpha, batch⟩)
    (fun c => (c.rounds, (), fun i => c.samples.getD i.val ([], z), c.query.queries, c.query.alpha, (), c.query.batch))
    (reply := fun x => by simp only [getD_ofFn_append, getD_ofFn, drop_ofFn_append])
    (coins := fun x => by simp only [getD_ofFn])

/-- **The opening**: its point; level 0's value and its batching coin; level 0's first message; the levels below the
last; the last level's lanes, its last message with the last word, its queries, their consistency coins and the batch's
coin. -/
def openingPhase (m : Nat) : Phase (OpeningResponse Digest E) (OpeningCoins E) :=
  let n := Format.number coin bits
  let k := lanesAt m (levelsAt m - 1)
  let q := (levelAt m (levelsAt m - 1)).queries
  let a := Nat.log2 (q - 1) + 1
  .via (.append (numbersPhase coin bits z (m - 7)) <| .append (.send n) <| .append (.draw bits n) <|
      .append (.send n.said) <|
      .append (.list (List.range (levelsAt m - 1)) (foldPhase coin bits digest digestBits z m)) <|
      .append (lanesPhase coin bits z k) <| .append (.send ((Format.list n.said).pair (.list n))) <|
      .append (numbersPhase coin bits z q) <| .append (numbersPhase coin bits z a) <| .draw bits n)
    (fun (_, value, _, first, folds, head, (tail, word), _) => ⟨value, first, folds, List.ofFn head ++ tail, word⟩)
    (fun o => ((), o.value, (), o.first, o.folds, fun i => o.last.getD i.val (⟨z, z⟩, ⟨z, z⟩),
      (o.last.drop (k - 1), o.word), (), (), ()))
    (fun (point, _, batch, _, folds, lanes, _, queries, alpha, β) => ⟨point, batch, folds, lanes, queries, alpha, β⟩)
    (fun c => (c.point, (), c.batch, (), c.folds, c.rounds, (), c.query.queries, c.query.alpha, c.query.batch))
    (reply := fun x => by simp only [getD_ofFn_append, drop_ofFn_append])

end

end Constructions.FlockTyped
