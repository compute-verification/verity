module

public import Proofs.Constructions.FlockTyped.TranscriptWiring
public import Proofs.Constructions.FlockTyped.LevelChallenges

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Circuit Rounds Common Word64 Constructions.FlockTyped.Frame
open scoped Program
open _root_.Flock (F128)

variable {n : Nat}

def queryInputs : List (Level × Nat) → Shape
  | [] => .axis 0
  | (_,q) :: ls => (ChallengeWords q 128).sum (queryInputs ls)

def levelChallengeBits : (rs : List (Level × List F128)) →
    (queryInputs (tableLayout (requests rs))).Pos → Bool
  | [] => Fin.elim0
  | (lv,xs) :: rs => Sum.elim (fieldBits lv xs) (levelChallengeBits rs)

abbrev TableTranscript (ns : List Nat) (ls : List (Level × Nat)) :=
  (transcript ns).sum (queryInputs ls)

def tableSource (n : Nat) (ns : List Nat) (ids : List Nat) :
    (k : Nat) → (ls : List (Level × Nat)) →
    (fieldPorts n k ls).Pos → (TableTranscript ns ls).Pos
  | 0, _ => Fin.elim0
  | k+1, [] => Sum.elim (.inl ∘ selectBuffer n ns (ids.headD 0))
      (tableSource n ns ids.tail k [])
  | k+1, (_,_) :: ls =>
    Sum.elim (Sum.elim (.inl ∘ selectBuffer n ns (ids.headD 0)) (.inr ∘ Sum.inl))
      (Sum.map id Sum.inr ∘ tableSource n ns ids.tail k ls)

def tableInput (ms : List Message) (rs : List (Level × List F128)) :
    (TableTranscript (ms.map List.length) (tableLayout (requests rs))).Pos → Bool :=
  Sum.elim (transcriptBits ms) (levelChallengeBits rs)

theorem tableSource_eq (ms : List Message) (rs : List (Level × List F128))
    (caps : List (CapMessage n)) (ids : List Nat)
    (same : caps.map Prod.snd = ids.map (delivered n ∘ messageAt ms)) :
    tableInput ms rs ∘ tableSource n (ms.map List.length) ids
      (caps.map Prod.fst).length (tableLayout (requests rs)) = fieldInputs caps rs := by
  induction caps generalizing ids rs with
  | nil =>
    funext i
    exact Fin.elim0 i
  | cons cap caps ih =>
    obtain ⟨p,x⟩ := cap
    cases ids with
    | nil => simp at same
    | cons i ids =>
      simp only [List.map_cons, List.cons.injEq, Function.comp_apply] at same
      obtain ⟨rfl,h⟩ := same
      funext u
      cases rs with
      | nil =>
        rcases u with b|t
        · exact congrFun (selectBuffer_eq n ms i) b
        · exact congrFun (ih [] ids h) t
      | cons r rs =>
        obtain ⟨lv,xs⟩ := r
        rcases u with (b|a)|t
        · exact congrFun (selectBuffer_eq n ms i) b
        · rfl
        · refine Eq.trans ?_ (congrFun (ih rs ids h) t)
          change tableInput ms ((lv,xs) :: rs) (Sum.map id Sum.inr
            (tableSource n (ms.map List.length) ids (caps.map Prod.fst).length
              (tableLayout (requests rs)) t)) = tableInput ms rs _
          cases tableSource n (ms.map List.length) ids (caps.map Prod.fst).length
            (tableLayout (requests rs)) t <;> rfl

def routedTables (n : Nat) (ns : List Nat) (masked : Bool)
    (ps : List (CapReader n)) (ls : List (Level × Nat)) (ids : List Nat) (reply : Nat) :
    Code (TableTranscript ns ls) Limb :=
  let wire : Wiring (TableTranscript ns ls) ((fieldPorts n ps.length ls).sum (buffer n)) :=
    .ofFn (Sum.elim (tableSource n ns ids ps.length ls) (.inl ∘ selectBuffer n ns reply))
  .ret wire ≫ fieldTableProgram n masked (tableWidth masked) ps ls

theorem routedTables_eq (ms : List Message) (rs : List (Level × List F128)) (masked : Bool)
    (caps : List (CapMessage n)) (ids : List Nat) (reply : Nat)
    (same : caps.map Prod.snd = ids.map (delivered n ∘ messageAt ms)) :
    (Word64.run (routedTables n (ms.map List.length) masked (caps.map Prod.fst)
      (tableLayout (requests rs)) ids reply) (Word64.bit ∘ tableInput ms rs) 0 != 0) =
      (Word64.run (fieldTableProgram n masked (tableWidth masked) (caps.map Prod.fst)
        (tableLayout (requests rs))) (Word64.bit ∘ Sum.elim (fieldInputs caps rs)
          (delivered n (messageAt ms reply))) 0 != 0) := by
  unfold Word64.run routedTables
  dsimp only
  rw [Program.run_seq, Program.run_ret]
  congr 3
  funext i
  simp only [Program.feed, Function.comp_apply, Wiring.get_ofFn]
  cases i with
  | inl b => exact congrArg Word64.bit (congrFun (tableSource_eq ms rs caps ids same) b)
  | inr b => exact congrArg Word64.bit (congrFun (selectBuffer_eq n ms reply) b)

def capReaders (n : Nat) (masked : Bool) (count : Nat) :=
  readCap n :: (List.range count).map fun j => readFoldCap n (masked && j == 0)

def queryLayout (rs : List (Level × List F128)) :=
  rs.map fun (lv,xs) => (lv,min lv.queries xs.length)

def queryWords (rs : List (Level × List F128)) : (queryInputs (queryLayout rs)).Pos → UInt64 :=
  Word64.bit ∘ cast (congrArg (fun ls => (queryInputs ls).Pos → Bool) (requests_layout rs))
    (levelChallengeBits rs)

def tableCheck (n : Nat) (ns : List Nat) (masked : Bool) (ls : List (Level × Nat))
    (folds : List Nat) (reply : Nat) :=
  routedTables n ns masked (capReaders n masked folds.length) ls (1 :: folds) reply

def fromTranscript (n : Nat) (ms : List Message) (masked : Bool) (rs : List (Level × List F128))
    (folds : List Nat) (reply : Nat) : Bool :=
  Word64.run (tableCheck n (ms.map List.length) masked (queryLayout rs) folds reply)
    (Sum.elim (Word64.bit ∘ transcriptBits ms) (queryWords rs)) 0 != 0

theorem fromTranscript_eq (n : Nat) (ms : List Message) (masked : Bool)
    (rs : List (Level × List F128)) (folds : List Nat) (reply : Nat) :
    fromTranscript n ms masked rs folds reply =
      let caps := capMessages n masked (delivered n (ms.headD []))
        ((folds.map (messageAt ms)).map (delivered n))
      (Word64.run (fieldTableProgram n masked (tableWidth masked) (caps.map Prod.fst)
        (tableLayout (requests rs))) (Word64.bit ∘ Sum.elim (fieldInputs caps rs)
          (delivered n (messageAt ms reply))) 0 != 0) := by
  let caps := capMessages n masked (delivered n (ms.headD []))
    ((folds.map (messageAt ms)).map (delivered n))
  have root : messageAt ms 1 = ms.headD [] := by cases ms <;> rfl
  have snd : caps.map Prod.snd = (1 :: folds).map (delivered n ∘ messageAt ms) := by
    cases folds <;> simp [caps, capMessages, List.map_map, Function.comp_def, root]
  have fst : caps.map Prod.fst = capReaders n masked folds.length := by
    unfold caps
    rw [capMessages_layout, List.length_map, List.length_map]
    rfl
  refine Eq.trans ?_ (routedTables_eq ms rs masked caps (1 :: folds) reply snd)
  rw [fst]
  let input := fun ls => (queryInputs ls).Pos → Bool
  let run := fun ls (x : input ls) =>
    Word64.run (routedTables n (ms.map List.length) masked (capReaders n masked folds.length)
      ls (1 :: folds) reply) (Sum.elim (Word64.bit ∘ transcriptBits ms) (Word64.bit ∘ x)) 0 != 0
  have same (ls) (e : tableLayout (requests rs) = ls) :
      run ls (cast (congrArg input e) (levelChallengeBits rs)) =
        run (tableLayout (requests rs)) (levelChallengeBits rs) := by
    subst ls
    rfl
  simp only [tableInput, Sum.comp_elim]
  exact same _ (requests_layout rs)

end Constructions.FlockTyped.Deployed
