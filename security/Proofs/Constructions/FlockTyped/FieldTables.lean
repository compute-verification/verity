module

public import Proofs.Constructions.FlockTyped.WireOpening

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity.Circuit Common Word64 Constructions.FlockTyped.Frame
open scoped Program

variable {n : Nat}

open _root_.Flock (F128)

def fieldBits (lv : Level) (xs : List F128) :
    (ChallengeWords (positions low lv xs).length 128).Pos → Bool :=
  fun (j,b) => packing.bit (xs.get ⟨j.val,j.isLt.trans_le (by
    rw [positionCount]; exact min_le_right _ _)⟩) b

theorem fieldBits_eq (lv : Level) (xs : List F128) :
    (addressesFrom lv (positions low lv xs).length).run @BoolGate.eval id (fieldBits lv xs) =
      addressBits lv.cap (lv.d-lv.cap) (positions low lv xs) := by
  have fit : (positions low lv xs).length ≤ xs.length := by
    rw [positionCount]; exact min_le_right _ _
  have bound : (positions low lv xs).length ≤ lv.queries := by
    rw [positionCount]; exact min_le_left _ _
  funext jt
  obtain ⟨j,t⟩ := jt
  simpa only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem j.isLt, Option.getD_some,
    addressBits] using! congrFun (addressesFrom_eq lv _ xs fit bound j) t

abbrev fieldPorts (n : Nat) := queryPorts n fun _ q => ChallengeWords q 128

def tableAddresses (n : Nat) : (k : Nat) → (ls : List (Level × Nat)) →
    Program BoolGate (fieldPorts n k ls) (levelPorts n k ls)
  | 0, _ => .ret (.id _)
  | k+1, [] => Program.parallel (.ret (.id _)) (tableAddresses n k [])
  | k+1, (lv,q) :: ls =>
    Program.parallel (Program.parallel (.ret (.id _)) (addressesFrom lv q)) (tableAddresses n k ls)

def requests (rs : List (Level × List F128)) :=
  rs.map fun (lv,xs) => (lv,positions low lv xs)

def fieldInputs : (ms : List (CapMessage n)) → (rs : List (Level × List F128)) →
    (fieldPorts n (ms.map Prod.fst).length (tableLayout (requests rs))).Pos → Bool
  | [], _ => fun _ => false
  | (_,x) :: ms, [] => Sum.elim x (fieldInputs ms [])
  | (_,x) :: ms, (lv,xs) :: rs => Sum.elim (Sum.elim x (fieldBits lv xs)) (fieldInputs ms rs)

theorem tableAddresses_eq (ms : List (CapMessage n)) (rs : List (Level × List F128)) :
    (tableAddresses n (ms.map Prod.fst).length (tableLayout (requests rs))).run
      @BoolGate.eval id (fieldInputs ms rs) = levelBits ms (requests rs) := by
  induction ms generalizing rs with
  | nil =>
    change (Program.ret (.id (.axis 0))).run @BoolGate.eval id (fun _ => false) = fun _ => false
    rw [Program.run_ret, Program.inputs_id]
  | cons msg ms ih =>
    obtain ⟨p,x⟩ := msg
    cases rs with
    | nil =>
      change (Program.parallel (Program.ret (.id (buffer n)))
        (tableAddresses n (ms.map Prod.fst).length (tableLayout (requests [])))).run
        @BoolGate.eval id (Sum.elim x (fieldInputs ms [])) =
          Sum.elim x (levelBits ms (requests []))
      rw [Program.run_parallel, Program.run_ret, Program.inputs_id, ih]
    | cons req rs =>
      obtain ⟨lv,xs⟩ := req
      change (Program.parallel (Program.parallel (Program.ret (.id (buffer n)))
        (addressesFrom lv (positions low lv xs).length))
        (tableAddresses n (ms.map Prod.fst).length (tableLayout (requests rs)))).run
        @BoolGate.eval id (Sum.elim (Sum.elim x (fieldBits lv xs)) (fieldInputs ms rs)) =
          Sum.elim (Sum.elim x (addressBits lv.cap (lv.d-lv.cap) (positions low lv xs)))
            (levelBits ms (requests rs))
      rw [Program.run_parallel, Program.run_parallel, Program.run_ret, Program.inputs_id,
        fieldBits_eq, ih]

def fieldTableProgram (n : Nat) (masked : Bool) (width : Nat → Level → Nat)
    (ps : List (CapReader n)) (ls : List (Level × Nat)) :
    Code ((fieldPorts n ps.length ls).sum (buffer n)) Limb :=
  let prepare := (tableAddresses n ps.length ls).parallel (.ret (.id (buffer n)))
  prepare.expand @boolean ≫ tableProgram n masked width ps ls

theorem fieldTableProgram_eq (masked : Bool) (width : Nat → Level → Nat)
    (ms : List (CapMessage n)) (rs : List (Level × List F128)) (reply : (buffer n).Pos → Bool) :
    (Word64.run (fieldTableProgram n masked width (ms.map Prod.fst) (tableLayout (requests rs)))
      (Word64.bit ∘ Sum.elim (fieldInputs ms rs) reply) 0 != 0) =
      tableDecision masked width ms (requests rs) reply := by
  unfold fieldTableProgram
  rw [run_boolean_seq, Program.run_parallel, tableAddresses_eq, Program.run_ret, Program.inputs_id]
  rfl

theorem requests_layout (rs : List (Level × List F128)) :
    tableLayout (requests rs) =
      rs.map (fun (lv,xs) => (lv,min lv.queries xs.length)) := by
  simp [tableLayout, requests, List.map_map, Function.comp_def, positionCount]

theorem capMessages_layout (masked : Bool) (root : (buffer n).Pos → Bool)
    (folds : List ((buffer n).Pos → Bool)) :
    (capMessages n masked root folds).map Prod.fst =
      readCap n :: (List.range folds.length).map fun j => readFoldCap n (masked && j == 0) := by
  cases folds with
  | nil => rfl
  | cons x xs =>
    simp [capMessages, List.range_succ_eq_map, Function.comp_def, List.map_const']

open Verity Rounds

theorem fieldTables_eq (masked : Bool) (rs : List (Level × List F128))
    (root : Message) (folds : List Message) (reply : Message)
    (hr : root.length ≤ n) (hf : ∀ m ∈ folds, m.length ≤ n) (ht : reply.length ≤ n) :
    let ms := capMessages n masked (delivered n root) (folds.map (delivered n))
    let ps := requests rs
    let verifier := fieldTableProgram n masked (tableWidth masked) (ms.map Prod.fst) (tableLayout ps)
    (Word64.run verifier (Word64.bit ∘ Sum.elim (fieldInputs ms rs) (delivered n reply)) 0 != 0) =
      (capValues masked root folds).any fun roots =>
        let levels := (ps.map Prod.fst).zip (roots.zip (ps.map Prod.snd))
        if masked then
          ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode reply).any fun o =>
            opened sizedNode sizedLeaf 1536
              (fun l lv => 2^lv.lanes + if l = 0 then extraLanes else 0) levels o.table
        else
          ((Format.queries digestCodec 512).codec.decode reply).any fun o =>
            opened sizedNode sizedLeaf 1536 (fun _ lv => 2^lv.lanes) levels o := by
  dsimp only
  rw [fieldTableProgram_eq]
  refine Eq.trans ?_ (authenticateTables_eq masked ((requests rs).map Prod.fst)
    ((requests rs).map Prod.snd) root folds reply hr hf ht)
  unfold authenticateTables
  rw [← List.zip_of_prod (xs := requests rs) rfl rfl]

end Constructions.FlockTyped.Deployed
