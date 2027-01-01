module

public import Proofs.Constructions.FlockTyped.LevelProgram
public import Proofs.Constructions.FlockTyped.CapProgram

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Verity.Circuit Common Word64 Constructions.FlockTyped.Frame
open scoped Program

variable {n : Nat}

def withCap {J : Shape} (p : CapReader n) (k : Code ((fieldsOutput n (buffer n)).sum J) Limb) :
    Code ((buffer n).sum J) Limb :=
  let parse : Program BoolGate ((buffer n).sum J) (Limb.sum ((fieldsOutput n (buffer n)).sum J)) :=
    program (msg,x) do
      let (valid,cap) ← p msg
      return (valid,cap,x)
  parse.expand @boolean ≫ guardBits (.ret (.left _ (.id _))) (.ret (.right _ (.id _)) ≫ k)

theorem withCap_eq {J : Shape} (p : CapReader n) (k : Code ((fieldsOutput n (buffer n)).sum J) Limb)
    (msg : (buffer n).Pos → Bool) (x : J.Pos → Bool) :
    (Word64.run (withCap (n := n) p k) (Word64.bit ∘ Sum.elim msg x) 0 != 0) =
      (capResult (n := n) p msg).any fun cap =>
        Word64.run k (Word64.bit ∘ Sum.elim cap x) 0 != 0 := by
  unfold withCap
  rw [run_boolean_seq, guardBits_eq]
  unfold Word64.run
  rw [Program.run_seq]
  simp -index only [Program.run_let, Program.run_ret, Program.inputs_left, Program.inputs_right,
    Program.inputs_pair, Program.inputs_id, Function.comp_def, Sum.elim_inl, Sum.elim_inr, capResult]
  rw [Program.run_ret, Program.inputs_left, Program.inputs_id, Sum.elim_inl]
  split <;> rename_i h <;> simp only [h, Bool.false_and, Bool.true_and, Option.any_none, Option.any_some]

def checkAndContinue {roots addresses tail : Shape}
    (p : Code (roots.sum (addresses.sum (buffer n))) Limb)
    (r : Code (tail.sum (buffer n)) Limb) :
    Code ((roots.sum addresses).sum tail |>.sum (buffer n)) Limb :=
    let first : Wiring ((roots.sum addresses).sum tail |>.sum (buffer n))
        (roots.sum (addresses.sum (buffer n))) :=
      .append (.left _ (.left _ (.left _ (.id _))))
        (.append (.left _ (.left _ (.right _ (.id _)))) (.right _ (.id _)))
    let rest : Wiring ((roots.sum addresses).sum tail |>.sum (buffer n))
        (tail.sum (buffer n)) :=
      .append (.left _ (.right _ (.id _))) (.right _ (.id _))
    Program.guardThen (.ret first ≫ p)
      (.ret rest ≫ r)

theorem checkAndContinue_eq {R A T : Shape} (p : Code (R.sum (A.sum (buffer n))) Limb)
    (r : Code (T.sum (buffer n)) Limb) (x : R.Pos → Bool) (a : A.Pos → Bool)
    (t : T.Pos → Bool) (m : (buffer n).Pos → Bool) :
    (Word64.run (checkAndContinue (n := n) p r)
      (Word64.bit ∘ Sum.elim (Sum.elim (Sum.elim x a) t) m) 0 != 0) =
      ((Word64.run p (Word64.bit ∘ Sum.elim x (Sum.elim a m)) 0 != 0) &&
       (Word64.run r (Word64.bit ∘ Sum.elim t m) 0 != 0)) := by
  unfold Word64.run checkAndContinue
  rw [Program.run_guardThen (eval := @Word64.eval) (test := (· != 0))]
  rw [Program.run_seq, Program.run_seq]
  simp only [Sum.comp_elim]
  simp -index only [Program.run_ret, Program.inputs_pair, Program.inputs_left,
    Program.inputs_right, Program.inputs_id, Function.comp_def, Sum.elim_inl, Sum.elim_inr]

abbrev CapMessage (n : Nat) := CapReader n × ((buffer n).Pos → Bool)
abbrev LevelData (n : Nat) := Level × Block n × List Nat

def parseCaps (ms : List (CapMessage n)) :=
  ms.mapM fun (p,x) => capResult (n := n) p x

def queryPorts (n : Nat) (query : Level → Nat → Shape) : Nat → List (Level × Nat) → Shape
  | 0, _ => .axis 0
  | k+1, [] => (buffer n).sum (queryPorts n query k [])
  | k+1, (lv,q) :: ls =>
    ((buffer n).sum (query lv q)).sum (queryPorts n query k ls)

abbrev levelPorts (n : Nat) :=
  queryPorts n fun lv q => Addresses lv.cap (lv.d-lv.cap) q

def tableLayout (rs : List (Level × List Nat)) := rs.map fun (lv,xs) => (lv,xs.length)

def levelBits : (ms : List (CapMessage n)) → (rs : List (Level × List Nat)) →
    (levelPorts n (ms.map Prod.fst).length (tableLayout rs)).Pos → Bool
  | [], _ => fun _ => false
  | (_,x) :: ms, [] => Sum.elim x (levelBits ms [])
  | (_,x) :: ms, (lv,xs) :: rs =>
    Sum.elim (Sum.elim x (addressBits lv.cap (lv.d-lv.cap) xs)) (levelBits ms rs)

def checkExtra {T : Shape} (p : CapReader n) (r : Code (T.sum (buffer n)) Limb) :
    Code (((buffer n).sum T).sum (buffer n)) Limb :=
  guardBits (.ret (.left _ (.left _ (.id _))) ≫ p ≫ .ret (.left _ (.id _)))
    (.ret (.append (.left _ (.right _ (.id _))) (.right _ (.id _))) ≫ r)

theorem checkExtra_eq {T : Shape} (p : CapReader n) (r : Code (T.sum (buffer n)) Limb)
    (x : (buffer n).Pos → Bool) (t : T.Pos → Bool) (m : (buffer n).Pos → Bool) :
    (Word64.run (checkExtra (n := n) p r) (Word64.bit ∘ Sum.elim (Sum.elim x t) m) 0 != 0) =
      ((capResult (n := n) p x).isSome &&
        (Word64.run r (Word64.bit ∘ Sum.elim t m) 0 != 0)) := by
  rw [checkExtra, guardBits_eq]
  unfold Word64.run
  rw [Program.run_seq, Program.run_seq, Program.run_seq]
  simp only [Sum.comp_elim]
  simp -index only [Program.run_ret, Program.inputs_pair, Program.inputs_left,
    Program.inputs_right, Program.inputs_id, Function.comp_def, Sum.elim_inl, Sum.elim_inr, capResult]
  rw [Program.run_ret, Program.inputs_left, Program.inputs_id]
  split <;> rename_i h <;> simp [h]

def levelsProgram (n : Nat) (width : Nat → Level → Nat) (j : Nat) :
    (ps : List (CapReader n)) → (ls : List (Level × Nat)) →
    Code ((levelPorts n ps.length ls).sum (buffer n)) Limb
  | [], _ => literal _ 1
  | p :: ps, [] =>
    checkExtra (n := n) p (levelsProgram n width (j+1) ps [])
  | p :: ps, (lv,q) :: ls =>
    checkAndContinue (n := n) (withCap (n := n) p (levelProgram n j lv (width j lv) q))
      (levelsProgram n width (j+1) ps ls)

def attachCaps : List (Block n) → List (Level × List Nat) → List (LevelData n)
  | cap :: cs, (lv,xs) :: rs => (lv,cap,xs) :: attachCaps cs rs
  | _, _ => []

theorem attachCaps_zip (cs : List (Block n)) (sch : List Level) (pos : List (List Nat)) :
    attachCaps (n := n) cs (sch.zip pos) = sch.zip (cs.zip pos) := by
  induction cs generalizing sch pos with
  | nil => cases sch <;> simp [attachCaps]
  | cons c cs ih => cases sch <;> cases pos <;> simp [attachCaps, ih]

theorem levelsProgram_eq (width : Nat → Level → Nat) (j : Nat) (ms : List (CapMessage n))
    (rs : List (Level × List Nat)) (m : Message) (fit : m.length ≤ n) :
    (Word64.run (levelsProgram n width j (ms.map Prod.fst) (tableLayout rs))
      (Word64.bit ∘ Sum.elim (levelBits ms rs) (delivered n m)) 0 != 0) =
      (parseCaps ms).any fun cs =>
        ((attachCaps (n := n) cs rs).zipIdx j).all fun (l,k) =>
          checkLevel (n := n) width k (Frame.ones m) l (delivered n m) := by
  induction ms generalizing j rs with
  | nil =>
    change (Word64.run (literal ((Shape.axis 0).sum (buffer n)) 1)
      (Word64.bit ∘ Sum.elim (levelBits (n := n) [] rs) (delivered n m)) 0 != 0) = _
    simp [literal, Word64.run, Program.run_let, Program.run_prim, Program.run_ret,
      Program.feed, Word64.eval, parseCaps, attachCaps]
  | cons msg ms ih =>
    obtain ⟨p,x⟩ := msg
    have parse : parseCaps ((p,x) :: ms) = do
        let c ← capResult (n := n) p x
        return c :: (← parseCaps ms) := by
      simp only [parseCaps, List.mapM_cons]
    rw [parse]
    cases rs with
    | nil =>
      change (Word64.run (checkExtra (n := n) p (levelsProgram n width (j+1) (ms.map Prod.fst) (tableLayout [])))
        (Word64.bit ∘ Sum.elim (Sum.elim x (levelBits ms [])) (delivered n m)) 0 != 0) = _
      rw [checkExtra_eq]
      have tail := ih (j+1) []
      rw [tail]
      cases capResult (n := n) p x <;> cases parseCaps ms <;> simp [attachCaps]
    | cons req rs =>
      obtain ⟨lv,xs⟩ := req
      change (Word64.run (checkAndContinue (n := n)
        (withCap (n := n) p (levelProgram n j lv (width j lv) xs.length))
        (levelsProgram n width (j+1) (ms.map Prod.fst) (tableLayout rs)))
        (Word64.bit ∘ Sum.elim (Sum.elim (Sum.elim x (addressBits lv.cap (lv.d-lv.cap) xs))
          (levelBits ms rs)) (delivered n m)) 0 != 0) = _
      rw [checkAndContinue_eq, withCap_eq, ih]
      cases capResult (n := n) p x <;> cases parseCaps ms <;>
        simp [attachCaps, List.zipIdx_cons]
      rw [levelProgram_eq width j lv xs _ m fit]

end Constructions.FlockTyped.Deployed
