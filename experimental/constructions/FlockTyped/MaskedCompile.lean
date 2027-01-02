module

public import constructions.FlockTyped.Polynomial
public import constructions.FlockTyped.Compile
public import constructions.FlockTyped.OpeningHiddenProver
public import constructions.FlockTyped.Inner

/-! Masked Flock changes the initial codeword and the lane rounds.
After blinding, it uses the same tables, queries and Merkle compiler as Flock. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity

variable {E D : Type} [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
  (saltBits : Nat) (low : E → Nat)

/-- The lane challenges of the first fold have already been used to blind the word. -/
def remaining (k : HiddenCoins E) : OpeningCoins E :=
  { k.opening with folds := k.opening.folds.modifyHead fun fc => { fc with rounds := [] } }

/-- Blinding consumes the first lanes, but preserves all ordered reads. -/
theorem requests_remaining (sch : List Level) (c : HiddenCoins E) :
    requests low sch (remaining c) = requests low sch c.opening := by
  simp only [requests,rounds,remaining]
  cases List.range (sch.length - 1) <;> cases c.opening.folds <;> rfl

def compileHidden (sch : List Level) (tape : List Bool) (tree : Committed D)
    (c : OpeningCoins E) (r : HiddenResponse Row E E) : Openings D × HiddenResponse D E E :=
  let suffix := compileOpening node leaf saltBits low sch tape tree c
    ⟨r.value,r.after,r.folds,r.last,r.word⟩
  (suffix.1,⟨suffix.2.value,r.first,r.lanes,r.handOver,suffix.2.first,suffix.2.folds,suffix.2.last,suffix.2.word⟩)

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  (packing : Packing E) (ω : Nat → E) (padding : E)

def hiddenTable (S : Constraints) (z : Table S) (bl : Blinds E) : Codeword :=
  let lv := (hiddenSchedule S.m).getD 0 noLevel
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack (S := S) ⟨z,[]⟩)
  (List.range (2 ^ lv.d)).map (hiddenRow ω padding packing.bit lv bl table.fn)

omit [Extension E] in
theorem publish_hiddenTable (S : Constraints) (w : Witness S) (bl : Blinds E) :
    publish node leaf saltBits (hiddenSchedule S.m) w.tape 0 (hiddenTable packing ω padding S w.table bl) =
      (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S w bl).1 := by
  rfl

/-- Pure table answers. Blinds are inputs but leaf salts and hashes are absent. -/
def openHidden (S : Constraints) (z : Table S) (bl : Blinds E) (rep : Nat)
    (b : Batched E E S) (k : HiddenCoins E) : HiddenResponse Row E E :=
  let sch := hiddenSchedule S.m
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack (S := S) ⟨z,[]⟩)
  let (start,value) := firstFront S table.fn b k.opening
  let (f,ms,h) := hiddenRounds (sch.getD 0 noLevel) bl rep start k.opening.lanes0 k.pair
  let r := openFrom ω low (encode packing ω) sch f value (remaining k)
  ⟨r.value,start.message,ms,h,r.first,r.folds,r.last,r.word⟩

theorem compile_openHidden (S : Constraints) (w : Witness S) (tree : Committed D) (bl : Blinds E)
    (rep : Nat) (b : Batched E E S) (k : HiddenCoins E) :
    compileHidden node leaf saltBits low (hiddenSchedule S.m) w.tape tree k.opening
        (openHidden low packing ω S w.table bl rep b k) =
      hiddenOpening ω node leaf low saltBits packing.pack packing.bit S w tree bl rep b k := by
  let sch := hiddenSchedule S.m
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack w)
  let start := (firstFront S table.fn b k.opening).1
  let f := (hiddenRounds (sch.getD 0 noLevel) bl rep start k.opening.lanes0 k.pair).1
  have h := fuse node leaf saltBits low packing ω sch w.tape f tree (remaining k)
  have same : packed packing.pack (S := S) ⟨w.table,[]⟩ = packed packing.pack w := rfl
  dsimp only [f,start,table,sch] at h
  unfold compileHidden compileOpening
  rw [compileOpeningM_congr _ _ _ _ _ (requests_remaining low _ k).symm]
  simp only [← compileOpening.eq_def,compileOpening_eq,openHidden,openFrom_eq,hiddenOpening,same,lastLevel,ask]
  unfold remaining at h ⊢
  rw [← h]

section columns
open Common
variable {k : Nat} (point : Nat → E)

def column (p : Pads E k) (i : Nat) : E × E :=
  (codeAt (withPadding p.h p.hPad) (point i),codeAt (withPadding p.μ p.μPad) (point i))

/-- Fix the pad columns before receiving the column challenges. The same
tree supplies the root and all paths, including repeated requests. -/
def compilePads (p : Pads E k) : List D × (List Nat → List (Merkle.Answer (E × E) (List Bool) D)) :=
  letI : Inhabited E := ⟨0⟩
  let is := List.range (2 ^ innerDepth k)
  let rows := Polynomial.table (withPadding p.h p.hPad) (withPadding p.μ p.μPad) (is.map point)
  Merkle.compile node (fun x s => leaf [packing.bit x.1,packing.bit x.2] s)
    (innerDepth k) rows (is.map p.salts)

omit [Inv E] [Extension E] [OfNat E 1] in
/-- Computing the columns as a single circuit preserves the root and
the whole query function, even on repeated or out-of-range requests. -/
theorem compilePads_program (p : Pads E k) :
    letI : Inhabited E := ⟨0⟩
    let is := List.range (2 ^ innerDepth k)
    compilePads node leaf packing point p =
      Merkle.compile node (fun x s => leaf [packing.bit x.1,packing.bit x.2] s)
        (innerDepth k) (is.map (column point p)) (is.map p.salts) := by
  simp only [compilePads, Polynomial.table_eq, List.map_map]
  rfl

omit [Inv E] [Extension E] [OfNat E 1] in
theorem compilePads_eq (p : Pads E k) (cs : List E) :
    let tree := compilePads node leaf packing point p
    let is := columnsAt (k := k) low cs
    (tree.1.getD 0 default,tree.2 is) =
      (padsRoot node leaf packing.bit point p,is.map fun j =>
        (column point p j,p.salts j,siblings (padsLayers node leaf packing.bit point p) (innerDepth k) j)) := by
  letI : Inhabited E := ⟨0⟩
  have valid : ∀ i ∈ columnsAt (k := k) low cs, i < 2 ^ innerDepth k := by
    intro i hi
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp hi
    exact Nat.mod_lt _ (Nat.pow_pos (by decide))
  have h := Merkle.compile_range node (fun (x : E × E) s => leaf [packing.bit x.1,packing.bit x.2] s)
    (innerDepth k) _ (column point p) p.salts _ valid
  simp only [compilePads_program]
  exact congrArg (fun t => (t.1.getD 0 default,t.2)) h

end columns
end Constructions.FlockTyped.IOP
