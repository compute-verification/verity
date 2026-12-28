import evidence.Constructions.Flock.Verifier.MerklePath

/-! The Merkle opening of n queries as a Core loop over the queries. Each
    body climbs one path and refuses with its own number, so the refusal
    names the first query that fails. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

variable (v : Variant) (ms : MerkleScheme)

inductive MerkleWire where
  | cap | positions | rows | siblings | salts | unit
  deriving DecidableEq

inductive QueryWire where
  | cap | positions | rows | siblings | salts | position | row | salt | digest | entry | unit
  deriving DecidableEq

def unopened (j : Nat) : String := s!"merkle: query {j} does not open to the cap"

def pathReads : LevelWire → Climb ⊕ QueryWire
  | .digest => .inl .digest
  | .index => .inl .index
  | _ => .inr .siblings

/-- The climb starts at the leaf and the query's position. -/
def pathCarry : Climb → QueryWire
  | .digest => .digest
  | .index => .position

def pathLeaves : QueryWire → Option Climb
  | .digest => some .digest
  | _ => none

/-- Query j: its row's leaf climbs w levels to its entry of the cap. -/
def queryFlow (w lanes j : Nat) : Flow (Kind.type v) QueryWire Empty :=
  Flow.bind .position (.unary "position" .indices .index fun (ps : Array Nat) => pure ps[j]!) #v[.positions] <|
  Flow.bind .row (.unary "row" .rows .elements fun (rows : Array (Array F128)) => pure rows[j]!) #v[.rows] <|
  Flow.bind .salt (.unary "salt" .files .bytes fun (salts : Array ByteArray) => pure (salts.getD j .empty)) #v[.salts] <|
  Flow.bind .unit (.binary "widths" .elements .bytes .unit fun (row : Array F128) (salt : ByteArray) =>
    if row.size = lanes ∧ salt.size = ms.saltBytes then pure () else throw (unopened j)) #v[.row,.salt] <|
  Flow.bind .digest (.binary "leaf" .elements .bytes .bytes fun (row : Array F128) (salt : ByteArray) =>
    pure (ms.leaf row salt)) #v[.row,.salt] <|
  Flow.rounds (n := w) (fun i => levelFlow v ms (j*w+i.val)) pathReads pathCarry pathLeaves <|
  Flow.bind .entry (.binary "cap entry" .files .index .bytes fun (cap : Array ByteArray) (pos : Nat) =>
    pure (cap.getD (pos >>> w) .empty)) #v[.cap,.position] <|
  Flow.bind .unit (.binary "root" .bytes .bytes .unit fun (root entry : ByteArray) =>
    if root = entry then pure () else throw (unopened j)) #v[.digest,.entry] <|
  .ret Empty.elim

def queryReads : QueryWire → Empty ⊕ MerkleWire
  | .cap => .inr .cap
  | .positions => .inr .positions
  | .rows => .inr .rows
  | .siblings => .inr .siblings
  | .salts => .inr .salts
  | _ => .inr .unit

/-- The openings of n queries to a cap at depth c in a tree of depth d. -/
def merkleFlow (c d lanes n : Nat) : Flow (Kind.type v) MerkleWire Empty :=
  Flow.bind .unit (.quaternary "shape" .files .rows .files .files .unit
    fun (cap : Array ByteArray) (rows : Array (Array F128)) (siblings salts : Array ByteArray) =>
      if cap.size != 2 ^ c || rows.size != n || siblings.size != n * (d - c) || salts.size != saltCount ms n then
        throw "merkle: shape"
      else pure ()) #v[.cap,.rows,.siblings,.salts] <|
  Flow.bind .unit (.binary "digest width" .files .files .unit fun (cap siblings : Array ByteArray) =>
    if cap.any (·.size != ms.digestLen) || siblings.any (·.size != ms.digestLen) then throw "merkle: digest width"
    else pure ()) #v[.cap,.siblings] <|
  Flow.rounds (S := Empty) (n := n) (fun j => queryFlow v ms (d - c) lanes j.val) queryReads Empty.elim (fun _ => none) <|
  .ret Empty.elim

theorem siblings_of (siblings : Array ByteArray) (w j n : Nat) (size : siblings.size = n*w) (h : j < n) :
    sibsOf siblings w j = (List.range' 0 w).map fun i => siblings[j*w+i]! := by
  have fits : j*w+w ≤ siblings.size := by
    rw [size,← Nat.succ_mul]
    exact Nat.mul_le_mul_right w h
  apply List.ext_getElem
  · simp [sibsOf]; omega
  · intro i h₁ h₂
    have hi : i < w := by simpa using h₂
    simp only [sibsOf,Array.getElem_toList,Array.getElem_extract,List.getElem_map,List.getElem_range',Nat.zero_add,
      Nat.one_mul]
    rw [getElem!_pos siblings (j*w+i) (by omega)]

theorem query_eval (cap : Array ByteArray) (c d lanes j n : Nat) (positions : Array Nat) (rows : Array (Array F128))
    (siblings salts : Array ByteArray) (size : siblings.size = n*(d-c)) (below : j < n) (x : QueryWire → Val (Kind.type v))
    (hc : x .cap = ⟨.files,cap⟩) (hp : x .positions = ⟨.indices,positions⟩) (hr : x .rows = ⟨.rows,rows⟩)
    (hs : x .siblings = ⟨.files,siblings⟩) (ht : x .salts = ⟨.files,salts⟩) :
    Flow.eval (truth v) (queryFlow v ms (d-c) lanes j) x =
      if opens ms cap c d lanes positions[j]! rows[j]! (salts.getD j .empty) (sibsOf siblings (d-c) j)
        then .ok Empty.elim else .error (unopened j) := by
  have list := siblings_of siblings (d-c) j n size below
  have length : (sibsOf siblings (d-c) j).length = d - c := by rw [list]; simp
  evaluate [queryFlow,hc,hp,hr,ht]
  by_cases a : rows[j]!.size = lanes ∧ (salts.getD j .empty).size = ms.saltBytes
  · simp only [a,and_self,↓reduceIte,pure_bind]
    rw [Flow.eval_rounds (truth v) (climbing v) (fun i s => .ok (climbStep ms siblings[j*(d-c)+i]! s)) _ _ _ _ _ _
      (ms.leaf rows[j]! (salts.getD j .empty),positions[j]!) (by funext w; cases w <;> rfl)
      (fun i s => by exact level_eval v ms _ s siblings _ rfl rfl hs)]
    obtain ⟨last,run⟩ := climb_steps ms (fun i => siblings[j*(d-c)+i]!) (d-c) 0
      (ms.leaf rows[j]! (salts.getD j .empty),positions[j]!)
    rw [steps,run,← list]
    evaluate [ok_bind,pathLeaves,climbing,hc]
    by_cases b : climb ms (ms.leaf rows[j]! (salts.getD j .empty)) positions[j]! (sibsOf siblings (d-c) j) =
      cap.getD (positions[j]! >>> (d-c)) .empty
    · simp only [opens,a,b,length,decide_true,Bool.and_self,↓reduceIte,pure_bind]
      exact congrArg Except.ok (funext fun i => i.elim)
    · simp only [opens,a,b,length,decide_true,decide_false,Bool.and_false,Bool.false_eq_true,↓reduceIte]
      rfl
  · have : opens ms cap c d lanes positions[j]! rows[j]! (salts.getD j .empty) (sibsOf siblings (d-c) j) = false := by
      by_cases a₁ : rows[j]!.size = lanes
      · simp only [opens,decide_eq_false fun h => a ⟨a₁,h⟩,Bool.and_false,Bool.false_and]
      · simp only [opens,decide_eq_false a₁,Bool.false_and]
    simp only [this,a,Bool.false_eq_true,↓reduceIte]
    rfl

/-- Refusing at the first failure is finding it. -/
theorem first_failure (l : List Nat) (p : Nat → Bool) (why : Nat → String) :
    l.foldlM (fun _ j => if p j then (.ok () : V Unit) else .error (why j)) () =
      match l.find? (fun j => !p j) with
      | some j => throw (why j)
      | none => pure () := by
  induction l with
  | nil => rfl
  | cons j l ih => cases h : p j <;> simp [h,ih] <;> rfl

/-- The graph is the deployed check, on every input with n positions. -/
theorem merkle_eval (cap : Array ByteArray) (c d lanes n : Nat) (positions : Array Nat) (rows : Array (Array F128))
    (siblings salts : Array ByteArray) (size : positions.size = n) (x : MerkleWire → Val (Kind.type v))
    (hc : x .cap = ⟨.files,cap⟩) (hp : x .positions = ⟨.indices,positions⟩) (hr : x .rows = ⟨.rows,rows⟩)
    (hs : x .siblings = ⟨.files,siblings⟩) (ht : x .salts = ⟨.files,salts⟩) :
    Flow.eval (truth v) (merkleFlow v ms c d lanes n) x =
      (fun _ => Empty.elim) <$> merkleCheck ms cap c d positions rows siblings salts lanes := by
  subst size
  evaluate [merkleFlow,merkleCheck,hc,hr,hs,ht]
  split
  · rfl
  · rename_i shape
    split
    · rfl
    · have sizes : siblings.size = positions.size*(d-c) := by
        simp only [Bool.or_eq_true,bne_iff_ne,ne_eq,not_or,Decidable.not_not] at shape
        exact shape.1.2
      simp only [pure_bind]
      rw [Flow.eval_rounds (σ := Unit) (truth v) (fun _ => Empty.elim)
        (fun j _ => if opens ms cap c d lanes positions[j]! rows[j]! (salts.getD j .empty) (sibsOf siblings (d-c) j)
          then .ok () else .error (unopened j)) _ _ _ _ _ _ () (by funext i; exact i.elim)
        (fun j _ => by
          rw [query_eval v ms cap c d lanes j.val positions.size positions rows siblings salts sizes j.isLt _ hc hp hr hs ht]
          split <;> rfl)]
      rw [steps,first_failure,← List.range_eq_range']
      cases List.find? _ (List.range positions.size) with
      | none => evaluate []; exact congrArg Except.ok (funext fun i => i.elim)
      | some j => rfl

end Verity.Flock.Argument.Verifier
