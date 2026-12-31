module

public import verity.circuits.Shape
public import Std.Data.HashMap

/-! Definitions are numbered in dependency order. Sharing reuses a definition,
    leaving each use in the parent with its own wiring and position. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit.Program.Internal

/-- Internal encoding. Only a return needs explicit interface shapes. -/
inductive Row where
  | prim (arity code : Nat)
  | ret (input output : Shape) (refs : List Slice)
  | let (body : Nat) (args : List Slice) (rest : Nat)
  | branch (test yes no : Nat)
  | scan (count step : Nat)
  | annotate (tag body : Nat)
  deriving DecidableEq, Hashable

def Row.rename (f : Nat → Nat) : Row → Row
  | .let a w b => .let (f a) w (f b)
  | .branch j a b => .branch j (f a) (f b)
  | .scan n i => .scan n (f i)
  | .annotate t i => .annotate t (f i)
  | x => x

namespace Table
abbrev Table := Array Row
private abbrev Index := Std.HashMap Row Nat

private structure State where
  rows : Table
  index : Index
  refs : Array Nat

private def State.ref (s : State) (i : Nat) := s.refs[i]?.getD 0

-- Check the actual row at the candidate address. The proof is independent
-- of hashes, the choice of index and the correctness of a cache hit.
private def find (t : Table) (index : Index) (r : Row) : Option Nat := do
  let i ← index[r]?
  if t[i]? = some r then some i else none

private def insert (s : State) (item : Row) : State :=
  let r := item.rename s.ref
  match find s.rows s.index r with
  | some i => {s with refs := s.refs.push i}
  | none => ⟨s.rows.push r,s.index.insert r s.rows.size,s.refs.push s.rows.size⟩

private def merge (l r : Table) : State :=
  let index := l.zipIdx.foldl (fun m e => m.insert e.1 e.2) (∅ : Index)
  r.foldl insert ⟨l,index,#[]⟩

def join (l r : Table) (f : Nat → Nat → Row) : Table :=
  let s := merge l r
  s.rows.push (f (l.size-1) (s.ref (r.size-1)))

variable {V : Type 1} (eval : (Nat → Option V) → Row → Option V)

def load (t : Table) : Option (Array V) :=
  t.foldlM (fun vs row => do return vs.push (← eval (vs[·]?) row)) #[]

def root (t : Table) : Option V := (load eval t).bind (·[t.size-1]?)

private theorem induction {motive : Table → Prop} (t : Table)
    (empty : motive #[]) (push : ∀ a r, motive a → motive (a.push r)) : motive t := by
  suffices ∀ l : List Row, motive l.reverse.toArray by simpa using this t.toList.reverse
  intro l
  induction l with
  | nil => exact empty
  | cons a l ih =>
    rw [List.reverse_cons,show (l.reverse ++ [a]).toArray = l.reverse.toArray.push a by
      apply Array.toList_inj.mp; simp]
    exact push _ _ ih

theorem load_push (t : Table) (r : Row) :
    load eval (t.push r) = do
      let vs ← load eval t
      return vs.push (← eval (vs[·]?) r) := by
  simp only [load,Array.foldlM_push]

private theorem split_load {t : Table} {r : Row} {ws : Array V}
    (h : load eval (t.push r) = some ws) :
    ∃ vs v, load eval t = some vs ∧ eval (vs[·]?) r = some v ∧ ws = vs.push v := by
  rw [load_push] at h
  obtain ⟨vs,hv,g⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨v,p,e⟩ := Option.bind_eq_some_iff.mp g
  exact ⟨vs,v,hv,p,(Option.some.inj e).symm⟩

theorem size {t : Table} {vs : Array V} (h : load eval t = some vs) : vs.size = t.size := by
  induction t using induction generalizing vs with
  | empty => simp [load] at h; simp [← h]
  | push t r ih =>
    obtain ⟨a,_,ha,_,rfl⟩ := split_load eval h
    simp [ih ha]

theorem push {t : Table} {vs : Array V} (h : load eval t = some vs) {r : Row} {v : V}
    (p : eval (vs[·]?) r = some v) : root eval (t.push r) = some v := by
  simp [root,load_push,h,p,← size eval h]

theorem extend {t : Table} {a b : V} (h : root eval t = some a) {r : Row}
    (p : ∀ e : Nat → Option V, e (t.size-1) = some a → eval e r = some b) :
    root eval (t.push r) = some b := by
  obtain ⟨vs,hv,ha⟩ := Option.bind_eq_some_iff.mp h
  exact push eval hv (p _ ha)

/-- A row-wise correspondence lifts to the root. The two traversals
    consult exactly the same earlier definitions. -/
theorem root_related {W : Type 1} (other : (Nat → Option W) → Row → Option W)
    (R : V → W → Prop)
    (step : ∀ e f, (∀ i x, e i = some x → ∃ y, f i = some y ∧ R x y) →
      ∀ r x, eval e r = some x → ∃ y, other f r = some y ∧ R x y)
    {t : Table} {x : V} (h : root eval t = some x) :
    ∃ y, root other t = some y ∧ R x y := by
  have all (rs : Table) (a : Array V) (ha : load eval rs = some a) :
      ∃ b, load other rs = some b ∧
        ∀ (i : Nat) x, a[i]? = some x → ∃ y, b[i]? = some y ∧ R x y := by
    induction rs using induction generalizing a with
    | empty =>
      have e : #[] = a := Option.some.inj ha
      subst a
      exact ⟨#[],rfl,by intro i v hv; simp at hv⟩
    | push rs r ih =>
      obtain ⟨a,v,ha0,hv,rfl⟩ := split_load eval ha
      obtain ⟨b,hb,rel⟩ := ih a ha0
      obtain ⟨w,hw,rw'⟩ := step _ _ rel r v hv
      refine ⟨b.push w,by simp [load_push,hb,hw],?_⟩
      intro i u hu
      simp only [Array.getElem?_push, size eval ha0, size other hb] at hu ⊢
      split at hu <;> rename_i e <;> simp only [e,↓reduceIte]
      · cases hu; exact ⟨w,rfl,rw'⟩
      · exact rel i u hu
  obtain ⟨a,ha,hx⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨b,hb,rel⟩ := all t a ha
  obtain ⟨y,hy,r⟩ := rel _ _ hx
  exact ⟨y,Option.bind_eq_some_iff.mpr ⟨b,hb,hy⟩,r⟩

private def Keeps (f : Nat → Nat) (a b : Array V) :=
  ∀ i v, a[i]? = some v → b[f i]? = some v

private theorem keeps_push (a : Array V) (v : V) : Keeps id a (a.push v) := by
  intro i x h
  obtain ⟨lt,rfl⟩ := Array.getElem?_eq_some_iff.mp h
  exact Array.getElem?_push_lt lt

def Stable : Prop := ∀ {a b : Array V} {f} {r : Row} {v}, Keeps f a b →
    eval (a[·]?) r = some v → eval (b[·]?) (r.rename f) = some v

variable (stable : Stable eval)
include stable

private theorem at_row {t : Table} {vs : Array V} (h : load eval t = some vs)
    {i : Nat} {r : Row} (hr : t[i]? = some r) : vs[i]? = eval (vs[·]?) r := by
  induction t using induction generalizing vs with
  | empty => simp at hr
  | push t s ih =>
    obtain ⟨a,w,ha,hw,rfl⟩ := split_load eval h
    rw [Array.getElem?_push] at hr ⊢
    have step : ∀ {r v}, eval (a[·]?) r = some v → eval ((a.push w)[·]?) r = some v := by
      intro row v hv
      have h' := stable (keeps_push a w) hv
      have e : row.rename id = row := by cases row <;> rfl
      rwa [e] at h'
    rw [size eval ha]
    split at hr <;> rename_i eq <;> simp only [eq,↓reduceIte]
    · cases hr
      exact (step hw).symm
    · have e := ih ha hr
      have hi := (Array.getElem?_eq_some_iff.mp hr).choose
      have hi' : i < a.size := by rwa [size eval ha]
      rw [Array.getElem?_eq_getElem hi'] at e ⊢
      exact (step e.symm).symm

private theorem merge_ok {l r : Table} {a b : Array V}
    (hl : load eval l = some a) (hr : load eval r = some b) :
    let s := merge l r
    ∃ c, load eval s.rows = some c ∧ Keeps id a c ∧ Keeps s.ref b c ∧ s.refs.size = b.size := by
  induction r using induction generalizing b with
  | empty =>
    have hb : #[] = b := Option.some.inj hr
    subst b
    exact ⟨a,hl,fun _ _ h => h,by intro i v h; simp at h,rfl⟩
  | push t row ih =>
    obtain ⟨b,w,hb,hw,rfl⟩ := split_load eval hr
    let s := merge l t
    obtain ⟨c,hc,ka,kb,sz⟩ := ih hb
    have renamed : eval (c[·]?) (row.rename s.ref) = some w := stable kb hw
    have add (d : Array V) (i : Nat) (keep : Keeps id c d) (hi : d[i]? = some w) :
        Keeps (fun j => (s.refs.push i)[j]?.getD 0) (b.push w) d := by
      intro j v h
      rw [Array.getElem?_push] at h
      dsimp only
      rw [Array.getElem?_push,show s.refs.size = b.size from sz]
      split at h <;> rename_i e <;> simp only [e,↓reduceIte]
      · cases h; exact hi
      · exact keep _ _ (kb _ _ h)
    rw [show merge l (t.push row) = insert s row by simp [s,merge]]
    dsimp only [insert]
    split
    · rename_i i hf
      have hit : s.rows[i]? = some (row.rename s.ref) := by
        unfold find at hf
        obtain ⟨j,_,h⟩ := Option.bind_eq_some_iff.mp hf
        split at h <;> cases h
        assumption
      exact ⟨c,hc,ka,add c i (fun _ _ h => h) ((at_row eval stable hc hit).trans renamed),
        by simp [s,sz]⟩
    · have hsize : c.size = s.rows.size := size eval hc
      refine ⟨c.push w,?_,fun i v h => keeps_push _ _ _ _ (ka i v h),add _ _ (keeps_push c w) ?_,
        by simp [s,sz]⟩
      · rw [load_push,hc]; change (eval (c[·]?) (row.rename s.ref)).bind _ = _
        rw [renamed]; rfl
      · rw [← hsize,Array.getElem?_push_size]

theorem join_root {l r : Table} {a b v : V} (hl : root eval l = some a)
    (hr : root eval r = some b) {f : Nat → Nat → Row}
    (p : ∀ (e : Nat → Option V) i j, e i = some a → e j = some b → eval e (f i j) = some v) :
    root eval (join l r f) = some v := by
  obtain ⟨xs,hx,ha⟩ := Option.bind_eq_some_iff.mp hl
  obtain ⟨ys,hy,hb⟩ := Option.bind_eq_some_iff.mp hr
  obtain ⟨c,hc,ka,kb,_⟩ := merge_ok eval stable hx hy
  exact push eval hc (p _ _ _ (ka _ _ ha) (kb _ _ hb))

end Table
end Verity.Circuit.Program.Internal
