import security.Proofs.InputComplexity.Cut

/-! One bit of output. Both orders have 2n+1 one-bit ports, then one
    empty port. They differ only in the order of the external bits. -/
set_option autoImplicit false
namespace Verity.Example.Lookup
open Program InputComplexity

/-- Return the last selected bit, or the supplied default. -/
def select (b : Bool) (item : Bool × Bool) := if item.2 then item.1 else b

abbrev Draw := Word × Word × Bool

def answer (w : Draw) := (w.1.zip w.2.1).foldl select w.2.2
def task (w : Draw) (out : Word) := out = [answer w]

private def vectors : Nat → List Word
  | 0 => [[]]
  | n+1 => (vectors n).map (false :: ·) ++ (vectors n).map (true :: ·)

private theorem count (n : Nat) : (vectors n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [vectors,ih,Nat.pow_succ,Nat.mul_two]

private theorem distinct (n : Nat) : (vectors n).Nodup := by
  induction n with
  | zero => simp [vectors]
  | succ n ih =>
    rw [vectors,List.nodup_append]
    simp [List.Nodup,List.pairwise_map] at ih ⊢
    exact ih

private theorem mem (xs : Word) (n : Nat) : xs ∈ vectors n ↔ xs.length = n := by
  induction n generalizing xs with
  | zero => simp [vectors]
  | succ n ih =>
    cases xs with
    | nil => simp [vectors]
    | cons b xs => cases b <;> simp [vectors,ih]

private def oneHot : Nat → List Word
  | 0 => []
  | n+1 => (true :: List.replicate n false) :: (oneHot n).map (false :: ·)

private theorem shape (n : Nat) :
    (oneHot n).length = n ∧ ∀ mask ∈ oneHot n, mask.length = n := by
  induction n with
  | zero => simp [oneHot]
  | succ n ih => simpa [oneHot,ih.1] using ih.2

/-- Ask for each position once, and for each default on the zero mask. -/
def queries (n : Nat) : List (Word × Bool) :=
  (List.replicate n false,false) :: (List.replicate n false,true) ::
    (oneHot n).map fun mask => (mask,false)

def draws (n : Nat) : List Draw :=
  (vectors n).flatMap fun xs => (queries n).map (Prod.mk xs)

theorem population (n : Nat) : (draws n).length = 2^n*(n+2) := by
  simp [draws,List.length_flatMap,List.map_const',List.sum_replicate_nat,
    count,queries,(shape n).1]

private theorem shape_of_draw {n : Nat} {xs mask : Word} {d : Bool}
    (h : (xs,mask,d) ∈ draws n) : xs.length = n ∧ mask.length = n := by
  simp only [draws,List.mem_flatMap,List.mem_map,Prod.mk.injEq] at h
  obtain ⟨_,hx,q,hq,rfl,rfl⟩ := h
  refine ⟨(mem _ _).mp hx,?_⟩
  rcases List.mem_cons.mp hq with e | hq
  · simp_all
  rcases List.mem_cons.mp hq with e | hq
  · simp_all
  obtain ⟨v,hv,e⟩ := List.mem_map.mp hq
  exact (congrArg List.length (Prod.mk.inj e).1.symm).trans ((shape n).2 _ hv)

private def ports (xs : Word) := xs.map fun b => [b]

/-- Supply the data first, then the mask, then the default. -/
def late (w : Draw) := ports w.1 ++ (ports w.2.1 ++ [[w.2.2],[]])

private theorem none_selected (xs : Word) (d : Bool) :
    answer (xs,List.replicate xs.length false,d) = d := by
  induction xs with
  | nil => rfl
  | cons b xs ih => simpa [answer,select,List.replicate_succ] using ih

private theorem distinguish (xs ys : Word) (len : xs.length = ys.length)
    (same : ∀ mask ∈ oneHot xs.length,
      answer (xs,mask,false) = answer (ys,mask,false)) : xs = ys := by
  induction xs generalizing ys with
  | nil => exact (List.eq_nil_of_length_eq_zero len.symm).symm
  | cons a xs ih =>
    cases ys with
    | nil => contradiction
    | cons b ys =>
      have tail := Nat.succ.inj len
      have head := same (true :: List.replicate xs.length false) (by simp [oneHot])
      change answer (xs,List.replicate xs.length false,a) =
        answer (ys,List.replicate xs.length false,b) at head
      rw [none_selected,tail,none_selected] at head
      rw [head,ih ys tail (fun mask hm => same (false :: mask) (by simp [oneHot,hm]))]

/-- Completely correct tables require distinct pending messages. Every
    other table must lose at least one of its n+2 draws. -/
theorem late_success {n t c : Nat} {F : Description}
    (ok : Solves F (draws n) late task t (fun r => r.cost.cLoc ≤ c)) :
    t ≤ 2^n*(n+1) + (2^(crossingBits c+1)-1) := by
  obtain ⟨z,h⟩ := ok
  let win := fun w => ∃ r, Run F z (late w) r ∧ r.cost.cLoc ≤ c ∧ task w r.output
  let good := fun xs => xs ∈ vectors n ∧ ∀ q ∈ queries n, win (xs,q)
  have incomplete := hits_rows (vectors n) (queries n) win
  rw [hits.restrict (vectors n),count,show (queries n).length - 1 = n+1 by simp [queries,(shape n).1]]
    at incomplete
  refine Nat.le_trans (Nat.le_trans h incomplete) (Nat.add_le_add_left ?_ _)
  let Query := {q // q ∈ queries n}
  let front := fun xs => initial (z.take n) (ports xs)
  let back := fun q : Query => initial (z.drop n) (ports q.val.1 ++ [[q.val.2],[]])
  let read := fun xs (q : Query) => answer (xs,q.val)
  apply lookup_bound F _ (distinct n) good front back read
  · intro xs valid
    have size := (mem _ _).mp valid.1
    refine ⟨⟨(List.replicate n false,false),by simp [queries]⟩,
      ⟨(List.replicate n false,true),by simp [queries]⟩,?_⟩
    simp [read,← size,none_selected]
  · intro xs hx ys hy eq
    have a := (mem _ _).mp hx.1
    have d := (mem _ _).mp hy.1
    apply distinguish xs ys (a.trans d.symm)
    intro mask hm
    rw [a] at hm
    exact eq ⟨(mask,false),by simp [queries,hm]⟩
  · intro xs valid q
    have size := (mem _ _).mp valid.1
    obtain ⟨r,⟨length,run⟩,fits,out⟩ := valid.2 q.val q.property
    unfold late at length run
    rw [initial_split z n _ _ (by simp [ports,size] at length; omega) (by simp [ports,size])] at run
    exact ⟨r,run,fits,out⟩

/-- The representation needed for transfer already fails above this
    size, even if we are willing to increase T without limit. -/
theorem late_bound {n c T : Nat} {F : Description}
    (ok : Realizes F c late (fun w => w ∈ draws n) (fun w => [answer w]) T) :
    n ≤ crossingBits c := by
  have all : Solves F (draws n) late task (draws n).length (fun r => r.cost.cLoc ≤ c) := by
    obtain ⟨z,ok⟩ := ok
    refine Solves.all_iff.mpr ⟨z,?_⟩
    intro w h
    obtain ⟨r,run,out,work,_⟩ := ok w h
    exact ⟨r,run,work,out⟩
  have h := late_success all
  rw [population,Nat.mul_succ] at h
  have lt : 2^n < 2^(crossingBits c+1) := by
    have : 0 < 2^(crossingBits c+1) := Nat.pow_pos (by decide)
    omega
  exact Nat.lt_succ_iff.mp ((Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp lt)

/-- Give the default first and then alternate data and selector bits. -/
private def pairs (xs : List (Bool × Bool)) : List Word :=
  xs.flatMap fun p => [[p.1],[p.2]]

def paired (w : Draw) := [w.2.2] :: (pairs (w.1.zip w.2.1) ++ [[]])

private def alternate {α : Type} (xs ys : List α) :=
  (xs.zip ys).flatMap fun p => [p.1,p.2]

private theorem alternate_perm {α : Type} {xs ys : List α} (h : xs.length = ys.length) :
    (alternate xs ys).Perm (xs ++ ys) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [alternate]
  | cons x xs ih =>
    cases ys with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons,Nat.succ.injEq] at h
      exact (((ih h).cons y).trans List.perm_middle.symm).cons x

/-- The routing depends only on n. It works even on distinct labels for the ports. -/
def reorder {α : Type} (n : Nat) (l : List α) : List α :=
  let rest := l.drop n
  let tail := rest.drop n
  tail.take 1 ++ alternate (l.take n) (rest.take n) ++ tail.drop 1

private theorem reorder_eq {α : Type} {n : Nat} {xs ys : List α} (d stop : α)
    (hx : xs.length = n) (hy : ys.length = n) :
    reorder n (xs ++ (ys ++ [d,stop])) = d :: (alternate xs ys ++ [stop]) := by
  have cut {as : List α} (h : as.length = n) (bs : List α) :
      (as ++ bs).take n = as ∧ (as ++ bs).drop n = bs := by
    rw [← h]
    exact ⟨List.take_left,List.drop_left⟩
  simp only [reorder,(cut hx _).1,(cut hx _).2,(cut hy _).1,(cut hy _).2]
  rfl

theorem reorder_perm {α : Type} {n : Nat} {xs ys : List α} (d stop : α)
    (hx : xs.length = n) (hy : ys.length = n) :
    (reorder n (xs ++ (ys ++ [d,stop]))).Perm (xs ++ (ys ++ [d,stop])) := by
  rw [reorder_eq d stop hx hy,← List.append_assoc]
  exact (((alternate_perm (hx.trans hy.symm)).append_right [stop]).cons d).trans
    List.perm_middle.symm

theorem fixed_layout (n : Nat) (w : Draw) (h : w ∈ draws n) :
    paired w = reorder n (late w) := by
  obtain ⟨xs,ys,d⟩ := w
  obtain ⟨hx,hy⟩ := shape_of_draw h
  rw [late,reorder_eq _ _ (n := n) (by simp [ports,hx]) (by simp [ports,hy])]
  simp only [paired,alternate,ports,List.zip_map,List.flatMap_map]
  rfl

private def advice : Nat → List Word
  | 0 => [[false,false]]
  | n+1 => [false] :: [true] :: advice n

private def send (refs : List Nat) := refs.foldr Body.output (.result [])

/-- The advice at a port selects one of four jobs.
    [] starts with the default. [0] passes a datum and the current answer.
    [1] selects between them. [0,0] emits the final answer. Every internal
    message goes just to the next copy. -/
def lookup : Description :=
  let packet := fun i => send [0,1,0,0,i]
  let update : Body := .input (.input (.input (.cond 2 0 1 [0,1,3,4] (.result []))))
  let relay : Body := .input (.input (send [0,1,1,0,2,3]))
  let dispatch : Body := .input (.input (.cond 3 1 0 [0,1] (.result [])))
  let finish := Nat.repeat Body.input 4 (send [1,0,0,5])
  let tag : Body := .input (.cond 2 0 1 [0,1] (.result []))
  let start : Body := .input (packet 2)
  ⟨[(4,packet 3),(4,packet 2),(2,update),(2,relay),(2,dispatch),
    (2,finish),(2,tag),(2,start)],.input (.cond 2 1 0 [0,1] (.result []))⟩

private abbrev emits (x : Word) (ys : List Word) (work : Nat) :=
  (lookup.run x).map (fun h => (h.2.sent,h.2.work)) = some (ys.flatMap frame,work)

private theorem start (d : Bool) : emits (frame [] ++ [d]) [[],[d]] 6 := by
  cases d <;> decide +kernel

private theorem relay (a d : Bool) :
    emits (frame [false] ++ [a] ++ [d]) [[],[a,d]] 9 := by
  cases a <;> cases d <;> decide +kernel

private theorem update (s a d : Bool) :
    emits (frame [true] ++ [s] ++ [a,d]) [[],[select d (a,s)]] 9 := by
  cases s <;> cases a <;> cases d <;> decide +kernel

private theorem finish (d : Bool) :
    emits (frame [false,false] ++ [] ++ [d]) [[d]] 6 := by
  cases d <;> decide +kernel

private theorem sent {x : Word} {ys : List Word} {c : Nat} (ok : emits x ys c) :
    ∃ h, lookup.run x = some h ∧ h.2.sent = ys.flatMap frame ∧ h.2.work = c := by
  obtain ⟨h,ran,eq⟩ := Option.map_eq_some_iff.mp ok
  exact ⟨h,ran,Prod.mk.inj eq⟩

private def stream (ps : List (Bool × Bool)) :=
  initial (advice ps.length) (pairs ps ++ [[]])

private theorem stream_cons (a s : Bool) (ps : List (Bool × Bool)) :
    stream ((a,s) :: ps) =
      (frame [false] ++ [a]) :: (frame [true] ++ [s]) :: stream ps := by
  simp [stream,initial,pairs,advice,deliver]

private theorem loop (ps : List (Bool × Bool)) (d : Bool) :
    ∃ r, Executes lookup (deliver (stream ps) [[d]]) r ∧
      r.output = [ps.foldl select d] ∧ r.cost.fits ⟨9,7,18*ps.length+6,13*ps.length+6⟩ := by
  let group := fun p : Bool × Bool => [frame [false] ++ [p.1],frame [true] ++ [p.2]]
  have layout : stream ps = ps.flatMap group ++ [frame [false,false] ++ []] := by
    induction ps with
    | nil => rfl
    | cons p ps ih => rw [stream_cons,ih]; rfl
  rw [layout]
  apply Executes.foldl lookup select group (fun b => [[b]]) (fun b => [b])
    [frame [false,false] ++ []] ⟨9,7,18,13⟩ 6 6 _ _ ps d
  · intro b
    obtain ⟨h,ran,out,work⟩ := sent (finish b)
    have run := Executes.step (pending := []) (out := [b]) (messages := []) ran out .done
    refine ⟨_,run,rfl,?_⟩
    simp [Result.prepend,Result.empty,Cost.fits,Cost.prepend,work,frame,number]
  · rintro b ⟨a,s⟩ tail r run work input
    change r.cost.cLoc ≤ 9 at work
    change r.cost.kLoc ≤ 7 at input
    obtain ⟨u,runU,outU,workU⟩ := sent (update s a b)
    obtain ⟨v,runV,outV,workV⟩ := sent (relay a b)
    have second := Executes.step (out := []) (messages := [[select b (a,s)]]) runU outU run
    have first := Executes.step (pending := (frame [true] ++ [s]) :: tail)
      (out := []) (messages := [[a,b]]) runV outV (by rw [deliver,deliver_nil]; exact second)
    simp only [group,List.cons_append,List.nil_append,deliver]
    refine ⟨_,first,rfl,?_⟩
    simp only [Cost.fits,Cost.prepend,Result.prepend,workU,workV,
      List.length_cons,List.length_append,List.length_nil,show ∀ v, (frame [v]).length = 4 by
        intro v; simp [frame,number]] at ⊢
    omega

def budget (n : Nat) : Cost := ⟨9,7,18*n+12,13*n+8⟩

private theorem sizes (ps : List (Bool × Bool)) :
    (advice ps.length).length = (pairs ps ++ [[]]).length ∧ bits (stream ps) = 10*ps.length+5 := by
  induction ps with
  | nil => simp [stream,advice,pairs,initial,deliver,bits,frame,number]
  | cons p ps ih =>
    obtain ⟨a,s⟩ := p
    rw [stream_cons]
    simp [advice,pairs,bits,frame,number] at ih ⊢
    omega

/-- One fixed advice pattern for all data, masks and defaults of this size. -/
theorem simulate (n : Nat) (w : Draw) (h : w ∈ draws n) :
    ∃ r, Run lookup ([] :: advice n) (paired w) r ∧ r.output = [answer w] ∧
      r.cost.fits (budget n) ∧ bits (initial ([] :: advice n) (paired w)) = 10*n+7 := by
  obtain ⟨xs,mask,d⟩ := w
  obtain ⟨hx,hm⟩ := shape_of_draw h
  let ps := xs.zip mask
  have len : ps.length = n := by simp [ps,hx,hm]
  obtain ⟨r,run,output,cap⟩ := loop ps d
  obtain ⟨u,ran,out,work⟩ := sent (start d)
  have all := Executes.step (out := []) (messages := [[d]]) ran out run
  obtain ⟨num,inputs⟩ := sizes ps
  rw [← len]
  refine ⟨_,⟨congrArg Nat.succ num,all⟩,output,?_,?_⟩
  · simp only [budget,Cost.fits,Cost.prepend,Result.prepend,work,show (frame [] ++ [d]).length = 2
      by simp [frame,number]] at cap ⊢
    omega
  · change (frame [] ++ [d]).length + bits (stream ps) = _
    rw [inputs,show (frame [] ++ [d]).length = 2 by simp [frame,number]]
    omega

theorem paired_profile (n : Nat) :
    profile lookup (draws n) paired task (draws n).length (budget n) := by
  unfold profile
  apply Solves.all_iff.mpr
  refine ⟨[] :: advice n,?_⟩
  intro w hw
  obtain ⟨_,ok,out,fits,_⟩ := simulate n w hw
  exact ⟨_,ok,fits,out⟩

/-- The representation hypothesis in the subtraction theorem, including
    the cost of installing every private instruction and external bit. -/
theorem paired_realizes (n : Nat) :
    Realizes lookup 9 paired (fun w => w ∈ draws n) (fun w => [answer w]) (28*n+19) := by
  refine ⟨[] :: advice n,?_⟩
  intro w hw
  obtain ⟨r,run,out,cap,inputs⟩ := simulate n w hw
  refine ⟨r,run,out,cap.1,?_⟩
  have work : r.cost.cTot ≤ 18*n+12 := cap.2.2.1
  omega

/-- No fixed increase in local work suffices to undo all these permutations.
    Even the choice of program and total budget may depend on the size. -/
theorem no_uniform_bound (c : Nat) :
    ∃ n, Realizes lookup 9 paired (fun w => w ∈ draws n) (fun w => [answer w]) (28*n+19) ∧
      ∀ F T, ¬Realizes F c late (fun w => w ∈ draws n) (fun w => [answer w]) T := by
  refine ⟨crossingBits c + 1,paired_realizes _,?_⟩
  exact fun _ _ h => Nat.not_succ_le_self _ (late_bound h)

/-- The same 87 input bits and one answer bit. With the data first
    more than 7/320 of draws fail even with only the local work cap. -/
theorem separation :
    profile lookup (draws 43) paired task (draws 43).length (budget 43) ∧
    ∀ (F : Description) (t : Nat),
      Solves F (draws 43) late task t (fun r => r.cost.cLoc ≤ 9) →
      320*t < 313*(draws 43).length := by
  refine ⟨paired_profile _,?_⟩
  intro F t ok
  rw [population]
  have bound : t ≤ 2^43 * 44 + (2^37-1) := late_success ok
  omega

end Verity.Example.Lookup
