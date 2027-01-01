module

public import security.Proofs.InputComplexity.Delivery

/-! One bit of output. Both orders have 2n+1 one-bit ports, then one
    empty port. They differ only in the order of the external bits. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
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
  let packet := fun i => send [0,0,1,0,0,i]
  let update : Body := .input (.input (.input (.cond 2 0 1 [0,1,3,4] (.result []))))
  let relay : Body := .input (.input (send [0,0,1,1,0,2,3]))
  let dispatch : Body := .input (.input (.cond 3 1 0 [0,1] (.result [])))
  let finish := Nat.repeat Body.input 4 (send [1,0,0,5])
  let tag : Body := .input (.cond 2 0 1 [0,1] (.result []))
  let start : Body := .input (packet 2)
  ⟨[(4,packet 3),(4,packet 2),(2,update),(2,relay),(2,dispatch),
    (2,finish),(2,tag),(2,start)],.input (.cond 2 1 0 [0,1] (.result []))⟩

private abbrev emits (F : Description) (x : Word) (out : Word) (msgs : List Delivery) (work : Nat) :=
  (F.run x).map (fun h => (h.2.sent,h.2.workWithOutputs)) = some (emission out msgs,work)

private theorem start (d : Bool) : emits lookup (frame [] ++ [d]) [] [(0,[d])] 7 := by
  cases d <;> decide +kernel

private theorem relay (a d : Bool) :
    emits lookup (frame [false] ++ [a] ++ [d]) [] [(0,[a,d])] 10 := by
  cases a <;> cases d <;> decide +kernel

private theorem update (s a d : Bool) :
    emits lookup (frame [true] ++ [s] ++ [a,d]) [] [(0,[select d (a,s)])] 10 := by
  cases s <;> cases a <;> cases d <;> decide +kernel

private theorem finish (d : Bool) :
    emits lookup (frame [false,false] ++ [] ++ [d]) [d] [] 6 := by
  cases d <;> decide +kernel

private theorem sent {F : Description} {x : Word} {out : Word} {msgs : List Delivery} {c : Nat} (ok : emits F x out msgs c) :
    ∃ h, F.run x = some h ∧ h.2.sent = emission out msgs ∧ h.2.workWithOutputs = c := by
  obtain ⟨h,ran,eq⟩ := Option.map_eq_some_iff.mp ok
  exact ⟨h,ran,Prod.mk.inj eq⟩

private def stream (ps : List (Bool × Bool)) :=
  initial (advice ps.length) (pairs ps ++ [[]])

private theorem stream_cons (a s : Bool) (ps : List (Bool × Bool)) :
    stream ((a,s) :: ps) =
      (frame [false] ++ [a]) :: (frame [true] ++ [s]) :: stream ps := by
  simp [stream,initial,pairs,advice]

private theorem loop (ps : List (Bool × Bool)) (d : Bool) :
    ∃ r, Executes lookup (deliver (contiguous (stream ps)) [(0,[d])]) r ∧
      r.output = [ps.foldl select d] ∧ r.cost.fits ⟨10,7,20*ps.length+6,13*ps.length+6⟩ := by
  let group := fun p : Bool × Bool => [frame [false] ++ [p.1],frame [true] ++ [p.2]]
  have layout : stream ps = ps.flatMap group ++ [frame [false,false] ++ []] := by
    induction ps with
    | nil => rfl
    | cons p ps ih => rw [stream_cons,ih]; rfl
  rw [layout]
  apply Executes.foldl lookup select group (fun b => [(0,[b])]) (fun b => [b])
    [frame [false,false] ++ []] ⟨10,7,20,13⟩ 6 6 _ _ ps d
  · intro b
    obtain ⟨h,ran,out,work⟩ := sent (finish b)
    have run := Executes.step (gap := 0) (pending := []) (out := [b]) (messages := []) ran out .done
    refine ⟨_,run,rfl,?_⟩
    simp [Result.prepend,Result.empty,Cost.fits,Cost.prepend,work,frame,number]
  · rintro b ⟨a,s⟩ tail r run work input
    change r.cost.cLoc ≤ 10 at work
    change r.cost.kLoc ≤ 7 at input
    obtain ⟨u,runU,outU,workU⟩ := sent (update s a b)
    obtain ⟨v,runV,outV,workV⟩ := sent (relay a b)
    have second := Executes.step (gap := 0) (pending := contiguous tail) (out := []) (messages := [(0,[select b (a,s)])]) runU outU run
    have first := Executes.step (gap := 0) (pending := (0,frame [true] ++ [s]) :: contiguous tail)
      (out := []) (messages := [(0,[a,b])]) runV outV second
    simp only [group,List.cons_append,List.nil_append,contiguous,List.map_cons,deliver,List.foldl_cons,List.foldl_nil,enqueue,Nat.lt_irrefl,↓reduceIte]
    refine ⟨_,first,rfl,?_⟩
    simp only [Cost.fits,Cost.prepend,Result.prepend,workU,workV,
      List.length_cons,List.length_append,List.length_nil,show ∀ v, (frame [v]).length = 4 by
        intro v; simp [frame,number]] at ⊢
    omega

def budget (n : Nat) : Cost := ⟨10,7,20*n+13,13*n+8⟩

private theorem sizes (ps : List (Bool × Bool)) :
    (advice ps.length).length = (pairs ps ++ [[]]).length ∧ bits (stream ps) = 10*ps.length+5 := by
  induction ps with
  | nil => simp [stream,advice,pairs,initial,bits,frame,number]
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
  have all := Executes.step (gap := 0) (pending := contiguous (stream ps)) (out := []) (messages := [(0,[d])]) ran out run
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
    Realizes lookup 10 paired (fun w => w ∈ draws n) (fun w => [answer w]) (30*n+20) := by
  refine ⟨[] :: advice n,?_⟩
  intro w hw
  obtain ⟨r,run,out,cap,inputs⟩ := simulate n w hw
  refine ⟨r,run,out,cap.1,?_⟩
  have work : r.cost.cTot ≤ 20*n+13 := cap.2.2.1
  omega

/-- With all data first, each sender reads its 19 address bits from advice.
    Mask copies carry a flag and the last selected bit to the next copy.
    Only the default copy emits an answer. -/
def routed : Description :=
  let read := fun n => Nat.repeat Body.input n
  let carry := fun i j => send [0,0,1,1,0,i,j]
  let useBit := read 4 (.cond 2 0 1 [0,1,3,4,5] (.result []))
  let last := read 3 (.cond 3 0 1 [0,1,2,4] (.result []))
  let first := read 2 (carry 2 3)
  let choose := fun i j => read 1 (.cond 2 i j [0,1] (.result []))
  let datum := read 26 (send ([0] ++ List.range' 8 19 ++ [1,0,0,27]))
  ⟨[(5,carry 3 4),(5,carry 1 2),(2,useBit),
    (4,send [1,0,0,2]),(4,send [1,0,0,3]),(2,last),(2,first),(2,choose 1 0),
    (2,datum),(2,choose 0 1),(2,read 3 (send [0])),(2,choose 0 1)],choose 0 9⟩

private theorem jump (a : Bool) :
    emits routed (frame (number 511) ++ [a]) [] [(511,[a])] 27 := by
  cases a <;> decide +kernel

private theorem firstMask (s a : Bool) :
    emits routed (frame [false] ++ [s,a]) [] [(0,[s,a])] 11 := by
  cases s <;> cases a <;> decide +kernel

private def advance (s a seen b : Bool) := if s then (true,a) else (seen,b)

private theorem nextMask (s a seen b : Bool) :
    let p := advance s a seen b
    emits routed (frame [] ++ [s,a,seen,b]) [] [(0,[p.1,p.2])] 9 := by
  cases s <;> cases a <;> cases seen <;> cases b <;> decide +kernel

private theorem answerBit (d seen b : Bool) :
    emits routed (frame [true] ++ [d,seen,b]) [if seen then b else d] [] 9 := by
  cases d <;> cases seen <;> cases b <;> decide +kernel

private theorem terminal : emits routed (frame [false,false]) [] [] 3 := by decide +kernel


private def price (n : Nat) : Cost := ⟨27,29,27*n,29*n⟩

private def fits (q : List Word) (y : Word) :=
  ∃ r, Executes routed (contiguous q) r ∧ r.output = y ∧ r.cost.fits (price q.length)

/-- Prepend a sender to a run in which the payload is already at its target. -/
private theorem prepend {x msg y : Word} {d c : Nat} (ok : emits routed x [] [(d,msg)] c)
    (work : c ≤ 27) (size : x.length ≤ 29)
    (before : List Word) (target : Word) (after : List Word) (offset : before.length = d)
    (rest : fits (before ++ (target ++ msg) :: after) y) :
    fits (x :: (before ++ target :: after)) y := by
  obtain ⟨r,run,out,cap⟩ := rest
  obtain ⟨h,ran,eq,cost⟩ := sent ok
  subst d
  rw [← enqueue_at] at run
  refine ⟨_,Executes.step (gap := 0) (pending := contiguous (before ++ target :: after))
    (out := []) (messages := [(before.length,msg)]) ran eq run,out,?_⟩
  simp only [price,Cost.fits,Result.prepend,Cost.prepend,cost,List.length_cons,List.length_append,
    Nat.mul_add,Nat.mul_one] at cap ⊢
  omega

private def source (a : Bool) := frame (number 511) ++ [a]

/-- Earlier data bits have filled the intervening ports. Each remaining
    data bit still jumps exactly 512 positions to its own mask bit. -/
private theorem forward (xs : Word) (middle targets last : List Word) (y : Word)
    (size : xs.length + middle.length = 512) (same : targets.length = xs.length)
    (rest : fits (middle ++ (targets.zipWith (fun t a => t ++ [a]) xs ++ last)) y) :
    fits (xs.map source ++ (middle ++ (targets ++ last))) y := by
  induction xs generalizing middle targets with
  | nil => simp_all
  | cons a xs ih =>
    cases targets with
    | nil => contradiction
    | cons t ts =>
      simp only [List.length_cons,Nat.succ.injEq] at size same
      have tail := ih (middle ++ [t ++ [a]]) ts (by simp; omega) same
        (by simpa only [List.append_assoc,List.cons_append,List.nil_append,List.zipWith_cons_cons] using rest)
      have one := prepend (y := y) (jump a) (by decide) (by cases a <;> decide +kernel)
        (xs.map source ++ middle) t (ts ++ last) (by simp; omega)
      simp only [List.map_cons,List.cons_append,List.append_assoc,List.nil_append,source] at one tail ⊢
      exact one tail

private def ending (d : Bool) := [frame [true] ++ [d],frame [false,false]]

private theorem done (d seen b : Bool) :
    fits [frame [true] ++ [d,seen,b],frame [false,false]] [if seen then b else d] := by
  obtain ⟨h,ran,eq,cost⟩ := sent terminal
  obtain ⟨g,ran',eq',cost'⟩ := sent (answerBit d seen b)
  have stop := Executes.step (gap := 0) (pending := []) (out := []) (messages := []) ran eq .done
  refine ⟨_,Executes.step (gap := 0) (pending := [(0,frame [false,false])])
    (out := [if seen then b else d]) (messages := []) ran' eq' stop,rfl,?_⟩
  simp [price,Cost.fits,Cost.prepend,Result.prepend,Result.empty,cost,cost',frame,number]

private def masks (ps : List (Bool × Bool)) (d : Bool) :=
  ps.map (fun p => frame [] ++ [p.2,p.1]) ++ ending d

private def receive (v : Word) : List Word → List Word
  | [] => []
  | x :: xs => (x ++ v) :: xs

private theorem next {x msg y : Word} {c : Nat} (ok : emits routed x [] [(0,msg)] c)
    (work : c ≤ 27) (size : x.length ≤ 29) {q : List Word} (ne : q ≠ [])
    (rest : fits (receive msg q) y) : fits (x :: q) y := by
  cases q with
  | nil => contradiction
  | cons target after => exact prepend ok work size [] target after rfl rest

private theorem scanMasks (ps : List (Bool × Bool)) (d seen b : Bool) :
    fits (receive [seen,b] (masks ps d)) [ps.foldl select (if seen then b else d)] := by
  induction ps generalizing seen b with
  | nil => simpa [masks,ending,receive] using done d seen b
  | cons p ps ih =>
    obtain ⟨a,s⟩ := p
    rw [show masks ((a,s) :: ps) d = (frame [] ++ [s,a]) :: masks ps d by rfl,receive,List.append_assoc]
    simp only [List.cons_append,List.nil_append]
    apply next (nextMask s a seen b) (by decide) (by simp [frame,number])
      (q := masks ps d) (by simp [masks,ending])
    cases s
    · exact ih seen b
    · exact ih true a

private def routeAdvice :=
  List.replicate 512 (number 511) ++ ([false] :: (List.replicate 511 [] ++ [[true],[false,false]]))

private theorem prepare (tag : Word) (xs : Word) (z y : List Word) :
    initial (List.replicate xs.length tag ++ z) (ports xs ++ y) =
      xs.map (fun a => frame tag ++ [a]) ++ initial z y := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.length_cons,List.replicate_succ,ports,List.map_cons,List.cons_append,
      initial,List.zipWith_cons_cons] at ih ⊢
    rw [ih]

private theorem pairData (xs ys : Word) :
    (ys.map (fun s => frame [] ++ [s])).zipWith (fun t a => t ++ [a]) xs =
      (xs.zip ys).map (fun p => frame [] ++ [p.2,p.1]) := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons a xs ih =>
    cases ys with
    | nil => rfl
    | cons b ys => simp [ih]

private theorem staged (xs ys : Word) (d : Bool) (hx : xs.length = 512) (hy : ys.length = 512) :
    fits (initial routeAdvice (late (xs,ys,d))) [answer (xs,ys,d)] := by
  unfold routeAdvice late
  rw [← hx,prepare]
  cases xs with
  | nil => contradiction
  | cons a xs =>
    cases ys with
    | nil => contradiction
    | cons s ys =>
      have len : ys.length = 511 := by simp at hy; omega
      let ts := ys.map (fun b => frame [] ++ [b])
      have prep :
          initial ([false] :: (List.replicate 511 [] ++ [[true],[false,false]]))
              (ports (s :: ys) ++ [[d],[]]) =
            (frame [false] ++ [s]) :: (ts ++ ending d) := by
        rw [← len]
        change (frame [false] ++ [s]) :: initial _ (ports ys ++ [[d],[]]) = _
        rw [prepare]
        simp [ts,initial,ending]
      rw [prep,← List.cons_append (as := ts)]
      apply forward (a :: xs) [] ((frame [false] ++ [s]) :: ts) (ending d) _ hx
        (by simp [ts,hx,len])
      simp only [List.zipWith_cons_cons,ts,pairData,List.nil_append,List.cons_append,List.append_assoc,
        List.zip_cons_cons,answer,List.foldl_cons]
      apply next (firstMask s a) (by decide) (by simp [frame,number])
        (q := masks (xs.zip ys) d) (by simp [masks,ending])
      exact scanMasks _ _ s a

/-- One program and one advice vector for every 512-bit table and query.
    The data precede the mask, even in the execution of the copies. -/
theorem late_profile :
    profile routed (draws 512) late task (draws 512).length ⟨27,29,27*1026,29*1026⟩ := by
  unfold profile
  refine Solves.all_iff.mpr ⟨routeAdvice,?_⟩
  rintro ⟨xs,ys,d⟩ h
  obtain ⟨hx,hy⟩ := shape_of_draw h
  obtain ⟨r,run,out,cap⟩ := staged xs ys d hx hy
  have length : (late (xs,ys,d)).length = 1026 := by simp [late,ports,hx,hy]
  have paid : routeAdvice.length = 1026 := by
    simp only [routeAdvice,List.length_append,List.length_replicate,List.length_cons,List.length_nil]
  rw [initial,List.length_zipWith,paid,length] at cap
  exact ⟨r,⟨paid.trans length.symm,run⟩,cap,out⟩

/-- Includes all address advice in the initial input budget. -/
theorem late_realizes :
    Realizes routed 27 late (fun w => w ∈ draws 512) (fun w => [answer w]) ((27+29)*1026) :=
  profile.realizes (out := fun w => [answer w]) late_profile

end Verity.Example.Lookup
