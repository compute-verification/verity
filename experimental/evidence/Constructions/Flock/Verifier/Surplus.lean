import evidence.Constructions.Flock.Verifier.MaskedEqual

/-! A bounded list's last step takes the items past its usual number. In an
    accepted decision there are none: the lists whose length a masked proof
    file states have the lengths the checks after its decoding ask for. A
    plain file has no such list. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Reader (M)
open _root_.Flock.Transcript (TM)
open Verity.Local

/-- With the usual number of items the last step does nothing. -/
theorem surplus_none {m : Type → Type} [Monad m] {σ : Type} (step : Nat → σ → m σ) (usual : Nat) (s : σ) :
    surplus step usual usual s = pure s := by
  unfold surplus
  rw [Nat.sub_self]
  rfl

/-- The reader t is where item i of a list begins, when the list begins at s. -/
def Reaches {α : Type} (item : Nat → M α) (s : Reader) (i : Nat) (t : Reader) : Prop :=
  ∃ xs, (steps (fun i => oneMore (item i)) i #[]).run s = .ok (xs,t)

/-- Reading l from r meets no list of a length but its usual one, the lists
    in a list's items included. -/
def Usual : {a : Item} → Layout a → Reader → Prop
  | _, .both x y, r => Usual x r ∧ ∀ a s, x.run.run r = .ok (a,s) → Usual y s
  | _, .as _ _ x, r => Usual x r
  | _, .list total short what item, r => ∀ u s, (lengthIs total short what).run r = .ok (u,s) →
      ∀ i, i < total - short → ∀ t, Reaches (fun i => (item i).run) s i t → Usual (item i) t
  | _, .upTo usual least what item, r => ∀ n s, (lengthUpTo least what).run r = .ok (n,s) →
      n = usual ∧ ∀ i, i < n → ∀ t, Reaches (fun _ => item.run) s i t → Usual item t
  | _, .read _, _ | _, .option _ _, _ | _, .blob, _ | _, .given _, _ => True

/-- The layout fixes the length of every list. -/
def Fixed : {a : Item} → Layout a → Prop
  | _, .both x y => Fixed x ∧ Fixed y
  | _, .as _ _ x => Fixed x
  | _, .list _ _ _ item => ∀ i, Fixed (item i)
  | _, .upTo _ _ _ _ => False
  | _, .read _ | _, .option _ _ | _, .blob | _, .given _ => True

theorem Fixed.usual {a : Item} (l : Layout a) (h : Fixed l) (r : Reader) : Usual l r := by
  induction l generalizing r with
  | read | option | blob | given => trivial
  | both x y ihx ihy => exact ⟨ihx h.1 r,fun _ s _ => ihy h.2 s⟩
  | as _ _ x ih => exact ih h r
  | list _ _ _ item ih => exact fun _ _ _ i _ t _ => ih i (h i) t
  | upTo => exact h.elim

/-- What is read with a value that satisfies P meets only usual lengths. -/
def Shows {a : Item} (l : Layout a) (P : a.type → Prop) : Prop :=
  ∀ r x s, l.run.run r = .ok (x,s) → P x → Usual l r

section Shows
theorem shows_fixed {a : Item} {l : Layout a} (h : Fixed l) : Shows l fun _ => True := fun r _ _ _ _ => h.usual l r

theorem shows_both {a b : Item} {x : Layout a} {y : Layout b} {P : a.type → Prop} {Q : b.type → Prop} (h : Shows x P)
    (k : Shows y Q) : Shows (x ⋆ y) fun p => P p.1 ∧ Q p.2 := by
  intro r p s run holds
  obtain ⟨u,t,first,rest⟩ := read_bind run
  obtain ⟨w,t',second,rest⟩ := read_bind rest
  obtain ⟨rfl,rfl⟩ := read_pure rest
  refine ⟨h r u t first holds.1,fun u' t'' again => ?_⟩
  rw [first] at again
  cases again
  exact k t w _ second holds.2

theorem shows_as {a b : Item} {x : Layout a} {name : String} {f : a.type → b.type} {P : b.type → Prop}
    (h : Shows x fun a => P (f a)) : Shows (.as name f x) P := by
  intro r p s run holds
  obtain ⟨u,t,first,rest⟩ := read_bind run
  obtain ⟨rfl,rfl⟩ := read_pure rest
  exact h r u t first holds

/-- Reading more items keeps the ones on the list. -/
theorem more_items {α : Type} (item : Nat → M α) (l : List Nat) (xs ys : Array α) (r s : Reader)
    (h : (l.foldlM (fun s i => oneMore (item i) s) xs).run r = .ok (ys,s)) :
    ys.size = xs.size + l.length ∧ ∀ x ∈ xs, x ∈ ys := by
  induction l generalizing xs r with
  | nil =>
    obtain ⟨rfl,rfl⟩ := read_pure h
    exact ⟨rfl,fun _ mem => mem⟩
  | cons i l ih =>
    rw [List.foldlM_cons] at h
    obtain ⟨zs,t,first,h⟩ := read_bind h
    obtain ⟨a,t',_,first⟩ := read_bind first
    obtain ⟨rfl,rfl⟩ := read_pure first
    obtain ⟨size,keeps⟩ := ih _ _ h
    exact ⟨by rw [size,Array.size_push,List.length_cons]; omega,fun x mem => keeps x (Array.mem_push_of_mem _ mem)⟩

theorem shows_upTo {a : Item} {item : Layout a} {P : a.type → Prop} (usual least : Nat) (what : String) (h : Shows item P) :
    Shows (.upTo usual least what item) fun xs => xs.size = usual ∧ ∀ x ∈ xs, P x := by
  intro r ys s run holds n t length
  obtain ⟨n',t',length',items⟩ := read_bind run
  rw [length] at length'
  cases length'
  obtain ⟨size,_⟩ := more_items (fun _ => item.run) _ _ _ _ _ items
  have size : ys.size = n := by simpa using size
  refine ⟨size.symm.trans holds.1,fun i below u reached => ?_⟩
  obtain ⟨xs,before⟩ := reached
  have split : List.range' 0 n = List.range' 0 i ++ i :: List.range' (i+1) (n-i-1) := by
    rw [← List.range'_succ,show n - i - 1 + 1 = n - i by omega]
    have := List.range'_append_1 (s := 0) (m := i) (n := n - i)
    rw [Nat.zero_add] at this
    rw [this]
    congr 1
    omega
  unfold steps at items before
  rw [split,List.foldlM_append] at items
  obtain ⟨xs',u',before',items⟩ := read_bind items
  rw [before] at before'
  cases before'
  rw [List.foldlM_cons] at items
  obtain ⟨zs,w,one,items⟩ := read_bind items
  obtain ⟨x,w',read,one⟩ := read_bind one
  obtain ⟨rfl,rfl⟩ := read_pure one
  exact h u x _ read (holds.2 x ((more_items (fun _ => item.run) _ _ _ _ _ items).2 x (Array.mem_push_self ..)))
end Shows

/-- The lengths of a masked proof's own lists, as its layout expects them. -/
structure Sizes (sh : Shape) (p : _root_.Flock.Zk.ZkProof) : Prop where
  ybar : p.level0.ybar.size = 2*(sh.sched.levels.getD 0 default).q
  y : p.inner.y.size = (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0).len + _root_.Flock.Zk.K_PAD
  opened : p.inner.opened.size = _root_.Flock.Zk.Q
  salts : p.inner.salts.size = _root_.Flock.Zk.Q
  paths : p.inner.paths.size = _root_.Flock.Zk.Q
  path : ∀ x ∈ p.inner.paths, x.size = innerDepth (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0)

section Files
variable (sh : Shape)

/-- The part both files share states no length of its own. -/
theorem proof_fixed (extra : Nat) : Fixed (proofLayout sh extra) := by
  have salts : ∀ q, Fixed (saltsLayout sh q) := fun q => by
    unfold saltsLayout
    split <;> simp [Fixed,none_,exactly]
  simp [Fixed,proofLayout,paramsLayout,zerocheckLayout,lincheckLayout,switchLayout,ligeritoLayout,capLayout,openedLayout,
    finalLayout,rowsLayout,nonces,exactly,none_,digest,f128,f256,u32,u64,salts]

theorem masked_shows : Shows (maskedLayout sh) (Sizes sh) := by
  have elements : Fixed f128 := trivial
  have numbers : Fixed f256 := trivial
  have item : ∀ {a : Item} {l : Layout a} (usual least : Nat) (what : String), Fixed l →
      Shows (.upTo usual least what l) fun xs => xs.size = usual ∧ ∀ x ∈ xs, True :=
    fun usual least what h => shows_upTo usual least what (shows_fixed h)
  have level0 := shows_both (shows_fixed (l := .read (.tag (some "zk: level 0's hiding messages are missing")
      "zk_level0: bad Option tag")) trivial) (shows_both (shows_fixed numbers) (shows_both (shows_fixed numbers)
    (shows_both (shows_fixed numbers) (item (2*(sh.sched.levels.getD 0 default).q) 32 "ybar" numbers))))
  have bytes : Fixed Layout.blob := trivial
  have inner := shows_both (shows_fixed bytes) (shows_both (shows_fixed elements) (shows_both (shows_fixed elements)
    (shows_both (shows_fixed bytes) (shows_both (shows_fixed bytes) (shows_both (shows_fixed elements)
    (shows_both (item ((_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0).len + _root_.Flock.Zk.K_PAD) 16 "y" elements)
    (shows_both (item _root_.Flock.Zk.Q 32 "opened" (l := f128 ⋆ f128) ⟨trivial,trivial⟩)
    (shows_both (item _root_.Flock.Zk.Q 192 "salts" (l := .read (.bytes 192)) trivial)
      (shows_upTo _root_.Flock.Zk.Q 8 "paths"
        (item (innerDepth (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0)) 64 "path"
          (l := .read (.bytes 64)) trivial))))))))))
  have blinds : Shows (level0Layout sh) fun m => m.ybar.size = 2*(sh.sched.levels.getD 0 default).q :=
    shows_as fun r x s run size => level0 r x s run ⟨trivial,trivial,trivial,trivial,size,fun _ _ => trivial⟩
  have closing : Shows (innerLayout sh) fun p =>
      p.y.size = (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0).len + _root_.Flock.Zk.K_PAD ∧
      p.opened.size = _root_.Flock.Zk.Q ∧ p.salts.size = _root_.Flock.Zk.Q ∧ p.paths.size = _root_.Flock.Zk.Q ∧
      ∀ x ∈ p.paths, x.size = innerDepth (_root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0) :=
    shows_as fun r x s run h => inner r x s run ⟨trivial,trivial,trivial,trivial,trivial,trivial,⟨h.1,fun _ _ => trivial⟩,
      ⟨h.2.1,fun _ _ => trivial⟩,⟨h.2.2.1,fun _ _ => trivial⟩,h.2.2.2.1,fun x mem => ⟨h.2.2.2.2 x mem,fun _ _ => trivial⟩⟩
  exact shows_as fun r x s run sizes => shows_both (shows_fixed (proof_fixed sh _)) (shows_both blinds closing) r x s run
    ⟨trivial,sizes.ybar,sizes.y,sizes.opened,sizes.salts,sizes.paths,sizes.path⟩
end Files

section Accepted
theorem run_ok {α β : Type} {x : TM α} {f : α → TM β} {t : Transcript} {b : β × Transcript}
    (h : (x >>= f).run t = .ok b) : ∃ a t', x.run t = .ok (a,t') ∧ (f a).run t' = .ok b := by
  rw [StateT.run_bind] at h
  obtain ⟨⟨a,t'⟩,first,h⟩ := bind_ok h
  exact ⟨a,t',first,h⟩

theorem lifted_ok {α : Type} {x : V α} {t : Transcript} {b : α × Transcript} (h : (liftM x : TM α).run t = .ok b) :
    x = .ok b.1 := by
  cases x with
  | error e => cases h
  | ok a => cases h; rfl

theorem unless_ok {b : Bool} {why : String} {u : Unit} (h : unlessRefused b why = .ok u) : b = true := by
  unfold unlessRefused at h
  split at h
  · assumption
  · cases h

/-- Every turn of an accepted loop that keeps no state was accepted. -/
theorem every_step (f : Nat → V Unit) (n : Nat) (t : Transcript) (b : Unit × Transcript)
    (h : (steps (fun k _ => (liftM (f k) : TM Unit)) n ()).run t = .ok b) (k : Nat) (below : k < n) : f k = .ok () := by
  unfold steps at h
  have mem : k ∈ List.range' 0 n := by simpa using below
  generalize List.range' 0 n = l at h mem
  induction l generalizing t with
  | nil => cases mem
  | cons i l ih =>
    rw [List.foldlM_cons] at h
    obtain ⟨_,t',first,h⟩ := run_ok h
    cases mem with
    | head => exact lifted_ok first
    | tail _ mem => exact ih t' h mem

/-- Masked Flock hides level 0 with two messages for each of its queries. -/
theorem pads_twice {wide : Bool} {m : Nat} {sch : _root_.Flock.Schedule × Nat} (h : _root_.Flock.Zk.schedule wide m = .ok sch) :
    sch.2 = 2*(sch.1.levels.getD 0 default).q := by
  have all : ∀ w : Bool, ∀ m : Fin 36, (match _root_.Flock.Zk.schedule w m.val with
      | .ok s => s.2 == 2*(s.1.levels.getD 0 default).q
      | .error _ => true) = true := by decide +kernel
  have small : m < 36 := by
    refine Nat.lt_of_not_le fun large => ?_
    have none : ∃ e, _root_.Flock.Zk.queries0 wide m = .error e := by
      unfold _root_.Flock.Zk.queries0
      simp only [show ¬m ≤ 24 by omega,show (m == 25) = false by simp; omega,show (m == 26) = false by simp; omega,
        show (m == 27) = false by simp; omega,show ¬m ≤ 31 by omega,show ¬m ≤ 35 by omega,↓reduceIte,Bool.false_eq_true]
      exact ⟨_,rfl⟩
    obtain ⟨e,none⟩ := none
    unfold _root_.Flock.Zk.schedule at h
    rw [none] at h
    cases h
  have := all wide ⟨m,small⟩
  simp only [h] at this
  exact beq_iff_eq.mp this

/-- An accepted repetition's proof has the lengths its layout expects. -/
theorem rep_sizes {spec : SessionSpec} {st : Setup} {sch : _root_.Flock.Schedule × Nat} {r : Nat} {sess : RunRecord}
    {files : Array ByteArray} {cap : ByteArray} {extras : Array Claim}
    (schedule : masked.schedule st = .ok sch) (linked : st.extra sess.points = .ok extras)
    (h : repCheck masked spec st sch r sess files = .ok cap) :
    ∃ p, masked.decode (shapeOf masked st sch.1 extras.size) files[r]! = .ok p ∧
      Sizes (shapeOf masked st sch.1 extras.size) p := by
  unfold repCheck at h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,linked',h⟩ := bind_ok h
  rw [linked] at linked'
  cases linked'
  obtain ⟨p,decoded,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨red,_,h⟩ := bind_ok h
  obtain ⟨sw,_,h⟩ := bind_ok h
  obtain ⟨op,opened,h⟩ := bind_ok h
  obtain ⟨tr,closed,_⟩ := bind_ok h
  refine ⟨p,decoded,?_⟩
  have pads := pads_twice schedule
  -- the opening's first test
  have blinds : p.level0.ybar.size = sch.2 := by
    unfold opening openingStart at opened
    obtain ⟨_,_,start,_⟩ := run_ok opened
    obtain ⟨_,_,_,start⟩ := run_ok start
    simp only [Variant.hide,masked,Option.map_some] at start
    obtain ⟨_,_,test,_⟩ := run_ok start
    rw [check_eq] at test
    have := unless_ok (lifted_ok test)
    simp only [Bool.and_eq_true,beq_iff_eq] at this
    exact this.1
  -- the inner proof's first test, and each column's
  rw [map_eq_pure_bind] at closed
  obtain ⟨⟨_,t⟩,closed,_⟩ := bind_ok closed
  unfold Variant.close at closed
  simp only [masked] at closed
  obtain ⟨cs,t',_,closed⟩ := run_ok closed
  rw [verifyInner_eq] at closed
  unfold innerProof at closed
  obtain ⟨_,_,shape,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  obtain ⟨_,_,_,closed⟩ := run_ok closed
  have shape := unless_ok (lifted_ok shape)
  simp only [Bool.and_eq_true,beq_iff_eq] at shape
  obtain ⟨⟨⟨⟨⟨⟨y,cols⟩,salts⟩,paths⟩,_⟩,_⟩,_⟩ := shape
  refine ⟨blinds.trans pads,y,cols,salts,paths,fun x mem => ?_⟩
  obtain ⟨k,below,rfl⟩ := Array.mem_iff_getElem.mp mem
  have column := every_step _ _ _ _ closed k (paths ▸ below)
  unfold columnCheck at column
  obtain ⟨_,_,column⟩ := bind_ok column
  obtain ⟨_,depth,_⟩ := bind_ok column
  have := unless_ok depth
  rw [getElem!_pos p.inner.paths k below] at this
  exact beq_iff_eq.mp this

/-- **No surplus.** In an accepted masked decision both proof files are read
    without a list of an unusual length, so each bounded list's last step
    takes no item (`surplus_none`). -/
theorem accepted_usual (s : Setting) (messages : List Rounds.Message) (accepted : decide masked s messages = .ok ()) :
    ∃ m files spec t sch, wholeBytes messages = .ok m ∧ readFrames s m = .ok files ∧
      Plain.setupWith masked.zk masked.tags s.profile s.sample = .ok (spec,t) ∧
      masked.schedule (Setup.ofCircuit t) = .ok sch ∧
      ∀ r, r < 2 → Usual (maskedLayout (shapeOf masked (Setup.ofCircuit t) sch.1 (t.regions.size*spec.points))) ⟨files[r]!,0⟩ := by
  rw [decide_eq_check] at accepted
  unfold decisionCheck at accepted
  obtain ⟨m,whole,accepted⟩ := bind_ok accepted
  obtain ⟨files,framed,accepted⟩ := bind_ok accepted
  obtain ⟨text,_,accepted⟩ := bind_ok accepted
  obtain ⟨_,_,accepted⟩ := bind_ok accepted
  obtain ⟨⟨spec,t⟩,setup,accepted⟩ := bind_ok accepted
  obtain ⟨_,session,_⟩ := bind_ok accepted
  unfold sessionCheck at session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨sess,read,session⟩ := bind_ok session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨sch,schedule,session⟩ := bind_ok session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨_,_,session⟩ := bind_ok session
  obtain ⟨_,first,session⟩ := bind_ok session
  obtain ⟨_,second,_⟩ := bind_ok session
  refine ⟨m,files,spec,t,sch,whole,framed,setup,schedule,fun r below => ?_⟩
  have rep : ∃ cap, repCheck masked spec (Setup.ofCircuit t) sch r sess files = .ok cap := by
    obtain rfl | rfl : r = 0 ∨ r = 1 := by omega
    · exact ⟨_,first⟩
    · exact ⟨_,second⟩
  obtain ⟨cap,rep⟩ := rep
  have linked : ∃ extras, (Setup.ofCircuit t).extra sess.points = .ok extras := by
    unfold repCheck at rep
    obtain ⟨_,_,rep⟩ := bind_ok rep
    obtain ⟨extras,linked,_⟩ := bind_ok rep
    exact ⟨extras,linked⟩
  obtain ⟨extras,linked⟩ := linked
  obtain ⟨p,decoded,sizes⟩ := rep_sizes schedule linked rep
  have count : extras.size = t.regions.size*spec.points := by rw [extraClaims_size linked,decode_points read]
  rw [count] at decoded sizes
  unfold Variant.decode at decoded
  obtain ⟨⟨p',r'⟩,run,ended⟩ := bind_ok decoded
  have same : p' = p := by
    simp only [masked,maskedEnd] at ended
    split at ended
    · cases ended; rfl
    · cases ended
  exact masked_shows _ _ p' r' run (same ▸ sizes)

/-- A plain file states no length its layout does not fix. -/
theorem plain_usual (sh : Shape) (file : ByteArray) : Usual (plain.layout sh) ⟨file,0⟩ := (proof_fixed sh 0).usual _ _
end Accepted

section Lists
open _root_.Flock.Record
open Lean (Json)

theorem mapM_ok {α β : Type} (f : α → V β) (xs : Array α) (ys : Array β) (h : xs.mapM f = .ok ys) :
    ys.size = xs.size ∧ ∀ x ∈ xs, ∃ y ∈ ys, f x = .ok y := by
  rw [Array.mapM_eq_mapM_toList] at h
  have go : ∀ (l : List α) (m : List β), l.mapM f = .ok m → m.length = l.length ∧ ∀ x ∈ l, ∃ y ∈ m, f x = .ok y := by
    intro l
    induction l with
    | nil => intro m h; cases h; simp
    | cons a l ih =>
      intro m h
      rw [List.mapM_cons] at h
      obtain ⟨b,first,h⟩ := bind_ok h
      obtain ⟨m',rest,h⟩ := bind_ok h
      cases h
      obtain ⟨size,each⟩ := ih m' rest
      refine ⟨by simp [size],fun x mem => ?_⟩
      cases mem with
      | head => exact ⟨b,by simp,first⟩
      | tail _ mem =>
        obtain ⟨y,there,ok⟩ := each x mem
        exact ⟨y,by simp [there],ok⟩
  rw [map_eq_pure_bind] at h
  obtain ⟨m,all,h⟩ := bind_ok h
  cases h
  simpa using go xs.toList m all

theorem check_ok {b : Bool} {why : String} {u : Unit} (h : Record.check b why = .ok u) : b = true := by
  unfold Record.check at h
  split at h
  · assumption
  · cases h

/-- The lists of a record that decodes, and that lists the setting's proof
    files, are as long as the graph's loops. Its rounds and their coins are
    not among them: no test on the record alone fixes their number. -/
theorem record_usual (spec : SessionSpec) (text : String) (r : RunRecord) (h : Record.decode spec text = .ok r)
    (listed : listedOk spec r = .ok ()) : ∃ j l points values streams digests, parseRecord text = .ok j ∧
      linkOf spec j = .ok l ∧
      (arr l "points" = .ok points ∧ points.size = spec.points ∧
        ∀ p ∈ points, ∃ items, pointItems p = .ok items ∧ items.size = spec.mPts) ∧
      (arr l "y" = .ok values ∧ values.size = spec.points*spec.tables.size) ∧
      (arr j "streams" = .ok streams ∧ streams.size = spec.repStreams.size) ∧
      (arr j s!"proof_{spec.dk}" = .ok digests ∧ digests.size = spec.repStreams.size) := by
  rw [decode_steps] at h
  unfold decodeSteps at h
  obtain ⟨j,parsed,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨l,link,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨points,pointList,h⟩ := bind_ok h
  obtain ⟨pts,pointsRead,h⟩ := bind_ok h
  obtain ⟨_,pointsTest,h⟩ := bind_ok h
  obtain ⟨values,valueList,h⟩ := bind_ok h
  obtain ⟨y,valuesRead,h⟩ := bind_ok h
  obtain ⟨_,valuesTest,h⟩ := bind_ok h
  obtain ⟨streams,streamList,h⟩ := bind_ok h
  obtain ⟨ss,streamsRead,h⟩ := bind_ok h
  obtain ⟨_,streamsTest,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨_,_,h⟩ := bind_ok h
  obtain ⟨digests,digestList,h⟩ := bind_ok h
  obtain ⟨ds,digestsRead,h⟩ := bind_ok h
  cases h
  have pointsTest := check_ok pointsTest
  have valuesTest := check_ok valuesTest
  have streamsTest := check_ok streamsTest
  simp only [Bool.and_eq_true,beq_iff_eq] at pointsTest valuesTest streamsTest
  have digestCount : ds.size = spec.repStreams.size := by
    unfold listedOk at listed
    split at listed
    · cases listed
    · rename_i fine
      simp only [Bool.or_eq_true,bne_iff_ne,not_or,ne_eq,Decidable.not_not] at fine
      exact fine.1
  obtain ⟨pointCount,pointEach⟩ := mapM_ok _ _ _ pointsRead
  refine ⟨j,l,points,values,streams,digests,parsed,link,⟨pointList,pointCount ▸ pointsTest.1,fun p mem => ?_⟩,
    ⟨valueList,(mapM_ok _ _ _ valuesRead).1 ▸ valuesTest.1⟩,⟨streamList,(mapM_ok _ _ _ streamsRead).1 ▸ streamsTest.1⟩,
    ⟨digestList,(mapM_ok _ _ _ digestsRead).1 ▸ digestCount⟩⟩
  obtain ⟨q,there,read⟩ := pointEach p mem
  unfold linkPoint at read
  obtain ⟨items,listed,read⟩ := bind_ok read
  refine ⟨items,listed,(mapM_ok _ _ _ read).1 ▸ ?_⟩
  have := Array.all_eq_true'.mp pointsTest.2 q there
  exact beq_iff_eq.mp this
end Lists

end Verity.Flock.Argument.Verifier
