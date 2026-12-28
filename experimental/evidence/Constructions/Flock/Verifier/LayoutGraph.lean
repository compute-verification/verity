import evidence.Constructions.Flock.Verifier.Variant
import evidence.Constructions.Flock.Verifier.Runs

/-! A layout as a Core dataflow: a step a read, a loop a list. A wire holds
    a part of the file with the reader after it, so each step takes one
    wire and leaves one. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Reader (M)
open Verity.Local

section Bounded
variable {m : Type → Type} [Monad m] [LawfulMonad m] {σ : Type}

/-- The steps from `usual` up to n: none when a list is as long as usual. -/
def surplus (step : Nat → σ → m σ) (usual n : Nat) (s : σ) : m σ :=
  (List.range' usual (n - usual)).foldlM (fun s i => step i s) s

/-- n steps are a fixed number of guarded ones, then the surplus. -/
theorem steps_upTo (step : Nat → σ → m σ) (usual n : Nat) (s : σ) :
    steps step n s = steps (fun i s => if i < n then step i s else pure s) usual s >>= surplus step usual n := by
  unfold steps surplus
  have low : ∀ (k : Nat) (s : σ), k ≤ n → (List.range' 0 k).foldlM (fun s i => if i < n then step i s else pure s) s =
      (List.range' 0 k).foldlM (fun s i => step i s) s := by
    intro k
    induction k with
    | zero => intro s _; rfl
    | succ k ih =>
      intro s le
      rw [List.range'_1_concat,List.foldlM_append,List.foldlM_append,ih s (by omega)]
      simp only [List.foldlM_cons,List.foldlM_nil,Nat.zero_add,show k < n by omega,↓reduceIte]
  have high : ∀ (l : List Nat) (s : σ), (∀ i ∈ l, n ≤ i) →
      l.foldlM (fun s i => if i < n then step i s else pure s) s = pure s := by
    intro l
    induction l with
    | nil => intro s _; rfl
    | cons i l ih =>
      intro s h
      rw [List.foldlM_cons,ite_eq_right (by have := h i (by simp); omega),pure_bind]
      exact ih s fun i mem => h i (by simp [mem])
  by_cases le : usual ≤ n
  · rw [low usual s le,← List.foldlM_append]
    congr 1
    have := List.range'_append_1 (s := 0) (m := usual) (n := n - usual)
    rw [Nat.zero_add] at this
    rw [this]
    congr 1
    omega
  · have split : List.range' 0 usual = List.range' 0 n ++ List.range' n (usual - n) := by
      have := List.range'_append_1 (s := 0) (m := n) (n := usual - n)
      rw [Nat.zero_add] at this
      rw [this]
      congr 1
      omega
    rw [split,List.foldlM_append,low n s (Nat.le_refl _),show n - usual = 0 by omega]
    simp only [List.range'_zero,List.foldlM_nil]
    rw [show (fun s => (List.range' n (usual - n)).foldlM (fun s i => if i < n then step i s else pure s) s) = pure from
      funext fun s => high _ s fun i mem => (List.mem_range'_1.mp mem).1]
    simp
end Bounded

/-- The wires of a layout's graph. -/
inductive PartWire where
  | from_ | first | second | bit | count | list | got
  deriving DecidableEq

variable (v : Variant)

/-- The result of a subgraph is wire w. -/
def onto {I : Type} [DecidableEq I] (w : I) (i : I) : Option Unit := if i = w then some () else none

/-- w steps that change nothing. They fill a conditional's shorter arm, so
    that how many steps run does not depend on the arm. -/
def idle (k : Kind) : Nat → Flow (Kind.type v) PartWire Unit
  | 0 => .ret fun _ => .list
  | w+1 => Flow.bind .list (.unary "idle" k k pure) #v[.list] (idle k w)

theorem idle_eval (k : Kind) (s : Kind.type v k) (w : Nat) (x : PartWire → Val (Kind.type v)) (hx : x .list = ⟨k,s⟩) :
    Flow.eval (truth v) (idle v k w) x = .ok fun _ => ⟨k,s⟩ := by
  induction w generalizing x with
  | zero => simp only [idle,Flow.eval_ret,Function.comp_def,hx]
  | succ w ih =>
    evaluate [idle,hx]
    exact ih _ (by rfl)

/-- Repeat a body on wire `list` as often as wire `count` says: `usual`
    guarded bodies, then what is left in one step. -/
def upToFlow (k : Kind) (usual : Nat) (step : Nat → Kind.type v k → V (Kind.type v k)) (work : Nat)
    (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit) :
    Flow (Kind.type v) PartWire Unit :=
  Flow.rounds (S := Unit) (n := usual)
    (fun i =>
      Flow.bind .bit (.unary "one more" .index .bit fun n => pure (decide (i.val < n))) #v[.count] <|
      Flow.choose .list .bit (body i.val) (idle v k work) <|
      .ret fun _ => .list)
    (fun | .list => .inl () | w => .inr w) (fun _ => .list) (onto .list) <|
  Flow.bind .list (.binary "surplus" .index k k fun n s => surplus step usual n s) #v[.count,.list] rest

theorem upToFlow_eval (k : Kind) (usual : Nat) (step : Nat → Kind.type v k → V (Kind.type v k)) (work : Nat)
    (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit) (n : Nat) (s : Kind.type v k)
    (x : PartWire → Val (Kind.type v)) (hc : x .count = ⟨.index,n⟩) (hs : x .list = ⟨k,s⟩)
    (each : ∀ i s (y : PartWire → Val (Kind.type v)), y .list = ⟨k,s⟩ → y .from_ = x .from_ →
      Flow.eval (truth v) (body i) y = (fun s _ => ⟨k,s⟩) <$> step i s) :
    Flow.eval (truth v) (upToFlow v k usual step work body rest) x =
      steps step n s >>= fun s => Flow.eval (truth v) rest (bound x .list ⟨k,s⟩) := by
  unfold upToFlow
  rw [Flow.eval_rounds (truth v) (fun s (_ : Unit) => (⟨k,s⟩ : Val (Kind.type v)))
    (fun i s => if i < n then step i s else pure s) _ _ _ _ _ _ s (by funext _; exact hs),steps_upTo step usual,bind_assoc]
  · refine bind_congr fun s => ?_
    simp only [Flow.eval_bind,Step.binary,Function.comp_def,get_two_first,get_two_second,onto,hc,reduceCtorEq,↓reduceIte,
      Val.as_mk,pure_bind,map_eq_pure_bind,bind_assoc]
    refine bind_congr fun s => ?_
    congr 1
    funext w
    unfold bound
    split
    · rfl
    · rename_i h; simp [h]
  · intro i s
    simp only [Flow.eval_bind,Step.unary,Function.comp_def,get_one,hc,Sum.elim_inr,Val.as_mk,pure_bind,map_eq_pure_bind]
    rw [Flow.eval_choose _ _ _ _ _ _ _ (decide (i.val < n)) (by simp [bound,truth])]
    by_cases more : i.val < n
    · simp only [more,decide_true,↓reduceIte]
      rw [each i.val s _ (by simp [bound]) (by simp [bound])]
      simp only [map_eq_pure_bind,bind_assoc,pure_bind]
      rfl
    · simp only [more,decide_false,Bool.false_eq_true,↓reduceIte]
      rw [idle_eval v k s _ _ (by simp [bound])]
      rfl

/-- One item more on the list. -/
def pushed {a : Item} (xs : Item.type (.list a) × Reader) (x : a.type × Reader) : V (Item.type (.list a) × Reader) :=
  pure (xs.1.push x.1,x.2)

/-- Run an item's graph on the list so far, then append the item. -/
def appendFlow (a : Item) (item : Flow (Kind.type v) PartWire Unit) : Flow (Kind.type v) PartWire Unit :=
  Flow.sub item (fun _ => .list) (onto .got) <|
  Flow.bind .list (.binary "append" (.part (.list a)) (.part a) (.part (.list a)) pushed) #v[.list,.got] <|
  .ret fun _ => .list

/-- The steps of a layout's graph. -/
def Layout.work : {a : Item} → Layout a → Nat
  | _, .read _ => 1
  | _, .both x y => x.work + y.work + 1
  | _, .option _ _ => 3
  | _, .list total short _ item => 1 + ((List.finRange (total - short)).map fun i => (item i.val).work + 1).sum
  | _, .upTo usual _ _ item => 4 + usual*(item.work + 2)
  | _, .blob => 2
  | _, .given _ => 1
  | _, .as _ _ x => x.work + 1

/-- The graph of a layout. It reads the reader on its one wire, which holds
    an item of kind s before it. -/
def Layout.flow : {a : Item} → Layout a → (s : Item) → Flow (Kind.type v) PartWire Unit
  | a, .read r, s =>
    Flow.bind .got (.unary r.name (.part s) (.part a) fun x => r.run.run x.2) #v[.from_] <|
    .ret fun _ => .got
  | _, .both (a := a) (b := b) x y, s =>
    Flow.sub (x.flow s) (fun _ => .from_) (onto .first) <|
    Flow.sub (y.flow a) (fun _ => .first) (onto .second) <|
    Flow.bind .got (.binary "both" (.part a) (.part b) (.part (.both a b)) fun x y => pure ((x.1,y.1),y.2))
      #v[.first,.second] <|
    .ret fun _ => .got
  | _, .option (a := a) tag r, s =>
    Flow.bind .first (.unary tag.name (.part s) (.part .bit) fun x => tag.run.run x.2) #v[.from_] <|
    Flow.bind .bit (.unary "present" (.part .bit) .bit fun x => pure x.1) #v[.first] <|
    Flow.choose .got .bit
      (Flow.bind .got (.unary r.name (.part .bit) (.part (.option a)) fun x => (some <$> r.run).run x.2) #v[.first] <|
        .ret fun _ => .got)
      (Flow.bind .got (.unary "absent" (.part .bit) (.part (.option a)) fun x => pure (none,x.2)) #v[.first] <|
        .ret fun _ => .got) <|
    .ret fun _ => .got
  | _, .list (a := a) total short what item, s =>
    Flow.bind .list (.unary "length" (.part s) (.part (.list a)) fun x =>
      (do lengthIs total short what; return #[] : M (Array a.type)).run x.2) #v[.from_] <|
    Flow.rounds (S := Unit) (n := total - short)
      (fun i => appendFlow v a ((item i.val).flow (.list a)))
      (fun | .list => .inl () | w => .inr w) (fun _ => .list) (onto .list) <|
    .ret fun _ => .list
  | _, .upTo (a := a) usual least what item, s =>
    Flow.bind .first (.unary "length" (.part s) (.part .number) fun x => (lengthUpTo least what).run x.2) #v[.from_] <|
    Flow.bind .count (.unary "count" (.part .number) .index fun x => pure x.1) #v[.first] <|
    Flow.bind .list (.unary "no items" (.part .number) (.part (.list a)) fun x => pure (#[],x.2)) #v[.first] <|
    upToFlow v (.part (.list a)) usual (fun _ xs => (oneMore item.run xs.1).run xs.2) (item.work + 1)
      (fun _ => appendFlow v a (item.flow (.list a))) <|
    .ret fun _ => .list
  | _, .blob, s =>
    Flow.bind .first (.unary "length" (.part s) (.part .word64) fun x => Reader.u64.run x.2) #v[.from_] <|
    Flow.bind .got (.unary "read that many bytes" (.part .word64) (.part .bytes) fun x => (Reader.bytes x.1.toNat).run x.2)
      #v[.first] <|
    .ret fun _ => .got
  | a, .given y, s =>
    Flow.bind .got (.unary "given" (.part s) (.part a) fun x => pure (y,x.2)) #v[.from_] <|
    .ret fun _ => .got
  | b, .as (a := a) name f x, s =>
    Flow.sub (x.flow s) (fun _ => .from_) (onto .first) <|
    Flow.bind .got (.unary name (.part a) (.part b) fun x => pure (f x.1,x.2)) #v[.first] <|
    .ret fun _ => .got

/-- An item and its place on the list, given the item's own graph. -/
theorem append_eval {a : Item} (item : Layout a)
    (ih : ∀ (s : Item) (z : s.type × Reader) (x : PartWire → Val (Kind.type v)), x .from_ = ⟨.part s,z⟩ →
      Flow.eval (truth v) (item.flow v s) x = (fun y _ => (⟨.part a,y⟩ : Val (Kind.type v))) <$> item.run.run z.2)
    (xs : Item.type (.list a) × Reader) (y : PartWire → Val (Kind.type v)) (h : y .list = ⟨.part (.list a),xs⟩) :
    Flow.eval (truth v) (appendFlow v a (item.flow v (.list a))) y = (fun s _ => ⟨.part (.list a),s⟩) <$> (oneMore item.run xs.1).run xs.2 := by
  rw [appendFlow,Flow.eval_sub,ih (.list a) xs _ (by exact h)]
  evaluate [onto,h,pushed,oneMore,StateT.run_bind,StateT.run_pure]
  rfl

/-- A layout's graph evaluates to its reader. -/
theorem Layout.flow_eval {a : Item} (l : Layout a) (s : Item) (z : s.type × Reader) (x : PartWire → Val (Kind.type v))
    (hx : x .from_ = ⟨.part s,z⟩) :
    Flow.eval (truth v) (l.flow v s) x = (fun y _ => (⟨.part a,y⟩ : Val (Kind.type v))) <$> l.run.run z.2 := by
  induction l generalizing s z x with
  | read r => evaluate [Layout.flow,Layout.run,hx]; rfl
  | given y => evaluate [Layout.flow,Layout.run,hx,StateT.run_pure]; rfl
  | blob => evaluate [Layout.flow,Layout.run,hx,StateT.run_bind]; rfl
  | both p q ihp ihq =>
    unfold Layout.flow Layout.run
    rw [Flow.eval_sub,ihp s z _ (by exact hx)]
    simp only [map_eq_pure_bind,bind_assoc,pure_bind,StateT.run_bind]
    refine bind_congr fun p => ?_
    rw [Flow.eval_sub,ihq _ p _ (by rfl)]
    evaluate [onto,StateT.run_pure]
    rfl
  | as name f p ih =>
    unfold Layout.flow Layout.run
    rw [Flow.eval_sub,ih s z _ (by exact hx)]
    evaluate [onto,StateT.run_bind,StateT.run_pure]
    rfl
  | option tag r =>
    unfold Layout.flow Layout.run
    evaluate [hx,StateT.run_bind]
    refine bind_congr fun t => ?_
    rw [Flow.eval_choose _ _ _ _ _ _ _ t.1 (by rfl)]
    cases t.1 <;> evaluate [Bool.false_eq_true,ok_bind,StateT.run_bind,StateT.run_pure] <;> rfl
  | list total short what item ih =>
    unfold Layout.flow Layout.run
    evaluate [hx,StateT.run_bind,StateT.run_pure,steps_run]
    refine bind_congr fun n => ?_
    rw [Flow.eval_rounds (truth v) (fun s (_ : Unit) => (⟨.part (.list _),s⟩ : Val (Kind.type v)))
      (fun i (p : _ × Reader) => (oneMore (item i).run p.1).run p.2) _ _ _ _ _ _ (#[],n.2) (by rfl)
      (fun i s => append_eval v (item i.val) (ih i.val) s _ (by rfl))]
    evaluate [onto]
    rfl
  | upTo usual least what item ih =>
    rw [Layout.flow,Layout.run]
    evaluate [hx,StateT.run_bind,steps_run]
    refine bind_congr fun n => ?_
    rw [upToFlow_eval v (.part (.list _)) usual (fun _ xs => (oneMore item.run xs.1).run xs.2) _ _ _ n.1 (#[],n.2) _
      (by rfl) (by rfl) fun _ s y h _ => append_eval v item ih s y h]
    evaluate []
    rfl

theorem idle_work (k : Kind) (w : Nat) : workOf (idle v k w) = w ∧ Even (idle v k w) := by
  induction w with
  | zero => exact ⟨rfl,trivial⟩
  | succ w ih => exact ⟨by rw [idle,work_bind,ih.1,Nat.add_comm],by rw [idle,even_bind]; exact ih.2⟩

theorem upToFlow_work (k : Kind) (usual : Nat) (step : Nat → Kind.type v k → V (Kind.type v k)) (work : Nat)
    (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit)
    (each : ∀ i, workOf (body i) = work ∧ Even (body i)) :
    workOf (upToFlow v k usual step work body rest) = 1 + usual*(work + 1) + workOf rest ∧
      (Even (upToFlow v k usual step work body rest) ↔ Even rest) := by
  constructor
  · simp only [upToFlow,work_rounds,work_bind,work_choose,work_ret,(idle_work v _ _).1,(each _).1,Nat.max_self,
      work_same _ _ fun _ => rfl]
    simp only [Nat.add_zero,Nat.add_comm 1 work]
    omega
  · simp only [upToFlow,even_rounds,even_bind,even_choose,even_ret,idle_work,(each _).1,(each _).2,implies_true,and_self,
      true_and]

/-- A layout's graph runs as many steps as the layout says, whatever the file. -/
theorem Layout.flow_work {a : Item} (l : Layout a) (s : Item) : workOf (l.flow v s) = l.work ∧ Even (l.flow v s) := by
  induction l generalizing s with
  | read | given | blob => simp [Layout.flow,Layout.work,work_bind,work_ret,even_bind,even_ret]
  | both x y ihx ihy =>
    simp only [Layout.flow,Layout.work,work_sub,work_bind,work_ret,even_sub,even_bind,even_ret,ihx,ihy,and_self,and_true]
    omega
  | as name f x ih =>
    simp only [Layout.flow,Layout.work,work_sub,work_bind,work_ret,even_sub,even_bind,even_ret,ih,and_self]
  | option tag r => simp [Layout.flow,Layout.work,work_bind,work_choose,work_ret,even_bind,even_choose,even_ret]
  | list total short what item ih =>
    simp only [Layout.flow,appendFlow,Layout.work,work_sub,work_bind,work_ret,work_rounds,even_rounds,even_sub,even_bind,even_ret,ih,
      implies_true,and_self,Nat.add_zero]
  | @upTo a usual least what item ih =>
    have := upToFlow_work v (.part (.list a)) usual (fun _ xs => (oneMore item.run xs.1).run xs.2) (item.work + 1)
      (fun _ => appendFlow v a (item.flow v (.list a))) (.ret fun _ => .list) fun _ => by
          simp only [appendFlow,work_sub,work_bind,work_ret,even_sub,even_bind,even_ret,ih,and_self]
    simp only [Layout.flow,Layout.work,work_bind,even_bind,this,work_ret,even_ret,and_true,
      Nat.add_assoc,Nat.reduceAdd]
    omega

/-- The wires of a proof file's decoding. -/
inductive FileWire where
  | file | part | proof
  deriving DecidableEq

/-- Decode a proof file: its layout from the first byte, then the end. -/
def decodeFlow (sh : Shape) : Flow (Kind.type v) FileWire Unit :=
  Flow.bind .part (.unary "open file" .bytes (.part .unit) fun (b : ByteArray) => pure ((),⟨b,0⟩)) #v[.file] <|
  Flow.sub ((v.layout sh).flow v .unit) (fun _ => .part) (onto .part) <|
  Flow.bind .proof (.binary "end of file" .bytes (.part v.item) .proof fun (b : ByteArray) x => v.finish b x.1 x.2.pos)
    #v[.file,.part] <|
  .ret fun _ => .proof

theorem decode_flow (sh : Shape) (file : ByteArray) (x : FileWire → Val (Kind.type v)) (h : x .file = ⟨.bytes,file⟩) :
    Flow.eval (truth v) (decodeFlow v sh) x = (fun p _ => (⟨.proof,p⟩ : Val (Kind.type v))) <$> v.decode sh file := by
  evaluate [decodeFlow,Variant.decode,h]
  rw [Flow.eval_sub,Layout.flow_eval v (v.layout sh) .unit ((),⟨file,0⟩) _ (by rfl)]
  evaluate [onto,h]
  rfl

def decodeWork (sh : Shape) : Nat := (v.layout sh).work + 2

theorem decode_work (sh : Shape) : workOf (decodeFlow v sh) = decodeWork v sh ∧ Even (decodeFlow v sh) := by
  simp only [decodeFlow,decodeWork,work_bind,work_sub,work_ret,even_bind,even_sub,even_ret,Layout.flow_work,and_self,and_true]
  omega

end Verity.Flock.Argument.Verifier
