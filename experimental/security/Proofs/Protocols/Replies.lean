module

public import security.Properties.Slots
public import security.Proofs.Protocols.Normalize

/-! From an implementation of one operation to total replies of an
    arbitrary normalized graph. No commitment or outer proof is involved. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds
open Verity
universe u
variable {I : Inputs} {p v : Party} {X Y Z S O : Type} {n : Nat} {Op : Nat → Type u}

open Dataflow in
/-- Encoding replies preserves the order, arity and owner of the operations
    in the graph. Whether a particular execution reaches them can change. -/
theorem Protocol.lower_turns {R : Type}
    (g : Protocol I X Y (.publicCoin p v R)) (finish : R → Option Message → Option Message) :
    (g.mapActions (Protocol.Op.lower finish)).actions.map (fun a => (a.1, a.2.party)) =
    g.actions.map (fun a => (a.1, a.2.party)) := by
  rw [mapActions_eq_expand, actions_implement]
  simp only [atom, actions_action, actions_ret]
  induction g.actions with
  | nil => rfl
  | cons a rest ih =>
    obtain ⟨n, op⟩ := a
    cases op <;> simp only [List.flatMap_cons, List.singleton_append, List.map_cons, ih] <;> rfl

namespace Recursion.Slots
open Normalized
variable {supply : Supply I}

theorem TotalReplies.ret (refs : Y → X) :
    TotalReplies supply (Dataflow.ret (Op := Instruction (Protocol.Op I (.publicCoin p v)) WireFn) refs) := by
  simp [TotalReplies,Dataflow.actions,Dataflow.operations]

theorem TotalReplies.action {op : Protocol.Op I (.publicCoin p v) n} {rest : Protocol I (X ⊕ Unit) Y (.publicCoin p v)}
    (args : Fin n → X) (reply : TotalReply supply op) (next : TotalReplies supply rest) :
    TotalReplies supply (.letOp (.action op) args rest) := by
  simpa only [TotalReplies,Dataflow.actions_action,List.forall_mem_cons] using And.intro reply next

theorem TotalReplies.compute {K : Type} (f : WireFn n K) (args : Fin n → X)
    {rest : Protocol I (X ⊕ K) Y (.publicCoin p v)} (next : TotalReplies supply rest) :
    TotalReplies supply (.letOp (.compute f) args rest) := next

theorem TotalReplies.rewire {g : Protocol I X Y (.publicCoin p v)} (h : TotalReplies supply g) (f : X → Z) :
    TotalReplies supply (g.rewire f) := by
  simpa only [TotalReplies,Dataflow.actions_rewire] using h

theorem TotalReplies.comp_withInput {g : Protocol I X Y (.publicCoin p v)} {h : Protocol I (X ⊕ Y) Z (.publicCoin p v)}
    (left : TotalReplies supply g) (right : TotalReplies supply h) :
    TotalReplies supply (h.comp g.withInput) := by
  simpa only [TotalReplies,Dataflow.actions_comp,Dataflow.actions_withInput,List.forall_mem_append] using And.intro left right

theorem TotalReplies.comp {g : Protocol I X Y (.publicCoin p v)} {h : Protocol I Y Z (.publicCoin p v)}
    (left : TotalReplies supply g) (right : TotalReplies supply h) :
    TotalReplies supply (h.comp g) := by
  simpa only [TotalReplies,Dataflow.actions_comp,List.forall_mem_append] using And.intro left right

theorem TotalReplies.cond {t e : Protocol I X (Fin n) (.publicCoin p v)}
    {rest : Protocol I (X ⊕ Fin n) Y (.publicCoin p v)} (b : X) (yes : TotalReplies supply t)
    (no : TotalReplies supply e) (next : TotalReplies supply rest) :
    TotalReplies supply (.cond b t e rest) := by
  simpa only [TotalReplies,Dataflow.actions_cond,List.forall_mem_append] using And.intro (And.intro yes no) next

theorem TotalReplies.loop {body : Fin n → Protocol I (S ⊕ X) (S ⊕ Y) (.publicCoin p v)}
    {rest : Protocol I (Z ⊕ Dataflow.Batch S n Y) O (.publicCoin p v)}
    (args : Dataflow.Batch S n X → Z) (each : ∀ i, TotalReplies supply (body i))
    (next : TotalReplies supply rest) : TotalReplies supply (.loop body args rest) := by
  intro a ha
  rw [Dataflow.actions_loop,List.mem_append,List.mem_flatMap] at ha
  rcases ha with ⟨i,_,hi⟩ | last
  · exact each i a hi
  · exact next a last

theorem TotalReplies.scan {body : Fin n → Protocol I (S ⊕ X) (S ⊕ Y) (.publicCoin p v)}
    (each : ∀ i, TotalReplies supply (body i)) :
    TotalReplies supply (Dataflow.scan body) :=
  .loop id each (by simp [TotalReplies,Dataflow.actions,Dataflow.operations])

theorem TotalReplies.map {body : Fin n → Protocol I X Y (.publicCoin p v)}
    (each : ∀ i, TotalReplies supply (body i)) :
    TotalReplies supply (Dataflow.mapIndexed body) := by
  intro a ha
  simp only [Dataflow.mapIndexed,Dataflow.scan,Dataflow.actions_comp,
    Dataflow.actions_rewire,Dataflow.actions_loop,Dataflow.actions_ret,List.append_nil,List.mem_flatMap] at ha
  obtain ⟨i,_,hi⟩ := ha
  exact each i a hi

theorem TotalReplies.expand (rule : ∀ {k}, Op k → Protocol I (Fin k) Unit (.publicCoin p v))
    (g : Dataflow (Instruction Op WireFn) X Y)
    (localRule : ∀ a ∈ g.actions, TotalReplies supply (rule a.2)) :
    TotalReplies supply (g.expand (Dataflow.implement rule)) := by
  intro a ha
  rw [Dataflow.actions_implement,List.mem_flatMap] at ha
  obtain ⟨op,mem,h⟩ := ha
  exact localRule op mem a h

theorem TotalReplies.challenged (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message)
    (available : ∀ k, supply k send = some ()) :
    TotalReplies supply (Protocol.challenged challenge send width f) := by
  intro a ha
  simp [Protocol.challenged,Dataflow.actions,Dataflow.operations,Dataflow.action?] at ha
  rcases ha with rfl | rfl | rfl
  · trivial
  · intro k args
    simp [available,Message.sized]
    split <;> simp_all
  · trivial

/-- A suffix owes totality only after a complete reachable prefix, for
    the same private input and tape. Every challenge string is allowed. -/
theorem Total.append_iff (left right : Layout I p v) (k : Nat) (xs : List Message) :
    Total supply (left ++ right) k xs ↔ Total supply left k xs ∧
      ∀ ys, Reaches supply left k xs ys → Total supply right (k + depth left) ys := by
  induction left generalizing k xs with
  | nil =>
    simp only [List.nil_append,Total,depth,List.countP_nil,Nat.add_zero,true_and]
    exact ⟨fun h _ eq => by cases eq; exact h,fun h => h _ .done⟩
  | cons slot ss ih =>
    rw [List.cons_append]
    cases slot with
    | reply w req active f =>
      rw [Total,Total]
      have len : k + depth (.reply w req active f :: ss) = (k+1) + depth ss := by
        simp [depth,Slot.challenge?]; omega
      rw [len]
      constructor
      · rintro ⟨m,eq,tail⟩
        obtain ⟨total,next⟩ := (ih _ _).mp tail
        refine ⟨⟨m,eq,total⟩,fun ys h => ?_⟩
        cases h with
        | reply good pre => rw [eq] at good; cases good; exact next ys pre
      · rintro ⟨⟨m,eq,total⟩,next⟩
        exact ⟨m,eq,(ih _ _).mpr ⟨total,fun ys h => next ys (.reply eq h)⟩⟩
    | challenge slot active =>
      rw [Total,Total,show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.challenge?]]
      constructor
      · intro all
        refine ⟨fun m => ((ih _ _).mp (all m)).1,fun ys h => ?_⟩
        cases h with
        | challenge pre => exact ((ih _ _).mp (all _)).2 ys pre
      · rintro ⟨total,next⟩ m
        exact (ih _ _).mpr ⟨total m,fun ys h => next ys (.challenge h)⟩

/-- Keep the script, private tape and actual boundary history together.
    A failed prefix skips every challenge in the suffix. A completed
    prefix hands the suffix the same history for every choice of suffix. -/
theorem stopAt_append (supply : Supply I) (cs : Nat → Option Message)
    (left : Layout I p v) (j k : Nat) (xs : List Message) :
    match stopAt supply cs left j k xs with
    | some count => ∀ right, stopAt supply cs (left ++ right) j k xs = some (count + skips right)
    | none => ∃ ys, Reaches supply left k xs ys ∧ ∀ right,
        stopAt supply cs (left ++ right) j k xs =
          stopAt supply cs right (j + skips left) (k + depth left) ys := by
  induction left generalizing j k xs with
  | nil => exact ⟨xs,.done,fun _ => rfl⟩
  | cons slot ss ih =>
    cases slot with
    | reply w req active f =>
      rw [stopAt]
      cases h : answer supply k w req active f xs with
      | none =>
        intro right
        simp [stopAt,h,skips]
      | some m =>
        have tail := ih j (k+1) (xs ++ [m])
        simp only [List.cons_append,stopAt,h]
        split at tail
        · exact tail
        · obtain ⟨ys,pre,next⟩ := tail
          refine ⟨ys,.reply h pre,fun right => ?_⟩
          rw [next]
          simp [depth,skips,Slot.challenge?]
          congr 1 <;> omega
    | challenge slot active =>
      rw [stopAt]
      cases h : cs j with
      | none =>
        intro right
        simp [stopAt,h,skips]
      | some m =>
        have tail := ih (j+1) k (xs ++ [m])
        simp only [List.cons_append,stopAt,h]
        split at tail
        · exact tail
        · obtain ⟨ys,pre,next⟩ := tail
          refine ⟨ys,.challenge pre,fun right => ?_⟩
          rw [next]
          simp [depth,skips,Slot.challenge?]
          congr 1 <;> omega

open Normalize (Wire Build perform compute choose)
open Dataflow (iterateM Batch)

private def Good (supply : Supply I) (ss : Layout I p v) : Prop :=
  ∀ s ∈ ss, ∀ k xs, match s with
    | .reply w req active f => ∃ m, answer supply k w req active f xs = some m
    | .challenge .. => True

private def Preserves (supply : Supply I) (f : Build I p v X) : Prop :=
  ∀ active a, Good supply a.slots → Good supply (f active a).2.slots

private theorem keep_bind {f : Build I p v X} {g : X → Build I p v Y}
    (pre : Preserves supply f) (post : ∀ x, Preserves supply (g x)) :
    Preserves supply (f >>= g) :=
  fun active a h => post _ active _ (pre active a h)

private theorem keep_loop {f : Fin n → (S ⊕ X → Wire) → Build I p v (S ⊕ Y → Wire)}
    (each : ∀ i x, Preserves supply (f i x)) (x : Batch S n X → Wire) :
    Preserves supply (iterateM f x) := by
  induction n with
  | zero => rw [iterateM]; exact fun _ _ h => h
  | succ n ih =>
    rw [iterateM]
    exact keep_bind (each _ _) fun _ =>
      keep_bind (ih (fun i => each i.succ) _) fun _ _ _ h => h

private theorem keep_op {m : Nat} (op : Protocol.Op I (.publicCoin p v) m) (x : Fin m → Wire)
    (good : TotalReply supply op) : Preserves supply (perform none op x) := by
  intro active a h
  cases op with
  | compute => exact h
  | challenge slot =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | mem
    · exact fun _ _ => True.intro
    · exact h s mem
  | reply w req f =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | mem
    · intro k xs
      simp only [answer]
      split
      · exact good k (fun i => x i xs)
      · exact ⟨_,rfl⟩
    · exact h s mem

private theorem keep (g : Protocol I X Y (.publicCoin p v)) (all : TotalReplies supply g) (x : X → Wire) :
    Preserves supply (g.foldActions (m := Build I p v) (perform none) (compute none) (fun _ => choose) x) := by
  induction g with
  | ret => rw [Verity.Dataflow.foldActions_ret]; exact fun _ _ h => h
  | letOp instr args rest ih =>
    cases instr with
    | action op =>
      simp only [TotalReplies,Dataflow.actions_action,List.forall_mem_cons] at all
      rw [Verity.Dataflow.foldActions_action]
      exact keep_bind (keep_op op _ all.1) fun _ => ih all.2 _
    | compute f =>
      rw [Verity.Dataflow.foldActions_compute]
      exact keep_bind (fun _ _ h => h) fun _ => ih all _
  | cond b t e rest it ie ih =>
    simp only [TotalReplies,Dataflow.actions_cond,List.forall_mem_append] at all
    rw [Verity.Dataflow.foldActions_cond]
    apply keep_bind _ (fun _ => ih all.2 _)
    intro active a h
    unfold choose
    exact ie all.1.2 x _ _ (it all.1.1 x _ _ h)
  | loop body args rest ib ih =>
    simp only [TotalReplies,Dataflow.actions_loop,List.forall_mem_append] at all
    rw [Verity.Dataflow.foldActions_loop]
    refine keep_bind (keep_loop (fun i y => ib i ?_ y) _) (fun _ => ih all.2 _)
    exact fun a h => all.1 a (List.mem_flatMap.mpr ⟨i,by simp,h⟩)

private theorem good_total {ss : Layout I p v} (h : Good supply ss) (k : Nat) (xs : List Message) :
    Total supply ss k xs := by
  induction ss generalizing k xs with
  | nil => trivial
  | cons s ss ih =>
    rw [Good,List.forall_mem_cons] at h
    cases s with
    | challenge => exact fun _ => ih h.2 _ _
    | reply =>
      obtain ⟨m,ok⟩ := h.1 k xs
      exact ⟨m,ok,ih h.2 _ _⟩

/-- The local, wire-independent rule implies the reached-history rule
    for every normalized two-party interaction. -/
theorem TotalReplies.normalize {g : Protocol I (Fin n) Unit (.publicCoin p v)}
    (h : TotalReplies supply g) (inputs : Fin n → Message) :
    Total supply (Rounds.Normalize.schedule g).slots 0 (List.ofFn inputs) := by
  apply good_total
  have ok := keep g h (fun i xs => xs[i.val]?.getD []) (fun _ => true) {next := n}
    (by simp [Good])
  intro s hs
  exact ok s (List.mem_reverse.mp hs)

end Recursion.Slots
end Rounds
