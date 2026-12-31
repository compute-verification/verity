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

open Dataflow.Program in
/-- Encoding replies preserves the order, arity and owner of the operations
    in the graph. Whether a particular execution reaches them can change. -/
theorem Protocol.lower_turns {R : Type}
    (g : Protocol (Send I p v R) X Y) (finish : R → Option Message → Option Message) :
    (g.mapActions (Send.lower finish)).actions.map (fun a => (a.1, a.2.party)) =
    g.actions.map (fun a => (a.1, a.2.party)) := by
  rw [mapActions_eq_expand, actions_implement]
  have single {k} (op : Local I k) :
      (Dataflow.Program.prim (Tag := Empty)
        (.action op : Instruction (Local I) WireFn (Fin k) Unit)).actions = [⟨k,op⟩] := rfl
  simp only [single]
  induction g.actions with
  | nil => rfl
  | cons a rest ih =>
    obtain ⟨n, op⟩ := a
    cases op <;> simp only [List.flatMap_cons, List.singleton_append, List.map_cons, ih] <;> rfl

namespace Recursion.Slots
open Normalized
variable {supply : Supply I}

theorem TotalReplies.ret (refs : Y → X) :
    TotalReplies supply (Dataflow.Program.ret (G := Instruction (Send I p v) WireFn) refs) := by
  simp [TotalReplies,Dataflow.Program.actions,Dataflow.Program.operations]

theorem TotalReplies.action {op : Send I p v Nat n} {rest : Protocol (Send I p v) (X ⊕ Unit) Y}
    (args : Fin n → X) (reply : TotalReply supply op) (next : TotalReplies supply rest) :
    TotalReplies supply (.letOp (.action op) args rest) := by
  simpa only [TotalReplies,Dataflow.Program.actions_action,List.forall_mem_cons] using And.intro reply next

theorem TotalReplies.compute {K : Type} (f : WireFn n K) (args : Fin n → X)
    {rest : Protocol (Send I p v) (X ⊕ K) Y} (next : TotalReplies supply rest) :
    TotalReplies supply (.letOp (.compute f) args rest) := next

theorem TotalReplies.rewire {g : Protocol (Send I p v) X Y} (h : TotalReplies supply g) (f : X → Z) :
    TotalReplies supply (g.rewire f) := by
  simpa only [TotalReplies,Dataflow.Program.actions_rewire] using h

theorem TotalReplies.comp_withInput {g : Protocol (Send I p v) X Y} {h : Protocol (Send I p v) (X ⊕ Y) Z}
    (left : TotalReplies supply g) (right : TotalReplies supply h) :
    TotalReplies supply (h.comp g.withInput) := by
  simpa only [TotalReplies,Dataflow.Program.actions_comp,Dataflow.Program.actions_withInput,List.forall_mem_append] using And.intro left right

theorem TotalReplies.comp {g : Protocol (Send I p v) X Y} {h : Protocol (Send I p v) Y Z}
    (left : TotalReplies supply g) (right : TotalReplies supply h) :
    TotalReplies supply (h.comp g) := by
  simpa only [TotalReplies,Dataflow.Program.actions_comp,List.forall_mem_append] using And.intro left right

theorem TotalReplies.cond {t e : Protocol (Send I p v) X (Fin n)}
    {rest : Protocol (Send I p v) (X ⊕ Fin n) Y} (b : X) (yes : TotalReplies supply t)
    (no : TotalReplies supply e) (next : TotalReplies supply rest) :
    TotalReplies supply (.cond b t e rest) := by
  simpa only [TotalReplies,Dataflow.Program.actions_cond,List.forall_mem_append] using And.intro (And.intro yes no) next

theorem TotalReplies.scanIndexed {body : Fin n → Protocol (Send I p v) (S ⊕ X) (S ⊕ Y)}
    (each : ∀ i, TotalReplies supply (body i)) :
    TotalReplies supply (Dataflow.Program.scanIndexed body) := by
  intro a ha
  rw [Dataflow.Program.actions_scanIndexed, List.mem_flatMap] at ha
  obtain ⟨i,_,ha⟩ := ha
  exact each i a ha

theorem TotalReplies.map {body : Fin n → Protocol (Send I p v) X Y}
    (each : ∀ i, TotalReplies supply (body i)) :
    TotalReplies supply (Dataflow.Program.mapIndexed body) := by
  intro a ha
  simp only [Dataflow.Program.mapIndexed,Dataflow.Program.actions_comp,
    Dataflow.Program.actions_rewire,Dataflow.Program.actions_scanIndexed,Dataflow.Program.actions_ret,List.append_nil,List.mem_flatMap] at ha
  obtain ⟨i,_,hi⟩ := ha
  exact each i a hi

theorem TotalReplies.expand (rule : ∀ {k}, Op k → Protocol (Send I p v) (Fin k) Unit)
    (g : Dataflow.Program (Instruction Op WireFn) Empty X Y)
    (localRule : ∀ a ∈ g.actions, TotalReplies supply (rule a.2)) :
    TotalReplies supply (g.expand (Dataflow.Program.implement rule)) := by
  intro a ha
  rw [Dataflow.Program.actions_implement,List.mem_flatMap] at ha
  obtain ⟨op,mem,h⟩ := ha
  exact localRule op mem a h

theorem TotalReplies.challenged (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message)
    (available : ∀ k, supply k send = some ()) :
    TotalReplies supply (Protocol.challenged challenge send width f) := by
  intro a ha
  simp [Protocol.challenged,Dataflow.Program.cond,Dataflow.Program.letOp,Dataflow.Program.actions,Dataflow.Program.operations,Dataflow.Program.action?] at ha
  rcases ha with rfl | rfl
  · trivial
  · intro k args
    simp [available,Message.sized]
    split <;> simp_all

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

private theorem keep_op {m : Nat} (op : Send I p v Nat m) (x : Fin m → Wire)
    (good : TotalReply supply op) : Preserves supply (perform op x) := by
  intro active a h
  cases op with
  | challenge slot _ =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | mem
    · exact fun _ _ => True.intro
    · exact h s mem
  | reply w req _ f =>
    intro s hs
    rcases List.mem_cons.mp hs with rfl | mem
    · intro k xs
      simp only [answer]
      split
      · exact good k (fun i => x i xs)
      · exact ⟨_,rfl⟩
    · exact h s mem

private theorem keep (g : Protocol (Send I p v) X Y) (all : TotalReplies supply g) (x : X → Wire) :
    Preserves supply (g.foldActions (m := Build I p v) perform (compute none) (fun _ => choose) x) := by
  induction g using Dataflow.Program.inductionScan with
  | ret => exact fun _ _ h => h
  | prim op =>
    cases op with
    | action op =>
      exact keep_bind (keep_op op _ (all ⟨_,op⟩ (by simp [Dataflow.Program.actions,
        Dataflow.Program.operations,Dataflow.Program.action?]))) fun _ _ _ h => h
    | compute f => exact fun _ _ h => h
  | seq g a rest fst snd =>
    simp only [TotalReplies,Dataflow.Program.actions_let,List.forall_mem_append] at all
    rw [Dataflow.Program.foldActions_let]
    exact keep_bind (fst all.1 _) fun _ => snd all.2 _
  | branch b t e it ie =>
    simp only [TotalReplies,Dataflow.Program.actions_branch,List.forall_mem_append] at all
    rw [Dataflow.Program.foldActions_branch]
    intro active a h
    unfold choose
    exact ie all.2 x _ _ (it all.1 x _ _ h)
  | scan n p ih =>
    rw [Dataflow.Program.foldActions_scan]
    exact ih (by simpa only [TotalReplies, Dataflow.Program.actions_scan] using all) x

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
theorem TotalReplies.normalize {g : Protocol (Send I p v) (Fin n) Unit}
    (h : TotalReplies supply g) (inputs : Fin n → Message) :
    Total supply (Rounds.Normalize.schedule g).slots 0 (List.ofFn inputs) := by
  apply good_total
  have ok := keep g h (fun i xs => xs[i.val]?.getD []) (fun _ => true) {next := n}
    (by simp [Good])
  intro s hs
  exact ok s (List.mem_reverse.mp hs)

end Recursion.Slots
end Rounds
