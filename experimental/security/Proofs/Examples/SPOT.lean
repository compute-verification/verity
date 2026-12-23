import verity.circuits.Repeat
import security.Proofs.Protocols.SPOTSoundness
import security.Proofs.Protocols.Subset
import security.Proofs.Examples.Boolean

namespace Verity.Example.SPOT
open Binary Security

-- x ↦ x XOR x ↦ 0. Only the last bit is a circuit output.
private abbrev d : CircuitDescription Op where
  size := 3
  gate
    | ⟨0,_⟩ => .input
    | ⟨1,_⟩ => .apply .add (fun _ => 0)
    | ⟨2,_⟩ => .apply .add (fun _ => 1)
  outputCount := 1
  output _ := 2

private def block (lastOnly : Bool) (g : Fin 3) := lastOnly = false ∨ g = 2
private def io (g : Fin 3) := some (g == 1)

/-- The two overlapping blocks pass separately. The middle bit is internal
    to the whole circuit, but is a claimed input of the last operation. -/
theorem overlap :
    (∀ b, LocallyCorrect d eval io (block b)) ∧
    ¬Sampled id (fun b t => ∀ g, d.boundary (block b) g → io g = some (t g))
      (fun b t => ∀ g, block b g → d.correctAt eval t g) := by
  constructor
  · rintro (_|_)
    · refine ⟨fun _ => false,?_,?_⟩
      · intro g edge
        by_cases h : g = (1 : Fin 3)
        · subst g
          rcases edge with (⟨_,h⟩ | ⟨h,_⟩) | ⟨_,⟨i,h⟩ | ⟨k,h,_⟩⟩
          · exact absurd h (by decide)
          · exact absurd (.inl rfl) h
          · exact absurd h (by change (2 : Fin 3) ≠ 1; decide)
          · exact absurd (.inl rfl) h
        · change some ((_ : Fin 3) == 1) = some false
          exact congrArg some (beq_eq_false_iff_ne.mpr h)
      · intro g _
        match g with
        | ⟨0,_⟩ => trivial
        | ⟨1,_⟩ | ⟨2,_⟩ => rfl
    · refine ⟨fun g => g == (1 : Fin 3), fun _ _ => rfl, ?_⟩
      rintro g (h|rfl)
      · contradiction
      · rfl
  · rintro ⟨t,h⟩
    have a := (h false).2 (1 : Fin 3) (.inl rfl)
    have b := (h true).1 (1 : Fin 3)
      (.inl (.inr ⟨by unfold block; decide, (2 : Fin 3), .inr rfl, by change (1 : Fin 3) ∈ [1,1]; decide⟩))
    change t (1 : Fin 3) = (t (0 : Fin 3) ^^ t (0 : Fin 3)) at a
    change some true = some (t (1 : Fin 3)) at b
    cases e : t (0 : Fin 3) <;> simp [e] at a <;> simp [a] at b

/-- Checking the leaf returned by the circuit query checks exactly
    the child's gates, including at the ends of a scan. -/
theorem query_child {O : Nat → Type} {u groups width a : Nat}
    (ops : Fin (groups * width) → O a)
    (src : (j : Fin (groups * width)) → Fin a → Fin (u + j.val))
    (b : Fin groups) (k : Fin width) :
    ∃ leaf, (Repeat.scan ops src).query [(Partition.index b k).val] = some leaf ∧
      ∀ g, leaf.contains g = true ↔ (Repeat.grouped u groups width).child b k g := by
  obtain ⟨member,found⟩ := Repeat.grouped_query ops src b k
  refine ⟨_,found,?_⟩
  intro (g : Fin (u + groups * width))
  change (g == Repeat.result u (Partition.index b k)) = true ↔ _
  rw [beq_iff_eq]
  constructor
  · rintro rfl
    exact member
  · intro h
    change (if h : g.val < u then none else
      (Partition.uniform groups width).assign ⟨g.val-u, by omega⟩) = some ⟨b,k⟩ at h
    split at h
    · contradiction
    next outside =>
      have eq := congrArg (fun i : Partition.Child (fun _ : Fin groups => width) =>
        i.fst.val * width + i.snd.val) (Option.some.inj h)
      change (g.val-u) / width * width + (g.val-u) % width = b.val * width + k.val at eq
      rw [Nat.mul_comm, Nat.div_add_mod] at eq
      apply Fin.ext
      change g.val = u + (b.val * width + k.val)
      omega

-- Each parent has two children. Both designs sample every child with
-- probability 1/2. They differ when both parents are incorrect.
private def together : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2) :=
  .joint (fun _ => [false,true]) (fun _ r => some [⟨r,0⟩,⟨r,1⟩])

private def across : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2) :=
  .joint (fun _ => [false,true]) fun _ r =>
    let k : Fin 2 := if r then 1 else 0
    some [⟨false,k⟩,⟨true,k⟩]

private def frequency (s : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2))
    (b : Bool) (k : Fin 2) :=
  [false,true].countP fun r => (s.stageTwo () r).any fun xs =>
    xs.any fun i => i.fst == b && i.snd == k

theorem same_marginals :
    ∀ b k, frequency together b k = 1 ∧ frequency across b k = 1 := by decide

private def both (m : Bool → Bool) := ∀ b, m b = true

/-- Sampling both children of one parent always finds an incorrect child
    if both parents are incorrect. -/
theorem together_coverage : Coverage together [()] [false,true] both ⟨0,1⟩ := by
  refine ⟨by decide,by decide,?_⟩
  intro M lost bad forced
  refine Nat.le_of_eq (List.countP_eq_zero.mpr ?_)
  rintro ⟨a,r⟩ _
  have parent : r ∈ together.stageOne a := by cases a <;> cases r <;> decide
  obtain ⟨k,hk⟩ := forced a (by simp) r parent (lost r)
  intro h
  have good := @of_decide_eq_true (Selected together (a,r) (fun b i => ¬bad a b i))
    (Classical.propDecidable _) h
  have choices : together.stageTwo a r = some [⟨r,0⟩,⟨r,1⟩] := by cases r <;> rfl
  unfold Selected at good
  simp only [choices] at good
  have hk' : k = 0 ∨ k = 1 := (by decide : ∀ i : Fin 2, i = 0 ∨ i = 1) k
  exact good ⟨r,k⟩ (by rcases hk' with rfl|rfl <;> simp) hk

/-- Sampling the same index in both parents can accept if both incorrect
    children have index zero and the challenge selects index one. -/
theorem across_coverage : ¬ Coverage across [()] [false,true] both ⟨0,1⟩ := by
  classical
  intro c
  let bad := fun (_ : Unit) (_ : Bool) (k : Fin 2) => k = 0
  have bound := c.2.2 (fun _ => true) (fun _ => rfl) bad (fun _ _ _ _ _ => ⟨0,rfl⟩)
  have zero := List.countP_eq_zero.mp (Nat.eq_zero_of_le_zero bound)
  apply zero ((),true) (by simp)
  apply decide_eq_true
  change ∀ i ∈ ([⟨false,1⟩,⟨true,1⟩] : List (Partition.Child (fun _ : Bool => 2))), i.2 ≠ 0
  simp

open Verity.SPOT

/-- The 16 × 2 design. Omit one parent, then check 16 of the 30
    remaining children. This is conditional on the subset law. -/
theorem four_incorrect {R : Type} (s : SamplingDesign (Fin 16) R (fun _ => 2))
    (rs : List R) (nonempty : 0 < rs.length)
    (parents : ∀ a, s.stageOne a = (List.finRange 16).erase a)
    (uniform : ∀ a, UniformSubset s a rs 16) :
    Coverage s (List.finRange 16) rs (fun M => 4 ≤ (List.finRange 16).countP M) ⟨13,261⟩ := by
  apply Coverage.withoutReplacement 30 16 (by decide) (by simpa using nonempty)
    (by decide +kernel) _ (fun a _ => uniform a)
  · intro M hm
    simp only [parents, omit_count, List.length_finRange]
    have small : (List.finRange 16).countP M ≤ 16 := by
      simpa using (List.countP_le_length (l := List.finRange 16) (p := M))
    have bound : ∀ m : Fin 17, 4 ≤ m.val →
        ((16-m.val) * choose (30-m.val) 16 + m.val * choose (31-m.val) 16) * 261 ≤
          16 * choose 30 16 * 13 := by decide +kernel
    exact bound ⟨_,Nat.lt_succ_of_le small⟩ hm
  · intro a _
    simp [parents,pool,List.length_flatMap,List.map_const',
      List.length_erase_of_mem (List.mem_finRange a)]

open Properties

private abbrev hidden : CircuitDescription Op := { d with parts := .leaf [1] [] }
private def keys (g : Fin 3) := g == 1
private def resolve : Rounds.Message → Option (Statement hidden Bool) := fun _ => some ([],keys)

/-- The query omits gate 1 from its outputs. Its XOR equation can be
    satisfied locally while contradicting the bit read by gate 2. -/
theorem omitted_output :
    Local hidden eval Eq resolve [] ∧
    ¬Names hidden resolve [] (· = 1) keys ∧
    ¬LocallyCorrect hidden eval io (· = 1) := by
  let leaf : SubcircuitDescription hidden.Gate := ⟨[1].contains,[0,0],[]⟩
  have found : hidden.query [] = some leaf := by rfl
  have edge : hidden.boundary (· = 1) 1 :=
    .inr ⟨rfl, .inr ⟨2,by decide,by change (1 : Fin 3) ∈ [1,1]; decide⟩⟩
  refine ⟨⟨[],keys,leaf,rfl,found,fun _ => false,?_,?_⟩,?_,?_⟩
  · intro g mem
    have : g = 0 := by simpa [leaf] using mem
    subst g
    rfl
  · intro g h
    have : g = 1 := by simpa [leaf] using h
    subst g
    rfl
  · rintro ⟨path,ks,l,h,q,_,ports⟩
    cases h
    cases Option.some.inj (q.symm.trans found)
    exact absurd (ports _ edge).1 (by decide)
  · rintro ⟨t,h,ok⟩
    have bit := h 1 edge
    have eq := ok 1 rfl
    change some true = some (t 1) at bit
    change t 1 = (t 0 ^^ t 0) at eq
    simp [eq] at bit

/-- For a scan a selected gate exposes exactly its operands and result.
    The input and output obligation holds even for repeated operands. -/
theorem scan_names {O : Nat → Type} {K : Type} {u groups width a : Nat}
    (ops : Fin (groups * width) → O a)
    (src : (j : Fin (groups * width)) → Fin a → Fin (u + j.val))
    (b : Fin groups) (k : Fin width)
    (key : Fin (u + groups * width) → K)
    (decode : Rounds.Message → Option (Statement (Repeat.scan ops src) K))
    (m : Rounds.Message) (h : decode m = some ([(Partition.index b k).val],key)) :
    Names (Repeat.scan ops src) decode m ((Repeat.grouped u groups width).child b k) key := by
  obtain ⟨leaf,found,exactly⟩ := query_child ops src b k
  obtain ⟨_,query⟩ := Repeat.grouped_query ops src b k
  cases Option.some.inj (found.symm.trans query)
  refine ⟨_,_,_,h,query,exactly,?_⟩
  let j := Partition.index b k
  have eq (g) (inside : (Repeat.grouped u groups width).child b k g) :
      g = Repeat.result u j := by
    have hg := (exactly g).mpr inside
    change (g == Repeat.result u j) = true at hg
    exact beq_iff_eq.mp hg
  have gate := (Repeat.addresses ops src j).2
  intro g edge
  refine ⟨?_,rfl⟩
  rcases edge with (⟨inside,input⟩ | ⟨_,x,inside,uses⟩) | ⟨inside,_⟩
  · unfold CircuitDescription.computed at input
    rw [eq g inside,gate] at input
    contradiction
  · unfold CircuitDescription.sources at uses
    rw [eq x inside,gate] at uses
    exact List.mem_append_left _ uses
  · exact List.mem_append_right _ (List.mem_singleton.mpr (eq g inside))

namespace Tight
open Rounds Rounds.Normalize

-- A single parent contains two XORs of the input with itself.
-- Both results must be zero. The prover claims one, then zero.
private abbrev P := Repeat.grouped 1 1 2
private abbrev ops (_ : Fin (1*2)) : Op 2 := .add
private abbrev src (j : Fin (1*2)) : Fin 2 → Fin (1+j.val) := fun _ => ⟨0,by omega⟩
private abbrev D := Repeat.scan ops src

private def design : SamplingDesign Unit Bool P.children :=
  .joint (fun _ => [0]) fun _ r => some [⟨0,if r then (1 : Fin 2) else (0 : Fin 2)⟩]

private theorem sampling : Coverage design [()] [false,true] (fun M => M 0 = true) ⟨1,2⟩ := by
  apply Coverage.withoutReplacement 2 1 (by decide) (by decide) (by decide)
    (fun _ _ => rfl) (fun _ _ => ⟨1, List.Perm.refl _⟩)
  intro M bad
  simp [design,SamplingDesign.joint,bad,SPOT.choose]

private def decode (m : Message) : Option (Statement D Bool) := some ([if m == [true] then 1 else 0],keys)
private def encode (_ _ : Message) (_ : Unit) (_ : Fin 1) (k : Nat) := some [k != 0]

inductive Input : Inputs where
  | work : Input "P" Unit
  | first : Input "V" Message
  | second : Input "V" Message

abbrev Arg := Fin 1 → Interaction Input "P" "V" (Fin 1) (Fin 1)
abbrev proof (arg : Arg) := spot .work (.first,0) (.second,1) 0 (fun _ _ _ => some [])
  (fun _ => some ⟨P.children,design⟩) (fun _ => some ()) List.head? encode 1 arg

noncomputable def accepted (arg : Arg) :=
  hits [((),false),((),true)] fun w =>
    (replay (proof arg) (fun _ => [])).run
      [(some (.first,0),[]),(none,[]),(some (.second,1),[w.2])] = some (fun _ => [true],[])

/-- Any sound deterministic argument gives at most one positive verdict. -/
theorem half (arg : Arg)
    (base : ∀ b, BaseSound arg (Local D eval Eq decode) [[b]] [()] (fun _ => []) 0) :
    accepted arg ≤ 1 := by
  have h := Coverage.sound (D := D) (part := P) (witness := Input.work)
    (first := (Input.first,0)) (second := (Input.second,1)) (width := 0)
    (commit := fun _ _ _ => some []) (design := fun _ => some ⟨P.children,design⟩)
    (decode₁ := fun _ => some ()) (decode₂ := List.head?) (encode := encode)
    sampling eval (opens := Eq) (fun _ _ _ a b => a.symm.trans b)
    keys (fun _ _ => keys) (by intros; rfl) decode arg none [] rfl (fun _ => []) (fun b => [b])
    (fun _ => []) (by intros; rfl) (by intros; rfl) (by
      intro a _ b _ k m h
      cases h
      apply Verity.Example.SPOT.scan_names ops src b k keys decode
      have : b = 0 := by omega
      subst b
      have : k = (0 : Fin 2) ∨ k = (1 : Fin 2) := (by decide : ∀ x : Fin 2, x = 0 ∨ x = 1) k
      rcases this with rfl|rfl <;> rfl) [()] (fun _ _ => [])
  obtain ⟨read,opens,sound⟩ := h
  have marked : ∀ b, true = true ↔ incorrect D eval (read ∘ keys) P.parent b := by
    intro b
    have : b = 0 := by omega
    subst b
    refine iff_of_true rfl ?_
    rintro ⟨t,io,valid⟩
    have inside : P.parent 0 (1 : Fin 3) := ⟨(0 : Fin 2), rfl⟩
    have actual := valid (1 : Fin 3) inside
    change t (1 : Fin 3) = (t (0 : Fin 3) ^^ t (0 : Fin 3)) at actual
    have e := io (1 : Fin 3) (.inr ⟨inside,.inl ⟨(0 : Fin 2),rfl⟩⟩)
    have fixed : true = t (1 : Fin 3) := (opens _ _).mp e
    simp [actual] at fixed
  apply sound (fun _ => true) marked rfl 0
  rintro ⟨a,r⟩ _ qs h
  cases a
  cases r <;> cases h
  · exact base false
  · exact base true

-- For this example alone, the index bit is the correct verdict.
-- The two statements name the first and second XOR respectively.
private def testArg : Arg := fun _ => .ret id
private theorem checked : ∀ b, BaseSound testArg (Local D eval Eq decode) [[b]] [()] (fun _ => []) 0 := by
  intro b i q h bad
  have : i = 0 := by omega
  subst i
  change some [b] = some q at h
  cases h
  apply Nat.le_of_eq
  apply List.countP_eq_zero.mpr
  intro t _ sel
  obtain ⟨cut,_,steps⟩ := @of_decide_eq_true _ (Classical.propDecidable _) sel
  obtain ⟨q,hq,ok⟩ := steps 0 (Nat.le_refl _)
  change some [b] = some q at hq
  cases hq
  change some ((fun _ : Fin 1 => [b]),cut _) = some ((fun _ => [true]),_) at ok
  have : [b] = [true] := congrFun (congrArg Prod.fst (Option.some.inj ok)) 0
  cases List.cons.inj this |>.1
  apply bad
  let leaf : SubcircuitDescription (Fin 3) := ⟨[2].contains,[0,0],[2]⟩
  refine ⟨[1],keys,leaf,rfl,rfl,fun _ => false,?_,?_⟩
  · intro g mem
    change g ∈ ([0,0,2] : List (Fin 3)) at mem
    have : g = (0 : Fin 3) ∨ g = (2 : Fin 3) :=
      (by decide : ∀ i : Fin 3, i ∈ [0,0,2] → i = 0 ∨ i = 2) g mem
    rcases this with rfl|rfl <;> rfl
  · intro g mem
    change ([2] : List (Fin 3)).contains g = true at mem
    have : g = (2 : Fin 3) := (by decide : ∀ i : Fin 3, [2].contains i = true → i = 2) g mem
    subst g
    rfl

/-- One of two second challenges accepts. The upper bound uses the
    general theorem, the lower bound the executable normalized verifier. -/
theorem exact_bound : accepted testArg = 1 := by
  classical
  apply Nat.le_antisymm (half testArg checked)
  apply List.countP_pos_iff.mpr
  refine ⟨((),true), by simp,?_⟩
  refine @decide_eq_true _ (Classical.propDecidable _) ?_
  have er := Normalize.erase (proof testArg) [[],[],[],[true]] (by decide +kernel) (by decide +kernel)
  have pr : (normalize (proof testArg)).project [[],[],[],[true]] =
      [(some (.first,0),[]),(none,[]),(some (.second,1),[true])] := by rfl
  have inp : (fun i : Fin 1 => ([[],[],[],[true]] : List Message)[i.val]?.getD []) = fun _ => [] := by
    funext i
    rw [show i = 0 by omega]
    rfl
  rw [pr,inp] at er
  exact er

example : (normalize (proof testArg)).decide [[],[],[],[false]] = false := by decide +kernel

end Tight
end Verity.Example.SPOT
