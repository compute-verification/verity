module

public import security.Proofs.Accounting.Declared
public import security.Proofs.Accounting.Compute.Sampling
public import verity.protocols.Verity
public import security.Proofs.Protocols.SPOTSoundness
public import security.Proofs.Protocols.Subset
public import security.Proofs.Examples.Boolean

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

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

namespace Outputs
open Accounting

-- Expose both XOR results, each in its own block. Each honest bit is zero.
private abbrev D : CircuitDescription Op := { d with outputCount := 2, output := Fin.succ }
private abbrev blocks (b : Fin 3) (g : D.Gate) := g = b
private def mark (j : Fin 3) (b : Fin 3) := b == j
private def M (w : Fin 3) := mark (if w = 2 then 2 else 1)
private def io (w : Fin 3) (g : D.Gate) := some (w != 0 && g == w)
private def out (w : Fin 3) (i : Fin 2) := w == i.succ

theorem width (j : Fin 3) (hj : j ≠ 0) :
    hits (List.finRange D.size) (incorrectOutputs D blocks (mark j)) = 1 := by
  rw [hits.count _ (fun g => g == j)]
  · revert hj; revert j; decide
  intro g
  simp only [incorrectOutputs,mark,beq_iff_eq,CircuitDescription.exits,blocks]
  refine ⟨fun ⟨b,f,e,_⟩ => e.trans f,fun h => ⟨j,rfl,h,.inl ?_⟩⟩
  subst g
  match j with
  | ⟨0,_⟩ => contradiction
  | ⟨1,_⟩ => exact ⟨0,rfl⟩
  | ⟨2,_⟩ => exact ⟨1,rfl⟩

/-- Each allowed set permits changing one bit. Choosing which bit gives
    three possible tuples (00, 10, 01). A bound of two would be false. -/
theorem choices :
    possibilities (fun _ => True) out 4 ∧ ¬ possibilities (fun _ => True) out 2 := by
  have cap := exfiltration D blocks eval (fun g => ⟨g,rfl⟩)
    (fun i j _ h k => h.symm.trans k) (E := fun _ => True) io M [mark 1,mark 2]
  constructor
  · have h := cap (by intro w _; simp [M]; split <;> simp) (by
      intro w _ b bad
      refine Classical.byContradiction fun h => bad ?_
      refine ⟨fun g => (io w g).getD false,fun _ _ => rfl,?_⟩
      intro g hg
      change g = b at hg
      subst g
      revert h
      clear bad
      match b, w with
      | ⟨0,_⟩,_ => exact fun _ => trivial
      | ⟨1,_⟩,⟨0,_⟩ | ⟨1,_⟩,⟨1,_⟩ | ⟨1,_⟩,⟨2,_⟩
      | ⟨2,_⟩,⟨0,_⟩ | ⟨2,_⟩,⟨1,_⟩ | ⟨2,_⟩,⟨2,_⟩ => simp [M,mark,CircuitDescription.correctAt,io,D,d,eval])
      (by intro u v _ _; revert u v; decide) out (by intro w _; revert w; decide)
    simp only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,width 1 (by decide),width 2 (by decide)] at h
    exact h
  · intro h
    have bound := h.count [0,1,2] (by decide) (by
      intro u v _ _ eq
      exact (by decide : ∀ a b, out a 0 = out b 0 → out a 1 = out b 1 → a = b)
        u v (congrFun eq 0) (congrFun eq 1))
    rw [hits.count _ (fun _ => true) (by simp)] at bound
    exact (by decide : ¬ 3 ≤ 2) bound

end Outputs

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
  change ∀ i ∈ ([⟨false,1⟩,⟨true,1⟩] : List (SPOT.Partition.Child (fun _ : Bool => 2))), i.2 ≠ 0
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

namespace Tight
open Rounds Rounds.Normalize

-- A single parent contains two XORs of the input with itself.
-- Both results must be zero. The prover claims one, then zero.
private abbrev P := Repeat.grouped 1 1 2
private abbrev ops (_ : Fin (1*2)) : Op 2 := .add
private abbrev src (j : Fin (1*2)) : Fin 2 → Fin (1+j.val) := fun _ => ⟨0,by omega⟩
private abbrev D := Repeat.scan ops src

-- Only the first of four coin strings selects the incorrect child.
private def table : Verity.SPOT.Table Unit Bool (Fin 1) :=
  ⟨[()],[false,true,true,true],fun _ => [0],P.children,
    fun _ r _ => [if r then (1 : Fin 2) else (0 : Fin 2)]⟩

private def decode (m : Message) : Option (Statement D Bool) := some ([if m == [true] then 1 else 0],keys)
private def encode (_ _ : Message) (_ : Unit) (_ : Fin 1) (k : Nat) := some [k != 0]

inductive Input : Inputs where
  | work : Input "P" Unit
  | first : Input "V" Message
  | second : Input "V" Message

abbrev Arg := Fin 1 → Protocol (Send Input "P" "V") (Fin 1) (Fin 1)
private def threshold : Compute.Threshold := ⟨1,⟨3,4⟩⟩
-- Isolate sampling. The work protocol has no effect on this test.
private def work (_ : List Unit) := policyCheck (I := Input) "V" (fun _ => true)
private def recognise (_ : Message) (_ : Verity.SPOT.Table Unit Bool (Fin 1)) := true
private def commit (_ _ : Unit) (_ : List (Fin 1)) : Option Message := some []
private abbrev proof (arg : Arg) := spot Input.work (Input.first,0) (Input.second,2) 0 commit
  (fun _ => some table.sampler) (Table.lookup table.first) (Table.lookup table.second) encode 1 arg

private theorem built (arg : Arg) : ∃ g,
    computeWithSpot table threshold work recognise Input.work (Input.first,0) (Input.second,2)
      0 commit encode 1 arg = .ok (proof arg,g) := by
  have ok : (computeAccounting "V" work recognise table threshold).toOption.isSome := by decide +kernel
  unfold computeWithSpot
  cases e : computeAccounting "V" work recognise table threshold with
  | error _ => rw [e] at ok; contradiction
  | ok g => exact ⟨g,rfl⟩

private abbrev raw := Verity.SPOT.Table.rawPairs 0 2
private abbrev runs := raw.flatMap fun w => [()].map (Prod.mk w)
private def messages (w : (Message × Message) × Unit) : Transcript Input "V" :=
  [(some (.first,0),w.1.1),(none,[]),(some (.second,2),w.1.2)]

noncomputable def accepted (arg : Arg) :=
  hits runs fun w =>
    (replay (proof arg) (fun _ => [])).run (messages w) = some (fun _ => [true],[])

/-- The compute builder certifies the design. Any sound deterministic
    argument gives at most three positive verdicts in four runs. -/
theorem upper (arg : Arg)
    (base : ∀ b, BaseSound arg (Local D eval Eq decode) [[b]] [()] (fun _ => []) 0) :
    accepted arg ≤ 3 := by
  obtain ⟨_,built⟩ := built arg
  obtain ⟨_,one,two,_,coverage⟩ := Compute.coverage_with_spot built
  have h := Coverage.sound (D := D) (part := P) (witness := Input.work)
    (first := (Input.first,0)) (second := (Input.second,2)) (width := 0)
    (commit := commit) (design := fun _ => some table.sampler)
    (decode₁ := Verity.SPOT.Table.lookup table.first)
    (decode₂ := Verity.SPOT.Table.lookup table.second) (encode := encode)
    coverage eval (opens := Eq) (fun _ _ _ a b => a.symm.trans b)
    keys (fun _ _ => keys) (by intros; rfl) decode arg none [] rfl raw
    (table.decode_pairs one two) (fun _ => []) (by
      intro x _ a _ _ b _ k m h
      cases h
      apply Names.operation (arity := fun _ => 2) ops src (Repeat.result 1) b k keys decode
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
  apply sound (fun _ => true) marked (by change 0 < 1; decide) 0
  intro x hx qs h
  have mem : x ∈ [([], [false,false]), ([], [true,false]), ([], [false,true]), ([], [true,true])] := hx
  simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with rfl|rfl|rfl|rfl <;> cases h
  · exact base false
  all_goals exact base true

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

/-- The normalized verifier attains the bound on the same four raw
    challenges. Three different transcripts select the same child. -/
theorem exact_bound : accepted testArg = 3 := by
  classical
  apply Nat.le_antisymm (upper testArg checked)
  let tape := fun w : (Message × Message) × Unit => [[],w.1.1,[],w.1.2]
  let a := Normalize.schedule (proof testArg)
  let passes := fun w => a.decide (tape w)
  have lower : 3 = hits runs (fun w => passes w = true) := by
    rw [hits.count runs passes (fun _ => Iff.rfl)]
    decide +kernel
  rw [lower]
  refine hits.mono runs ?_
  intro w yes
  have size := a.canonical_of_decide (tape w) yes
  have er := Normalize.erase (proof testArg) (tape w) size yes
  have inp : (fun i : Fin 1 => (tape w)[i.val]?.getD []) = fun _ => [] := by
    funext i
    rw [show i = 0 by omega]
    rfl
  rw [inp] at er
  exact er

/-- When the period supplies the same declaration and the four possible
    challenge pairs after each prefix, other checks can only reduce the
    number of positive verdicts. The alignment premise is explicit. -/
theorem period_upper {g : Protocol (Local Input) (Fin 0) Unit} {decl : Protocol (Local Input) (Fin 0) Unit} {policy : Message → Bool}
    {child : Protocol (Local Input) (Fin 1) Unit} {accounts : List (Protocol (Local Input) (Fin 1) Unit)} {n : Nat}
    (ready : normalize (proof testArg) = child)
    (built : (period "V" decl policy child accounts)= .ok g)
    {H : Type} (prefixes : List H) (prover : Program Op n)
    (input : H × ((Message × Message) × Unit) → RunInputs Input n)
    (aligned : ∀ h ∈ prefixes, ∀ w ∈ runs, ∀ x log,
      Selected (input (h,w)) "P" "V" g decl policy child accounts x log →
      consistent (· = ([],messages w)) (projected (Normalize.schedule (proof testArg)) log)) :
    hits (prefixes.flatMap fun h => runs.map (Prod.mk h))
      (fun z => (observe eval g "P" "V" prover (input z)).verdict = some true) ≤
      prefixes.length * 3 := by
  have h := period_bound (proof testArg) ready built eval prover prefixes runs input
    (fun _ => []) (fun _ => True) (fun _ => messages) aligned
    (limit := 3) (fun _ _ _ _ => upper testArg checked)
  simpa using h

end Tight
end Verity.Example.SPOT
