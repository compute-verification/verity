module

public import verity.circuits.Repeat
public import security.Proofs.Protocols.SPOTExecution

/-! Two-stage SPOT. The only cryptographic obligations are binding
    and the base argument's error on its actual requests. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Properties
open Rounds

/-- One batch means the conjunction of exactly the requested claims. -/
theorem claims_iff {pack : Option Nat} {ms qs : List Message}
    (made : packStatements pack ms = some qs) (claim : Message → Prop) :
    (∀ q ∈ qs, Claims pack claim q) ↔ ∀ m ∈ ms, claim m := by
  cases pack with
  | none =>
    cases made
    rfl
  | some w =>
    obtain ⟨q,hq,rfl⟩ := Option.map_eq_some_iff.mp made
    simp only [List.mem_singleton,forall_eq,Claims]
    constructor
    · rintro ⟨xs,h,all⟩
      exact SPOT.batch_injective h hq ▸ all
    · exact fun all => ⟨ms,hq,all⟩

variable {Op : Nat → Type} {D : CircuitDescription Op} {K : Type}
    {eval : ∀ {n}, Op n → Bits n → Bool} {opens : K → Bool → Prop}

/-- For either circuit builder, a query at the operation index exposes
    every required port, even when operands repeat or results are internal. -/
theorem Names.operation {u groups width m : Nat} {arity : Fin (groups * width) → Nat}
    (op : (j : Fin (groups * width)) → Op (arity j))
    (src : (j : Fin (groups * width)) → Fin (arity j) → Fin (u + j.val))
    (out : Fin m → Fin (u + groups * width))
    (b : Fin groups) (k : Fin width) (key : Fin (u + groups * width) → K)
    (decode : Message → Option (Statement (Repeat.ofOperations op src out) K))
    {msg : Message} (h : decode msg = some ([(SPOT.Partition.index b k).val],key)) :
    Names (Repeat.ofOperations op src out) decode msg ((Repeat.grouped u groups width).child b k) key := by
  obtain ⟨query,gate⟩ := Repeat.addresses op src out (SPOT.Partition.index b k)
  refine ⟨_,_,_,h,query,fun g => beq_iff_eq.trans (Repeat.grouped_child b k g).symm,?_⟩
  intro g edge
  refine ⟨?_,rfl⟩
  rcases edge with (⟨inside,input⟩ | ⟨_,x,inside,uses⟩) | ⟨inside,_⟩
  · unfold CircuitDescription.computed at input
    rw [(Repeat.grouped_child b k g).mp inside,gate] at input
    contradiction
  · unfold CircuitDescription.sources at uses
    rw [(Repeat.grouped_child b k x).mp inside,gate] at uses
    exact List.mem_append_left _ uses
  · exact List.mem_append_right _ (List.mem_singleton.mpr ((Repeat.grouped_child b k g).mp inside))

/-- Only the inputs and outputs of this child have to open. -/
theorem Names.correct {read : K → Option Bool}
    (bound : ∀ k x, read k = some x ↔ opens k x)
    {resolve : Message → Option (Statement D K)} {m : Message}
    {inside : D.Gate → Prop} {key : D.Gate → K}
    (names : Names D resolve m inside key) (valid : Local D eval opens resolve m) :
    Security.LocallyCorrect D eval (read ∘ key) inside := by
  obtain ⟨path,keys,leaf,h,found,exactly,ports⟩ := names
  obtain ⟨q,ks,block,h',found',t,io,correct⟩ := valid
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (h.symm.trans h'))
  cases Option.some.inj (found.symm.trans found')
  refine ⟨t,?_,fun g hg => correct g ((exactly g).mpr hg)⟩
  intro g edge
  obtain ⟨mem,same⟩ := ports g edge
  exact (bound _ _).mpr (same ▸ io g mem)

end Verity.Properties

namespace Verity.Security
open Rounds Rounds.Normalize Properties
variable {I : Inputs} {p v : Party} {A R B X K : Type} {n : Nat}
    {Op : Nat → Type} {D : CircuitDescription Op}

/-- Accept through request i. Later replies are irrelevant. Earlier
    requests must consume their own transcript before i can start. -/
def AcceptsThrough (arg : Fin n → Protocol I (Fin 1) (Fin 1) (.publicCoin p v))
    (qs : List Message) (i : Fin n) (ts : Transcript I v) : Prop :=
  ∃ t : Fin (n+1) → Transcript I v, t 0 = ts ∧ ∀ j ≤ i, ∃ q, qs[j.val]? = some q ∧
    (replay (arg j) (fun _ => q)).run (t j.castSucc) = some (fun _ => [true],t j.succ)

/-- The base argument owes a bound for each fixed false request, including
    its actual prefix. There is no assumption on later requests. -/
def BaseSound {T : Type} (arg : Fin n → Protocol I (Fin 1) (Fin 1) (.publicCoin p v))
    (claim : Message → Prop) (qs : List Message) (coins : List T)
    (tail : T → Transcript I v) (δ : Nat) : Prop :=
  ∀ (i : Fin n) q, qs[i.val]? = some q → ¬claim q →
    hits coins (fun t => AcceptsThrough arg qs i (tail t)) ≤ δ

private theorem exists_hit {T : Type} {coins : List T} {event : T → Prop} {δ : Nat}
    (many : δ < hits coins event) : ∃ t, event t := by
  classical
  obtain ⟨t,_,yes⟩ := List.countP_pos_iff.mp (Nat.lt_of_le_of_lt (Nat.zero_le _) many)
  exact ⟨t, of_decide_eq_true yes⟩

/-- If each false request passes for at most δ choices of fresh coins,
    so does any list containing one. Fix one false index before the coins. -/
private theorem true_requests {T : Type} {arg : Fin n → Protocol I (Fin 1) (Fin 1) (.publicCoin p v)}
    {qs : List Message} {coins : List T} {tail : T → Transcript I v} {δ : Nat}
    {claim : Message → Prop} {accepts : T → Prop}
    (base : BaseSound arg claim qs coins tail δ)
    (many : δ < hits coins accepts)
    (calls : ∀ t, accepts t → Calls arg qs (tail t)) : ∀ q ∈ qs, claim q := by
  classical
  intro q hq
  apply Classical.byContradiction
  intro falseClaim
  obtain ⟨k,hk,rfl⟩ := List.mem_iff_getElem.mp hq
  obtain ⟨u,yes⟩ := exists_hit many
  have fits := (calls u yes).1
  let i : Fin n := ⟨k,Nat.lt_of_lt_of_le hk fits⟩
  apply Nat.not_le_of_lt many
  refine Nat.le_trans (hits.mono _ ?_) (base i _ (List.getElem?_eq_getElem hk) falseClaim)
  intro coin ok
  obtain ⟨_,t,start,_,steps⟩ := calls coin ok
  refine ⟨t,start,?_⟩
  intro j le
  have lt : j.val < qs.length := Nat.lt_of_le_of_lt le hk
  refine ⟨_, List.getElem?_eq_getElem lt, ?_⟩
  specialize steps j
  rw [List.getElem?_eq_getElem lt] at steps
  exact steps

/-- Pay δ for each sample and the remaining coins only on samples
    that pass more often. Here δ counts coins, not a probability. -/
private theorem threshold {W T : Type} (samples : List W) (coins : List T)
    (yes : W × T → Prop) (δ : Nat) :
    hits (samples.flatMap fun w => coins.map (Prod.mk w)) yes ≤
      samples.length * δ +
        hits samples (fun w => δ < hits coins (fun t => yes (w,t))) * (coins.length - δ) := by
  classical
  induction samples with
  | nil => simp [hits]
  | cons w ws ih =>
    have step : hits coins (fun t => yes (w,t)) ≤ coins.length := List.countP_le_length
    simp only [hits,List.flatMap_cons,List.countP_append,List.countP_map,Function.comp_def,
        List.length_cons,List.countP_cons,Nat.succ_mul,Nat.add_mul] at *
    split
    · rw [Nat.one_mul]; omega
    · rename_i below
      have small : hits coins (fun t => yes (w,t)) ≤ δ :=
        Nat.le_of_not_gt fun h => below (@decide_eq_true _ (Classical.propDecidable _) h)
      simp only [hits] at small
      rw [Nat.zero_mul]; omega

variable {part : SPOT.Partition D.Gate B} {s : SPOT.SamplingDesign A R part.children}
    {firsts : List A} {seconds : List R} {harmful : (B → Bool) → Prop} {ε : ErrorRate}
    {opens : K → Bool → Prop}

/-- Condition on the declaration and the prover's tape. The intermediate
    message may depend on the first challenge. Give the base argument a
    fresh tape after both samples. If each false request passes at rate β,
    a harmful declaration passes at rate at most ε + (1 - ε) · β.
    Count raw challenges separately. Use distinct first indices whenever
    the intermediate commitments can differ. -/
theorem Coverage.sound
    (coverage : Coverage s firsts seconds harmful ε)
    (eval : ∀ {k}, Op k → Bits k → Bool) (binding : Commitment.Binding opens)
    (initial : D.Gate → K) (later : A → B → D.Gate → K)
    (reuse : ∀ a ∈ firsts, ∀ b ∈ s.stageOne a, ∀ g,
      D.boundary (part.parent b) g → later a b g = initial g)
    (resolve : Message → Option (Statement D K))
    {witness : I p X} {first second : I v Message × Nat} {width : Nat}
    {commit : X → A → List B → Option Message}
    {design : Message → Option ((m : B → Nat) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → Nat → Option Message}
    (argument : Fin n → Protocol I (Fin 1) (Fin 1) (.publicCoin p v)) (pack : Option Nat)
    (d : Message) (fixed : design d = some ⟨part.children,s⟩)
    (raw : List (Message × Message))
    (law : raw.map (fun x => do return (← decode₁ x.1, ← decode₂ x.2)) =
      (firsts.flatMap fun a => seconds.map (Prod.mk a)).map some)
    (reply : Message → Message)
    (names : ∀ x ∈ raw, ∀ a ∈ firsts, decode₁ x.1 = some a → ∀ b ∈ s.stageOne a,
      ∀ (k : Fin (part.children b)) m, encode d (reply x.1) a b k.val = some m →
      Names D resolve m (part.child b k) (later a b))
    {T : Type} (coins : List T) (tail : Message × Message → T → Transcript I v) :
    let proof := spot witness first second width commit design decode₁ decode₂ encode n argument pack
    let accepts := fun z : (Message × Message) × T =>
      let x := z.1
      (replay proof (fun _ => d)).run
        ((some first,x.1) :: (none,reply x.1) :: (some second,x.2) :: tail x z.2) =
        some (fun _ => [true],[])
    let asked := fun x : Message × Message =>
      spotRequests design decode₁ decode₂ encode pack d x.1 (reply x.1) x.2
    ∃ read : K → Option Bool, (∀ key z, read key = some z ↔ opens key z) ∧
      ∀ M, (∀ b, M b = true ↔ incorrect D eval (read ∘ initial) part.parent b) →
        harmful M → ∀ δ, (∀ x ∈ raw, ∀ qs, asked x = some qs →
          BaseSound argument (Claims pack (Local D eval opens resolve)) qs coins (tail x) δ) →
          hits (raw.flatMap fun x => coins.map (Prod.mk x)) accepts ≤
            raw.length * δ + ε.allowance raw.length * (coins.length - δ) := by
  classical
  intro proof accepts asked
  obtain ⟨read,bound⟩ := binding.assignment
  refine ⟨read,bound,?_⟩
  intro M marked harm δ base
  refine Nat.le_trans (threshold raw coins accepts δ)
    (Nat.add_le_add_left (Nat.mul_le_mul_right _ ?_) _)
  let pairs := firsts.flatMap fun a => seconds.map (Prod.mk a)
  let good := fun w : A × R => Selected s w (fun b k =>
    LocallyCorrect D eval (read ∘ later w.1 b) (part.child b k))
  have limit := Coverage.two_stage part coverage eval (read ∘ initial) (fun a b => read ∘ later a b)
    (fun a ha b hb g h => congrArg read (reuse a ha b hb g h)) M marked
    good (fun _ => False) (fun _ ok _ => ok)
  have eq : raw.length = pairs.length := by simpa only [List.length_map] using congrArg List.length law
  rw [eq]
  refine Nat.le_trans (hits.of_decode law ?_) (show hits pairs good ≤ ε.allowance pairs.length from ?_)
  · intro x hx w hw decoded many
    obtain ⟨a,ha,hw⟩ := List.mem_flatMap.mp hw
    obtain ⟨r,hr,rfl⟩ := List.mem_map.mp hw
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
      Option.some.injEq,Prod.mk.injEq] at decoded
    obtain ⟨a',one,r',two,ha',hr'⟩ := decoded
    subst a' r'
    obtain ⟨u,yes⟩ := exists_hit many
    obtain ⟨qs,same,calls⟩ := spot_calls yes
    have all := true_requests (base x hx qs same) many (by
      intro t ok
      obtain ⟨vs,e,active⟩ := spot_calls ok
      exact Option.some.inj (e.symm.trans same) ▸ active)
    simp only [spotRequests,fixed,one,two] at same
    change (s.statements a r (fun b k => encode d (reply x.1) a b k.val)).bind (packStatements pack) = some qs at same
    obtain ⟨ms,made,packed⟩ := Option.bind_eq_some_iff.mp same
    exact s.selected_of_statements (a,r) _ _ _ made ((claims_iff packed _).mp all)
      (fun b hb k m h valid => (names x hx a ha one b hb k m h).correct bound valid)
  · have zero (l : List (A × R)) : hits l (fun _ => False) = 0 := by simp [hits]
    simpa only [zero,Nat.add_zero] using limit.resolve_left (fun no => no harm)

end Verity.Security
