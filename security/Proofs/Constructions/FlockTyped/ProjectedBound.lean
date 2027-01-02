module
public import Proofs.Constructions.FlockTyped.Plurality
public import Proofs.Constructions.FlockTyped.ProjectedOracle

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {C K R : Type} (runs : List C) (keys : List K) (seen : C → K → List R)

/-- Count ordered pairs separately at each address, including a run
paired with itself. Repeated draws keep their multiplicity. -/
noncomputable def conflictBound : Nat :=
  (keys.map fun k => Nat.sqrt (clashes (fun c => seen c k) runs)).sum

/-- Simultaneously fix one value per address. An address with b
conflicting pairs costs at most floor(sqrt b) excluded draws. -/
theorem binding_except (d : R)
    (covered : ∀ c ∈ runs, ∀ k, seen c k ≠ [] → k ∈ keys) :
    ∃ keep : C → Prop,
      hits runs (fun c => ¬keep c) ≤ conflictBound runs keys seen ∧
      Commitment.Binding (fun k r => ∃ c, keep c ∧ r ∈ seen c k) := by
  classical
  let row := fun k => plurality (fun c => seen c k) runs d
  let off := fun k c => ∃ r ∈ seen c k, r ≠ row k
  refine ⟨fun c => ∀ k, ¬off k c,?_,?_⟩
  · refine (hits.mono_mem runs (c := fun c => ∃ k ∈ keys, off k c) ?_).trans ?_
    · intro c hc bad
      obtain ⟨k,hk⟩ := not_forall.mp bad
      have h := not_not.mp hk
      exact ⟨k,covered c hc k (List.ne_nil_of_mem h.choose_spec.1),h⟩
    · exact hits.union runs keys off _ fun k _ => Nat.le_sqrt.mpr (by
        rw [← Nat.pow_two]; exact plurality_sq (fun c => seen c k) runs d)
  · rintro k x y ⟨c,hc,hx⟩ ⟨c',hc',hy⟩
    have same : x = row k := Classical.byContradiction fun ne => hc k ⟨x,hx,ne⟩
    exact same.trans (Classical.byContradiction fun ne => hc' k ⟨y,hy,Ne.symm ne⟩)

end Constructions.FlockTyped

namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Common
open _root_.Flock (F128)
variable (S : Constraints) {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
local notation "Coins" => SessionCoins F128 S
local notation "Address" => Option (Fin 2 × Nat × Message) × Nat

/-- Tag each authenticated row by its address and the history at which
its cap is fixed. Both repetitions use the same key for the root. -/
noncomputable def projectedRows (c : Coins) : List (Address × IOP.Row) := by
  classical
  exact match projectedExchange S limit p c with
  | none => []
  | some m => if accepted S limit p c m then
      (List.finRange 2).flatMap fun w =>
        (checkedLevels low (schedule S.m) m.root
          ((m.rep w).opening.folds.map (·.cap)) (c.rep w).opening).zipIdx.flatMap fun ((lv,cap,is),i) =>
          let o := (m.opened w).getD i ⟨[],[],[]⟩
          if paths sizedNode sizedLeaf 1536 lv cap is o then
            (is.zip o.rows).map fun (j,x) => ((history c w i,j),x)
          else []
    else []

local notation "rows" => projectedRows S limit p

noncomputable def rowsAt (c : Coins) (k : Address) : List IOP.Row :=
  ((rows c).filter (fun e => e.1 == k)).map Prod.snd

private theorem row_mem {k : Address} {c : Coins} {x : IOP.Row} :
    x ∈ rowsAt S limit p c k ↔ (k,x) ∈ rows c := by
  simp only [rowsAt,List.mem_map,List.mem_filter,beq_iff_eq]
  constructor
  · rintro ⟨⟨a,b⟩,⟨h,rfl⟩,rfl⟩
    exact h
  · intro h
    exact ⟨_,⟨h,rfl⟩,rfl⟩

private theorem reported {keep : Coins → Prop} {h lv cap j x}
    (read : Oracle.Reads (fun is xs => ∃ o, projectedBatches S limit p keep h lv cap is o ∧
      paths sizedNode sizedLeaf 1536 lv cap is o = true ∧ o.rows = xs) j x) :
    ∃ c, keep c ∧ x ∈ rowsAt S limit p c (h,j) := by
  obtain ⟨is,_,⟨o,⟨c,m,w,i,hc,ok,mem,rfl,rfl⟩,valid,rfl⟩,here⟩ := read
  refine ⟨c,hc,(row_mem S limit p).mpr ?_⟩
  unfold projectedRows
  rw [ok.2.1]
  simp only [ite_eq_left ok]
  refine List.mem_flatMap.mpr ⟨w,by simp,List.mem_flatMap.mpr ⟨_,mem,?_⟩⟩
  dsimp only
  rw [ite_eq_left valid]
  exact List.mem_map.mpr ⟨_,here,rfl⟩

open scoped Classical

/-- Any finite draw list, with repetitions. No consistency assumption.
The bound counts conflicting pairs, without claiming that they are rare. -/
theorem projected_consistent_except (draws : List Coins) :
    let keys := (draws.flatMap fun c => (rows c).map Prod.fst).dedup
    ∃ keep : Coins → Prop,
      hits draws (fun c => ¬keep c) ≤ conflictBound draws keys (rowsAt S limit p) ∧
      IOP.Consistent sizedNode sizedLeaf 1536 (projectedBatches S limit p keep) := by
  intro keys
  obtain ⟨keep,bound,fixed⟩ := binding_except draws keys (rowsAt S limit p) [] (by
    intro c hc k ne
    obtain ⟨x,hx⟩ := List.exists_mem_of_ne_nil _ ne
    apply List.mem_dedup.mpr
    refine List.mem_flatMap.mpr ⟨c,hc,?_⟩
    exact List.mem_map.mpr ⟨_,(row_mem S limit p).mp hx,rfl⟩)
  refine ⟨keep,bound,?_⟩
  intro h lv cap j x y hx hy
  exact fixed (h,j) x y (reported S limit p hx) (reported S limit p hy)

/-- Fix all the tables at once. Count only successful, well-shaped runs
which those tables fail to explain. A conflict may be inside one batch,
between the two repetitions, or across distinct challenge continuations. -/
theorem projected_oracles_bound (draws : List Coins) :
    let keys := (draws.flatMap fun c => (rows c).map Prod.fst).dedup
    ∃ (initial : IOP.Codeword) (next : Fin 2 → Nat → Message → IOP.Codeword),
      hits draws (fun c => c.Fit ∧
        (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst = true ∧
        ¬ oracleReplay S limit p initial next c) ≤
        conflictBound draws keys (rowsAt S limit p) := by
  intro keys
  obtain ⟨keep,bound,agree⟩ := projected_consistent_except S limit p draws
  obtain ⟨initial,next,works⟩ := projected_oracles S limit p keep agree
  exact ⟨initial,next,(hits.mono_mem draws fun c _ ⟨fit,ok,bad⟩ hc =>
    bad (works c hc fit ok)).trans bound⟩

end Constructions.FlockTyped.Deployed
