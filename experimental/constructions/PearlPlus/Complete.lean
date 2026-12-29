import constructions.PearlPlus.Converse
import constructions.PearlPlus.Open

/-! An honest run is accepted (`complete`), at every scheme whose sample draws below the total
    (`SampleBelow`) and every work it serves (`Servable`): each drawn tile's honest opening satisfies its
    equation, and `checks_of_holds` gives the check. ONE execution of the honest prover; no assumption. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution

/-- The sample draws below the total, at every total above 0. -/
def SampleBelow (S : Scheme) : Prop :=
  ∀ source words W, 0 < W → ∀ n ∈ S.sample source words W, n < W

theorem owner_lt : ∀ (ws : List Nat) (n : Nat), n < ws.sum → owner ws n < ws.length
  | [], _, h => by simp at h
  | w :: ws, n, h => by
    rw [List.sum_cons] at h
    simp only [owner, List.length_cons]
    split
    · omega
    · have := owner_lt ws (n - w) (by omega)
      omega

variable {S : Scheme} {w : Witness}

/-- The honest ticket lays out the work's tiles, each with its call. -/
theorem tiles_ticket (salt : Nat) :
    tiles S (w.ticket S salt) = (w.laid S).map fun x => (x.1, x.2.1) := by
  simp only [tiles, Witness.ticket, Witness.laid, List.flatMap_map, List.map_flatMap, List.map_map]
  rfl

theorem mem_laid {c : Call} {g : Tile} {a b : List (List Nat)} (h : (c, g, a, b) ∈ w.laid S) :
    ∃ call ∈ w.calls, c = ⟨call.1, S.commit a, call.2.1⟩ ∧ a = call.2.2 ∧ b = w.operands[call.1]?.getD [] := by
  obtain ⟨call, mem, h⟩ := List.mem_flatMap.1 h
  obtain ⟨g', -, e⟩ := List.mem_map.1 h
  cases e
  exact ⟨call, mem, rfl, rfl, rfl⟩

private theorem opensAll_rows (opens : ∀ domain vs i v, vs[i]? = some v → S.opens domain (S.commit vs) i v (S.path vs i) = true)
    (domain : List Nat) (m : List (List Nat)) :
    ∀ is : List Nat, (∀ i ∈ is, i < m.length) →
      opensAll S domain (S.commit m) is (is.map fun i => (m[i]?.getD [], S.path m i)) = true
  | [], _ => rfl
  | i :: is, all => by
    simp only [List.map_cons, opensAll, Bool.and_eq_true]
    refine ⟨opens _ _ _ _ ?_, opensAll_rows opens domain m is fun j mj => all j (List.mem_cons_of_mem _ mj)⟩
    rw [List.getElem?_eq_getElem (all i List.mem_cons_self)]
    rfl

/-- **The honest opening satisfies its tile's equation**, at every tile of a servable work. -/
theorem honest_holds {c1 : Message} (sv : Servable S w c1) {u : Nat} (lt : u < (w.laid S).length) :
    ∃ o inBound, w.opening S (S.salt (unword c1) (w.operands.map S.commit)) u = some o ∧
      Tile.Holds S (w.operands.map S.commit) (S.salt (unword c1) (w.operands.map S.commit))
        (w.ticket S (S.salt (unword c1) (w.operands.map S.commit))) u o inBound := by
  obtain ⟨⟨c, g, a, b⟩, hu⟩ : ∃ x, (w.laid S)[u]? = some x := ⟨_, List.getElem?_eq_getElem lt⟩
  have mem : (c, g, a, b) ∈ w.laid S := List.mem_of_getElem? hu
  obtain ⟨words, hp, hrule⟩ := sv.admissible _ g _ _ mem
  obtain ⟨rowsIn, colsIn⟩ := sv.inRange _ g _ _ mem
  obtain ⟨call, mcall, rfl, rfl, rfl⟩ := mem_laid mem
  have hop : call.1 < w.operands.length := sv.declared call mcall
  refine ⟨_, S.within call.2.1 g words, by simp [Witness.opening, hu]; rfl, ⟨call.1, S.commit call.2.2, call.2.1⟩, g,
    S.commit (w.operands[call.1]?.getD []), words, ?_, ?_, ?_, ?_, ?_, ?_, hrule, rfl⟩
  · rw [tiles_ticket, List.getElem?_map, hu]; rfl
  · simp [List.getElem?_eq_getElem hop]
  · exact opensAll_rows sv.opens _ _ g.rows rowsIn
  · exact opensAll_rows sv.opens _ _ g.cols colsIn
  · simpa [rowsAt, List.map_map, Function.comp_def] using hp
  · refine sv.opens _ _ _ _ ?_
    rw [Witness.leaves, List.getElem?_mapIdx, hu]
    simp [hp]

/-- **An honest run is accepted.** At every scheme whose sample draws below the total, for every servable work
    and both challenges at their widths, the honest prover's run is accepted. ONE execution. -/
theorem complete (below : SampleBelow S) (saltBits sampleBits : Nat) :
    Complete S saltBits sampleBits := by
  intro w c1 c2 h1 h2 sv
  have small : ∀ u ∈ picks S (w.ticket S (S.salt (unword c1) (w.operands.map S.commit))) (unword c2),
      u < (w.laid S).length := by
    intro u mu
    obtain ⟨n, hn, rfl⟩ := List.mem_map.1 mu
    have lt := owner_lt (weights S _) n (below _ _ _ sv.ticketed n hn)
    simpa [weights, tiles_ticket] using lt
  have each := fun u mu => honest_holds sv (small u mu)
  generalize hsalt : S.salt (unword c1) (w.operands.map S.commit) = salt at small each
  obtain ⟨os, hos⟩ : ∃ os : List TileOpening, (picks S (w.ticket S salt) (unword c2)).mapM (w.opening S salt) = some os :=
    Option.isSome_iff_exists.mp (mapM_isSome _ _ fun u mu => by obtain ⟨o, -, ho, -⟩ := each u mu; simp [ho])
  have hos := mapM_eq_some.mp hos
  have form : w.form S c1 = some (enc S.width (w.ticket S salt).words) := by simp [Witness.form, hsalt]
  have hopen : w.openings S c1 c2 = some (enc S.width (unframes (os.map TileOpening.words))) := by
    have words : (picks S (w.ticket S salt) (unword c2)).mapM (fun u => (w.opening S salt u).map TileOpening.words) =
        some (os.map TileOpening.words) := mapM_eq_some.mpr (by
      simpa [Function.comp_def] using congrArg (List.map (Option.map TileOpening.words)) hos)
    simp only [Witness.openings, hsalt, words, Option.map_some]
  have ht := sv.ticket _ form
  rw [hsalt] at ht
  rw [verdict_eq, ite_eq_left h1, show honest S w [[c1]] = _ from form, Option.bind_some, ite_eq_left h2,
    show honest S w [[c1], [c1, c2]] = _ from hopen, Option.bind_some]
  show some [(checks S _ _ _ _ _).isSome] = some [true]
  rw [sv.declaration, ht, sv.openings c2 _ _ hopen rfl, checks_of_holds _ _ _ (w.ticket S salt) os (hsalt ▸ sv.ticketed)
    (by simpa using (congrArg List.length hos).symm) fun x mx => ?_]
  obtain ⟨mu, e⟩ := mem_zip_some _ hos x mx
  obtain ⟨o, b, ho, eq⟩ := each x.1 mu
  cases ho.symm.trans e
  exact ⟨b, hsalt ▸ eq⟩

/-- The toy sample draws below the total. -/
theorem Toy.sampleBelow : SampleBelow Toy.scheme := by
  intro source words W hW n hn
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hn
  exact Nat.mod_lt _ hW

/-- **The toy scheme's honest run is accepted**, for every servable work and both challenges at their widths. -/
theorem Toy.complete (saltBits sampleBits : Nat) : Complete Toy.scheme saltBits sampleBits :=
  PearlPlus.complete Toy.sampleBelow saltBits sampleBits

end Constructions.PearlPlus
