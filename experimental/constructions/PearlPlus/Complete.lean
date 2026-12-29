import constructions.PearlPlus.Converse
import constructions.PearlPlus.Open

/-! An honest run is accepted (`honestRunAccepted`), at every scheme whose sample draws below the total
    (`SampleBelow`) and every work it serves (`Servable`): each drawn tile's honest opening satisfies its
    equation, and `checks_of_equations` gives the check. ONE execution of the honest prover; no assumption. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution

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

variable {S : Scheme} {w : Work}

/-- The honest ticket lays out the work's tiles, each with its call. -/
theorem tiles_ticket (salt : Nat) :
    tiles S (w.ticket S salt) = (w.laid S).map fun x => (x.1, x.2.1) := by
  simp only [tiles, Work.ticket, Work.laid, List.flatMap_map, List.map_flatMap, List.map_map]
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

private theorem zip_mapM {α β : Type} (f : α → Option β) : ∀ (l : List α) (l' : List β), l.mapM f = some l' →
    ∀ x ∈ l.zip l', f x.1 = some x.2
  | [], _, _, x, h => by simp at h
  | a :: l, l', e, x, h => by
    rw [List.mapM_cons] at e
    cases fa : f a with
    | none => simp [fa] at e
    | some b =>
      cases fl : l.mapM f with
      | none => simp [fa, fl] at e
      | some bs =>
        simp [fa, fl] at e
        subst e
        rw [List.zip_cons_cons] at h
        rcases List.mem_cons.1 h with rfl | h
        · exact fa
        · exact zip_mapM f l bs fl x h

private theorem mapM_length {α β : Type} (f : α → Option β) : ∀ (l : List α) (l' : List β), l.mapM f = some l' →
    l'.length = l.length
  | [], l', e => by cases e; rfl
  | a :: l, l', e => by
    rw [List.mapM_cons] at e
    cases fa : f a with
    | none => simp [fa] at e
    | some b =>
      cases fl : l.mapM f with
      | none => simp [fa, fl] at e
      | some bs =>
        simp [fa, fl] at e
        subst e
        simp [mapM_length f l bs fl]

/-- **The honest opening satisfies its tile's equation**, at every tile of a servable work. -/
theorem honest_equation {c1 : Message} (sv : Servable S w c1) {u : Nat} (lt : u < (w.laid S).length) :
    ∃ o inBound, w.opening S (S.salt (unword c1) (w.operands.map S.commit)) u = some o ∧
      Equation S (w.operands.map S.commit) (S.salt (unword c1) (w.operands.map S.commit))
        (w.ticket S (S.salt (unword c1) (w.operands.map S.commit))) u o inBound := by
  obtain ⟨⟨c, g, a, b⟩, hu⟩ : ∃ x, (w.laid S)[u]? = some x := ⟨_, List.getElem?_eq_getElem lt⟩
  have mem : (c, g, a, b) ∈ w.laid S := List.mem_of_getElem? hu
  obtain ⟨words, hp, hrule⟩ := sv.admissible _ g _ _ mem
  obtain ⟨rowsIn, colsIn⟩ := sv.inRange _ g _ _ mem
  obtain ⟨call, mcall, rfl, rfl, rfl⟩ := mem_laid mem
  have hop : call.1 < w.operands.length := sv.declared call mcall
  refine ⟨_, S.within call.2.1 g words, by simp [Work.opening, hu]; rfl, ⟨call.1, S.commit call.2.2, call.2.1⟩, g,
    S.commit (w.operands[call.1]?.getD []), words, ?_, ?_, ?_, ?_, ?_, ?_, hrule, rfl⟩
  · rw [tiles_ticket, List.getElem?_map, hu]; rfl
  · simp [List.getElem?_eq_getElem hop]
  · exact opensAll_rows sv.opens _ _ g.rows rowsIn
  · exact opensAll_rows sv.opens _ _ g.cols colsIn
  · simpa [rowsAt, List.map_map, Function.comp_def] using hp
  · refine sv.opens _ _ _ _ ?_
    rw [Work.leaves, List.getElem?_mapIdx, hu]
    simp [hp]

private theorem mapM_some {α β : Type} (f : α → Option β) (g : α → β) : ∀ l : List α, (∀ x ∈ l, f x = some (g x)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    rw [List.mapM_cons, h a List.mem_cons_self, mapM_some f g l fun x m => h x (List.mem_cons_of_mem _ m)]
    rfl

private theorem mem_zip_map {α β : Type} (g : α → β) : ∀ (l : List α) (x : α × β), x ∈ l.zip (l.map g) →
    x.1 ∈ l ∧ x.2 = g x.1
  | [], _, h => by simp at h
  | a :: l, x, h => by
    rw [List.map_cons, List.zip_cons_cons] at h
    rcases List.mem_cons.mp h with rfl | h
    · exact ⟨List.mem_cons_self, rfl⟩
    · exact ⟨List.mem_cons_of_mem _ (mem_zip_map g l x h).1, (mem_zip_map g l x h).2⟩

/-- No opening, where the work has no tile. -/
def blank : Opening := ⟨[], [], [], []⟩

/-- **An honest run is accepted.** At every scheme whose sample draws below the total, for every servable work
    and both challenges at their widths, the honest prover's run is accepted. ONE execution. -/
theorem honestRunAccepted (below : SampleBelow S) (saltBits sampleBits : Nat) :
    HonestRunAccepted S saltBits sampleBits := by
  intro w c1 c2 h1 h2 sv
  have small : ∀ u ∈ picks S (w.ticket S (S.salt (unword c1) (w.operands.map S.commit))) (unword c2),
      u < (w.laid S).length := by
    intro u mu
    obtain ⟨n, hn, rfl⟩ := List.mem_map.1 mu
    have lt := owner_lt (weights S _) n (below _ _ _ sv.ticketed n hn)
    simpa [weights, tiles_ticket] using lt
  have each := fun u mu => honest_equation sv (small u mu)
  generalize hsalt : S.salt (unword c1) (w.operands.map S.commit) = salt at small each
  have hg : ∀ u ∈ picks S (w.ticket S salt) (unword c2), w.opening S salt u = some ((w.opening S salt u).getD blank) :=
    fun u mu => by
      obtain ⟨o, -, ho, -⟩ := each u mu
      simp [ho]
  have hopen : w.openings S c1 c2 = some (enc S.width (unframes (((picks S (w.ticket S salt) (unword c2)).map
      fun u => (w.opening S salt u).getD blank).map Opening.words))) := by
    simp only [Work.openings, hsalt]
    rw [mapM_some _ (fun u => ((w.opening S salt u).getD blank).words) _ fun u mu => by rw [hg u mu]; rfl]
    simp [List.map_map, Function.comp_def]
  rw [verdict_eq]
  simp only [h1, h2, ↓reduceIte]
  show (w.form S c1).bind _ = _
  rw [show w.form S c1 = some (enc S.width (w.ticket S salt).words) by simp [Work.form, hsalt], Option.bind_some]
  show (w.openings S c1 c2).bind _ = _
  rw [hopen, Option.bind_some]
  show some [(checks S _ _ _ _ _).isSome] = some [true]
  have ht := sv.ticket _ (show w.form S c1 = some (enc S.width (w.ticket S salt).words) by simp [Work.form, hsalt])
  rw [hsalt] at ht
  rw [sv.declaration, ht, sv.openings c2 _ _ hopen rfl]
  have hold : ∀ x ∈ (picks S (w.ticket S salt) (unword c2)).zip
      ((picks S (w.ticket S salt) (unword c2)).map fun u => (w.opening S salt u).getD blank),
      ∃ b, Equation S (w.operands.map S.commit) (S.salt (unword c1) (w.operands.map S.commit)) (w.ticket S salt)
        x.1 x.2 b := fun x mx => by
    obtain ⟨mu, e⟩ := mem_zip_map _ _ x mx
    obtain ⟨o, b, ho, eq⟩ := each x.1 mu
    refine ⟨b, ?_⟩
    rw [hsalt, e, ho]
    exact eq
  rw [checks_of_equations (w.operands.map S.commit) (unword c1) (unword c2) (w.ticket S salt) _
    (hsalt ▸ sv.ticketed) (by simp) hold]

/-- The toy sample draws below the total. -/
theorem Toy.sampleBelow : SampleBelow Toy.scheme := by
  intro source words W hW n hn
  obtain ⟨j, -, rfl⟩ := List.mem_map.1 hn
  exact Nat.mod_lt _ hW

/-- **The toy scheme's honest run is accepted**, for every servable work and both challenges at their widths. -/
theorem Toy.honestRunAccepted (saltBits sampleBits : Nat) : HonestRunAccepted Toy.scheme saltBits sampleBits :=
  PearlPlus.honestRunAccepted Toy.sampleBelow saltBits sampleBits

end Constructions.PearlPlus
