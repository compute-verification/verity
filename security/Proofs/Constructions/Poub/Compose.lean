import Proofs.Constructions.Poub.Sound
import Definitions.Poub.Guarantees.RemoteBinding

/-!
# PoUB (P2): the credited bytes' units were present

`present_bound` puts the sampling bound and the sketch bound on one probability space: `Outcome`, the sketch model's,
whose prover's coins are taken to include the challenger's six closing coins. No independence is assumed beyond that
model's own: its coins, its store and what SHA-512 is read over are uniform and independent there, and `SketchHashRandom`,
taken at these coins, says that the sign keys at the prover's seeds are uniform given the closing coins too.

The store is random in the sketch model and fixed in `sampling`, so `sampling` is applied at each store `D` and the bound
averaged; that is why `Stored`, `LiveRun`, `Faithful` and the binding bound are asked at every store. A uniform store
is the ideal model of PoUS's encoding, as `SketchBoundP2` has it.
-/

set_option autoImplicit false
set_option exponentiation.threshold 600

namespace Verity.Constructions.Poub

open _root_.Poub Properties.Poub ResourceAccounting.Remote.Sample ResourceAccounting.Remote.Held
  ResourceAccounting.Remote.Held.Assumptions ResourceAccounting.Remote.Sketch.Assumptions ResourceAccounting.Assumptions
  ResourceAccounting.Guarantees.Remote ResourceAccounting.RateSketch
open ResourceAccounting.Remote.Sketch (Outcome)

variable {B Hs : Type} {κ N K : ℕ}

/-! ## The receipts' units -/

/-- **A receipt's place** determines it and lies in its pass. -/
theorem place_spec {ls : Array Nat} {u : Nat} (hu : u < ls.toList.sum) :
    (place ls u).1 < ls.size ∧ (place ls u).2 < ls[(place ls u).1]! ∧
      u = (ls.toList.take (place ls u).1).sum + (place ls u).2 := by
  obtain ⟨h1, h2, h3, h4⟩ := locate (ends_prefix ls) u hu
  unfold place
  dsimp only
  rw [h4]
  have e : ls.toList[bisectRight (ls.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n))
      (#[], 0)).1 u]! = ls[bisectRight (ls.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n))
      (#[], 0)).1 u]! := by
    rw [getElem!_pos ls.toList _ h1, getElem!_pos ls _ (by simpa using h1), Array.getElem_toList]
  rw [e] at h3
  exact ⟨by simpa using h1, by omega, by omega⟩

/-- The unit of receipt `u` of window `w`. -/
def unitAt (w : WindowRecord) (ls : Array Nat) (u : Nat) : Nat :=
  w.passes[(place ls u).1]!.plan.block (place ls u).2

open Classical in
/-- The units of pass `i` of window `w` among its receipts `us`. -/
noncomputable def unitsOf (N : ℕ) (w : WindowRecord) (ls : Array Nat) (us : Finset ℕ) (i : ℕ) : Finset (Fin N) :=
  Finset.univ.filter fun g => ∃ u ∈ us, (place ls u).1 = i ∧ unitAt w ls u = g

/-! ## The joint outcome -/

/-- The joint space: the sketch model's, the prover's coins `B` and the six closing coins its `β`. -/
abbrev Joint (B Hs : Type) (κ N : ℕ) : Type := Outcome (B × (Fin 6 → Pous.Bits κ)) Hs N 257

/-- What `sampling` calls the other coins: the prover's, and what SHA-512's outputs are read over. -/
abbrev coinsOf (ω : Joint B Hs κ N) : SampleCoins 6 κ (B × Hs) := ((ω.1.1, ω.2.2), ω.1.2)

/-- A strategy at the store `D`. -/
abbrev atStore {β : Type} (A : Joint B Hs κ N → β) (D : ResourceAccounting.RateSketch.Data N 257 0 Sector) :
    SampleCoins 6 κ (B × Hs) → β :=
  fun x => A ((x.1.1, x.2), D, x.1.2)

/-- The store's block `j`: bytes `2,056·(j mod 4)` on of unit `⌊j/4⌋`'s 257 sectors; past the last whole unit, `tail`. -/
def storeOf (tail : ℕ → ByteArray) (D : ResourceAccounting.RateSketch.Data N 257 0 Sector) (j : ℕ) : ByteArray :=
  if h : j / 4 < N then
    ⟨(Array.range P2.BLOCK_BYTES).map fun x =>
      let y := P2.BLOCK_BYTES * (j % 4) + x
      if hy : y / 32 < 257 then
        UInt8.ofFin (D (.inl (⟨j / 4, h⟩, ⟨y / 32, hy⟩)) ⟨y % 32, Nat.mod_lt _ (by norm_num)⟩)
      else 0⟩
  else tail j

/-- What the node's memory and chips held, tick by tick: the physical half of the trace. -/
structure Memory (Ω : Type) (N : ℕ) where
  tick : Ω → ℕ → ℕ
  mem : Ω → ℕ → Finset (Fin N)
  chip : Ω → ℕ → Finset (Fin N)

section
variable [Fintype B] [Fintype Hs] (p : Data N 257 0 Sector → P2Protocol.Params) (c : Data N 257 0 Sector → P2Protocol.Commitment)
  (tail : Data N 257 0 Sector → ℕ → ByteArray) (A : Joint B Hs κ N → P2Protocol.Evidence)

/-- The run at the store of `ω`, as the sampling model reads it. -/
noncomputable abbrev runAt (D : Data N 257 0 Sector) : Run 6 MOST (fun _ => 1024) κ (B × Hs) :=
  run (p D) (c D) (storeOf (tail D) D) (atStore A D)

/-- **The run's trace.** Pass `j` is pass `j mod K` of window `⌊j/K⌋`, `K` the most passes a window holds; the units it
planned are its receipts', and those correct are the receipts the sampling model counts correct (`run`). What memory and
chips held is `M`'s. -/
noncomputable def trace (K : ℕ) (M : Memory (Joint B Hs κ N) N) : Trace (Joint B Hs κ N) where
  blocks := N
  passes := 6 * K
  accepts ω := Accepted (p ω.2.1) (c ω.2.1) (storeOf (tail ω.2.1) ω.2.1) (A ω)
  tick := M.tick
  plan ω j := match P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) with
    | .ok s => unitsOf N (s.record (j / K)) (lengths s (j / K)) (Finset.range (lengths s (j / K)).toList.sum) (j % K)
    | .error _ => ∅
  correct ω j := match P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) with
    | .ok s => if h : j / K < 6 then unitsOf N (s.record (j / K)) (lengths s (j / K))
        ((runAt p c tail A ω.2.1).correct ⟨j / K, h⟩ (coinsOf ω)) (j % K) else ∅
    | .error _ => ∅
  mem := M.mem
  chip := M.chip
  rebuilt _ _ := 0
  disk _ _ := 0
  link _ _ := 0
end

theorem sum_passes (F : ℕ → ℕ) (K : ℕ) :
    ∀ n, ∑ j ∈ Finset.range (n * K), F j = ∑ t ∈ Finset.range n, ∑ i ∈ Finset.range K, F (t * K + i)
  | 0 => by simp
  | n + 1 => by rw [Nat.succ_mul, Finset.sum_range_add, sum_passes F K n, Finset.sum_range_succ]

/-- Receipts of one window whose units are of a store of `N`, counted by pass, are at most their units. -/
theorem card_units {w : WindowRecord} {ls : Array Nat} {us : Finset ℕ} (hus : ∀ u ∈ us, u < ls.toList.sum)
    (hK : ls.size ≤ K) (hw : ∀ i < ls.size, ReadsDistinct w.passes[i]!.plan N ∧ w.passes[i]!.plan.length = ls[i]!) :
    us.card ≤ ∑ i ∈ Finset.range K, (unitsOf N w ls us i).card := by
  classical
  rw [Finset.card_eq_sum_card_fiberwise (f := fun u => (place ls u).1) (t := Finset.range K)
    fun u hu => Finset.mem_coe.2 (Finset.mem_range.2 ((place_spec (hus u hu)).1.trans_le hK))]
  refine Finset.sum_le_sum fun i _ => ?_
  have hinj : Set.InjOn (unitAt w ls) (us.filter fun u => (place ls u).1 = i) := by
    intro u hu v hv huv
    obtain ⟨hu', rfl⟩ := Finset.mem_filter.1 (Finset.mem_coe.1 hu)
    obtain ⟨hv', he⟩ := Finset.mem_filter.1 (Finset.mem_coe.1 hv)
    obtain ⟨a1, a2, a3⟩ := place_spec (hus u hu')
    obtain ⟨-, b2, b3⟩ := place_spec (hus v hv')
    obtain ⟨hd, hl⟩ := hw _ a1
    unfold unitAt at huv
    rw [he] at huv b2 b3
    have := hd.2 _ _ (by rw [hl]; exact a2) (by rw [hl]; exact b2) huv
    omega
  rw [← Finset.card_image_of_injOn hinj]
  refine (Finset.card_le_card (t := (unitsOf N w ls us i).image Fin.val) fun g hg => ?_).trans Finset.card_image_le
  obtain ⟨u, hu, rfl⟩ := Finset.mem_image.1 hg
  obtain ⟨hu', rfl⟩ := Finset.mem_filter.1 hu
  obtain ⟨a1, a2, -⟩ := place_spec (hus u hu')
  obtain ⟨hd, hl⟩ := hw _ a1
  have hlt : unitAt w ls u < N := hd.1 _ (by rw [hl]; exact a2)
  exact Finset.mem_image.2 ⟨⟨_, hlt⟩, Finset.mem_filter.2 ⟨Finset.mem_univ _, u, hu', rfl, rfl⟩, rfl⟩

/-- A replayed window's passes read distinct units of the registration's store. -/
theorem record_plans {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {s : Session.State}
    (hs : P2Protocol.replay p c e = .ok s) {t : ℕ} (ht : t < s.windows.size) :
    ∀ i < (lengths s t).size, ReadsDistinct (s.record t).passes[i]!.plan c.held.reg.units ∧
      (s.record t).passes[i]!.plan.length = (lengths s t)[i]! := by
  intro i hi
  have hg := replay_good hs
  have hi' : InvOn _ _ _ _ _ _ _ _ _ _ := hg.inv
  have hx := hg.extent
  have hsz := (hi'.sizes t ht).1
  have hr := hi'.reads t ht
  rw [hx] at hr
  have hp : i < s.windows[t].plans.size := by simpa [lengths, getElem!_pos s.windows t ht] using hi
  have hq : (s.record t).passes[i]!.plan = s.windows[t].plans[i] := by
    have hrs : i < s.windows[t].roots.size := by omega
    unfold Session.State.record
    simp only [getElem!_pos s.windows t ht]
    rw [getElem!_pos _ i (by simpa using hrs)]
    simp [getElem!_pos s.windows[t].plans i hp]
  rw [hq]
  refine ⟨hr i hp, ?_⟩
  rw [getElem!_pos _ i hi]
  simp [lengths, getElem!_pos s.windows t ht]

/-- **The correct receipts are at most the units correct**, summed over the passes: a pass reads each unit once. -/
theorem good_le_units [Fintype B] [Fintype Hs] {p : Data N 257 0 Sector → P2Protocol.Params}
    {c : Data N 257 0 Sector → P2Protocol.Commitment} {tail : Data N 257 0 Sector → ℕ → ByteArray}
    {A : Joint B Hs κ N → P2Protocol.Evidence} {M : Memory (Joint B Hs κ N) N} {ω : Joint B Hs κ N}
    {s : Session.State} (hs : P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) = .ok s) (h6 : s.windows.size = 6)
    (hN : (c ω.2.1).held.reg.units = N) (hK : ∀ t < 6, (lengths s t).size ≤ K)
    (ha : ∀ t : Fin 6, windowAt (p ω.2.1) (c ω.2.1) (storeOf (tail ω.2.1) ω.2.1) (atStore A ω.2.1) t (coinsOf ω) =
      some (s.record t, lengths s t)) :
    ∑ t, (runAt p c tail A ω.2.1).good t (coinsOf ω) ≤
      ∑ j ∈ Finset.range (6 * K), ((trace p c tail A K M).plan ω j ∩ (trace p c tail A K M).correct ω j).card := by
  rw [sum_passes, ← Fin.sum_univ_eq_sum_range
    (fun t => ∑ i ∈ Finset.range K, ((trace p c tail A K M).plan ω (t * K + i) ∩
      (trace p c tail A K M).correct ω (t * K + i)).card)]
  refine Finset.sum_le_sum fun t _ => ?_
  have hus : ∀ u ∈ (runAt p c tail A ω.2.1).correct t (coinsOf ω), u < (lengths s t).toList.sum := by
    intro u hu
    simp only [runAt, run, ha t, Finset.mem_filter, Finset.mem_range] at hu
    exact hu.1
  have hw := record_plans hs (t := t) (by omega)
  rw [hN] at hw
  refine (Finset.card_le_card fun u hu => (Finset.mem_filter.1 hu).2).trans
    ((card_units hus (hK t t.isLt) hw).trans (Finset.sum_le_sum fun i hi => ?_))
  have hi := Finset.mem_range.1 hi
  have h1 : (t * K + i) / K = t := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (t * K + i) % K = i := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  have e1 : (trace p c tail A K M).plan ω (t * K + i) =
      unitsOf N (s.record t) (lengths s t) (Finset.range (lengths s t).toList.sum) i := by
    simp only [trace, hs, h1, h2]
  have e2 : (trace p c tail A K M).correct ω (t * K + i) =
      unitsOf N (s.record t) (lengths s t) ((runAt p c tail A ω.2.1).correct t (coinsOf ω)) i := by
    simp only [trace, hs, h1, h2, t.isLt, dite_true]
  rw [e1, e2]
  refine Finset.card_le_card (Finset.subset_inter (fun g hg => ?_) (Finset.Subset.refl _))
  obtain ⟨-, u, hu, h⟩ := Finset.mem_filter.1 hg
  exact Finset.mem_filter.2 ⟨Finset.mem_univ _, u, Finset.mem_range.2 (hus u hu), h⟩

/-- **The receipts' binding term is at most `bind` at every store** (premise): the probability that some opened receipt
is presented with an accepted row other than the one its root holds. -/
def BindingBelow [Fintype B] [Fintype Hs] (p : Data N 257 0 Sector → P2Protocol.Params)
    (c : Data N 257 0 Sector → P2Protocol.Commitment) (tail : Data N 257 0 Sector → ℕ → ByteArray)
    (A : Joint B Hs κ N → P2Protocol.Evidence) (bind : ℝ) : Prop :=
  ∀ D, ((receipts (p D) (c D) (atStore A D)).binding
    (ResourceAccounting.SecurityProofs.Remote.RawSample.openings (runAt p c tail A D))).toReal ≤ bind

/-- The joint space as a store, and the sampling model's coins. -/
def splitStore : Joint B Hs κ N ≃ Data N 257 0 Sector × SampleCoins 6 κ (B × Hs) where
  toFun ω := (ω.2.1, coinsOf ω)
  invFun x := ((x.2.1.1, x.2.2), x.1, x.2.1.2)
  left_inv _ := rfl
  right_inv _ := rfl

/-- `credited_bound` on the joint space: at each store, and so on average over them. -/
theorem credited_joint [Fintype B] [Fintype Hs] {p : Data N 257 0 Sector → P2Protocol.Params}
    {c : Data N 257 0 Sector → P2Protocol.Commitment} {tail : Data N 257 0 Sector → ℕ → ByteArray}
    {Ch : Joint B Hs κ N → Closes} {A : Joint B Hs κ N → P2Protocol.Evidence} {bind : ℝ}
    (stored : ∀ D, Stored (c D).held.reg (storeOf (tail D) D))
    (live : ∀ D, LiveRun (p D) (c D) (storeOf (tail D) D) (atStore A D)) (ops : OpOfBytes)
    (decoded : ∀ ω, Decoded (A ω).log) (faithful : ∀ D, Faithful (atStore Ch D) coinsAt)
    (binding : BindingBelow p c tail A bind) :
    Pouw.pr (fun ω : Joint B Hs κ N => ¬ StoreBreak (c ω.2.1).held.reg (storeOf (tail ω.2.1) ω.2.1) (A ω) ∧
      ¬ CloseBreak (p ω.2.1) (c ω.2.1) (Ch ω) (A ω) ∧ ∃ out prof, verify (p ω.2.1) (c ω.2.1) (A ω) = .accept out prof ∧
        P2.UNIT_BYTES * ∑ t, (runAt p c tail A ω.2.1).good t (coinsOf ω) < out.qBytes) ≤ 1 / 2 ^ 40 + bind := by
  have hnn : (0 : ℝ) ≤ 1 / 2 ^ 40 + bind := by
    have h0 : Nonempty (Data N 257 0 Sector) := ⟨fun _ _ => 0⟩
    have := ENNReal.toReal_nonneg.trans (binding h0.some)
    positivity
  refine (Pouw.pr_equiv splitStore fun x : Data N 257 0 Sector × SampleCoins 6 κ (B × Hs) =>
    ¬ StoreBreak (c x.1).held.reg (storeOf (tail x.1) x.1) (atStore A x.1 x.2) ∧
      ¬ CloseBreak (p x.1) (c x.1) (atStore Ch x.1 x.2) (atStore A x.1 x.2) ∧ ∃ out prof, verify (p x.1) (c x.1) (atStore A x.1 x.2) = .accept out prof ∧
        P2.UNIT_BYTES * ∑ t, (runAt p c tail A x.1).good t x.2 < out.qBytes).le.trans ?_
  exact Pouw.pr_prod_le _ _ hnn fun D =>
    (credited_bound (stored D) (live D) ops (fun x => decoded _) (faithful D)).trans (add_le_add le_rfl (binding D))

/-- An event that, where every correct receipt's unit was present, is in `E₁`, costs `E₁` and the sketch bound. -/
theorem union_sketch {Ω : Type} [Fintype Ω] {T : Trace Ω} {E E₁ : Ω → Prop} {δ₁ δ₂ : ℝ} (h1 : Pouw.pr E₁ ≤ δ₁)
    (h2 : SketchBound T δ₂) (h : ∀ ω, E ω → T.accepts ω ∧ ((∀ p < T.passes, ∀ j ∈ T.correct ω p,
      ∃ t, T.tick ω p ≤ t ∧ t < T.tick ω (p + 1) ∧ j ∈ T.present ω t) → E₁ ω)) : Pouw.pr E ≤ δ₁ + δ₂ := by
  refine (Pouw.pr_mono fun ω hE => ?_).trans ((Pouw.pr_or_le _ _).trans (add_le_add h1 h2))
  exact Classical.or_iff_not_imp_right.2 fun hn =>
    (h ω hE).2 (Classical.byContradiction fun hc => hn ⟨(h ω hE).1, hc⟩)

/-- Where every correct receipt's unit was present, the correct receipts are at most the units the passes read. -/
theorem good_le_reads [Fintype B] [Fintype Hs] {p : Data N 257 0 Sector → P2Protocol.Params}
    {c : Data N 257 0 Sector → P2Protocol.Commitment} {tail : Data N 257 0 Sector → ℕ → ByteArray}
    {A : Joint B Hs κ N → P2Protocol.Evidence} {M : Memory (Joint B Hs κ N) N}
    (units : ∀ D, (c D).held.reg.units = N) (live : ∀ D, LiveRun (p D) (c D) (storeOf (tail D) D) (atStore A D))
    (passes : ∀ ω, (trace p c tail A K M).accepts ω → ∀ s, P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) = .ok s →
      ∀ t < 6, (lengths s t).size ≤ K) {ω : Joint B Hs κ N} (ha : (trace p c tail A K M).accepts ω)
    (hall : ∀ j < (trace p c tail A K M).passes, ∀ g ∈ (trace p c tail A K M).correct ω j,
      ∃ τ, (trace p c tail A K M).tick ω j ≤ τ ∧ τ < (trace p c tail A K M).tick ω (j + 1) ∧
        g ∈ (trace p c tail A K M).present ω τ) :
    ∑ t, (runAt p c tail A ω.2.1).good t (coinsOf ω) ≤ (trace p c tail A K M).reads ω (6 * K) := by
  have ha' : Accepted (p ω.2.1) (c ω.2.1) (storeOf (tail ω.2.1) ω.2.1) (atStore A ω.2.1 (coinsOf ω)) := ha
  obtain ⟨⟨out, prof, hv⟩, -⟩ := id ha'
  obtain ⟨s, -, -, hs, -, h6, -⟩ := relation_of_accept hv
  refine (good_le_units (M := M) hs h6 (units _) (passes ω ha s hs)
    fun t => windowAt_run (live ω.2.1) ha' hs t).trans (Finset.sum_le_sum fun j hj => ?_)
  refine Finset.card_le_card fun g hg => ?_
  obtain ⟨τ, h1, h2, h3⟩ := hall j (Finset.mem_range.1 hj) g (Finset.mem_inter.1 hg).2
  exact Finset.mem_inter.2 ⟨hg, Finset.mem_biUnion.2 ⟨τ, Finset.mem_Ico.2 ⟨h1, h2⟩, h3⟩⟩

/-- **The credited bytes' units were present, for the run.** Over the joint space, the probability that the check
accepts a log with no break of the store's root or of the close in it, and publishes more bytes than 8,224 for each unit a pass of the
run read (`Trace.reads`: a unit of the pass's plan with a correct receipt, in node memory or on a chip at a tick of the
pass), is at most `error`: `2^-40`, plus a bound `bind` on the receipts' binding term, plus the sketch term. A unit is
counted once for each pass that read it. Premises, each once:

* of the store, at every `D`: `stored`, and `units`, its count;
* of the run, at every store: `live` (`LiveRun`), `binding`, and `passes`: at most `K` a window; and `decoded`;
* of the challenger `Ch`, at every store: `faithful`; of the code: `ops` (`OpOfBytes`, open);
* of the device and SHA-512 (`sketch`): `rank`, `seeds`, `queries`, `oracle`, `budget`, `receipted`, `present`, the last
  two of this run's trace. They are at 16 sign rows, so a registration of 64 meets `receipted` only vacuously.

Present is less than read from memory: no charge is taken for what stayed on a chip, was rebuilt, or came over a link. -/
theorem present_bound [Fintype B] [Fintype Hs] {p : Data N 257 0 Sector → P2Protocol.Params}
    {c : Data N 257 0 Sector → P2Protocol.Commitment} {tail : Data N 257 0 Sector → ℕ → ByteArray}
    {A : Joint B Hs κ N → P2Protocol.Evidence} {M : Memory (Joint B Hs κ N) N} {bind ε : ℝ} {S L q Q : ℕ}
    {G qtot : Fin (6 * K) → ℕ}
    {V : ResourceAccounting.Remote.Sketch.Run (B × (Fin 6 → Pous.Bits κ)) Hs (6 * K) N 257 512 S L q 16 G}
    (stored : ∀ D, Stored (c D).held.reg (storeOf (tail D) D)) (units : ∀ D, (c D).held.reg.units = N)
    (live : ∀ D, LiveRun (p D) (c D) (storeOf (tail D) D) (atStore A D)) {Ch : Joint B Hs κ N → Closes}
    (ops : OpOfBytes) (decoded : ∀ ω, Decoded (A ω).log) (faithful : ∀ D, Faithful (atStore Ch D) coinsAt)
    (binding : BindingBelow p c tail A bind)
    (passes : ∀ ω, (trace p c tail A K M).accepts ω → ∀ s, P2Protocol.replay (p ω.2.1) (c ω.2.1) (A ω) = .ok s →
      ∀ t < 6, (lengths s t).size ≤ K)
    (hε : 0 ≤ ε) (rank : SketchRank 16 257 12 (ENNReal.ofReal ε)) (seeds : ∑ j, G j ≤ Q + 6 * K)
    (queries : ∑ j, qtot j ≤ Q) (oracle : SketchHashRandom V (((Q : ℝ) + (6 * K : ℕ)) ^ 2 / 2 ^ 257))
    (budget : KeyBudget V qtot) (receipted : Receipted V (trace p c tail A K M))
    (present : Present V (trace p c tail A K M)) :
    Pouw.pr (fun ω : Joint B Hs κ N => ¬ StoreBreak (c ω.2.1).held.reg (storeOf (tail ω.2.1) ω.2.1) (A ω) ∧
        ¬ CloseBreak (p ω.2.1) (c ω.2.1) (Ch ω) (A ω) ∧ ∃ out prof, verify (p ω.2.1) (c ω.2.1) (A ω) = .accept out prof ∧
          P2.UNIT_BYTES * (trace p c tail A K M).reads ω (6 * K) < out.qBytes) ≤ error bind ε Q (6 * K) N := by
  have h1 := credited_joint stored live ops decoded faithful binding
  have h2 := sketch hε (le_refl (6 * K)) rank seeds queries oracle budget receipted present
  refine (union_sketch h1 h2 fun ω h => ?_).trans_eq rfl
  obtain ⟨hnb, hcb, out, prof, hv, hq⟩ := h
  refine ⟨⟨⟨out, prof, hv⟩, hnb⟩, fun hall => ⟨hnb, hcb, out, prof, hv, lt_of_le_of_lt ?_ hq⟩⟩
  exact Nat.mul_le_mul_left _ (good_le_reads units live passes ⟨⟨out, prof, hv⟩, hnb⟩ hall)

/-! ## Open: what stands between `present_bound` and a bound on bandwidth -/

/-- **The binding bound at the draw the check makes, open.** `ReceiptsBindingOfCR` with its keyed sample replaced by the
raw one (`RawSample.openings`): under SHA-512's collision resistance at each window's fork finder, the binding term is at
most `Σ_t √(|L_t|·s_t·(q_t²/2^513 + split_t))`. Its fork argument reads only which receipts a window opens, so it should
carry over; it is proved in the deployed tree for the keyed sample alone. It would still leave `split_t`, the chance that
two continuations have different roots, to be bounded from `LiveRun`. It quantifies over every run model `D`, receipts
`R`, superset `L` of the openings and budget `q`. It does not reduce to one run's collision finder, as Flock's `found`
does: the binding term compares a presented row with the row the root holds over continuations (`Receipts.held`), so a
collision needs two continuations, hence the square root. `store_bind` is about PoUS's tree, not the receipts'. -/
def RawBindingBound : Prop :=
  ∀ {n m : ℕ} {s : Fin n → ℕ} {κ : ℕ} {X : Type} [Fintype X] [Nonempty X] (D : Run n m s κ X) (R : Receipts n κ X)
    (L : Fin n → Finset ℕ) (q : Fin n → ℕ),
    (∀ t ω, ResourceAccounting.SecurityProofs.Remote.RawSample.openings D t ω ⊆ L t) →
    (∀ t, Claims.StrictBirthday (fun u => (R.hash u).bytes)
      (R.finder (ResourceAccounting.SecurityProofs.Remote.RawSample.openings D) t (q t))) →
    (R.binding (ResourceAccounting.SecurityProofs.Remote.RawSample.openings D)).toReal ≤
      ∑ t, √((L t).card * s t * ((q t : ℝ) ^ 2 / 2 ^ (513 : ℝ) +
        (R.split (ResourceAccounting.SecurityProofs.Remote.RawSample.openings D) t).toReal))

/-- **The charges, open.** On an accepted outcome, the units a pass read (`Trace.read`) are at most those it moved from
memory onto a chip (`moved`), those on a chip when it opened, and those rebuilt, read from disk or brought in over a link
during it. With it `present_bound` would bound the bytes moved. `Present` doesn't give it: that counts a unit which lay in
memory through the pass and was never moved. -/
def ReadsCharged {Ω : Type} (T : Trace Ω) (moved : Ω → ℕ → Finset (Fin T.blocks)) : Prop :=
  ∀ ω, T.accepts ω → ∀ j < T.passes, (T.read ω j).card ≤ (moved ω j).card + (T.chip ω (T.tick ω j)).card +
    «over» T.rebuilt ω (T.tick ω j) (T.tick ω (j + 1)) + «over» T.disk ω (T.tick ω j) (T.tick ω (j + 1)) +
    «over» T.link ω (T.tick ω j) (T.tick ω (j + 1))

end Verity.Constructions.Poub
