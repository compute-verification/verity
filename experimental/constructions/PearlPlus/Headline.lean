module

public import constructions.PearlPlus.Sound
public import constructions.PearlPlus.Count

/-! The headline: a COUNT over the verifier's two challenges, for any one prover. The runs accepted
    while the excluded tiles hold the run's own share of the tickets are at most a stated share. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity

variable (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d : Message) (sources : List Message)

/-- **A tile the prover opens**: at the first challenge c1, tile u's equation holds within the bound on
    an opening the prover sends at some listed sample. Exclude tiles without such an opening. This is a
    property of the prover and c1; no one sample is in it. -/
def CanOpenWithinBound (c1 : Message) (u : Nat) : Prop :=
  ∃ c2 ∈ sources, ∃ ticket openings T fs ws, σ [[c1]] = some ticket ∧
    σ [[c1], [c1, c2]] = some openings ∧ readTicket (dec S.width ticket) = some T ∧
    accepts S d c1 ticket c2 openings = true ∧ frames (dec S.width openings) = some fs ∧
    (u, ws) ∈ (picks S T (unword c2)).zip fs ∧
    tileCheck S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u ws = some true

variable {S σ d sources}

/-- **An opened tile is correct**: values exist behind the ticket's roots and the declared root that
    satisfy the tile's equation within the bound, and the prover sends them at some sample. -/
theorem CanOpenWithinBound.holds {c1 : Message} {u : Nat} (h : CanOpenWithinBound S σ d sources c1 u) :
    ∃ ticket T o, σ [[c1]] = some ticket ∧ readTicket (dec S.width ticket) = some T ∧
      Tile.Holds S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o true := by
  obtain ⟨_, _, ticket, _, T, _, _, e1, _, hT, _, _, _, check⟩ := h
  obtain ⟨_, _, o, _, _, eq⟩ := tileCheck_opening check
  exact ⟨ticket, T, o, e1, hT, eq⟩

variable (S σ d sources)

/-- The tickets on excluded tiles, under the ticket T of the first challenge c1. -/
def excludedPosition (c1 : Message) (T : Ticket) (n : Nat) : Prop :=
  ¬CanOpenWithinBound S σ d sources c1 (owner (weights S T) n)

/-- **The excluded tiles hold the run's share of the tickets**: at least `num x / den` of them, x the
    number of the run's draws found over the bound. -/
def Short (num : Nat → Nat) (den : Nat) (c1 c2 : Message) : Prop :=
  ∃ ticket openings T, σ [[c1]] = some ticket ∧ σ [[c1], [c1, c2]] = some openings ∧
    readTicket (dec S.width ticket) = some T ∧
    num (over S d c1 ticket c2 openings) * total S T ≤
      hits (List.range (total S T)) (excludedPosition S σ d sources c1 T) * den

variable {S σ d sources}

/-- The draws on tiles that are not opened are among the draws found over the bound. -/
private theorem caught (G : Nat → Prop) (f : Nat × List Nat → Option Bool) (us : List Nat) (fs : List (List Nat))
    (vs : List Bool) (len : fs.length = us.length) (good : ∀ x ∈ us.zip fs, f x = some true → G x.1)
    (h : (us.zip fs).mapM f = some vs) : hits us (fun u => ¬G u) ≤ vs.count false := by
  have all := mapM_eq_some.mp h
  have e : hits (us.zip fs) (fun x => f x = some false) = vs.count false := by
    have := hits_map f (us.zip fs) (· = some false)
    rw [← this, all, hits_map, List.count]
    exact hits.count _ _ fun b => by simp
  rw [← e]
  conv => lhs; rw [← List.map_fst_zip (l₁ := us) (l₂ := fs) (Nat.le_of_eq len.symm), hits_map]
  refine hits.mono_mem _ fun x mem no => ?_
  obtain ⟨b, -, hb⟩ := List.mem_map.mp (all ▸ List.mem_map_of_mem mem)
  cases b with
  | false => exact hb.symm
  | true => exact absurd (good x mem hb.symm) no

/-- **The draws on excluded tiles are found over the bound.** ONE execution: in an accepted run, each
    ticket drawn on a tile the prover opens at no sample is one of the run's draws over the bound. -/
theorem draws_caught {c1 c2 ticket : Message} {T : Ticket} (e1 : σ [[c1]] = some ticket)
    (hT : readTicket (dec S.width ticket) = some T) (mem : c2 ∈ sources)
    (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    hits (S.sample (unword c2) T.words (total S T)) (excludedPosition S σ d sources c1 T) ≤
      ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0 := by
  obtain ⟨tk, os, T', f1, f2, -, hT', -, yes, -⟩ := accepted saltBits sampleBits σ ok
  cases Option.some.inj (e1.symm.trans f1)
  cases Option.some.inj (hT.symm.trans hT')
  obtain ⟨vs, hv⟩ := Option.isSome_iff_exists.mp yes
  obtain ⟨T'', fs, hT'', hf, -, len, all⟩ := verdicts_some hv
  cases Option.some.inj (hT.symm.trans hT'')
  simp only [f2, Option.map_some, Option.getD_some, over, hv]
  have few := caught (CanOpenWithinBound S σ d sources c1) _ (picks S T (unword c2)) fs vs len (fun x m check =>
    ⟨c2, mem, ticket, os, T, fs, x.2, e1, f2, hT, yes, hf, m, check⟩) all
  rw [picks, hits_map] at few
  exact few

/-- **The headline at one first challenge**, its ticket sent and read. COUNT over the sources. -/
theorem headline_at {c1 ticket : Message} {T : Ticket} (e1 : σ [[c1]] = some ticket)
    (hT : readTicket (dec S.width ticket) = some T) (t η : Nat) (num : Nat → Nat) (den cap : Nat)
    (within : Within (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) η)
    (small : ∀ x, num x ≤ den → miss den (num x) t x ≤ cap) :
    hits sources (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true] ∧
        num (((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0) * total S T ≤
          hits (List.range (total S T)) (excludedPosition S σ d sources c1 T) * den) * den ^ t ≤
      cap * sources.length + η * den ^ t := by
  by_cases positive : 0 < total S T
  · exact sampled (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) η positive within
      (excludedPosition S σ d sources c1 T) (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true]) _
      (fun c2 m2 ok => draws_caught saltBits sampleBits e1 hT m2 ok) num den cap small
  · rw [hits.zero sources fun c2 _ h => by
      obtain ⟨tk, os, T', f1, -, -, hT', pos, -⟩ := accepted saltBits sampleBits σ h.1
      cases Option.some.inj (e1.symm.trans f1)
      cases Option.some.inj (hT.symm.trans hT')
      exact positive pos]
    simp

/-- **The headline.** COUNT over every first challenge of `C1` and every source of `sources`, any ONE
    prover, any declaration: the runs accepted while the excluded tiles hold at least `num x / den` of the
    tickets, x the run's draws over the bound, are at most `cap`/den^t of the runs and η sources for
    each first challenge. Primitive idealized: `S.sample`, within η of uniform (`Within`). -/
theorem headline (C1 : List Message) (t η : Nat) (num : Nat → Nat) (den cap : Nat)
    (within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (dec S.width ticket) = some T →
      Within (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) η)
    (small : ∀ x, num x ≤ den → miss den (num x) t x ≤ cap) :
    hits (product C1 sources)
        (fun ω => verdict S saltBits sampleBits σ d ω.1 ω.2 = some [true] ∧
          Short S σ d sources num den ω.1 ω.2) * den ^ t ≤
      C1.length * (cap * sources.length + η * den ^ t) := by
  rw [product, hits.rows, ← sum_const, Nat.mul_comm, ← sum_mul]
  refine sum_le _ fun c1 mem => ?_
  rw [Nat.mul_comm]
  cases e1 : σ [[c1]] with
  | none =>
    rw [hits.zero sources fun c2 _ h => by obtain ⟨-, _, _, _, e, -⟩ := h; simp [e1] at e]
    simp
  | some ticket =>
    cases hT : readTicket (dec S.width ticket) with
    | none =>
      rw [hits.zero sources fun c2 _ h => by
        obtain ⟨-, _, _, _, e, -, r, -⟩ := h
        cases Option.some.inj (e1.symm.trans e)
        simp [hT] at r]
      simp
    | some T =>
      refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono sources fun c2 h => ?_))
        (headline_at saltBits sampleBits (d := d) e1 hT t η num den cap (within c1 mem ticket T e1 hT) small)
      obtain ⟨ok, tk, os, T', f1, f2, hT', heavy⟩ := h
      cases Option.some.inj (e1.symm.trans f1)
      cases Option.some.inj (hT.symm.trans hT')
      exact ⟨ok, by simpa [f2] using heavy⟩

end Constructions.PearlPlus
