import constructions.PearlPlus.Sound
import constructions.PearlPlus.Count

/-! The headline: a COUNT over the verifier's two challenges, for any one prover. The runs accepted
    while the wrong tiles hold the run's own share of the tickets are at most a stated share. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity

variable (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d : Message) (sources : List Message)

/-- **A tile the prover opens.** At the first challenge c1, tile u is opened when at some sample the
    prover's own openings are accepted and hold an opening of u whose equation holds within the bound.
    The sample ranges over all the listed ones: this is a property of the prover and the first
    challenge, with no sample in it. A tile that is not opened is wrong. -/
def Opened (c1 : Message) (u : Nat) : Prop :=
  ∃ c2 ∈ sources, ∃ ticket openings T fs ws, σ [[c1]] = some ticket ∧
    σ [[c1], [c1, c2]] = some openings ∧ readTicket (dec S.width ticket) = some T ∧
    accepts S d c1 ticket c2 openings = true ∧ frames (dec S.width openings) = some fs ∧
    (u, ws) ∈ (picks S T (unword c2)).zip fs ∧
    tileCheck S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u ws = some true

variable {S σ d sources}

/-- **An opened tile is correct**: values exist behind the ticket's roots and the declared root that
    satisfy the tile's equation within the bound, and the prover sends them at some sample. -/
theorem Opened.equation {c1 : Message} {u : Nat} (h : Opened S σ d sources c1 u) :
    ∃ ticket T o, σ [[c1]] = some ticket ∧ readTicket (dec S.width ticket) = some T ∧
      Equation S (dec S.width d) (S.salt (unword c1) (dec S.width d)) T u o true := by
  obtain ⟨_, _, ticket, _, T, _, _, e1, _, hT, _, _, _, check⟩ := h
  obtain ⟨o, eq⟩ := tileCheck_equation check
  exact ⟨ticket, T, o, e1, hT, eq⟩

variable (S σ d sources)

/-- The tickets on wrong tiles, under the ticket T of the first challenge c1. -/
def wrong (c1 : Message) (T : Ticket) (n : Nat) : Prop :=
  ¬Opened S σ d sources c1 (owner (weights S T) n)

/-- **The wrong tiles hold the run's share of the tickets**: at least `num x / den` of them, x the
    number of the run's draws found over the bound. -/
def Short (num : Nat → Nat) (den : Nat) (c1 c2 : Message) : Prop :=
  ∃ ticket openings T, σ [[c1]] = some ticket ∧ σ [[c1], [c1, c2]] = some openings ∧
    readTicket (dec S.width ticket) = some T ∧
    num (over S d c1 ticket c2 openings) * total S T ≤
      hits (List.range (total S T)) (wrong S σ d sources c1 T) * den

variable {S σ d sources}

/-- The draws on tiles that are not opened are among the draws found over the bound. -/
private theorem caught (G : Nat → Prop) (f : Nat × List Nat → Option Bool) :
    ∀ (us : List Nat) (fs : List (List Nat)) (vs : List Bool), fs.length = us.length →
    (∀ x ∈ us.zip fs, f x = some true → G x.1) → (us.zip fs).mapM f = some vs →
    hits us (fun u => ¬G u) ≤ vs.count false
  | [], _, _, _, _, _ => by simp [hits]
  | _ :: _, [], _, len, _, _ => by simp at len
  | u :: us, ws :: fs, vs, len, good, h => by
    rw [List.zip_cons_cons, List.mapM_cons] at h
    cases hb : f (u, ws) with
    | none => simp [hb] at h
    | some b =>
      cases hl : (us.zip fs).mapM f with
      | none => simp [hb, hl] at h
      | some vs' =>
        simp [hb, hl] at h
        subst h
        have ih := caught G f us fs vs' (by simpa using len)
          (fun x m => good x (by rw [List.zip_cons_cons]; exact List.mem_cons_of_mem _ m)) hl
        rw [hits.cons]
        by_cases g : G u
        · rw [hits.zero [u] fun w m => by rw [List.mem_singleton.mp m]; exact fun c => c g]
          exact Nat.le_trans (by omega) (List.count_le_count_cons ..)
        · have : b = false := by
            cases b with
            | false => rfl
            | true => exact absurd (good (u, ws) (by simp) hb) g
          subst this
          have one : hits [u] (fun u => ¬G u) ≤ 1 := List.countP_le_length
          simp only [List.count_cons_self]
          omega

/-- **The draws on wrong tiles are found over the bound.** ONE execution: in an accepted run, each
    ticket drawn on a tile the prover opens at no sample is one of the run's draws over the bound. -/
theorem draws_caught {c1 c2 ticket : Message} {T : Ticket} (e1 : σ [[c1]] = some ticket)
    (hT : readTicket (dec S.width ticket) = some T) (mem : c2 ∈ sources)
    (ok : verdict S saltBits sampleBits σ d c1 c2 = some [true]) :
    hits (S.sample (unword c2) T.words (total S T)) (wrong S σ d sources c1 T) ≤
      ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0 := by
  obtain ⟨tk, os, T', f1, f2, -, hT', -, yes, -⟩ := accepted saltBits sampleBits σ ok
  cases Option.some.inj (e1.symm.trans f1)
  cases Option.some.inj (hT.symm.trans hT')
  obtain ⟨vs, hv⟩ := Option.isSome_iff_exists.mp yes
  obtain ⟨T'', fs, hT'', hf, -, len, all⟩ := verdicts_some hv
  cases Option.some.inj (hT.symm.trans hT'')
  simp only [f2, Option.map_some, Option.getD_some, over, hv]
  have few := caught (Opened S σ d sources c1) _ (picks S T (unword c2)) fs vs len (fun x m check =>
    ⟨c2, mem, ticket, os, T, fs, x.2, e1, f2, hT, yes, hf, m, check⟩) all
  rw [picks, hits_map] at few
  exact few

/-- **Pearl+ is sound, as a count over both challenges.** COUNT over every first challenge of `C1`
    and every sample source of `sources`, for any ONE prover σ and any declaration d. The runs that
    are accepted while the wrong tiles (`wrong`: the tiles σ opens correctly at no sample, a set fixed
    by the first challenge) hold at least `num x / den` of the tickets, x the run's draws found over
    the bound, are at most `cap` of den^t for each first challenge, and η sources for each.
    `cap` bounds the sequences of t tickets that miss a share `num x / den` all but x times, at
    every x. Idealized: the function `S.sample` that draws the t tickets from the source, within η of
    uniform (`Within`) at every total the prover's tickets lay out. No other hypothesis, and no
    break: nothing here needs the commitment to bind. -/
theorem sound (C1 : List Message) (t η : Nat) (num : Nat → Nat) (den cap : Nat)
    (within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (dec S.width ticket) = some T →
      Within (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) η)
    (small : ∀ x, num x ≤ den → miss den (num x) t x ≤ cap) :
    hits (C1.flatMap fun c1 => sources.map (Prod.mk c1))
        (fun ω => verdict S saltBits sampleBits σ d ω.1 ω.2 = some [true] ∧
          Short S σ d sources num den ω.1 ω.2) * den ^ t ≤
      C1.length * (cap * sources.length + η * den ^ t) := by
  rw [hits.rows, ← sum_const, ← Nat.mul_comm]
  have move : ∀ (l : List Message) (f : Message → Nat) (D : Nat), D * (l.map f).sum = (l.map fun c => f c * D).sum := by
    intro l f D
    induction l with
    | nil => simp
    | cons a l ih => simp only [List.map_cons, List.sum_cons, Nat.mul_add, ih, Nat.mul_comm]
  rw [move]
  refine sum_le _ fun c1 mem => ?_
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
      by_cases positive : 0 < total S T
      · have bound := sampled (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) η positive
          (within c1 mem ticket T e1 hT) (wrong S σ d sources c1 T)
          (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true])
          (fun c2 => ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0)
          (fun c2 m2 ok => draws_caught saltBits sampleBits e1 hT m2 ok)
          num den cap small
        refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono_mem sources fun c2 _ h => ?_)) bound
        obtain ⟨ok, tk, os, T', f1, f2, hT', heavy⟩ := h
        cases Option.some.inj (e1.symm.trans f1)
        cases Option.some.inj (hT.symm.trans hT')
        exact ⟨ok, by simpa [f2] using heavy⟩
      · rw [hits.zero sources fun c2 _ h => by
          obtain ⟨tk, os, T', f1, -, -, hT', pos, -⟩ := accepted saltBits sampleBits σ h.1
          cases Option.some.inj (e1.symm.trans f1)
          cases Option.some.inj (hT.symm.trans hT')
          exact positive pos]
        simp

end Constructions.PearlPlus
