import constructions.PearlPlus.Correct
import constructions.PearlPlus.Complete
import constructions.PearlPlus.Numbers

/-! The hypotheses of `headline` and `point` hold together, at error zero: the sample is the t digits of
    the source, uniform over the sequences of tickets where the sources are all numbers of t digits
    (Common's `baseDigits_uniform`), and the honest prover's ticket lays out exactly one digit's worth of tickets. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity

/-- **A sample within no source of uniform**: the digits of the source, over the W^t sources below W^t. -/
theorem within_digits (W t : Nat) : Within (baseDigits W t) t (List.range (W ^ t)) W 0 := by
  refine within_iff.mpr fun E => ?_
  rw [baseDigits_uniform, List.length_range, Nat.zero_mul, Nat.add_zero]
  exact Nat.le_refl _

/-- Every message of `bits` bits. -/
def messages (bits : Nat) : List Message := (List.range (2 ^ bits)).map (word bits)

/-- **A sample within no source of uniform**: the digits of a source, over every message of k·t bits. -/
theorem digits_within (k t bits : Nat) (size : bits = k * t) :
    Within (fun c2 => baseDigits (2 ^ k) t (unword c2)) t (messages bits) (2 ^ k) 0 := by
  subst size
  refine within_iff.mpr fun E => ?_
  have same : hits (messages (k * t)) (fun c2 => E (baseDigits (2 ^ k) t (unword c2))) = hits (seqs (List.range (2 ^ k)) t) E := by
    rw [← baseDigits_uniform, messages, hits_map, ← Nat.pow_mul]
    refine Nat.le_antisymm (hits.mono_mem _ fun c m h => ?_) (hits.mono_mem _ fun c m h => ?_)
    all_goals simpa only [unword_word (List.mem_range.mp m)] using h
  rw [same]
  simp [messages, Nat.pow_mul]

theorem openings_eq (S : Scheme) (w : Witness) {c1 c2 : Message} {salt n : Nat} {os : List (List Nat)}
    (hs : S.salt (unword c1) (w.operands.map S.commit) = salt) (hn : unword c2 = n)
    (e : ((picks S (w.ticket S salt) n).mapM fun u => (w.opening S salt u).map TileOpening.words) = some os) :
    honest S w [[c1], [c1, c2]] = some (enc S.width (unframes os)) := by
  simp only [honest, Witness.openings, hs, hn, e, Option.map_some]

namespace Uniform

/-- The toy scheme with t tickets drawn as the digits of the source. -/
def scheme (t : Nat) : Scheme := {Toy.scheme with sample := fun source _ W => baseDigits W t source}

/-- One fixed operand of four rows and one 4 by 4 call at depth 8: four tiles of eight tickets, 32 in all. -/
def work : Witness where
  operands := [[[1, 2, 3, 4, 5, 6, 7, 8, 91], [2, 3, 4, 5, 6, 7, 8, 9, 92], [3, 4, 5, 6, 7, 8, 9, 1, 93],
    [4, 5, 6, 7, 8, 9, 1, 2, 94]]]
  calls := [(0, [4, 4, 8], [[3, 1, 4, 1, 5, 9, 2, 6, 81], [5, 3, 5, 8, 9, 7, 9, 3, 82],
    [2, 3, 8, 4, 6, 2, 6, 4, 83], [3, 3, 8, 3, 2, 7, 9, 5, 84]])]
  blind u := [1000 + u]

def σ : Strategy := honest (scheme 44) work
def d : Message := work.declaration (scheme 44)
def C1 : List Message := (List.range 16).map (word 32)

theorem totals : ∀ c1 ∈ C1, ((σ [[c1]]).bind fun m => readTicket (dec 32 m)).map (total (scheme 44)) = some 32 := by
  decide +kernel

theorem within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (dec (scheme 44).width ticket) = some T →
    Within (fun c2 => (scheme 44).sample (unword c2) T.words (total (scheme 44) T)) 44 (messages 220)
      (total (scheme 44) T) 0 := by
  intro c1 mem ticket T e hT
  have size := totals c1 mem
  rw [e, Option.bind_some, show readTicket (dec 32 ticket) = some T from hT] at size
  rw [Option.some.inj size]
  exact digits_within 5 44 220 rfl

/-- The words of the honest messages at the challenges 7 and 5^90. -/
def salt : Nat := (scheme 44).salt 7 (work.operands.map (scheme 44).commit)
def openings : List Nat := unframes (((picks (scheme 44) (work.ticket (scheme 44) salt) (5 ^ 90)).mapM fun u =>
  (work.opening (scheme 44) salt u).map TileOpening.words).getD [])

theorem run : verdict (scheme 44) 32 220 σ d (word 32 7) (word 220 (5 ^ 90)) = some [true] := by
  have u1 : unword (word 32 7) = 7 := unword_word (by decide)
  have u2 : unword (word 220 (5 ^ 90)) = 5 ^ 90 := unword_word (by decide +kernel)
  have m1 : σ [[word 32 7]] = some (enc 32 (work.ticket (scheme 44) salt).words) := by
    show some (enc 32 (work.ticket (scheme 44) ((scheme 44).salt (unword (word 32 7)) _)).words) = _
    rw [u1]; rfl
  have m2 : σ [[word 32 7], [word 32 7, word 220 (5 ^ 90)]] = some (enc 32 openings) := by
    have : ((picks (scheme 44) (work.ticket (scheme 44) salt) (5 ^ 90)).mapM fun u =>
      (work.opening (scheme 44) salt u).map TileOpening.words).isSome = true := by decide +kernel
    obtain ⟨os, e⟩ := Option.isSome_iff_exists.mp this
    have o : openings = unframes os := by unfold openings; rw [e]; rfl
    rw [o]
    have hs : (scheme 44).salt (unword (word 32 7)) (work.operands.map (scheme 44).commit) = salt := by
      unfold salt; rw [u1]
    exact openings_eq (scheme 44) work hs u2 e
  rw [verdict_eq, m1, m2]
  simp only [show (word 32 7).length = 32 by simp [word], show (word 220 (5 ^ 90)).length = 220 by simp [word],
    ite_true, Option.bind_some]
  refine congrArg (fun b => some [b]) ?_
  show (checks (scheme 44) (dec 32 (enc 32 (work.operands.map (scheme 44).commit))) (unword (word 32 7))
    (dec 32 (enc 32 _)) (unword (word 220 (5 ^ 90))) (dec 32 (enc 32 _))).isSome = true
  rw [u1, u2, dec_enc (by decide) (by decide +kernel), dec_enc (by decide) (by decide +kernel),
    dec_enc (by decide) (by decide +kernel)]
  decide +kernel

/-- The run's 44 draws fall on every tile of the four. -/
theorem drawn : ∀ u < 4, u ∈ picks (scheme 44) (work.ticket (scheme 44) salt) (5 ^ 90) := by decide +kernel

/-- `satisfiable`'s scheme has the toy scheme's product, so its useful output and its law. -/
abbrev useful (t : Nat) : Useful (scheme t) := ⟨Toy.useful.Output, Toy.useful.f, Toy.useful.denoise⟩

theorem correct (t : Nat) (x : Operands) (salt : Nat) :
    ((useful t).g x salt).map (·.1) = some ((useful t).f x) :=
  (useful t).correct (fun salt x T e => Toy.denoises salt x T e) x salt

end Uniform

set_option exponentiation.threshold 300 in
/-- **The hypotheses of `point` hold together, with no error of the sample**: 16 first challenges,
    every 220-bit second challenge, 44 tickets drawn of 32, η = 0, and an honest run accepted. The bound is
    then 1/100 of the runs. `headline`'s hypotheses are these and `small`, at the values `point` gives. -/
theorem satisfiable : ∃ (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d : Message)
    (C1 sources : List Message) (η : Nat),
    (∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (dec S.width ticket) = some T →
      Within (fun c2 => S.sample (unword c2) T.words (total S T)) 44 sources (total S T) η) ∧
    (∃ c1 ∈ C1, ∃ c2 ∈ sources, verdict S saltBits sampleBits σ d c1 c2 = some [true]) ∧
    1 < C1.length ∧ C1.length * (sources.length + 100 * η) < C1.length * sources.length * 100 := by
  refine ⟨Uniform.scheme 44, 32, 220, Uniform.σ, Uniform.d, Uniform.C1, messages 220, 0, Uniform.within,
    ⟨word 32 7, List.mem_map.mpr ⟨7, by decide, rfl⟩, word 220 (5 ^ 90),
      List.mem_map.mpr ⟨_, List.mem_range.mpr (by decide), rfl⟩, Uniform.run⟩, by decide, ?_⟩
  simp only [messages, List.length_map, List.length_range, Uniform.C1]
  decide

/-- **The sample is uniform at every total for no scheme** (η = 0), at any draw and any sources: one
    source's sample is hit once, which at more tickets than sources is already above its share. The
    prover picks the ticket and with it the total, so η is 0 for some provers (`satisfiable`) and for no
    scheme against all of them. -/
theorem sample_not_uniform (S : Scheme) (t : Nat) (pos : 0 < t) (sources : List Message) (some : sources ≠ []) :
    ¬∀ ticket W, 0 < W → Within (fun c2 => S.sample (unword c2) ticket W) t sources W 0 := fun uniform => by
  obtain ⟨c, mem⟩ := List.exists_mem_of_ne_nil _ some
  have at_ := within_iff.mp (uniform [] (sources.length + 1) (Nat.succ_pos _))
    (fun s => s = S.sample (unword c) [] (sources.length + 1))
  have hit : 0 < hits sources (fun c2 => S.sample (unword c2) [] (sources.length + 1) =
      S.sample (unword c) [] (sources.length + 1)) :=
    List.countP_pos_iff.mpr ⟨c, mem, by simp⟩
  have once : hits (seqs (List.range (sources.length + 1)) t) (fun s => s = S.sample (unword c) [] (sources.length + 1)) ≤ 1 := by
    unfold hits
    rw [List.countP_eq_length_filter]
    exact List.Nodup.length_le_of_subset ((nodup_seqs List.nodup_range t).sublist List.filter_sublist) (l₂ := [S.sample (unword c) [] (sources.length + 1)])
      fun s m => by simpa using (List.mem_filter.mp m).2
  have wide : sources.length + 1 ≤ (sources.length + 1) ^ t := Nat.le_self_pow (Nat.ne_of_gt pos) _
  have low := Nat.le_mul_of_pos_left ((sources.length + 1) ^ t) hit
  have high := Nat.mul_le_mul_right sources.length once
  simp only [Nat.zero_mul, Nat.add_zero, Nat.one_mul] at at_ high
  have at_ : _ ≤ _ := at_
  omega

/-- The verifier supplies the tickets: were the second challenge the t tickets themselves, k bits each,
    under a ticket of 2^k tickets, the sample would be uniform with no error. Pearl+ does not run this
    way: its sample is derived from the source by a hash, and a ticket's total is the prover's. -/
def Direct (k t : Nat) : Prop :=
  Within (fun c : Nat => (List.range t).map fun j => c / 2 ^ (k * j) % 2 ^ k) t (List.range (2 ^ (k * t)))
    (2 ^ k) 0

/-- **`Direct` holds**: tickets that are the source's own digits, k bits each, under a ticket of 2^k tickets. -/
theorem direct (k t : Nat) : Direct k t := by
  unfold Direct
  simp only [Nat.pow_mul, ← baseDigits_eq]
  exact within_digits (2 ^ k) t

end Constructions.PearlPlus
