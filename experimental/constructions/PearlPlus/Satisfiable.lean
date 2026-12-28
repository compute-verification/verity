import constructions.PearlPlus.Accepted
import constructions.PearlPlus.Numbers

/-! The hypotheses of `sound` and `sound_tenth` hold together, at error zero: the sample is the t digits of
    the source, uniform over the sequences of tickets where the sources are all numbers of t digits
    (`digits_uniform`), and the honest prover's ticket lays out exactly one digit's worth of tickets. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity

/-- The t digits of a number to the base W, lowest first. -/
def digits (W : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | t+1, c => c % W :: digits W t (c / W)

private theorem blocks (W : Nat) (P : Nat → Prop) : ∀ M : Nat,
    hits (List.range (M * W)) P = ((List.range M).map fun q => hits (List.range W) fun d => P (q * W + d)).sum
  | 0 => by simp [hits]
  | M+1 => by
    rw [Nat.succ_mul, List.range_add, List.range_succ, List.map_append, List.sum_append, ← blocks W P M]
    unfold hits
    rw [List.countP_append, List.countP_map]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
    rfl

/-- **The digits of a number below W^t are uniform**: every event holds of as many numbers as sequences. -/
theorem digits_uniform (W : Nat) : ∀ (t : Nat) (E : List Nat → Prop),
    hits (List.range (W ^ t)) (fun c => E (digits W t c)) = hits (seqs W t) E
  | 0, E => rfl
  | t+1, E => by
    rw [Nat.pow_succ, blocks, seqs, hits.flatMap]
    have swap := (hits.rows (List.range (W ^ t)) (List.range W) fun x => E (x.2 :: digits W t x.1)).symm.trans
      (hits.columns (List.range (W ^ t)) (List.range W) fun x => E (x.2 :: digits W t x.1))
    refine Eq.trans (congrArg List.sum (List.map_congr_left fun q _ => ?_)) (swap.trans
      (congrArg List.sum (List.map_congr_left fun d _ => ?_)))
    · refine Nat.le_antisymm (hits.mono_mem _ fun d m h => ?_) (hits.mono_mem _ fun d m h => ?_)
      all_goals
        have lt := List.mem_range.mp m
        have e1 : (q * W + d) % W = d := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt lt]
        have e2 : (q * W + d) / W = q := by
          rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt lt, Nat.add_zero]
        simpa only [digits, e1, e2] using h
    · rw [hits_map]
      exact digits_uniform W t fun ds => E (d :: ds)

/-- **A sample within no source of uniform**: the digits of the source, over the W^t sources below W^t. -/
theorem within_digits (W t : Nat) : Within (digits W t) t (List.range (W ^ t)) W 0 := by
  intro E
  rw [digits_uniform, List.length_range, Nat.zero_mul, Nat.add_zero]
  exact Nat.le_refl _

/-- A number below 2^w read back from its word. -/
theorem unword_word : ∀ (w c : Nat), c < 2 ^ w → unword (word w c) = c
  | 0, c, lt => by simp at lt; subst lt; rfl
  | w+1, c, lt => by
    have ih := unword_word w (c / 2) (by rw [Nat.div_lt_iff_lt_mul (by decide)]; rwa [Nat.pow_succ] at lt)
    have shift : word (w+1) c = c.testBit 0 :: word w (c / 2) := by
      simp only [word, List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1
      refine List.map_congr_left fun i _ => ?_
      simp [Nat.testBit_succ]
    rw [shift]
    simp only [unword, List.foldr_cons] at ih ⊢
    rw [ih, Nat.testBit_zero]
    by_cases odd : c % 2 = 1 <;> simp [odd] <;> omega

theorem dec_enc (w : Nat) (pos : 0 < w) (ws : List Nat) (small : ∀ x ∈ ws, x < 2 ^ w) : dec w (enc w ws) = ws := by
  have go : ∀ (ws : List Nat) (f : Nat), (∀ x ∈ ws, x < 2 ^ w) → (enc w ws).length ≤ f → decN w f (enc w ws) = ws := by
    intro ws
    induction ws with
    | nil => intro f _ _; cases f <;> rfl
    | cons x xs ih =>
      intro f small le
      have len : (word w x).length = w := by simp [word]
      have eq : enc w (x :: xs) = word w x ++ enc w xs := rfl
      rw [eq, List.length_append, len] at le
      obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by omega⟩
      obtain ⟨b, m, e⟩ : ∃ b m, enc w (x :: xs) = b :: m := by
        cases h : enc w (x :: xs) with
        | nil => rw [eq] at h; have := congrArg List.length h; simp [len] at this; omega
        | cons b m => exact ⟨b, m, rfl⟩
      have step : decN w (f+1) (enc w (x :: xs)) =
          unword ((enc w (x :: xs)).take w) :: decN w f ((enc w (x :: xs)).drop w) := by rw [e]; rfl
      rw [step, eq, List.take_left' len, List.drop_left' len, unword_word w x (small x List.mem_cons_self),
        ih f (fun y m => small y (List.mem_cons_of_mem _ m)) (by omega)]
  exact go ws _ small (Nat.le_refl _)

/-- Every message of `bits` bits. -/
def messages (bits : Nat) : List Message := (List.range (2 ^ bits)).map (word bits)

/-- **A sample within no source of uniform**: the digits of a source, over every message of k·t bits. -/
theorem digits_within (k t bits : Nat) (size : bits = k * t) :
    Within (fun c2 => digits (2 ^ k) t (unword c2)) t (messages bits) (2 ^ k) 0 := by
  subst size
  intro E
  have same : hits (messages (k * t)) (fun c2 => E (digits (2 ^ k) t (unword c2))) = hits (seqs (2 ^ k) t) E := by
    rw [← digits_uniform, messages, hits_map, ← Nat.pow_mul]
    refine Nat.le_antisymm (hits.mono_mem _ fun c m h => ?_) (hits.mono_mem _ fun c m h => ?_)
    all_goals simpa only [unword_word _ c (List.mem_range.mp m)] using h
  rw [same]
  simp [messages, Nat.pow_mul]

theorem openings_eq (S : Scheme) (w : Work) {c1 c2 : Message} {salt n : Nat} {os : List (List Nat)}
    (hs : S.salt (unword c1) (w.operands.map S.commit) = salt) (hn : unword c2 = n)
    (e : ((picks S (w.ticket S salt) n).mapM fun u => (w.opening S salt u).map Opening.words) = some os) :
    honest S w [[c1], [c1, c2]] = some (enc S.width (unframes os)) := by
  simp only [honest, Work.openings, hs, hn, e, Option.map_some]

namespace Uniform

/-- The toy scheme with t tickets drawn as the digits of the source. -/
def scheme (t : Nat) : Scheme := {Toy.scheme with sample := fun source _ W => digits W t source}

/-- One fixed operand of four rows and one 4 by 4 call at depth 8: four tiles of eight tickets, 32 in all. -/
def work : Work where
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
  (work.opening (scheme 44) salt u).map Opening.words).getD [])

theorem run : verdict (scheme 44) 32 220 σ d (word 32 7) (word 220 (5 ^ 90)) = some [true] := by
  have u1 : unword (word 32 7) = 7 := unword_word _ _ (by decide)
  have u2 : unword (word 220 (5 ^ 90)) = 5 ^ 90 := unword_word _ _ (by decide +kernel)
  have m1 : σ [[word 32 7]] = some (enc 32 (work.ticket (scheme 44) salt).words) := by
    show some (enc 32 (work.ticket (scheme 44) ((scheme 44).salt (unword (word 32 7)) _)).words) = _
    rw [u1]; rfl
  have m2 : σ [[word 32 7], [word 32 7, word 220 (5 ^ 90)]] = some (enc 32 openings) := by
    have : ((picks (scheme 44) (work.ticket (scheme 44) salt) (5 ^ 90)).mapM fun u =>
      (work.opening (scheme 44) salt u).map Opening.words).isSome = true := by decide +kernel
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
  rw [u1, u2, dec_enc 32 (by decide) _ (by decide +kernel), dec_enc 32 (by decide) _ (by decide +kernel),
    dec_enc 32 (by decide) _ (by decide +kernel)]
  decide +kernel

/-- The run's 44 draws fall on every tile of the four. -/
theorem drawn : ∀ u < 4, u ∈ picks (scheme 44) (work.ticket (scheme 44) salt) (5 ^ 90) := by decide +kernel

end Uniform

set_option exponentiation.threshold 300 in
/-- **The hypotheses of `sound_tenth` hold together, with no error of the sample**: 16 first challenges,
    every 220-bit second challenge, 44 tickets drawn of 32, η = 0, and an honest run accepted. The bound is
    then 1/100 of the runs. `sound`'s hypotheses are these and `small`, at the values `sound_tenth` gives. -/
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

theorem nodup_seqs (W : Nat) : ∀ t, (seqs W t).Nodup
  | 0 => by simp [seqs]
  | t+1 => by
    refine List.pairwise_flatMap.mpr ⟨fun n _ => (nodup_seqs W t).map _ fun a a' ne e => ne (List.cons.inj e).2,
      List.nodup_range.imp fun {n n'} ne x mx y my e => ?_⟩
    obtain ⟨a, -, rfl⟩ := List.mem_map.mp mx
    obtain ⟨a', -, rfl⟩ := List.mem_map.mp my
    exact ne (List.cons.inj e).1

/-- **The sample is uniform at every total for no scheme** (η = 0), at any draw and any sources: one
    source's sample is hit once, which at more tickets than sources is already above its share. The
    prover picks the ticket and with it the total, so η is 0 for some provers (`satisfiable`) and for no
    scheme against all of them. -/
theorem sample_not_uniform (S : Scheme) (t : Nat) (pos : 0 < t) (sources : List Message) (some : sources ≠ []) :
    ¬∀ ticket W, 0 < W → Within (fun c2 => S.sample (unword c2) ticket W) t sources W 0 := fun uniform => by
  obtain ⟨c, mem⟩ := List.exists_mem_of_ne_nil _ some
  have at_ := uniform [] (sources.length + 1) (Nat.succ_pos _)
    (fun s => s = S.sample (unword c) [] (sources.length + 1))
  have hit : 0 < hits sources (fun c2 => S.sample (unword c2) [] (sources.length + 1) =
      S.sample (unword c) [] (sources.length + 1)) :=
    List.countP_pos_iff.mpr ⟨c, mem, by simp⟩
  have once : hits (seqs (sources.length + 1) t) (fun s => s = S.sample (unword c) [] (sources.length + 1)) ≤ 1 := by
    unfold hits
    rw [List.countP_eq_length_filter]
    exact List.Nodup.length_le_of_subset ((nodup_seqs _ t).sublist List.filter_sublist) (l₂ := [S.sample (unword c) [] (sources.length + 1)])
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
  have same : ∀ (t c : Nat), ((List.range t).map fun j => c / 2 ^ (k * j) % 2 ^ k) = digits (2 ^ k) t c := by
    intro t
    induction t with
    | zero => intro c; rfl
    | succ t ih =>
      intro c
      rw [List.range_succ_eq_map, List.map_cons, List.map_map, digits, ← ih (c / 2 ^ k)]
      simp only [Nat.mul_zero, Nat.pow_zero, Nat.div_one]
      congr 1
      refine List.map_congr_left fun j _ => ?_
      simp only [Function.comp_apply, Nat.mul_succ, Nat.div_div_eq_div_mul, ← Nat.pow_add, Nat.add_comm k]
  intro E
  simp only [same]
  rw [Nat.pow_mul, digits_uniform, List.length_range]
  simp

end Constructions.PearlPlus
