module

import all Init.Data.Array.Basic
public import constructions.PoUB.Numbers

/-! The hypotheses of `headline`, and those of `point`, hold together at one session, scheme and family of
    coins, on which the honest prover's run is accepted, with an error below one. The primitives are the
    toy ones of `Honest.lean`; the honest runs are by evaluation, at the coins listed. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution Common

namespace Small

/-- The toy primitives, the sampler four hexadecimal digits of a 16-bit closing coin. -/
def scheme : Scheme := {Toy.scheme with sample := digits 16}

/-- Two windows of at most eight receipts, four sampled; a pass reads four units. -/
def session : Params := {Toy.session with samples := 4, cap := 8}

theorem per : ∀ U ≤ 8, ∀ w ≤ U, 1 * U < 2 * w → 16 * ((U - w) * (16 / U + 1)) ≤ 9 * 16 := by decide +kernel

theorem fair : Fair scheme session (List.range (16 ^ 4)) 1 2 1 8 :=
  digits_fair scheme session 16 1 2 9 16 1 8 rfl (fun c lt => unword_word lt)
    (fun U w _ cap many le => per U cap w le many) (by decide +kernel) (by decide)

theorem run : verdict scheme session (honest scheme session Toy.holder)
    (coinsOf [7,4660,51966,99,48879]) = some [true] := by decide +kernel

end Small

/-- **The hypotheses of `headline` hold together**: two windows, eight receipts and four samples each,
    every sequence of five 16-bit coins, more than half wrong missed by at most 1/8 of the coins, and an
    honest run accepted, which draws four of a window's eight receipts. -/
theorem satisfiable : ∃ (S : Scheme) (D : Params) (σ : Strategy) (Cs : List (List Nat)) (a b num den : Nat),
    (Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Fair S D (Cs.getD (2*t+2) []) a b num den) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧
    (0 < D.windows ∧ 0 < D.samples ∧ D.samples < D.cap ∧ a < b) ∧ num < den := by
  refine ⟨Small.scheme,Small.session,honest Small.scheme Small.session Toy.holder,
    List.replicate 5 (List.range (16 ^ 4)),1,2,1,8,⟨rfl,fun t lt => ?_⟩,
    ⟨_,(mem_seqs _).mpr ⟨rfl,fun c m => List.mem_range.mpr ?_⟩,Small.run⟩,by decide,by decide⟩
  · have lt : t < 2 := lt
    have at_ : ∀ A : List Nat, (List.replicate 5 A).getD (2*t+2) [] = A := fun A => by
      obtain rfl | rfl : t = 0 ∨ t = 1 := by omega
      all_goals rfl
    rw [at_]
    exact Small.fair
  · revert c; decide

/-- The run of a session of one window, where the prover replies at both its turns. -/
theorem verdict_one (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (one : D.windows = 1) {m0 r m2 m3 o : Message}
    (e0 : word S.width (ω 0) = m0) (e2 : word S.width (ω 1) = m2) (e3 : word S.coinWidth (ω 2) = m3)
    (h1 : σ [[[], m0]] = some r) (h2 : σ [[[], m0], [[], m0, r, m2, m3]] = some o) :
    verdict S D σ ω = some [accepts S D (decs (widthAt S) [m0, r, m2, m3, o,
      enc S.width [S.close (decs (widthAt S) [m0, r, m2, m3, o])]])] := by
  subst e0 e2 e3
  have len : ∀ w n, (word w n).length = w := length_word
  have ks : kinds 1 = [.coin, .prover, .coin, .coin, .prover, .close] := by decide
  simp only [verdict, outcome, outcomeOf, graph, one, ks, moves, List.map_cons, List.map_nil, List.cons_append, List.nil_append, chain,
    Strategy.play, interactFlow, Verity.Dataflow.Program.step, Verity.Dataflow.Program.foldActions_action,Verity.Dataflow.Program.foldActions_ret, Verity.Dataflow.Program.foldActions_rewire]
  simp +decide [List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Kind.action, Local.test, Local.respond, widthAt, coinNo,
    PrivateInput.respond, coins, delivered, nextTurn, Vector.get, len, h1, h2]

namespace Deployed

/-- The toy primitives with the deployed sampler's sizes: 1,024 digits of 64 bits. -/
def scheme : Scheme := {Toy.scheme with sample := digits (2 ^ 64), coinWidth := 65536}

/-- One window of at most 2^32 receipts, 1,024 samples. -/
def session : Params := {Toy.session with windows := 1, samples := 1024, cap := 2 ^ 32}

/-- The words of the honest run's messages at the coins 7, 4660 and 51966. -/
def ms : List (List Nat) :=
  let r := (honestReply scheme session Toy.holder [[7]]).getD []
  let o := (honestReply scheme session Toy.holder [[7],r,[4660],[51966]]).getD []
  [[7],r,[4660],[51966],o,[scheme.close [[7],r,[4660],[51966],o]]]

/-- Message i of that run. -/
def m (i : Nat) : Message := enc (widthAt scheme i) (ms.getD i [])

set_option exponentiation.threshold 70000 in
/-- Its first k messages are read back as their words. -/
theorem read (k : Nat) (le : k ≤ 6) : decs (widthAt scheme) ((List.range k).map m) = ms.take k := by
  have fits : ∀ i < 6, 0 < widthAt scheme i ∧ ∀ x ∈ ms.getD i [], x < 2 ^ widthAt scheme i := by decide +kernel
  have six : ms.length = 6 := rfl
  refine List.ext_getElem (by simp [decs,six,le]) fun i h h' => ?_
  have lt : i < 6 := by simp [decs] at h; omega
  simp only [decs,List.getElem_mapIdx,List.getElem_map,List.getElem_range,List.getElem_take,m]
  rw [dec_enc (fits i lt).1 (fits i lt).2]
  simp [six,lt]

theorem run : verdict scheme session (honest scheme session Toy.holder) (coinsOf [7,4660,51966]) = some [true] := by
  have reply : ∀ (d : List (List Message)) (k : Nat), d.getLast? = some ([] :: (List.range k).map m) → k ≤ 6 →
      honest scheme session Toy.holder d = (honestReply scheme session Toy.holder (ms.take k)).map (enc (widthAt scheme k)) :=
    fun d k last le => by
      rw [honest,answering_last last,inWords,List.tail_cons,read k le,List.length_map,List.length_range]
  have one : ∀ {w n i}, w = widthAt scheme i → [n] = ms.getD i [] → word w n = m i := fun ew en => by
    rw [m,← ew,← en]; exact (List.append_nil _).symm
  rw [verdict_one scheme session _ _ rfl (m0 := m 0) (r := m 1) (m2 := m 2) (m3 := m 3) (o := m 4) (one rfl rfl) (one rfl rfl) (one rfl rfl)
      ((reply _ 1 rfl (by decide)).trans (by decide +kernel)) ((reply _ 4 rfl (by decide)).trans (by decide +kernel)),
    show decs (widthAt scheme) [m 0,m 1,m 2,m 3,m 4] = ms.take 5 from read 5 (by decide),
    show enc scheme.width [scheme.close (ms.take 5)] = m 5 by decide +kernel,
    show decs (widthAt scheme) [m 0,m 1,m 2,m 3,m 4,m 5] = ms.take 6 from read 6 (by decide)]
  decide +kernel

end Deployed

private theorem point_of (N : Nat) (big : 2 ^ 16 ≤ N) : ∃ (S : Scheme) (D : Params) (σ : Strategy) (Cs : List (List Nat)),
    (S.sample = digits (2 ^ 64) ∧ S.coinWidth = 65536 ∧ D.samples = 1024 ∧ D.cap = 2 ^ 32 ∧
      Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Cs.getD (2*t+2) [] = List.range N) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧ 0 < D.windows := by
  refine ⟨Deployed.scheme,Deployed.session,honest Deployed.scheme Deployed.session Toy.holder,
    List.replicate 3 (List.range N),⟨rfl,rfl,rfl,rfl,rfl,fun t lt => ?_⟩,
    ⟨_,(mem_seqs _).mpr ⟨rfl,fun c m => List.mem_range.mpr (Nat.lt_of_lt_of_le ?_ big)⟩,Deployed.run⟩,by decide⟩
  · have lt : t < 1 := lt
    obtain rfl : t = 0 := by omega
    rfl
  · revert c; decide

set_option exponentiation.threshold 2000 in
private theorem coins_many : 2 ^ 16 ≤ (2 ^ 64) ^ 1024 := by grind

/-- **The hypotheses of `point` hold together** with an accepted honest run, at one window. The honest
    prover sends eight receipts, all of them opened; how many it sends is the prover's choice, up to the cap. -/
theorem point_satisfiable : ∃ (S : Scheme) (D : Params) (σ : Strategy) (Cs : List (List Nat)),
    (S.sample = digits (2 ^ 64) ∧ S.coinWidth = 65536 ∧ D.samples = 1024 ∧ D.cap = 2 ^ 32 ∧
      Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Cs.getD (2*t+2) [] = List.range ((2 ^ 64) ^ 1024)) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧ 0 < D.windows :=
  point_of _ coins_many

end Constructions.PoUB
