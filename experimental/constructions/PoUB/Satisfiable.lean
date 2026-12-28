import constructions.PoUB.Numbers

/-! The hypotheses of `headline`, and those of `point`, hold together at one session, scheme and family of
    coins, on which the honest prover's run is accepted, with an error below one. The primitives are the
    toy ones of `Honest.lean`; the honest runs are by evaluation, at the coins listed. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution

theorem mem_vectors_same (C : List Nat) : ∀ (v : List Nat), (∀ c ∈ v, c ∈ C) →
    v ∈ vectors (List.replicate v.length C)
  | [], _ => by simp [vectors]
  | c :: v, all => mem_vectors_cons (all c List.mem_cons_self)
      (mem_vectors_same C v fun x m => all x (List.mem_cons_of_mem _ m))

namespace Small

/-- The toy primitives, the sampler four hexadecimal digits of a 16-bit closing coin. -/
def scheme : Scheme := {Toy.scheme with sample := digits 16}

/-- Two windows of at most eight receipts, four sampled; a pass reads four units. -/
def session : Session := {Toy.session with samples := 4, cap := 8}

theorem per : ∀ U ≤ 8, ∀ w ≤ U, 1 * U < 2 * w → 16 * ((U - w) * (16 / U + 1)) ≤ 9 * 16 := by decide +kernel

theorem fair : Fair scheme session (List.range (16 ^ 4)) 1 2 1 8 :=
  digits_fair scheme session 16 1 2 9 16 1 8 rfl (fun c lt => unword_word 16 c lt)
    (fun U w _ cap many le => per U cap w le many) (by decide +kernel) (by decide)

theorem run : verdict scheme session (honestStrategy scheme session Toy.holder)
    (coinsOf [7,4660,51966,99,48879]) = some [true] := by decide +kernel

end Small

/-- **The hypotheses of `headline` hold together**: two windows, eight receipts and four samples each,
    every sequence of five 16-bit coins, more than half wrong missed by at most 1/8 of the coins, and an
    honest run accepted, which draws four of a window's eight receipts. -/
theorem satisfiable : ∃ (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)) (a b num den : Nat),
    (Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Fair S D (Cs.getD (2*t+2) []) a b num den) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧
    (0 < D.windows ∧ 0 < D.samples ∧ D.samples < D.cap ∧ a < b) ∧ num < den := by
  refine ⟨Small.scheme,Small.session,honestStrategy Small.scheme Small.session Toy.holder,
    List.replicate 5 (List.range (16 ^ 4)),1,2,1,8,⟨rfl,fun t lt => ?_⟩,
    ⟨_,mem_vectors_same _ [7,4660,51966,99,48879] fun c m => List.mem_range.mpr ?_,Small.run⟩,by decide,by decide⟩
  · have lt : t < 2 := lt
    have at_ : ∀ A : List Nat, (List.replicate 5 A).getD (2*t+2) [] = A := fun A => by
      obtain rfl | rfl : t = 0 ∨ t = 1 := by omega
      all_goals rfl
    rw [at_]
    exact Small.fair
  · revert c; decide

/-- The run of a session of one window, where the prover replies at both its turns. -/
theorem verdict_one (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (one : D.windows = 1) {r o : Message}
    (h1 : σ [[[], word S.width (ω 0)]] = some r)
    (h2 : σ [[[], word S.width (ω 0)], [[], word S.width (ω 0), r, word S.width (ω 1), word S.coinWidth (ω 2)]] = some o) :
    verdict S D σ ω = some [accepts S D (decs S [word S.width (ω 0), r, word S.width (ω 1), word S.coinWidth (ω 2), o,
      enc S.width [S.close (decs S [word S.width (ω 0), r, word S.width (ω 1), word S.coinWidth (ω 2), o])]])] := by
  have len : ∀ w n, (word w n).length = w := by simp [word]
  have ks : kinds 1 = [.coin, .prover, .coin, .coin, .prover, .close] := by decide
  simp only [verdict, graph, one, ks, moves, List.map_cons, List.map_nil, List.cons_append, List.nil_append, chain,
    Strategy.play, interactFlow, Verity.Dataflow.step, Verity.Dataflow.foldM, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Kind.action, Action.test, Action.respond, widthAt, coinNo,
    PrivateInput.respond, coins, delivered, nextTurn, Vector.get, len, h1, h2]
theorem dec_word (w c : Nat) (pos : 0 < w) (lt : c < 2 ^ w) : dec w (word w c) = [c] := by
  have len : (word w c).length = w := by simp [word]
  obtain ⟨k,rfl⟩ : ∃ k, w = k + 1 := ⟨w - 1,by omega⟩
  unfold dec
  rw [len]
  obtain ⟨b,m,e⟩ : ∃ b m, word (k+1) c = b :: m := by
    cases h : word (k+1) c with
    | nil => rw [h] at len; cases len
    | cons b m => exact ⟨b,m,rfl⟩
  have step : decN (k+1) (k+1) (word (k+1) c) =
      unword ((word (k+1) c).take (k+1)) :: decN (k+1) k ((word (k+1) c).drop (k+1)) := by rw [e]; rfl
  rw [step,List.take_of_length_le (by omega),List.drop_of_length_le (by omega),unword_word _ _ lt]
  cases k <;> rfl

namespace Deployed

/-- The toy primitives with the deployed sampler's sizes: 1,024 digits of 64 bits. -/
def scheme : Scheme := {Toy.scheme with sample := digits (2 ^ 64), coinWidth := 65536}

/-- One window of at most 2^32 receipts, 1,024 samples. -/
def session : Session := {Toy.session with windows := 1, samples := 1024, cap := 2 ^ 32}

/-- The words of the honest run's messages at the coins 7, 4660 and 51966. -/
def ms : List (List Nat) :=
  let r := (honest scheme session Toy.holder [[7]]).getD []
  let o := (honest scheme session Toy.holder [[7],r,[4660],[51966]]).getD []
  [[7],r,[4660],[51966],o,[scheme.close [[7],r,[4660],[51966],o]]]

theorem c0 : dec 64 (word 64 7) = [7] := dec_word 64 7 (by decide) (by decide)
theorem c1 : dec 64 (word 64 4660) = [4660] := dec_word 64 4660 (by decide) (by decide)
set_option exponentiation.threshold 70000 in
theorem c2 : dec 65536 (word 65536 51966) = [51966] :=
  dec_word 65536 51966 (by decide) (Nat.lt_of_lt_of_le (by decide : 51966 < 2 ^ 16) (Nat.pow_le_pow_right (by decide) (by decide)))

def r : Message := enc 64 (ms.getD 1 [])
def o : Message := enc 64 (ms.getD 4 [])
def c : Message := enc 64 (ms.getD 5 [])
theorem dr : dec 64 r = ms.getD 1 [] := by decide +kernel
theorem dO : dec 64 o = ms.getD 4 [] := by decide +kernel
theorem dc : dec 64 c = ms.getD 5 [] := by decide +kernel

theorem p1 : decs scheme [word 64 7] = [[7]] := congrArg (fun x => [x]) c0
theorem p4 : decs scheme [word 64 7,r,word 64 4660,word 65536 51966] = [[7],ms.getD 1 [],[4660],[51966]] := by
  have := c0; have := c1; have := c2; have := dr
  simp only [decs,List.mapIdx_cons,List.mapIdx_nil,widthAt]
  simp only [scheme,Toy.scheme]
  simp_all
theorem p5 : decs scheme [word 64 7,r,word 64 4660,word 65536 51966,o] = [[7],ms.getD 1 [],[4660],[51966],ms.getD 4 []] := by
  have := c0; have := c1; have := c2; have := dr; have := dO
  simp only [decs,List.mapIdx_cons,List.mapIdx_nil,widthAt]
  simp only [scheme,Toy.scheme]
  simp_all
theorem p6 : decs scheme [word 64 7,r,word 64 4660,word 65536 51966,o,c] =
    [[7],ms.getD 1 [],[4660],[51966],ms.getD 4 [],ms.getD 5 []] := by
  have := c0; have := c1; have := c2; have := dr; have := dO; have := dc
  simp only [decs,List.mapIdx_cons,List.mapIdx_nil,widthAt]
  simp only [scheme,Toy.scheme]
  simp_all

theorem strategy_last (d : List (List Message)) (xs : List Message) (last : d.getLast? = some xs) {ws : List (List Nat)}
    (read : decs scheme xs.tail = ws) (w : widthAt scheme xs.tail.length = 64) :
    honestStrategy scheme session Toy.holder d = (honest scheme session Toy.holder ws).map (enc 64) := by
  simp only [honestStrategy,last,Option.bind_some,read,w]

theorem run : verdict scheme session (honestStrategy scheme session Toy.holder) (coinsOf [7,4660,51966]) = some [true] := by
  have h1 : honestStrategy scheme session Toy.holder [[[],word 64 7]] = some r :=
    (strategy_last [[[],word 64 7]] [[],word 64 7] rfl p1 rfl).trans (by decide +kernel)
  have h2 : honestStrategy scheme session Toy.holder [[[],word 64 7],[[],word 64 7,r,word 64 4660,word 65536 51966]] =
      some o := (strategy_last [[[],word 64 7],[[],word 64 7,r,word 64 4660,word 65536 51966]]
        [[],word 64 7,r,word 64 4660,word 65536 51966] rfl p4 rfl).trans (by decide +kernel)
  have close : enc 64 [scheme.close (decs scheme [word 64 7,r,word 64 4660,word 65536 51966,o])] = c := by
    rw [p5]; decide +kernel
  have all : accepts scheme session (decs scheme [word 64 7,r,word 64 4660,word 65536 51966,o,
      enc 64 [scheme.close (decs scheme [word 64 7,r,word 64 4660,word 65536 51966,o])]]) = true := by
    rw [close,p6]; decide +kernel
  exact (verdict_one scheme session _ (coinsOf [7,4660,51966]) rfl h1 h2).trans (congrArg (fun b => some [b]) all)

end Deployed

private theorem point_of (N : Nat) (big : 2 ^ 16 ≤ N) : ∃ (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)),
    (S.sample = digits (2 ^ 64) ∧ S.coinWidth = 65536 ∧ D.samples = 1024 ∧ D.cap = 2 ^ 32 ∧
      Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Cs.getD (2*t+2) [] = List.range N) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧ 0 < D.windows := by
  refine ⟨Deployed.scheme,Deployed.session,honestStrategy Deployed.scheme Deployed.session Toy.holder,
    List.replicate 3 (List.range N),⟨rfl,rfl,rfl,rfl,rfl,fun t lt => ?_⟩,
    ⟨_,mem_vectors_same _ [7,4660,51966] fun c m => List.mem_range.mpr (Nat.lt_of_lt_of_le ?_ big),Deployed.run⟩,by decide⟩
  · have lt : t < 1 := lt
    obtain rfl : t = 0 := by omega
    rfl
  · revert c; decide

set_option exponentiation.threshold 2000 in
private theorem coins_many : 2 ^ 16 ≤ (2 ^ 64) ^ 1024 := by
  refine Nat.le_trans ?_ (Nat.pow_le_pow_right (by decide) (by decide : 1 ≤ 1024))
  decide

/-- **The hypotheses of `point` hold together** with an accepted honest run, at one window. The honest
    prover sends eight receipts, all of them opened; how many it sends is the prover's choice, up to the cap. -/
theorem point_satisfiable : ∃ (S : Scheme) (D : Session) (σ : Strategy) (Cs : List (List Nat)),
    (S.sample = digits (2 ^ 64) ∧ S.coinWidth = 65536 ∧ D.samples = 1024 ∧ D.cap = 2 ^ 32 ∧
      Cs.length = 2 * D.windows + 1 ∧ ∀ t < D.windows, Cs.getD (2*t+2) [] = List.range ((2 ^ 64) ^ 1024)) ∧
    (∃ v ∈ vectors Cs, verdict S D σ (coinsOf v) = some [true]) ∧ 0 < D.windows :=
  point_of _ coins_many

end Constructions.PoUB
