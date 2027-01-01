module

public import Proofs.Flock.Claims.ZK.Prefix

@[expose] public section
set_option autoImplicit false
namespace Claims.ZKMal.Proto

variable {W : Type} (G : Proto W) (H : Msg → Msg) (x : Msg) (ν : G.Nonce)

/-- For analysis only. Decode even invalid answers. The opening check
below still runs on the original bytes, before releasing a reply. -/
def challenges (a : Fin (G.K x + 1) → Out) :=
  List.ofFn fun j : Fin (G.K x) => G.dec (msgOf (a j.succ))

theorem challenges_take (a : Fin (G.K x + 1) → Out) (i : Fin (G.K x + 1)) :
    (ansHist a i).tail.map (fun p => G.dec p.2) = (G.challenges x a).take (i.val - 1) := by
  apply List.ext_getElem
  · simp only [ansHist, List.length_map, List.length_tail, List.length_ofFn, challenges, List.length_take]
    omega
  · intro j hj _
    simp only [ansHist, List.getElem_map, List.getElem_tail, List.getElem_ofFn,
      challenges, List.getElem_take]
    rfl

/-- Apply the original hello, opening checks and abort behavior to a
sequence of replies indexed by the number of challenges opened. -/
def framePrefix (a : Fin (G.K x + 1) → Out) (send : ℕ → Msg) (i : Fin (G.K x + 1)) : Msg :=
  G.pmG H x ν (fun cs => .ret (send cs.length)) (ansHist a i)

/-- A public rendering of each proper prefix determines the entire
extraction run, even for malformed or missing openings. -/
theorem preStrat_frame (gen : G.Rand → List G.Coin → OC Msg)
    (r : G.Rand) (a : Fin (G.K x + 1) → Out) (send : ℕ → Msg)
    (reply : ∀ j < G.K x, gen r ((G.challenges x a).take j) = .ret (send j)) :
    (G.preStrat H x ν gen).msg r a = G.framePrefix H x ν a send := by
  funext i
  change G.pmG H x ν (gen r) (ansHist a i) = _
  unfold framePrefix pmG
  have eq := G.challenges_take x a i
  have len : (ansHist a i).length = i.val := List.length_ofFn
  cases h : ansHist a i with
  | nil => rfl
  | cons p ops =>
    rw [h] at len eq
    simp only [List.length_cons] at len
    have bound : i.val - 1 < G.K x := by omega
    have size : ((G.challenges x a).take (i.val - 1)).length = i.val - 1 := by
      rw [List.length_take, challenges, List.length_ofFn, Nat.min_eq_left bound.le]
    simp only [List.tail_cons] at eq
    cases p
    simp only [strat, eq, size, reply _ bound]

/-- A public renderer can use the completed challenge sequence in its
definition if the current reply depends only on the decoded prefix. -/
theorem framePrefix_congr {a b : Fin (G.K x + 1) → Out} {i : Fin (G.K x + 1)}
    (same : ∀ j, j < i → a j = b j) (f g : ℕ → Msg)
    (agree : ∀ j < G.K x, (G.challenges x a).take j = (G.challenges x b).take j → f j = g j) :
    G.framePrefix H x ν a f i = G.framePrefix H x ν b g i := by
  have e := ansHist_congr a b i same
  have shared := G.challenges_take x a i
  rw [e, G.challenges_take] at shared
  have len : (ansHist b i).length = i.val := List.length_ofFn
  unfold framePrefix pmG
  rw [e]
  cases h : ansHist b i with
  | nil => rfl
  | cons p ops =>
    rw [h, List.length_cons] at len
    have size : ops.length = i.val - 1 := by omega
    have bound : i.val - 1 < G.K x := by omega
    cases p
    simp only [strat, List.length_map, size, agree _ bound shared.symm]

end Claims.ZKMal.Proto
