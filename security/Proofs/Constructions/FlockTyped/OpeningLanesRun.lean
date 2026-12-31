module

public import Proofs.Constructions.FlockTyped.OpeningFoldsMiss

/-! Level l's lane messages at any prover's run of the conversation: those of its opening (`openingAt`) with level l's
lane coins a draw (`laneMsg`), so each reads only the lane coins before it (`laneMsg_causal`), and where the run reads
it is the response's (`laneMsg_response`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section bridge
variable {E Digest : Type} [Field E]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

variable (w : Fin 2) (c₀ : SessionCoins E (constraints s)) (l : Nat) (p : RepetitionCoins E (constraints s))

/-- The coins c₀ with repetition w's p's, level l's lane coins q. -/
def lanesCoins (q : List (Wide E)) : SessionCoins E (constraints s) := c₀.put w (setLanes (constraints s) l p q)

/-- **Level l's lane message k of any prover σ**, at lane coins q: (0, 0) where it does not read. -/
def laneMsg (q : List (Wide E)) (k : Nat) : Said E :=
  (laneMessages (constraints s) (openingAt coin numberBits digest digestBits D commit constraints s σ w
    (lanesCoins D commit constraints s w c₀ l p q)) l).getD k (0, 0)

/-- Lane message k at any coins that agree with c₀ before repetition w, whose level-l lane coins are q's to coin k. -/
theorem laneMsg_order (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (q q' : List (Wide E))
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s))
    (fq' : (setLanes (constraints s) l p q').opening.Fit (constraints s)) (same : q.take (k + 1) = q'.take (k + 1))
    (c' : SessionCoins E (constraints s)) (pts : c'.points = c₀.points) (first : w = 1 → c'.first = c₀.first)
    (rep : c'.rep w = setLanes (constraints s) l p q') :
    laneMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p q k =
      (laneMessages (constraints s) (openingAt coin numberBits digest digestBits D commit constraints s σ w c') l).getD k
        (0, 0) := by
  have rep₀ : (lanesCoins D commit constraints s w c₀ l p q).rep w = setLanes (constraints s) l p q := put_rep _ _ _
  obtain ⟨z, li, rr, pt, bt, fo⟩ := setLanes_before (constraints s) l p q
  obtain ⟨z', li', rr', pt', bt', fo'⟩ := setLanes_before (constraints s) l p q'
  have F := openingAt_follows coin numberBits digest digestBits D commit constraints s σ w
    (lanesCoins D commit constraints s w c₀ l p q) c' ((put_points _ _ _).trans pts.symm)
    (fun h => (put_first _ _ _ h).trans (first h).symm) (fun h => by rw [lanesCoins, put_first _ _ _ h]; exact fit h)
    (by rw [rep₀]; exact fq) (by rw [rep]; exact fq') (by rw [rep₀, rep, z, z']) (by rw [rep₀, rep, li, li'])
    (by rw [rep₀, rep, rr, rr'])
  rw [rep₀, rep] at F
  exact lane_follows coin numberBits digest digestBits F fq fq' (pt.trans pt'.symm) (bt.trans bt'.symm)
    (openingAt_shaped ..) (openingAt_shaped ..) (fo.trans fo'.symm) hl k hk _
    (by rw [laneCoins_setLanes _ l p q fq, laneCoins_setLanes _ l p q' fq', same])

/-- **Any prover's lane message reads only the lane coins before it.** Of the draws: the coins have the schedule's
    lengths, and at w = 1 the first repetition's opening coins. -/
theorem laneMsg_causal (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (q q' : List (Wide E))
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s))
    (fq' : (setLanes (constraints s) l p q').opening.Fit (constraints s))
    (same : q.take (k + 1) = q'.take (k + 1)) :
    laneMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p q k =
      laneMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p q' k :=
  laneMsg_order coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl k hk fit q q' fq fq' same _
    (put_points _ _ _) (fun h => put_first _ _ _ h) (put_rep _ _ _)

/-- **Any prover's lane message, read**: where the run at c' reads, with c' agreeing with the lane coins q up to
    repetition w, its level-l lane message k is `laneMsg`'s at q. Of the draws: the coins have the schedule's lengths,
    and at w = 1 the first repetition's opening coins. -/
theorem laneMsg_response (hl : l ≤ lastIndex (constraints s).m) (k : Nat) (hk : k < lanesAt (constraints s).m l - 1)
    (fit : w = 1 → c₀.first.opening.Fit (constraints s)) (q : List (Wide E))
    (fq : (setLanes (constraints s) l p q).opening.Fit (constraints s))
    (c' : SessionCoins E (constraints s)) (agree : Agree w (lanesCoins D commit constraints s w c₀ l p q) c')
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c' = some m) :
    laneMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p q k =
      (laneMessages (constraints s) (m.rep w).opening l).getD k (0, 0) := by
  obtain ⟨pts, first, rep⟩ := agree_rep agree
  rw [laneMsg_order coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl k hk fit q q fq fq rfl c' pts
    first rep, openingAt_reads coin numberBits digest digestBits D commit constraints s σ w c' m hm]

/-- **The opening's head is fixed by the coins before level l's lanes**, for any prover: at two coins agreeing as
    `lanes_coinsBefore` asks, the responses, where they read, have repetition w's value, first message and levels below
    l the same. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's, have the schedule's
    lengths. -/
theorem head_fixed (hl : l ≤ lastIndex (constraints s).m) (c c' : SessionCoins E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (fitW : (c.rep w).opening.Fit (constraints s)) (fitW' : (c'.rep w).opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (m.rep w).opening.value = (m'.rep w).opening.value ∧ (m.rep w).opening.first = (m'.rep w).opening.first ∧
      (m.rep w).opening.folds.take l = (m'.rep w).opening.folds.take l := by
  obtain ⟨F, sh, sh'⟩ := responses_follow coin numberBits digest digestBits D commit constraints s σ w c c' pts first fit fitW
    fitW' hz hlc hr m m' hm hm'
  exact head_follows coin numberBits digest digestBits F fitW fitW' point batch sh sh' folds
    (by simpa [lastIndex, length_schedule] using hl)

end bridge

end Constructions.FlockTyped
