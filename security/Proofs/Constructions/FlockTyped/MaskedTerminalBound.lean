module

public import Proofs.Constructions.FlockTyped.MaskedTerminalOrder
import security.Proofs.Transfer.Finite

/-! The last query error of the masked verifier against any prover. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest : Type} [Field F] [Extension F] [CharP F 2] [DecidableEq F]
  [DecidableEq Digest] {S : Constraints}
  (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (rad : ℕ → ℕ)

/-- The authenticated clear suffix passes even though no nearby fold
explains the claim. Missing and conflicting rows are charged separately. -/
def TerminalError (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (k : HiddenCoins F) (r : HiddenResponse Digest F F) (o : Openings Digest)
    (pool : ℕ → List (Entry Digest)) : Prop :=
  let test := checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o
  let sch := hiddenSchedule S.m
  let R := sch.length - 1
  let lv := fun l => sch.getD l noLevel
  let size := fun l => 2 ^ (lv l).lanes + if l = 0 then extraLanes else 0
  let levels := checkedLevels low sch cap (r.folds.modifyHead fun f => { f with rounds := [] }) k.opening
  let word := recoveredWord node leaf saltBits ((cap :: r.folds.map (·.cap)).getD R []) (lv R) (size R) (pool R)
  let W := weightAt ω low S b k.opening R lv
  let A := (lanes (hiddenBefore packing ω low padding S rep r k o R).claim r.last k.opening.rounds).1
  test.2.2 = true ∧ Hold test.2.1 ∧
    (∀ j < sch.length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j (pool j) (entries levels o)) ∧
    Folds packing ω S rad word (lastIndex S.m) W k.opening.rounds ∧
    ∀ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) word g →
      A ≠ (foldedAt W k.opening.rounds g).inner

/-- Select the repetition and its own openings in the session. -/
def SessionTerminalError (second : Bool) (c : MaskedSessionCoins F S)
    (m : MaskedSessionResponse Digest F S) (pool : ℕ → List (Entry Digest)) : Prop :=
  let k := if second then c.second else c.first
  let u := if second then m.second else m.first
  let o := if second then m.openings.2 else m.openings.1
  let b := openingBasis lagrange skip pinned packing (link S c.points) u.covered k.plain
  TerminalError packing ω padding node leaf saltBits low rad (if second then 1 else 0)
    m.root b k.opening u.covered.opening o.table pool

variable (σ : Strategy) (d : MaskedSessionResponse Digest F S)
  (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
  (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
  (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
    hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)

include shape nodup h1 h2 uniform in
/-- Fix the other draws of the session, even the ones issued after
the final query. The successful continuations form a possibly empty family. -/
theorem masked_terminal_block (second : Bool) (c : MaskedSessionCoins F S)
    (pool : ℕ → List (Entry Digest)) :
    let Q := slotCount S (lastIndex S.m)
    let K := alphaCount S (lastIndex S.m)
    let ts := draws elements (Q + K + 1)
    let session := fun t => sessionTerminal second c (toQueryCoins Q K t)
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    (∀ t ∈ ts, (session t).Fit) →
    hits ts (fun t => SessionTerminalError lagrange skip pinned packing ω padding node leaf
      saltBits low rad second (session t) (run (session t)) pool) ≤
      queriesBound S rad elements.length 1 (lastIndex S.m) := by
  intro Q K ts session run fit
  let sent := fun t => run (session t)
  let m := fun t => if second then (sent t).second else (sent t).first
  let k := fun t => if second then (session t).second else (session t).first
  let o := fun t => (if second then (sent t).openings.2 else (sent t).openings.1).table
  let b := fun t => openingBasis lagrange skip pinned packing (link S c.points) (m t).covered (k t).plain
  let rep := if second then 1 else 0
  let err := fun t => TerminalError packing ω padding node leaf saltBits low rad rep
    (sent t).root (b t) (k t).opening (m t).covered.opening (o t) pool
  have pts (t) : (session t).points = c.points := by cases second <;> rfl
  have changeEvent (t) : SessionTerminalError lagrange skip pinned packing ω padding node leaf
      saltBits low rad second (session t) (sent t) pool = err t := by
    unfold SessionTerminalError
    rw [pts]
  change hits ts (fun t => SessionTerminalError _ _ _ _ _ _ _ _ _ _ _ second (session t) (sent t) pool) ≤ _
  simp only [changeEvent]
  refine hits_of_some _ _ _ fun t ht hit => ?_
  let I := {y // y ∈ ts ∧ err y}
  let base : I := ⟨t, ht, hit⟩
  have order (x y : I) := terminal_order coin bits digest width lagrange skip pinned packing σ d
    second c (toQueryCoins Q K x.val) (toQueryCoins Q K y.val) (fit _ x.property.1) (fit _ y.property.1)
  have fixed (x : I) : TerminalError packing ω padding node leaf saltBits low rad rep
      (sent t).root (b t) (k x.val).opening (m x.val).covered.opening (o x.val) pool := by
    have root : (sent t).root = (sent x.val).root := (order base x).1
    have basis : b t = b x.val := (order base x).2.1
    rw [root, basis]
    exact x.property.2
  have fk (x : I) : (k x.val).Fit := by
    have f := fit x.val x.property.1
    cases second
    · exact f.1
    · exact f.2
  have shaped (x : I) : (m x.val).covered.opening.Shaped S.m := by
    have ok : (maskedSessionPhase coin bits digest width S).Shaped (sent x.val) :=
      Phase.fill_shaped _ d _ shape
    have both := (maskedSessionPhase_shaped coin bits digest width _ _).mp ok
    cases second
    · exact both.1
    · exact both.2
  have bound := hidden_terminal_pool coin bits digest width packing ω low padding node leaf saltBits S rep
    (sent t).root (b t) h1 h2 elements nodup rad uniform pool (fun x : I => (k x.val).opening)
    (fun x => (m x.val).covered.opening) (fun x => o x.val) (fun x => (fk x).1) shaped
    (by intro x y; cases second <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩)
    (fun x y => (order x y).2.2) (fun x => (fixed x).1) (fun x => (fixed x).2.1)
    (fun x => (fixed x).2.2.1)
  refine (hits.mono_mem ts ?_).trans bound
  intro y hy e
  let x : I := ⟨y, hy, e⟩
  exact ⟨x, by cases second <;> rfl, (fixed x).2.2.2⟩

include nodup in
/-- The final query error for either repetition on the actual list of
masked sessions. Only parsed replies enter the event. The cross product
states a rate without division or a nonempty challenge assumption. -/
theorem masked_terminal_bound {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (defaultReply : MaskedSessionResponse Digest F (constraints s))
    (valid : (maskedSessionPhase coin bits digest width (constraints s)).Shaped defaultReply)
    (large : 22 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
    (flat : ∀ t ≤ (levelOf (constraints s).m (lastIndex (constraints s).m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (second : Bool) (root : List (Entry Digest))
    (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F (constraints s) → List (Entry Digest))
    (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let R := lastIndex S.m
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionTerminalError lagrange skip pinned packing ω padding node leaf saltBits low rad second
        c m (maskedPools root later c second)) * elements.length ^ (slotCount S R + alphaCount S R + 1) ≤
      cs.length * queriesBound S rad elements.length 1 R := by
  intro S cs R run
  let Q := slotCount (constraints s) R
  let K := alphaCount (constraints s) R
  let ts := draws elements (Q + K + 1)
  let join := fun (c : MaskedSessionCoins F S) t => sessionTerminal second c (toQueryCoins Q K t)
  obtain ⟨xs, split⟩ := session_terminal_split elements (constraints s) second
  let cost := queriesBound (constraints s) rad elements.length 1 R
  have len : cs.length = xs.length * ts.length := by
    rw [split.length_eq, List.length_map, Transfer.pairs_length]
  rw [← length_draws, len, Nat.mul_right_comm xs.length ts.length cost]
  apply Nat.mul_le_mul_right
  refine hits_splits cs xs ts join split _ cost ?_
  intro c hc
  have fit (t) (ht : t ∈ ts) : (join c t).Fit := by
    apply fit_maskedSession (elements := elements)
    exact split.mem_iff.mpr (List.mem_map.mpr ⟨(c, t), by unfold Transfer.pairs; simpa [hc] using ht, rfl⟩)
  refine (hits.mono_mem ts ?_).trans (masked_terminal_block coin bits digest width lagrange skip pinned
    packing ω padding node leaf saltBits low rad σ defaultReply valid elements nodup large small flat second c
    (maskedPools root later c second) fit)
  rintro t _ ⟨m, ok, err⟩
  have sent := masked_sent_reads coin bits digest width D commit constraints s σ (join c t) defaultReply m valid ok
  rw [show maskedPools root later (join c t) second = maskedPools root later c second from
    terminal_pools root later fixed second c _] at err
  rw [← sent] at err
  exact err

end Constructions.FlockTyped
