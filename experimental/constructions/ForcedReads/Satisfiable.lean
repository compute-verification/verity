import constructions.ForcedReads.Instance
import constructions.ForcedReads.Valley

/-! The hypotheses of `headline` hold together, at two passes of two reads of 64-bit blocks and a device
    that decodes a young pair, with an accepted run that is not short and an error below one; and those of
    `valley` hold together at the valley's sizes, with a positive threshold and no run evaluated. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
open Verity.PoUS

theorem mem_tables : ∀ (n D : Nat) (v : Fin n → Fin D), v ∈ tables n D
  | 0, _, v => List.mem_singleton.mpr (funext fun i => i.elim0)
  | n+1, D, v => List.mem_flatMap.mpr ⟨fun i => v i.succ,mem_tables n D _,
      List.mem_map.mpr ⟨v 0,List.mem_finRange _,funext fun i => by cases i using Fin.cases <;> rfl⟩⟩

theorem mem_passes {R Z D coins : Nat} (y : Pass R Z D) (lt : y.2.2 < coins) : y ∈ passes R Z D coins :=
  List.mem_flatMap.mpr ⟨y.1,mem_tables _ _ _,List.mem_map.mpr ⟨y.2,List.mem_flatMap.mpr ⟨y.2.1,mem_tables _ _ _,
    List.mem_map.mpr ⟨y.2.2,List.mem_range.mpr lt,rfl⟩⟩,rfl⟩⟩

theorem mem_seqs_two {Y : Type} (ys : List Y) {a b : Y} (ha : a ∈ ys) (hb : b ∈ ys) : [a,b] ∈ seqs ys 2 := by
  exact List.mem_flatMap.mpr ⟨[a],List.mem_flatMap.mpr ⟨[],List.mem_singleton.mpr rfl,List.mem_map.mpr ⟨a,ha,rfl⟩⟩,
    List.mem_map.mpr ⟨b,hb,rfl⟩⟩

/-- A device whose every step is no forward call makes none. -/
theorem no_forward {N n R Z Q D k Load space b : Nat} (dev : Device (N*n) R Z Q D k Load space b)
    (never : ∀ h had s, isForward (dev.next h had s) = false) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
    (events : List Event) (slots : 0 < N*n) (x : Oracles (N*n) Q R D) :
    (deviceCalls dev z H0 events slots x).countP isForward ≤ 0 := by
  unfold deviceCalls
  generalize dev.steps = t
  generalize ({} : Had (2^b) R Z Q D) = g
  induction t generalizing g with
  | zero => exact Nat.le_refl _
  | succ t ih => rw [calls,List.countP_cons,never]; exact ih _

namespace Toy

/-- The honest device with a young pair, answering at the seeds it has seen: it loads slots 0 and 3,
    decodes slot 3 and answers both reads from what it loaded. -/
def reader : Device (2*2) 2 (2^20) (2^64) 65521 1 (2*2) 0 64 where
  held _ := 0
  load M σ := M σ
  part E _ := E
  next _ had s :=
    let E0 : Wide := (had.answers[0]?).getD 0
    let E1 : Wide := (had.answers[1]?).getD 0
    match had.sent.length, had.answers.length, had.decoded.length, had.hashed.length with
    | 4, 0, _, _ => .inl (.inl 0)
    | 4, 1, _, _ => .inl (.inl 3)
    | 4, _, 0, _ => .inl (.inr (.inr (3,E1)))
    | 4, _, _, _ => .inr (.inr 0)
    | 5, _, _, 0 => .inr (.inl ((s[0]?).getD 0,E0))
    | 5, _, _, _ => .inr (.inr ((had.hashed[0]?.map (·.2.val)).getD 0))
    | 6, _, _, _ => .inr (.inr 1)
    | 7, _, _, 1 => .inr (.inl ((s[1]?).getD 0,E1))
    | 7, _, _, _ => .inr (.inr ((had.hashed[1]?.map (·.2.val)).getD 0))
    | _, _, _, _ => .inr (.inr 0)
  steps := 14
  prior _ u := some (data u,salt u)
  opens := [3]

theorem reader_forward (h : Fin (2^0)) (had : Had (2^64) 2 (2^20) (2^64) 65521) (s : List (Fin (2^20))) :
    isForward (reader.next h had s) = false := by
  simp only [reader]
  split <;> rfl

theorem reader_writer (events : List Event) (family : List (Fin (2*2) → Wide)) :
    YoungWriter reader events family notThree 64 := by
  intro σ mem _
  have : σ = 3 := by simpa [reader] using mem
  subst this
  refine .inr fun M _ => ⟨_,rfl,?_⟩
  have := origin_le events ((3 : Fin (2*2)).val % 2)
  have : origin events ((3 : Fin (2*2)).val % 2) ≤ 1 := this
  simp only [data]
  omega

def reveals (x : Oracles (2*2) (2^64) 2 65521) (coin : Nat) : List Nat :=
  (uniform 2 coin 2).flatMap fun r => if r = 0 then [data 0,salt 0,(x.1 0).val] else [data 1,salt 1,(x.1 3).val]

/-- The words of the two blocks, and the two passes' seeds, digests and sample coins. -/
def words : Fin (2*2) → Wide := fun σ => if σ = 3 then 9876543210987654321 else 12345678901234567890
def drawn (s0 s1 : Fin (2^20)) (coin : Nat) : Pass 2 (2^20) 65521 :=
  let z : Fin 2 → Fin (2^20) := fun i => if i = 0 then s0 else s1
  (z,fun i => HWide (z i,if i = 0 then words 0 else words 3),coin)

end Toy

open Toy in
/-- **The hypotheses of `headline` hold together**: two passes, two reads each of 64-bit blocks, every
    memory of 64-bit words, every seed below 2^20, digest and sample coin below 1024. The device's decode of
    slot 3 is of a pair not credited, so `YoungWriter` is asked of it. One run is accepted, opens no collision
    and is not short, and its first pass's threshold is positive. The headline's bound over the number of
    executions is below one: its share is events.length · NUM over coins · D · 2^s · Z. -/
theorem satisfiable : ∃ (N n R Z Q D k Load space b : Nat) (events : List (List Event))
    (dev : List (Pass R Z D) → Device (N*n) R Z Q D k Load space b) (H0 : Fin Z × Fin Q → Fin D)
    (commit : Nat → Nat → Nat) (reveal : List (Pass R Z D) → Oracles (N*n) Q R D → Nat → List Nat)
    (samples coins C O : Nat) (slots : 0 < N*n) (credit : List (Pass R Z D) → Fin (N*n) → Bool) (K F a e s Y : Nat)
    (family : List (Fin (N*n) → Fin Q)),
    ((∀ h, Whole (fun σ => credit h σ || decide (σ ∈ (dev h).opens)) family) ∧
      (∀ h, ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit h σ = true →
        (dev h).decodes (upTo events h.length) M sent σ = (dev h).decodes (upTo events h.length) M' sent σ) ∧
      (∀ h, YoungWriter (dev h) (upTo events h.length) family (credit h) K) ∧
      (∀ h, (dev h).opens.length ≤ Y) ∧ (∀ es ∈ events, es.count .read = R) ∧ keyCount events.flatten ≤ n ∧
      (∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F) ∧
      2^K ≤ Q ∧ (∀ h, (dev h).steps+1 ≤ 2^a) ∧ 0 < D ∧ 0 < b) ∧
    (∃ M ∈ family, ∃ y ys, y :: ys ∈ seqs (passes R Z D coins) events.length ∧
      runAccepted M H0 commit samples coins events (stagesOf dev reveal (y :: ys)) C O slots = true ∧
      runShort events dev H0 commit reveal samples coins C O slots credit K F a e s M (y :: ys) = false ∧
      space + b*F + (a*(R + (dev []).opens.length) + K*e + s) <
        K * pairsNamed (posOf (upTo events 0)) (slotOf (upTo events 0) slots) (credit [])
          ((dev []).ends y.1 H0 (upTo events 0) slots (M,y.2.1))) ∧
    (0 < samples ∧ 1 < events.length ∧ ∀ h, (dev h).opens ≠ []) ∧
    events.length * (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
      (R * 2^a * events.length + R * R * events.length) * (D * 2^s) * coins) < coins * (D * 2^s * Z) := by
  refine ⟨2,2,2,2^20,2^64,65521,1,2*2,0,64,twoStacked,fun _ => reader,HWide,commit,fun _ => reveals,2,1024,96,64,
    by decide,fun _ => notThree,64,0,4,0,10,1,tables (2*2) (2^64),
    ⟨fun _ => whole_tables _ _ _,fun _ M _ M' _ sent σ c => ?_,fun _ => reader_writer _ _,fun _ => Nat.le_refl _,by decide,
      by decide,fun _ z x => no_forward reader reader_forward z HWide _ _ x,Nat.le_refl _,fun _ => (by decide : reader.steps + 1 ≤ 2^4),by decide,by decide⟩,
    ⟨words,mem_tables _ _ _,Toy.drawn 1000 2000 613,[Toy.drawn 3000 4000 806],
      mem_seqs_two _ (mem_passes _ (by decide)) (mem_passes _ (by decide)),by decide +kernel,by decide +kernel,by decide +kernel⟩,
    ⟨by decide,by decide,fun _ => by simp [reader]⟩,by decide +kernel⟩
  have : σ ∉ reader.opens := fun m => by
    have : σ = 3 := by simpa [reader] using m
    subst this
    cases c
  simp only [Device.decodes,this,false_and,ite_false]

/-- One pass over m blocks: each written, then m reads. -/
def wholePass (m : Nat) : List Event := (List.range m).map Event.write ++ List.replicate m .read

theorem wholePass_counts (m : Nat) : (wholePass m).count .read = m ∧ keyCount (wholePass m) = m := by
  have none : ((List.range m).map Event.write).countP (· == .read) = 0 := by
    rw [List.countP_map]
    exact List.countP_eq_zero.mpr fun _ _ h => by simp at h
  have all : ((List.range m).map Event.write).countP (· != .read) = m := by
    rw [List.countP_map]
    exact (List.countP_eq_length.mpr fun _ _ => by simp).trans List.length_range
  constructor
  · unfold wholePass
    rw [List.count_append,List.count_replicate_self]
    unfold List.count
    rw [none,Nat.zero_add]
  · unfold keyCount wholePass
    rw [List.countP_append,all,List.countP_replicate]
    simp

/-- **The hypotheses of `valley` hold together at every size**, for one pass that writes m blocks and makes m
    reads, over every memory and with every pair credited, for each device that decodes nothing, makes no
    forward call and takes fewer than 2^40 steps. At m = 3·2^20, K = 2^18 and Z = D = 2^256 they are the
    valley's own. No run is evaluated at that size: that one is accepted is not shown here. -/
theorem valley_hypotheses {m K Z D k Load space b : Nat} (dev : Device (m*m) m Z (2^K) D k Load space b)
    (plain : dev.opens = []) (never : ∀ h had s, isForward (dev.next h had s) = false) (steps : dev.steps + 1 ≤ 2^40)
    (H0 : Fin Z × Fin (2^K) → Fin D) (slots : 0 < m*m) (samples : Nat) :
    Whole (fun σ => true || decide (σ ∈ dev.opens)) (tables (m*m) (2^K)) ∧
      (∀ es, ∀ M ∈ tables (m*m) (2^K), ∀ M' ∈ tables (m*m) (2^K), ∀ sent σ, dev.decodes es M sent σ = dev.decodes es M' sent σ) ∧
      (∀ es, YoungWriter dev es (tables (m*m) (2^K)) (fun _ => true) K) ∧
      dev.opens.length ≤ 2^19 ∧ (∀ es ∈ [wholePass m], es.count .read = m) ∧ keyCount [wholePass m].flatten ≤ m ∧
      (∀ es z x, (deviceCalls dev z H0 es slots x).countP isForward ≤ 0) ∧
      dev.steps + 1 ≤ 2^40 ∧ ∃ coins, m^samples ≤ coins := by
  have writer : ∀ es, YoungWriter dev es (tables (m*m) (2^K)) (fun _ => true) K := fun es σ mem => by
    rw [plain] at mem; cases mem
  refine ⟨whole_tables _ _ _,fun es M _ M' _ sent σ => by simp [Device.decodes,plain],writer,
    by rw [plain]; exact Nat.zero_le _,fun es mem => ?_,?_,fun es z x => no_forward dev never z H0 es slots x,steps,
    _,Nat.le_refl _⟩
  · rw [List.mem_singleton.mp mem]; exact (wholePass_counts m).1
  · rw [List.flatten_singleton,(wholePass_counts m).2]; exact Nat.le_refl _

/-- The valley's threshold is positive where the reads name all 3·2^20 pairs, for a device that carries up to
    2^39 bits and decodes nothing: `valley` is not satisfied by a device merely because it loads nothing. -/
theorem valley_threshold (space : Nat) (carried : space ≤ 2^39) :
    space + (40*(3*2^20 + 0) + 2^18*767 + 170) < 2^18 * (3*2^20) := by omega

end Constructions.ForcedReads
