import constructions.ForcedReads.Honest

/-! Sealstacking and its mitigation by resealing: the two rules over a sequence of events with times,
    the theorem that under both a credited block's data is older than every key in use, a sequence
    violating it when either rule is dropped, and the stacking run that is accepted without them.

    A read in flight. A read is checked under the key its block had when its index was sent
    (`read_under_key_at_index`), so a re-key between a read's index and its digest would not change
    what the read must answer, and the prover, which starts both, keeps the old encoding until its read
    is done. The read is credited by the block's state at the moment its index was sent. In the graph a
    read's three messages are consecutive. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds.Execution

/-- **A read answers under the commitment and key in use when its index was sent**, whatever its seed
    and digest. ONE execution; no assumption. -/
theorem read_under_key_at_index (v : View) (j s h c σ : Nat) (data : v.data.lookup j = some c)
    (key : v.keys.lookup j = some σ) :
    view [.read] [[j],[s],[h]] v = some ({v with reads := v.reads ++ [⟨j,c,σ,s,h⟩]},[]) := by
  simp [view,data,key]

/-- A sequence of events, each with its time. -/
abbrev Timed := List (Nat × Event)

/-- The latest time, at or before t, of an event the test picks. -/
def latest (es : Timed) (hit : Event → Bool) (t : Nat) : Option Nat :=
  ((es.filter fun e => hit e.2 && decide (e.1 ≤ t)).map (·.1)).max?

/-- When the data block j holds at time t was committed. -/
def dataTime (es : Timed) (j t : Nat) : Option Nat := latest es (· == .write j) t

/-- When the key block j has in use at time t was drawn: at its latest write or re-key. -/
def keyTime (es : Timed) (j t : Nat) : Option Nat := latest es (fun e => e == .write j || e == .rekey j) t

/-- The blocks the sequence writes. -/
def blocks (es : Timed) : List Nat := es.filterMap fun
  | (_,.write j) => some j
  | _ => none

theorem latest_mem {es : Timed} {hit : Event → Bool} {t k : Nat} (h : latest es hit t = some k) :
    ∃ e, (k,e) ∈ es ∧ hit e = true ∧ k ≤ t := by
  have := List.max?_mem h
  simp only [List.mem_map,List.mem_filter,Bool.and_eq_true,decide_eq_true_eq] at this
  obtain ⟨⟨τ,e⟩,⟨m,he,le⟩,rfl⟩ := this
  exact ⟨e,m,he,le⟩

/-- In a sequence whose times do not decrease, an earlier time is at an earlier position. -/
theorem position_lt {es : Timed} (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {a b d k : Nat} {e e' : Event}
    (ha : es[a]? = some (d,e)) (hb : es[b]? = some (k,e')) (lt : d < k) : a < b := by
  obtain ⟨la,ea⟩ := List.getElem?_eq_some_iff.mp ha
  obtain ⟨lb,eb⟩ := List.getElem?_eq_some_iff.mp hb
  rcases Nat.lt_trichotomy a b with ab | rfl | ab
  · exact ab
  · rw [ea] at eb; cases eb; omega
  · have := List.pairwise_iff_getElem.mp sorted b a lb la ab
    simp only [ea,eb] at this; omega

/-- **The order of times is the order of events.** In a sequence whose times do not decrease, data
    committed at d and a key drawn at k > d are a write at a position before the write or re-key that
    drew the key. -/
theorem write_before_key {es : Timed} (sorted : es.Pairwise fun a b => a.1 ≤ b.1) {x y t d k : Nat}
    (dx : dataTime es x t = some d) (ky : keyTime es y t = some k) (lt : d < k) :
    ∃ a b : Nat, a < b ∧ es[a]? = some (d,Event.write x) ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) := by
  obtain ⟨e,m,he,_⟩ := latest_mem dx
  obtain ⟨e',m',he',_⟩ := latest_mem ky
  obtain rfl : e = Event.write x := by simpa using he
  obtain ⟨a,ha⟩ := List.mem_iff_getElem?.mp m
  obtain ⟨b,hb⟩ := List.mem_iff_getElem?.mp m'
  have ey : e' = Event.write y ∨ e' = Event.rekey y := by simpa using he'
  exact ⟨a,b,position_lt sorted ha hb lt,ha,by rcases ey with rfl | rfl <;> simp [hb]⟩

/-- **R1, keys expire**: up to the horizon T, every key in use was drawn less than P ago. -/
def KeysExpire (es : Timed) (P T : Nat) : Prop :=
  ∀ t, t ≤ T → ∀ j ∈ blocks es, ∀ k ∈ keyTime es j t, t < k + P

/-- **R2, new data waits**: block j is credited at time t once its data has been committed for P. -/
def Credited (P : Nat) (es : Timed) (j t : Nat) : Prop := ∃ d, dataTime es j t = some d ∧ d + P ≤ t

/-- Crediting without R2: a block is credited as soon as it is written. -/
def Written (es : Timed) (j t : Nat) : Prop := ∃ d, dataTime es j t = some d

/-- The conclusion: at time t, every credited block's data was committed before every key in use was
    drawn. -/
def DataBeforeKeys (credited : Timed → Nat → Nat → Prop) (es : Timed) (t : Nat) : Prop :=
  ∀ x, credited es x t → ∀ y ∈ blocks es, ∀ d k, dataTime es x t = some d → keyTime es y t = some k → d < k

/-- **Under both rules, at every moment, every credited block's data is older than every key in use.**
    About one sequence of events; no assumption. -/
theorem data_before_keys {es : Timed} {P T : Nat} (r1 : KeysExpire es P T) {t : Nat} (le : t ≤ T) :
    DataBeforeKeys (Credited P) es t := by
  intro x ⟨d',at_,old⟩ y mem d k dx ky
  have := r1 t le y mem k ky
  rw [at_] at dx; cases dx
  omega

/-- Without R1: block 0's key is drawn at time 0 and never again; block 1 is written at time 1 and
    credited at 1 + P with block 0's first key still in use. R2 holds by the definition of credit. -/
theorem without_keys_expire :
    let es : Timed := [(0,.write 0),(1,.write 1)]
    ¬ DataBeforeKeys (Credited 4) es 5 := by
  intro es h
  exact absurd (h 1 ⟨1,by decide,by decide⟩ 0 (by decide) 1 0 (by decide) (by decide)) (by decide)

/-- Without R2: both keys are fresh at every time up to the horizon, and block 1, credited when
    written at time 1, is younger than block 0's key. -/
theorem without_new_data_waits :
    let es : Timed := [(0,.write 0),(1,.write 1),(2,.rekey 0),(3,.rekey 1)]
    KeysExpire es 4 3 ∧ ¬ DataBeforeKeys Written es 1 := by
  refine ⟨by unfold KeysExpire; decide,fun h => ?_⟩
  exact absurd (h 1 ⟨1,by decide⟩ 0 (by decide) 1 0 (by decide) (by decide)) (by decide)

/-! What the order buys. Data sent after a key can be that key's encoding of another block: the run
    below is accepted, and one held string answers for both blocks. -/

namespace Toy

/-- A prover whose second block's data is the first block's encoding under the key it has just seen. -/
def stacker : Strategy := answering (fun _ => 64) fun ms =>
  let σ₀ := (ms[1]?.bind List.head?).getD 0
  let stack : Witness := {plan with data := fun k => if k = 1 then scheme.codec.encode σ₀ (plan.data 0) else plan.data k}
  honestReply scheme stack (closed [[.write 0,.write 1,.read,.read]]) ms {}

#guard passVerdict scheme [[.write 0,.write 1,.read,.read]] stacker Toy.coin = some [true]

end Toy

end Constructions.ForcedReads
