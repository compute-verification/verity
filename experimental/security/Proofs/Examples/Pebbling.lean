module

public import security.Proofs.Protocols.PoUB
public import security.Proofs.Examples.Blocks
public import security.Proofs.Accounting.Local
public import security.Proofs.Accounting.Probes

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Example.SharedWork

private def addr (i : Fin 5) : source.Gate := i
private def copy : Delivery Device source.Gate := ⟨.memory,.chip,addr 0⟩

/-- Keep the bit on chip after its first use, or fetch it again. -/
def schedule (cache : Bool) : Pebbling placement where
  held t := match t with
    | 1 => [(.memory,addr 0)]
    | 2 => [(if cache then .chip else .memory,addr 0)]
    | _ => []
  moves t := match t with
    | 1 => [copy]
    | 2 => if cache then [] else [copy]
    | _ => []

theorem legal (cache : Bool) : (schedule cache).Legal where
  initial := rfl
  send := by
    intro t d m
    match t with
    | 0 | _+3 => simp [schedule] at m
    | 1 | 2 =>
      cases cache <;> simp [schedule] at m <;> subst d <;>
        simp [copy,Pebbling.localAt,schedule]
  keep := by
    intro t
    match t with
    | 0 | 1 =>
      unfold Pebbling.available Pebbling.localAt
      intro x; cases x <;> cases cache <;> decide
    | _+2 => simp [schedule]
  read := by
    unfold Pebbling.available Pebbling.localAt
    cases cache <;> decide

def rate (x y : Device) := if x = .memory ∧ y = .chip then 1 else 0

theorem fits_one (cache : Bool) : (schedule cache).Fits (fun _ => 1) rate := by
  constructor
  · intro t x
    refine Nat.le_trans (List.length_filter_le _ _) ?_
    match t with
    | 0 | 1 | 2 | _+3 => simp [schedule]
  · intro t a b
    match t with
    | 0 | _+3 => simp [Pebbling.link,schedule]
    | 1 | 2 => cases cache <;> cases a <;> cases b <;> simp [Pebbling.link,schedule,rate,copy]

theorem only_remote (cache : Bool) :
    ∀ g ∈ (schedule cache).received chip ⟨1,3⟩, g = (0 : Fin 5) := by
  cases cache <;> simp [Pebbling.received,chip,List.ofFn_succ,Pebbling.incoming,schedule,copy,addr]
  all_goals exact fun _ h => List.mem_singleton.mp h

theorem transfers :
    (schedule true).delivered chip ⟨1,3⟩ = 1 ∧ (schedule false).delivered chip ⟨1,3⟩ = 2 := by
  simp [Pebbling.delivered,Pebbling.received,chip,List.ofFn_succ,Pebbling.incoming,schedule,copy]

/-- Two physical deliveries of the same bit. Both uses together
    require precisely one bit of information when the salts are fixed. -/
theorem repeated :
    let reads := (schedule false).received chip ⟨1,3⟩
    let payload := fun b : Bool =>
      Pebbling.contents reads.length reads (actual (fun i => if i == 0 then b else false))
    let z := fun b : Bool => (fun _ : Fin 1 => b)
    ∀ k, PoUB.Requires (fun _ => ()) payload z k ↔ k ≤ 1 := by
  intro reads payload z k
  have first (b : Bool) : (payload b) ⟨0,by
      change 0 < (schedule false).delivered chip ⟨1,3⟩
      rw [transfers.2]; decide⟩ = b := by
    simp [payload,reads,Pebbling.contents,Pebbling.received,chip,List.ofFn_succ,
      Pebbling.incoming,schedule,copy,values,addr,delivered]
    rfl
  refine ⟨fun h => h.width, fun bound => ⟨?_,?_⟩⟩
  · intro u v eq
    have h := (Prod.mk.inj eq).2
    change payload u = payload v at h
    have same := first u
    rw [h,first] at same
    exact congrArg z same.symm
  · intro n f enough
    cases n with
    | succ n => omega
    | zero =>
      have impossible := enough (u := false) (v := true)
        (Prod.ext rfl (funext fun i => Fin.elim0 i))
      exact Bool.false_ne_true (congrFun impossible 0) |>.elim

/-- The same two XORs form the block in both selections. The memory
    transfer crosses the chip boundary and stays within the server. -/
theorem same_block :
    placement.block chip ⟨1,3⟩ = placement.block server ⟨1,3⟩ ∧
    (schedule true).delivered chip ⟨1,3⟩ = 1 ∧
    (schedule true).delivered server ⟨1,3⟩ = 0 := by
  refine ⟨?_,transfers.1,?_⟩
  · funext g
    apply propext
    unfold Placement.block
    dsimp only [chip,server,placement]
    revert g
    decide
  · simp [Pebbling.delivered,Pebbling.received,server,List.ofFn_succ,Pebbling.incoming,schedule]

/-- Minimum incoming traffic for two XORs. Memory has one slot. The chip
    may have none. Start at tick zero so prefetching is charged too. -/
theorem two_reads_iff (slots bits : Nat) :
    (∃ q : Pebbling placement, q.Legal ∧
      q.Fits (fun x => if x = .chip then slots else 1) rate ∧
      q.delivered chip ⟨0,3⟩ ≤ bits) ↔ (if slots = 0 then 2 else 1) ≤ bits := by
  constructor
  · rintro ⟨q,ok,fits,bound⟩
    have first : placement.ingress chip ⟨0,2⟩ (addr 0) := by
      exact ⟨⟨addr 2, by unfold Placement.block chip; decide, by decide⟩, crossing.1.2⟩
    have second : placement.ingress chip ⟨2,3⟩ (addr 0) := ⟨crossing.2.2.2.2,crossing.1.2⟩
    have space : (q.resident chip 2).length ≤ slots := q.resident_bound fits Device.chip 2
    have lower := q.two_reads chip (by decide : 2 ≤ 3) ok space
      (gs := [addr 0]) (by simp) (by simpa using first) (by simpa using second)
    change 1 + (1 - slots) ≤ q.delivered chip ⟨0,3⟩ at lower
    split <;> omega
  · intro bound
    let keep := decide (slots ≠ 0)
    refine ⟨schedule keep,legal keep,⟨?_,(fits_one keep).2⟩,?_⟩
    · intro t x
      by_cases h : x = .chip ∧ slots = 0
      · obtain ⟨rfl,rfl⟩ := h
        match t with
        | 0 | 1 | 2 | _+3 => simp [keep,schedule]
      · exact Nat.le_trans ((fits_one keep).1 t x) (by dsimp only; split <;> grind)
    · by_cases h : slots = 0 <;>
        simpa [Pebbling.delivered,Pebbling.received,chip,List.ofFn_succ,
          Pebbling.incoming,schedule,copy,keep,h] using bound

/-- Start the window at tick zero. An external device that knows the
    address supplies the selected bit at its input. The chip receives
    one bit, retains nothing before the cut and answers any of eight
    queries. No other information enters the chip. -/
def queryWindow : Std.Rco Nat := ⟨0,3⟩

private def probe (d : Bits 8) (i : Fin 8) : Bits 3 :=
  fun j => if j == 0 then d i else false

theorem remote_help :
    let q := schedule true
    (q.resident chip 0).length = 0 ∧ q.delivered chip queryWindow = 1 ∧
    (q.later chip queryWindow).length = 1 ∧
    (∀ d i, actual (probe d i) (addr 2) = d i) ∧
    Accounting.possibilities (fun _ => True)
      (fun d i => source.values (placement.block chip queryWindow) (actual (probe d i))) (2^8) := by
  intro q
  have zero : (q.resident chip queryWindow.lower).length = 0 := rfl
  have incoming : q.delivered chip queryWindow = 1 := by
    simp [q,Pebbling.delivered,Pebbling.received,queryWindow,chip,List.ofFn_succ,
      Pebbling.incoming,schedule,copy]
  have after : (q.later chip queryWindow).length = 1 := by
    simp [q,Pebbling.later,Pebbling.received,queryWindow,chip,List.ofFn_succ,
      Pebbling.incoming,schedule,copy]
  refine ⟨zero,incoming,after,?_,?_⟩
  · intro d i
    rw [values]
    change xor (d i) false = d i
    simp
  · have cap := q.probes chip queryWindow (m := 7) (legal true) Binary.eval
      (fun d i => delivered (probe d i)) (fun _ => True)
      (fun _ => (Fin.elim0 : Bits 0))
      (fun _ _ _ _ early => False.elim (Nat.not_lt_zero _ early)) (by
        intro u v _ _ _ i g supply
        match g with
        | ⟨0,_⟩ => have bad : Device.memory = Device.chip := supply.2.1; contradiction
        | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => rfl)
    rw [zero,incoming,after] at cap
    exact cap

end Verity.Example.SharedWork

namespace Verity.Example.SharedWork.Order
open Accounting

/- Place the two remote input bits at one sender. The chip XORs them
   and also XORs the first with a local zero. Both arrive in one tick.
   Let the sender choose the order so the payload always reads 0,1. -/
def placed : Placement source Device where
  device g := if g.val < 2 then .memory else .chip
  tick _ := 0
  forward := fun _ => Nat.le_refl _

def second : Delivery Device source.Gate := ⟨.memory,.chip,addr 1⟩

def transfer (w : Bool) : Pebbling placed where
  held _ := []
  moves t := match t with
    | 0 => if w then [second,copy] else [copy,second]
    | _+1 => []

def values (w : Bool) := actual (fun i => if i == 0 then w else if i == 1 then !w else false)

theorem legitimate (w : Bool) : (transfer w).Legal where
  initial := rfl
  send := by
    intro t d m
    cases t with
    | zero =>
      cases w <;> simp [transfer] at m <;> rcases m with rfl|rfl <;>
        unfold Pebbling.localAt <;> decide
    | succ _ => simp [transfer] at m
  keep := by simp [transfer]
  read := by
    unfold Pebbling.available Pebbling.localAt
    cases w <;> decide

theorem capacity (w : Bool) : (transfer w).Fits (fun _ => 0) (fun x y => 2 * rate x y) := by
  constructor
  · simp [transfer]
  · intro t a b
    cases t with
    | zero => cases w <;> cases a <;> cases b <;>
        simp [Pebbling.link,transfer,second,copy,rate]
    | succ _ => simp [Pebbling.link,transfer]

theorem only_link : Mediated chip (fun x y => 2 * rate x y) .memory .chip := by
  refine ⟨by change Device.memory ≠ Device.chip; decide,rfl,?_⟩
  intro x y
  cases x <;> cases y <;> simp [chip]

noncomputable def observed (w : Bool) := (transfer w).arrived chip 0 32 (values w)

theorem same_payload : observed false = observed true := by
  funext j
  simp only [observed,Pebbling.arrived,Nat.zero_add]
  cases j.val with
  | zero =>
    simp [Pebbling.incoming,transfer,copy,second,chip,values,SharedWork.values]
    exact ⟨rfl,rfl⟩
  | succ _ => rfl

/-- A fixed link, empty memory, constant local input and identical ordered bits
    do not suffice if the choice of source addresses is free. -/
theorem different_results : source.values (placed.block chip ⟨0,32⟩) (values false) ≠
    source.values (placed.block chip ⟨0,32⟩) (values true) := by
  intro eq
  have member : placed.block chip ⟨0,32⟩ (addr 4) := by
    unfold Placement.block
    dsimp only [placed,chip]
    decide
  have bad := congrFun eq ⟨addr 4,member⟩
  simp only [CircuitDescription.values,values,SharedWork.values] at bad
  change false = true at bad
  contradiction

theorem need_addresses : ¬ Pebbling.explained chip ⟨0,32⟩ transfer values (fun _ => True)
    observed (fun _ => (Fin.elim0 : Bits 0)) := by
  intro explained
  have h := (explained false true trivial trivial same_payload rfl).2.1 0 (Nat.le_refl _) (by change 0 < 32; decide)
  simp [Pebbling.incoming,transfer,copy,second,chip] at h
  have bad : (0 : Nat) = 1 := congrArg Fin.val h.1
  contradiction

end Verity.Example.SharedWork.Order
