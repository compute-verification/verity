module

public import security.Proofs.Protocols.Network
public import security.Proofs.Accounting.Pebbling

@[expose] public section

namespace Verity
open Accounting
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}

namespace Pebbling
variable (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) {space : L → Nat} {rate : L → L → Nat}

/-- The bits in the memory slots, padded to s. Any variation in which
    gates these slots represent must be accounted for separately. -/
def contents (s : Nat) (gs : List C.Gate) (τ : C.Trace) : Bits s :=
  fun i => ((gs[i.val]?).map τ).getD false

theorem contents_eq {s : Nat} {gs : List C.Gate} {τ υ : C.Trace}
    (fits : gs.length ≤ s) (eq : contents s gs τ = contents s gs υ)
    (g : C.Gate) (mem : g ∈ gs) : τ g = υ g := by
  obtain ⟨i,h,rfl⟩ := List.getElem_of_mem mem
  have same := congrFun eq ⟨i,Nat.lt_of_lt_of_le h fits⟩
  simpa only [contents,List.getElem?_eq_getElem h,Option.map_some,Option.getD_some] using same

variable {W K : Type} {s b c : Nat} {E : W → Prop}

/-- A fixed schedule fixes the identities for free. If schedules vary,
    the record must determine which source each retained or delivered bit
    represents. Charge any additional information to side, with new inputs. -/
def explained (devices : L → Prop) (ticks : Std.Rco Nat) (run : W → Pebbling p) (τ : W → C.Trace)
    (E : W → Prop) (net : W → K) (side : W → Bits c) :=
  ∀ u v, E u → E v → net u = net v → side u = side v →
    (run u).resident devices ticks.lower = (run v).resident devices ticks.lower ∧
    (∀ t, ticks.lower ≤ t → t < ticks.upper → (run u).incoming devices t = (run v).incoming devices t) ∧
    (∀ g, p.supplied devices ticks g → τ u g = τ v g)

/-- Derive the old cut premise. The wire sources are deduced from legal
    moves. The network record determines actual payloads at each tick. -/
theorem coverage (run : W → Pebbling p) (τ : W → C.Trace)
    (net : W → K) (side : W → Bits c)
    (legal : ∀ w, E w → (run w).Legal)
    (memory : ∀ w, E w → ((run w).resident devices ticks.lower).length ≤ s)
    (layout : explained devices ticks run τ E net side)
    (payload : ∀ u v, E u → E v → net u = net v → ∀ t, ticks.lower ≤ t → t < ticks.upper →
      ((run u).incoming devices t).map (τ u) = ((run v).incoming devices t).map (τ v)) :
    C.covers (p.block devices ticks) τ E (fun w => (contents s ((run w).resident devices ticks.lower) (τ w),net w,side w)) := by
  intro g cross u v hu hv same
  obtain ⟨state,pair⟩ := Prod.mk.inj same
  obtain ⟨obs,extra⟩ := Prod.mk.inj pair
  obtain ⟨slots,route,fresh⟩ := layout u v hu hv obs extra
  rcases (run u).boundary devices ticks (legal u hu) g cross with held | ⟨t,lo,hi,entry⟩ | localInput
  · rw [← slots] at state
    exact contents_eq (memory u hu) state g held
  · have h := payload u v hu hv obs t lo hi
    rw [← route t lo hi] at h
    exact List.map_inj_left.mp h _ entry
  · exact fresh g localInput

end Pebbling
end Verity
