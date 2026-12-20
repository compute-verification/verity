import Accounting.Network

/-! A directed, synchronous port. Each of the 256 source bits goes to
    one identity gate at the receiver. Each gate fires just once. -/
namespace Verity.Example.Port
open Matrix

inductive Device | sender | receiver deriving DecidableEq
def circuit : CircuitDescription (fun _ => Unit) where
  size := 512
  gate i :=
    if h : i.val < 256 then .input
    else .apply (arity := 1) () (fun _ => ⟨i.val - 256,by omega⟩)
  outputCount := 256
  output i := ⟨256+i.val,by omega⟩
  locate _ := none

def index (g : circuit.Gate) : Fin 256 := ⟨g.val % 256,by omega⟩

private theorem source (g h : circuit.Gate) (uses : g ∈ circuit.sources h) :
    256 ≤ h.val ∧ g.val = h.val - 256 := by
  unfold CircuitDescription.sources at uses
  by_cases hi : h.val < 256
  · simp [circuit,hi] at uses; contradiction
  · simp only [circuit,dite_eq_right hi] at uses
    obtain ⟨_,rfl⟩ := List.mem_ofFn.mp uses
    exact ⟨by omega,rfl⟩

def placed : Placement circuit Device where
  device g := if g.val < 256 then .sender else .receiver
  tick g := 2 * ((index g).val / 16)
  forward := by
    intro g h uses
    obtain ⟨late,sub⟩ := source g h uses
    have hlt : h.val < 512 := h.isLt
    simp only [index]
    omega

def receivers : Device → Prop := (· = .receiver)
def window : Std.Rco Nat := ⟨0,32⟩

def bit (j i : Fin 16) : circuit.Gate := ⟨j.val * 16 + i.val,by change _ < 512; omega⟩

def batch (j : Fin 16) := List.ofFn fun i => (⟨Device.sender,Device.receiver,bit j i⟩ :
    Delivery Device circuit.Gate)

def transfer : Pebbling placed where
  held _ := []
  moves t := if h : t < 32 ∧ t % 2 = 0 then batch ⟨t/2,by omega⟩ else []

theorem legal : transfer.Legal where
  initial := rfl
  send := by
    intro t d m
    simp only [transfer] at m
    split at m
    · obtain ⟨i,rfl⟩ := List.mem_ofFn.mp m
      refine ⟨by change Device.sender ≠ Device.receiver; decide,.inr ?_⟩
      simp only [placed,index,bit]
      rw [ite_eq_left (by omega)]
      exact ⟨rfl,by omega⟩
    · contradiction
  keep := by simp [transfer]
  read := by
    intro h g uses
    obtain ⟨late,sub⟩ := source g h uses
    have hlt : h.val < 512 := h.isLt
    apply Or.inr
    simp only [transfer,placed,index,ite_eq_right (show ¬h.val < 256 by omega)]
    rw [dite_eq_left (by omega)]
    let j : Fin 16 := ⟨(h.val - 256)/16,by omega⟩
    let i : Fin 16 := ⟨g.val % 16,by omega⟩
    refine ⟨⟨.sender,.receiver,bit j i⟩,?_,rfl,Fin.ext ?_⟩
    · exact List.mem_ofFn.mpr ⟨i,by
        have eq : (2 * (h.val % 256 / 16)) / 2 = j.val := by dsimp [j]; omega
        simp [bit,eq]⟩
    · dsimp [bit,j,i]
      omega

def rate (s r : Device) := if s = .sender ∧ r = .receiver then 16 else 0

theorem mediated : Mediated receivers rate .sender .receiver := by
  refine ⟨by change Device.sender ≠ Device.receiver; decide,rfl,?_⟩
  intro x y
  cases x <;> cases y <;> simp [receivers]

theorem fits : transfer.Fits (fun _ => 0) rate := by
  constructor
  · simp [transfer]
  · intro t x y
    simp only [Pebbling.link,transfer]
    split
    · cases x <;> cases y <;> simp [batch,rate,List.ofFn_succ]
    · simp

def identityBit {n : Nat} (_ : Unit) (xs : Bits n) : Bool :=
  if h : 0 < n then xs ⟨0,h⟩ else false

def trace (x : Bits 256) := circuit.evaluate identityBit (fun g => x (index g))

theorem source_bit (x : Bits 256) (j i : Fin 16) :
    trace x (bit j i) = word (n := 16) (w := 16) x j i := by
  have lt : (bit j i).val < 256 := by dsimp [bit]; omega
  unfold trace
  rw [CircuitDescription.evaluate_input _ _ _ _ (by simp [CircuitDescription.computed,circuit,lt])]
  apply congrArg x
  exact Fin.ext (Nat.mod_eq_of_lt lt)

theorem receive (x : Bits 256) (i : Fin 256) : trace x (circuit.output i) = x i := by
  have hi : ¬ 256 + i.val < 256 := by omega
  unfold trace
  rw [CircuitDescription.evaluate]
  simp only [circuit,dite_eq_right hi,identityBit,dite_eq_left (show 0 < 1 by decide)]
  rw [CircuitDescription.evaluate_input _ _ _ _ (by
    simp [CircuitDescription.computed,Fin.castLE,i.isLt])]
  apply congrArg x
  apply Fin.ext
  simp [index,Fin.castLE,Nat.mod_eq_of_lt i.isLt]

/-- For every payload, the actual 32-tick schedule supplies exactly the
    observation used in a matching matrix period. The FIFO drains. -/
theorem observed (x : Bits 256) :
    sees transfer (trace x) .sender .receiver 0 (Link.expected x) ∧
    Link.release 2 (some []) (Link.expected (k := 16) x) = ⟨some [],Link.scheduled x⟩ := by
  refine ⟨?_,Link.onTime _⟩
  intro t
  simp only [Link.expected,Link.scheduled,Link.label,Pebbling.link,transfer,Nat.zero_add]
  by_cases even : t.val % 2 = 0
  · rw [dite_eq_left ⟨t.isLt,even⟩,ite_eq_left even,List.filter_eq_self.mpr]
    · simp only [batch,List.map_ofFn,payload,Option.map_some,Option.toList_some,List.flatMap_cons,
        List.flatMap_nil,List.append_nil]
      apply congrArg List.ofFn
      funext i
      exact source_bit ..
    · intro d mem
      obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
      simp
  · simp [even,payload]

theorem no_local_input (g : circuit.Gate) (fresh : placed.supplied receivers window g) : False := by
  have onDevice := fresh.2.1
  have primary := fresh.2.2.2
  by_cases h : g.val < 256
  · simp [receivers,placed,h] at onDevice
  · simp [circuit,CircuitDescription.computed,h] at primary

open Accounting Party

/-- Run the verifier with any prover and fixed registration. This port
    successfully transports each possible payload. Among distinct payloads
    only 2^192 can receive verdict one. The proof goes through the receiver's
    computed outputs, discharging the layout and memory obligations. -/
theorem verified_payloads (worlds : List (Bits 256)) (unique : worlds.Nodup)
    (child : Child) (reg : Registration) (t : Bits 256 → (system child).order.Tape Obs)
    (m : Bits 256 → (system child).order.Messages)
    (net : ∀ x, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (t x)
      ((system child).order.visible (attester 1) (m x)))
    (input : ∀ x, (Period.messages (t x)).network = Link.expected x) :
    hits worlds (fun x => (system child).verify (reg,())
      ((system child).order.visible verifier (m x)) = true) ≤ 2^192 := by
  let E := fun x => (system child).verify (reg,())
    ((system child).order.visible verifier (m x)) = true
  have cap := ingress_bound (n := 1) receivers 0 E (fun _ => transfer) trace child _
    (fixed_registration E reg) (fun x _ => t x) (fun x _ => m x)
    (fun x _ _ => net x) (fun _ h _ => h) (fun _ _ => fits) mediated
    (fun x _ i => by rw [input x,Subsingleton.elim i (0 : Fin 1)]; exact (observed x).1)
  let empty := fun _ : Bits 256 => (Fin.elim0 : Bits 0)
  have bound := receiver_bound (s := 0) (r := 0) (n := 1) receivers window E (fun _ => transfer)
    identityBit (fun x g => x (index g)) rfl cap (fun _ _ => legal)
    (fun _ _ => transfer.resident_bound fits .receiver 0) empty (by
      intro x y _ _ _ _
      refine ⟨rfl,fun _ _ _ => rfl,?_⟩
      exact fun g fresh => (no_local_input g fresh).elim)
  apply bound.count worlds unique
  intro x y _ _ same
  funext i
  have inside : placed.block receivers window (circuit.output i) := by
    have hi : ¬ 256 + i.val < 256 := by omega
    simp [Placement.block,placed,receivers,window,CircuitDescription.computed,circuit,hi,index]
    omega
  exact (receive x i).symm.trans ((congrFun same ⟨_,inside⟩).trans (receive y i))

end Verity.Example.Port
