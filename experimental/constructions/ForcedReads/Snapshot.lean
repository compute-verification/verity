module

public import constructions.ForcedReads.Synchronous
public import constructions.ForcedReads.Sound
public import security.Proofs.Examples.Transfer.SharedSeed

/-! A read-only cycle. The verifier opens every read. We count the
    circuit computing the address and digest messages, excluding the
    initial commitments, preprocessing, and the final openings. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads.Snapshot
open Verity Verity.Transfer Common Rounds Synchronous

variable {n m d b w k : Nat}

def schedule (n m : Nat) : Schedule := ⟨n,[List.replicate m .read]⟩

private abbrev State := Option (List (List Nat)) × List Nat × List Nat × List Nat

private theorem scan (step : Event → State → Option (ForInStep State))
    (one : ∀ j, j < n → ∀ js acc,
      step .read (none,j::js,[],acc) = some (.yield (none,js,[],j::acc)))
    (a : Fin m → Fin n) (acc : List Nat) :
    forIn (List.replicate m .read) (none,List.ofFn (Fin.val ∘ a),[],acc) step =
      some (none,[],[],(List.ofFn (Fin.val ∘ a)).reverse ++ acc) := by
  induction m generalizing acc with
  | zero => simp
  | succ m ih =>
    rw [List.replicate_succ,List.ofFn_succ,List.forIn_cons,Function.comp_apply,one _ (a 0).isLt]
    simpa [Function.comp_def] using ih (fun i => a i.succ) ((a 0).val::acc)

theorem eligible (a : Fin m → Fin n) :
    (schedule n m).eligible (List.ofFn (Fin.val ∘ a)) = some [List.ofFn (Fin.val ∘ a)] := by
  simp only [Schedule.eligible,schedule,List.forIn_cons]
  rw [scan (n := n) _ _ a]
  · simp [guard]
  · intro j hj js acc
    simp [hj,guard]

theorem distinct (a : Fin m → Fin n) :
    ((schedule n m).distinctSlotBits [List.ofFn (Fin.val ∘ a)]).countP id = Chosen.distinct a := by
  have range : List.range n = (List.finRange n).map Fin.val := by
    apply List.ext_getElem <;> simp
  simp only [Schedule.distinctSlotBits,schedule,List.flatMap_cons,List.flatMap_nil,List.append_nil,range,
    List.countP_map,Chosen.distinct]
  apply List.countP_congr
  intro i _
  simp [Chosen.touched,List.mem_ofFn,Fin.ext_iff]

/-- The commitment reveals the data bit. Both the encoding and the
    receipt are XORs. Every occurrence is opened, including repeats. -/
def scheme (d : Nat) : Scheme :=
  { codec := late ⟨fun _ => id,fun _ => id,fun _ _ => rfl,fun _ _ => rfl⟩
    hash := Nat.xor
    commit := fun B _ => B
    sample := fun _ count => List.range count
    widths := {Widths.all 1 with index := d} }

def events (n m : Nat) :=
  ((List.range n).map Event.write ++ (List.range n).map Event.rekey) ++ List.replicate m .read

private theorem layout : (schedule n m).events = [events n m] := by
  simp [schedule,Schedule.events,events]

/-- Fix the common cycle key. The store x.1 consists of encoded bits,
    so its corresponding plaintexts are those bits XOR the key.
    y lists the digests actually sent, with no correctness condition. -/
def records (key : Bool) (x : Reads.Draw n m) (a : Fin m → Fin n) (y : Bits m) :=
  List.ofFn fun j => Read.mk (a j).val (x.1 (a j) ^^ key).toNat key.toNat
      (x.2 j).toNat (y j).toNat

/-- Identify the address and digest wires in the transcript using both
    parsers used by the verifier. Initial write keys and openings are free. -/
def Observed (d : Nat) (key : Bool) (x : Reads.Draw n m)
    (a : Fin m → Fin n) (y : Bits m) (ms : List Message) : Prop :=
  indices (scheme d) (schedule n m).events ms = some (List.ofFn (Fin.val ∘ a)) ∧
    ∃ v coin ws, view (events n m)
        (decs (widthAt (passWidths (scheme d).widths (schedule n m).events)) ms) {} =
        some (v,[[coin],ws]) ∧ v.reads = records key x a y

private theorem xor_cancel (u key s y : Bool) (h : y.toNat =
    s.toNat ^^^ ((u ^^ key).toNat ^^^ key.toNat)) : y = (s ^^ u) := by
  cases u <;> cases key <;> cases s <;> cases y <;> first | rfl | contradiction

/-- On a read-only snapshot the actual distinct-slot verdict identifies
    both the count and the entire vector of masked answers. -/
theorem checked {key : Bool} {x : Reads.Draw n m} {a : Fin m → Fin n} {y : Bits m}
    {ms : List Message} {bits : Message} (seen : Observed d key x a y ms)
    (ok : verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits) :
    bits.countP id = Chosen.distinct a ∧ ∀ j, y j = (x.2 j ^^ x.1 (a j)) := by
  obtain ⟨names,v,coin,ws,parsed,reads⟩ := seen
  obtain ⟨pass,rs,got,rfl⟩ := Synchronous.verdict_spec ok
  constructor
  · unfold eligibleReadsAfterCheck at got
    simp only [names,pass] at got
    cases had : (schedule n m).admissible (scheme d) <;>
      simp [had,eligible,guard,failure] at got
    rw [← got,distinct]
  intro j
  rw [layout] at parsed pass
  simp only [test,List.tail_cons,acceptsPasses] at pass
  rw [parsed] at pass
  simp only [reads,Bool.and_eq_true,acceptsPasses,and_true] at pass
  obtain ⟨r,B,salt,enc,at_,holds,_,_⟩ := opened_checks _ _ _ _ pass j.val
    (by simp [records,scheme,j.isLt])
  simp only [records,List.getElem?_ofFn,j.isLt,↓reduceDIte,Fin.eta,Option.some.injEq] at at_
  subst r
  obtain ⟨⟨data,digest⟩,_⟩ := (Read.checks_iff ..).mp holds
  change (x.1 (a j) ^^ key).toNat = B at data
  subst B
  exact xor_cancel _ key _ _ digest

/-- The actual low-bit-first address format of the exchange. -/
def name (d : Nat) (i : Fin n) : Bits d := fun j => i.val.testBit j.val

theorem names_unique (room : n ≤ 2^d) : Function.Injective (name (n := n) d) := by
  intro i j same
  have words : word d i.val = word d j.val := by
    apply List.ext_getElem
    · simp [length_word]
    intro l h _
    simp only [length_word] at h
    simpa [word,name,h] using congrFun same ⟨l,h⟩
  apply Fin.ext
  exact (unword_word (Nat.lt_of_lt_of_le i.isLt room)).symm.trans
    ((congrArg unword words).trans (unword_word (Nat.lt_of_lt_of_le j.isLt room)))

private theorem credited {key : Bool} {x : Reads.Draw n m} {a : Fin m → Fin n} {y : Bits m}
    (accepted : ∃ ms bits, Observed d key x a y ms ∧
      verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits ∧
      k ≤ bits.countP id) :
    k ≤ Chosen.distinct a ∧ ∀ j, y j = (x.2 j ^^ x.1 (a j)) := by
  obtain ⟨ms,bits,seen,ok,enough⟩ := accepted
  obtain ⟨num,digests⟩ := checked seen ok
  exact ⟨num ▸ enough,digests⟩

/-- Transfer a claim about the address and digest wires through the
    read-only verifier. Refusals stay in the denominator. For a fixed key
    we range over every encoded snapshot and challenge vector. -/
theorem bounds {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
    {E : Reads.Draw n m → Prop} {key : Bool}
    {addr : Reads.Draw n m → Fin m → Fin n} {sent : Reads.Draw n m → Bits m}
    (pos : 0 < n) (room : n ≤ 2^d)
    (accepted : ∀ x, E x → ∃ ms bits, Observed d key x (addr x) (sent x) ms ∧
      verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits ∧
      k ≤ bits.countP id)
    (run : Complexity.Prepared eval E Prod.fst Chosen.visible
      (Chosen.outputs (name d) addr sent) w b) :
    hits (Reads.draws n m) E ≤ 2^(b+m+(n-k)) ∧
    (Reads.Majority E →
      k ≤ b ∧ (∀ a, (∀ x, E x → addr x = a) → m ≤ w)) ∧
    ((Reads.draws n m).length < hits (Reads.draws n m) E + 2^m → m ≤ w) := by
  have fact (x) (hx : E x) : k ≤ Chosen.distinct (addr x) ∧ sent x = Chosen.receipts addr x := by
    obtain ⟨num,digests⟩ := credited (accepted x hx)
    exact ⟨num,funext digests⟩
  have credit := fun x hx => (fact x hx).1
  obtain ⟨save,fit⟩ := run
  have joint : Complexity.Prepared eval E Prod.fst Chosen.visible
      (Chosen.answers (name d) addr) w b := by
    refine ⟨save,fit.readout id (Nat.le_refl _) ?_⟩
    intro x hx
    simp only [Chosen.answers,Chosen.outputs,Complexity.joint,(fact x hx).2,Function.comp_id]
  have digests : Complexity.Prepared eval E Prod.fst Chosen.visible (Chosen.receipts addr) w b :=
    ⟨save,fit.readout Sum.inr (Nat.le_refl _) (fun x hx => (fact x hx).2)⟩
  exact ⟨Chosen.count (names_unique room) credit joint,
    fun many => ⟨Chosen.saved (names_unique room) credit joint many,
      fun a same => Chosen.fixed a same digests many⟩,Chosen.work pos digests⟩

/-- For every fixed key vector, including one key repeated for every
    slot, varying the plaintext snapshot gives the same count. This
    does not assert uniformity when only the keys vary. -/
theorem plaintexts (keys : Bits n) (E : Reads.Draw n m → Prop) :
    hits (Reads.draws n m) (fun x => E (fun i => x.1 i ^^ keys i,x.2)) =
      hits (Reads.draws n m) E :=
  permute ((Reads.uniform n m).perm (fun x => (fun i => x.1 i ^^ keys i,x.2))
    (fun x => Prod.ext (funext fun i => by simp) rfl)) E

/-- Keep the plaintexts fixed across all runs. Only the common cycle
    key and the read challenges vary. The timing of the address choices
    is a separate premise about the prover across successful runs. -/
theorem shared {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
    (B : Bits n) {E : Bits 1 × Bits m → Prop}
    {addr : Bits 1 × Bits m → Fin m → Fin n} {sent : Bits 1 × Bits m → Bits m}
    (accepted : ∀ x, E x → ∃ ms bits,
      Observed d (x.1 0) (fun i => B i ^^ x.1 0,x.2) (addr x) (sent x) ms ∧
      verdict (scheme d) (schedule n m) (schedule n m).distinctSlotBits ms = true :: bits ∧
      k ≤ bits.countP id)
    (live : SharedSeed.Live E addr)
    (run : Complexity.Prepared eval E Prod.fst SharedSeed.visible
      (Chosen.outputs (name d) addr sent) w b)
    (many : Reads.Majority E) :
    (∀ σ, SharedSeed.cost B k m σ ≤ w) ∧
    (∀ a, (∀ x, E x → addr x = a) → m ≤ w) := by
  have fact := fun x hx => credited (accepted x hx)
  obtain ⟨save,fit⟩ := run
  have digests : Complexity.Prepared eval E Prod.fst SharedSeed.visible
      (SharedSeed.receipts B addr) w b :=
    ⟨save,fit.readout Sum.inr (Nat.le_refl _) (fun x hx => funext (fact x hx).2)⟩
  exact ⟨SharedSeed.necessary live many digests (fun x hx => (fact x hx).1),
    SharedSeed.fixed live many digests⟩

/-- Two plaintexts are committed before the cycle key. The address of
    a zero encoding, if one exists, is sent before the read challenge s.
    Only s is sent as the digest. The selected read is always opened. -/
def trial (u v key s : Bool) : List Message :=
  let B : Bits 2 := fun i => if i.val = 0 then u else v
  let slot := Chosen.pick 0 (fun i => B i ^^ key)
  [[u],[false],[v],[false],[key],[key],word 1 slot.val,[s],[s],[false],[B slot,false,B slot ^^ key]]

/-- The example uses the same address and digest observations as the bound. -/
theorem trial_observed (u v key s : Bool) :
    let E : Bits 2 := fun i => (if i.val = 0 then u else v) ^^ key
    Observed 1 key (E,fun _ : Fin 1 => s) (fun _ => Chosen.pick 0 E)
      (fun _ => s) (trial u v key s) := by
  cases u <;> cases v <;> cases key <;> cases s <;>
    exact ⟨rfl,_,_,_,rfl,rfl⟩

/-- The verifier credits one slot on three of four plaintext snapshots
    at either key and either challenge. In the remaining case it rejects. -/
theorem twoSlots (u v key s : Bool) :
    verdict (scheme 1) (schedule 2 1) (schedule 2 1).distinctSlotBits (trial u v key s) =
      if u = key then [true,true,false] else
      if v = key then [true,false,true] else [false] := by
  cases u <;> cases v <;> cases key <;> cases s <;> decide

end Constructions.ForcedReads.Snapshot
