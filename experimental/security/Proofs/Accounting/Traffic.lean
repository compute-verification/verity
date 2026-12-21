import security.Proofs.Accounting.Release
import security.Proofs.Accounting.Hardware
import evidence.Examples.Matrix.Measured

namespace Verity.Matrix
open Party Accounting

/-- For a verified period the authentic link observation is the precise
    32-tick history of the sixteen declaration frames. -/
theorem traffic (child : Child) (reg : Registration)
    (t : (system child).order.Tape Obs) (m : (system child).order.Messages)
    (net : (system child).order.sent (attester 1) ((system child).sends (attester 1) ((),()))
      t ((system child).order.visible (attester 1) m))
    (ok : (system child).verify (reg,())
      ((system child).order.visible verifier m) = true) :
    let d := (request child ((system child).order.visible verifier m)).declaration
    let arrivals := (Period.messages t).network
    pinned reg d = true ∧ arrivals = Link.expected d.roots ∧
      (List.ofFn arrivals).flatten.length = 16 := by
  have h := grid child reg t m net ok
  have x := Link.exact h.2.1 h.2.2
  exact ⟨h.1,x.1,x.2.2⟩

private abbrev Other := (Fin 4 → Bits 16) × (Fin 8 → Bits 16)

private def other (d : Declaration) : Other :=
  (fun i => root d ((i.castAdd 4).castAdd 8),fun i => root d (Fin.natAdd 8 i))

private def restore (reg : Registration) (x : Other) : Gate → Bits 16 :=
  Fin.addCases (m := 8) (n := 8) (motive := fun _ => Bits 16)
    (Fin.addCases (m := 4) (n := 4) (motive := fun _ => Bits 16) x.1 reg) x.2

private theorem restore_other {reg : Registration} {d : Declaration}
    (pin : pinned reg d = true) : restore reg (other d) = root d := by
  funext i
  cases i using Fin.addCases (m := 8) (n := 8) with
  | right j => simp only [restore,Fin.addCases_right,other]
  | left j =>
    cases j using Fin.addCases (m := 4) (n := 4) with
    | left k => simp [restore,other]
    | right k =>
      simp only [restore,Fin.addCases_left,Fin.addCases_right]
      funext b
      exact (eq_of_beq (List.all_eq_true.mp (List.all_eq_true.mp pin k (List.mem_finRange _))
        b (List.mem_finRange _))).symm

/-- Twelve unpinned 16-bit frames per period include 96 blinding
    bits. The same four pinned frames can vary across runs, yet their
    description is charged only once for the entire history. -/
theorem traffic_bound {W : Type} {r n : Nat} (E : W → Prop) (reg : W → Registration)
    (d : W → Fin n → Declaration) (obs : W → Fin n → Net) (cost : possibilities E reg (2^r))
    (matched : ∀ w, E w → ∀ i, pinned (reg w) (d w i) = true ∧
      obs w i = Link.expected (d w i).roots) :
    possibilities E obs (2^(r+192*n)) := by
  have rest : possibilities E (fun w i => other (d w i)) ((2^192)^n) := by
    apply patterns
    intro i
    have a := patterns E (fun w => (other (d w i)).1) (2^16) (fun _ => bits E _)
    have b := patterns E (fun w => (other (d w i)).2) (2^16) (fun _ => bits E _)
    exact a.pair b
  rw [Nat.pow_add, Nat.pow_mul]
  apply (cost.pair rest).map
    (fun x i => Link.expected (k := 16) (pack (Vector.ofFn ∘ restore x.1 (x.2 i))).get)
  intro w h
  funext i
  obtain ⟨pin,arrivals⟩ := matched w h i
  rw [arrivals, restore_other pin]
  funext t
  unfold Link.expected Link.scheduled
  rw [show word (n := 16) (w := 16) (pack (Vector.ofFn ∘ root (d w i))).get = root (d w i)
    from funext fun j => (word_pack _ j).trans (get_ofFn _)]
  rfl

/-- Receiver blocks of one circuit. Cover their joint dependencies
    with the initial state, all measured arrivals, and the remaining
    inputs. This is an information bound, with no claim that a later
    frame is available at an earlier tick. -/
theorem receiver {W : Type} {s r c n : Nat} {Op : Nat → Type} (C : CircuitDescription Op)
    (blocks : Fin n → C.Gate → Prop) (eval : ∀ {n}, Op n → Bits n → Bool)
    (x : W → C.Trace) (state : W → Bits s) (obs : W → Fin n → Net) (side : W → Bits c)
    (E : W → Prop) (reg : W → Registration) (d : W → Fin n → Declaration)
    (cost : possibilities E reg (2^r))
    (matched : ∀ w, E w → ∀ i, pinned (reg w) (d w i) = true ∧
      obs w i = Link.expected (d w i).roots)
    (boundary : ∀ i, C.covers (blocks i) (fun w => C.evaluate eval (x w)) E
      (fun w => (state w,obs w,side w))) :
    possibilities E (fun w i => C.values (blocks i) (C.evaluate eval (x w))) (2^(s+(r+192*n)+c)) :=
  together C eval x blocks _ (capacity state obs side (traffic_bound E reg d obs cost matched))
    boundary

theorem fixed_registration {W : Type} (E : W → Prop) (reg : Registration) :
    possibilities E (fun _ => reg) (2^0) := ⟨[reg],by simp,fun _ _ => List.mem_cons_self⟩

theorem any_registration {W : Type} (E : W → Prop) (reg : W → Registration) :
    possibilities E reg (2^64) :=
  patterns E reg (2^16) (fun _ => bits E _)

/-- All blinds appear on the link. They never enter tile correctness.
    Registration separately fixes those on gates 4 through 7. -/
theorem blindings (salt : Bits 8) (values blinds : Gate → Bits 8) :
    let rows := fun g => (⟨values g,blinds g⟩ : Rows.Row 8 8)
    let d : Declaration := ⟨salt,(Rows.publish Rows.encode rows).get⟩
    M d = (fun i => ¬correct salt i (byte ∘ values)) ∧
      ∀ g : Gate, Link.expected (k := 16) d.roots ⟨2*g.val,by omega⟩ = [(Rows.encode (rows g)).get] := by
  intro rows d
  have read : recover d = byte ∘ values := by
    funext g
    simp only [recover,root,d,Rows.word_publish,Rows.table,Rows.roundtrip]
    rfl
  constructor
  · unfold M
    rw [read]
  · intro g
    have atTick (payload : Bits (16*16)) : Link.expected (k := 16) payload ⟨2*g.val,by omega⟩ = [word payload g] := by
      simp [Link.expected, Link.scheduled, Link.label]
    rw [atTick]
    simp only [d, Rows.word_publish, Rows.table]

end Verity.Matrix
