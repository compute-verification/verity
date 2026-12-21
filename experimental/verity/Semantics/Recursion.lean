import verity.Semantics.Protocol

namespace Verity.Recursion
open Party Schedule

/-- The inner verifier is public coin. Device reports, directed verifier
    sends and other traffic stay outside this transformation. -/
def eligible : Schedule → Bool
  | empty | challenge _ | send prover [verifier] _ => true
  | send .. => false
  | seq a b | par a b => eligible a && eligible b

/-- At each prover send publish a commitment of fixed width. The outer
    verifier issues each challenge at exactly the corresponding leaf. -/
def hide (width : Nat) : Schedule → Schedule
  | empty => empty
  | send .. => send prover [verifier] width
  | challenge n => challenge n
  | seq a b => seq (hide width a) (hide width b)
  | par a b => par (hide width a) (hide width b)

/-- Challenges in structural order, with their launch round and width. -/
def challenges : Schedule → Nat → List (Nat × Nat)
  | empty, _ | send .., _ => []
  | challenge n, start => [(start,n)]
  | seq a b, start => challenges a start ++ challenges b (start + a.rounds)
  | par a b, start => challenges a start ++ challenges b start

theorem preserves (width : Nat) (s : Schedule) :
    (hide width s).rounds = s.rounds ∧ challenges (hide width s) = challenges s := by
  induction s with
  | empty | send | challenge => exact ⟨rfl,rfl⟩
  | seq a b ha hb | par a b ha hb =>
    constructor
    · simp only [hide, rounds, ha.1, hb.1]
    · funext start
      simp only [hide, challenges, ha.1, ha.2, hb.2]

/-- Ordinals within one invocation ignore parentheses and empty steps.
    The construction must bind the invocation and fixed schedule separately. -/
def slots : Schedule → Nat
  | empty | challenge _ => 0
  | send .. => 1
  | seq a b | par a b => slots a + slots b

def Blinds (B : Type) : Schedule → Type
  | empty | challenge _ => Unit
  | send .. => B
  | seq a b | par a b => Blinds B a × Blinds B b

variable {width : Nat} {Blind : Type}
    (commit : Nat → {n : Nat} → Bits n → Blind → Message width)

private def equal {n : Nat} (a b : Bits n) := List.ofFn a == List.ofFn b

def matchesAt : (s : Schedule) → Nat → s.Messages → Blinds Blind s →
    (hide width s).Seen verifier → Bool
  | empty, _, _, _, _ => true
  | send _ _ _, offset, m, r, c => equal (commit offset m.get r).get c
  | challenge _, _, raw, _, issued => equal raw issued
  | seq a b, offset, m, r, c | par a b, offset, m, r, c =>
    matchesAt a offset m.1 r.1 c.1 &&
    matchesAt b (offset + slots a) m.2 r.2 c.2

theorem regroup (a b c : Schedule) (i : Nat) (ma : a.Messages) (mb : b.Messages)
    (mc : c.Messages) (ra : Blinds Blind a) (rb : Blinds Blind b) (rc : Blinds Blind c)
    (va : (hide width a).Seen verifier) (vb : (hide width b).Seen verifier)
    (vc : (hide width c).Seen verifier) :
    matchesAt commit (.seq (.seq a b) c) i ((ma,mb),mc) ((ra,rb),rc) ((va,vb),vc) =
    matchesAt commit (.seq a (.seq b c)) i (ma,mb,mc) (ra,rb,rc) (va,vb,vc) := by
  simp only [matchesAt, slots, Nat.add_assoc, Bool.and_assoc]

/-- The outer argument proves this relation. Its public input contains
    the statement and the messages the verifier actually saw. -/
def goal {S : Type} (order : Schedule) (verify : S → order.Seen verifier → Bool)
    (statement : S × (hide width order).Seen verifier)
    (witness : order.Messages × Blinds Blind order) : Bool :=
  eligible order && matchesAt commit order 0 witness.1 witness.2 statement.2 &&
    verify statement.1 (order.visible verifier witness.1)

/-- Project a completed inner transcript into the public messages of the
    recursive invocation. The private witness is the original messages
    paired with these blindings. No challenge is sampled a second time. -/
def publish : (s : Schedule) → Nat → s.Messages → Blinds Blind s → (hide width s).Messages
  | empty, _, _, _ => ()
  | send _ _ _, offset, m, r => commit offset m.get r
  | challenge _, _, m, _ => m
  | seq a b, offset, m, r | par a b, offset, m, r =>
    (publish a offset m.1 r.1, publish b (offset + slots a) m.2 r.2)

theorem opens (s : Schedule) (offset : Nat) (m : s.Messages) (r : Blinds Blind s) :
    matchesAt commit s offset m r
      ((hide width s).visible verifier (publish commit s offset m r)) = true := by
  induction s generalizing offset with
  | empty => rfl
  | challenge n => exact beq_self_eq_true (List.ofFn m)
  | send _ _ _ => exact beq_self_eq_true (List.ofFn (commit offset m.get r).get)
  | seq a b ha hb | par a b ha hb =>
    exact Bool.and_eq_true_iff.mpr ⟨ha offset m.1 r.1, hb (offset + slots a) m.2 r.2⟩

variable {S H : Type} (order : Schedule) (verify : S → order.Seen verifier → Bool)

/-- Honest publication preserves the inner decision in both directions. -/
theorem faithful (s : S) (allowed : eligible order = true)
    (m : order.Messages) (r : Blinds Blind order) :
    goal commit order verify (s,(hide width order).visible verifier
        (publish commit order 0 m r)) (m,r) =
      verify s (order.visible verifier m) := by
  simp only [goal, allowed, opens, Bool.true_and]

variable (outer : S × (hide width order).Seen verifier → H → Bool)
  (s : S) (issued : (hide width order).Seen verifier) (h : H)
  (outside : establishes outer (hasWitness (goal commit order verify)) (some (s,issued)) h)
include outside

/-- Only the two verification functions and the observed history matter.
    This implication says nothing about how the prover obtained a witness. -/
theorem recover (yes : outer (s,issued) h = true) :
    ∃ m r, matchesAt commit order 0 m r issued = true ∧
      verify s (order.visible verifier m) = true := by
  obtain ⟨⟨m,r⟩,ok⟩ := outside _ rfl yes
  obtain ⟨both,decision⟩ := Bool.and_eq_true_iff.mp ok
  exact ⟨m,r,(Bool.and_eq_true_iff.mp both).2,decision⟩

/-- The inner implication is required on every compatible history. -/
theorem compose {R : S → Prop}
    (inside : ∀ m r, matchesAt commit order 0 m r issued = true →
      establishes verify R (some s) (order.visible verifier m))
    (yes : outer (s,issued) h = true) : R s := by
  obtain ⟨m,r,linked,ok⟩ := recover commit order verify outer s issued h outside yes
  exact inside m r linked _ rfl ok

end Verity.Recursion
