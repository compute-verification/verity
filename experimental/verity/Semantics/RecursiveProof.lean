import verity.Semantics.Recursion
import verity.Semantics.Parties

namespace Verity.Recursion
open Party Schedule

private theorem sender {p : Party} {d : List Party} {n : Nat}
    (h : eligible (.send p d n) = true) : prover = p := by
  cases p <;> first | rfl | contradiction

variable {width : Nat} {O : Inputs} {S W Blind : Type}

/-- Pure sends can be replayed with just the challenges seen so far.
    The public statement copies the actual messages, including commitments. -/
private def replay (w : Nat) : (s : Schedule) → eligible s = true → s.Sends Done prover →
    (hide w s).Seen prover → s.Messages × (hide w s).Seen verifier
  | empty, _, _, _ => ((),())
  | challenge _, _, _, m => (m,m)
  | send .., ok, f, m => (f (sender ok) (),m)
  | par a b, ok, f, m =>
    let l := replay w a (Bool.and_eq_true_iff.mp ok).1 f.1 m.1
    let r := replay w b (Bool.and_eq_true_iff.mp ok).2 f.2 m.2
    ((l.1,r.1),(l.2,r.2))
  | seq a b, ok, f, m =>
    let l := replay w a (Bool.and_eq_true_iff.mp ok).1 f.1 m.1
    let r := replay w b (Bool.and_eq_true_iff.mp ok).2 (f.2 (a.visible prover l.1)) m.2
    ((l.1,r.1),(l.2,r.2))

variable (commit : Nat → {n : Nat} → Bits n → Blind → Message width)

private def wrap : (s : Schedule) → eligible s = true → Nat → s.Sends Done prover →
    Blinds Blind s → (hide width s).Sends O prover
  | empty, _, _, _, _ | challenge _, _, _, _, _ => ()
  | send .., ok, i, f, r => fun _ _ => commit i (f (sender ok) ()).get r
  | par a b, ok, i, f, r =>
    (wrap a (Bool.and_eq_true_iff.mp ok).1 i f.1 r.1,
     wrap b (Bool.and_eq_true_iff.mp ok).2 (i + slots a) f.2 r.2)
  | seq a b, ok, i, f, r =>
    (wrap a (Bool.and_eq_true_iff.mp ok).1 i f.1 r.1, fun m =>
      let l := replay width a (Bool.and_eq_true_iff.mp ok).1 f.1 m
      wrap b (Bool.and_eq_true_iff.mp ok).2 (i + slots a) (f.2 (a.visible prover l.1)) r.2)

variable (inner : Protocol Done (Parties S W) Done) (allowed : eligible inner.order = true)

/-- An inner prover has only private input and received messages. Live
    observations belong in the surrounding protocol. Follow this exchange
    with the outer proof of goal. -/
def commitRounds : Protocol O (Parties S (W × Blinds Blind inner.order))
    (Parties (S × (hide width inner.order).Seen verifier) (inner.order.Messages × Blinds Blind inner.order)) :=
  ⟨hide width inner.order,
    fun
      | prover, (x,w,r) => wrap commit inner.order allowed 0 (inner.sends prover (x,w)) r
      | verifier, _ | attester _, _ => padding _
    ,fun
      | prover, (x,w,r), m =>
        let t := replay width inner.order allowed (inner.sends prover (x,w)) m
        ((x,t.2),t.1,r)
      | verifier, x, m => (x,m)
      | attester _, _, _ => ()
    ,fun _ _ => true⟩

/-- An inner proof with no live observations needs just the issued coins. -/
def coins (w : Nat) : (s : Schedule) → (hide w s).Tape O → s.Tape Done
  | empty, _ | send .., _ => ()
  | challenge _, c => c
  | seq a b, t | par a b, t => (coins w a t.1,coins w b t.2)

private theorem realizes (s : Schedule) (ok : eligible s = true) (i : Nat)
    (f : ∀ p, s.Sends Done p) (r : Blinds Blind s)
    (g : ∀ p, (hide width s).Sends O p) (t : (hide width s).Tape O)
    (sends : g prover = wrap commit s ok i (f prover) r) :
    let m := (hide width s).play g t
    let decoded := replay width s ok (f prover) ((hide width s).visible prover m)
    decoded.1 = s.play f (coins width s t) ∧
      decoded.2 = (hide width s).visible verifier m ∧ m = publish commit s i decoded.1 r := by
  induction s generalizing i with
  | empty | challenge => exact ⟨rfl,rfl,rfl⟩
  | send p d n =>
    have h := sender ok
    subst p
    exact ⟨rfl,rfl,congrArg (fun u => u rfl t) sends⟩
  | par a b ha hb =>
    obtain ⟨u,v⟩ := Bool.and_eq_true_iff.mp ok
    have l := ha u i (fun p => (f p).1) r.1 (fun p => (g p).1) t.1 (congrArg Prod.fst sends)
    have z := hb v (i + slots a) (fun p => (f p).2) r.2 (fun p => (g p).2) t.2
      (congrArg Prod.snd sends)
    exact ⟨Prod.ext l.1 z.1,Prod.ext l.2.1 z.2.1,Prod.ext l.2.2 z.2.2⟩
  | seq a b ha hb =>
    obtain ⟨u,v⟩ := Bool.and_eq_true_iff.mp ok
    have l := ha u i (fun p => (f p).1) r.1 (fun p => (g p).1) t.1 (congrArg Prod.fst sends)
    let m := (hide width a).play (fun p => (g p).1) t.1
    let raw := (replay width a u (f prover).1 ((hide width a).visible prover m)).1
    have z := hb v (i + slots a) (fun p => (f p).2 (a.visible p raw)) r.2
      (fun p => (g p).2 ((hide width a).visible p m)) t.2
      (congrArg (fun j => j.2 ((hide width a).visible prover m)) sends)
    refine ⟨Prod.ext l.1 (z.1.trans ?_),Prod.ext l.2.1 z.2.1,Prod.ext l.2.2 z.2.2⟩
    exact congrArg (fun x => b.play (fun p => (f p).2 (a.visible p x)) (coins width b t.2)) l.1

theorem commitRounds_correct (s : S) (w : W) (r : Blinds Blind inner.order)
    (t : (hide width inner.order).Tape O) :
    let p := commitRounds (O := O) commit inner allowed
    let m := p.play (Parties.inputs s (w,r)) t
    let out := p.result prover (s,w,r) (p.order.visible prover m)
    let publicResult := p.result verifier s (p.order.visible verifier m)
    let raw := inner.play (Parties.inputs s w) (coins width inner.order t)
    out = (publicResult,raw,r) ∧ m = publish commit inner.order 0 raw r ∧
      goal commit inner.order inner.verify (s,publicResult.2) out.2 =
        inner.verify s (inner.order.visible verifier raw) := by
  intro p m out publicResult raw
  obtain ⟨priv,pub,issued⟩ := realizes commit inner.order allowed 0
    (fun i => inner.sends i (Parties.inputs s w i)) r
    (fun i => p.sends i (Parties.inputs s (w,r) i)) t rfl
  have seen : out = (publicResult,raw,r) := Prod.ext (Prod.ext rfl pub) (Prod.ext priv rfl)
  have hp : m = publish commit inner.order 0 raw r := issued.trans
    (congrArg (fun t => publish commit inner.order 0 t r) priv)
  refine ⟨seen,hp,?_⟩
  rw [seen]
  change goal commit inner.order inner.verify (s,(hide width inner.order).visible verifier m) (raw,r) = _
  rw [hp]
  exact faithful commit inner.order inner.verify s allowed raw r

end Verity.Recursion
