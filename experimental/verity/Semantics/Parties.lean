import verity.Semantics.Protocol
namespace Verity
open Party Protocol

/-- Endpoints of a two-party exchange. W stays with the prover. -/
def Parties (D W : Type) : Inputs
  | prover => D × W
  | verifier => D
  | attester _ => Unit

namespace Parties
variable {O : Inputs} {D W S V : Type}

def inputs (s : S) (w : W) : ∀ p, Parties S W p
  | prover => (s,w)
  | verifier => s
  | attester _ => ()

def shared (f : D → S) : Local (Parties D W) (Parties S W)
  | prover, (d,w) => (f d,w)
  | verifier, d => f d
  | attester _, _ => ()

def mapShared {T : Type} (a : Protocol O (Parties D W) (Parties S V)) (f : S → T) :
    Protocol O (Parties D W) (Parties T V) :=
  a.map (shared f)

/-- Adapt only the private input. The verifier and shared statement are unchanged. -/
def privateInput (f : S → W → V) : Local (Parties S W) (Parties S V)
  | prover, (s,w) => (s,f s w)
  | verifier, s => s
  | attester _, _ => ()

private def prepend (n : Nat) {s : Schedule} (m : Protocol O (Parties D W) (s.extend (Parties D W)))
    (p : s.Seen prover → Bits n) (v : s.Seen verifier → Bits n) :
    Protocol O (Parties D W) (Parties (Bits n × D) W) :=
  m.map fun
    | prover, (b,d,w) => ((p b,d),w)
    | verifier, (b,d) => (v b,d)
    | attester _, _ => ()

def random (n : Nat) : Protocol O (Parties D W) (Parties (Bits n × D) W) :=
  prepend n (challenge n) id id

def publish (n : Nat) (f : D → W → Message n) :
    Protocol O (Parties D W) (Parties (Bits n × D) W) :=
  prepend n (sendTo prover [verifier] n fun (d,w) _ => f d w) id id

/-- Both endpoints require the same statement. -/
def provided : ∀ p, Parties (Option S) W p → Option (Parties S W p)
  | prover, (s,w) => s.map (·,w)
  | verifier, s => s
  | attester _, _ => some ()

/-- Only the prover projects private data for a child proof. -/
def prove (project : S → W → V) (child : Protocol O (Parties S V) Done) :
    Protocol O (Parties (Option S) W) Done :=
  (child.mapInput (privateInput project)).requireInput provided

theorem valid (project : S → W → V) (child : Protocol O (Parties S V) Done)
    (s : Option S) (h : child.order.Seen verifier) :
    (prove project child).verify s h = true ↔ ∃ t, s = some t ∧ child.verify t h = true := by
  change s.any (fun t => child.verify t h) = true ↔ _
  cases s <;> simp <;> rfl

/-- A missing request forces zero. On success the parent may use the
    claim at the exact request it made, without decoding a child witness. -/
theorem proved (project : S → W → V) (child : Protocol O (Parties S V) Done)
    {s : Option S} {h : child.order.Seen verifier} {Q : S → Prop}
    (sound : establishes child.verify Q s h)
    (ok : (prove project child).verify s h = true) :
    ∃ t, s = some t ∧ Q t := by
  obtain ⟨t,eq,yes⟩ := (valid project child s h).mp ok
  exact ⟨t,eq,sound t eq yes⟩
end Parties

/-- With common initial data and delivery of the same messages, both local
    computations return exactly the same public value. This is independent
    of how the messages were produced and of the prover's private input. -/
def Parties.agree {O : Inputs} {A B W V : Type} (p : Protocol O (Parties A W) (Parties B V)) :=
  ∀ (a : A) (w : W) (m : p.order.Messages),
    (p.result prover (a,w) (p.order.visible prover m)).1 =
      p.result verifier a (p.order.visible verifier m)

variable {O : Inputs} {A B C W V T : Type}

theorem Parties.agree.seq {p : Protocol O (Parties A W) (Parties B V)}
    {q : Protocol O (Parties B V) (Parties C T)} (first : agree p) (second : agree q) :
    agree (p.andThen q) := by
  rintro a w ⟨m,n⟩
  let localResult := p.result prover (a,w) (p.order.visible prover m)
  exact (second localResult.1 localResult.2 n).trans
    (congrArg (fun b => q.result verifier b (q.order.visible verifier n)) (first a w m))

theorem Parties.agree.sequence (rounds : List (Protocol O (Parties A W) (Parties A W)))
    (ok : ∀ p ∈ rounds, agree p) : agree (Protocol.sequence rounds) := by
  cases rounds with
  | nil => exact fun _ _ _ => rfl
  | cons p ps =>
    rw [List.forall_mem_cons] at ok
    induction ps generalizing p with
    | nil => exact ok.1
    | cons q qs ih =>
      rw [List.forall_mem_cons] at ok
      exact ih (p.andThen q) ⟨ok.1.seq ok.2.1,ok.2.2⟩

end Verity
