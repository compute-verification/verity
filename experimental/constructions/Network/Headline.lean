module

public import constructions.Network.Sound
public import security.Proofs.Protocols.Network

/-! The headline: the ingress root an accepted report signs is the commitment of the bits that entered
    the devices behind the attested link, and rows opened to it are those bits; or a break, computed from
    the run. ONE execution. `payloads`, for two, is the shape of the `payload` premise of Core's
    `Verity.Pebbling.coverage`. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Network
open Verity Common

variable {S : Scheme} {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {pl : Placement C L}

/-- **Trust in the attester's device**: the rows it signs are the rows it saw. -/
def Attester.Honest (D : Attester S) : Prop :=
  ∀ key st wiring rows, .rows st wiring rows ∈ D.issued key → rows = D.seen st

/-- **Hardware, what the device observes**: at an ingress stamp, row j of the T it saw is the bits
    the link a → b delivered at the tick the clock gives that row, in order. -/
def Attester.Observes (D : Attester S) (q : Pebbling pl) (τ : C.Trace) (a b : L) (tick : Stamp S.Word → Nat → Nat)
    (T : Nat) : Prop :=
  ∀ st, st.end = .ingress → ∀ j, j < T → (D.seen st)[j]? = some ((q.link a b (tick st j)).map fun d => τ d.gate)

/-- The ingress rows a report signs for its window i. -/
def ingressRows (r : List (ExecutionPhase S)) (i : Nat) : Option (Rows S) := r[i]?.bind (·.rows.head?)

variable {devices : L → Prop} {space : L → Nat} {rate : L → L → Nat} {a b : L}

/-- **The ingress of one window.** On an accepted period, with the attester's device trusted, its rows
    the link's bits, and the link the only route into the devices that fits the rates: the registration
    names the root the report signs under the window's domain, and it is the commitment of the rows the
    device saw, whose row j is the bits that entered the devices at its tick; or `Attester.findBreak`
    returns the break the report's ingress rows give. ONE execution, error 0. -/
theorem ingress (D : Attester S) {p : Params S} {d : Declaration S} {r : List (ExecutionPhase S)} {x : Answers S}
    (ok : accepts p d r x = true) (honest : D.Honest) {q : Pebbling pl} {τ : C.Trace}
    {tick : Stamp S.Word → Nat → Nat} {T : Nat} (observes : D.Observes q τ a b tick T)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b) {i : Nat} (lt : i < p.windows) :
    ∃ e reg ρ, entryAt p (p.first + i) = some e ∧ d.windows[i]? = some reg ∧ ingressRows r i = some ρ ∧
      ((D.findBreak p e (p.first + i) .ingress ρ).isSome = true ∨
        S.names reg ρ.root (S.domain (e.stamp .ingress (p.first + i)) p.schedule) = true ∧
        S.commit (D.seen (e.stamp .ingress (p.first + i))) = ρ.root ∧
        ∀ j, j < T → (D.seen (e.stamp .ingress (p.first + i)))[j]? =
          some ((q.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ)) := by
  have size := ok
  simp only [accepts, Bool.and_eq_true, beq_iff_eq] at size
  have at_ := List.getElem?_eq_getElem (l := d.windows) (i := i) (by rw [size.1.1]; exact lt)
  obtain ⟨e, y, ρ, _, he, hy, rows, signed, -⟩ := accepts_holds D ok at_
  refine ⟨e, _, ρ, he, at_, by simp [ingressRows, hy, rows], signed.imp_right ?_⟩
  rintro ⟨rs, issued, commits, named⟩
  obtain rfl := honest _ _ _ _ issued
  refine ⟨named, commits, fun j lt => ?_⟩
  rw [observes _ rfl j lt, q.ingress devices τ fits cut rfl]

/-- **Headline: one accepted period fixes the ingress payload.** For any prover, under `ingress`'s
    hypotheses, in each window: any rows that open the ingress root the report signs are, row by row,
    the bits that entered the devices, or `HashCollision.between` returns them beside the rows the device saw; or
    `Attester.findBreak` returns the break the report's ingress rows give. ONE execution, error 0. -/
theorem headline (D : Attester S) {p : Params S} {d : Declaration S} {r : List (ExecutionPhase S)} {x : Answers S}
    (ok : accepts p d r x = true) (honest : D.Honest) {q : Pebbling pl} {τ : C.Trace}
    {tick : Stamp S.Word → Nat → Nat} {T : Nat} (observes : D.Observes q τ a b tick T)
    (fits : q.Fits space rate) (cut : Mediated devices rate a b) {i : Nat} (lt : i < p.windows) :
    ∃ e ρ, entryAt p (p.first + i) = some e ∧ ingressRows r i = some ρ ∧
      ((D.findBreak p e (p.first + i) .ingress ρ).isSome = true ∨ ∀ rows, S.commit rows = ρ.root →
        (HashCollision.between S.commit rows (D.seen (e.stamp .ingress (p.first + i)))).isSome = true ∨
        ∀ j, j < T → rows[j]? = some ((q.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ)) := by
  obtain ⟨e, _, ρ, he, -, hρ, res⟩ := ingress D ok honest observes fits cut lt
  refine ⟨e, ρ, he, hρ, res.imp_right fun ⟨_, commits, bits⟩ rows opens => ?_⟩
  by_cases same : rows = D.seen (e.stamp .ingress (p.first + i))
  · exact .inr (same ▸ bits)
  · exact .inl (HashCollision.between_isSome same (opens.trans commits.symm))

/-- **Two accepted periods with one ingress root in a window** received the same bits there at every tick;
    or a finder returns a break: `Attester.findBreak` on either report, or `HashCollision.between` on the rows the two
    devices saw. A PAIR of
    executions, error 0. -/
theorem payloads (D D' : Attester S) {p : Params S} {d d' : Declaration S} {r r' : List (ExecutionPhase S)} {x x' : Answers S}
    (ok : accepts p d r x = true) (ok' : accepts p d' r' x' = true) (honest : D.Honest) (honest' : D'.Honest)
    {q q' : Pebbling pl} {τ τ' : C.Trace} {tick : Stamp S.Word → Nat → Nat} {T : Nat}
    (observes : D.Observes q τ a b tick T) (observes' : D'.Observes q' τ' a b tick T)
    (fits : q.Fits space rate) (fits' : q'.Fits space rate) (cut : Mediated devices rate a b) {i : Nat}
    (lt : i < p.windows) (same : (ingressRows r i).map (·.root) = (ingressRows r' i).map (·.root)) :
    ∃ e ρ ρ', entryAt p (p.first + i) = some e ∧ ingressRows r i = some ρ ∧ ingressRows r' i = some ρ' ∧
      ((D.findBreak p e (p.first + i) .ingress ρ).isSome = true ∨ (D'.findBreak p e (p.first + i) .ingress ρ').isSome = true ∨
        (HashCollision.between S.commit (D.seen (e.stamp .ingress (p.first + i))) (D'.seen (e.stamp .ingress (p.first + i)))).isSome = true ∨
        ∀ j, j < T → (q.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ =
          (q'.incoming devices (tick (e.stamp .ingress (p.first + i)) j)).map τ') := by
  obtain ⟨e, _, ρ, he, -, hρ, res⟩ := ingress D ok honest observes fits cut lt
  obtain ⟨e', ρ', he', hρ', res'⟩ := headline D' ok' honest' observes' fits' cut lt
  obtain rfl : e = e' := Option.some.inj (he.symm.trans he')
  have root : ρ.root = ρ'.root := by simpa [hρ, hρ'] using same
  refine ⟨e, ρ, ρ', he, hρ, hρ', ?_⟩
  rcases res with br | ⟨-, commits, bits⟩
  · exact .inl br
  rcases res' with br | opened
  · exact .inr (.inl br)
  rcases opened _ (commits.trans root) with c | bits'
  · exact .inr (.inr (.inl c))
  · exact .inr (.inr (.inr fun j lt => Option.some.inj ((bits j lt).symm.trans (bits' j lt))))

end Constructions.Network
