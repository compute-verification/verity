module

public import Proofs.Constructions.PoUB.ReceiptProver
public import Proofs.Constructions.PoUB.Decode
public import Proofs.Constructions.Printed

/-!
# PoUB (P2): the attester's log is decoded

`decoded_op`: the line printed of a request the attester logs is what `P2Protocol.lineOf` returns on the value it was printed
from, whose objects hold their keys in order. So the graph's attester's log is decoded, whatever the prover sends
(`decoded_logOf`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB.InGraph

open Rounds
open _root_.Poub _root_.Poub.P2Protocol
open Lean (Json)
open Flock (V J.asStr)
open Spot (sortedKeys)

open private hexOf? from Poub.P2Protocol

theorem hexOf?_hexJ (b : ByteArray) (ctx : String) : hexOf? (hexJ b) ctx = .ok b := by
  unfold hexOf? hexJ
  simp only [J.asStr, Json.getStr?, bind, Except.bind, Flock.Hex.unhex_hexOf, pure, Except.pure]

/-- The value of an event's request. -/
def eventJ : Session.Event → Json
  | .start now => Json.mkObj [("kind", .str "start"), ("now", natJ now)]
  | .boundary now => Json.mkObj [("kind", .str "boundary"), ("now", natJ now)]
  | .close t now => Json.mkObj [("kind", .str "close"), ("now", natJ now), ("t", natJ t)]
  | _ => .null

/-- The value a line of the request `op` is printed from: `line (jsonOf op) op` is each line `logOf` builds. -/
def jsonOf : Op → Json
  | .event e c => Json.mkObj [("coin", (c.map hexJ).getD .null), ("event", eventJ e), ("op", .str "p2_event")]
  | .root t i now l => Json.mkObj [("i", natJ i), ("line", hexJ l), ("now", natJ now), ("op", .str "p2_root"),
      ("t", natJ t)]
  | .openings t l => Json.mkObj [("line", hexJ l), ("op", .str "p2_openings"), ("t", natJ t)]
  | .fail => Json.mkObj [("op", .str "p2_fail")]

/-- The requests the attester logs. -/
def Logged : Op → Prop
  | .event (.start _) _ | .event (.boundary _) _ | .event (.close _ _) _ | .root .. | .openings .. => True
  | _ => False

/-- A line the deployed parser returns on a sorted value. -/
def IsDecoded (l : Line) : Prop := ∃ j, sortedKeys j = true ∧ lineOf j = .ok l

/-- A line whose value is printed and parses to its request is decoded. -/
theorem decoded_line {j : Json} {op : Op} (hp : Printed j) (ho : opOf j = .ok op) : IsDecoded (line j op) := by
  obtain ⟨s, hs⟩ : ∃ s, Flock.canon j = .ok s := by
    cases h : Flock.canon j with
    | error => have := hp.2; rw [h] at this; cases this
    | ok s => exact ⟨s, rfl⟩
  refine ⟨j, hp.1, ?_⟩
  unfold lineOf line
  rw [hs, ho]
  rfl

theorem decoded_event {e : Session.Event} (hp : Printed (eventJ e)) (he : Difftest.eventOf (eventJ e) = .ok e)
    (c : Option ByteArray) : IsDecoded (line (jsonOf (.event e c)) (.event e c)) := by
  refine decoded_line ?_ ?_
  · unfold jsonOf
    printed [by cases c; exacts [printed_null, printed_str _], hp, printed_str _]
  · have h : opOf (jsonOf (.event e c)) = (do
        let e ← Difftest.eventOf (eventJ e)
        let c ← match (c.map hexJ).getD .null with
          | .null => pure none
          | c => some <$> hexOf? c "log.coin"
        pure (.event e c)) := rfl
    rw [h, he]
    cases c with
    | none => rfl
    | some c =>
      show (some <$> hexOf? (hexJ c) _ >>= _ : V Op) = _
      rw [hexOf?_hexJ]; rfl

/-- **The line of a request the attester logs is decoded.** -/
theorem decoded_op : ∀ op, Logged op → IsDecoded (line (jsonOf op) op)
  | .event (.start _) c, _ => decoded_event (by unfold eventJ; printed [printed_str _, printed_int _]) rfl c
  | .event (.boundary _) c, _ => decoded_event (by unfold eventJ; printed [printed_str _, printed_int _]) rfl c
  | .event (.close _ _) c, _ =>
    decoded_event (by unfold eventJ; printed [printed_str _, printed_int _, printed_int _]) rfl c
  | .root t i now l, _ => decoded_line
      (by unfold jsonOf; printed [printed_int _, printed_str _, printed_int _, printed_str _, printed_int _]) (by
      have h : opOf (jsonOf (.root t i now l)) = (do pure (.root t i now (← hexOf? (hexJ l) "log.line"))) := rfl
      rw [h, hexOf?_hexJ]; rfl)
  | .openings t l, _ => decoded_line
      (by unfold jsonOf; printed [printed_str _, printed_str _, printed_int _]) (by
      have h : opOf (jsonOf (.openings t l)) = (do pure (.openings t (← hexOf? (hexJ l) "log.line"))) := rfl
      rw [h, hexOf?_hexJ]; rfl)

/-- **The attester's log is decoded**, whatever the prover sends: every line is what `P2Protocol.lineOf` returns on a value
whose objects hold their keys in order. -/
theorem decoded_logOf (ch : List ByteArray) (roots : List (List ByteArray)) (coins opens : List ByteArray)
    (z : Measurement) : Decoded (logOf ch roots coins opens z) := by
  intro l hl
  simp only [logOf, prefixLines, windowLines, auditLines, List.mem_toArray, List.mem_append, List.mem_cons,
    List.mem_flatMap, List.mem_map, List.not_mem_nil, or_false] at hl
  rcases hl with (rfl | ⟨t, -, ⟨⟨l', i⟩, -, rfl⟩ | rfl⟩) | ⟨t, -, rfl | rfl⟩
  · exact decoded_op (.event (.start _) _) trivial
  · exact decoded_op (.root _ _ _ _) trivial
  · exact decoded_op (.event (.boundary _) _) trivial
  · exact decoded_op (.event (.close _ _) _) trivial
  · exact decoded_op (.openings _ _) trivial

/-- Every prover's evidence is decoded at every outcome: `sampling`'s premise `Decoded`, discharged. -/
theorem decoded_evidence {κ : ℕ} {X : Type} (σ : ReceiptProver) (B : Boundary) (p : P2Protocol.Params)
    (c : P2Protocol.Commitment) (z : Measurement) (seedOf : X → Message) (coinMsg : (Fin 6 → Pous.Bits κ) → Message) :
    ∀ ω, Decoded (σ.evidence B p c z seedOf coinMsg ω).log := fun _ => decoded_logOf _ _ _ _ _

end Verity.Constructions.PoUB.InGraph
