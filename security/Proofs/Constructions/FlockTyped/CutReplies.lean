module

public import Proofs.Constructions.FlockTyped.GuardedReplies
public import Proofs.Constructions.FlockTyped.PrefinalPrivacy
public import Proofs.Constructions.FlockTyped.ZkAssemble

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

/-- Only the commitment fields are changed. The openings are never
sent during this part of the exchange. -/
def MaskedResponse.withCommitments {F D : Type} {S : Constraints} (x : MaskedResponse D F S) (pads τ : D) :=
  { x with pads, inner := { x.inner with sealed := τ } }

def MaskedSessionResponse.withCommitments {F D : Type} {S : Constraints} (x : MaskedSessionResponse D F S)
    (roots : (List D × (Fin 2 → D)) × (Fin 2 → D)) :=
  { x with
    root := roots.1.1, first := x.first.withCommitments (roots.1.2 0) (roots.2 0),
    second := x.second.withCommitments (roots.1.2 1) (roots.2 1) }

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (ω : ℕ → F) (padding : F) {D : Type} [Inhabited D] (node : D → D → D)
  (leaf : List Word → List Bool → D) (tauLeaf : Word → List Bool → D) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)
  (M : Hm96Leaf leaf saltBits) (bits : ℕ)

local notation "T" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
local notation "sent" => released lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M bits
local notation "reply" => assembleRep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
local notation "passed" => pastCheck pinned packing S sl c bits

local notation "Pre" => PreAt (F := F) (Digest := D) S

private def rebuilt (r : Fin 2) (pads τ : D) (v : Pre) (ys : List F) : MaskedResponse D F S :=
  ⟨pads, messagesAt lagrange skip pinned packing S sl c r v,
    ⟨repeatedAt S r v, (v.2.2.2.2.1 r).1, (v.2.2.2.2.1 r).2, τ, ys⟩⟩

omit [CharP F 2] [Extension F] [Inhabited D] in
private theorem guarded_rebuilt (r : Fin 2) (pads τ : D) (u v : Pre) (ys ys' : List F)
    (mask : u.2.1 = v.2.1) (bar : u.2.2.2.1 = v.2.2.2.1)
    (inner : u.2.2.2.2.1 = v.2.2.2.2.1)
    (slice : ∀ i, passed (maskedClaim S i).1 (rankMove S bits) → u.1 i = v.1 i)
    (upper : passed r (pairMove S bits) → u.2.2.2.2.2 r = v.2.2.2.2.2 r)
    (last : passed r (betaMove S bits) → ys = ys') :
    GuardedReplies S bits (passed r)
      (rebuilt lagrange skip pinned packing S sl c r pads τ u ys)
      (rebuilt lagrange skip pinned packing S sl c r pads τ v ys') := by
  constructor
  · rfl
  case zero | lin => simp only [rebuilt, messagesAt, MaskedMessages.over, mask]
  · intro ok
    simp only [rebuilt, messagesAt, MaskedMessages.over, RingSwitchResponse.mk.injEq]
    funext k j
    split
    · rename_i h
      let i : Fin 4 := ⟨2 * r.val + k.val, by omega⟩
      have ri : (maskedClaim S i).1 = r := Fin.ext (by simp only [maskedClaim, i]; omega)
      exact congrFun (slice i (ri.symm ▸ ok)) j
    · rfl
  case value | first | lane | e₀ | e₁ => simp only [rebuilt, messagesAt, MaskedMessages.over, HiddenResponse.over, mask]
  · intro ok
    simp only [rebuilt, messagesAt, MaskedMessages.over, HiddenResponse.over, mask, bar, upper ok]
  · simp only [rebuilt, repeatedAt, mask]
  case ρ | σ => simp only [rebuilt, inner]
  · rfl
  · exact last

theorem guarded_of_cut (r : Fin 2) (pads τ : D) {w w' : Table S} {a b : (T).Rand}
    (eq : (T).cut (sent) ((T).preView w a) = (T).cut (sent) ((T).preView w' b)) :
    GuardedReplies S bits (passed r)
      ((reply ((T).view w a) r).2.withCommitments pads τ)
      ((reply ((T).view w' b) r).2.withCommitments pads τ) := by
  let u := (T).view w a
  let v := (T).view w' b
  have mask : u.masked = v.masked := congrArg (fun x => x.masked) eq
  have bar : u.ybar = v.ybar := congrArg (fun x => x.ybar) eq
  have inner : u.inner = v.inner := congrArg (fun x => x.inner) eq
  have tail : u.Y2 = v.Y2 := congrArg (fun x => x.Y2) eq
  have slice (i : Fin 4) (h : (sent).cl i) : u.sHat i = v.sHat i := by
    have he := congrArg (fun x => x.sHat i) eq
    simp only [FlockSoundness.ZK.Table.cut, ite_eq_left h, Option.some.injEq] at he
    exact he
  have upper (h : passed r (pairMove S bits)) : u.lig r = v.lig r := by
    have he := congrArg (fun x => x.lig r) eq
    have ok : (sent).y1 r := h
    simp only [FlockSoundness.ZK.Table.cut, ite_eq_left ok, Option.some.injEq] at he
    exact he
  have final (h : passed r (betaMove S bits)) : u.Y1 r = v.Y1 r := by
    have he := congrArg (fun x => x.Y1 r) eq
    have ok : (sent).fin r := h
    simp only [FlockSoundness.ZK.Table.cut, ite_eq_left ok, Option.some.injEq] at he
    exact he
  exact guarded_rebuilt lagrange skip pinned packing S sl c bits r pads τ u.pre v.pre
    (List.ofFn (fun i => u.Y1 r (toPadIdx S i)) ++ List.ofFn (u.Y2 r))
    (List.ofFn (fun i => v.Y1 r (toPadIdx S i)) ++ List.ofFn (v.Y2 r))
    mask bar inner slice upper (fun ok => by rw [final ok, tail])

end Constructions.FlockTyped
