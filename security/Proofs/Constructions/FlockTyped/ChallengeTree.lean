module

public import Proofs.Constructions.FlockTyped.CommittedChallenges
public import Proofs.Flock.Claims.ZK.CoinLayer

/-! Use the existing challenge tree independently of the older table implementation. -/
@[expose] public section
set_option autoImplicit false
namespace Claims.ZKMal.CoinLayer

variable {W R U : Type} [Fintype R] [Nonempty R] [Fintype U] [Nonempty U]
  (nr : Msg → ℕ → ℕ)
  (send : Msg → W → Nonce → R → List FlockDeploy.Coin → OC Msg)
  (dummy : Msg → Nonce → R → List FlockDeploy.Coin → OC Msg)
  (sim : (x : Msg) → Nonce → (Fin (refK x) → FlockDeploy.Coin) → U → OC (List Msg))

/-- Each message sees only prior verified challenges. The simulator gets
the complete vector recovered by the committed-challenge simulator. -/
noncomputable def wrap : Proto W where
  Coin := FlockDeploy.Coin
  Nonce := CoinLayer.Nonce
  Rand := R
  SimRand _ := U
  K := refK
  hello := helloD
  abort := []
  dec := rd
  chk x ν ρ j m :=
    let p := place nr x j
    treeChk (treeD ρ) (nb ν) (rootD ρ) p.pos p.idx p.n p.depth (parseD p ρ m)
  msg := send
  dmsg := dummy
  sim := sim

theorem wrap_binding (H : Msg → Msg) : (wrap nr send dummy sim).Binding H := by
  apply Proto.binding_of_open _ H (fun _ => treeD) nb (fun _ => rootD)
    (fun x ρ j => parseD (place nr x j) ρ) (fun x _ j => (place nr x j).pos)
    (fun x _ j => (place nr x j).idx) (fun x _ j => (place nr x j).n)
    (fun x _ j => (place nr x j).depth) (fun _ _ _ _ _ => rfl)
  intro x ρ j m m' op h h'
  rw [(parseD_some h).trans (parseD_some h').symm]

theorem wrap_refuses (x : Msg) (ν : Nonce) (ρ : Msg) (j : ℕ) (m : Msg) (H : Msg → Msg)
    (bad : parseD (place nr x j) ρ m = none) :
    (((wrap nr send dummy sim).chk x ν ρ j m).eval H).1 = false := by
  simp only [wrap, bad, treeChk, OC.eval]

end Claims.ZKMal.CoinLayer
