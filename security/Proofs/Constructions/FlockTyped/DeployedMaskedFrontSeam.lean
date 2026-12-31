module

public import Proofs.Constructions.FlockTyped.DeployedForms

/-! The deployed masked front in three spans, each the deployed program's own lines: the replay through the zerocheck's
last number (`zcSpan`), the replay from the lincheck's label (`lincheckSpan`), and the ring switch on the two masked
claims (`switchSpan`). The replay is the first two in turn (`replay_split`), and what passes between them is the typed
evaluations held as forms (`FrontSeam`, `SeamIs`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock.Transcript
open _root_.Flock (F128 Switched Setup)
open _root_.Flock.Zk (Lin PadLayout Replayed)

/-- The values live in the deployed replay once the zerocheck's last number is absorbed: z, ρ, the outer point, the forms
    of a, b and the repeated c, and the rows so far. -/
structure FrontSeam where
  (z : F128) (rho r : Array F128) (a b fc : Lin) (cons : Array (String × Lin))

/-- What passes the seam is the typed evaluations `ev` held as forms, and the repeated c the form `c'`. -/
structure SeamIs (S : Constraints) (x : FrontSeam) (ev : Evaluations F128 (Affine F128 (padCount S)) S)
    (c' : Affine F128 (padCount S)) : Prop where
  z : x.z = ev.z
  ρ_size : x.rho.size = S.m - 6
  ρ : ∀ i : Fin (S.m - 6), x.rho[i.val]! = ev.ρ i
  outer_size : x.r.size = S.m - 6
  outer : ∀ i : Fin (S.m - 6), x.r[i.val]! = ev.outer i
  a : FormIs x.a ev.a
  b : FormIs x.b ev.b
  c : FormIs x.fc c'

/-- A deployed claim has a typed claim's skip weights and point, whatever its value. -/
structure ClaimAt {A : Type} (S : Constraints) (out : _root_.Flock.Claim) (c : Claim F128 A S) : Prop where
  skip_size : out.skip.size = 64
  skip : ∀ s : Fin 64, out.skip[s.val]! = c.skip s
  size : out.x.size = S.m - 6
  point : ∀ i : Fin (S.m - 6), out.x[i.val]! = c.point i

/-- The deployed replay through the zerocheck's last number. -/
def zcSpan (st : Setup) (lay : PadLayout) (p : _root_.Flock.Proof) (root : ByteArray) : TM FrontSeam := do
  let s := lay.len
  let m := st.m
  let zc := p.zerocheck
  label "flock-r1cs-v0"
  absorbBytes st.digest
  absorbBytes (p.cap.foldl (· ++ ·) ByteArray.empty)
  label "flock-zerocheck-v0"
  label _root_.Flock.Zk.LABEL_PADS
  absorbBytes root
  let _rSkip ← sampleVec 6
  let rOuter ← sampleVec (m - 13)
  let r := _root_.Flock.pinned ++ rOuter
  absorbSlice zc.round1ab
  absorbSlice zc.round1c
  let z ← _root_.Flock.Transcript.sample
  let r1c := (Array.range 64).map fun i => Lin.masked zc.round1c[i]! (lay.r1c i) s
  let r1ab := (Array.range 64).map fun i => Lin.masked zc.round1ab[i]! (lay.r1ab i) s
  let computedC := Lin.combo (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z) r1c s
  let fc := Lin.masked zc.finalC lay.fc s
  let mut cons : Array (String × Lin) := #[("zerocheck c_eval", computedC.add fc)]
  let comb := (Array.range 64).map fun i => r1ab[i]!.add r1c[i]!
  let mut running := (Lin.combo (_root_.Flock.combWeights z) comb s).add computedC
  let mut rho : Array F128 := #[]
  for j in [0:m - 6] do
    let (m1, minf) := zc.rounds[j]!
    let req := r[j]!
    let g1 := Lin.masked m1 (lay.ml j 0) s
    let ginf := Lin.masked minf (lay.ml j 1) s
    let g0 := (running.add (g1.scale req)).scale (1 + req).inv
    absorbF m1
    absorbF minf
    let rr ← _root_.Flock.Transcript.sample
    rho := rho.push rr
    running := ((g0.scale (1 + rr)).add (g1.scale rr)).add (ginf.scale (rr * (1 + rr)))
  let a := Lin.masked zc.finalA lay.fa s
  let b := Lin.masked zc.finalB lay.fb s
  let prod : Lin := ⟨zc.finalA * zc.finalB,
    (((Array.replicate s 0).set! lay.fb zc.finalA).set! lay.fa zc.finalB).set! lay.hab 1⟩
  cons := cons.push ("zerocheck final a·b", running.add prod)
  absorbF zc.finalA
  absorbF zc.finalB
  return ⟨z, rho, r, a, b, fc, cons⟩

/-- The deployed replay from the lincheck's label. -/
def lincheckSpan (st : Setup) (lay : PadLayout) (p : _root_.Flock.Proof) (x : FrontSeam) : TM Replayed := do
  let s := lay.len
  let m := st.m
  let kLog := st.kLog
  let mut cons := x.cons
  label "flock-lincheck-v0"
  let alpha ← _root_.Flock.Transcript.sample
  let beta ← _root_.Flock.Transcript.sample
  let mut running := ((x.a.scale alpha).add x.b).addConst beta
  let mut ts : Array F128 := #[]
  for j in [0:kLog - 6] do
    let (e1v, einfv) := p.lincheck.rounds[j]!
    absorbF e1v
    absorbF einfv
    let rr ← _root_.Flock.Transcript.sample
    let e1 := Lin.masked e1v (lay.lc j 0) s
    let einf := Lin.masked einfv (lay.lc j 1) s
    let e0 := running.add e1
    let c1 := (e0.add e1).add einf
    running := ((einf.scale (rr * rr)).add (c1.scale rr)).add e0
    ts := ts.push rr
  let combv ← match st.fold.folded alpha beta (_root_.Flock.skipWeights x.z) (x.rho.extract 0 (kLog - 6)) ts with
    | .ok v => pure v
    | .error err => throw err
  _root_.Flock.check (combv.size == 64) "lincheck: the circuit fold has the wrong width"
  absorbSlice p.lincheck.zPartial
  let zp := (Array.range 64).map fun i => Lin.masked p.lincheck.zPartial[i]! (lay.zp i) s
  cons := cons.push ("lincheck final", running.add (Lin.combo combv zp s))
  let rPrime ← _root_.Flock.Transcript.sample
  let w := Lin.combo (_root_.Flock.skipWeights rPrime) zp s
  let zcOut : _root_.Flock.ZcOut := { z := x.z, rho := x.rho, rRest := x.r, vA := 0, vB := 0, vC := 0 }
  let lcOut : _root_.Flock.LcOut := { w := 0, rPrime, rIn := ts.reverse }
  return { claims := _root_.Flock.abcClaims m kLog zcOut lcOut, abValue := w, cValue := x.fc, cons }

/-- **The deployed replay is its two spans in turn.** -/
theorem replay_split (st : Setup) (lay : PadLayout) (p : _root_.Flock.Proof) (root : ByteArray) :
    _root_.Flock.Zk.replay st lay p root = zcSpan st lay p root >>= lincheckSpan st lay p := by
  unfold _root_.Flock.Zk.replay zcSpan lincheckSpan
  simp only [bind_assoc, pure_bind]
  rfl

/-- The deployed ring switch on the two masked claims at their slices' values. -/
def switchSpan (m : ℕ) (ab c : _root_.Flock.Claim) (extras : Array _root_.Flock.Claim) (rs : Array (Array F128)) :
    TM (F128 × Array Switched) :=
  _root_.Flock.ringSwitch m (#[{ ab with value := _root_.Flock.Zk.claimCheck ab rs[0]! },
    { c with value := _root_.Flock.Zk.claimCheck c rs[1]! }] ++ extras) rs

end Constructions.FlockTyped.Deployed
