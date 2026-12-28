import Proofs.Flock.SessionLoop.Concrete.LiveNets
import Proofs.Flock.Argument.Witness.Small

/-!
# The public-output concrete statement's trace satisfies `Traced`

The concrete statement's one table `stC` (`Concrete/Live.lean`: the unit `copy16`, the verifier's two fixed nets, one
input row committed by `hm96` and one public output word) is a statement `Stmt.setupH` accepts, at the tags
`Concrete.tz`, whose `hiddenOutputs` is `false`. Its trace `wC` satisfies `Traced stC wC` (`traced_stC`), the relation
the headlines' completeness and zero knowledge read, through `Integrate.model_eq_stmtOf`. With `traced_tags`, the same
table under any tags has the same witness. Neither makes `stC` a statement any setup returns at `PlainTags`: under
hidden outputs `HmOut` adds an output row hashed in the circuit like the input row, and its `b ‖ c` replaces the
public output among the regions, so the table differs in its ranges, Δ and regions.
-/

set_option autoImplicit false

namespace FlockDeploy

open Flock FlockSoundness RecDeploy.VStarNets FlockVBridge.Names
open Properties.Flock.Nets (sparseOf FixedNetsBuild)

/-- `Stmt.setupH` accepts the concrete circuit and public files at `stC`. -/
theorem setupH_stC (hn : FixedNetsBuild) :
    Stmt.setupH Concrete.tz (Concrete.bytesOf (HmNets.shaLaid ()) (HmNets.hmLaid ()))
      (Concrete.pubOf (hexOf concreteHash)) Concrete.coins0 [] none none none = .ok stC := by
  have hp := fixedNets_parse hn
  exact Concrete.setup_stW (HmNets.shaLaid ()) (HmNets.hmLaid ()) concreteHash
    (sparseOf (HmNets.shaLaid ()).ra) (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra)
    (sparseOf (HmNets.hmLaid ()).rb) Concrete.s1C Concrete.s3C (Concrete.s4Of concreteHash) Concrete.s6C
    Concrete.helloC rfl (sha_lines hn) (hm_lines hn) hp.1.2 hp.2.2 Concrete.hc1_of Concrete.hc2_of
    (fun c h1 h2 => Concrete.check_of hp.1.1 hp.2.1 c h1 h2) Concrete.hu1_of (Concrete.hu2_of _ _ _ _ _ _ _ _)
    (Concrete.hd_of _) Concrete.hid_of Concrete.hhello_of

theorem stC_wf (hn : FixedNetsBuild) : FlockSoundness.Refine.StmtWF stC := by
  have L := setupH_layout (show Concrete.tz.typed = false from rfl) (setupH_stC hn)
  refine ⟨L.kLog6, by rw [L.m]; omega, L.pin_lt, fun r hr => ?_⟩
  have hc : stC.c = Concrete.cW (HmNets.shaLaid ()) (HmNets.hmLaid ()) concreteHash (sparseOf (HmNets.shaLaid ()).ra)
      (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb)
      Concrete.s1C := Concrete.Trace.c_stW _ _ _ _ _ _ _ _ _ _ _ _
  have hk := Concrete.Trace.kLog_cW (HmNets.shaLaid ()) (HmNets.hmLaid ()) concreteHash (sparseOf (HmNets.shaLaid ()).ra)
      (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra) (sparseOf (HmNets.hmLaid ()).rb) Concrete.s1C
  have hm := List.mem_map_of_mem (f := fun r : Range => (r.kind, r.slotLog, r.pos0, r.count)) hr
  rw [hc, Concrete.Trace.ranges_cW] at hm
  rw [hc, hk]
  simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
  rcases hm with ⟨-, h, -⟩ | ⟨-, h, -⟩ | ⟨-, h, -⟩ | ⟨-, h, -⟩ <;> exact ⟨by omega, by omega⟩

/-- **The concrete public-output trace satisfies the relation the headlines read.** -/
theorem traced_stC : FlockArgument.Traced stC wC := by
  have hn := Properties.Flock.Nets.fixedNetsBuild
  have ht : Concrete.tz.typed = false := rfl
  have hset := setupH_stC hn
  have L : Layout stC := setupH_layout ht hset
  have hS := Concrete.Trace.satisfies_regions_stW (HmNets.shaLaid ()) (HmNets.hmLaid ()) concreteHash
    (sparseOf (HmNets.shaLaid ()).ra) (sparseOf (HmNets.shaLaid ()).rb) (sparseOf (HmNets.hmLaid ()).ra)
    (sparseOf (HmNets.hmLaid ()).rb) Concrete.s1C Concrete.s3C (Concrete.s4Of concreteHash) Concrete.s6C
    Concrete.helloC ht hset L hn
  refine ⟨stC_wf hn, ?_⟩
  rw [← Discharge.Integrate.model_eq_stmtOf ht hset (stC_wf hn), zOf_wC]
  exact hS

end FlockDeploy
