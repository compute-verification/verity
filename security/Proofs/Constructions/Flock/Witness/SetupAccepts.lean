module

public import Proofs.Constructions.Flock.Witness.SetupStatement

/-!
# Masked setup accepts the committed-output files

`tabH` is the session of the one statement `stH`, and `setup_refusals` is `verify`'s setup, with every refusal it makes, on
the parsed circuit.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the setup and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock _root_.Flock.ZkServer RecDeploy.VStarNets FlockVBridge.Names
open FlockDeploy.Concrete hiding lines bytesOf metaText metaChars wC rC insC
open Lean (Json)

/-! ## One table, one statement -/

section one

variable {readDesc : ByteArray → V TemplateQuery.Desc} {readProg : ByteArray → V Program.Prog} {parsed : V Circuit}
  {tags : Tags} {cf pf cb : ByteArray} {coins : Coins} {d : Json} {u : Draw.UnitSample} {k : Nat}
  {program : Option ByteArray} {st : Stmt}

/-- `Stmt.setupTablesBy` at one table and a subset sample is the one statement's. -/
theorem setupTables_one (hd : Draw.UnitSample.ofJson d = .ok u) (hu : u.samplingDesign = .subset k)
    (ht : tags.hiddenOutputs = true)
    (hs : Stmt.setupHiddenBy readDesc readProg parsed tags pf coins (some d) none program none = .ok st)
    (hp : HmRow.pinnedCount st.c.metaJ = 0) :
    Stmt.setupTablesBy readDesc readProg parsed tags cf pf coins 1 [] (some d) none program none none none none =
      .ok (st.spec, #[st]) := by
  unfold Stmt.setupTablesBy
  simp [hd, hu, ht, hs, hp, Except.map, bind, Except.bind, pure, Except.pure]

/-- `Refusals.setup` at one table, where each of its checks is known. -/
theorem setup_one (hd : Draw.UnitSample.ofJson d = .ok u) (hu : u.samplingDesign = .subset k)
    (ht : tags.hiddenOutputs = true) (hr : tags.hm96Rows = true)
    (hs : Stmt.setupHiddenBy readDesc readProg parsed tags pf coins (some d) none program none = .ok st)
    (hp : HmRow.pinnedCount st.c.metaJ = 0) (hP : Registered.checkProgramBy readDesc program false = .ok ())
    (hA : (Registered.withPositions st.c st.pub program none >>= fun r => checkRegistered st r) = .ok ())
    (hB : checkIdentifier st none = .ok ()) (hC : Registered.checkFull none (some d) = .ok ())
    (hK : KnownRead.check st.c #[] = .ok ()) (hsh : Zk.shapeOk st = .ok ())
    (hE : ProvedScope.sampleDesign true tags false (some d) = .ok ()) :
    Refusals.setup readDesc readProg true false parsed tags cf pf cb coins [] 1 (some d) none program none none none none
      none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ()) = .ok (st.spec, #[st]) := by
  have hc : Registered.checkCoverBy readProg st.c program none none #[] = .ok () := by
    unfold Registered.checkCoverBy; cases program <;> rfl
  have hA' := hA
  cases hw : Registered.withPositions st.c st.pub program none with
  | error e => rw [hw] at hA; cases hA
  | ok r =>
    rw [hw] at hA
    replace hA : checkRegistered st r = .ok () := hA
    unfold Refusals.setup buildSessionBy
    simp [setupTables_one (cf := cf) hd hu ht hs hp, ht, hr, hP, hw, hA, hB, hC, hK, hsh, hE, hc, Except.map, bind,
      Except.bind, pure, Except.pure]

end one

/-- **`verify`'s setup and its checks accept**, on the parsed circuit. -/
theorem setup_refusals
    (hst : Stmt.setupHiddenBy TemplateQuery.Desc.parse Program.decode (.ok cirO) tM pubO coinsH
      (some (_root_.Flock.norm sampleH)) none (some programH) none = .ok stO) :
    Refusals.setup TemplateQuery.Desc.parse Program.decode true false (.ok cirO) tM
      (bytesH lsO lhO) pubO .empty coinsH [] 1 (some (_root_.Flock.norm sampleH)) none
      (some programH) none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ()) =
        .ok ((stO).spec, #[stO]) :=
  setup_one (u := { samplingDesign := .subset 1, population := 1, units := #[0] }) (by kernel_rfl') rfl
    (by decide +kernel) (by decide +kernel) hst (by rw [c_stH]; exact pinned_circ) (by kernel_rfl') (by kernel_rfl')
    (by kernel_rfl') (by kernel_rfl') (by kernel_rfl') shapeOk_stH (by kernel_rfl')

end FlockArgument.Witness.Copy16
