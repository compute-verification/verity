module

public import constructions.FlockTyped.OpeningProgram
public import security.Proofs.Structured
public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw
public import Proofs.Constructions.FlockTyped.PhaseDelivery

/-! In an opening a challenge travels once for the whole front, followed
by two extension elements. Apply Program.delivered_prefix to either plan
to stop just before any refused element. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Lanes
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic Linear
open Verity.Circuit.Shape (batch axis prod)
open Verity.Circuit.Program (Projectable deliveryPlan deliveryPlan_annotate)

theorem receive_projects (h : Nat) : Projectable some (receive h) :=
  Projectable.annotate _ rfl rfl

theorem send_projects (h : Nat) : Projectable some (send h) :=
  Projectable.annotate _ rfl rfl

variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E]

theorem receive_plan (f : Front E) (r : Wide E) :
    (receive (f.size/2)).deliveryPlan some eval (fun _ => false)
      (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover)) (fun _ => Linear.prover)
      (inputs (S := Scalar) f (scalar r)) = [⟨Linear.verifier,Linear.prover,r⟩] := by
  let := (batch (f.size/2) Scalar Pair).order
  let := ((axis (f.size/2)).prod Column).order
  let := Scalar.order
  unfold receive
  erw [deliveryPlan_annotate (tag := Linear.prover) _ rfl,deliveries_self,List.append_nil]
  unfold inputs
  erw [deliveries_sum,deliveries_self]
  rfl

theorem send_plan (f : Front E) :
    (send (f.size/2)).deliveryPlan some eval (fun _ => false)
      (fun _ => Linear.prover) (fun _ => Linear.verifier) (inputs (S := Pair) f (coefficients (0,0))) =
      [⟨Linear.prover,Linear.verifier,f.message.1⟩,⟨Linear.prover,Linear.verifier,f.message.2⟩] := by
  let := (batch (f.size/2) Pair Column).order
  have h := send_eq f
  unfold send run at h
  rw [Verity.Circuit.Program.run_annotate] at h
  unfold send
  erw [deliveryPlan_annotate (tag := Linear.prover) _ rfl,deliveries_self,List.nil_append,h]
  rfl

/-- Run the prover's own loop, recording the plans obtained by projection.
No schedule or response list is supplied to the recorder. -/
def recordReceive (r : Wide E) (f : Front E) :
    StateM (List (Delivery Nat (Wide E))) (Front E) := fun log =>
  (fold foldColumn r f, log ++ (receive (f.size/2)).deliveryPlan some eval (fun _ => false)
    (Sum.elim (fun _ => Linear.verifier) (fun _ => Linear.prover)) (fun _ => Linear.prover)
    (inputs (S := Scalar) f (scalar r)))

def recordSend (f : Front E) :
    StateM (List (Delivery Nat (Wide E))) (Said E) := fun log =>
  (reply coefficient f, log ++ (send (f.size/2)).deliveryPlan some eval (fun _ => false)
    (fun _ => Linear.prover) (fun _ => Linear.verifier) (inputs (S := Pair) f (coefficients (0,0))))

/-- Every challenge crosses once and before both coefficients. Splitting
the table changes their values but requires no extra communication. -/
theorem rounds_plan [OfNat E 1] (split : Bool) (f : Front E) (rs : List (Wide E))
    (log : List (Delivery Nat (Wide E))) :
    (f.roundsM split rs recordReceive recordSend).run log =
      (f.rounds split rs, log ++ (rs.zip (f.rounds split rs).2).flatMap fun (r,a,b) =>
        [⟨Linear.verifier,Linear.prover,r⟩,⟨Linear.prover,Linear.verifier,a⟩,
         ⟨Linear.prover,Linear.verifier,b⟩]) := by
  induction rs generalizing f log with
  | nil => rw [List.zip_nil_left,List.flatMap_nil,List.append_nil]; rfl
  | cons r rs ih =>
    rw [Front.rounds_cons,Front.roundsM]
    simp only [StateT.run_bind,StateT.run_pure,ih,Front.tabled_eq,List.zip_cons_cons,List.flatMap_cons]
    simp -index only [StateT.run,recordReceive,recordSend,receive_plan,send_plan,
      Bind.bind,Pure.pure,List.append_assoc]
    rw [fold_eq,reply_eq]
    rfl

/-- The verifier's projected deliveries give exactly the challenge
sequence used by the opening reader, including the first draw. -/
theorem rounds_draws [OfNat E 1] (split : Bool) (f : Front E) (k : Nat)
    (r : Wide E) (rs : Fin (k - 1) → Wide E) (c : Codec E) (bits : Nat) :
    let ds := (f.roundsM split (r :: List.ofFn rs) recordReceive recordSend).run []
    let draws := ds.2.filterMap fun e => if e.src == Linear.verifier then some e.value else none
    draws.map (Format.number c bits).wide.write = (lanesPhase c bits k).draws (r,rs) := by
  dsimp only
  rw [rounds_plan,lanesPhase_draws]
  apply congrArg (List.map _)
  simp only [List.nil_append,List.filterMap_flatMap]
  refine Eq.trans ?_ (List.map_fst_zip (l₂ := (f.rounds split (r :: List.ofFn rs)).2)
    (by rw [Front.length_rounds]))
  rw [List.map_eq_flatMap]
  rfl

/-- The coefficient payload before framing. The last pair is grouped
with the next cap or final word by the opening format. -/
theorem rounds_replies [OfNat E 1] (split : Bool) (f : Front E) (rs : List (Wide E))
    (c : Codec E) (bits : Nat) :
    let ds := (f.roundsM split rs recordReceive recordSend).run []
    let n := Format.number c bits
    (ds.2.flatMap fun e => if e.src == Linear.prover then n.wide.write e.value else []) =
      (f.rounds split rs).2.flatMap n.said.write := by
  dsimp only
  rw [rounds_plan,List.nil_append,List.flatMap_assoc]
  conv_rhs => rw [← List.map_snd_zip (l₁ := rs) (l₂ := (f.rounds split rs).2) (by rw [Front.length_rounds]),List.flatMap_map]
  apply congrArg (fun g => List.flatMap g (rs.zip (f.rounds split rs).2))
  funext ⟨r,a,b⟩
  simp [Linear.verifier,Linear.prover,Format.said,Format.pair]

/-- After the ordinary lane replies, the last two coefficients share a
frame with a cap or a final word. The unary count is always one. The
reader leaves every bit of the following exchange untouched. -/
theorem rounds_close [OfNat E 1] (split : Bool) (f : Front E) (r : Wide E) (rs : List (Wide E))
    (c : Codec E) (bits : Nat) (width : ∀ x, (c.encode x).length = bits)
    (back : ∀ x, c.decode (c.encode x) = some x) {X : Type} (suffix : Format X) (x : X)
    (ok : Reads (Draws.next suffix) (suffix.write x) x) :
    let ds := (f.roundsM split (r :: rs) recordReceive recordSend).run []
    let n := Format.number c bits
    let payload := ds.2.flatMap fun e => if e.src == Linear.prover then n.wide.write e.value else []
    let last := (f.rounds split (r :: rs)).2.drop rs.length
    Reads (Draws.next ((Format.list n.said).pair suffix))
      ([true,false] ++ payload.drop (rs.length * (4 * bits)) ++ suffix.write x) (last,x) := by
  let ms := (f.rounds split (r :: rs)).2
  let n := Format.number c bits
  have len : ms.length = rs.length + 1 := Front.length_rounds _ _ _
  have one : (ms.drop rs.length).length = 1 := by rw [List.length_drop,len]; omega
  have first : ((ms.take rs.length).flatMap n.said.write).length = rs.length * (4 * bits) := by
    rw [length_flatMap_const _ _ (4 * bits) ?_,List.length_take,len,Nat.min_eq_left (by omega)]
    intro m
    change (n.wide.write m.1 ++ n.wide.write m.2).length = _
    rw [List.length_append,length_wide c bits width,length_wide c bits width]
    omega
  have cut : (ms.flatMap n.said.write).drop (rs.length * (4 * bits)) =
      (ms.drop rs.length).flatMap n.said.write := by
    conv_lhs => rw [← List.take_append_drop rs.length ms,List.flatMap_append,List.drop_left' first]
  have h := reads_pair (reads_list n.said (reads_said c bits width back) (ms.drop rs.length)) ok
  dsimp only
  rw [rounds_replies,cut]
  change Reads _ ((List.replicate 1 true ++ false ::
    ((ms.drop rs.length).map n.said.write).flatten) ++ suffix.write x) _
  rw [← one]
  exact h

/-- A sample carries one base-field value followed by the two extension
elements from the projected prover. Their boundaries need no extra bits. -/
theorem sample_readStream (f : Front E) (y : E) (zcols : Nat)
    (c : Codec E) (bits : Nat) (width : ∀ x, (c.encode x).length = bits)
    (back : ∀ x, c.decode (c.encode x) = some x) (rest : Rounds.Message) :
    let log := (send (f.size/2)).deliveryPlan some eval (fun _ => false)
      (fun _ => Linear.prover) (fun _ => Linear.verifier) (inputs (S := Pair) f (coefficients (0,0)))
    let n := Format.number c bits
    let stream := c.encode y ++ log.flatMap (fun e => n.wide.write e.value)
    (samplePhase c bits zcols).readStream (stream ++ rest) =
      if rest = [] then some (y,f.message) else none := by
  have n := reads_number c bits width back
  have s := reads_said c bits width back
  have b : (samplePhase c bits zcols).Backs True := by
    simp +contextual [samplePhase,Phase.Backs,n,s,reads_next_vector _ n,reads_pair,
      length_number c bits width,length_vector c bits width]
  have h := Phase.readStream_eq _ b (y,f.message) (by simp [samplePhase,Phase.Shaped]) rest
  rw [send_plan]
  simpa only [samplePhase,Phase.messages,Format.number,Format.fixed,Format.said,Format.pair,
    List.flatten_cons,List.flatten_nil,List.flatMap_cons,List.flatMap_nil,List.nil_append,
    List.append_nil,List.append_assoc] using h

end Constructions.FlockTyped.Lanes
