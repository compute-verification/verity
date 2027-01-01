module
public import constructions.FlockTyped.Request

public import constructions.FlockTyped.IOP
public import Proofs.Constructions.State
public import Proofs.Constructions.FlockTyped.OpeningDelivery
public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw
public import Proofs.Constructions.FlockTyped.PhaseDelivery

/-! The projected lane rounds determine the order of delivered values.
The opening format groups those values into frames. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Lanes
open Verity Verity.Dataflow Verity.Dataflow.Projection Endpoint Arithmetic Linear

variable {E : Type} [Zero E] [Add E] [Mul E] [Extension E]

/-- Run the prover's own loop, recording the plans obtained by projection.
No schedule or response list is supplied to the recorder. -/
def recordReceive (r : Wide E) (f : Front E) :
    StateM (List (Delivery Nat (Wide E))) (Front E) := fun log =>
  (received r f (run (receive (f.size/2)) (inputs (S := Scalar) f (scalar r))), log ++ (receive (f.size/2)).deliveryPlan some eval (fun _ => false)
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
    rw [received_eq,reply_eq]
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

omit [Zero E] [Add E] [Mul E] [Extension E] in
private theorem request_zip (inside : Bool) (c : Codec E) (bits : Nat)
    (next : Endpoint Rounds.Party Rounds.Message Bool)
    (rs : List (Wide E)) (ms : List (Said E)) (len : ms.length = rs.length) :
    receiveRuns Linear.prover FlockTyped.prover (Format.number c bits).wide.write next
      ((rs.zip ms).flatMap fun (r,a,b) =>
        [⟨Linear.verifier,Linear.prover,r⟩,⟨Linear.prover,Linear.verifier,a⟩,
         ⟨Linear.prover,Linear.verifier,b⟩]) inside =
    levelRequest c bits rs next := by
  induction rs generalizing ms inside with
  | nil => rfl
  | cons r rs ih =>
    cases ms with
    | nil => simp at len
    | cons m ms =>
      obtain ⟨a,b⟩ := m
      simp only [List.zip_cons_cons,List.flatMap_cons,List.cons_append,List.nil_append,
        levelRequest,List.foldr_cons]
      simp only [receiveRuns, show Linear.verifier ≠ Linear.prover by decide,ite_false,
        ite_true,Bool.false_eq_true,ih true ms (Nat.succ.inj len)]
      rfl

/-- The projected receiver is independent of the table, the split and the
two coefficients in each reply. No assumption on the continuation is needed. -/
theorem levelRequest_projected [OfNat E 1] (split : Bool) (f : Front E)
    (rs : List (Wide E)) (c : Codec E) (bits : Nat)
    (next : Endpoint Rounds.Party Rounds.Message Bool) :
    let log := (f.roundsM split rs recordReceive recordSend).run []
    receiveRuns Linear.prover FlockTyped.prover (Format.number c bits).wide.write next log.2 false =
      levelRequest c bits rs next := by
  dsimp only
  rw [rounds_plan,List.nil_append,request_zip _ _ _ _ _ _ (Front.length_rounds _ _ _)]

omit [Zero E] [Add E] [Mul E] [Extension E] in
theorem rounds_request (k : Nat) (rs : List (Wide E)) (len : rs.length = k) (pos : 1 ≤ k)
    (c : Codec E) (bits : Nat) (ts : List Move) (ds : List Rounds.Message) :
    let encode := (Format.number c bits).wide.write
    levelRequest c bits rs (Phase.request ts ds) =
      Phase.request ((lanesPhase c bits k).turns ++ .send :: ts) (rs.map encode ++ ds) := by
  dsimp only
  have expand (xs : List (Wide E)) :
      levelRequest c bits xs (Phase.request ts ds) =
        Phase.request ((List.replicate xs.length [Move.draw (2*bits),.send]).flatten ++ ts)
          (xs.map (Format.number c bits).wide.write ++ ds) := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      unfold levelRequest at *
      simp only [List.foldr_cons,ih,List.length_cons,List.replicate_succ,List.flatten_cons,List.map_cons]
      rfl
  rw [expand]
  have shift (n : Nat) :
      (List.replicate n [Move.send,.draw (2*bits)]).flatten ++ .send :: ts =
        .send :: ((List.replicate n [Move.draw (2*bits),.send]).flatten ++ ts) := by
    induction n with
    | zero => rfl
    | succ n ih => simp only [List.replicate_succ,List.flatten_cons,List.append_assoc,ih]; rfl
  have hk : rs.length = (k - 1) + 1 := by omega
  rw [hk,List.replicate_succ,List.flatten_cons]
  symm
  simp only [lanesPhase,Phase.rounds,Phase.turns_append,Phase.turns_each,List.append_assoc]
  change Phase.request (.draw (2*bits) :: ((List.replicate (k-1) [.send,.draw (2*bits)]).flatten ++
    .send :: ts)) _ = _
  rw [shift]
  rfl

/-- The last incoming frame includes the following cap or final word.
The same endpoint works for every reader list and continuation, even
when a peer truncates a frame or changes its advertised list length. -/
theorem rounds_endpoint [OfNat E 1] (split : Bool) (f : Front E) (k : Nat)
    (r : Wide E) (rs : Fin (k - 1) → Wide E) (c : Codec E) (bits : Nat)
    (ts : List Move) (ds : List Rounds.Message)
    (fs : List (Endpoint Rounds.Party Bool (Option Rounds.Message))) :
    let log := (f.roundsM split (r :: List.ofFn rs) recordReceive recordSend).run []
    let p := lanesPhase c bits k
    Phase.requestBits (p.turns ++ .send :: ts) fs (p.draws (r,rs) ++ ds) =
      (receiveRuns Linear.prover FlockTyped.prover (Format.number c bits).wide.write (Phase.request ts ds) log.2 false).readFrames
        (fun _ reader => reader) fs := by
  dsimp only
  rw [levelRequest_projected,rounds_request ((k-1)+1) _ (by simp) (by omega),Phase.requestBits,lanesPhase_draws]
  rfl

end Constructions.FlockTyped.Lanes

namespace Constructions.FlockTyped.IOP
open Verity Endpoint Lanes

open StateM (bind_result fold_result)

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  (ω : Nat → E) (low : E → Nat) (table : Level → (Nat → E) → Codeword)
  (sch : List Level)
variable {S : Type} (receive : Wide E → Front E → StateM S (Front E))
  (send : Front E → StateM S (Said E))
  (recv_ok : ∀ r f s, ((receive r f).run s).1 = f.halve r)
  (send_ok : ∀ f s, ((send f).run s).1 = f.message)

include recv_ok send_ok in
omit [Inv E] in
private theorem rounds_result (split : Bool) (f : Front E) (rs : List (Wide E)) (s : S) :
    ((f.roundsM split rs receive send).run s).1 =
      Id.run (f.roundsM split rs Front.halve Front.message) := by
  induction rs generalizing f s with
  | nil => rfl
  | cons r rs ih =>
    rw [Front.roundsM,Front.roundsM]
    apply bind_result
    · exact recv_ok _ _
    intro a t
    apply bind_result
    · exact send_ok _
    intro m u
    apply bind_result
    · exact ih _
    · intros; rfl

variable (atPoint : (Nat → E) → List E → StateM S ((Nat → Wide E) × E))
  (point_ok : ∀ g z s, ((atPoint g z).run s).1 = sample g z)

include recv_ok send_ok point_ok in
private theorem step_result (f : Front E) (x : Nat × FoldCoins E) (log : S) :
    ((step ω low receive send atPoint table sch f x).run log).1 =
      Id.run (step ω low Front.halve Front.message sample table sch f x) := by
  unfold step
  apply bind_result
  · exact rounds_result receive send recv_ok send_ok _ _ _
  intro a s
  apply bind_result
  · apply fold_result
    intro x y t
    apply bind_result
    · exact point_ok _ _
    intro w u
    apply bind_result
    · exact send_ok _
    · intros; rfl
  intro b t
  apply bind_result
  · exact send_ok _
  · intros; rfl

include recv_ok send_ok point_ok in
/-- The local fold and response laws suffice for the entire opening,
even with arbitrary auxiliary state carried across levels. -/
theorem openFromM_eq (start : Front E) (value : E) (c : OpeningCoins E) (log : S) :
    ((openFromM ω low receive send atPoint table sch start value c).run log).1 =
      openFrom ω low table sch start value c := by
  unfold openFrom openFromM
  apply bind_result
  · exact send_ok _
  intro m s
  apply bind_result
  · apply fold_result
    intro x y t
    apply bind_result
    · exact step_result ω low table sch receive send recv_ok send_ok atPoint point_ok _ _
    · intros; rfl
  intro a t
  apply bind_result
  · exact rounds_result receive send recv_ok send_ok _ _ _
  · intros; rfl

include recv_ok send_ok point_ok in
/-- The three local laws suffice from the initial sample all the way
to the final word. They impose no restriction on the auxiliary state. -/
theorem openTableM_eq (T : Constraints) (g : Memo E) (b : Batched E E T)
    (c : OpeningCoins E) (log : S) :
    ((openTableM ω low receive send atPoint table sch T g b c).run log).1 =
      openTable ω low table sch T g b c := by
  unfold openTable openTableM
  apply bind_result
  · exact point_ok _ _
  intro pair t
  exact openFromM_eq ω low table sch receive send recv_ok send_ok atPoint point_ok _ _ _ _

/-- Recording the projected deliveries preserves the entire response,
including every intermediate codeword. -/
theorem openFrom_record (start : Front E) (value : E) (c : OpeningCoins E)
    (log : List (Delivery Nat (Wide E))) :
    ((openFromM ω low recordReceive recordSend (fun g z => pure (readSample g z)) table sch start value c).run log).1 =
      openFrom ω low table sch start value c := by
  apply openFromM_eq
  · intro r f s
    exact received_eq r f
  · intro f s
    change reply coefficient f = _
    rw [reply_eq]
  · intro g z s
    rw [sample_circuit]
    rfl

end Constructions.FlockTyped.IOP
