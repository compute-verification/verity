module
public import security.Proofs.Transmission
public import constructions.FlockTyped.Request
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

/-! The challenge readers invert the sends of the verifier itself. Each
part leaves the remaining stream untouched, including any trailing bits. -/

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds
variable {E : Type} (coin : Codec E) (bits : Nat)
  (long : ∀ e, (coin.encode e).length = bits)
  (back : ∀ e, coin.decode (coin.encode e) = some e)
local notation "num" => Format.number coin bits
local notation "out" => (fun p : Endpoint Party Message Bool => Endpoint.sentStream p (fun _ => []))
local notation "one" => reads_number coin bits long back
local notation "vec" => reads_next_vector (num) (one)

include long back

namespace Lanes

private theorem read_lanes (k : Nat) (rs : List (Wide E)) (p : Endpoint Party Message Bool)
    (pos : 1 ≤ k) (len : rs.length = k) (t : Message) :
    (Draws.lanes num k).run (out (levelRequest coin bits rs p) ++ t) = some (rs,out p ++ t) := by
  have sent (vs : List (Wide E)) :
      out (levelRequest coin bits vs p) = (vs.map (num).wide.write).flatten ++ out p := by
    unfold levelRequest
    induction vs <;> simp only [*,List.foldr_nil,List.foldr_cons,sentStream,
      List.map_nil,List.map_cons,List.flatten_nil,List.flatten_cons,List.nil_append,List.append_assoc]
  rw [sent]
  rw [← Nat.sub_add_cancel pos] at len
  obtain ⟨r,v,rfl⟩ := exists_cons_ofFn len
  have wide := reads_wide coin bits long back
  have tail := reads_vectorM (r := Draws.next (num).wide) (w := (num).wide.write)
    (ok := fun _ => True) (fun x _ => wide x) _ v (fun _ => trivial)
  simp only [Draws.lanes,List.map_cons,List.flatten_cons,List.map_ofFn,Function.comp_def,List.append_assoc,
    StateT.run_bind,wide _ _,tail _,Option.bind_eq_bind,Option.bind_some,StateT.run_pure]
  rfl

private theorem read_query (q : Nat) (x : QueryCoins E) (batch : Bool) (p : Endpoint Party Message Bool)
    (qs : x.queries.length = q) (al : x.alpha.length = Nat.log2 (q-1) + 1) (t : Message) :
    (Draws.query num q).run (out (queryRequest coin bits x batch p) ++ t) = some (x,out p ++ t) := by
  obtain ⟨xs,ys,b⟩ := x
  obtain ⟨u,rfl⟩ := exists_ofFn (show xs.length = q from qs)
  obtain ⟨a,rfl⟩ := exists_ofFn (show ys.length = _ from al)
  cases batch <;>
    simp only [queryRequest,Draws.query,ite_true,Bool.false_eq_true,ite_false,sentStream,List.append_assoc,
      List.length_ofFn,← writeVector_eq,StateT.run_bind,vec _ _ _,one _ _,Option.bind_eq_bind,
      Option.bind_some,StateT.run_pure] <;> rfl

private theorem read_samples (cols : Nat) (xs : List (List E × E)) (p : Endpoint Party Message Bool)
    (len : xs.length = 2) (pts : ∀ x ∈ xs, x.1.length = cols + 4) (t : Message) :
    ∃ v, (vectorM (Draws.sample num cols) 2).run (out (xs.foldr (sampleRequest coin bits) p) ++ t) =
      some (v,out p ++ t) ∧ List.ofFn v = xs := by
  obtain ⟨⟨x,b⟩,⟨y,c⟩,rfl⟩ := List.length_eq_two.mp len
  obtain ⟨a,rfl⟩ := exists_ofFn (show x.length = _ from pts (x,b) (by simp))
  obtain ⟨d,rfl⟩ := exists_ofFn (show y.length = _ from pts (y,c) (by simp))
  simp only [List.foldr_cons,List.foldr_nil,sampleRequest,Draws.sample,vectorM,sentStream,
    List.append_assoc,List.length_ofFn,← writeVector_eq,StateT.run_bind,StateT.run_pure,vec _ _ _,one _ _,
    Option.bind_eq_bind,Option.bind_some,Option.pure_def]
  exact ⟨_,rfl,by simp [List.ofFn_succ,prepend]⟩

private theorem read_folds (m : Nat) (is : List Nat) (fs : List (FoldCoins E))
    (len : fs.length = is.length) (fit : ∀ x ∈ is.zip fs, FoldFits m x.1 x.2)
    (p : Endpoint Party Message Bool) (t : Message) :
    (is.mapM (Draws.fold num m)).run (out (fs.foldr (foldRequest coin bits) p) ++ t) =
      some (fs,out p ++ t) := by
  induction is generalizing fs with
  | nil =>
    have empty : fs = [] := List.length_eq_zero_iff.mp len
    subst fs
    rw [List.mapM_nil]; rfl
  | cons i is ih =>
    cases fs with
    | nil => simp at len
    | cons f fs =>
      simp only [List.zip_cons_cons,List.forall_mem_cons] at fit
      obtain ⟨nr,ns,ps,nq,na⟩ := fit.1
      let rest := fs.foldr (foldRequest coin bits) p
      obtain ⟨v,hv,vs⟩ := read_samples coin bits long back (levelAt m (i+1)).cols f.samples
        (queryRequest coin bits f.query true rest) ns ps t
      rw [List.mapM_cons,List.foldr_cons]
      dsimp only [rest] at hv
      simp only [Draws.fold,foldRequest,closeRequest,StateT.run_bind,StateT.run_pure,Option.bind_eq_bind,
        Option.bind_some,Option.pure_def,read_lanes coin bits long back _ _ _ (lanesAt_pos m i) nr,
        hv,vs,read_query coin bits long back _ _ true _ nq na,ih fs (Nat.succ.inj len) fit.2]

private theorem read_levels (m : Nat) (c : OpeningCoins E) (is : List Nat) (fs : List (FoldCoins E))
    (len : fs.length = is.length) (fit : ∀ x ∈ is.zip fs, FoldFits m x.1 x.2)
    (last : c.rounds.length = lanesAt m (levelsAt m - 1))
    (qs : c.query.queries.length = (levelAt m (levelsAt m-1)).queries)
    (al : c.query.alpha.length = Nat.log2 ((levelAt m (levelsAt m-1)).queries - 1) + 1) :
    Reads (Draws.levels num m is) (out (levelsRequest coin bits c fs)) (fs,c.rounds,c.query) := by
  intro t
  simp only [levelsRequest,Draws.levels,StateT.run_bind,Option.bind_eq_bind,Option.bind_some,
    read_folds coin bits long back m is fs len fit,read_lanes coin bits long back _ _ _
      (lanesAt_pos m (levelsAt m-1)) last,read_query coin bits long back _ _ false _ qs al,
    sentStream,List.nil_append]
  rfl

theorem read_opening (S : Constraints) (c : OpeningCoins E) (fit : c.Fit S) :
    Reads (Draws.opening num S.m) (out (openingRequest coin bits c)) c := by
  obtain ⟨point,batch,fs,rs,q⟩ := c
  obtain ⟨np,⟨nf,each⟩,nr,nq,na⟩ := (OpeningCoins.fit_iff S _).mp fit
  obtain ⟨v,rfl⟩ := exists_ofFn (show point.length = S.m - 7 from np)
  have lv := read_levels coin bits long back S.m ⟨List.ofFn v,batch,fs,rs,q⟩ _ fs
    (by rw [List.length_range];exact nf) ((forall_zip_range (FoldFits S.m) fs _ nf).mpr each) nr nq na
  intro t
  simp only [Draws.opening,openingRequest,sampleRequest,sentStream,List.append_assoc,List.length_ofFn,
    ← writeVector_eq,StateT.run_bind,vec _ _ _,one _ _,lv _,Option.bind_eq_bind,Option.bind_some]
  rfl

theorem read_hidden (S : Constraints) (c : HiddenCoins E) (fit : c.opening.FitAt (hiddenSchedule S.m) S) :
    Reads (Draws.hidden num S.m) (out (hiddenRequest coin bits c)) c := by
  obtain ⟨⟨point,batch,folds,rs,q⟩,pair⟩ := c
  obtain ⟨f,fs,e⟩ := hiddenFit_cons fit
  change folds = f :: fs at e
  subst folds
  obtain ⟨np,⟨n,ns,ps,nq,na⟩,⟨nf,each⟩,nr,last,alpha⟩ := (hiddenFit_iff S _ _ _ _ _ _).mp fit
  obtain ⟨v,rfl⟩ := exists_ofFn np
  have lv := read_levels coin bits long back S.m ⟨List.ofFn v,batch,f::fs,rs,q⟩
    (List.range' 1 (levelsAt S.m-2)) fs (by rw [List.length_range'];exact nf)
    ((forall_zip_range' (FoldFits S.m) fs 1 _ nf).mpr each) nr last alpha
  intro t
  obtain ⟨u,hu,us⟩ := read_samples coin bits long back (levelAt S.m 1).cols f.samples
    (queryRequest coin bits f.query true (levelsRequest coin bits ⟨List.ofFn v,batch,f::fs,rs,q⟩ fs)) ns ps t
  simp only [Draws.hidden,hiddenRequest,sampleRequest,closeRequest,List.headD_cons,List.tail_cons,
    sentStream,List.append_assoc,List.length_ofFn,← writeVector_eq,StateT.run_bind,Option.bind_eq_bind,
    Option.bind_some,vec _ _ _,one _ _,read_lanes coin bits long back _ _ _ (lanesAt_pos S.m 0) n,
    reads_wide coin bits long back _ _,hu,us,read_query coin bits long back _ _ true _ nq na,lv _]
  rfl

end Lanes

namespace Network
variable [Zero E] (S : Constraints)

omit long back in
private theorem front_stream (c : RepetitionCoins E S) :
    let z := c.zerocheck
    let l := c.lincheck
    let r := c.ringSwitch
    out (frontRequest coin S c) =
      ((num).vector _).write z.outer ++ ((num).write z.z ++
        ((List.ofFn fun i => (num).write (z.ρ i)).flatten ++
        ((num).write l.α ++ ((num).write l.β ++
        ((List.ofFn fun i => (num).write (l.rounds i)).flatten ++
        ((num).write l.last ++ ((List.ofFn fun i => ((num).vector 7).write (r.points i)).flatten ++
        ((num).vector _).write r.batch))))))) := by
  simp only [frontRequest,sentStream_receiveRuns,frontLog,zeroLog,Linear.transcript,Linear.conversation,
    Linear.exchange,switchLog,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.flatMap_assoc,
    List.flatMap_map,Linear.verifier,Linear.prover,ite_true,show (2:Nat) ≠ 1 by decide,ite_false,
    List.nil_append,List.append_nil,List.append_assoc]
  simp [writeVector_eq,Format.count,Format.number,Format.fixed,List.flatMap_def,← List.ofFn_eq_map,
    Function.comp_def]

private theorem read_front {X : Type} (c : RepetitionCoins E S)
    (k : ZerocheckCoins E S → LincheckCoins E S → RingSwitchCoins E S → Draws X) (t : Message) :
    (do let z ← Draws.zerocheck num S
        let l ← Draws.lincheck num S
        let r ← Draws.ringSwitch num S
        k z l r).run (out (frontRequest coin S c) ++ t) = (k c.zerocheck c.lincheck c.ringSwitch).run t := by
  have fields := reads_vectorM (r := Draws.next num) (w := (num).write)
    (ok := fun _ => True) (fun x _ => one x)
  have points := reads_vectorM (r := Draws.next ((num).vector 7)) (w := ((num).vector 7).write)
    (ok := fun _ => True) (fun x _ => vec 7 x) _ c.ringSwitch.points (fun _ => trivial)
  simp only [front_stream coin bits S c,Draws.zerocheck,Draws.lincheck,Draws.ringSwitch,List.append_assoc,
    StateT.run_bind,vec _ _ _,one _ _,fields _ c.zerocheck.ρ (fun _ => trivial) _,
    fields _ c.lincheck.rounds (fun _ => trivial) _,points _,StateT.run_pure,Option.pure_def,
    Option.bind_eq_bind,Option.bind_some]

private theorem read_repetition (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    Reads (Draws.repetition num S) (out (repetitionRequest coin bits S c)) c := by
  intro t
  simp only [repetitionRequest,sentStream_then,List.append_assoc,Draws.repetition]
  rw [read_front coin bits long back S c]
  simp only [StateT.run_bind,Lanes.read_opening coin bits long back S c.opening fit t,
    Option.bind_eq_bind,Option.bind_some]
  rfl

omit [Zero E] in
private theorem read_inner (x : InnerCoins E) (nb : x.batch.length = 10) (nc : x.columns.length = innerQueries) :
    Reads (Draws.inner num) (out (innerRequest coin bits x)) x := by
  obtain ⟨a,b,c,d⟩ := x
  obtain ⟨u,rfl⟩ := exists_ofFn (show b.length = 10 from nb)
  obtain ⟨v,rfl⟩ := exists_ofFn (show d.length = innerQueries from nc)
  intro t
  simp only [Draws.inner,innerRequest,List.foldr_cons,List.foldr_nil,sentStream,List.append_nil,List.append_assoc,
    List.length_ofFn,← writeVector_eq,StateT.run_bind,vec _ _ _,one _ _,Option.bind_eq_bind,Option.bind_some]
  rfl

private theorem read_maskedRepetition (c : MaskedCoins E S) (fit : c.Fit) :
    Reads (Draws.maskedRepetition num S) (out (maskedRepetitionRequest coin bits S c)) c := by
  intro t
  simp only [maskedRepetitionRequest,sentStream,sentStream_then,List.append_assoc,Draws.maskedRepetition]
  rw [read_front coin bits long back S c.plain]
  simp only [StateT.run_bind,Lanes.read_hidden coin bits long back S c.opening fit.1 _,
    read_inner coin bits long back c.inner fit.2.1 fit.2.2 _,Option.bind_eq_bind,Option.bind_some]
  rfl

omit [Zero E] in
private theorem read_twice {R X : Type} (mk : LinkPoints E S → R → R → X)
    (pts : LinkPoints E S) {p q : Endpoint Party Message Bool} {r : Draws R} {a b : R}
    (first : Reads r (out p) a) (second : Reads r (out q) b) :
    (Draws.twice num S r mk).all (out (twice coin bits S pts p q)) = some (mk pts a b) := by
  have links := reads_next_vector _ (vec (24+S.blocksLog)) 2 pts
  apply Reads.all
  intro t
  simp only [twice,sentStream,sentStream_then,List.append_nil,List.append_assoc,Draws.twice,
    StateT.run_bind,links _,first _,second _,Option.bind_eq_bind,Option.bind_some]
  rfl

theorem read_request (c : SessionCoins E S) (fit : c.Fit) :
    (Draws.session num S).all (out (request coin bits S c)) = some c :=
  read_twice coin bits long back S SessionCoins.mk c.points
    (read_repetition coin bits long back S c.first fit.1) (read_repetition coin bits long back S c.second fit.2)

theorem read_maskedRequest (c : MaskedSessionCoins E S) (fit : c.Fit) :
    (Draws.maskedSession num S).all (out (maskedRequest coin bits S c)) = some c :=
  read_twice coin bits long back S MaskedSessionCoins.mk c.points
    (read_maskedRepetition coin bits long back S c.first fit.1) (read_maskedRepetition coin bits long back S c.second fit.2)

end Network
end Constructions.FlockTyped
