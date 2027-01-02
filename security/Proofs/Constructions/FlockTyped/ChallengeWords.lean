module

public import Proofs.Constructions.FlockTyped.ChallengeFields
public import Proofs.Flock.Claims.ZK.SaltProver

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds
open Claims (Msg)
open Claims.ZKMal.CoinLayer
open FlockSoundness.ZK
open Claims.ZKMal
open FlockSoundness.Discharge

private theorem read_prefix (a b : Msg) (o : ℕ) (bound : o + 8 ≤ a.length) :
    _root_.Flock.u64OfLE (Claims.ofMsg (a ++ b)) o = _root_.Flock.u64OfLE (Claims.ofMsg a) o := by
  rw [ZkView.u64OfLE_eq, ZkView.u64OfLE_eq]
  refine Claims.ZKMal.Masked.foldl_congr_mem _ _ ?_
  intro j hj acc
  have hj' := (List.mem_range'_1.mp hj).2
  simp only [Hm.get!_eq_getD, Claims.ofMsg, List.getD_eq_getElem?_getD,
    List.getElem?_append_left (by omega : o + j < a.length)]

def wordBlock (cs : List CoinLayer.Word) : FlockDeploy.Coin :=
  fun i => FlockComplete.coinOf (cs.flatMap Subtype.val) i.val

private theorem words_length (cs : List CoinLayer.Word) :
    (cs.flatMap Subtype.val).length = 16 * cs.length := by
  induction cs with
  | nil => simp
  | cons c cs ih => rw [List.flatMap_cons, List.length_append, ih, c.property, List.length_cons, Nat.mul_succ, Nat.add_comm]

theorem parsed_fields {p : CoinLayer.Place} {ρ m : Msg} {op : GK.CoinOpening Dg CoinLayer.Word CoinLayer.Salt}
    (parsed : parseD p ρ m = some op) (bits : ℕ) (fits : bits / 128 ≤ p.n) :
    challengeFields (rd m) bits = challengeFields (wordBlock op.cs) bits := by
  have len : op.cs.length = p.n := by
    unfold parseD at parsed
    split_ifs at parsed
    · obtain rfl := Option.some.inj parsed
      simp [openOf]
  unfold challengeFields
  apply congrArg
  funext i
  unfold FlockDeploy.Coin.at
  split
  · have hi := i.isLt
    have bound := words_length op.cs
    rw [parseD_some parsed]
    unfold rd wordBlock coinOfD
    change FlockComplete.coinOf (Claims.ZKMal.CoinLayer.join op) i.val = _
    simp only [Claims.ZKMal.CoinLayer.join, List.append_assoc, FlockComplete.coinOf]
    rw [read_prefix _ _ (16 * i.val) (by omega), read_prefix _ _ (16 * i.val + 8) (by omega)]
  · rfl

private theorem erase_last {α : Type} (xs : List α) (v : α) (k : ℕ) :
    (xs ++ [v]).eraseIdx k =
      if xs.length = k then xs.eraseIdx k else xs.eraseIdx k ++ [v] := by
  rcases lt_trichotomy xs.length k with h | h | h
  · rw [ite_eq_right h.ne, List.eraseIdx_of_length_le (by simp; omega), List.eraseIdx_of_length_le h.le]
  · subst k
    rw [ite_eq_left rfl, List.eraseIdx_append_of_length_le le_rfl, Nat.sub_self,
      List.eraseIdx_of_length_le le_rfl]
    simp
  · rw [ite_eq_right h.ne', List.eraseIdx_append_of_lt_length h]

theorem usedBlocks_append {α : Type} (r : ℕ) (xs : List α) (v : α) :
    usedBlocks r (xs ++ [v]) =
      if xs.length = 1 ∨ xs.length = r + 2 then usedBlocks r xs else usedBlocks r xs ++ [v] := by
  unfold usedBlocks
  rw [erase_last]
  split
  · rw [ite_eq_left (by omega)]
  · rw [erase_last, List.length_eraseIdx]
    split_ifs <;> first | rfl | omega

private theorem parsed_width (S : Constraints) {x ρ m : Msg} {spec : _root_.Flock.SessionSpec}
    {sts : Array _root_.Flock.Stmt} (session : sessOf x = some (spec, sts))
    (link : spec.points * spec.mPts = 2 * (24 + S.blocksLog)) (j : ℕ)
    {op : GK.CoinOpening Dg CoinLayer.Word CoinLayer.Salt}
    (parsed : parseD (CoinLayer.place (fun _ => blockFields S) x j) ρ m = some op) :
    (CoinLayer.place (fun _ => blockFields S) x j).n = blockFields S j := by
  unfold CoinLayer.place slot at parsed ⊢
  rw [session] at parsed ⊢
  cases hc : spec.coinTree with
  | none => simp [hc, parseD] at parsed
  | some ct =>
    by_cases ok : _root_.Flock.ZkServer.Session.streamsOk spec sts ct = true
    · by_cases hj : j = 0
      · subst j
        simp [hc, ok, link, blockFields_link]
      · simp [hc, ok, hj]
    · simp [hc, ok, parseD] at parsed

/-- After each successful opening, replacing the entire response by
its field words preserves every typed challenge delivered so far. -/
theorem unpack_parsed (S : Constraints) {x ρ m : Msg} {spec : _root_.Flock.SessionSpec}
    {sts : Array _root_.Flock.Stmt} (session : sessOf x = some (spec, sts))
    (link : spec.points * spec.mPts = 2 * (24 + S.blocksLog)) {cs ds : List FlockDeploy.Coin}
    (len : cs.length = ds.length) (same : unpackBlocks true S cs = unpackBlocks true S ds)
    {op : GK.CoinOpening Dg CoinLayer.Word CoinLayer.Salt}
    (parsed : parseD (CoinLayer.place (fun _ => blockFields S) x cs.length) ρ m = some op) :
    unpackBlocks true S (cs ++ [rd m]) = unpackBlocks true S (ds ++ [wordBlock op.cs]) := by
  simp only [unpackBlocks, ↓reduceIte] at same ⊢
  rw [usedBlocks_append, usedBlocks_append, ← len]
  split
  · exact same
  · rename_i keep
    simp only [List.mapIdx_append, List.mapIdx_cons, List.mapIdx_nil, Nat.zero_add, usedBlocks_length, ← len, same]
    unfold blockMessage
    have width := parsed_width S session link _ parsed
    unfold blockFields at width
    dsimp only at width
    rw [ite_eq_right keep] at width
    rw [parsed_fields parsed _ width.ge]

end Constructions.FlockTyped.Deployed
