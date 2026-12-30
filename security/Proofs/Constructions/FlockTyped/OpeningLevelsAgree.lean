import Proofs.Constructions.FlockTyped.CausalTurns

/-! The opening's levels below the last agree one at a time (`levels_agree`): a level's messages read its own coins and
the front and commitment the levels below leave, its lanes (`lanes_agree`) and then its close (`level_agree`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

local notation "num" => Format.number coin numberBits

theorem number_inj {e e' : E} (h : (num).write e = (num).write e') : e = e' :=
  Reads.inj (reads_number coin numberBits long back e) (reads_number coin numberBits long back e') h

theorem wide_inj {w w' : Wide E} (h : (num).wide.write w = (num).wide.write w') : w = w' :=
  Reads.inj (reads_wide coin numberBits long back w) (reads_wide coin numberBits long back w') h

theorem count_inj {xs ys : List E} {n : Nat} (hx : xs.length = n) (hy : ys.length = n)
    (h : (Format.count num xs.length).write xs = (Format.count num ys.length).write ys) : xs = ys := by
  have a := reads_next_count _ (reads_number coin numberBits long back) xs
  have a' := reads_next_count _ (reads_number coin numberBits long back) ys
  rw [hx] at a; rw [hy] at a'
  exact Reads.inj a a' (by simpa [Format.count] using h)

theorem wides_inj {rs rs' : List (Wide E)} (h : rs.map (num).wide.write = rs'.map (num).wide.write) : rs = rs' :=
  (List.map_inj_right fun _ _ => wide_inj coin numberBits long back).mp h

end

/-! ## A level's lanes -/

section lanes
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Extension E]

theorem Front.rounds_cons (split : Bool) (f : Front E) (r : Wide E) (rs : List (Wide E)) :
    f.rounds split (r :: rs) =
      let g := if split && rs.isEmpty then (f.halve r).split else f.halve r
      ((g.rounds split rs).1, g.message :: (g.rounds split rs).2) := rfl

theorem Front.length_rounds (split : Bool) : ∀ (f : Front E) (rs : List (Wide E)), (f.rounds split rs).2.length = rs.length
  | _, [] => rfl
  | f, r :: rs => by
    rw [Front.rounds_cons]
    simp only [List.length_cons, Front.length_rounds split _ rs]

variable (coin : Codec E) (numberBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)
include long back

local notation "num" => Format.number coin numberBits

/-- **A level's lanes**: each message after a lane coin reads that coin and the ones before it. -/
theorem lanes_agree (split : Bool) (bits : Nat) : ∀ (n : Nat) (f : Front E) (rs rs' : List (Wide E)),
    rs.length = n + 1 → rs'.length = n + 1 →
    Agrees (.draw bits :: rounds n bits) (rs.map (num).wide.write) (rs'.map (num).wide.write)
      (((f.rounds split rs).2.take n).map (num).said.write) (((f.rounds split rs').2.take n).map (num).said.write)
  | n, f, r :: rs, r' :: rs', h, h' => by
    simp only [List.map_cons]
    refine agrees_draw fun e => ?_
    obtain rfl := wide_inj coin numberBits long back e
    cases n with
    | zero => exact agrees_nil _ _ _
    | succ n =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h h'
      have i : rs.isEmpty = rs'.isEmpty := by
        cases rs <;> cases rs' <;> simp_all
      rw [Front.rounds_cons, Front.rounds_cons, i, rounds_succ]
      simp only [List.take_succ_cons, List.map_cons]
      exact agrees_send rfl (lanes_agree split bits n _ rs rs' h h')
  | _, _, [], _, h, _ => by simp at h
  | _, _, _ :: _, [], _, h' => by simp at h'

end lanes

/-! ## A level below the last, and the levels -/

section levels
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (unpack : E → Word)

/-- A level below the last at its two samples, in the order it computes. -/
theorem foldLevel_two (sch : List Level) (l : Nat) (tape : List Bool) (cm : Committed Digest) (f : Front E)
    (rs : List (Wide E)) (z₀ z₁ : List E) (β₀ β₁ : E) (q : QueryCoins E) :
    foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rs, [(z₀, β₀), (z₁, β₁)], q⟩ =
      let ra := f.rounds true rs
      let cm' := commit ω node leaf unpack (sch.getD (l + 1) ⟨0, 0, 0, 0⟩) ra.1.table (saltsAt saltBits sch tape (l + 1))
      let s₀ := sample ra.1.table z₀
      let f₁ := ra.1.join s₀.1 β₀
      let s₁ := sample f₁.table z₁
      let f₂ := f₁.join s₁.1 β₁
      let a := ask ω low (sch.getD l ⟨0, 0, 0, 0⟩) cm q
      ((f₂.join a.1 q.batch, cm'.1), (⟨ra.2, cm'.2, [(s₀.2, ({ ra.1 with weight := s₀.1 } : Front E).message),
        (s₁.2, ({ f₁ with weight := s₁.1 } : Front E).message)], ({ f₂ with weight := a.1 } : Front E).message⟩, a.2)) :=
  rfl

/-- One level of `levelsFrom`'s fold. -/
def levelStep (sch : List Level) (tape : List Bool)
    (s : Front E × Committed Digest × List (Fold Digest E) × Openings Digest) (p : Nat × FoldCoins E) :
    Front E × Committed Digest × List (Fold Digest E) × Openings Digest :=
  let r := foldLevel ω node leaf low saltBits unpack sch p.1 tape s.2.1 s.1 p.2
  (r.1.1, r.1.2, s.2.2.1 ++ [r.2.1], s.2.2.2 ++ [r.2.2])

theorem levelsFrom_eq (sch : List Level) (tape : List Bool) (f : Front E) (cm : Committed Digest)
    (folds : List (FoldCoins E)) :
    levelsFrom ω node leaf low saltBits unpack sch tape f cm folds =
      ((List.range (sch.length - 1)).zip folds).foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], []) :=
  rfl

theorem levelStep_folds (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E)) f cm acc os,
    (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, acc, os)).2.2.1 =
      acc ++ (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], [])).2.2.1
  | [], _, _, _, _ => by simp
  | x :: xs, f, cm, acc, os => by
    simp only [List.foldl_cons, levelStep]
    rw [levelStep_folds sch tape xs _ _ (acc ++ _), levelStep_folds sch tape xs _ _ ([] ++ _)]
    simp

theorem drawCount_laneTurns (m l bits : Nat) : drawCount (laneTurns m l bits) = lanesAt m l := by
  have := lanesAt_pos m l
  rw [laneTurns, drawCount_draw, drawCount_rounds]
  omega

theorem sendCount_laneTurns (m l bits : Nat) : sendCount (laneTurns m l bits) = lanesAt m l - 1 := by
  rw [laneTurns, sendCount_draw, sendCount_rounds]

/-- Level l's coins have the schedule's lengths. -/
def FoldFits (m l : Nat) (fc : FoldCoins E) : Prop :=
  fc.rounds.length = lanesAt m l ∧ fc.samples.length = 2 ∧
    (∀ zb ∈ fc.samples, zb.1.length = (levelAt m (l + 1)).cols + 4) ∧
    fc.query.queries.length = (levelAt m l).queries ∧
    fc.query.alpha.length = Nat.log2 ((levelAt m l).queries - 1) + 1

variable (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  (long : ∀ e, (coin.encode e).length = numberBits) (back : ∀ e, coin.decode (coin.encode e) = some e)

local notation "num" => Format.number coin numberBits

include long back in
/-- **A level below the last**: its lanes, then its close, whose messages read the lanes' front, its samples' coins and
its queries'. -/
theorem level_agree (m l bits : Nat) (sch : List Level) (tape : List Bool) (cm : Committed Digest) (f : Front E)
    (fc fc' : FoldCoins E) (fit : FoldFits m l fc) (fit' : FoldFits m l fc') :
    Agrees (laneTurns m l bits ++ foldTurns m l bits) (foldDraws coin numberBits fc) (foldDraws coin numberBits fc')
      (foldMessages coin numberBits digest digestBits m l (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).2.1)
      (foldMessages coin numberBits digest digestBits m l (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc').2.1) := by
  obtain ⟨rs, ss, ⟨qs, al, qb⟩⟩ := fc
  obtain ⟨rs', ss', ⟨qs', al', qb'⟩⟩ := fc'
  obtain ⟨fr, fs, fz, fq, fa⟩ := fit
  obtain ⟨fr', fs', fz', fq', fa'⟩ := fit'
  dsimp only at fr fs fz fq fa fr' fs' fz' fq' fa'
  match ss, ss', fs, fs' with
  | [(z₀, β₀), (z₁, β₁)], [(z₀', β₀'), (z₁', β₁')], _, _ =>
  have L := lanesAt_pos m l
  simp only [foldLevel_two, foldMessages, foldDraws, tailDraws, queryDraws, List.flatMap_cons, List.flatMap_nil,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.append_nil, List.append_assoc]
  refine agrees_append (by simp [fr, drawCount_laneTurns]) (by simp [fr', drawCount_laneTurns])
    (by simp [Front.length_rounds, fr, sendCount_laneTurns]) (by simp [Front.length_rounds, fr', sendCount_laneTurns])
    ?_ fun e => ?_
  · obtain ⟨n, hn⟩ : ∃ n, lanesAt m l = n + 1 := ⟨lanesAt m l - 1, by omega⟩
    simp only [laneTurns, hn, Nat.add_sub_cancel]
    exact lanes_agree coin numberBits long back true (2 * bits) n f rs rs' (by omega) (by omega)
  obtain rfl := wides_inj coin numberBits long back e
  have z₀l := fz (z₀, β₀) (by simp); have z₀l' := fz' (z₀', β₀') (by simp)
  have z₁l := fz (z₁, β₁) (by simp); have z₁l' := fz' (z₁', β₁') (by simp)
  simp only [foldTurns, closeTurns]
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := count_inj coin numberBits long back z₀l z₀l' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back z₁l z₁l' e
  refine agrees_send rfl (agrees_draw fun e => ?_)
  obtain rfl := number_inj coin numberBits long back e
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back fq fq' e
  refine agrees_draw fun e => ?_
  obtain rfl := count_inj coin numberBits long back fa fa' e
  exact agrees_send rfl (agrees_draw fun _ => agrees_nil _ _ _)

include long back in
/-- **The levels below the last**, n of them from level l on, at the same front and commitment: each level agrees, and
the next starts from the same front and commitment once its coins are the same. With the counts of their draws and
messages. -/
theorem levels_agree (m bits : Nat) (sch : List Level) (tape : List Bool) : ∀ (n : Nat) (fcs fcs' : List (FoldCoins E))
    (l : Nat) (f : Front E) (cm : Committed Digest), fcs.length = n → fcs'.length = n →
    (∀ i (h : i < fcs.length), FoldFits m (l + i) fcs[i]) → (∀ i (h : i < fcs'.length), FoldFits m (l + i) fcs'[i]) →
    let run := fun (fcs : List (FoldCoins E)) =>
      ((((List.range' l n).zip fcs).foldl (levelStep ω node leaf low saltBits unpack sch tape)
        (f, cm, [], [])).2.2.1.zipIdx l).flatMap fun p => foldMessages coin numberBits digest digestBits m p.2 p.1
    let turns := (List.range' l n).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits
    Agrees turns (fcs.flatMap (foldDraws coin numberBits)) (fcs'.flatMap (foldDraws coin numberBits)) (run fcs) (run fcs') ∧
      (fcs.flatMap (foldDraws coin numberBits)).length = drawCount turns ∧ (run fcs).length = sendCount turns
  | 0, [], [], _, _, _, _, _, _, _ => ⟨agrees_nil _ _ _, rfl, rfl⟩
  | n + 1, fc :: fcs, fc' :: fcs', l, f, cm, len, len', fit, fit' => by
    intro run turns
    simp only [List.length_cons, Nat.add_right_cancel_iff] at len len'
    have here : FoldFits m l fc := by
      have := fit 0 (by simp); rwa [List.getElem_cons_zero, Nat.add_zero] at this
    have here' : FoldFits m l fc' := by
      have := fit' 0 (by simp); rwa [List.getElem_cons_zero, Nat.add_zero] at this
    have next : ∀ i (h : i < fcs.length), FoldFits m (l + 1 + i) fcs[i] := fun i h => by
      have := fit (i + 1) (by simp; omega)
      rwa [List.getElem_cons_succ, show l + (i + 1) = l + 1 + i by omega] at this
    have next' : ∀ i (h : i < fcs'.length), FoldFits m (l + 1 + i) fcs'[i] := fun i h => by
      have := fit' (i + 1) (by simp; omega)
      rwa [List.getElem_cons_succ, show l + (i + 1) = l + 1 + i by omega] at this
    have unfold : ∀ (fc : FoldCoins E) (fcs : List (FoldCoins E)), run (fc :: fcs) =
        foldMessages coin numberBits digest digestBits m l
            (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).2.1 ++
          ((((List.range' (l + 1) n).zip fcs).foldl (levelStep ω node leaf low saltBits unpack sch tape)
            ((foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).1.1,
              (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).1.2, [], [])).2.2.1.zipIdx (l + 1)).flatMap
            fun p => foldMessages coin numberBits digest digestBits m p.2 p.1 := fun fc fcs => by
      simp only [run, List.range'_succ, List.zip_cons_cons, List.foldl_cons]
      rw [levelStep_folds]
      simp [levelStep, List.zipIdx_cons]
    have turnsEq : turns = (laneTurns m l bits ++ foldTurns m l bits) ++
        (List.range' (l + 1) n).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits := by
      simp [turns, List.range'_succ]
    obtain ⟨a, d, s⟩ := levels_agree m bits sch tape n fcs fcs' (l + 1)
      (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).1.1
      (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).1.2 len len' next next'
    have lenFold : ∀ fc : FoldCoins E, FoldFits m l fc →
        (foldDraws coin numberBits fc).length = drawCount (laneTurns m l bits ++ foldTurns m l bits) ∧
        (foldMessages coin numberBits digest digestBits m l
          (foldLevel ω node leaf low saltBits unpack sch l tape cm f fc).2.1).length =
            sendCount (laneTurns m l bits ++ foldTurns m l bits) := fun ⟨rs, ss, q⟩ ⟨fr, fs, _⟩ => by
      match ss, fs with
      | [(z₀, β₀), (z₁, β₁)], _ =>
      have := lanesAt_pos m l
      simp only [foldLevel_two, foldMessages, foldDraws, length_tailDraws, drawCount_append, sendCount_append,
        drawCount_laneTurns, sendCount_laneTurns, List.length_append, List.length_map, List.length_take,
        Front.length_rounds, fr]
      simp only [foldTurns, closeTurns, drawCount_send, drawCount_draw, sendCount_send, sendCount_draw,
        show drawCount [] = 0 from rfl, show sendCount [] = 0 from rfl, List.length_cons, List.length_nil]
      simp only [true_and]; omega
    obtain ⟨ld, lm⟩ := lenFold fc here
    obtain ⟨ld', lm'⟩ := lenFold fc' here'
    rw [unfold, unfold, turnsEq]
    refine ⟨agrees_append ld ld' lm lm' (level_agree ω node leaf low saltBits unpack coin numberBits digest digestBits
      long back m l bits sch tape cm f fc fc' here here') fun e => ?_, ?_, ?_⟩
    · have h := Reads.inj (reads_fold coin numberBits long back m l fc here.1 here.2.1 here.2.2.1 here.2.2.2.1
        here.2.2.2.2) (reads_fold coin numberBits long back m l fc' here'.1 here'.2.1 here'.2.2.1 here'.2.2.2.1
        here'.2.2.2.2) (congrArg List.flatten e)
      subst h
      exact a
    · simp only [List.flatMap_cons, List.length_append, drawCount_append, ld, d]
    · simp only [List.length_append, sendCount_append, lm, s]
  | 0, _ :: _, _, _, _, _, len, _, _, _ => by simp at len
  | 0, [], _ :: _, _, _, _, _, len', _, _ => by simp at len'
  | _ + 1, [], _, _, _, _, len, _, _, _ => by simp at len
  | _ + 1, _ :: _, [], _, _, _, _, len', _, _ => by simp at len'

end levels

end Constructions.FlockTyped
