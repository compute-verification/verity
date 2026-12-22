import security.Proofs.Accounting.Compute.Source
import security.Proofs.Replies
import security.Proofs.Period
import security.Proofs.Protocols.SPOT
import security.Proofs.Accounting.Compute.Conditional
import evidence.Examples.Agreement

/-! PoUW in the four-party matrix period, for an arbitrary prover program.
    The declared values are the decoded commitments and formed products.
    The check on the sampled tile, SPOT's sampled step and the located
    outputs of C_P all read this one assignment. -/
set_option autoImplicit false
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix Verity.Properties Verity.Program

/-- Operands and results come from the first message. The formed
    products come from the reply to the salt. -/
def declared (d : Commitments) (formed : Bits (4*16)) : Matrix.Trace := fun g =>
  if h : g.val < 8 then value (inputRoot d ⟨g.val,h⟩)
  else if h' : g.val < 12 then value (word formed ⟨g.val-8,by omega⟩)
  else value (outputRoot d ⟨g.val-12,by omega⟩)

variable (d : Commitments) (formed : Bits (4*16))

theorem declared_source (t i : Fin 4) :
    declared d formed (Matrix.source t i) = byte (operands d (Pearl.inputs t i)) := by
  simp only [declared,Matrix.source,Fin.val_castAdd,(Pearl.inputs t i).isLt,↓reduceDIte]
  rfl

theorem declared_raw (t : Fin 4) : declared d formed (Matrix.raw t) = value (word formed t) := by
  have lt : ¬(Matrix.raw t).val < 8 := by simp [Matrix.raw]
  have inside : (Matrix.raw t).val < 12 := by simp [Matrix.raw]; omega
  simp only [declared,lt,inside,↓reduceDIte]
  congr 2
  exact Fin.ext (by simp [Matrix.raw])

theorem declared_result (t : Fin 4) : declared d formed (Verity.Matrix.result t) = value (outputRoot d t) := by
  have lt : ¬(Verity.Matrix.result t).val < 8 := by simp [Verity.Matrix.result]; omega
  have outside : ¬(Verity.Matrix.result t).val < 12 := by simp [Verity.Matrix.result]
  simp only [declared,lt,outside,↓reduceDIte]
  congr 2
  exact Fin.ext (by simp [Verity.Matrix.result])

theorem unpack_get {n : Nat} {xs : Message} {x : Bits n} (h : unpack n xs = some x) :
    ∃ len : xs.length = n, ∀ b : Fin n, xs[b.val]'(len ▸ b.isLt) = x b := by
  unfold unpack at h
  dsimp only at h
  split at h
  · rename_i size
    cases Option.some.inj h
    exact ⟨by simpa using size,fun _ => rfl⟩
  · contradiction

/-- **What the check refers to.** The verifier's test of the sampled
    tile is local correctness of that tile's two gates in the declared
    circuit, at the salt, on the declared values. -/
theorem tile_checked {xs : List Message} (ok : checkWork batch.positions d xs = true) :
    ∃ (s f a r : Message) (salt : Bits 8) (formed : Bits (4*16)) (q : Bits 2) (i : Fin 4),
      xs = [s,f,a,r] ∧ unpack 8 s = some salt ∧ unpack 64 f = some formed ∧
      unpack 2 a = some q ∧ batch.positions[(first q).val]? = some i ∧
      Matrix.correct salt i (declared d formed) := by
  unfold checkWork at ok
  split at ok <;> try contradiction
  rename_i s f a r
  split at ok <;> try contradiction
  rename_i salt formed i reply eq
  simp only [bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Prod.mk.injEq] at eq
  obtain ⟨_,hs,_,hf,q,hq,_,pick,_,_,rfl,rfl,rfl,rfl⟩ := eq
  refine ⟨s,f,a,r,_,_,q,_,rfl,hs,hf,hq,pick,(check_iff ..).mp ?_⟩
  obtain ⟨words,tile⟩ := Bool.and_eq_true_iff.mp ok
  have same (k : Fin 6) := congrArg (unpack 16)
    (eq_of_beq (List.all_eq_true.mp words k (List.mem_finRange _)))
  simp only [unpack_ofFn,Option.some.injEq] at same
  refine Eq.trans (congrArg _ (funext fun k => ?_)) tile
  rw [Function.comp_apply,Function.comp_apply,← same k]
  revert k
  refine Fin.addCases (m := 4) (n := 2) ?_ ?_ <;> intro k
  · simp only [ports,Fin.addCases_left,declared_source]; rfl
  · simp only [ports,Fin.addCases_right]
    by_cases first : k = 0
    · simp only [first,beq_self_eq_true,↓reduceIte,declared_raw]
    · have other : (k == 0) = false := by simpa using first
      simp only [other,Bool.false_eq_true,↓reduceIte,declared_result]

private theorem four {read : Nat → Option Message} {i j k l : Nat} {s f a r : Message}
    (h : [i,j,k,l].mapM read = some [s,f,a,r]) :
    read i = some s ∧ read j = some f ∧ read k = some a ∧ read l = some r := by
  cases hi : read i <;> cases hj : read j <;> cases hk : read k <;> cases hl : read l <;>
    simp [List.mapM_cons,hi,hj,hk,hl] at h
  simp [h]

/-- **One assignment for every check.** A positive verdict gives one
    table d at round 0 and one tuple of formed products at round 9.
    PoUW's tile i and SPOT's step in tile j hold on the same declared
    values, whichever tiles the two samples choose. Registration pins
    the B operands of that table and the timed memory reads use its store. -/
theorem explained {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true) :
    ∃ m d salt formed i j b mid,
      Program.play direct "P" t.input t.reply = .ok m ∧
      m[0]?.join.bind readCommitments = some d ∧ m[4]?.join.bind (unpack 8) = some salt ∧
      m[9]?.join.bind (unpack 64) = some formed ∧
      (∃ q, m[13]?.join.bind (unpack 2) = some q ∧ batch.positions[(first q).val]? = some i) ∧
      m[2]?.join.bind selected = some j ∧ m[12]?.join = some [b] ∧
      m[7]?.join.bind (unpack 16) = some mid ∧
      (∃ reg, t.input 3 Input.registration = some reg ∧
        Security.Registered reg (fun i : Fin 8 => registeredAt (i.castAdd 8)) (inputRoot d)) ∧
      m[5]?.join.bind readStore = some (operands d) ∧
      let τ := declared d formed
      Matrix.correct salt i τ ∧
      if b then τ (Matrix.source j 1) * τ (Matrix.source j 3) + value mid = τ (Verity.Matrix.result j)
      else τ (Matrix.source j 0) * τ (Matrix.source j 2) = value mid := by
  obtain ⟨m,d,ran,read,⟨ys,frames,step⟩,⟨xs,args,work⟩,_,registered,stored,_⟩ :=
    agreement eval P t yes
  obtain ⟨s,f,a,r,salt,formed,q,i,rfl,hs,hf,hq,pick,tile⟩ := tile_checked d work
  obtain ⟨hs',hf',ha',_⟩ := four args
  obtain ⟨a₁,mid₁,b,u,w,j,mid,rfl,hj,hmid,eq⟩ := sampledStep d ys step
  rw [List.mapM_cons] at frames
  cases h2 : m[2]?.join <;> cases rest : [7,12,15,18].mapM (fun j => m[j]?.join) <;>
    simp [h2,rest] at frames
  obtain ⟨rfl,rfl⟩ := frames
  obtain ⟨h7,h12,_,_⟩ := four rest
  refine ⟨m,d,salt,formed,i,j,b,mid,ran,read,by simp [hs',hs],by simp [hf',hf],
    ⟨q,by simp [ha',hq],pick⟩,by simp [h2,hj],h12,by simp [h7,hmid],registered,stored,tile,?_⟩
  simp only [declared_source,declared_result]
  exact eq

/-- **What reaches C_P.** With a matching replay, every bit of the
    commitments and of the formed products is the value of a located
    output gate of the unrolled prover circuit. The second position
    depends on the lengths of the two earlier replies only. -/
theorem located {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n) (c : Computation Op)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true)
    (known : (observe eval direct "P" "V" 0 P t).actual = some c) :
    ∃ m d formed, Program.play direct "P" t.input t.reply = .ok m ∧
      m[0]?.join.bind readCommitments = some d ∧ m[9]?.join.bind (unpack 64) = some formed ∧
      Materialized c.2 d (fun b => c.1.outputAt (2*b.val + 2)) ∧
      Materialized c.2 formed (fun b => c.1.outputAt (offset direct "P" m 9 + 2*b.val + 2)) := by
  obtain ⟨m,d,_,formed,_,_,_,_,ran,read,salted,sent,_⟩ := explained eval P t yes
  have decided : decision direct "P" "V" 0 = some 36 := by with_unfolding_all rfl
  simp only [observe,decided,ran,Id.run] at known
  obtain ⟨h,path,rfl⟩ := Option.map_eq_some_iff.mp known
  have real : Realizes eval P t.initial t.fresh direct "P" t.input m 37 h := ⟨path,t.reply,ran⟩
  have reply (i : Nat) (deps : List Nat) (k : Nat) (x : Bits k) (decode : Message → Option (Bits k))
      (wire : (direct[i]?).map (fun r => (r.party,r.dependencies)) = some ("P",deps))
      (arrived : ∀ j ∈ deps, j < i ∧ ∃ xs, m[j]?.join = some xs) (before : i < 37)
      (same : ∀ xs, decode xs = unpack k xs) (got : m[i]?.join.bind decode = some x) :
      Materialized (h.2.circuit.evaluate eval h.2.inputs) x
        (fun b => h.2.circuit.outputAt (offset direct "P" m i + 2*b.val + 2)) := by
    obtain ⟨r,atRound,eq⟩ := Option.map_eq_some_iff.mp wire
    obtain ⟨party,needs⟩ := Prod.mk.inj eq
    obtain ⟨xs,here,bits⟩ := Option.bind_eq_some_iff.mp got
    obtain ⟨len,value⟩ := unpack_get ((same xs).symm.trans bits)
    have turn := turn_outgoing direct "P" m atRound party (needs ▸ arrived)
    rw [here] at turn
    intro b
    rw [real.trace,← value b]
    exact real.reply before turn ⟨b.val,len ▸ b.isLt⟩
  refine ⟨m,d,formed,ran,read,sent,?_,
    reply 9 [4] 64 formed (unpack 64) (by with_unfolding_all rfl) ?_ (by decide) (fun _ => rfl) sent⟩
  · have first := reply 0 [] 192 d readCommitments (by with_unfolding_all rfl) (by simp)
      (by decide) (fun _ => rfl) read
    simpa only [offset,List.take_zero,List.flatMap_nil,List.length_nil,Nat.zero_add] using first
  · intro j mem
    obtain ⟨xs,here,_⟩ := Option.bind_eq_some_iff.mp salted
    cases List.mem_singleton.mp mem
    exact ⟨by decide,xs,here⟩

/-- **When the values are fixed.** Two accepted, replayed runs of one
    program from the same initial inputs. If the stage-one challenge, the
    salt and P's fresh inputs through round 9 agree, so do the commitments
    and the formed products. The tile sample at round 13 cannot change
    which tiles are incorrect. -/
theorem fixed_before_sample {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t t' : RunInputs Input n) (c c' : Computation Op)
    (yes : (observe eval direct "P" "V" 0 P t).verdict = some true)
    (known : (observe eval direct "P" "V" 0 P t).actual = some c)
    (known' : (observe eval direct "P" "V" 0 P t').actual = some c')
    (initial : t.initial = t'.initial) (fresh : ∀ k, k ≤ 9 → t.fresh k = t'.fresh k)
    {m m' : Rounds.History}
    (ran : Program.play direct "P" t.input t.reply = .ok m)
    (ran' : Program.play direct "P" t'.input t'.reply = .ok m')
    (challenge : m[2]?.join = m'[2]?.join) (salt : m[4]?.join = m'[4]?.join) :
    m[0]?.join = m'[0]?.join ∧ m[9]?.join = m'[9]?.join := by
  have decided : decision direct "P" "V" 0 = some 36 := by with_unfolding_all rfl
  simp only [observe,decided,ran,ran',Id.run] at known known'
  obtain ⟨h,path,_⟩ := Option.map_eq_some_iff.mp known
  obtain ⟨h',path',_⟩ := Option.map_eq_some_iff.mp known'
  have real : Realizes eval P t.initial t.fresh direct "P" t.input m 37 h := ⟨path,t.reply,ran⟩
  have real' : Realizes eval P t.initial t'.fresh direct "P" t'.input m' 37 h' :=
    ⟨initial ▸ path',t'.reply,ran'⟩
  have pins : ∀ k : Fin 10, (direct[k.val]?).all (fun r =>
      r.party != "P" || r.dependencies.all fun j => j == 2 || j == 4) = true := by
    with_unfolding_all decide
  have took := real.fixed real' (i := 9) (by decide) (by decide) fun k le =>
    ⟨fresh k le,turn_congr direct "P" fun r atRound mine j mem => by
      have pin := pins ⟨k,by omega⟩
      simp only [atRound,Option.all_some,mine,bne_self_eq_false,Bool.false_or,
        List.all_eq_true,Bool.or_eq_true,beq_iff_eq] at pin
      rcases pin j mem with rfl | rfl
      · exact challenge
      · exact salt⟩
  obtain ⟨m₁,_,_,_,_,_,_,_,again,_,salted,_⟩ := explained eval P t yes
  cases Except.ok.inj (again.symm.trans ran)
  obtain ⟨xs,here,_⟩ := Option.bind_eq_some_iff.mp salted
  have reply (i : Nat) (deps : List Nat) (lt : i < 10)
      (wire : (direct[i]?).map (fun r => (r.party,r.dependencies)) = some ("P",deps))
      (arrived : ∀ j ∈ deps, j < i ∧ (∃ xs, m[j]?.join = some xs) ∧ ∃ xs, m'[j]?.join = some xs) :
      m[i]?.join = m'[i]?.join := by
    obtain ⟨r,atRound,eq⟩ := Option.map_eq_some_iff.mp wire
    obtain ⟨party,needs⟩ := Prod.mk.inj eq
    have out := turn_outgoing direct "P" m atRound party
      (needs ▸ fun j mem => ⟨(arrived j mem).1,(arrived j mem).2.1⟩)
    have out' := turn_outgoing direct "P" m' atRound party
      (needs ▸ fun j mem => ⟨(arrived j mem).1,(arrived j mem).2.2⟩)
    have turn : (turns direct "P" m)[i]? = (turns direct "P" m')[i]? := by
      have at_i := congrArg (·[i]?) took
      simpa only [List.getElem?_take_of_lt lt] using at_i
    rw [turn] at out
    have framed := Option.some.inj (out.symm.trans out')
    exact (frame_unique (s := []) (t := []) (by rw [List.append_nil,List.append_nil,framed])).1
  refine ⟨reply 0 [] (by decide) (by with_unfolding_all rfl) (by simp),
    reply 9 [4] (by decide) (by with_unfolding_all rfl) fun j mem => ?_⟩
  cases List.mem_singleton.mp mem
  exact ⟨by decide,⟨xs,here⟩,⟨xs,salt ▸ here⟩⟩

/-- A positive verdict that a replay of P explains. -/
def Explained {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs Input n) : Prop :=
  (observe eval direct "P" "V" 0 P t).verdict = some true ∧
    ∃ c, (observe eval direct "P" "V" 0 P t).actual = some c

/-- Tile i fails its two equations on the declared values of this run. -/
def Incorrect {n : Nat} (t : RunInputs Input n) (i : Fin 4) : Prop :=
  ∃ m d salt formed, Program.play direct "P" t.input t.reply = .ok m ∧
    m[0]?.join.bind readCommitments = some d ∧ m[4]?.join.bind (unpack 8) = some salt ∧
    m[9]?.join.bind (unpack 64) = some formed ∧ ¬Matrix.correct salt i (declared d formed)

/-- **Sampling.** Hold the program, its initial inputs, its fresh inputs
    through round 9, the stage-one challenge and the salt fixed, and
    count the four tile samples. A positive, replayed verdict with any
    incorrect tile occurs on at most three of them. A positive verdict
    without a replay is outside this count. -/
theorem tile_sampling {n : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) {H : Type} (histories : List H) (inputs : H × Fin 4 → RunInputs Input n)
    (early : ∀ h r r', (inputs (h,r)).initial = (inputs (h,r')).initial ∧
      (∀ k, k ≤ 9 → (inputs (h,r)).fresh k = (inputs (h,r')).fresh k) ∧
      (inputs (h,r)).input 2 Input.stageOne = (inputs (h,r')).input 2 Input.stageOne ∧
      (inputs (h,r)).input 4 Input.salt = (inputs (h,r')).input 4 Input.salt)
    (sample : ∀ h r, (inputs (h,r)).input 13 Input.tile = some (List.ofFn (sampleBits r))) :
    hits (histories.flatMap fun h => (List.finRange 4).map (Prod.mk h))
      (fun w => Explained eval P (inputs w) ∧ ∃ i, Incorrect (inputs w) i) ≤
      histories.length * 3 := by
  let one := fun w : H × Fin 4 => Explained eval P (inputs w)
  let M := fun (w : H × Fin 4) (i : Fin 4) => ∃ r, one (w.1,r) ∧ Incorrect (inputs (w.1,r)) i
  have coin (t : RunInputs Input n) {m : Rounds.History}
      (ran : Program.play direct "P" t.input t.reply = .ok m) (i : Nat) (ids : List Nat)
      (req : Input "V" Message) (wire : direct[i]? = some (challenge "V" ids req))
      {x : Message} (sent : m[i]?.join = some x) : t.input i req = some x := by
    obtain ⟨y,got,_,_,eq⟩ := supplied t ran (by decide : ("V" : Party) ≠ "P") wire sent
    rw [got]
    exact eq
  refine Nat.le_trans (hits.mono _ fun w bad => ⟨bad.1,bad.2.elim fun i hi => ⟨i,w.2,bad.1,hi⟩⟩)
    (Security.sampling histories (List.finRange 4) M one (fun w (_ : Unit) => w.2) 3
      (fun u v eq => by simp only [M,eq]) ?_ ?_)
  · rintro ⟨h,r⟩ ⟨yes,c,known⟩ _ ⟨r₀,⟨yes₀,c₀,known₀⟩,m₀,d₀,salt₀,formed₀,ran₀,read₀,hs₀,hf₀,bad⟩
    obtain ⟨m,d,salt,formed,i,_,_,_,ran,read,hs,hf,⟨q,hq,pick⟩,hj,_,_,_,_,tile,_⟩ :=
      explained eval P (inputs (h,r)) yes
    obtain ⟨m₁,_,_,_,_,_,_,_,again,_,_,_,_,hj₀,_⟩ := explained eval P (inputs (h,r₀)) yes₀
    cases Except.ok.inj (again.symm.trans ran₀)
    obtain ⟨x2,at2,_⟩ := Option.bind_eq_some_iff.mp hj
    obtain ⟨y2,at2₀,_⟩ := Option.bind_eq_some_iff.mp hj₀
    obtain ⟨x4,at4,_⟩ := Option.bind_eq_some_iff.mp hs
    obtain ⟨y4,at4₀,_⟩ := Option.bind_eq_some_iff.mp hs₀
    obtain ⟨x13,at13,bits13⟩ := Option.bind_eq_some_iff.mp hq
    obtain ⟨initial,fresh,stageOne,salted⟩ := early h r r₀
    have c2 := coin _ ran 2 [0] .stageOne (by with_unfolding_all rfl) at2
    have c2₀ := coin _ ran₀ 2 [0] .stageOne (by with_unfolding_all rfl) at2₀
    have c4 := coin _ ran 4 [0] .salt (by with_unfolding_all rfl) at4
    have c4₀ := coin _ ran₀ 4 [0] .salt (by with_unfolding_all rfl) at4₀
    have c13 := coin _ ran 13 [9] .tile (by with_unfolding_all rfl) at13
    have same2 : m[2]?.join = m₀[2]?.join := by
      rw [at2,at2₀,← c2,← c2₀,stageOne]
    have same4 : m[4]?.join = m₀[4]?.join := by
      rw [at4,at4₀,← c4,← c4₀,salted]
    obtain ⟨same0,same9⟩ := fixed_before_sample eval P (inputs (h,r)) (inputs (h,r₀)) c c₀ yes
      known known₀ initial fresh ran ran₀ same2 same4
    rw [same0] at read
    rw [same4] at hs
    rw [same9] at hf
    cases Option.some.inj (read.symm.trans read₀)
    cases Option.some.inj (hs.symm.trans hs₀)
    cases Option.some.inj (hf.symm.trans hf₀)
    have drawn : q = sampleBits r := by
      rw [sample h r] at c13
      cases Option.some.inj c13
      rw [unpack_ofFn] at bits13
      exact (Option.some.inj bits13).symm
    have chosen : i = r := by
      rw [drawn,sampledIndex] at pick
      simpa [batch] using pick.symm
    exact bad (chosen ▸ tile)
  · intro h bad ⟨b,hb⟩
    refine Nat.le_trans (hits.mono _ (b := fun r => r ≠ b) fun r clean eq => clean () (eq ▸ hb)) ?_
    rw [hits.count _ (fun r => r != b) (by intro r; simp)]
    clear hb
    revert b
    decide

/-- **Credit.** A family E of realized runs of one branch-free program
    that receives and sends in one pattern. For each listed tile take
    the low bit of its formed word. If those bits separate from the
    inputs delivered before gate `cut` and from those delivered after,
    and pairwise from each other, then supplying them replaces one
    computed gate of C_P per tile throughout E. A verdict gives none of
    these premises. -/
theorem credit {n k : Nat} {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) {W : Type} (E : W → Prop) (w₀ : W) (first : E w₀)
    (t : W → RunInputs Input n) (m : W → Rounds.History) (h : W → Program.History Op k)
    (formed : W → Bits (4*16))
    (real : ∀ w, E w → Realizes eval P (t w).initial (t w).fresh direct "P" (t w).input
      (m w) 37 ⟨k,h w⟩)
    (salted : ∀ w, E w → ∃ xs, (m w)[4]?.join = some xs)
    (sent : ∀ w, E w → (m w)[9]?.join = some (List.ofFn (formed w)))
    (straight : P.straight)
    (pattern : ∀ w, E w →
      (events ((turns direct "P" (m w)).take 37) (t w).fresh).map Event.shape =
        (events ((turns direct "P" (m w₀)).take 37) (t w₀).fresh).map Event.shape ∧
      offset direct "P" (m w) 9 = offset direct "P" (m w₀) 9)
    (tiles : List (Fin 4)) (cut : Nat)
    (later : ∀ i ∈ tiles, ∃ a b, E a ∧ E b ∧
      formed a ⟨16*i.val,by omega⟩ ≠ formed b ⟨16*i.val,by omega⟩ ∧
      ∀ g, (h w₀).circuit.computed g = false → g.val < cut → (h a).value g = (h b).value g)
    (earlier : ∀ i ∈ tiles, ∃ a b, E a ∧ E b ∧
      formed a ⟨16*i.val,by omega⟩ ≠ formed b ⟨16*i.val,by omega⟩ ∧
      ∀ g, (h w₀).circuit.computed g = false → ¬g.val < cut → (h a).value g = (h b).value g)
    (distinct : DistinctOn E (fun w (i : Fin 4) => formed w ⟨16*i.val,by omega⟩) tiles) :
    (given (h w₀).circuit (fun w => (h w).value)
        (fun w (i : Fin 4) => formed w ⟨16*i.val,by omega⟩) tiles)
      ⟶[eval, E, ((h w₀).circuit.computedGates.length - tiles.length)] (fun w => (h w).value) := by
  let low := fun w (i : Fin 4) => formed w ⟨16*i.val,by omega⟩
  have unrolled (w : W) (hw : E w) : (h w).gate = (h w₀).gate ∧ (h w).outputs = (h w₀).outputs :=
    (real w hw).unrolled straight (real w₀ first) (pattern w hw).1
  have wire : (direct[9]?).map (fun r => (r.party,r.dependencies)) = some ("P",[4]) := by
    with_unfolding_all rfl
  obtain ⟨r,atRound,eq⟩ := Option.map_eq_some_iff.mp wire
  obtain ⟨party,needs⟩ := Prod.mk.inj eq
  have turn (w : W) (hw : E w) : ((turns direct "P" (m w))[9]?).map Turn.outgoing =
      some (frame (some (List.ofFn (formed w)))) := by
    rw [← sent w hw]
    refine turn_outgoing direct "P" (m w) atRound party (needs ▸ fun j mem => ?_)
    cases List.mem_singleton.mp mem
    exact ⟨by decide,salted w hw⟩
  have located : Matches E (fun w => (h w).value) (fun w => formed w)
      (fun _ => True) (fun _ => True) :=
    replies_match ⟨w₀,first⟩ real (by decide) formed turn fun u w hu hw =>
      ⟨(unrolled u hu).2.trans (unrolled w hw).2.symm,
        (pattern u hu).2.trans (pattern w hw).2.symm⟩
  have computed : Matches E (fun w => (h w).value) low (· ∈ (h w₀).circuit.computedGates) (· ∈ tiles) := by
    have sided := (located.project (fun i : Fin 4 => (⟨16*i.val,by omega⟩ : Fin (4*16)))
      (target := low) (keep := (· ∈ tiles)) (fun _ _ => trivial)
      (fun _ _ _ _ => rfl)).computed_of_sides (C := (h w₀).circuit) (fun g => g.val < cut) later earlier
    intro i hi
    obtain ⟨g,op,eq⟩ := sided i hi
    exact ⟨g,List.mem_filter.mpr ⟨List.mem_finRange g,op⟩,eq⟩
  have valid (w : W) (hw : E w) (g : Fin k) : (h w₀).circuit.correctAt eval (h w).value g := by
    have same {x y : Σ k, Program.History Op k} (eq : x = y) (ok : x.2.Valid eval) : y.2.Valid eval := eq ▸ ok
    obtain ⟨⟨q,_,eq⟩,_⟩ := (real w hw).path
    have ok : (h w).Valid eval := same eq q.valid
    have gates : (h w).circuit.correctAt eval (h w).value g =
        (h w₀).circuit.correctAt eval (h w).value g := by
      simp only [CircuitDescription.correctAt,History.circuit]
      rw [(unrolled w hw).1]
      cases (h w₀).gate g <;> rfl
    exact gates ▸ ok g
  obtain ⟨r,used,unique,inside,ok⟩ := PoUW.joint (h w₀).circuit eval E (fun w => (h w).value) low valid
    (h w₀).circuit.computedGates tiles computed distinct
  have cost := PoUW.charge (h w₀).circuit (h w₀).circuit.computedGates ((List.nodup_finRange _).filter _) r unique inside
  have length := congrArg List.length used
  rw [List.length_map] at length
  exact rebuild_trace eval (h w₀).circuit E _ low tiles r used (by omega) ok

/-- The low bit of each honest formed product on the reference operands. -/
def formedLow (salt : Bits 8) (i : Fin 4) : Bool := bits (Pearl.honest salt (byte ∘ data) i).1 0

/-- **Which inputs vary.** With the operands held fixed, the salt alone
    separates the four formed products. It does not separate the four
    results, whose low bits are equal on these operands at every salt. -/
theorem salt_separates : DistinctOn (fun _ : Bits 8 => True) formedLow batch.positions := by
  have sep : ∀ i j : Fin 4, i ≠ j →
      let salt : Bits 8 := fun k => if i.val/2 = j.val/2 then k == 2 else k == 0
      formedLow salt i ≠ formedLow salt j := by decide +kernel
  have nodup : batch.positions.Nodup := List.nodup_finRange _
  exact List.Pairwise.imp (fun {i j} h => ⟨_,trivial,sep i j h⟩) nodup

end Rounds.Examples.Matrix
