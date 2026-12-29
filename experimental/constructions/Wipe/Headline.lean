import constructions.Wipe.Complete
import constructions.Wipe.Count
import constructions.Common.Break

/-! The headline: over runs of Core's graph, those in which the wipe is accepted and the server
    recovers a prior content of at least as many bits as that run's accept publishes. A COUNT. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution Constructions.Common

variable {Z K : Type} (V : Device Z K)

/-- The reads that all land among g of N labels, g the labels a ratio r leaves out, are a share at
    most 2^-129 of the reads, when the ratio samples. -/
theorem sampled_share {r k N : Nat} (pos : 0 < r) (ok : samples r k = true) :
    (N - (N + r - 1) / r)^k * 2^129 ≤ N^k := by
  have ok : (r-1)^k * 2^129 ≤ r^k := of_decide_eq_true ok
  have cover : N ≤ (N + r - 1) / r * r := by
    have := Nat.div_add_mod (N + r - 1) r
    have := Nat.mod_lt (N + r - 1) pos
    rw [Nat.mul_comm] ; omega
  have step : (N - (N + r - 1) / r) * r ≤ N * (r-1) := by
    rw [Nat.sub_mul,Nat.mul_sub,Nat.mul_one]; omega
  refine Nat.le_of_mul_le_mul_right ?_ (Nat.pow_pos pos (n := k))
  calc (N - (N + r - 1) / r)^k * 2^129 * r^k = ((N - (N + r - 1) / r) * r)^k * 2^129 := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ (N * (r-1))^k * 2^129 := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left step k)
    _ = N^k * ((r-1)^k * 2^129) := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ N^k * r^k := Nat.mul_le_mul_left _ ok

private theorem gather (a b c d e X : Nat) :
    2^a * (X * (2^b * (2^c * 2^d))) * 2^e = X * 2^(a + (b + (c + d)) + e) := by
  rw [Nat.pow_add 2 _ e,Nat.pow_add 2 a,Nat.pow_add 2 b,Nat.pow_add 2 c]; ac_rfl

/-- What an accept with the count e publishes is certified only as `counted_certifies` says. -/
theorem published_certified {P : Params} {e : Option Nat} {f : Nat} (h : published P e = ⟨true, f⟩) :
    P.counted = true ∧ 0 < P.ratio ∧ 0 < P.reads ∧ samples P.ratio P.reads = true ∧ ∃ n, e = some n ∧ f = threshold P + n := by
  unfold published at h
  split at h
  · rename_i n counted
    split at h
    · rename_i all
      simp only [Bool.and_eq_true,decide_eq_true_eq] at all
      exact ⟨counted,all.1.1,all.1.2,all.2,n,rfl,by injection h with _ h; exact h.symm⟩
    · injection h with h; cases h
  · injection h with h; cases h

/-- **The hardware bound**: the states the server can be in when the fill ends, having sent out e bits,
    are at most 2^(declared memory + e). -/
def Device.Fits (P : Params) : Prop :=
  ∃ kept : Nat → List K, (∀ z L, V.fill z L ∈ kept (V.sent (V.fill z L))) ∧
    ∀ e, (kept e).length ≤ 2^(memoryBits P + e)

/-- **The wipe fails**, on a prior content z that is one of `size`, a table of labels and k reads: every
    read is answered with its label and z is recovered, and an accept with the server's own count of the
    bits it sent out certifies at most log2 `size` bits. It is a test: run the server once and compare. -/
def Device.Survives (P : Params) (size : Nat) (z : Z) (L : List Message) (c : List Nat) : Prop :=
  (∃ f, published P (some (V.sent (V.fill z L))) = ⟨true, f⟩ ∧ 2^f ≤ size) ∧ V.Accepted z L c ∧ V.Keeps z L c

/-- The states of a server that has sent out at most E bits. -/
private theorem merged (kept : Nat → List K) (m : Nat) (room : ∀ e, (kept e).length ≤ 2^(m + e)) :
    ∀ E, ((List.range E).flatMap kept).length < 2^(m + E)
  | 0 => by simpa using Nat.two_pow_pos m
  | E+1 => by
    have := merged kept m room E
    have := room E
    rw [List.range_succ,List.flatMap_append,List.length_append,← Nat.add_assoc,Nat.pow_succ]
    simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil]
    omega

/-- **The erasure share.** COUNT over the executions (z, c, L), each uniform; no assumption but the
    hardware bound. The wipe fails (`Survives`) in a share at most 2^-128 of them, each execution with
    the count of the bits the server sent out in it. -/
theorem erasure_share (P : Params) (zs : List Z) (unique : zs.Nodup) (fits : V.Fits P) :
    hits (runs zs P.labels P.reads P.bits) (fun w => V.Survives P zs.length w.1.1 w.2 w.1.2) * 2^128 ≤
      (runs zs P.labels P.reads P.bits).length := by
  by_cases some_ : ∃ e f, published P (some e) = ⟨true, f⟩ ∧ 2^f ≤ zs.length
  case neg =>
    rw [hits.zero _ fun w _ e => some_ ⟨_,e.1⟩,Nat.zero_mul]; exact Nat.zero_le _
  obtain ⟨e0,f0,certified,large0⟩ := some_
  obtain ⟨-,pos,reads,sampled,_,he,rfl⟩ := published_certified certified
  cases he
  have some1 : zs.length ≠ 0 := fun h => by have := Nat.two_pow_pos (threshold P + e0); omega
  have top := (Nat.le_log2 some1).mpr large0
  obtain ⟨e,he⟩ : ∃ e, Nat.log2 zs.length = threshold P + e := ⟨Nat.log2 zs.length - threshold P,by omega⟩
  have large : 2^(threshold P + e) ≤ zs.length := (Nat.le_log2 some1).mp (by omega)
  obtain ⟨each,holds,few⟩ := fits
  have total := merged each (memoryBits P) few (e+1)
  generalize hk : (List.range (e+1)).flatMap each = kept at total
  refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono _ (b := fun w => V.fill w.1.1 w.2 ∈ kept ∧
    V.Accepted w.1.1 w.2 w.1.2 ∧ V.Keeps w.1.1 w.2 w.1.2) fun w s => ?_)) ?_
  · obtain ⟨⟨f,pub,le⟩,acc,keeps⟩ := s
    obtain ⟨-,-,-,-,n,hn,rfl⟩ := published_certified pub
    cases hn
    have := (Nat.le_log2 some1).mpr le
    exact ⟨hk ▸ List.mem_flatMap.mpr ⟨_,List.mem_range.mpr (by omega),holds _ _⟩,acc,keeps⟩
  rcases Nat.eq_zero_or_pos P.labels with none | labels
  · have : runs zs P.labels P.reads P.bits = [] := List.eq_nil_of_length_eq_zero (by
      rw [length_runs,none,Nat.zero_pow reads]; simp)
    rw [this]; simp [hits]
  have count := erasure_count V zs unique kept P.labels P.reads P.bits (P.labels - (P.labels + P.ratio - 1) / P.ratio)
  have share := sampled_share (N := P.labels) pos sampled
  have ceil : 1 ≤ (P.labels + P.ratio - 1) / P.ratio ∧ (P.labels + P.ratio - 1) / P.ratio ≤ P.labels := by
    refine ⟨(Nat.le_div_iff_mul_le pos).mpr (by omega),(Nat.div_le_iff_le_mul_add_pred pos).mpr ?_⟩
    have := Nat.mul_le_mul_left P.ratio labels
    have : (P.labels - 1) * (P.ratio - 1) + P.labels + P.ratio = P.ratio * P.labels + 1 := by
      obtain ⟨a,ea⟩ : ∃ a, P.labels = a+1 := ⟨P.labels - 1,by omega⟩
      obtain ⟨c,ec⟩ : ∃ c, P.ratio = c+1 := ⟨P.ratio - 1,by omega⟩
      rw [ea,ec]; simp only [Nat.add_sub_cancel]; grind
    omega
  have left : P.labels - (P.labels - (P.labels + P.ratio - 1) / P.ratio + 1) = (P.labels + P.ratio - 1) / P.ratio - 1 := by
    omega
  rw [left] at count
  have large : 2^(P.bits * ((P.labels + P.ratio - 1) / P.ratio - 1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e) ≤
      zs.length := large
  generalize (P.labels + P.ratio - 1) / P.ratio = m at count share large
  rw [length_runs]
  have first : zs.length * ((2^P.bits)^P.labels * (P.labels - m)^P.reads) * 2^129 ≤
      zs.length * (P.labels^P.reads * (2^P.bits)^P.labels) := by
    calc _ = zs.length * ((2^P.bits)^P.labels * ((P.labels - m)^P.reads * 2^129)) := by ac_rfl
      _ ≤ zs.length * ((2^P.bits)^P.labels * P.labels^P.reads) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ share)
      _ = _ := by ac_rfl
  have second : P.reads * (P.labels^P.reads * (2^(P.labels-1) * (kept.length * (2^P.bits)^(m-1)))) * 2^129 ≤
      zs.length * (P.labels^P.reads * (2^P.bits)^P.labels) := by
    have half : 2^(P.labels-1) * (kept.length * (2^P.bits)^(m-1)) ≤ 2^P.labels * (2^(memoryBits P + e) * (2^P.bits)^(m-1)) := by
      rw [← Nat.mul_assoc,← Nat.mul_assoc]
      refine Nat.mul_le_mul_right _ (Nat.le_trans (Nat.mul_le_mul_left _ (Nat.le_of_lt total)) (Nat.le_of_eq ?_))
      rw [← Nat.pow_add,← Nat.pow_add]
      congr 1; omega
    calc _ ≤ 2^(Nat.log2 P.reads + 1) * (P.labels^P.reads * (2^P.labels * (2^(memoryBits P + e) * (2^P.bits)^(m-1)))) * 2^129 :=
          Nat.mul_le_mul_right _ (Nat.mul_le_mul (Nat.le_of_lt Nat.lt_log2_self) (Nat.mul_le_mul_left _ half))
      _ = 2^(P.bits * (m-1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e) *
            (P.labels^P.reads * (2^P.bits)^P.labels) := by
          rw [← Nat.pow_mul,← Nat.pow_mul]
          have exponent : P.bits * (m-1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e + P.bits * P.labels =
              Nat.log2 P.reads + 1 + (P.labels + (memoryBits P + e + P.bits * (m-1))) + 129 := by
            rw [memoryBits,Nat.mul_comm P.labels]; omega
          rw [gather,← exponent,Nat.pow_add 2 _ (P.bits * P.labels)]; ac_rfl
      _ ≤ _ := Nat.mul_le_mul_right _ large
  have both := Nat.mul_le_mul_right (2^129) count
  rw [Nat.add_mul] at both
  rw [show (2:Nat)^129 = 2 * 2^128 from Nat.pow_succ'] at both first second
  generalize (2:Nat)^128 = u at both first second ⊢
  have double : ∀ x, x * (2 * u) = 2 * (x * u) := fun x => Nat.mul_left_comm ..
  rw [double] at first second
  rw [double,double,double] at both
  omega

/-! The two primitives, each with its error. -/

/-- **One test tells `real` from `ideal` by at most num/den**, its other inputs uniform over `others`: the
    pairs with a real one it passes are at most, as a share, those with an ideal one, and num/den. COUNT. -/
def TellsWithin {A B : Type} (others : List B) (real ideal : List A) (test : B → A → Prop) (num den : Nat) : Prop :=
  hits (product others real) (fun w => test w.1 w.2) * ideal.length * den ≤
    hits (product others ideal) (fun w => test w.1 w.2) * real.length * den +
      num * (others.length * real.length * ideal.length)

/-- Real ones drawn as the ideal ones are: every test tells them by 0. -/
theorem within_drawn {A B : Type} (others : List B) (xs : List A) (test : B → A → Prop) (den : Nat) :
    TellsWithin others xs xs test 0 den := Nat.le_add_right _ _

/-- The labels a secret names, and the reads the coins name. -/
def Scheme.table (S : Scheme) (P : Params) (secret : Message) : List Message := (List.range P.labels).map (S.label secret)
def Scheme.addresses (S : Scheme) (P : Params) (coins : Message) : List Nat := (List.range P.reads).map (S.index coins P.labels)

/-- **The labels' error is at most num/den**: of the test that runs this server on a prior content and coins of
    its own and passes when the wipe fails, in telling the N labels of a secret of `secrets` from a uniform table. -/
def LabelsWithin (S : Scheme) (P : Params) (zs : List Z) (secrets coins : List Message) (num den : Nat) : Prop :=
  TellsWithin (product zs coins) (secrets.map (S.table P)) (labelings P.labels P.bits)
    (fun o L => V.Survives P zs.length o.1 L (S.addresses P o.2)) num den

/-- **The reads' error is at most num/den**: of the test that runs this server on a prior content and a uniform
    table of its own and passes when the wipe fails, in telling the k reads of coins of `coins` from uniform reads.
    It is at most their statistical distance, and 0 when they are drawn. -/
def ReadsWithin (S : Scheme) (P : Params) (zs : List Z) (coins : List Message) (num den : Nat) : Prop :=
  TellsWithin (product zs (labelings P.labels P.bits)) (coins.map (S.addresses P)) (seqs (List.range P.labels) P.reads)
    (fun o c => V.Survives P zs.length o.1 o.2 c) num den

/-- Labels of `bits` bits, and reads among the labels, below 2^64. -/
structure Scheme.Shaped (S : Scheme) (P : Params) (secrets coins : List Message) : Prop where
  width : ∀ secret ∈ secrets, ∀ i, (S.label secret i).length = P.bits
  inside : ∀ c ∈ coins, ∀ j < P.reads, S.index c P.labels j < min P.labels (2^64)

theorem length_pairs {A B : Type} (xs : List A) (ys : List B) : (product xs ys).length = xs.length * ys.length :=
  length_product Prod.mk ys xs

theorem hits_turned {A B : Type} (xs : List A) (ys : List B) (E : A → B → Prop) :
    hits (product xs ys) (fun w => E w.1 w.2) = hits (product ys xs) (fun w => E w.2 w.1) :=
  (hits.rows xs ys fun w => E w.1 w.2).trans (hits.columns ys xs fun w => E w.2 w.1).symm

theorem hits_third {A B C D : Type} (xs : List A) (ys : List B) (ws : List C) (f : B → D) (E : A → D → C → Prop) :
    hits (product (product xs ys) ws) (fun w => E w.1.1 (f w.1.2) w.2) =
      hits (product (product xs ws) (ys.map f)) (fun w => E w.1.1 w.2 w.1.2) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have split : ∀ {F G : Type} (us : List F) (vs : List G), product (product (x :: xs) us) vs =
        (product us vs).map (fun p => ((x,p.1),p.2)) ++ product (product xs us) vs := by
      intro F G us vs
      simp [product,List.map_flatMap,List.flatMap_map,Function.comp_def]
    rw [split,split,hits_append,hits_append,ih,hits_map,hits_map,hits_turned ys ws fun y w => E x (f y) w]
    have mapped : product ws (ys.map f) = (product ws ys).map fun p => (p.1,f p.2) := by
      simp [product,List.map_flatMap,Function.comp_def]
    rw [mapped,hits_map]

/-- Two replacements one after the other, each at its error, and the count when both are made. -/
private theorem hybrids {a b c z s r t q l m den u : Nat} (pos : 0 < t * q)
    (one : a * t * den ≤ b * s * den + l * (z * r * s * t)) (two : b * q * den ≤ c * r * den + m * (z * t * r * q))
    (ideal : c * u ≤ z * t * q) : a * (u * den) ≤ (den + u * (l + m)) * (z * s * r) := by
  refine Nat.le_of_mul_le_mul_right ?_ pos
  calc a * (u * den) * (t * q) = (a * t * den) * (u * q) := by ac_rfl
    _ ≤ (b * s * den + l * (z * r * s * t)) * (u * q) := Nat.mul_le_mul_right _ one
    _ = (b * q * den) * (s * u) + l * (z * r * s * t) * (u * q) := by rw [Nat.add_mul]; ac_rfl
    _ ≤ (c * r * den + m * (z * t * r * q)) * (s * u) + l * (z * r * s * t) * (u * q) :=
        Nat.add_le_add_right (Nat.mul_le_mul_right _ two) _
    _ = (c * u) * (r * den * s) + (m * (z * t * r * q) * (s * u) + l * (z * r * s * t) * (u * q)) := by
        rw [Nat.add_mul,Nat.add_assoc]; ac_rfl
    _ ≤ (z * t * q) * (r * den * s) + (m * (z * t * r * q) * (s * u) + l * (z * r * s * t) * (u * q)) :=
        Nat.add_le_add_right (Nat.mul_le_mul_right _ ideal) _
    _ = (den + u * (l + m)) * (z * s * r) * (t * q) := by grind

/-- **The count each run reads is the device's.** ONE execution, any prover: in an accepted counted run the
    count the verifier's check reads is the one the network attester reported, when it is below 2^64. It
    reaches the check on the network attester's own message, which no turn of the prover's touches. -/
theorem reported_count (σ : Strategy) (S : Scheme) (P : Params) (d : Attesters) (session : Message)
    (ok : verdict S P σ PROVER d session = some [true]) (counted : P.counted = true) (small : d.egress < 2^64) :
    reported σ S P d session = some d.egress := by
  obtain ⟨xs,reads,-⟩ := accepted _ _ _ _ _ ok
  rw [reported,reads,Option.bind_some]
  have eq := verdict_wires σ S P d session reads
  simp only [closing,counted,verdictWires,shift,List.foldl_cons,List.foldl_nil,said_lineTurn,
    List.append_assoc,List.cons_append,List.nil_append,List.map_cons,List.map_nil,↓reduceIte,Nat.reduceAdd] at eq
  have len : xs.length = 6 := by simpa using (congrArg List.length eq).symm
  rcases xs with _ | ⟨x1,_ | ⟨x2,_ | ⟨x3,_ | ⟨x4,_ | ⟨x5,_ | ⟨c,_ | ⟨x7,xs⟩⟩⟩⟩⟩⟩⟩ <;> simp at len
  simp only [List.map_cons,List.map_nil,List.cons.injEq,and_true] at eq
  obtain ⟨-,-,-,-,-,h⟩ := eq
  rw [pick_suffix _ _ _ 1 (by simp)] at h
  simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
    List.getElem?_cons_zero,Option.join_some] at h
  rw [reply_other _ _ _ _ _ _ (by rfl)] at h
  obtain ⟨zs,-,h⟩ := Option.bind_eq_some_iff.mp h
  have h : some (word 64 d.egress ++ zs.headD []) = some c := h
  cases h
  simp [egress,take_word,unword_word small]

/-- The devices of one run: the memory attester's secret and coins as drawn, the rest as given. -/
def Attesters.drawn (d : Attesters) (secret coins : Message) : Attesters := {d with secret := secret, coins := coins}

/-- **A wipe is accepted and yet the prior content is kept**, in the run of Core's graph with the devices
    d against the server with prior content z, one of `size`: the run is accepted; with the count its
    verifier read (`reported`), the accept publishes a certified bound of at most log2 `size` bits; and
    after its reads the server recovers z. -/
def Device.Kept (S : Scheme) (P : Params) (session : Message) (size : Nat) (z : Z) (d : Attesters) : Prop :=
  let σ := V.strategy P z
  verdict S P σ PROVER d session = some [true] ∧
    (∃ f, published P (reported σ S P d session) = ⟨true, f⟩ ∧ 2^f ≤ size) ∧
    V.Keeps z (S.table P d.secret) (S.addresses P d.coins)

/-- **The finder over the runs counted**: on the run of a prior content, a secret and coins, the forgery
    the server relays in it (`forgery`), with that run; or none. -/
def Device.forgeries (S : Scheme) (P : Params) (session : Message) (d : (Z × Message) × Message → Attesters) :
    Finder ((Z × Message) × Message)
      ((w : (Z × Message) × Message) × RecordForgery (V.strategy P w.1.1) S P ((d w).drawn w.1.2 w.2) session) :=
  fun w => (forgery (V.strategy P w.1.1) S P ((d w).drawn w.1.2 w.2) session).map (Sigma.mk w)

/-- **The headline on the runs that hold no forgery.** COUNT over runs of Core's graph, one for each (prior
    content, secret, coins), each uniform on its list; any other device inputs in each (`d`), any signature
    scheme and commitment. The prover is any server within the hardware bound (`Fits`). The runs in which the
    wipe is accepted, publishes by that run's own count no more bits than the prior content has, and yet the
    prior content is recovered (`Kept`), and on which the finder returns nothing, are at most the share
    2^-128 + (ε_labels + ε_reads)/den of the runs. `count` is the trust in the network attester's device: in each
    run it reports at least the bits the server had sent out when the fill ended, below 2^64. -/
theorem headline_unbroken (S : Scheme) (P : Params) (session : Message) (zs : List Z) (unique : zs.Nodup)
    (secrets coins : List Message) (shaped : S.Shaped P secrets coins) (d : (Z × Message) × Message → Attesters)
    (fits : V.Fits P)
    (count : ∀ w ∈ product (product zs secrets) coins,
      V.sent (V.fill w.1.1 (S.table P w.1.2)) ≤ (d w).egress ∧ (d w).egress < 2^64)
    (ε_labels ε_reads den : Nat) (labels : LabelsWithin V S P zs secrets coins ε_labels den)
    (reads : ReadsWithin V S P zs coins ε_reads den) :
    hits (product (product zs secrets) coins) (fun w =>
        V.Kept S P session zs.length w.1.1 ((d w).drawn w.1.2 w.2) ∧ ¬Finder.Finds (V.forgeries S P session d) w) *
        (2^128 * den) ≤
      (den + 2^128 * (ε_labels + ε_reads)) * (product (product zs secrets) coins).length := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono_mem _ (c := fun w =>
    V.Survives P zs.length w.1.1 (S.table P w.1.2) (S.addresses P w.2)) ?_)) ?_
  · intro ⟨⟨z,s⟩,r⟩ mem ⟨⟨ok,⟨f,pub,large⟩,keeps⟩,honest⟩
    have sees := count _ mem
    obtain ⟨⟨-,ms⟩,mr⟩ : (z ∈ zs ∧ s ∈ secrets) ∧ r ∈ coins := by simpa [product] using mem
    obtain ⟨counted,ratio,k,sampled,n,hn,rfl⟩ := published_certified pub
    have hn := (reported_count _ _ _ _ _ ok counted sees.2).symm.trans hn
    cases hn
    refine ⟨⟨_,counted_certifies P counted ratio k sampled _,Nat.le_trans (Nat.pow_le_pow_right (by decide) ?_) large⟩,
      (joins V S P _ session z (shaped.width s ms) (shaped.inside r mr) ok).resolve_right fun found =>
        honest (by simpa [Finder.Finds,Device.forgeries] using found),keeps⟩
    exact Nat.add_le_add_left sees.1 _
  have ideal : hits (product (product zs (labelings P.labels P.bits)) (seqs (List.range P.labels) P.reads))
      (fun w => V.Survives P zs.length w.1.1 w.1.2 w.2) * 2^128 ≤
        zs.length * (labelings P.labels P.bits).length * (seqs (List.range P.labels) P.reads).length := by
    have same := erasure_share V P zs unique fits
    have turned := hits_third zs (labelings P.labels P.bits) (seqs (List.range P.labels) P.reads) id
      (fun z L c => V.Survives P zs.length z L c)
    have flat : product (product zs (seqs (List.range P.labels) P.reads)) (labelings P.labels P.bits) = runs zs P.labels P.reads P.bits := by
      simp [product,runs,List.flatMap_assoc,List.flatMap_map]
    simp only [id,List.map_id,flat] at turned
    rw [turned]
    refine Nat.le_trans same (Nat.le_of_eq ?_)
    rw [← flat]
    simp only [length_pairs]; ac_rfl
  rcases coins with _ | ⟨r0,coins⟩
  · rw [hits.zero _ fun w m _ => by simp [product] at m,Nat.zero_mul]; exact Nat.zero_le _
  have some_ : 0 < (labelings P.labels P.bits).length * (seqs (List.range P.labels) P.reads).length := by
    refine Nat.mul_pos ?_ (List.length_pos_of_mem (a := S.addresses P r0) ((mem_seqs _).mpr ⟨by simp [Scheme.addresses],?_⟩))
    · rw [length_labelings]; exact Nat.pow_pos (Nat.two_pow_pos _)
    · intro i m
      obtain ⟨j,mj,rfl⟩ := List.mem_map.mp m
      have := shaped.inside r0 List.mem_cons_self j (List.mem_range.mp mj)
      exact List.mem_range.mpr (by omega)
  have one := hits_third zs secrets (r0 :: coins) (S.table P) (fun z L r => V.Survives P zs.length z L (S.addresses P r))
  have two := hits_third zs (labelings P.labels P.bits) (r0 :: coins) id (fun z L r => V.Survives P zs.length z L (S.addresses P r))
  have three : hits (product (product zs (labelings P.labels P.bits)) ((r0 :: coins).map (S.addresses P)))
      (fun w => V.Survives P zs.length w.1.1 w.1.2 w.2) =
      hits (product (product zs (labelings P.labels P.bits)) (r0 :: coins)) (fun w => V.Survives P zs.length w.1.1 w.1.2 (S.addresses P w.2)) := by
    have mapped : product (product zs (labelings P.labels P.bits)) ((r0 :: coins).map (S.addresses P)) =
        (product (product zs (labelings P.labels P.bits)) (r0 :: coins)).map fun w => (w.1,S.addresses P w.2) := by
      simp [product,List.map_flatMap,Function.comp_def]
    rw [mapped,hits_map]
  simp only [id,List.map_id] at two
  unfold LabelsWithin TellsWithin at labels
  unfold ReadsWithin TellsWithin at reads
  rw [← one,← two] at labels
  rw [three] at reads
  simp only [length_pairs,List.length_map] at labels reads ⊢
  exact hybrids some_ labels reads ideal

/-- **The headline: a wipe erases.** COUNT, over the same runs and under the same hypotheses as
    `headline_unbroken`: the runs in which the wipe is accepted and yet the prior content is kept (`Kept`) are at
    most its share of the runs, and κ. Break returned, bounded by the finder's success κ (`succeeds`, on the
    forgeries of these runs). -/
theorem headline (S : Scheme) (P : Params) (session : Message) (zs : List Z) (unique : zs.Nodup)
    (secrets coins : List Message) (shaped : S.Shaped P secrets coins) (d : (Z × Message) × Message → Attesters)
    (fits : V.Fits P)
    (count : ∀ w ∈ product (product zs secrets) coins,
      V.sent (V.fill w.1.1 (S.table P w.1.2)) ≤ (d w).egress ∧ (d w).egress < 2^64)
    (ε_labels ε_reads den : Nat) (labels : LabelsWithin V S P zs secrets coins ε_labels den)
    (reads : ReadsWithin V S P zs coins ε_reads den)
    (κ : Nat) (succeeds : hits (product (product zs secrets) coins) (Finder.Finds (V.forgeries S P session d)) ≤ κ) :
    hits (product (product zs secrets) coins)
        (fun w => V.Kept S P session zs.length w.1.1 ((d w).drawn w.1.2 w.2)) * (2^128 * den) ≤
      (den + 2^128 * (ε_labels + ε_reads)) * (product (product zs secrets) coins).length + κ * (2^128 * den) := by
  rw [Nat.mul_comm κ,Nat.mul_comm (hits _ _)]
  refine Nat.le_trans (Nat.mul_le_mul_left _ (Finder.charge (V.forgeries S P session d) _ _ (Nat.le_refl _) succeeds)) ?_
  rw [Nat.mul_add,Nat.mul_comm _ (hits _ _)]
  exact Nat.add_le_add_right
    (headline_unbroken V S P session zs unique secrets coins shaped d fits count ε_labels ε_reads den labels reads) _

/-! The two primitives drawn: the secret is its table of labels and the coins are their reads, so each
    error is 0. A deployment's are derived from short keys instead. -/

/-- The scheme with its labels and its reads drawn. -/
def Scheme.drawn (S : Scheme) (P : Params) : Scheme :=
  {S with
    label := fun secret i => (secret.drop (i * P.bits) ++ word P.bits 0).take P.bits
    index := fun coins n j => unword ((coins.drop (j * 64)).take 64) % n}

/-- Every secret and every coins of the drawn scheme: each table of labels, each sequence of reads. -/
def drawnSecrets (P : Params) : List Message := (labelings P.labels P.bits).map List.flatten
def drawnCoins (P : Params) : List Message := (seqs (List.range P.labels) P.reads).map fun c => c.flatMap (word 64)

theorem drawn_table (S : Scheme) (P : Params) {L : List Message} (mem : L ∈ labelings P.labels P.bits) :
    (S.drawn P).table P L.flatten = L := by
  obtain ⟨len,wide⟩ := (mem_seqs _).mp mem
  have width : ∀ l ∈ L, l.length = P.bits := fun l m => ((mem_seqs _).mp (wide l m)).1
  refine List.ext_getElem (by simp [Scheme.table,len]) fun i h h' => ?_
  simp only [Scheme.table,List.getElem_map,List.getElem_range,Scheme.drawn]
  exact flatten_block _ L width i _ (List.getElem?_eq_getElem h') _

theorem drawn_addresses (S : Scheme) (P : Params) (addressed : P.labels ≤ 2^64) {c : List Nat}
    (mem : c ∈ seqs (List.range P.labels) P.reads) : (S.drawn P).addresses P (c.flatMap (word 64)) = c := by
  obtain ⟨len,small⟩ := (mem_seqs _).mp mem
  refine List.ext_getElem (by simp [Scheme.addresses,len]) fun j h h' => ?_
  have lt : c[j] < P.labels := List.mem_range.mp (small _ (List.getElem_mem h'))
  have block := flatten_block 64 (c.map (word 64)) (by simp [length_word]) j (word 64 c[j]) (by simp [h']) []
  rw [List.append_nil,← List.flatMap_def] at block
  simp only [Scheme.addresses,List.getElem_map,List.getElem_range,Scheme.drawn]
  rw [block,unword_word (by omega),Nat.mod_eq_of_lt lt]

theorem drawn_shaped (S : Scheme) (P : Params) (pos : 0 < P.labels) (addressed : P.labels ≤ 2^64)
    (secrets coins : List Message) : (S.drawn P).Shaped P secrets coins where
  width _ _ i := by simp [Scheme.drawn,length_word]
  inside _ _ j _ := by
    have := Nat.mod_lt (unword ((‹Message›.drop (j * 64)).take 64)) pos
    simp only [Scheme.drawn]; omega

/-- **Drawn, neither primitive has an error**, for any server, over any denominator. -/
theorem drawn_errors (S : Scheme) (P : Params) (addressed : P.labels ≤ 2^64) (zs : List Z) (den : Nat) :
    LabelsWithin V (S.drawn P) P zs (drawnSecrets P) (drawnCoins P) 0 den ∧
      ReadsWithin V (S.drawn P) P zs (drawnCoins P) 0 den := by
  have table : (drawnSecrets P).map ((S.drawn P).table P) = labelings P.labels P.bits := by
    rw [drawnSecrets,List.map_map]
    exact (List.map_congr_left fun L m => drawn_table S P m).trans (List.map_id _)
  have addresses : (drawnCoins P).map ((S.drawn P).addresses P) = seqs (List.range P.labels) P.reads := by
    rw [drawnCoins,List.map_map]
    exact (List.map_congr_left fun c m => drawn_addresses S P addressed m).trans (List.map_id _)
  exact ⟨by rw [LabelsWithin,table]; exact within_drawn ..,by rw [ReadsWithin,addresses]; exact within_drawn ..⟩

end Constructions.Wipe
