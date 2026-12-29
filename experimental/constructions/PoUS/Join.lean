import constructions.PoUS.Headline

/-! The device of the count as a prover on Core's graph, and the join: a run of `graph` against it is
    accepted exactly when `accepts` accepts the device's replies at the addresses drawn. Then the
    headline as a count over runs of the graph. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Verity.Accounting Rounds Rounds.Execution

variable {n q S : Nat} {Γ : Type}

/-! The prover a device induces. -/

/-- The addresses in the messages after setup and its check, in order, the last probe's reply not yet
    there: of each three messages, the first. None if one is no address below n. -/
def asked (n : Nat) : List (List Nat) → Option (List (Fin n))
  | [a] :: _ :: _ :: ms => if h : a < n then (asked n ms).map (⟨a,h⟩ :: ·) else none
  | [[a]] => if h : a < n then some [⟨a,h⟩] else none
  | _ => none

/-- Its next message after the messages so far: at setup the salt and the memory; after an address, the
    reply of the device that stands after the earlier addresses. -/
def Device.next (D : List (Fin n) → Device n q S Γ) (salt : Nat) (M : Memory n q) : List (List Nat) → Option (List Nat)
  | [_] => some (salt :: M.words)
  | _ :: _ :: _ :: ms => (asked n ms).bind fun is =>
      is.getLast?.map fun i => [((D is.dropLast).reply M i).val]
  | _ => none

/-- **The prover the devices induce** on a memory: `D pre` is the device after the addresses `pre`. It
    sends the whole memory at setup; after that it reads the memory only through `keep`, the state
    retained before an address, and `got`, what it obtains before that address's deadline. -/
def Device.prover (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (salt : Nat) (M : Memory n q) : Strategy :=
  .turns fun _ xs => (Device.next D salt M (xs.map (dec Sch.width))).map (enc Sch.width)

/-- **Every table of replies is a device's.** No assumption: after given addresses, any function of the
    memory and the address is the reply of a device that retains nothing it uses. So the form of
    `Device` restricts no prover; the bounds on S and on the values of `got` do. -/
theorem Device.any (f : Memory n q → Fin n → Fin q) : ∃ D : Device n q S (Fin q), D.reply = f :=
  ⟨⟨fun _ _ => false,f,fun _ _ x => x⟩,rfl⟩

/-- The attester's inputs on a run: the addresses drawn, and its clock readings, which may depend on
    the memory and the addresses so far. -/
def drawn (Sch : Scheme Nat) (clock : List (Fin n) → Fin n → Nat × Nat) (l : List (Fin n)) : Nat → Provider Ask Id :=
  inputs Sch (fun j => (l[j]?.map Fin.val).getD 0) fun j => (l[j]?.map (clock (l.take j))).getD (0,0)

/-- The probes of a run as the check reads them, at the addresses to come after `pre`. -/
def probes (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (M : Memory n q) : List (Fin n) → List (Fin n) → List (Probe Nat)
  | _, [] => []
  | pre, i :: l => probe (D pre) (fun M i => clock M pre i) M i :: probes D clock M (pre ++ [i]) l

/-- The probes pass the attester's test exactly when every probe of the count passes. ONE execution. -/
theorem probes_pass (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (M : Memory n q) : ∀ l pre : List (Fin n),
    ((probes D clock M pre l).all fun p => probeOk Sch (M.words.map Sch.digest) p.address p.reply p.clock) = true ↔
      Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M pre l
  | [], _ => by simp [probes,Passes]
  | i :: l, pre => by
    rw [probes,List.all_cons,Bool.and_eq_true,probes_pass Sch D clock M l (pre ++ [i])]
    rfl

theorem length_probes (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (M : Memory n q) : ∀ l pre : List (Fin n), (probes D clock M pre l).length = l.length
  | [], _ => rfl
  | i :: l, pre => by rw [probes,List.length_cons,length_probes D clock M l,List.length_cons]

/-! Its run. -/

/-- A turn delivered every message is counted for its party. -/
private theorem nextTurn_turn {I : Inputs} (σ : Strategy) (input : Nat → Provider I Id) (d : Message) {h : Log}
    {ms : List Message} (s : said h = ms.map some) (a : ∀ n, Action I n) (q : Party) :
    nextTurn (turn σ "prover" input d h a) q = nextTurn h q + if (a (h.length + 1)).party = q then 1 else 0 := by
  rw [turn_eq,s,show (some d :: ms.map some).mapM id = some (d :: ms) from mapM_map_some (d :: ms)]
  simp [nextTurn,List.countP_append,List.countP_cons]

section
variable (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (salt : Nat)
  (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (M : Memory n q)

/-- The messages of the probes at the addresses to come after `pre`: address, reply, the attester's bit. -/
def sent : List (Fin n) → List (Fin n) → List Message
  | _, [] => []
  | pre, i :: l => word Sch.width i.val :: enc Sch.width [((D pre).reply M i).val] ::
      [tested Sch (D pre) (fun M i => clock M pre i) M i] :: sent (pre ++ [i]) l

theorem sent_append : ∀ (l l' pre : List (Fin n)),
    sent Sch D clock M pre (l ++ l') = sent Sch D clock M pre l ++ sent Sch D clock M (pre ++ l) l'
  | [], l', pre => by simp [sent]
  | i :: l, l', pre => by simp [sent,sent_append l l' (pre ++ [i])]

theorem length_sent : ∀ (l pre : List (Fin n)), (sent Sch D clock M pre l).length = 3 * l.length
  | [], _ => rfl
  | i :: l, pre => by simp only [sent,List.length_cons,length_sent l]; omega

variable (pos : 0 < Sch.width) (addresses : n ≤ 2^Sch.width) (wordsFit : q ≤ 2^Sch.width) (saltFits : salt < 2^Sch.width)
include pos

/-- The attester's bits are all true exactly when every probe passes. -/
theorem bits_pass : ∀ l pre : List (Fin n),
    (∀ j, j < l.length → ((sent Sch D clock M pre l).map (dec Sch.width))[2+3*j]? = some [1]) ↔
      Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M pre l
  | [], _ => by simp [Passes]
  | i :: l, pre => by
    have bit : ∀ b : Bool, dec Sch.width [b] = [1] ↔ b = true := fun b => by
      refine ⟨dec_bit _ _,fun yes => ?_⟩
      subst yes
      obtain ⟨w,e⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp pos)
      simp [e,dec,decN,unword]
    rw [Passes,← bits_pass l (pre ++ [i]),← bit]
    refine ⟨fun all => ⟨by simpa [sent] using all 0 (by simp),fun j lt => ?_⟩,fun ⟨first,rest⟩ j lt => ?_⟩
    · have := all (j+1) (by simpa using lt)
      rwa [show 2+3*(j+1) = (2+3*j)+1+1+1 by omega] at this
    · cases j with
      | zero => simpa [sent] using first
      | succ j =>
        rw [show 2+3*(j+1) = (2+3*j)+1+1+1 by omega]
        exact rest j (by simpa using lt)

include addresses

theorem dec_address (i : Fin n) : dec Sch.width (word Sch.width i.val) = [i.val] :=
  dec_word pos (Nat.lt_of_lt_of_le i.isLt addresses)

theorem asked_sent (i : Fin n) : ∀ (l pre : List (Fin n)),
    asked n ((sent Sch D clock M pre l ++ [word Sch.width i.val]).map (dec Sch.width)) = some (l ++ [i])
  | [], _ => by simp [sent,dec_address Sch pos addresses,asked]
  | j :: l, pre => by
    have ih := asked_sent i l (pre ++ [j])
    simp only [sent,List.cons_append,List.map_cons,dec_address Sch pos addresses,asked,j.isLt,↓reduceDIte,ih,
      Option.map_some,Fin.eta]

variable (c : Nat) (l : List (Fin n))
include wordsFit saltFits

omit addresses in
theorem dec_setup : dec Sch.width (enc Sch.width (salt :: M.words)) = salt :: M.words :=
  dec_enc pos fun x m => by
    rcases List.mem_cons.mp m with rfl | m
    · exact saltFits
    · obtain ⟨i,rfl⟩ := List.mem_ofFn.mp m
      exact Nat.lt_of_lt_of_le (M i).isLt wordsFit

/-- The run's messages after the probes at `pre`, with the setup check passed. -/
theorem said_probes (d : Message) : ∀ (rest pre : List (Fin n)) (h : Log), pre ++ rest = l →
    said h = (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] pre).map some →
    h.length = 2 + 3 * pre.length → nextTurn h "attester" = 2 * pre.length →
    said ((List.replicate rest.length [addressTurn Sch "attester",proverTurn Sch "prover",testTurn Sch "attester"]).flatten.foldl
        (turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d) h) =
      (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] l).map some
  | [], pre, h, eq, s, _, _ => by
    rw [List.append_nil] at eq; subst eq; simpa using s
  | i :: rest, pre, h, eq, s, len, turns => by
    have at_ : l[pre.length]? = some i := by rw [← eq]; simp
    have before : l.take pre.length = pre := by rw [← eq]; simp
    have even : 2 * pre.length / 2 = pre.length := by omega
    have odd : (2 * pre.length + 1) / 2 = pre.length := by omega
    have na : ("attester" == "prover") = false := by decide
    generalize e0 : enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] pre = ms at s
    have mslen : ms.length = 2 + 3 * pre.length := by rw [← e0]; simp [length_sent]; omega
    have args : ∀ {g : Log} {xs : List Message}, said g = xs.map some → (some d :: said g).mapM id = some (d :: xs) :=
      fun e => by rw [e]; exact mapM_map_some (d :: _)
    -- the address
    generalize g1 : turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d h (addressTurn Sch "attester") = h1
    have s1 : said h1 = (ms ++ [word Sch.width i.val]).map some := by
      rw [← g1,said_turn,s,reply,StateT.run,record_fst,args s]
      simp [addressTurn,Action.respond,PrivateInput.respond,na,turns,even,drawn,inputs,at_]
      show (if (word Sch.width i.val).length = Sch.width then some (word Sch.width i.val) else none) = _
      rw [length_word]; simp
    have t1 : nextTurn h1 "attester" = 2 * pre.length + 1 := by
      rw [← g1,nextTurn_turn _ _ _ s,turns]; rfl
    have l1 : h1.length = 3 + 3 * pre.length := by rw [← g1,length_turn,len]; omega
    -- the reply
    generalize g2 : turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d h1 (proverTurn Sch "prover") = h2
    have s2 : said h2 = (ms ++ [word Sch.width i.val] ++ [enc Sch.width [((D pre).reply M i).val]]).map some := by
      have next : Device.next D salt M ((d :: (ms ++ [word Sch.width i.val])).map (dec Sch.width)) =
          some [((D pre).reply M i).val] := by
        rw [← e0]
        simp only [List.cons_append,List.map_cons,Device.next,asked_sent Sch D clock M pos addresses i pre []]
        simp
      rw [← g2,said_turn,s1,reply,StateT.run,record_fst,args s1]
      simp only [proverTurn,BEq.rfl,↓reduceIte,Option.bind_some,Device.prover,Strategy.turns,List.getLast?_append,
        List.getLast?_singleton,Option.some_or,next,Option.map_some]
      simp
    have t2 : nextTurn h2 "attester" = 2 * pre.length + 1 := by
      rw [← g2,nextTurn_turn _ _ _ s1,t1]; rfl
    have l2 : h2.length = 4 + 3 * pre.length := by rw [← g2,length_turn,l1]; omega
    -- the attester's bit
    generalize g3 : turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d h2 (testTurn Sch "attester") = h3
    have test : timely Sch (clock M pre i)
        ((d :: (ms ++ [word Sch.width i.val] ++ [enc Sch.width [((D pre).reply M i).val]])).map (dec Sch.width)) =
          tested Sch (D pre) (fun M i => clock M pre i) M i := by
      have x1 : ((d :: (ms ++ [word Sch.width i.val] ++ [enc Sch.width [((D pre).reply M i).val]])).map (dec Sch.width))[1]? =
          some (salt :: M.words) := by
        rw [← e0]; simp [dec_setup Sch salt M pos wordsFit saltFits]
      have r : dec Sch.width (enc Sch.width [((D pre).reply M i).val]) = [((D pre).reply M i).val] :=
        dec_enc pos (by simpa using Nat.lt_of_lt_of_le ((D pre).reply M i).isLt wordsFit)
      unfold timely
      rw [x1]
      simp [r,dec_address Sch pos addresses,tested]
    have s3 : said h3 = (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] (pre ++ [i])).map some := by
      rw [← g3,said_turn,s2,reply,StateT.run,record_fst,args s2]
      simp only [testTurn,na,Bool.false_eq_true,↓reduceIte,Action.respond,PrivateInput.respond,Option.bind_some,t2,drawn,
        inputs,odd,at_,before,Option.map_some,Option.getD_some]
      have grown : enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] (pre ++ [i]) =
          ms ++ [word Sch.width i.val] ++ [enc Sch.width [((D pre).reply M i).val]] ++
            [[tested Sch (D pre) (fun M i => clock M pre i) M i]] := by rw [← e0,sent_append]; simp [sent]
      rw [grown,← test]
      simp only [List.map_append]
      rfl
    have t3 : nextTurn h3 "attester" = 2 * (pre ++ [i]).length := by
      rw [← g3,nextTurn_turn _ _ _ s2,t2,List.length_append]; simp [testTurn]; omega
    have l3 : h3.length = 2 + 3 * (pre ++ [i]).length := by rw [← g3,length_turn,l2]; simp; omega
    rw [List.length_cons,List.replicate_succ,List.flatten_cons,List.foldl_append]
    simp only [List.foldl_cons,List.foldl_nil,g1,g2,g3]
    exact said_probes d rest (pre ++ [i]) h3 (by simpa using eq) s3 l3 t3

/-- **The join.** ONE execution of Core's graph, the prover the one the devices induce, at the addresses
    `l` and the clock readings `clock`; no assumption. The run is accepted exactly when the library's
    check accepts the memory and the devices' replies at those addresses. The wire carries every value:
    the declaration, the salt, each address and each word fit the scheme's width. -/
theorem joins (declared : c < 2^Sch.width) (len : l.length = Sch.probes) :
    verdict Sch (Device.prover Sch D salt M) c (drawn Sch (clock M) l) = some [true] ↔
      accepts Sch c salt M.words (probes D clock M [] l) = true := by
  have dc : dec Sch.width (enc Sch.width [c]) = [c] := dec_enc pos (by simpa using declared)
  have ds := dec_setup Sch salt M pos wordsFit saltFits
  have first : Device.prover Sch D salt M [[enc Sch.width [c]]] = some (enc Sch.width (salt :: M.words)) := rfl
  have split : accepts Sch c salt M.words (probes D clock M [] l) = true ↔ setupOk Sch c salt M.words = true ∧
      Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M [] l := by
    rw [accepts,Bool.and_eq_true,Bool.and_eq_true,probes_pass,length_probes]
    simp [len]
  rw [split]
  by_cases setup : setupOk Sch c salt M.words = true
  · have after : said ((turns Sch "prover" "attester" "verifier").foldl
        (turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) (enc Sch.width [c])) []) =
        (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] l).map some := by
      have nv : ("verifier" == "prover") = false := by decide
      rw [turns,List.foldl_append,← len]
      generalize g1 : turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) (enc Sch.width [c]) []
        (proverTurn Sch "prover") = h1
      have s1 : said h1 = [some (enc Sch.width (salt :: M.words))] := by
        rw [← g1,said_turn,reply,StateT.run,record_fst]; rfl
      simp only [List.foldl_cons,List.foldl_nil,g1]
      refine said_probes Sch D salt clock M pos addresses wordsFit saltFits l _ l [] _ rfl ?_ ?_ ?_
      · rw [said_turn,s1,reply,StateT.run,record_fst,s1]
        simp [admitTurn,nv,Action.respond,PrivateInput.respond,dc,ds,admit,setup,sent]
        rfl
      · rw [length_turn,← g1,length_turn]; rfl
      · rw [nextTurn_turn _ _ _ (ms := [_]) s1,← g1,nextTurn_turn _ _ _ (ms := []) rfl]; rfl
    rw [verdict,graph,chain_verdict (by decide) _ _ after]
    simp only [Option.some.injEq,List.cons.injEq,and_true,setup,true_and]
    rw [← bits_pass Sch D clock M pos l [],allTimely,Bool.and_eq_true,List.all_eq_true]
    simp only [beq_iff_eq,List.mem_range,← len]
    refine ⟨fun ok j lt => ?_,fun ok => ⟨by simp [length_sent]; omega,fun j lt => ?_⟩⟩
    · have := ok.2 j lt
      rwa [show 5+3*j = (2+3*j)+1+1+1 by omega] at this
    · rw [show 5+3*j = (2+3*j)+1+1+1 by omega]
      exact ok j lt
  · refine ⟨fun ok => ?_,fun ok => absurd ok.1 setup⟩
    obtain ⟨c',salt',M',ps,_,m,e1,e2,e3,acc,-⟩ := accepted Sch _ _ _ ok
    rw [dc] at e1
    rw [first] at e2
    cases e2
    rw [ds] at e3
    cases e1
    cases e3
    simp only [accepts,Bool.and_eq_true] at acc
    exact absurd acc.1.1 setup

end

/-! The headline over runs of the graph. -/

/-- A run of the graph is accepted: memory M, addresses l. The prover is the one the devices induce. The
    codec is the execution's, `decode M`: where one payload and one salt are declared throughout, the
    memory differs from execution to execution because the codec does. -/
def Accepted (Sch : Scheme Nat) (decode : Memory n q → Nat → Nat → Nat → Option Nat) (c salt : Nat)
    (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (w : Memory n q × List (Fin n)) : Prop :=
  verdict { Sch with decode := decode w.1 } (Device.prover Sch D salt w.1) c (drawn Sch (clock w.1) w.2) = some [true]

/-- The accepted runs of the graph are among the pairs `headline` counts. COUNT over `runs`; no
    assumption. An accepted run also passed the setup check, which the pairs do not record. -/
theorem accepted_le (Sch : Scheme Nat) (decode : Memory n q → Nat → Nat → Nat → Option Nat) (c salt : Nat)
    (D : List (Fin n) → Device n q S Γ) (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (pos : 0 < Sch.width) (addresses : n ≤ 2^Sch.width) (wordsFit : q ≤ 2^Sch.width) (saltFits : salt < 2^Sch.width)
    (declared : c < 2^Sch.width) (worlds : List (Memory n q)) :
    hits (runs worlds Sch.probes) (Accepted Sch decode c salt D clock) ≤
      (worlds.map fun M => audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M Sch.probes []).sum := by
  rw [sum_audits]
  refine hits.mono_mem _ fun w mem ok => ?_
  obtain ⟨M,_,l,ml,rfl⟩ : ∃ M ∈ worlds, ∃ l ∈ seqs (List.finRange n) Sch.probes, (M,l) = w := by
    simpa [runs, product] using mem
  have ok := (joins { Sch with decode := decode M } D salt clock M pos addresses wordsFit saltFits c l declared
    ((mem_seqs _).mp ml).1).mp ok
  simp only [accepts,Bool.and_eq_true] at ok
  exact (probes_pass { Sch with decode := decode M } D clock M l []).mp ok.2

/-- **The headline.** COUNT over runs of Core's graph against the prover the devices induce: a family of
    memories, each once, and every sequence of the attester's addresses, each uniform. The accepted runs
    are at most a share (1 − (e+1)/n)^k + 2^-s/n^k, and κ more, k the scheme's probes. It is `headline`, the
    count about the devices alone, through `joins`. Hypotheses by kind. Primitive idealized: the codec, which `large`
    needs; `decode` is any codec of each execution. Hardware bound: S bits retained before each probe,
    at most g bits obtained before its deadline (`limit`). Break returned; bounded by the finder's
    success κ (`succeeds`). No assumption: the wire carries every value. -/
theorem headline_runs (Sch : Scheme Nat) (decode : Memory n q → Nat → Nat → Nat → Option Nat) (c₀ salt : Nat)
    (D : List (Fin n) → Device n q S Γ) (g c a e s : Nat) {κ : Nat}
    (limit : ∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (addr : n+1 ≤ 2^a) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + (a*Sch.probes + a*Sch.probes) + s) ≤ worlds.length)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat)
    (succeeds : hits (runs worlds Sch.probes) (Finder.Finds (auditCollision Sch D clock)) ≤ κ)
    (pos : 0 < Sch.width) (addresses : n ≤ 2^Sch.width) (wordsFit : q ≤ 2^Sch.width) (saltFits : salt < 2^Sch.width)
    (declared : c₀ < 2^Sch.width) :
    2^s * hits (runs worlds Sch.probes) (Accepted Sch decode c₀ salt D clock) ≤
      (2^s * (n - (e+1))^Sch.probes + 1) * worlds.length + 2^s * κ :=
  Nat.le_trans (Nat.mul_le_mul_left _
      (accepted_le Sch decode c₀ salt D clock pos addresses wordsFit saltFits declared worlds))
    (headline Sch D g c a e s Sch.probes limit code addr worlds unique large clock succeeds)

end Constructions.PoUS
