module

public import constructions.PoUS.Headline

/-! The device of the count as a prover on Core's graph, and the join: a run of `graph` against it is
    accepted exactly when `accepts` accepts the device's replies at the addresses drawn. Then the
    headline as a count over runs of the graph. -/

@[expose] public section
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
    (M : Memory n q) (pre l : List (Fin n)) : List (Probe Nat) :=
  (steps pre l).map fun x => probe (D x.1) (fun M i => clock M x.1 i) M x.2

/-- The probes pass the attester's test exactly when every probe of the count passes. ONE execution. -/
theorem probes_pass (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (M : Memory n q) (l pre : List (Fin n)) :
    ((probes D clock M pre l).all fun p => probeOk Sch (M.words.map Sch.digest) p.address p.reply p.clock) = true ↔
      Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M pre l := by
  rw [probes,List.all_map,List.all_eq_true]; rfl

/-! Its run. -/

section
variable (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (salt : Nat)
  (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) (M : Memory n q)

/-- The messages of the probes at the addresses to come after `pre`: address, reply, the attester's bit. -/
def sent (pre l : List (Fin n)) : List Message := (steps pre l).flatMap fun x =>
  [word Sch.width x.2.val,enc Sch.width [((D x.1).reply M x.2).val],[tested Sch (D x.1) (fun M i => clock M x.1 i) M x.2]]

theorem sent_append : ∀ (l l' pre : List (Fin n)),
    sent Sch D clock M pre (l ++ l') = sent Sch D clock M pre l ++ sent Sch D clock M (pre ++ l) l'
  | [], l', pre => by simp [sent,steps]
  | i :: l, l', pre => by have := sent_append l l' (pre ++ [i]); simp_all [sent,steps]

theorem length_sent (l pre : List (Fin n)) : (sent Sch D clock M pre l).length = 3 * l.length := by
  simp [sent,List.length_flatMap,sum_const,length_steps,Nat.mul_comm]

variable (pos : 0 < Sch.width) (addresses : n ≤ 2^Sch.width) (wordsFit : q ≤ 2^Sch.width) (saltFits : salt < 2^Sch.width)
include pos

/-- The attester's bits are all true exactly when every probe passes. -/
theorem bits_pass : ∀ l pre : List (Fin n),
    (∀ j, j < l.length → ((sent Sch D clock M pre l).map (dec Sch.width))[2+3*j]? = some [1]) ↔
      Passes (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M pre l
  | [], _ => by simp [Passes,steps]
  | i :: l, pre => by
    have bit : ∀ b : Bool, dec Sch.width [b] = [1] ↔ b = true := fun b => by
      refine ⟨dec_bit _ _,fun yes => ?_⟩
      subst yes
      obtain ⟨w,e⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp pos)
      simp [e,dec,decN,unword]
    rw [passes_cons,← bits_pass l (pre ++ [i]),← bit]
    refine ⟨fun all => ⟨by simpa [sent,steps] using all 0 (by simp),fun j lt => ?_⟩,fun ⟨first,rest⟩ j lt => ?_⟩
    · have := all (j+1) (by simpa using lt)
      rwa [show 2+3*(j+1) = (2+3*j)+1+1+1 by omega] at this
    · cases j with
      | zero => simpa [sent,steps] using first
      | succ j =>
        rw [show 2+3*(j+1) = (2+3*j)+1+1+1 by omega]
        exact rest j (by simpa using lt)

include addresses

theorem dec_address (i : Fin n) : dec Sch.width (word Sch.width i.val) = [i.val] :=
  dec_word pos (Nat.lt_of_lt_of_le i.isLt addresses)

theorem asked_sent (i : Fin n) : ∀ (l pre : List (Fin n)),
    asked n ((sent Sch D clock M pre l ++ [word Sch.width i.val]).map (dec Sch.width)) = some (l ++ [i])
  | [], _ => by simp [sent,steps,dec_address Sch pos addresses,asked]
  | j :: l, pre => by
    have ih := asked_sent i l (pre ++ [j])
    simp only [sent] at ih
    simp only [sent,steps,List.flatMap_cons,List.cons_append,List.nil_append,List.map_cons,dec_address Sch pos addresses,asked,j.isLt,↓reduceDIte,ih,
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
    nextTurn h "attester" = 2 * pre.length →
    said ((List.replicate rest.length [addressTurn Sch "attester",proverTurn Sch "prover",testTurn Sch "attester"]).flatten.foldl
        (turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d) h) =
      (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] l).map some
  | [], pre, h, eq, s, _ => by
    rw [List.append_nil] at eq; subst eq; simpa using s
  | i :: rest, pre, h, eq, s, turns => by
    have at_ : l[pre.length]? = some i := by rw [← eq]; simp
    have before : l.take pre.length = pre := by rw [← eq]; simp
    have odd : (2 * pre.length + 1) / 2 = pre.length := by omega
    have na : ("attester" == "prover") = false := by decide
    -- the address, the reply, the attester's bit
    obtain ⟨s1,t1⟩ := said_next (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d s
      (addressTurn Sch "attester") (y := word Sch.width i.val) (by
        simp [addressTurn,Protocol.Op.respond,PrivateInput.respond,na,turns,drawn,inputs,at_]
        show (if (word Sch.width i.val).length = Sch.width then some (word Sch.width i.val) else none) = _
        simp [length_word])
    obtain ⟨s2,t2⟩ := said_next (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d s1
      (proverTurn Sch "prover") (y := enc Sch.width [((D pre).reply M i).val]) (by
        simp only [proverTurn,Protocol.Op.party_atParty,BEq.rfl,↓reduceIte,Device.prover,Strategy.turns,List.getLast?_append,List.getLast?_singleton,
          Option.some_or,Option.bind_some,List.cons_append,List.map_cons,Device.next,asked_sent Sch D clock M pos addresses i pre []]
        simp)
    have test : timely Sch (clock M pre i) ((d :: (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] pre ++
        [word Sch.width i.val] ++ [enc Sch.width [((D pre).reply M i).val]])).map (dec Sch.width)) =
          tested Sch (D pre) (fun M i => clock M pre i) M i := by
      have r : dec Sch.width (enc Sch.width [((D pre).reply M i).val]) = [((D pre).reply M i).val] :=
        dec_enc pos (by simpa using Nat.lt_of_lt_of_le ((D pre).reply M i).isLt wordsFit)
      simp [timely,r,dec_address Sch pos addresses,dec_setup Sch salt M pos wordsFit saltFits,tested]
    obtain ⟨s3,t3⟩ := said_next (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) d s2
      (testTurn Sch "attester") (y := [tested Sch (D pre) (fun M i => clock M pre i) M i]) (by
        have turns := (t2 "attester").trans (show _ = 2 * pre.length + 1 by rw [t1,turns]; rfl)
        simp only [testTurn,Protocol.Op.party_atParty,na,Bool.false_eq_true,↓reduceIte,Protocol.Op.respond,PrivateInput.respond,turns,← test]
        simp only [drawn,inputs,odd,at_,before,Option.map_some,Option.getD_some]
        rfl)
    rw [List.length_cons,List.replicate_succ,List.flatten_cons,List.foldl_append]
    refine said_probes d rest (pre ++ [i]) _ (by simpa using eq) ?_ ?_
    · rw [sent_append]
      simpa [sent,steps] using s3
    · simp only [List.foldl_cons,List.foldl_nil,t3,t2,t1,turns,List.length_append]
      simp [testTurn,proverTurn,addressTurn]; omega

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
    rw [accepts,Bool.and_eq_true,Bool.and_eq_true,probes_pass]
    simp [len,probes,length_steps]
  rw [split]
  by_cases setup : setupOk Sch c salt M.words = true
  · have after : said ((turns Sch "prover" "attester" "verifier").foldl
        (turn (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) (enc Sch.width [c])) []) =
        (enc Sch.width (salt :: M.words) :: [true] :: sent Sch D clock M [] l).map some := by
      obtain ⟨s1,t1⟩ := said_next (h := []) (ms := []) (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l)
        (enc Sch.width [c]) rfl (proverTurn Sch "prover") first
      obtain ⟨s2,t2⟩ := said_next (Device.prover Sch D salt M) "prover" (drawn Sch (clock M) l) (enc Sch.width [c]) s1
        (admitTurn Sch "verifier") (y := [true]) (by
          show admit Sch [_,_] = _
          simp [dc,ds,admit,setup])
      rw [turns,List.foldl_append,← len]
      exact said_probes Sch D salt clock M pos addresses wordsFit saltFits l _ l [] _ rfl s2 (by
        simp only [List.foldl_cons,List.foldl_nil,t2,t1]; rfl)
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
  have ok := (joins { Sch with decode := decode w.1 } D salt clock w.1 pos addresses wordsFit saltFits c w.2 declared
    ((mem_seqs _).mp (mem_pairs.mp mem).2).1).mp ok
  simp only [accepts,Bool.and_eq_true] at ok
  exact (probes_pass { Sch with decode := decode w.1 } D clock w.1 w.2 []).mp ok.2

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
    (succeeds : hits (runs worlds Sch.probes) (Finder.Finds (findBreak Sch D clock)) ≤ κ)
    (pos : 0 < Sch.width) (addresses : n ≤ 2^Sch.width) (wordsFit : q ≤ 2^Sch.width) (saltFits : salt < 2^Sch.width)
    (declared : c₀ < 2^Sch.width) :
    2^s * hits (runs worlds Sch.probes) (Accepted Sch decode c₀ salt D clock) ≤
      (2^s * (n - (e+1))^Sch.probes + 1) * worlds.length + 2^s * κ :=
  Nat.le_trans (Nat.mul_le_mul_left _
      (accepted_le Sch decode c₀ salt D clock pos addresses wordsFit saltFits declared worlds))
    (headline Sch D g c a e s Sch.probes limit code addr worlds unique large clock succeeds)

end Constructions.PoUS
