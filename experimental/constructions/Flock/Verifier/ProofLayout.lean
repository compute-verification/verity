module

public import constructions.Flock.Verifier.Layout
public import constructions.Flock.Verifier.Inner

/-! The layout of a proof file. Masked Flock's file is Flock's with
    wider rows at level 0, then level 0's hiding messages and the inner
    proof. Only those two hold lists of a length the shape does not fix. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Reader (M)
open _root_.Flock.Zk (Level0Msgs InnerProof ZkProof EXTRA_LANES)
open Verity.Local

section Fields
variable (sh : Shape)

def u32 : Layout .word32 := .read .u32
def u64 : Layout .word64 := .read .u64
def f128 : Layout .f128 := .read .f128
def f256 : Layout .f256 := .read .f256
def digest : Layout .bytes := .read (.bytes sh.hashLen)
def none_ (what : String) : Layout .unit := .read (.empty what)

/-- A list of exactly n items of one layout. -/
def exactly {a : Item} (n : Nat) (what : String) (x : Layout a) : Layout (.list a) := .list n 0 what fun _ => x

/-- A list of grinding nonces, each 0. -/
def nonces (n : Nat) (each what : String) : Layout (.list .word64) := exactly n what (.read (.zero s!"{each} ≠ 0 (R4)"))

def paramsLayout : Layout .params :=
  Layout.into "parameters"
    (u64 ⋆ u64 ⋆ u64 ⋆ u32 ⋆ .option (.tag none "num_lanes: bad Option tag") .u64 ⋆ u32)
    fun (m,rate,batch,profile,lanes,hash) => ⟨m,rate,batch,profile,lanes,hash⟩

def zerocheckLayout : Layout .zerocheck :=
  Layout.into "zerocheck"
    (exactly 64 "round1_ab" f128 ⋆ exactly 64 "round1_c" f128 ⋆ exactly (sh.m - 6) "multilinear_rounds" (f128 ⋆ f128) ⋆
    f128 ⋆ f128 ⋆ f128 ⋆ none_ "zerocheck grinding_nonces")
    fun (ab,c,rounds,x,y,z,_) => ⟨ab,c,rounds,x,y,z⟩

def lincheckLayout : Layout .lincheck :=
  Layout.into "lincheck"
    (exactly (sh.kLog - 6) "lincheck rounds" (f128 ⋆ f128) ⋆ exactly 64 "z_partial" f128 ⋆ none_ "matrix_evals" ⋆
    none_ "lincheck grinding_nonces")
    fun (rounds,z,_,_) => ⟨rounds,z⟩

def switchLayout : Layout (.list .f128) :=
  .as "ring switch" Prod.fst (exactly 128 "s_hat_v" f128 ⋆ .read (.zero "ring switch grinding_nonce ≠ 0"))

def saltsLayout (q : Nat) : Layout (.list .bytes) :=
  match sh.saltLen with
  | none => .given #[]
  | some 0 => .as "no salts" (fun _ => #[]) (none_ "opened_salts")
  | some n => exactly q "opened_salts" (.read (.bytes n))

/-- A level's openings: q rows of `width` elements, their siblings and salts. -/
def rowsLayout (l : Level) (width : Nat) : Layout (.both (.list (.list .f128)) (.both (.list .bytes) (.list .bytes))) :=
  exactly l.q "opened_rows" (exactly width "row" f128) ⋆ exactly (l.q*(l.d - l.cap)) "merkle_proof" (digest sh) ⋆
    saltsLayout sh l.q

def openedLayout (l : Level) (width : Nat) : Layout .level :=
  Layout.into "level" (rowsLayout sh l width) fun (rows,siblings,salts) => ⟨rows,siblings,salts⟩

def finalLayout (l : Level) : Layout .final :=
  Layout.into "last level" (exactly (2^(sh.sched.ext + 1)) "yr" f128 ⋆ rowsLayout sh l 16)
    fun (yr,rows,siblings,salts) => ⟨yr,rows,siblings,salts⟩

def capLayout (i : Nat) (what : String) : Layout (.list .bytes) :=
  exactly (2^(sh.sched.levels.getD i default).cap) what (digest sh)

/-- The opening's proof; `extra` lanes widen level 0's rows. -/
def ligeritoLayout (extra : Nat) : Layout .ligerito :=
  let level := fun i => sh.sched.levels.getD i default
  let R := sh.sched.levels.size - 1
  Layout.into "ligerito" (capLayout sh 0 "initial_cap" ⋆ openedLayout sh (level 0) (2^(level 0).lanes + extra) ⋆
    .list R 0 "recursive_caps" (fun i => capLayout sh (i+1) "recursive cap") ⋆
    .list R 1 "recursive_proofs" (fun i => openedLayout sh (level (i+1)) 16) ⋆
    finalLayout sh (level R) ⋆ none_ "sumcheck_transcript" ⋆
    exactly (sh.sched.k0 + 8 + 7*(R-1)) "sumcheck_transcript_f256" (f256 ⋆ f256) ⋆
    nonces (R+1) "grinding_nonce" "grinding_nonces" ⋆ exactly (1 + 2*R) "ood_values" f128 ⋆
    none_ "fold_grinding_nonces" ⋆ nonces (3*R+2) "claim_batch_grinding_nonce" "claim_batch_grinding_nonces" ⋆
    nonces (R+1) "consistency_batch_grinding_nonce" "consistency_batch_grinding_nonces")
    fun (cap,first,caps,levels,last,_,messages,queries,oods,_,claims,consistency) =>
      ⟨cap,first,caps,levels,last,messages,queries,oods,claims,consistency⟩

/-- The part both files share. -/
def proofLayout (extra : Nat) : Layout .proof :=
  Layout.into "proof"
    (capLayout sh 0 "cap" ⋆ paramsLayout ⋆ zerocheckLayout sh ⋆ lincheckLayout sh ⋆
    exactly sh.claims "ring_switches" switchLayout ⋆ none_ "batching_nonces" ⋆ ligeritoLayout sh extra)
    fun (cap,params,zerocheck,lincheck,switches,_,ligerito) => ⟨cap,params,zerocheck,lincheck,switches,ligerito⟩

def level0Layout : Layout .level0 :=
  Layout.into "hiding messages"
    (.read (.tag (some "zk: level 0's hiding messages are missing") "zk_level0: bad Option tag") ⋆
    f256 ⋆ f256 ⋆ f256 ⋆ .upTo (2*(sh.sched.levels.getD 0 default).q) 32 "ybar" f256)
    fun (_,a,b,t,ybar) => ⟨a,b,t,ybar⟩

/-- The inner proof. Its lists have the lengths `verifyInner` asks for. -/
def innerLayout : Layout .inner :=
  let lay := _root_.Flock.Zk.PadLayout.new sh.m sh.kLog sh.sched.k0
  let Q := _root_.Flock.Zk.Q
  Layout.into "inner proof"
    (.blob ⋆ f128 ⋆ f128 ⋆ .blob ⋆ .blob ⋆ f128 ⋆ .upTo (lay.len + _root_.Flock.Zk.K_PAD) 16 "y" f128 ⋆
    .upTo Q 32 "opened" (f128 ⋆ f128) ⋆ .upTo Q 192 "salts" (.read (.bytes 192)) ⋆
    .upTo Q 8 "paths" (.upTo (innerDepth lay) 64 "path" (.read (.bytes 64))))
    fun (root,rho,sigma,tauCommit,tauSalt,tau,y,opened,salts,paths) =>
      ⟨root,rho,sigma,tauCommit,tauSalt,tau,y,opened,salts,paths⟩

def maskedLayout : Layout .masked :=
  Layout.into "masked proof" (proofLayout sh EXTRA_LANES ⋆ level0Layout sh ⋆ innerLayout sh)
    fun (proof,level0,inner) => ⟨proof,level0,inner⟩
end Fields

section Equal
variable (sh : Shape)

@[simp] theorem exactly_run {a : Item} (n : Nat) (what : String) (x : Layout a) :
    (exactly n what x).run = Reader.vecExact n x.run what := (vecExact_run n x.run what).symm

theorem salts_run (q : Nat) : (saltsLayout sh q).run = match sh.saltLen with
    | none => (pure #[] : M (Array ByteArray))
    | some 0 => Reader.vecExact 0 (Reader.bytes 0) "opened_salts"
    | some n => Reader.vecExact q (Reader.bytes n) "opened_salts" := by
  unfold saltsLayout
  split
  · rfl
  · have := vecExact_empty (Reader.bytes 0) "opened_salts" (pure (f := M))
    rw [bind_pure] at this
    exact this.symm
  · exact exactly_run ..

theorem refuse {β : Type} (c : Prop) [Decidable c] (why : String) (k : M β) :
    (if c then (throw why : M Unit) >>= fun _ => k else k) = (if c then throw why else pure ()) >>= fun _ => k := by
  split <;> simp

theorem caps_name : toString "recursive_caps" ++ toString ": length " = toString "recursive_caps: length " := by decide
theorem proofs_name : toString "recursive_proofs" ++ toString ": length " = toString "recursive_proofs: length " := by decide

theorem thrown {α β : Type} (why : String) (k : α → M β) : ((throw why : M α) >>= k) = throw why := rfl

/-- The deployed reader's text against the layout's, read by read. -/
macro "same_reads" : tactic => `(tactic| repeat' first
  | with_reducible rfl
  | refine bind_both (by with_reducible rfl) fun _ => ?_
  | refine bind_both (forIn_steps _ _ _ _ fun _ _ => by simp [oneMore]) fun _ => ?_
  | contradiction
  | simp only [pure_bind,map_eq_pure_bind,bind_assoc,thrown,Bool.false_eq_true,↓reduceIte]
  | split)

/-- What follows a pair of layouts follows the second. Read from the outside, so that the pairs' types are not built. -/
theorem both_run {a b : Item} {β : Type} (x : Layout a) (y : Layout b) (k : a.type × b.type → M β) :
    @bind M _ (no_index (a.type × b.type)) β (x ⋆ y).run k = x.run >>= fun a => y.run >>= fun b => k (a,b) := by simp only [Layout.run,bind_assoc,pure_bind]

theorem as_run {a b : Item} {β : Type} (name : String) (f : a.type → b.type) (x : Layout a) (k : b.type → M β) :
    @bind M _ (no_index b.type) β (Layout.as name f x).run k = x.run >>= fun a => k (f a) := by simp only [Layout.run,bind_assoc,pure_bind]

/-- Both sides as sequences of primitive reads and refusals. -/
macro "each_read" " [" args:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| (
    simp only [maskedLayout,proofLayout,level0Layout,innerLayout,ligeritoLayout,capLayout,finalLayout,openedLayout,
      rowsLayout,zerocheckLayout,lincheckLayout,switchLayout,paramsLayout,nonces,digest,f128,f256,u32,u64,none_]
    simp only [↓both_run,↓as_run,Layout.run,Read.run,exactly_run,vecExact_empty,forIn_push,bind_assoc,pure_bind,lengthIs,
      Nat.add_zero,Nat.sub_zero,refuse,caps_name,proofs_name,$args,*]))

/-- Masked Flock's deployed reader is its layout's. -/
theorem masked_run : _root_.Flock.Zk.reader sh = (maskedLayout sh).run := by
  unfold _root_.Flock.Zk.reader _root_.Flock.Zk.innerReader _root_.Flock.Zk.byteVec Reader.nonce0
  extract_lets s R lvl hash salts l0 none₁ none₂ lR
  have same : salts = fun q => (saltsLayout sh q).run := by funext q; exact (salts_run sh q).symm
  clear_value salts
  subst same
  rw [← bind_pure (maskedLayout sh).run]
  each_read [s,R,lvl,hash,l0,none₁,none₂,lR,vecAny_run]
  same_reads

/-- Flock's deployed reader is the layout's. -/
theorem plain_run : decodeRead sh = fun bytes => Reader.runPlain (proofLayout sh 0).run bytes "proof" := by
  unfold decodeRead Reader.nonce0
  funext bytes
  extract_lets s R lvl hash salts l0 none₁ none₂ lR prog
  refine congrArg (Reader.runPlain · bytes "proof") ?_
  have same : salts = fun q => (saltsLayout sh q).run := by funext q; exact (salts_run sh q).symm
  clear_value salts
  subst same
  rw [← bind_pure (proofLayout sh 0).run]
  each_read [prog,s,R,lvl,hash,l0,none₁,none₂,lR]
  same_reads
end Equal
end Verity.Flock.Argument.Verifier
