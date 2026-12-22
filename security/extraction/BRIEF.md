# Assignment from Daniel and Verity Core

**Your main deliverable is a minimal, executable Flock argument for one circuit against specified commitments, with a Lean-checked account of exactly what it proves. Then add VEIL and plug the resulting argument into two-stage SPOT.** A single reviewer should be able to follow the statement all the way to the verifier that runs and back to a theorem about that verifier.

The lead owns Flock and VEIL. Delegate the shared interaction fix to one person. The three accounting owners have separate, bounded assignments below. Keep moving on Flock while they work.

## First steps

1. Preserve uncommitted TabZK and VEIL work in separate recoverable commits on your own branches. Record the SHAs. Keep the deployed migration out of the critical path.
2. Start from your draft `claude/jolly-heisenberg-7ehrlw` at `4d5ac7cf62` or its successor. Integrate [Core 3cb6307a64](https://github.com/compute-verification/verity/commit/3cb6307a64e66edc7b747916b40fbbad9c1ce3ed) on your own branch. Preserve both sets of modules in `experimental/check.sh`. Give all workers the same resulting SHA. Preserve existing work on their branches.
3. Read `experimental/AGENTS.md`, then `experimental/verity/README.md`. Use Core's `Round`, `Protocol` and runtime. Keep Mathlib and ArkLib in the proof package. Core and the mathematical definitions must still build by themselves. No changes to main, the shared experimental branch, deployment, locks, CI or hardware. No second runtime or new general compiler.

## Lead — one complete argument

Work in order. Carry one concrete statement and its witness through every layer.

1. **Pin the relation.** The public statement specifies a circuit, its input and output ordering, commitment parameters and commitments to its inputs and outputs. A witness supplies consistent values and openings with the declared outputs equal to the circuit evaluated on those inputs. Specify exactly what Flock proves internally. Prove the reduction to this relation or identify the precise missing implication. No registration, sampling policy, workload identity or resource thresholds inside Flock.
2. **Run the argument.** Use the actual Flock verifier and its prover messages through Core. Use the smallest supported nontrivial circuit and a reproducible honest witness. Show the honest interaction gives 1. Change an output commitment, change the statement or port order, corrupt a reply, omit a reply and check the appropriate failure or error bound. Preserve abort as an absent message. Transparent re-execution is a test reference only.
3. **Connect the proof.** Instantiate the applicable definitions in `experimental/security/Definitions/Argument.lean`. Prove that the game being analyzed has the same statement, messages, coins and verdict distribution as the code being run. Start with completeness and ordinary soundness. Then establish knowledge soundness with a witness for the exact relation above. Give the extractor, its access, rerun cost, error and assumptions. Oracle-table extraction, one masked repetition and a compiled commitment proof are different milestones. Follow the actual chain from the masked oracle theorem through the commitment layer. Reuse existing lemmas and generic coupling where applicable.
4. **Add VEIL.** Connect `Veil.veil_sound` and `Veil.Flock.rep_sound` at their actual scope. Verify the claimed independent VEIL build from a clean checkout and list its transitive imports. At `4d5ac7cf62`, `security/Proofs/Veil.lean` still imports Flock's `ZkSession.Compose`. Resolve or document that dependency. Prove the separate hiding statement with the specified simulator and observations. Keep special honest-verifier ZK separate from general ZK. State every error term and where it enters.
5. **Compose once.** Supply the argument to Core's two-stage SPOT. Show that the chosen stage-two block, ordered inputs and outputs, and commitments are exactly the statement verified by Flock. Reuse the stage-one commitments for shared values. Show that a substituted commitment or another block's proof cannot silently stand in for this statement. Keep SPOT generic.

If a theorem is out of reach, preserve the strongest checked result. Write the missing lemma with exact quantifiers, exhibit the caller that needs it and continue downstream with that named hypothesis. Never assume the final theorem itself. No `sorry`, new axioms, opaque stand-ins, trivial simulators with extra information or error bounds of one presented as security.

## Shared interaction owner — fix these first

Core reproduced both cases below on `4d5ac7cf62`. Turn them into Lean checks in your branch.

* **Independent rounds after abort.** V produces no message at 0. P depends on 0 at 1. P independently returns [true] at 2. Core produces `[none, none, some [true]]`. With the faithful constant-true deviation, your code produces three absent messages. Both graphs pass `valid`. Preserve the distinction between missing required inputs and remembered history. Test both dependent and independent continuations.
* **Repeated private requests.** Two verifier rounds request the same coin type. Your `Answers` forces both replies equal. Use Core's existing provider with an explicit supply of answers by occurrence. Exercise all four bit pairs, an unavailable answer and a skipped request. Also exercise replay where the same challenge is deliberately reused. Prove the appropriate law for each case.

Keep construction, probability experiment and hardware assumptions separate. Require positive total mass. `Nodup` plus coverage of an empty type still permits an empty experiment. Count aborts and failures in the denominator. Show an honest implementation exists and a failing case is observable. Graph validity alone establishes neither. One owner edits shared files and the build list. Other owners consume that revision.

## Accounting owners — one useful theorem each

Keep these independent of the lead. Use the existing round implementations. Fix the hardware model before quantifying over prover programs. Tie measurements and usage to the same run. Identify what is measured, when it is fixed and which bound follows.

* **PoUW.** Read [Compute Accounting](https://github.com/compute-verification/verity/blob/3cb6307a64e66edc7b747916b40fbbad9c1ce3ed/experimental/security/Proofs/Accounting/Compute/Sampling.lean). Core owns aggregation and SPOT coverage. Your target is the Pearl+ premise of `Verity.Compute.accounting`. Starting with one multiplication, identify the declared bits, actual sources, timing and comparison family. Derive `PoUW.Materialized`, then `PoUW.Matches` for computed gates if justified. The reference-cost exhaustion inequality alone does not imply either. If the implication fails, prove a separating example and state the weakest additional premise you need. Core handles joint separation. Do not assume distinct addresses imply distinct work or require registered weights.
* **PoUS.** Connect the timed read in `Rounds.pous` to the existing probe and storage results. State the device, time cut, retained information and allowed arrivals or recomputation. Prove the narrowest bound these assumptions support. Exercise an on-time response, a late response and a missing response. Keep wipe claims separate.
* **PoUB.** Connect `Rounds.poub` to `PoUB.Requires` and the existing memory movement bounds. Identify the receipt deadline, challenge release, starting cache, side information and permitted recomputation. Preserve the bandwidth versus regeneration alternative when both are possible. Show a case where a cached value prevents charging another read.

Each owner returns a tested commit, one theorem signature, one positive example, one example that defeats an overstatement and a list of open hypotheses. Stop expanding your scope at that point.

## What to send back

Use the smallest clean dependency closure for each change. Build only affected targets during iteration. Retry memory-heavy modules individually. Run the experimental Core, review, rounds and proof checks on the integrated branch, plus the isolated Mathlib targets and kernel or axiom checks. Keep existing failures separate and reproduce any claimed baseline failure on the pinned parent. A timeout leaves the unfinished targets unverified.

Send one short handoff with immutable commits, exact commands, theorem names, imported file counts, quantitative errors and a table marking each claim **proved**, **conditional**, or **open**. Include the smallest remaining blocker and the next lemma. Do not wait for approval between milestones unless the intended relation or a Core interface genuinely needs to change.
