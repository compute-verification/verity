module

public import Properties.Onsite.Store
public import Proofs.Properties.Onsite.BandwidthList
public import Proofs.Properties.Onsite.SpaceList
public import Proofs.Properties.Remote.Ties

/-!
# On site's spec is sound for PoUS's and PoUB's runs on one store: the proofs

An entry's last round holds, beside its own spec's check, the case its run makes to the statement's value at each of
its readers (`Core.Composition.entry`), so where it accepts, that holds at what the verifier holds at the last round
(`Properties.Remote.Joined.entry_held`), and each value a reader reads is the statement's
(`Properties.Remote.Joined.named_ok`, `named_one`). PoUS's one reader is its commitment's root and PoUB's its
registration's root, both under `store` (`readers_space`, `readers_bandwidth`); PoUS's case's commitment is the
setup's outputs its parameters name (`case_setup`), and PoUB's the registration its parameters hold
(`case_registration`). That is `spaceTied_of_accepted` and `bandwidthTied_of_accepted`; then as for each entry's run,
the entry as on site's list holds it (`spaceTied_listed`, `bandwidthTied_listed`), on site's list
(`Properties.Onsite.Space.spaceList`, `Properties.Onsite.Bandwidth.bandwidthList`) and on site's spec
(`Properties.Onsite.onsiteSound`) are sound for it, and on site's spec for the two together (`Core.Spec.soundForAnd`),
on the one statement the verifier holds at place 0 (`storeHolds`).
-/

@[expose] public section

namespace Properties.Onsite.Store

open Core Core.Spec
open Lean (Json)

theorem readers_space :
    Composition.readers Core.Onsite.tied Core.Onsite.ties PousVerifier.RunProtocol.protocol =
    [(Core.Onsite.store.what, fun k =>
      (PousVerifier.RunProtocol.decodeCommitment k.commitment).toOption.map ([·.root]))] := by
  rfl

theorem readers_bandwidth :
    Composition.readers Core.Onsite.tied Core.Onsite.ties Poub.P2Protocol.protocol =
    [(Core.Onsite.store.what, fun k =>
      (Poub.P2Protocol.decodeCommitment k.commitment).toOption.map ([·.held.reg.root]))] := by
  rfl

theorem case_setup {pp : PousVerifier.RunSpec.Params} {held : Held} {a b c : ByteArray}
    (h : PousVerifier.RunSpec.case pp held = .ok (a, b, c)) : PousVerifier.RunSpec.text pp.setup.toJson = .ok b := by
  unfold PousVerifier.RunSpec.case at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals (try cases h)
  all_goals simp_all

theorem case_registration {pp : Poub.P2RunSpec.Params} {held : Held} {a b c : ByteArray}
    (h : Poub.P2RunSpec.case pp held = .ok (a, b, c)) : b = pp.registration := by
  unfold Poub.P2RunSpec.case at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals (try cases h)
  all_goals simp_all

/-- **An accepting last move of PoUS's entry ties PoUS's parameters** to the statement's values. -/
theorem spaceTied_of_accepted {q : PousVerifier.RunSpec.Params} {x : Composition.Stated} {log : Log}
    (hA : Accepted Core.Onsite.space.hosted.spec q x (resultOf log).log) : SpaceTied x.values q := by
  simp only [Core.Onsite.space, Composition.Entry.ofRun] at hA
  obtain ⟨held, d, τ, h', rfl, -, hx⟩ := Properties.Remote.Joined.entry_held Space.spec _root_.id _ _ q x _ hA
  cases hcase : PousVerifier.RunSpec.case q h' with
  | error why => simp [hcase, bind, Except.bind] at hx
  | ok abc =>
  obtain ⟨a₁, a₂, a₃⟩ := abc
  have hs := case_setup hcase
  simp only [hcase, bind, Except.bind, pure, Except.pure] at hx
  rw [readers_space] at hx
  cases hc : PousVerifier.RunProtocol.decodeCommitment a₂ with
  | error why =>
    obtain ⟨v, -, got, hg, -⟩ := Properties.Remote.Joined.named_ok hx _ (List.mem_cons_self ..)
    simp [Except.toOption, hc] at hg
  | ok c =>
    exact ⟨a₂, hs, c, hc,
      Properties.Remote.Joined.named_one hx (List.mem_cons_self ..) (by simp [Except.toOption, hc])⟩

/-- **An accepting last move of PoUB's entry ties PoUB's parameters** to the statement's values. -/
theorem bandwidthTied_of_accepted {q : Poub.P2RunSpec.Params} {x : Composition.Stated} {log : Log}
    (hA : Accepted Core.Onsite.bandwidth.hosted.spec q x (resultOf log).log) : BandwidthTied x.values q := by
  simp only [Core.Onsite.bandwidth, Composition.Entry.ofRun] at hA
  obtain ⟨held, d, τ, h', rfl, -, hx⟩ :=
    Properties.Remote.Joined.entry_held Bandwidth.spec _root_.id _ _ q x _ hA
  cases hcase : Poub.P2RunSpec.case q h' with
  | error why => simp [hcase, bind, Except.bind] at hx
  | ok abc =>
  obtain ⟨a₁, a₂, a₃⟩ := abc
  have hr := case_registration hcase
  simp only [hcase, bind, Except.bind, pure, Except.pure] at hx
  rw [readers_bandwidth] at hx
  subst hr
  cases hc : Poub.P2Protocol.decodeCommitment q.registration with
  | error why =>
    obtain ⟨v, -, got, hg, -⟩ := Properties.Remote.Joined.named_ok hx _ (List.mem_cons_self ..)
    simp [Except.toOption, hc] at hg
  | ok c =>
    exact ⟨c, hc, Properties.Remote.Joined.named_one hx (List.mem_cons_self ..) (by simp [Except.toOption, hc])⟩

/-- **PoUS's entry, as on site's list holds it, is sound at 0** for `SpaceTied` of the parameters it takes from the
statement. -/
theorem spaceTied_listed (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.space.listed.spec.SoundFor pp x device fuel
      (fun _ => ∃ q, Core.Onsite.space.paramsIn pp x = .ok q ∧ SpaceTied x.values q) 0 :=
  Properties.Remote.listedSound Core.Onsite.space (fun q x _ => SpaceTied x.values q)
    (fun q x => soundOfAccepted Core.Onsite.space.hosted.spec q x (fun _ => SpaceTied x.values q) fun _ hA =>
      spaceTied_of_accepted hA) pp x device fuel

/-- **PoUB's entry, as on site's list holds it, is sound at 0** for `BandwidthTied` of the parameters it takes from
the statement. -/
theorem bandwidthTied_listed (pp : Json) (x : Composition.Stated) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Core.Onsite.bandwidth.listed.spec.SoundFor pp x device fuel
      (fun _ => ∃ q, Core.Onsite.bandwidth.paramsIn pp x = .ok q ∧ BandwidthTied x.values q) 0 :=
  Properties.Remote.listedSound Core.Onsite.bandwidth (fun q x _ => BandwidthTied x.values q)
    (fun q x => soundOfAccepted Core.Onsite.bandwidth.hosted.spec q x (fun _ => BandwidthTied x.values q)
      fun _ hA => bandwidthTied_of_accepted hA) pp x device fuel

theorem storeHolds : StoreHolds := by
  intro pp x device fuel
  have hS := onsiteSound 2
    (fun pp x _ => ∃ q, Core.Onsite.space.paramsIn pp.2.2.1 (x.stated Core.Onsite.space.hosted.spec.id) = .ok q ∧
      SpaceTied x.values q)
    (fun _ _ _ _ _ h => h)
    (fun pp _ device fuel => Space.spaceList (fun q x _ => SpaceTied x.values q) spaceTied_listed pp _ device fuel)
    pp x device fuel
  have hB := onsiteSound 4
    (fun pp x _ => ∃ q, Core.Onsite.bandwidth.paramsIn pp.2.2.2.2.1
      (x.stated Core.Onsite.bandwidth.hosted.spec.id) = .ok q ∧ BandwidthTied x.values q)
    (fun _ _ _ _ _ h => h)
    (fun pp _ device fuel => Bandwidth.bandwidthList (fun q x _ => BandwidthTied x.values q) bandwidthTied_listed pp _
      device fuel)
    pp x device fuel
  have h := soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 0 hS hB
  refine soundForMono Core.Onsite.list.spec pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, hs⟩, ⟨e', he', y', hy', hb⟩⟩
  obtain rfl : e' = e := Option.some.inj (he'.symm.trans he)
  obtain rfl : y' = y := Except.ok.inj (hy'.symm.trans hy)
  exact ⟨e', he', y', hy', hs, hb⟩

end Properties.Onsite.Store
