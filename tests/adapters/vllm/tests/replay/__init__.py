from verity_vllm.dispatch.target_profile import TargetProfile

#: the target the suite's hand-built run headers declare (`profile["target"]`): the sm_89 card, batch invariant
SYNTHETIC_TARGET = TargetProfile.default().to_json()
