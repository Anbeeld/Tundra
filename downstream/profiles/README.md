# Candidate profiles

The matrix is a planning input. All entries are experimental. A null
sha256, a placeholder or a missing passport means the profile is not
qualified. min_vram_gib is the board class per card, not available memory.
Logical device numbers start at zero inside the assigned lane. Vision is
a requested placement, subject to backend support and a matching tower.
Resolve weights, flags, placement and the matching tokenizer before use.

    python3 downstream/profiles/validate.py
    python3 downstream/profiles/validate.py --w5 configs/ampere-profiles --export /tmp/overlap.json
    python3 configs/ampere-profiles/validate_profiles.py /tmp/overlap.json

All rows carry the same required_features as the release profiles.
Vision must select CPU or GPU. The four features, strict ID parity and
mean KL below 0.01 against FP32 on the same weights are qualification
requirements. The validator checks the overlap by default.

The optional export contains the existing strict and fast-adaptive W5
templates for six families on one, two and four RTX 3090 cards. It checks
the canonical target in invariants.w5_target. The selected Nano, Glimmer
and Hy4.1 executables are separate build variants. Validate the final
executable and weights in the release passport. RTX 3060 and Looped are
outside that schema. No W5 schema change is required.
