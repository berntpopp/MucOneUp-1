"""Tests for Galton-Watson cycle-branching PCR unit stutter and molecule size guards."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from muc_one_up.read_simulator.molecules import (
    MoleculeModel,
    build_amplicon_molecules,
    iter_amplicon_molecules,
)
from muc_one_up.read_simulator.pcr_branching import (
    _downsample_counts,
    _draw_binomial,
    sample_pcr_branching,
)

UNIT = "GCCCACGGTGTCACCTCGGCCCCGGACACCAGGCCGGCCCCGGGCTCCACCGCCCCCCCA"  # 60 bp
AMPLICON = "TTTTTGGGGG" + (UNIT * 30) + "GGGGGTTTTT"
BOUNDS = list(range(10, 10 + (30 * 60) + 1, 60))


def test_molecules_module_stays_below_560_lines() -> None:
    molecules_path = (
        Path(__file__).resolve().parents[2] / "muc_one_up" / "read_simulator" / "molecules.py"
    )
    line_count = len(molecules_path.read_text().splitlines())
    assert line_count < 560, f"molecules.py has {line_count} lines (limit < 560)"


def test_independent_mode_is_default_and_unchanged() -> None:
    model = MoleculeModel.from_dict(
        {
            "forward_frac": 0.5,
            "smear_rate": 0.1,
            "unit_stutter_rate": 0.002,
            "unit_stutter_pmf": {"-1": 0.8, "1": 0.2},
        }
    )
    assert model.pcr_stutter_mode == "independent"
    explicit = MoleculeModel.from_dict(
        {
            "forward_frac": 0.5,
            "smear_rate": 0.1,
            "unit_stutter_rate": 0.002,
            "unit_stutter_pmf": {"-1": 0.8, "1": 0.2},
            "pcr_stutter_mode": "independent",
        }
    )
    a = build_amplicon_molecules([AMPLICON], [200], model, random.Random(17), unit_bounds=[BOUNDS])
    b = build_amplicon_molecules(
        [AMPLICON], [200], explicit, random.Random(17), unit_bounds=[BOUNDS]
    )
    assert a == b


def test_cycle_branching_deterministic_for_seed() -> None:
    model = MoleculeModel(
        forward_frac=0.5,
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=22,
        pcr_cycle_efficiency=0.9,
        pcr_initial_templates=15,
        pcr_slip_rate_per_cycle=0.01,
        unit_stutter_pmf=((-2, 0.2), (-1, 0.7), (1, 0.1)),
    )
    a = build_amplicon_molecules([AMPLICON], [400], model, random.Random(42), unit_bounds=[BOUNDS])
    b = build_amplicon_molecules([AMPLICON], [400], model, random.Random(42), unit_bounds=[BOUNDS])
    c = build_amplicon_molecules([AMPLICON], [400], model, random.Random(99), unit_bounds=[BOUNDS])
    assert a == b
    assert a != c


def test_cycle_branching_preserves_outer_flanking_repeats_and_noncanonical_units() -> None:
    mut_unit = UNIT + "C"
    snp_unit = "T" + UNIT[1:]
    units = [UNIT] * 4 + [mut_unit] + [UNIT] * 3 + [snp_unit] + [UNIT] * 4  # 13 units
    amplicon = "TTTTT" + "".join(units) + "GGGGG"
    bounds = [5]
    for unit in units:
        bounds.append(bounds[-1] + len(unit))

    model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=18,
        pcr_cycle_efficiency=0.9,
        pcr_initial_templates=10,
        pcr_slip_rate_per_cycle=0.03,
        unit_stutter_pmf=((-1, 0.8), (1, 0.2)),
        unit_stutter_interior_margin=0,  # cycle_branching must still protect unit 0 and N-1
        unit_stutter_skip_noncanonical=True,
    )
    mols = build_amplicon_molecules(
        [amplicon],
        [800],
        model,
        random.Random(11),
        unit_bounds=[bounds],
        canonical_repeats=[UNIT],
    )
    slipped = [m for m in mols if m.detail.startswith("unit_stutter:")]
    assert len(slipped) > 50
    for mol in slipped:
        assert mol.kind == "smear"
        assert mol.seq.startswith("TTTTT" + UNIT)
        assert mol.seq.endswith(UNIT + "GGGGG")
        assert mut_unit in mol.seq
        assert snp_unit in mol.seq
        for part in mol.detail.split(","):
            span = part.split(":")[2]
            a, b = map(int, span.split("-"))
            assert a >= bounds[1] and b <= bounds[-2]


def test_early_cycle_jackpot_vs_polyclonal_diversity() -> None:
    """Small initial template count yields monoclonal jackpots; large T0 yields polyclonal shadows."""
    jackpot_model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=22,
        pcr_cycle_efficiency=0.92,
        pcr_initial_templates=4,
        pcr_slip_rate_per_cycle=0.015,
        unit_stutter_pmf=((-1, 1.0),),
    )
    polyclonal_model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=22,
        pcr_cycle_efficiency=0.92,
        pcr_initial_templates=2000,
        pcr_slip_rate_per_cycle=0.015,
        unit_stutter_pmf=((-1, 1.0),),
    )
    # Herfindahl clonal concentration sum((c_i / total_slipped)^2) is markedly higher for jackpots.
    hhi_jackpot: list[float] = []
    hhi_polyclonal: list[float] = []
    for seed in range(25):
        j_mols = build_amplicon_molecules(
            [AMPLICON], [1500], jackpot_model, random.Random(seed), unit_bounds=[BOUNDS]
        )
        p_mols = build_amplicon_molecules(
            [AMPLICON], [1500], polyclonal_model, random.Random(seed), unit_bounds=[BOUNDS]
        )
        j_counts = Counter(m.detail for m in j_mols if m.detail)
        p_counts = Counter(m.detail for m in p_mols if m.detail)
        j_tot, p_tot = sum(j_counts.values()), sum(p_counts.values())
        if j_tot > 0:
            hhi_jackpot.append(sum((c / j_tot) ** 2 for c in j_counts.values()))
        if p_tot > 0:
            hhi_polyclonal.append(sum((c / p_tot) ** 2 for c in p_counts.values()))
    assert sum(hhi_jackpot) / len(hhi_jackpot) > 1.8 * (sum(hhi_polyclonal) / len(hhi_polyclonal))
    # Polyclonal runs have many distinct interior units slipped across the sample.
    p_example = build_amplicon_molecules(
        [AMPLICON], [1500], polyclonal_model, random.Random(3), unit_bounds=[BOUNDS]
    )
    assert len({m.detail for m in p_example if m.detail}) >= 20


def test_single_and_small_depth_and_large_depth_bounded() -> None:
    model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=25,
        pcr_cycle_efficiency=0.88,
        pcr_initial_templates=20,
        pcr_slip_rate_per_cycle=0.009,
        unit_stutter_pmf=((-2, 0.2), (-1, 0.8)),
    )
    single = build_amplicon_molecules(
        [AMPLICON], [1], model, random.Random(5), unit_bounds=[BOUNDS]
    )
    assert len(single) == 1 and single[0].hap == 1

    # Small cycles where final pool < requested depth falls back to weighted sampling cleanly.
    tiny_cycles = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=2,
        pcr_cycle_efficiency=0.8,
        pcr_initial_templates=3,
        pcr_slip_rate_per_cycle=0.1,
    )
    drawn = build_amplicon_molecules(
        [AMPLICON], [80], tiny_cycles, random.Random(7), unit_bounds=[BOUNDS]
    )
    assert len(drawn) == 80

    # Depth exceeding _MAX_POOL_CAP (32768) still completes cleanly in bounded pool memory.
    large_sample = sample_pcr_branching(
        AMPLICON,
        BOUNDS,
        40000,
        pcr_cycles=20,
        pcr_cycle_efficiency=0.9,
        pcr_initial_templates=20,
        pcr_slip_rate_per_cycle=0.005,
        unit_stutter_pmf=((-1, 1.0),),
        interior_margin=1,
        skip_noncanonical=False,
        rng=random.Random(9),
    )
    assert len(large_sample) == 40000


def test_short_vntr_and_zero_slip_rate_stay_full() -> None:
    short_amp = "TTTTT" + (UNIT * 2) + "GGGGG"
    short_bounds = [5, 65, 125]
    model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=20,
        pcr_cycle_efficiency=0.9,
        pcr_initial_templates=10,
        pcr_slip_rate_per_cycle=0.5,
    )
    mols = build_amplicon_molecules(
        [short_amp], [50], model, random.Random(1), unit_bounds=[short_bounds]
    )
    assert all(m.kind == "full" and m.seq == short_amp and m.detail == "" for m in mols)

    zero_slip = MoleculeModel(pcr_stutter_mode="cycle_branching", pcr_slip_rate_per_cycle=0.0)
    mols_no_bounds = build_amplicon_molecules([AMPLICON], [20], zero_slip, random.Random(1))
    assert all(m.kind == "full" and m.seq == AMPLICON for m in mols_no_bounds)


def test_cycle_branching_requires_unit_bounds_and_handles_zero_count_hap() -> None:
    model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_slip_rate_per_cycle=0.01,
    )
    with pytest.raises(ValueError, match="unit_bounds"):
        build_amplicon_molecules([AMPLICON], [10], model, random.Random(1))

    mols = list(
        iter_amplicon_molecules(
            [AMPLICON, AMPLICON],
            [30, 0],
            model,
            random.Random(4),
            unit_bounds=[BOUNDS, BOUNDS],
        )
    )
    assert len(mols) == 30 and all(m.hap == 1 for m in mols)


def test_compound_multi_cycle_slippage_preserves_unit_length_and_details() -> None:
    model = MoleculeModel(
        pcr_stutter_mode="cycle_branching",
        pcr_cycles=12,
        pcr_cycle_efficiency=0.95,
        pcr_initial_templates=10,
        pcr_slip_rate_per_cycle=0.25,
        unit_stutter_pmf=((-1, 0.8), (1, 0.2)),
    )
    mols = build_amplicon_molecules(
        [AMPLICON], [300], model, random.Random(19), unit_bounds=[BOUNDS]
    )
    multi = [m for m in mols if "," in m.detail]
    assert multi, "expected multi-cycle compound slippage events at high slip rate"
    for mol in multi:
        parts = mol.detail.split(",")
        assert all(p.startswith("unit_stutter:") for p in parts)
        net_k = sum(int(p.split(":")[1]) for p in parts)
        assert len(mol.seq) == len(AMPLICON) + net_k * 60


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"pcr_stutter_mode": "invalid"}, "pcr_stutter_mode"),
        ({"pcr_cycles": 0}, "pcr_cycles"),
        ({"pcr_cycles": True}, "pcr_cycles"),
        ({"pcr_initial_templates": 0}, "pcr_initial_templates"),
        ({"pcr_initial_templates": False}, "pcr_initial_templates"),
        ({"pcr_cycle_efficiency": 1.1}, "pcr_cycle_efficiency"),
        ({"pcr_cycle_efficiency": True}, "pcr_cycle_efficiency"),
        ({"pcr_slip_rate_per_cycle": -0.01}, "pcr_slip_rate_per_cycle"),
        ({"pcr_slip_rate_per_cycle": True}, "pcr_slip_rate_per_cycle"),
    ],
)
def test_pcr_branching_model_validation(bad: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MoleculeModel.from_dict(bad)


def test_binomial_and_hypergeometric_helpers() -> None:
    rng = random.Random(123)
    draws = [_draw_binomial(200, 0.08, rng) for _ in range(1000)]
    assert sum(draws) / len(draws) == pytest.approx(16.0, abs=0.4)
    draws_hi = [_draw_binomial(200, 0.9, rng) for _ in range(1000)]
    assert sum(draws_hi) / len(draws_hi) == pytest.approx(180.0, abs=0.4)
    assert _draw_binomial(10, 0.0, rng) == 0
    assert _draw_binomial(10, 1.0, rng) == 10

    counts = {0: 300, 1: 40, 2: 10}
    sub = _downsample_counts(counts, 350, 100, rng)
    assert sum(sub.values()) == 100
    assert all(0 <= sub.get(k, 0) <= v for k, v in counts.items())
    assert _downsample_counts(counts, 350, 350, rng) == counts
    assert _downsample_counts(counts, 350, 0, rng) == {}
