"""Unit and Harbor integration tests for the Observation-Fiber baseline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from baselines.observation_fiber.confounder_warrants import (
    audit_confounder_warrants,
    cpi_diabetes_autoimmune_confirmed,
    observation_fiber,
    ra_synovial_lymphoid_call,
    sjogren_salivary_treg_warranted,
    verify_monotone_refinement,
    warrants,
)
from baselines.observation_fiber.solve_sample_evals import (
    ib_methyl_state,
    kernel_exact_perm_test,
    kernel_spatial_medulla_lymphoid,
    solve_task_dir,
)
from sample_evals.verify_deterministic import grade_task_deterministic

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_EVALS = REPO_ROOT / "sample_evals"


def test_no_confounded_law_and_monotone_refinement() -> None:
    # 4-state reversible system `(true_autoimmune, exogenous_insulin_confounder)`:
    states = [(False, False), (False, True), (True, False), (True, True)]
    coarse_iaa = lambda s: s[0] or s[1]  # IAA+ whenever autoimmune OR on exogenous insulin
    is_endogenous_autoimmune = lambda s: s[0]

    # Coarse observation `IAA+` (`True`) leaves `(False, True)` in the fiber, so autoimmune call is unwarranted:
    assert observation_fiber(states, coarse_iaa, True) == [
        (False, True),
        (True, False),
        (True, True),
    ]
    assert not warrants(states, coarse_iaa, True, is_endogenous_autoimmune)

    # Refining observation with treatment history `(iaa_pos, on_insulin)` contracts `(True, False)` to a singleton:
    fine_obs = lambda s: (s[0] or s[1], s[1])
    assert warrants(states, fine_obs, (True, False), is_endogenous_autoimmune)
    for y_fine in [(False, False), (True, True), (True, False)]:
        assert verify_monotone_refinement(
            states, fine_obs, lambda pair: pair[0], y_fine, is_endogenous_autoimmune
        )


def test_three_autoimmunity_confounder_gates() -> None:
    confounded = audit_confounder_warrants(
        is_solid_tissue=True,
        used_foxp3_tsdr=False,
        lymph_density_bp=8500,
        has_bcell_core=False,
        on_exogenous_insulin=True,
        iaa_positive=True,
        non_insulin_autoab_count=0,
    )
    assert confounded == {
        "sjogren_treg_warranted": False,
        "ra_synovial_call": "infiltrate",
        "cpi_autoimmune_confirmed": False,
    }

    warranted = audit_confounder_warrants(
        is_solid_tissue=True,
        used_foxp3_tsdr=True,
        lymph_density_bp=8500,
        has_bcell_core=True,
        on_exogenous_insulin=True,
        iaa_positive=True,
        non_insulin_autoab_count=1,
    )
    assert warranted == {
        "sjogren_treg_warranted": True,
        "ra_synovial_call": "lymphoid_foci",
        "cpi_autoimmune_confirmed": True,
    }
    assert sjogren_salivary_treg_warranted(False, False) is True
    assert ra_synovial_lymphoid_call(800, True) == "uninflamed"
    assert cpi_diabetes_autoimmune_confirmed(False, True, 0) is True


def test_fixed_point_epigenetic_and_spatial_kernels() -> None:
    # Null copy-number haplotype (`1100 < 5500`) and genotype-swapped donor (`concordant=0`) both yield NONE (`0`):
    assert ib_methyl_state(1, 1100, 5500, 5520) == 0
    assert ib_methyl_state(0, 18000, 5500, 7390) == 0
    assert ib_methyl_state(1, 18000, 5500, 7190) == 2

    # Complete separation of asymmetric n=4 positive vs n=3 negative yields 1 / C(7, 4) = 1 / 35;
    # symmetric n=3 positive vs n=3 negative yields 2 / C(6, 3) = 2 / 20:
    perm_asym = kernel_exact_perm_test(
        [150000, 180000, 210000, 240000, 20000, 40000, 60000],
        [True, True, True, True, False, False, False],
    )
    assert perm_asym["extreme_splits"] == 1
    assert perm_asym["total_splits"] == 35

    perm_sym = kernel_exact_perm_test(
        [150000, 180000, 210000, 20000, 40000, 60000],
        [True, True, True, False, False, False],
    )
    assert perm_sym["extreme_splits"] == 2
    assert perm_sym["total_splits"] == 20

    sp = kernel_spatial_medulla_lymphoid(
        med_z_off=np.array([12000, 11500, 9000, 9000]),
        cor_z_off=np.array([9500, 9500, 12000, 9500]),
        pvs_z_off=np.array([9500, 9500, 9500, 12500]),
        nb_med_dom=np.array([1, 1, 0, 0]),
        b_core_bp=np.array([900, 100, 100, 100]),
        mat_t_bp=np.array([500, 500, 500, 500]),
        dp_cor_bp=np.array([300, 300, 1800, 300]),
        mtec_floor_off=9750,
        b_thresh_bp=650,
        mat_t_thresh_bp=1350,
        dp_ceil_bp=1200,
    )
    assert sp["medulla_spots"] == 2
    assert sp["call"] == "medulla"


def test_oracle_solve_sh_passes_deterministic_verifier() -> None:
    task_246761 = SAMPLE_EVALS / "eval-246761"
    solve_sh = (task_246761 / "solution" / "solve.sh").read_text(encoding="utf-8")
    json_body = solve_sh.split("<<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        ans_path = Path(tmp) / "analysis_output.json"
        ans_path.write_text(json_body, encoding="utf-8")
        res = grade_task_deterministic(task_246761, ans_path)
        assert res["deterministic_all_passed"] is True
        assert res["passed_checks"] == res["total_checks"] == 139


@pytest.mark.parametrize(
    "task_id,expected_det_checks,expected_schema_fields",
    [
        ("eval-246761", 139, 0),
        ("eval-257874", 0, 8),
        ("eval-257905", 32, 8),
    ],
)
def test_end_to_end_sample_evals_when_data_present(
    task_id: str, expected_det_checks: int, expected_schema_fields: int
) -> None:
    task_dir = SAMPLE_EVALS / task_id
    data_files = [
        p for p in (task_dir / "environment" / "task_data").iterdir() if p.name != ".gitkeep"
    ]
    if not data_files:
        pytest.skip(f"Task data not downloaded for {task_id}; run ./sample_evals/fetch_data.sh")

    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "analysis_output.json"
        solve_res = solve_task_dir(task_dir, out_json)
        assert solve_res["task_id"] == task_id
        assert json.loads(out_json.read_text(encoding="utf-8"))

        grade_res = grade_task_deterministic(task_dir, out_json)
        assert grade_res["deterministic_all_passed"] is True, grade_res["missing_rubric_fields"]
        assert (
            grade_res["deterministic_field_checks_passed"]
            == grade_res["deterministic_field_checks_total"]
            == expected_det_checks
        )
        assert (
            grade_res["rubric_schema_fields_present"]
            == grade_res["rubric_schema_fields_total"]
            == expected_schema_fields
        )
