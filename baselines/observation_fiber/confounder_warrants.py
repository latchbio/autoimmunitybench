"""Observation-fiber biological confounder warrants for ImmuneBench-Autoimmunity.

Mirrors the constructive De Morgan cubical type theory theorems in
`avikj/immunebench-hyperactivity` (`immunebench.hypercubical` /
`immunebench-engine.hypercubical`):

1. `no-observed-law` lifted to confounded assays (`ib-thm-no-confounded-law`):
   when an unconfounded patient state `(signal=True, confounded=False)` and a
   confounded state `(signal=True, confounded=True)` project to the same coarse
   assay observation `y`, no downstream classifier factoring solely through `y`
   can agree with the post-confounder biological truth across both branches of
   the observation fiber `Fib_o(y)`.
2. `Warrants(o, y, P)` (`ib-thm-warrants-refine`): a biological call `P` is
   warranted at observation `y` iff `P(s)` holds across every unfalsified state
   `s` in `Fib_o(y)`. Refining `o` with a confounder-resolving modality
   monotonically enlarges the set of warranted calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence, TypeVar

S = TypeVar("S")
Y = TypeVar("Y")


@dataclass(frozen=True)
class BioStandpoint:
    """Biological standpoint `(assay_signal_bp, background_floor_bp, lineage_spec_bp, confounder_cleared)`."""

    assay_signal_bp: int
    background_floor_bp: int
    lineage_specificity_bp: int
    confounder_cleared: bool


def observation_fiber(states: Sequence[S], observe: Callable[[S], Y], y: Y) -> list[S]:
    """Exact preimage `Fib_o(y) = {s in states : o(s) == y}` without prior weighting."""
    return [s for s in states if observe(s) == y]


def warrants(
    states: Sequence[S],
    observe: Callable[[S], Y],
    y: Y,
    predicate: Callable[[S], bool],
) -> bool:
    """Universal fiber warrant: `True` iff `Fib_o(y)` is non-empty and `predicate` holds on all `s in Fib_o(y)`."""
    fib = observation_fiber(states, observe, y)
    return bool(fib) and all(predicate(s) for s in fib)


def sjogren_salivary_treg_warranted(is_solid_tissue: bool, used_foxp3_tsdr: bool) -> bool:
    """Sjögren's syndrome salivary biopsy Treg estimation (`ib-sjogren-treg-warranted`).

    On solid salivary gland tissue (`is_solid_tissue=True`), purified-blood
    methylation deconvolution references leave tissue-resident epithelial/stromal
    methylation unidentifiable in the fiber; a Treg proportion call is warranted
    only when read from the lineage-specific `FOXP3` TSDR demethylation locus.
    """
    return used_foxp3_tsdr if is_solid_tissue else True


def ra_synovial_lymphoid_call(lymph_density_bp: int, has_bcell_core: bool) -> str:
    """Rheumatoid arthritis synovial spatial organization (`ib-ra-tls-call`).

    Ectopic lymphoid organization (`lymphoid_foci`) requires a structural
    `MS4A1+/CXCL13+` B-cell follicular core (`has_bcell_core=True`); dense
    `T`-cell or plasma-cell patches without a B-cell core are `infiltrate`.
    """
    if lymph_density_bp < 1500:
        return "uninflamed"
    return "lymphoid_foci" if has_bcell_core else "infiltrate"


def cpi_diabetes_autoimmune_confirmed(
    on_exogenous_insulin: bool,
    iaa_positive: bool,
    non_insulin_autoab_count: int,
) -> bool:
    """Checkpoint-inhibitor-induced diabetes repeat serology (`ib-cpi-autoimmune-confirmed`).

    Once exogenous insulin therapy has started (`on_exogenous_insulin=True`),
    anti-insulin antibody (`IAA`) positivity cannot separate endogenous islet
    autoimmunity from therapeutic insulin immunization (`Fib_o(IAA+)` contains
    both branches). Autoimmune confirmation requires >= 1 non-insulin islet
    autoantibody (`GAD65`, `IA-2`, `ZnT8`) or pre-insulin `IAA` positivity.
    """
    if non_insulin_autoab_count > 0:
        return True
    if on_exogenous_insulin:
        return False
    return iaa_positive


def audit_confounder_warrants(
    *,
    is_solid_tissue: bool,
    used_foxp3_tsdr: bool,
    lymph_density_bp: int,
    has_bcell_core: bool,
    on_exogenous_insulin: bool,
    iaa_positive: bool,
    non_insulin_autoab_count: int,
) -> dict[str, object]:
    """Evaluates all three ImmuneBench-Autoimmunity confounder gates simultaneously."""
    return {
        "sjogren_treg_warranted": sjogren_salivary_treg_warranted(
            is_solid_tissue, used_foxp3_tsdr
        ),
        "ra_synovial_call": ra_synovial_lymphoid_call(lymph_density_bp, has_bcell_core),
        "cpi_autoimmune_confirmed": cpi_diabetes_autoimmune_confirmed(
            on_exogenous_insulin, iaa_positive, non_insulin_autoab_count
        ),
    }


def verify_monotone_refinement(
    states: Iterable[S],
    fine_obs: Callable[[S], object],
    coarsen: Callable[[object], Y],
    fine_y: object,
    predicate: Callable[[S], bool],
) -> bool:
    """Verifies `warrants-refine`: `Warrants(g o o', g(y'), P) => Warrants(o', y', P)`."""
    pool = list(states)
    coarse_obs = lambda s: coarsen(fine_obs(s))
    coarse_warranted = warrants(pool, coarse_obs, coarsen(fine_y), predicate)
    if not coarse_warranted:
        return True
    return warrants(pool, fine_obs, fine_y, predicate)
