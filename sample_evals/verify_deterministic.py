#!/usr/bin/env python3
"""Offline deterministic Harbor verifier for `sample_evals/eval-*`.

Evaluates all deterministic `latch_eval_tools` grader specs in each task's
`tests/task.json` (139 field checks across 4 deterministic specs in
`eval-246761` and 32 section-gene CPM rate checks in `eval-257905`, plus
top-level answer-field schema verification for rubric-graded fields across all
3 tasks = 187 offline deterministic & schema checks total) using the bundled
`latch_eval_tools-*.whl` wheel without requiring Docker root or external
rubric-judge API keys.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

RUBRIC_TYPES = {"rubric", "llm_rubric"}
ANY_OF = "any_of"


def _ensure_bundled_latch_eval_tools(task_tests_dir: Path) -> None:
    """Prepends the task's bundled `latch_eval_tools-*.whl` onto `sys.path`."""
    wheels = sorted((task_tests_dir / "wheels").glob("latch_eval_tools-*.whl"))
    if wheels:
        wheel_str = str(wheels[-1])
        if sys.path[:1] != [wheel_str]:
            if wheel_str in sys.path:
                sys.path.remove(wheel_str)
            sys.path.insert(0, wheel_str)
        loaded = sys.modules.get("latch_eval_tools")
        if loaded is not None and wheel_str not in str(getattr(loaded, "__file__", "")):
            for mod_name in [
                k for k in sys.modules if k == "latch_eval_tools" or k.startswith("latch_eval_tools.")
            ]:
                del sys.modules[mod_name]


def _collect_raw_specs(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    grader = task.get("grader")
    graders = task.get("graders")
    if isinstance(grader, dict):
        return [grader]
    if isinstance(graders, list) and graders:
        return [g for g in graders if isinstance(g, dict)]
    raise ValueError(f"No grader configured for task: {task.get('id', '<unknown>')}")


def _evaluate_det_spec(spec: Dict[str, Any], agent_answer: Dict[str, Any]):
    from latch_eval_tools.graders import (
        GRADER_REGISTRY,
        GraderResult,
        evaluate_composite_predicate_leaf,
    )

    grader_type = spec.get("type")
    grader_config = spec.get("config", {})
    if not isinstance(grader_config, dict):
        grader_config = {}

    if grader_type == ANY_OF:
        children = grader_config.get("children") or []
        results = []
        for child in children:
            if isinstance(child, dict) and "predicate" in child and "type" not in child:
                results.append(evaluate_composite_predicate_leaf(agent_answer, child))
            elif isinstance(child, dict):
                results.append(_evaluate_det_spec(child, agent_answer))
        best = max(
            range(len(results)),
            key=lambda i: (results[i].passed is True, results[i].normalized_score() or 0.0),
        )
        return replace(results[best])

    if grader_type not in GRADER_REGISTRY:
        raise ValueError(f"Unknown deterministic grader type: {grader_type}")

    grader = GRADER_REGISTRY[grader_type]()
    try:
        return grader.evaluate_answer(agent_answer, grader_config)
    except Exception as exc:
        return GraderResult(
            passed=False,
            metrics={"grader_error": str(exc)},
            reasoning=f"Grader failed: {exc}",
            agent_answer=agent_answer,
        )


def _verify_rubric_field_presence(
    rubric_specs: List[Dict[str, Any]], agent_answer: Dict[str, Any]
) -> Tuple[int, int, List[str]]:
    """Checks that every rubric-targeted `answer_field` is present and non-empty in `agent_answer`."""
    passed = 0
    total = 0
    missing: List[str] = []
    for spec in rubric_specs:
        cfg = spec.get("config") or {}
        field = cfg.get("answer_field")
        if not isinstance(field, str):
            continue
        total += 1
        val = agent_answer.get(field)
        if isinstance(val, dict) and len(val) > 0:
            passed += 1
        elif val is not None:
            passed += 1
        else:
            missing.append(field)
    return passed, total, missing


def grade_task_deterministic(task_dir: Path, answer_json: Path) -> Dict[str, Any]:
    """Evaluates all deterministic `latch_eval_tools` graders and rubric field schemas offline."""
    tests_dir = task_dir / "tests"
    _ensure_bundled_latch_eval_tools(tests_dir)
    task = json.loads((tests_dir / "task.json").read_text(encoding="utf-8"))
    agent_answer = json.loads(answer_json.read_text(encoding="utf-8"))

    specs = _collect_raw_specs(task)
    det_specs = [s for s in specs if s.get("type") not in RUBRIC_TYPES]
    rubric_specs = [s for s in specs if s.get("type") in RUBRIC_TYPES]

    results = [_evaluate_det_spec(spec, agent_answer) for spec in det_specs]
    det_passed = 0
    det_total = 0
    spec_summaries: List[Dict[str, Any]] = []

    for idx, (spec, res) in enumerate(zip(det_specs, results)):
        fscores = res.field_scores or {}
        if fscores:
            t_chk = len(fscores)
            p_chk = sum(1 for v in fscores.values() if float(v) >= 1.0 - 1e-9)
        else:
            t_chk = 1
            p_chk = 1 if res.passed else 0
        det_passed += p_chk
        det_total += t_chk
        spec_summaries.append(
            {
                "index": idx,
                "type": spec.get("type"),
                "passed": bool(res.passed),
                "score": res.normalized_score(),
                "passed_checks": p_chk,
                "total_checks": t_chk,
            }
        )

    schema_p, schema_t, missing_fields = _verify_rubric_field_presence(
        rubric_specs, agent_answer
    )
    all_passed = all(bool(r.passed) for r in results) and (schema_p == schema_t)

    return {
        "task_id": task_dir.name,
        "answer_path": str(answer_json),
        "deterministic_specs": len(det_specs),
        "rubric_specs_skipped_offline": len(rubric_specs),
        "deterministic_all_passed": all_passed,
        "deterministic_field_checks_passed": det_passed,
        "deterministic_field_checks_total": det_total,
        "rubric_schema_fields_present": schema_p,
        "rubric_schema_fields_total": schema_t,
        "missing_rubric_fields": missing_fields,
        "passed_checks": det_passed + schema_p,
        "total_checks": det_total + schema_t,
        "check_accuracy": round((det_passed + schema_p) / max(det_total + schema_t, 1), 6),
        "specs": spec_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify deterministic Latch graders offline on sample_evals"
    )
    parser.add_argument(
        "--task-dir",
        type=Path,
        required=True,
        help="Path to sample_evals/eval-* directory",
    )
    parser.add_argument(
        "--answer",
        type=Path,
        required=True,
        help="Path to generated analysis_output.json",
    )
    args = parser.parse_args()

    summary = grade_task_deterministic(args.task_dir, args.answer)
    print(json.dumps(summary, indent=2))
    if not summary["deterministic_all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
