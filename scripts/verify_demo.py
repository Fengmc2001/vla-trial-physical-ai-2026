"""Re-score the published block-stacking run with only the Python standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "examples/validated_multistep_run"
sys.path.insert(0, str(ROOT / "src"))

from vla_trial.evaluation_multistep import evaluate_multistep_task, load_multistep_contract
from vla_trial.schema import parse_plan


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(actual, saved, field="evaluation"):
    """Tolerate platform rounding in derived distances, but never missing fields."""
    if type(actual) is not type(saved):
        raise ValueError(f"Different types at {field}")
    if isinstance(actual, dict):
        check(actual.keys() == saved.keys(), f"Different keys at {field}")
        for key, value in actual.items():
            compare(value, saved[key], f"{field}.{key}")
    elif isinstance(actual, list):
        check(len(actual) == len(saved), f"Different lengths at {field}")
        for i, (a, b) in enumerate(zip(actual, saved)):
            compare(a, b, f"{field}[{i}]")
    elif isinstance(actual, float):
        check(math.isclose(actual, saved, rel_tol=1e-12, abs_tol=1e-14), f"Mismatch at {field}")
    else:
        check(actual == saved, f"Mismatch at {field}")


def verify(run: Path = RUN) -> dict:
    task = load_multistep_contract(run / "task-contract.json")
    check(task == read(ROOT / "configs/tasks/multistep_stack_mixed.json"), "Task contract changed")
    output = read(run / "inference/model-output.json")
    check(output["instruction"] == task["instruction"], "Different instruction")
    digest = hashlib.sha256((run / "initial.png").read_bytes()).hexdigest()
    check(output["image_sha256"] == digest, "Different camera frame")
    planned = parse_plan(
        output["raw_output"], protected_ids=task["protected_ids"],
        allow_repeated_objects=True, max_actions=12
    ).to_dict()
    milestones = read(run / "action-milestones.json")
    check(planned == read(run / "inference/plan.json"), "Different parsed plan")
    check(planned == read(run / "executed-plan.json")["plan"], "Different executed plan")
    check(planned["actions"][:-1] == [m["action"] for m in milestones], "Action log mismatch")

    initial = read(run / "initial.json")["object_positions"]
    samples = read(run / "trajectory.json")
    check(samples[-1]["positions"] == read(run / "final.json")["object_positions"],
          "Final positions differ from the last sample")
    result = evaluate_multistep_task(task, initial, samples, milestones)
    check(result["success"], f"Failed checks: {result['violations']}")
    # execute.py labels a run with the original, unmodified prompt as a standard task.
    compare({**result, "evaluation_scope": "standard_task"}, read(run / "evaluation.json"))
    checks = result["milestone_results"]
    window = checks["stack_preserved_during_transport"]
    positions = [s["positions"] for s in samples
                 if window["started_s"] <= s["elapsed_s"] <= window["ended_s"]]
    check(len(positions) == window["sampled_instants"], "Transport interval mismatch")
    offset = max(math.dist(p[task["top_id"]][:2], p[task["base_id"]][:2]) for p in positions)

    # Move red briefly, then leave the final frame intact. A final-frame-only check would pass.
    altered = deepcopy(samples)
    altered[len(altered) // 2]["positions"]["red_block"][0] += 0.030
    control = evaluate_multistep_task(task, initial, altered, milestones)
    errors = [v["code"] for v in control["violations"]]
    check(not control["success"] and errors == ["protected_object_moved"],
          "The evaluator did not detect the temporary displacement")
    return {
        "actions": result["action_count"], "samples": result["sample_count"],
        "checks": {name: step["passed"] for name, step in checks.items()},
        "push_mm": checks["push_blue_outside_a"]["planar_displacement_m"] * 1000,
        "transport_samples": len(positions), "max_offset_mm": offset * 1000,
        "max_red_mm": result["protected_results"]["red_block"]["maximum_displacement_m"] * 1000,
        "negative_control": errors[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the metrics as JSON")
    args = parser.parse_args()
    try:
        v = verify()
    except (ValueError, KeyError, OSError, IndexError, TypeError) as err:
        print(f"Verification failed: {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(v, indent=2, allow_nan=False))
    else:
        print(f"Recorded run: {v['actions']} actions, {v['samples']:,} position samples")
        for label, passed in v["checks"].items():
            print(f"  {'PASS' if passed else 'FAIL'}  {label}")
        print(f"Push distance: {v['push_mm']:.3f} mm")
        print(f"Peak horizontal offset: {v['max_offset_mm']:.3f} mm "
              f"({v['transport_samples']} samples during transport)")
        print(f"Peak red displacement: {v['max_red_mm']:.6f} mm")
        print(f"Negative control: {v['negative_control']} (expected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
