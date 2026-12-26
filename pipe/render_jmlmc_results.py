"""Render completed revision run artifacts as LaTeX tables and response macros."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path


ARMS = {
    "hbb": "HBB baseline", "obb": "OBB baseline",
    "hbb_to_hbb_ft": r"HBB\(\to\)HBB, fine-tuned",
    "obb_to_hbb_ft": r"OBB\(\to\)HBB, fine-tuned",
    "hbb_to_hbb_frozen": r"HBB\(\to\)HBB, frozen",
    "obb_to_hbb_frozen": r"OBB\(\to\)HBB, frozen",
    "aux0": r"Auxiliary head, \(\lambda=0\)",
    "aux1": r"Auxiliary head, \(\lambda=1\)",
}
CONTRASTS = (
    ("hbb_to_hbb_ft", "obb_to_hbb_ft", "Fine-tuned transfer", "Fine"),
    ("hbb_to_hbb_frozen", "obb_to_hbb_frozen", "Frozen transfer", "Frozen"),
    ("aux0", "aux1", "Auxiliary angle loss", "Aux"),
    ("hbb", "obb_to_hbb_ft", "Fine-tuned transfer vs HBB", "FineBase"),
    ("hbb", "obb_to_hbb_frozen", "Frozen transfer vs HBB", "FrozenBase"),
    ("hbb", "aux1", "Auxiliary angle vs HBB", "AuxBase"),
)


def read(path):
    return json.loads(path.read_text())


def mean_sd(values):
    return rf"\({statistics.mean(values):.3f}\pm{statistics.pstdev(values):.3f}\)"


def interval(report):
    lo, hi = report["ci95"]
    return rf"\({report['delta_map5095']:+.3f}\;[{lo:+.3f},{hi:+.3f}]\)"


def tabular(columns, headers, rows):
    return [rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
            " & ".join(headers) + r" \\", r"\midrule",
            *(" & ".join(row) + r" \\" for row in rows),
            r"\bottomrule", r"\end{tabular}"]


def table(caption, label, columns, headers, rows):
    return [r"\begin{table}[htbp]", r"\centering", r"\small",
            rf"\caption{{{caption}}}\label{{{label}}}",
            *tabular(columns, headers, rows), r"\end{table}", ""]


def command(name, value):
    return rf"\newcommand{{\JMLMC{name}}}{{{value}}}"


def render(run, output):
    selection = read(run / "selection.json")
    selected = selection["degrees"]
    plan_file = run / "analysis_plan.json"
    plan = read(plan_file) if plan_file.is_file() else {}
    primary_seeds = plan.get("primary_seeds", [0, 1, 2])
    baseline_seeds = plan.get("baseline_seeds", [0, 1, 2])
    cohort = read(run / "cohort.json")["locked"]["test"]
    means = selection["validation_means"]
    label = r"\(0^\circ\)" if selected == 0 else r"\(\pm10^\circ\)"
    definitions = [command("Rotation", label),
                   command("ValZero", f"{means['0']:.5f}"),
                   command("ValTen", f"{means['10']:.5f}"),
                   command("SeedCount", str(len(primary_seeds)))]
    body = [
        r"Mean validation P1 mAP\(_{50:95}\) was \JMLMCValZero{} at \(0^\circ\) and "
        r"\JMLMCValTen{} at \(\pm10^\circ\). The selected rotation range was \JMLMCRotation{}.",
        "",
    ]
    if plan:
        body.append(
            r"The transfer and angle-loss effects at this budget were \JMLMCFine{} "
            r"for fine-tuned transfer, \JMLMCFrozen{} for frozen transfer, and "
            r"\JMLMCAux{} for the angle loss (patient-level 95\% intervals)."
        )

    def full_scores(arm, deg, seeds):
        results = [read(run / f"{arm}_deg{deg}_s{seed}.score.json") for seed in seeds]
        for result in results:
            score = result["full"]
            if (result["pilot"] or score["n_gt"] != cohort["boxes"]
                    or score["n_negative_frames"] != cohort["negative_frames"]
                    or score["n_frames"] != cohort["positive_frames"] + cohort["negative_frames"]):
                raise ValueError(f"incomplete full-cohort scoring for {arm}")
            if any(not math.isfinite(value) for value in
                   (score["P1"]["map50"], score["P1"]["map5095"], score["fp_per_negative_frame"]["0.5"])):
                raise ValueError(f"non-finite full-cohort scoring for {arm}")
        return results

    pairs = []
    seed_effects = []
    selected_effects = {}
    contrasts = CONTRASTS
    if plan:
        contrasts = (*contrasts, ("hbb", "obb", "OBB vs HBB baseline", "Box"))
    for deg in ([10, 0] if selected == 10 else [0]):
        rows = []
        scores_by_arm = {}
        for arm, title in ARMS.items():
            scores = scores_by_arm[arm] = full_scores(arm, deg, primary_seeds)
            rows.append((title, mean_sd([s["full"]["P1"]["map50"] for s in scores]),
                         mean_sd([s["full"]["P1"]["map5095"] for s in scores]),
                         mean_sd([s["full"]["fp_per_negative_frame"]["0.5"] for s in scores])))
        seed_label = ", ".join(map(str, primary_seeds))
        headers = ("Arm", r"mAP\(_{50}\)", r"mAP\(_{50:95}\)", "FP/negative frame")
        if deg == selected:
            definitions.append(command("FullTestTabular", "\n".join(tabular("lccc", headers, rows))))
        body += table(f"Full internal test performance at rotation range {deg} degrees. "
                      "Entries are means and population standard deviations over "
                      f"{len(primary_seeds)} seeds ({seed_label}). "
                      "False positives per negative frame use confidence 0.50.",
                      f"tab:revision_full_{deg}", "lccc",
                      headers, rows)
        for ref, cand, title, key in contrasts:
            clusters = ("patient", "video")
            reports = [read(run / f"{cand}_vs_{ref}_deg{deg}.{cluster}.json")
                       for cluster in clusters]
            for cluster, report in zip(clusters, reports):
                lo, hi = report["ci95"]
                if (report["pilot"] or not report["valid_replicates"]
                        or not all(map(math.isfinite, (lo, hi, report["delta_map5095"]))) or lo > hi):
                    raise ValueError(f"invalid confidence interval for {cand}")
                if plan:
                    expected_pairs = [
                        {"training_seed": str(seed), "reference": a["cache_sha256"], "candidate": b["cache_sha256"]}
                        for seed, a, b in zip(primary_seeds, scores_by_arm[ref], scores_by_arm[cand])
                    ]
                    delta = statistics.mean(b["full"]["P1"]["map5095"] - a["full"]["P1"]["map5095"]
                                            for a, b in zip(scores_by_arm[ref], scores_by_arm[cand]))
                    if (report["cluster"] != cluster or report["cache_pairs"] != expected_pairs
                            or not math.isclose(report["delta_map5095"], delta, abs_tol=1e-9)):
                        raise ValueError(f"unmatched predictions or effect estimate for {ref} vs {cand}")
            values = [interval(r) for r in reports]
            pairs.append((f"{title} ({deg} deg.)", *values))
            if plan and deg == selected and key in ("Fine", "Frozen", "Aux"):
                deltas = [rf"\({b['full']['P1']['map5095'] - a['full']['P1']['map5095']:+.3f}\)"
                          for a, b in zip(scores_by_arm[ref], scores_by_arm[cand])]
                seed_effects.append((title, *deltas))
            if deg == 0:
                definitions.append(command(key + "Zero", values[0]))
            if deg == selected:
                definitions.append(command(key, values[0]))
                definitions.append(command(key + "Video", values[1]))
                selected_effects[key] = reports[0]
    for deg in (0, 10):
        scores = full_scores("hbb", deg, baseline_seeds)
        definitions.append(command(f"Hbb{'Zero' if deg == 0 else 'Ten'}",
                                   mean_sd([s["full"]["P1"]["map5095"] for s in scores])))
    body += table(r"Difference in full-test mAP\(_{50:95}\) and paired percentile 95\% intervals.",
                  "tab:revision_paired", "lcc", ("Comparison", "By patient", "By video"), pairs)
    if seed_effects:
        body += table(r"Matched differences in full-test mAP\(_{50:95}\) for each training seed.",
                      "tab:revision_seed_effects", "l" + "c" * len(primary_seeds),
                      ("Comparison", *(f"Seed {seed}" for seed in primary_seeds)), seed_effects)
    if plan:
        main_rows = [(title, interval(selected_effects[key]),
                      interval(read(run / f"{cand}_vs_{ref}_deg{selected}.video.json")))
                     for ref, cand, title, key in contrasts[:3]]
        definitions.append(command("PrimaryCITabular", "\n".join(tabular(
            "lcc", ("Comparison", "By patient", "By video"), main_rows))))
        effects = ", ".join(rf"\({selected_effects[key]['delta_map5095']:+.3f}\)"
                            for key in ("Fine", "Frozen", "Aux"))
        definitions.append(command("AbstractEffects",
            rf"At the matched {plan.get('intervention_epochs', 40)}-epoch budget, "
            r"the changes in test mAP\(_{50:95}\) "
            f"were {effects} for fine-tuned OBB-source transfer versus HBB-source transfer, "
            r"frozen OBB-source transfer versus HBB-source transfer, and angle loss versus its zero-weight control, respectively."))
        includes_zero = [label for key, label in (("Fine", "fine-tuned transfer"),
                                                  ("Frozen", "frozen transfer"),
                                                  ("Aux", "angle loss"))
                         if selected_effects[key]["ci95"][0] <= 0 <= selected_effects[key]["ci95"][1]]
        if not includes_zero:
            outcome = r"None of the three paired patient-level 95\% intervals included zero."
        elif len(includes_zero) == 3:
            outcome = r"All three paired patient-level 95\% intervals included zero."
        else:
            names = " and ".join(includes_zero)
            outcome = rf"The paired patient-level 95\% intervals included zero for {names}."
        definitions.append(command("Outcome", outcome))
    lines = ["% Generated from verified experiment artifacts.", *definitions,
             r"\newcommand{\JMLMCSummary}{%", *body, "}"]
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write("\n".join(lines) + "\n")
            stream.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.output)
