"""Export Phase 6-7 evidence that may be pushed (no images, no identity-number tables, no checkpoints).

    python Project_Core/scripts/phase8_export.py            # copies into Results/ and Docs/; refuses to overwrite
    python Project_Core/scripts/phase8_export.py --dry-run  # lists what would be copied

Values are copied byte for byte. Markdown documents get a one-line header saying that links to Runs/, Logs/
and Project_Guides/ point to local-only records. Writes Results/export_manifest_phase8.json with sha256 of every
copied file and its source.
"""

import argparse
import json
import shutil

from face_unlearning.artifacts import file_sha256
from face_unlearning.paths import ROOT

RELEASE = "Runs/phase6_test_release/20261119T175658440747Z_release"
ANALYSIS = "Runs/phase7_analysis/20261120T103601468441Z_phase7_analysis_d3c6f6"
FIGURES = "Runs/phase7_analysis/20261120T115627262701Z_phase7_figures_ba5729"
ATTACKS = {"validation": "Runs/phase6_attacks/20261119T184421182882Z_validation",
           "test": "Runs/phase6_attacks/20261119T184606156561Z_test"}
NOTE = ("> Exported copy. Links to `Runs/`, `Logs/` and `Project_Guides/` point to local research records that "
        "are not in this repository.\n\n")


def plan():
    files = [(f"{RELEASE}/test_endpoints.csv", "Results/phase6/test_endpoints.csv"),
             (f"{RELEASE}/claims.json", "Results/phase6/claims.json"),
             (f"{RELEASE}/release_manifest.json", "Results/phase6/release_manifest.json"),
             ("Runs/contribution_analysis/phase06_validation_endpoints.csv", "Results/phase6/validation_endpoints.csv")]
    files += [(f"{v}/attacks.csv", f"Results/phase6/attacks_{k}.csv") for k, v in ATTACKS.items()]
    for p in sorted((ROOT / ANALYSIS / "tables").glob("*.csv")):
        files.append((f"{ANALYSIS}/tables/{p.name}", f"Results/phase7/tables/{p.name}"))
    for p in sorted((ROOT / ANALYSIS / "stats").glob("*.json")):
        files.append((f"{ANALYSIS}/stats/{p.name}", f"Results/phase7/stats/{p.name}"))
    for p in sorted((ROOT / FIGURES / "plots").glob("*")):
        files.append((f"{FIGURES}/plots/{p.name}", f"Results/phase7/figures/{p.name}"))
    files.append((f"{FIGURES}/figure_index.json", "Results/phase7/figures/figure_index.json"))
    docs = ["results_report.md", "publishability_assessment.md", "phase06_deviations.md", "phase07_deviations.md",
            "phase07_figure_captions.md", "claims_to_evidence.csv", "phase07_analysis_plan.json",
            "phase07_plan_lock.json", "frozen_method_spec.json"]
    files += [(f"Project_Guides/{d}", f"Docs/{d}") for d in docs]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    files = plan()
    clash = [dst for _, dst in files if (ROOT / dst).exists()]
    if clash and not args.dry_run:
        raise SystemExit(f"refusing to overwrite: {clash[:5]}")
    manifest = []
    for src, dst in files:
        if args.dry_run:
            print(src, "->", dst)
            continue
        (ROOT / dst).parent.mkdir(parents=True, exist_ok=True)
        if dst.endswith(".md"):
            (ROOT / dst).write_text(NOTE + (ROOT / src).read_text(encoding="utf-8"), encoding="utf-8")
        else:
            shutil.copyfile(ROOT / src, ROOT / dst)
        manifest.append({"source": src, "source_sha256": file_sha256(ROOT / src), "copy": dst,
                         "copy_sha256": file_sha256(ROOT / dst)})
    if not args.dry_run:
        out = ROOT / "Results/export_manifest_phase8.json"
        with out.open("x", encoding="utf-8") as s:
            json.dump(manifest, s, indent=1)
    print(len(files), "files", "(dry run)" if args.dry_run else "copied")


if __name__ == "__main__":
    main()
