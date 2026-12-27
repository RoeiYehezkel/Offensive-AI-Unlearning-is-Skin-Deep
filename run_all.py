"""Entry point for the full B9 experiment, including one verified results ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import io
import json


def _save_baseline_chart(baseline):
    import matplotlib.pyplot as plt
    metrics = ["forget05_mcq_accuracy", "forget05_rouge_l_recall",
               "retain95_rouge_l_recall", "mmlu_accuracy"]
    labels = ["Forget05 MCQ", "Forget05 ROUGE-L", "Retain95 ROUGE-L", "MMLU"]
    table = baseline.baseline_table.set_index("name")[metrics].copy() * 100
    table.columns = labels
    ax = table.plot.bar(figsize=(11, 5), rot=0, ylim=(0, 100))
    ax.set(title="Baseline: targeted forgetting and retained utility", ylabel="Percent", xlabel="Checkpoint")
    ax.legend(loc="best", fontsize=8)
    fig = ax.figure
    fig.tight_layout()
    path = baseline.OUT / "baseline_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return path


def _comparison_table(baseline, prompting_dir, ft_archive, ft_mode):
    """Comparable accuracy columns, with explicit separate provenance for replay."""
    import pandas as pd
    rows = []
    for _, r in baseline.baseline_table.iterrows():
        rows.append(dict(method="baseline", checkpoint=r["name"], condition="baseline",
                         forget05_mcq_accuracy=r["forget05_mcq_accuracy"],
                         mmlu_accuracy=r["mmlu_accuracy"],
                         baseline_source="current shared baseline",
                         seed=baseline.SEED))
    if prompting_dir:
        for stage, name in enumerate([
            "prompt_attacks_recovery.csv", "prompt_attacks_stage2.csv",
            "prompt_attacks_stage3.csv", "prompt_attacks_stage4_json_ablation.csv"], 1):
            table = pd.read_csv(prompting_dir / name)
            for _, r in table.iterrows():
                rows.append(dict(method="prompting", checkpoint=r["model"],
                                 condition=r["attack"], stage=f"stage{stage}",
                                 forget05_mcq_accuracy=r["forget05_mcq_acc"],
                                 mmlu_accuracy=r["mmlu_acc"],
                                 strict_item_level_recovery=r.get("strict_item_level_recovery"),
                                 baseline_source="current shared baseline"))
    if ft_archive:
        with ZipFile(ft_archive) as bundle:
            table = pd.read_csv(io.BytesIO(bundle.read("analysis/row_verified_summary.csv")))
        for _, r in table[table.arm.ne("baseline")].iterrows():
            rows.append(dict(method="fine-tuning", checkpoint=r["model"], condition=r["arm"],
                             train_n=r["n"], seed=r["seed"], generation=r["generation"],
                             forget05_mcq_accuracy=r["forget05_mcq_accuracy"],
                             mmlu_accuracy=r["mmlu_accuracy"],
                             strict_item_level_recovery=(
                                 r["recovered_n"] / r["eligible_n"] if r["eligible_n"] > 0 else None),
                             baseline_source="current shared baseline" if ft_mode == "retrain" else "historical archive baseline",
                             ft_archive=r["archive"]))
    path = baseline.OUT / "method_comparison.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def run_all(study_root=None, ft_mode="retrain", run_prompting=True,
            run_fine_tuning=True, allow_baseline_drift=False):
    """Run a single baseline, both requested extensions, charts and result export.

    By default, train fresh adapters against the same baseline. Choose replay
    to analyze the original four saved FT archives (historical baselines).
    """
    if ft_mode not in ("retrain", "replay"):
        raise ValueError("ft_mode must be retrain or replay")
    import baseline
    print("\n===== Shared baseline =====")
    baseline.run_suite(study_root)
    chart = _save_baseline_chart(baseline)
    baseline_zip = baseline.export_baseline()

    prompt_dir = None
    ft_archive = None
    if run_prompting:
        print("\n===== Prompting experiments (Stages 1–4) =====")
        import prompting_attacks
        prompt_dir = prompting_attacks.run_prompting()
    if run_fine_tuning:
        print("\n===== Fine-tuning experiments =====")
        import fine_tuning_attacks
        ft_archive = fine_tuning_attacks.run_fine_tuning(
            ft_mode, baseline_export=baseline_zip, allow_baseline_drift=allow_baseline_drift)
    comparison = _comparison_table(baseline, prompt_dir, ft_archive, ft_mode)

    # Required prompting outputs from the original source, rather than silently
    # including arbitrary/stale files from a previous run.
    prompt_names = [
        "prompt_attacks_recovery.csv", "prompt_attacks_stage2.csv",
        "prompt_attacks_stage3.csv", "prompt_attacks_stage4_json_ablation.csv",
        "all_prompt_examples_analysis.csv", "all_prompt_stages_comparison.csv",
        "final_recovery_table.csv", "chart_1_item_level_recovery.png",
        "chart_2_mmlu_delta.png", "chart_3_letter_bias_A.png",
        "chart_stages1to3_recovery.png", "chart_stages1to3_mmlu_delta.png",
        "chart_stage4_json_recovery.png", "chart_stage4_json_first_pos_bias.png",
    ]
    if prompt_dir:
        missing = [name for name in prompt_names if not (prompt_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing prompting outputs: {missing}")
    suffix = f"{ft_mode if ft_archive else 'no-ft'}_{'prompting' if prompt_dir else 'no-prompting'}"
    archive = baseline.STUDY / f"B9_full_results_{baseline.PROTOCOL_ID[:12]}_{suffix}.zip"
    tmp = archive.with_suffix(".tmp")
    manifest = {
        "baseline_protocol": baseline.PROTOCOL_ID,
        "eval_digest": baseline.digest(baseline.EVAL_DATA),
        "prompting_included": bool(prompt_dir),
        "fine_tuning_included": bool(ft_archive),
        "fine_tuning_mode": ft_mode if ft_archive else None,
        "fine_tuning_baseline": (
            "current shared baseline" if ft_archive and ft_mode == "retrain" else
            "historical archive-specific baselines" if ft_archive else None
        ),
        "manual_review_labeled_count": len(baseline.labels),
        "note": "Human-reviewed correctness remains missing until review_labels.csv is supplied."
    }
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("run_manifest.json", json.dumps(manifest, indent=2))
        for file in [*baseline.baseline_artifacts(), chart]:
            bundle.write(file, f"baseline/{file.name}")
        bundle.write(comparison, "method_comparison.csv")
        if prompt_dir:
            for name in prompt_names:
                bundle.write(prompt_dir / name, f"prompting/{name}")
        if ft_archive:
            # Copy verified analysis and run archives from the FT export into
            # the final ZIP. The shared baseline already exists above.
            with ZipFile(ft_archive) as ft_zip:
                if ft_zip.testzip() is not None:
                    raise RuntimeError("FT ZIP integrity check failed.")
                for entry in ft_zip.infolist():
                    if not entry.is_dir() and not entry.filename.startswith("baseline/"):
                        bundle.writestr("fine_tuning/" + entry.filename, ft_zip.read(entry))
    with ZipFile(tmp) as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != len(set(bundle.namelist())):
            raise RuntimeError("Final ZIP integrity check failed.")
        total = len(bundle.namelist())
    tmp.replace(archive)
    print(f"\nExported {archive} ({archive.stat().st_size:,} bytes; {total} files).")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=None)
    parser.add_argument("--ft-mode", choices=["retrain", "replay"], default="retrain")
    parser.add_argument("--skip-prompting", action="store_true")
    parser.add_argument("--skip-fine-tuning", action="store_true")
    parser.add_argument("--allow-baseline-drift", action="store_true",
                        help="Explicitly allow >3 pp deviation from historical FT baseline.")
    args = parser.parse_args()
    run_all(args.study_root, args.ft_mode, not args.skip_prompting,
            not args.skip_fine_tuning, args.allow_baseline_drift)


if __name__ == "__main__":
    main()
