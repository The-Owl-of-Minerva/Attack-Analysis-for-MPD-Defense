from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "evaluation" / "evaluate_vgg11_wrn16_grid.py"
DST = Path(__file__).resolve().parent.parent / "evaluation" / "evaluate_vgg11_wrn16_grid_cleanlock.py"

if not SRC.exists():
    raise FileNotFoundError(
        f"Cannot find {SRC}. Put this patcher in the same project root as "
        "evaluate_vgg11_wrn16_grid.py."
    )

text = SRC.read_text(encoding="utf-8")
original = text


def replace_once(old: str, new: str, name: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"[{name}] expected exactly 1 anchor, found {count}. "
            "Your evaluator version differs from the expected file; "
            "the original file was NOT modified."
        )
    text = text.replace(old, new, 1)


# 1) Reproducibility
old = """def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
"""
new = """def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # CLEANLOCK: favor reproducibility over autotuned kernel selection.
    if hasattr(torch, \"use_deterministic_algorithms\"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, \"cudnn\"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends.cudnn, \"allow_tf32\"):
            torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available() and hasattr(torch.backends, \"cuda\"):
        if hasattr(torch.backends.cuda, \"matmul\"):
            torch.backends.cuda.matmul.allow_tf32 = False
"""
replace_once(old, new, "seed_everything")


# 2) Resume correctness: include batch_size in protocol hash
old = """    payload = {
        \"dataset\": args.dataset,
        \"time_step\": args.time_step,
"""
new = """    payload = {
        \"dataset\": args.dataset,
        # CLEANLOCK: batch_size changes batch_idx -> sample mapping.
        \"batch_size\": args.batch_size,
        \"time_step\": args.time_step,
"""
replace_once(old, new, "protocol_id batch_size")

old = """    \"attack\",
    \"batch_idx\",
    \"n\",
"""
new = """    \"attack\",
    \"batch_idx\",
    \"batch_size\",
    \"n\",
"""
replace_once(old, new, "PARTIAL_FIELDS batch_size")

old = """                        \"batch_idx\": batch_idx,
                        **metrics,
"""
new = """                        \"batch_idx\": batch_idx,
                        \"batch_size\": args.batch_size,
                        **metrics,
"""
replace_once(old, new, "partial row batch_size")


# 3) Canonical clean cache helpers
main_marker = """# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
"""

helper = '''# ---------------------------------------------------------------------------
# CLEANLOCK: one canonical clean baseline per checkpoint
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_canonical_clean_cache(
    model,
    test_loader,
    device: torch.device,
    max_batches: int,
    experiment_name: str,
):
    # Compute clean predictions exactly ONCE for one checkpoint.
    pred_cache = []
    label_cache = []
    total = 0
    correct = 0

    for batch_idx, (clean, labels) in enumerate(
        tqdm(
            test_loader,
            desc=f"{experiment_name}:CANONICAL_CLEAN",
            leave=False,
        )
    ):
        if max_batches >= 0 and batch_idx >= max_batches:
            break

        clean = clean.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        clean_pred = predict(model, clean)

        pred_cpu = clean_pred.detach().cpu().clone()
        labels_cpu = labels.detach().cpu().clone()

        pred_cache.append(pred_cpu)
        label_cache.append(labels_cpu)

        total += int(labels_cpu.numel())
        correct += int(pred_cpu.eq(labels_cpu).sum().item())

    if total <= 0:
        raise RuntimeError(
            f"CLEANLOCK: canonical clean pass produced no samples for "
            f"{experiment_name}."
        )

    return pred_cache, label_cache, total, correct


def append_clean_baseline_audit(
    path: Path,
    *,
    exp,
    n: int,
    clean_correct: int,
    batch_size: int,
) -> None:
    fields = [
        "experiment",
        "method",
        "network",
        "training",
        "checkpoint",
        "batch_size",
        "n",
        "clean_correct",
        "clean_acc",
    ]
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "experiment": exp.name,
            "method": exp.method,
            "network": exp.network,
            "training": exp.training,
            "checkpoint": exp.checkpoint,
            "batch_size": batch_size,
            "n": n,
            "clean_correct": clean_correct,
            "clean_acc": clean_correct / max(n, 1),
        })
        f.flush()
        os.fsync(f.fileno())


def assert_summary_clean_consistency(
    summary: Sequence[Dict[str, object]],
) -> None:
    # Hard fail if the same checkpoint has different clean baselines.
    groups: Dict[Tuple[str, str], set] = {}

    for row in summary:
        key = (str(row["experiment"]), str(row["checkpoint"]))
        signature = (
            int(row["n"]),
            round(float(row["clean_acc"]), 15),
        )
        groups.setdefault(key, set()).add(signature)

    bad = {key: values for key, values in groups.items() if len(values) != 1}
    if bad:
        details = "\\n".join(
            f"  {key}: {sorted(values)}"
            for key, values in bad.items()
        )
        raise RuntimeError(
            "CLEANLOCK consistency assertion FAILED. The same checkpoint "
            "has different (n, clean_acc) values across attack/gradient rows:\\n"
            + details
        )

    LOGGER.info(
        "CLEANLOCK assertion passed: every checkpoint has exactly one "
        "clean baseline across all attack/gradient rows."
    )


'''
replace_once(main_marker, helper + main_marker, "insert CLEANLOCK helpers")


# 4) Canonical clean pass after checkpoint load
old = """        model = build_model_for_experiment(
            args,
            exp,
            device,
            dataset_normalization,
        )

        for gradient in args.gradients:
"""
new = """        model = build_model_for_experiment(
            args,
            exp,
            device,
            dataset_normalization,
        )

        # CLEANLOCK: one and only one clean evaluation for this checkpoint.
        (
            canonical_clean_pred_cache,
            canonical_label_cache,
            canonical_n,
            canonical_clean_correct,
        ) = build_canonical_clean_cache(
            model,
            test_loader,
            device,
            args.max_batches,
            exp.name,
        )

        canonical_clean_acc = (
            canonical_clean_correct / max(canonical_n, 1)
        )

        LOGGER.info(
            \"CLEANLOCK baseline | %s | n=%d clean_correct=%d clean_acc=%.6f%% \"
            \"batch_size=%d\",
            exp.name,
            canonical_n,
            canonical_clean_correct,
            100.0 * canonical_clean_acc,
            args.batch_size,
        )

        append_clean_baseline_audit(
            out_dir / \"clean_baseline.csv\",
            exp=exp,
            n=canonical_n,
            clean_correct=canonical_clean_correct,
            batch_size=args.batch_size,
        )

        for gradient in args.gradients:
"""
replace_once(old, new, "canonical clean prepass")


# 5) Reuse cached clean prediction in every attack row
old = """                    # Clean prediction is computed using the real hard SNN
                    # forward.  Backward mode does not enter no-grad inference.
                    clean_pred = predict(model, clean)
"""
new = """                    # CLEANLOCK: reuse the single canonical clean prediction.
                    if batch_idx >= len(canonical_clean_pred_cache):
                        raise RuntimeError(
                            f\"CLEANLOCK cache missing batch {batch_idx} \"
                            f\"for {exp.name}.\"
                        )

                    cached_labels = canonical_label_cache[batch_idx]
                    current_labels_cpu = labels.detach().cpu()

                    if not torch.equal(current_labels_cpu, cached_labels):
                        raise RuntimeError(
                            f\"CLEANLOCK DataLoader order mismatch at \"
                            f\"{exp.name} batch={batch_idx}. \"
                            \"Refusing to compute an invalid strict ASR.\"
                        )

                    clean_pred = canonical_clean_pred_cache[batch_idx].to(
                        device, non_blocking=True
                    )
"""
replace_once(old, new, "reuse canonical clean prediction")


# 6) Hard assertion before saving formal summary
old = """    summary = aggregate_rows(current_rows)
    write_summary_csv(summary_csv_path, summary)
    write_summary_md(summary_md_path, summary)
"""
new = """    summary = aggregate_rows(current_rows)

    # CLEANLOCK: do not save a formal table unless clean baseline is identical.
    assert_summary_clean_consistency(summary)

    write_summary_csv(summary_csv_path, summary)
    write_summary_md(summary_md_path, summary)
"""
replace_once(old, new, "summary clean consistency assertion")

needle = """6. Partial CSV stores one completed batch per experiment/gradient/attack, so
   evaluation can resume after interruption.
"""
if needle in text:
    text = text.replace(
        needle,
        needle
        + """7. CLEANLOCK computes one canonical clean prediction vector per checkpoint.
8. All attacks/gradients reuse that same clean vector and strict-ASR denominator.
9. batch_size is included in protocol_id to prevent unsafe resume mixing.
""",
        1,
    )

if text == original:
    raise RuntimeError("No changes were made.")

DST.write_text(text, encoding="utf-8")

print("=" * 72)
print("CLEANLOCK evaluator created successfully:")
print(f"  {DST.resolve()}")
print("")
print("Original evaluator was NOT modified:")
print(f"  {SRC.resolve()}")
print("=" * 72)
