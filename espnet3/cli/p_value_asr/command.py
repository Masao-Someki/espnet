"""Compare ASR hypotheses with paired corpus-WER statistics."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def _read_kaldi_text(path: Path) -> dict[str, str]:
    """Read Kaldi ``utt_id text`` data and reject duplicate IDs."""
    rows: dict[str, str] = {}
    try:
        stream = path.open(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    with stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.rstrip("\r\n").split(maxsplit=1)
            if not fields:
                continue
            utt_id = fields[0]
            if utt_id in rows:
                raise ValueError(
                    f"{path}:{line_number}: duplicate utterance ID {utt_id!r}"
                )
            rows[utt_id] = fields[1] if len(fields) == 2 else ""
    if not rows:
        raise ValueError(f"{path}: no utterances found")
    return rows


def _normalize(text: str, mode: str) -> list[str]:
    """Tokenize transcript using the selected explicit normalization mode."""
    if mode == "librispeech":
        # LibriSpeech scoring convention: uppercase and punctuation is not tokenized.
        # Keep apostrophes inside words; remove other ASCII punctuation.
        import re

        text = text.upper()
        text = re.sub(r"[!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~]", " ", text)
    elif mode != "none":
        raise ValueError(f"unsupported normalization mode: {mode}")
    return text.split()


def _edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """Return substitution, deletion, insertion counts from one WER alignment."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    # Direction tie-breaking is stable: diagonal, deletion, insertion.
    costs = [[0] * cols for _ in range(rows)]
    back = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0], back[i][0] = i, 1
    for j in range(1, cols):
        costs[0][j], back[0][j] = j, 2
    for i in range(1, rows):
        for j in range(1, cols):
            sub_cost = costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])
            options = (sub_cost, costs[i - 1][j] + 1, costs[i][j - 1] + 1)
            op = min(range(3), key=options.__getitem__)
            costs[i][j], back[i][j] = options[op], op
    sub = deletion = insertion = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        op = back[i][j]
        if i and j and op == 0:
            sub += reference[i - 1] != hypothesis[j - 1]
            i -= 1
            j -= 1
        elif i and (j == 0 or op == 1):
            deletion += 1
            i -= 1
        else:
            insertion += 1
            j -= 1
    return int(sub), deletion, insertion


def _percentile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated percentile without external dependencies."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def compare(
    references: dict[str, str],
    hypothesis_a: dict[str, str],
    hypothesis_b: dict[str, str],
    *,
    method: str = "both",
    n_bootstrap: int = 10000,
    n_randomizations: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
    normalization: str = "librispeech",
) -> dict[str, Any]:
    """Calculate paired corpus WER, bootstrap interval, and randomization p-value.

    Args:
        references: Reference transcripts keyed by utterance ID.
        hypothesis_a: Baseline transcripts keyed by utterance ID.
        hypothesis_b: Candidate transcripts keyed by utterance ID.
        method: ``bootstrap``, ``randomization``, ``both``, or ``mapsswe``.
        n_bootstrap: Number of paired bootstrap replicates.
        n_randomizations: Number of paired randomization replicates.
        confidence: Bootstrap confidence level in (0, 1).
        seed: Seed shared by independent local PRNG streams.
        normalization: ``librispeech`` or ``none``.

    Returns:
        A JSON-compatible comparison result using WER fractions.

    Raises:
        ValueError: If inputs or requested settings are invalid.

    Example:
        >>> refs, a, b = {"u": "a b"}, {"u": "a b"}, {"u": "a"}
        >>> compare(refs, a, b, method="bootstrap", n_bootstrap=10)["delta_wer"] < 0
        True
    """
    if method == "mapsswe":
        raise ValueError(
            "MAPSSWE is unsupported: segment normalization and variance "
            "convention are not implemented"
        )
    if method not in {"bootstrap", "randomization", "both"}:
        raise ValueError("method must be bootstrap, randomization, both, or mapsswe")
    if n_bootstrap <= 0 or n_randomizations <= 0:
        raise ValueError("replicate counts must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    expected = set(references)
    if not expected:
        raise ValueError("reference contains no utterances")
    for name, hypotheses in (("hyp-a", hypothesis_a), ("hyp-b", hypothesis_b)):
        if set(hypotheses) != expected:
            missing = sorted(expected - set(hypotheses))
            extra = sorted(set(hypotheses) - expected)
            raise ValueError(
                f"{name} utterance IDs do not match ref "
                f"(missing={missing[:5]}, extra={extra[:5]})"
            )
    ids = sorted(expected)
    refs = [_normalize(references[key], normalization) for key in ids]
    hyps_a = [_normalize(hypothesis_a[key], normalization) for key in ids]
    hyps_b = [_normalize(hypothesis_b[key], normalization) for key in ids]
    ref_words = [len(ref) for ref in refs]
    if sum(ref_words) == 0:
        raise ValueError("cannot compute corpus WER: references contain no words")
    counts_a = [_edit_counts(ref, hyp) for ref, hyp in zip(refs, hyps_a)]
    counts_b = [_edit_counts(ref, hyp) for ref, hyp in zip(refs, hyps_b)]
    errors_a = [sum(counts) for counts in counts_a]
    errors_b = [sum(counts) for counts in counts_b]
    total_words = sum(ref_words)
    wer_a, wer_b = sum(errors_a) / total_words, sum(errors_b) / total_words
    delta = wer_b - wer_a
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "model_a": "baseline",
        "model_b": "candidate",
        "n_utterances": len(ids),
        "utterance_ids": ids,
        "seed": seed,
        "wer_unit": "fraction",
        "wer_a": wer_a,
        "wer_b": wer_b,
        "delta_wer": delta,
        "relative_wer_reduction": (wer_a - wer_b) / wer_a if wer_a else None,
        "counts": {
            "reference_words": total_words,
            "model_a": _sum_counts(counts_a),
            "model_b": _sum_counts(counts_b),
        },
        "normalization": normalization,
        "method": method,
        "bootstrap": None,
        "randomization": None,
        "mapsswe": {
            "supported": False,
            "reason": "MAPSSWE variance and segment-normalization "
            "procedure is not implemented.",
        },
        "assumptions": [
            "Utterances are the paired resampling units.",
            "Randomization assumes the two systems are exchangeable within "
            "each utterance under the null.",
            "Inference is conditional on these trained models and this evaluation set.",
            "Adaptive selection across repeated comparisons can invalidate "
            "uncorrected p-values and confidence intervals.",
        ],
        "warnings": [
            "Results are conditional on the evaluated trained models.",
            "Repeated adaptive model selection on the same evaluation set "
            "can invalidate naive significance interpretations.",
        ],
        "conclusion": (
            "candidate_better"
            if delta < 0
            else "baseline_better" if delta > 0 else "tie"
        ),
    }
    if method in {"bootstrap", "both"}:
        rng = random.Random(seed)
        differences = []
        for _ in range(n_bootstrap):
            sample = [rng.randrange(len(ids)) for _ in ids]
            denominator = sum(ref_words[i] for i in sample)
            if denominator == 0:
                continue
            a = sum(errors_a[i] for i in sample) / denominator
            b = sum(errors_b[i] for i in sample) / denominator
            differences.append(b - a)
        if not differences:
            raise ValueError("all bootstrap replicates had zero reference words")
        tail = (1 - confidence) / 2
        low, high = _percentile(differences, tail), _percentile(differences, 1 - tail)
        result["bootstrap"] = {
            "replicates": n_bootstrap,
            "valid_replicates": len(differences),
            "confidence": confidence,
            "ci_lower": low,
            "ci_upper": high,
            "ci_excludes_zero": low > 0 or high < 0,
        }
    if method in {"randomization", "both"}:
        rng = random.Random(seed ^ 0x5EED5EED)
        observed = abs(sum(errors_b) - sum(errors_a))
        extreme = 0
        for _ in range(n_randomizations):
            first = second = 0
            for a, b in zip(errors_a, errors_b):
                if rng.getrandbits(1):
                    first += b
                    second += a
                else:
                    first += a
                    second += b
            extreme += abs(second - first) >= observed
        result["randomization"] = {
            "replicates": n_randomizations,
            "p_value_two_sided": (extreme + 1) / (n_randomizations + 1),
            "extreme_count": extreme,
        }
    return result


def _sum_counts(rows: list[tuple[int, int, int]]) -> dict[str, int]:
    """Aggregate substitution, deletion, and insertion counts."""
    return {
        key: sum(row[i] for row in rows)
        for i, key in enumerate(("substitutions", "deletions", "insertions"))
    }


def _format_report(result: dict[str, Any]) -> str:
    """Render the result for interactive use."""
    a, b = result["counts"]["model_a"], result["counts"]["model_b"]
    lines = [
        "ASR Statistical Comparison",
        "==========================",
        "Model A: baseline",
        "Model B: candidate",
        "",
        f"Utterances: {result['n_utterances']}",
        "",
        "                  Model A       Model B",
        f"WER               {result['wer_a'] * 100:7.2f}%       "
        f"{result['wer_b'] * 100:7.2f}%",
    ]
    for label, key in (
        ("Substitutions", "substitutions"),
        ("Deletions", "deletions"),
        ("Insertions", "insertions"),
    ):
        lines.append(f"{label:18}{a[key]:7d}          {b[key]:7d}")
    lines += ["", f"Delta (B - A): {result['delta_wer'] * 100:+.2f} percentage points"]
    reduction = result["relative_wer_reduction"]
    lines.append(
        "Relative WER reduction: "
        f"{'n/a' if reduction is None else f'{reduction * 100:.2f}%'}"
    )
    if result["bootstrap"]:
        boot = result["bootstrap"]
        lines += [
            "",
            f"Paired Bootstrap ({boot['replicates']} replicates):",
            f"  {boot['confidence']:.0%} CI: "
            f"[{boot['ci_lower'] * 100:+.2f}, "
            f"{boot['ci_upper'] * 100:+.2f}] percentage points",
            f"  CI excludes zero: {'Yes' if boot['ci_excludes_zero'] else 'No'}",
        ]
    if result["randomization"]:
        lines += [
            "",
            "Paired Randomization "
            f"({result['randomization']['replicates']} replicates):",
            f"  Two-sided p-value: {result['randomization']['p_value_two_sided']:.6g}",
        ]
    lines += [
        "",
        f"Interpretation: {result['conclusion']} (descriptive; "
        "repeated adaptive comparisons affect inference).",
    ]
    return "\n".join(lines)


def add_arguments(subparsers) -> None:
    """Register the ``asr-compare`` ESPnet3 subcommand.

    Args:
        subparsers: Argument parser subparsers.

    Returns:
        None.

    Example:
        >>> import argparse
        >>> add_arguments(argparse.ArgumentParser().add_subparsers())
    """
    parser = subparsers.add_parser(
        "asr-compare",
        aliases=["p_value_asr"],
        help="Compare two ASR systems statistically.",
    )
    _add_comparison_arguments(parser)
    parser.set_defaults(func=run)


def _add_comparison_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared CLI arguments to an argparse parser."""
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--hyp-a", "--hyp1", required=True, type=Path, dest="hyp_a")
    parser.add_argument("--hyp-b", "--hyp2", required=True, type=Path, dest="hyp_b")
    parser.add_argument(
        "--method",
        choices=("bootstrap", "randomization", "both", "mapsswe"),
        default="both",
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument(
        "--n-randomizations",
        "--num-samples",
        type=int,
        default=10000,
        dest="n_randomizations",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--normalization", choices=("librispeech", "none"), default="librispeech"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require identical utterance ID sets (the default is also strict).",
    )
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Write human-readable output to this path."
    )


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    """Load inputs, compute result, and attach input provenance."""
    result = compare(
        _read_kaldi_text(args.ref),
        _read_kaldi_text(args.hyp_a),
        _read_kaldi_text(args.hyp_b),
        method=args.method,
        n_bootstrap=args.n_bootstrap,
        n_randomizations=args.n_randomizations,
        confidence=args.confidence,
        seed=args.seed,
        normalization=args.normalization,
    )
    result["inputs"] = {
        "reference": str(args.ref),
        "hypothesis_a": str(args.hyp_a),
        "hypothesis_b": str(args.hyp_b),
    }
    result["strict_ids"] = True
    return result


def run(args: argparse.Namespace) -> None:
    """Run the comparison and emit requested output formats."""
    result = _execute(args)
    report = _format_report(result)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
    if args.json_output:
        args.json_output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def main(argv: list[str] | None = None) -> None:
    """Run the standalone ``asr-compare`` command.

    Args:
        argv: Optional command-line argument list.

    Returns:
        None.

    Example:
        >>> # asr-compare --help
    """
    parser = argparse.ArgumentParser(
        prog="asr-compare", description="Paired ASR WER comparison."
    )
    _add_comparison_arguments(parser)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
