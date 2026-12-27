# `asr-compare`

`asr-compare` compares two ASR transcript files directly in Kaldi/ESPnet
`utt_id transcription` format. It reports corpus WER, paired bootstrap
confidence intervals, and/or a paired approximate randomization p-value. WER
values in JSON are fractions (`0.16` means 16%). No training or optional
statistics dependency is required.

```sh
asr-compare --ref data/dev_other/text \
  --hyp-a exp/baseline/decode_dev_other/text \
  --hyp-b exp/candidate/decode_dev_other/text \
  --method both --seed 42 \
  --json-output exp/candidate/significance_dev_other.json
```

Use
`--method bootstrap` or `--method randomization` to run one test. Defaults are
10,000 replicates and seed 42. `--output result.txt` saves the readable report.
`--hyp1`/`--hyp2` and `--num-samples` remain accepted as compatibility aliases.

## Input and scoring

Each non-empty line contains an utterance ID followed by its transcript. Empty
transcripts are valid. IDs are matched irrespective of file order; duplicates,
missing IDs, and unexpected IDs produce an error and a nonzero exit code. ID
matching is always strict; `--strict` is accepted to make that policy explicit.

`--normalization librispeech` (default) uppercases text, splits on whitespace,
and removes ASCII punctuation other than apostrophes, consistent with common
LibriSpeech scoring preparation. `--normalization none` only splits on
whitespace. Unicode letters are preserved. Choose the mode that matches how
the reference and hypotheses were scored elsewhere in the experiment.

WER is computed as aggregated substitutions + deletions + insertions divided
by total reference words. `delta_wer = WER_B - WER_A`; negative means candidate
B has lower WER. Relative WER reduction is `(WER_A - WER_B) / WER_A` and is
null when WER_A is zero.

## Statistics and interpretation

The bootstrap samples utterances with replacement and uses identical sampled
indices for both systems. Its percentile interval describes uncertainty over
utterances in this evaluation set, conditional on the trained models. A zero
reference-word resample is skipped and the valid replicate count is included.

The randomization procedure independently swaps the systems' per-utterance
error counts under the paired null. This assumes the systems are exchangeable
within each utterance under that null. It reports a two-sided Monte Carlo
p-value with the plus-one correction. This is not a test over training seeds.

MAPSSWE is exposed as a method name but currently returns a clear unsupported
error. Its canonical segment normalization and variance details have not been
implemented, so no approximate result is mislabeled. Consult Gillick and Cox,
“Some Statistical Issues in the Comparison of Speech Recognition Algorithms”
(ICASSP 1989), before adding it.

Results from repeated adaptive comparisons on a shared dev set require care.
Approximately 200 comparisons can create substantial selection bias; an
uncorrected `p < 0.05` is not confirmatory evidence. Treat the CI and p-value
as descriptive inputs alongside both dev sets, absolute WER changes, compute
cost, model complexity, and training stability. Do not reject a candidate only
because its p-value exceeds 0.05.

The JSON output is versioned (`schema_version: "1.0"`) and includes input
paths, normalization, counts, assumptions, method results, and conclusion.
Unavailable method fields are JSON `null`. It is suitable for machine parsing
without scraping the human-readable report.
