"""Tests for paired ASR WER comparison."""

import json

import pytest

from espnet3.cli.p_value_asr.command import (
    _edit_counts,
    _read_kaldi_text,
    compare,
    main,
)


def test_edit_counts_cover_substitution_deletion_insertion():
    assert _edit_counts("a b c".split(), "a x".split()) == (1, 1, 0)
    assert _edit_counts("a".split(), "a b".split()) == (0, 0, 1)


@pytest.mark.parametrize(
    "baseline,candidate,expected",
    [("a b c", "a b c", 0), ("a b", "a b c", -1 / 3), ("a b c", "a b", 1 / 3)],
)
def test_delta_direction(baseline, candidate, expected):
    result = compare(
        {"u": "a b c"},
        {"u": baseline},
        {"u": candidate},
        method="both",
        n_bootstrap=100,
        n_randomizations=100,
    )
    assert result["delta_wer"] == pytest.approx(expected)


def test_order_matching_and_corpus_wer():
    refs = {"u2": "a", "u1": "a a a a a a a a a"}
    hyp_a = {"u1": "a a a a a a a a", "u2": ""}
    hyp_b = {"u2": "a", "u1": "a a a a a a a a a"}
    result = compare(refs, hyp_a, hyp_b, method="bootstrap", n_bootstrap=20)
    assert result["utterance_ids"] == ["u1", "u2"]
    assert result["wer_a"] == pytest.approx(2 / 10)
    assert result["wer_b"] == 0


def test_equal_wer_different_error_counts():
    result = compare(
        {"u1": "a b", "u2": "a b"},
        {"u1": "x b", "u2": "a b"},
        {"u1": "a b", "u2": "x b"},
        method="randomization",
        n_randomizations=10,
    )
    assert result["wer_a"] == result["wer_b"]
    assert result["delta_wer"] == 0


@pytest.mark.parametrize(
    "a,b", [({"u": "a"}, {"v": "a"}), ({"u": "a", "u2": "a"}, {"u": "a"})]
)
def test_id_mismatch_fails(a, b):
    with pytest.raises(ValueError, match="IDs do not match"):
        compare({"u": "a"}, a, b)


def test_duplicate_empty_and_unicode(tmp_path):
    path = tmp_path / "duplicates"
    path.write_text("u one\nu two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        _read_kaldi_text(path)
    result = compare(
        {"u": "café"},
        {"u": ""},
        {"u": "café"},
        method="bootstrap",
        n_bootstrap=5,
        normalization="none",
    )
    assert result["counts"]["model_a"]["deletions"] == 1
    assert result["wer_b"] == 0


def test_zero_word_reference_rejected():
    with pytest.raises(ValueError, match="no words"):
        compare({"u": ""}, {"u": ""}, {"u": "a"})


def test_randomness_reproducible_and_bootstrap_ci():
    args = ({"1": "a b", "2": "a b"}, {"1": "a b", "2": "a b"}, {"1": "a", "2": "a"})
    first = compare(
        *args, method="both", n_bootstrap=101, n_randomizations=101, seed=42
    )
    second = compare(
        *args, method="both", n_bootstrap=101, n_randomizations=101, seed=42
    )
    assert first == second
    assert first["bootstrap"]["ci_excludes_zero"]
    assert first["randomization"]["p_value_two_sided"] > 0


def test_cli_json_and_exit_code(tmp_path, capsys):
    paths = []
    for name, value in (("ref", "u a b"), ("a", "u a b"), ("b", "u a")):
        path = tmp_path / name
        path.write_text(value + "\n", encoding="utf-8")
        paths.append(path)
    out = tmp_path / "result.json"
    main(
        [
            "--ref",
            str(paths[0]),
            "--hyp-a",
            str(paths[1]),
            "--hyp-b",
            str(paths[2]),
            "--n-bootstrap",
            "10",
            "--method",
            "both",
            "--json-output",
            str(out),
        ]
    )
    assert "ASR Statistical Comparison" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["wer_unit"] == "fraction"
    assert "inputs" in data and data["randomization"] is not None


def test_mapsswe_is_not_fabricated():
    with pytest.raises(ValueError, match="unsupported"):
        compare({"u": "a"}, {"u": "a"}, {"u": "a"}, method="mapsswe")
