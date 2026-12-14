"""Validate the paired AISBench matrix without launching any backend."""

import csv
import io
import json
import sys

import pytest
from test_completion_reservation import script

matrix = script("audit_four_arm_matrix")


def fixtures(datasets=("hit80",), reps=1):
    rows = []
    for ds, rep, arm in matrix.schedule(datasets, reps):
        n = matrix.REQUESTS[ds]
        rate = {"B1": 500, "A1": 1000, "B2": 600, "A3": 1050}[arm]
        row = dict.fromkeys(matrix.MEASURED, 100)
        row.update(
            dataset=ds,
            rep=rep,
            arm=arm,
            commit="83f71c2",
            engine_epoch=f"{ds}-{arm}-{rep}-0|{ds}-{arm}-{rep}-1",
            deployment_sha256="a" * 64,
            dataset_sha256=ds[-2] * 64,
            cc=64,
            requests=n,
            succeeded=n,
            failed=0,
            prompt_tokens=n * 40960,
            output_tokens=n * 512,
            output_tok_s=rate,
            duration_s=round(n * 512 / rate, 1),
            ttft_avg_ms=rep * 100 if arm == "A1" else 100,
        )
        rows.append(row)
    return rows


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=matrix.COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


def test_complete_paired_matrix_is_order_independent():
    rows = fixtures(matrix.REQUESTS, reps=3)
    report = matrix.audit(csv_text(reversed(rows)))
    assert report["passed"] and not report["screen_only"] and report["trials"] == 36
    assert {r["arm"] for r in rows[::12]} == {"B1", "A1", "B2"}
    for result in report["datasets"].values():
        assert result["mean_interaction"]["output_tok_s"] == -50
        assert result["arm_means"]["A3"]["output_tok_s"] == 1050
        diffs = result["paired_mean_change_pct"]
        assert diffs["A3_vs_A1"]["output_tok_s"] == pytest.approx(5)
        assert diffs["B2_vs_B1"]["output_tok_s"] == pytest.approx(20)
        assert diffs["A3_vs_A1"]["ttft_avg_ms"] == pytest.approx((0 - 50 - 200 / 3) / 3)
        trends = result["paired_spread"]["A3_vs_A1"]
        assert trends["ttft_avg_ms"]["improved"] == 2 and trends["ttft_avg_ms"]["tied"] == 1
        assert trends["ttft_avg_ms"]["min_pct"] == pytest.approx(-200 / 3)
        assert trends["output_tok_s"]["improved"] == trends["duration_s"]["improved"] == 3
    with pytest.raises(ValueError, match="missing"):
        matrix.audit(csv_text(rows[:-1]))
    for row in rows:
        row["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="share dataset_sha256"):
        matrix.audit(csv_text(rows))


def test_routing_pair_uses_actual_fixed_work_and_keeps_reversals_visible():
    rows = [r for r in fixtures(reps=3) if r["arm"] in ("A1", "A3")]
    for r in rows:
        r["arm"] = "control" if r["arm"] == "A1" else "candidate"
        if r["rep"] == 3 and r["arm"] == "candidate":
            r.update(duration_s=r["output_tokens"] / 900, output_tok_s=900)
    results = matrix.audit(csv_text(rows), ["hit80"], routing_pair=True)
    assert results["trials"] == 6
    ds = results["datasets"]["hit80"]
    assert ds["paired_spread"]["candidate_vs_control"]["output_tok_s"]["improved"] == 2
    assert ds["aggregate_output_change_pct"]["candidate_vs_control"] < 0
    assert "mean_interaction" not in ds
    assert [arm for _, _, arm in matrix.schedule(["hit80"], 3, routing_pair=True)] == [
        "control",
        "candidate",
        "candidate",
        "control",
        "control",
        "candidate",
    ]
    rows[0]["succeeded"] -= 1
    rows[0]["output_tokens"] -= 512
    with pytest.raises(ValueError, match="succeeded"):
        matrix.audit(csv_text(rows), ["hit80"], routing_pair=True)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("requests", 229),
        ("succeeded", 227),
        ("failed", 1),
        ("prompt_tokens", 0),
        ("prompt_tokens", 228 * 40960 + 1),
        ("output_tokens", 228 * 511),
        ("output_tok_s", "inf"),
        ("commit", "e2a1c86"),
        ("cc", 32),
        ("deployment_sha256", "b" * 64),
        ("dataset_sha256", "b" * 64),
        ("ttft_p50_ms", 200),
        ("e2el_avg_ms", "nan"),
        ("engine_epoch", "new|hit80-B1-1-0"),
        ("arm", "B1"),
    ],
)
def test_invalid_matrix_is_not_summarized(field, bad):
    rows = fixtures()
    rows[1][field] = bad
    with pytest.raises(ValueError, match="line 3"):
        matrix.audit(csv_text(rows), ["hit80"], reps=1)


def test_historical_rate_mismatch_and_rounded_rate():
    rows = fixtures()
    rows[1].update(duration_s=126, output_tok_s=897.9)
    with pytest.raises(ValueError, match="inconsistent"):
        matrix.audit(csv_text(rows), ["hit80"], reps=1)
    rows[1].update(output_tokens=113152)
    with pytest.raises(ValueError, match=r"agrees with actual output_tokens=113152.*228.*512 = 116736"):
        matrix.audit(csv_text(rows), ["hit80"], reps=1)
    rows[1].update(duration_s=113.4, output_tok_s=1029.1, output_tokens=116736)
    assert matrix.audit(csv_text(rows), ["hit80"], reps=1)["screen_only"]


def test_measured_input_and_output_counts_drive_derived_throughputs():
    rows = fixtures()
    for row in rows:
        row["prompt_tokens"] = 9_316_977
    result = matrix.audit(csv_text(rows), ["hit80"], reps=1)["datasets"]["hit80"]
    assert result["prompt_tokens_per_trial"] == 9_316_977
    assert result["output_tokens_per_trial"] == 116_736
    a3 = result["arm_means"]["A3"]
    assert a3["input_tok_s"] == pytest.approx(9_316_977 / a3["duration_s"])
    assert a3["total_tok_s"] == pytest.approx((9_316_977 + 116_736) / a3["duration_s"])
    assert a3["requests_per_s"] == pytest.approx(228 / a3["duration_s"])
    ratio = result["arm_means"]["A1"]["duration_s"] / a3["duration_s"]
    for name in ("input_tok_s", "total_tok_s", "requests_per_s"):
        assert result["paired_mean_change_pct"]["A3_vs_A1"][name] == pytest.approx(100 * (ratio - 1))
        assert name in result["mean_interaction"]


def test_cli_template_and_screen(tmp_path, monkeypatch):
    path, target = tmp_path / "trials.csv", tmp_path / "report.json"
    args = ["audit_four_arm_matrix.py", "--datasets", "hit80", "--reps", "1"]
    monkeypatch.setattr(sys, "argv", [*args, "--template", str(path)])
    matrix.main()
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert {row["arm"] for row in rows} == set(matrix.ARMS) and len(rows) == 4
    assert all(not row["commit"] for row in rows)
    path.write_text(csv_text(fixtures()).getvalue(), encoding="utf-8-sig")
    monkeypatch.setattr(sys, "argv", [*args, "--input", str(path), "--output", str(target)])
    matrix.main()
    assert json.loads(target.read_text(encoding="utf-8"))["screen_only"]


def test_explicit_dp2_c32_workload(tmp_path, monkeypatch):
    path, target = tmp_path / "trials.csv", tmp_path / "report.json"
    args = [
        "audit_four_arm_matrix.py",
        "--datasets",
        "长输入=131",
        "--reps",
        "1",
        "--cc",
        "32",
        "--workers",
        "2",
        "--output-tokens-per-request",
        "256",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--template", str(path)])
    matrix.main()
    assert {row["dataset"] for row in csv.DictReader(path.read_text(encoding="utf-8").splitlines())} == {
        "长输入"
    }
    rows = fixtures()
    for row in rows:
        row.update(
            dataset="长输入",
            cc=32,
            requests=131,
            succeeded=131,
            output_tokens=131 * 256,
            duration_s=131 * 256 / row["output_tok_s"],
        )
    path.write_text(csv_text(rows).getvalue(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*args, "--input", str(path), "--output", str(target)])
    matrix.main()
    result = json.loads(target.read_text(encoding="utf-8"))
    assert result["cc"] == 32 and result["workers"] == 2 and result["output_tokens_per_request"] == 256
    assert result["datasets"]["长输入"]["aggregate_output_tok_s"]["A3"] == pytest.approx(1050)
    with pytest.raises(ValueError, match="expected 4 engine epochs"):
        matrix.audit(csv_text(rows), {"长输入": 131}, reps=1, cc=32, output_tokens_per_request=256, workers=4)
    with pytest.raises(ValueError, match="requires 131 successful requests x 512"):
        matrix.audit(csv_text(rows), ["长输入=131"], reps=1, cc=32)
    with pytest.raises(ValueError, match="requests must equal 132"):
        matrix.audit(csv_text(rows), ["长输入=132"], reps=1, cc=32, output_tokens_per_request=256)


@pytest.mark.parametrize("bad", [["new"], ["hit80", "hit80=200"], ["a=0"], ["=1"], ["x=1.1"], []])
def test_no_implicit_dataset_size_or_ambiguous_grid(bad):
    with pytest.raises(ValueError):
        matrix.audit(csv_text(fixtures()), bad, reps=1)


def test_override_old_dataset_size_is_explicit():
    assert matrix.request_plan(["hit80=61", "hit30"]) == {"hit80": 61, "hit30": 190}
    assert matrix.request_plan(["hit80"]) == {"hit80": 228}
    for bad in (dict(cc=0), dict(workers=False), dict(output_tokens_per_request=-1)):
        with pytest.raises(ValueError, match="positive"):
            matrix.audit(csv_text(fixtures()), ["hit80"], reps=1, **bad)
