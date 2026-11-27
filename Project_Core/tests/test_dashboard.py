"""Tests for the offline demo dashboard. They need the local sealed Phase 6 release; skipped on a fresh clone."""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard import data, results, retrieval, server, verify  # noqa: E402
from face_unlearning.metrics import retrieval as project_retrieval  # noqa: E402
from face_unlearning.robust_eval import center_with  # noqa: E402

pytestmark = pytest.mark.skipif(not (data.RELEASE / "claims.json").exists(),
                                reason="local sealed Phase 6 release not present")
CELLS = ("P6_high_s123_00", "P6_medium_s42_00", "P6_low_s2026_01")


def _project_per_query(cell, arm, view):
    z, ids_label, ids = retrieval.load(cell, arm)
    if view == "raw":
        q = g = z
    elif view == "centered":
        q = g = center_with(z)[0].numpy()
    else:
        q, g = z, retrieval.load(cell, "Original")[0]
    out = project_retrieval(q, ids_label, g, ids_label, ids, ids)
    return {r["query_id"]: r for r in out["per_query"]}


@pytest.mark.parametrize("cell", CELLS)
def test_live_query_metrics_equal_project_retrieval(cell):
    meta = data.cells()[cell]
    options = retrieval.query_options(cell)
    queries = options["target"] + [o["image_id"] for o in options["others"][:3]]
    for view in retrieval.VIEWS:
        expected = {arm: _project_per_query(cell, arm, "raw" if arm == "Original" and view != "centered" else view)
                    for arm in data.DEMO_ARMS if meta["arms"].get(arm, {}).get("saved")}
        for query in queries:
            payload = retrieval.compare(cell, query, view)
            for col in payload["columns"]:
                if not col["available"]:
                    continue
                ref = expected[col["arm"]][query]
                assert abs(col["metrics"]["ap"] - ref["ap"]) < 1e-6
                assert col["metrics"]["rank1"] == ref["rank1"]
                assert col["metrics"]["positives"] == ref["positives"]
                assert all(r["image_id"] != query for r in col["results"])  # self excluded


@pytest.mark.parametrize("cell", CELLS)
def test_cell_check_reproduces_saved_metrics(cell):
    check = retrieval.cell_check(cell)
    assert check["rows"] and check["max_diff"] < 1e-6


def test_missing_arm_is_reported_not_zero():
    payload = retrieval.compare("P6_low_s2026_01", retrieval.query_options("P6_low_s2026_01")["target"][0])
    missing = [c for c in payload["columns"] if not c["available"]]
    assert {c["arm"] for c in missing} == {"real_B25", "proxy_P25", "uniform_B3R"}
    assert all("metrics" not in c and c["reason"] == "no feasible candidate" for c in missing)


def test_verification_recomputes_frozen_claims_and_hashes():
    claims = verify.claims()
    assert claims["checked"] == claims["matching"] == 36 and claims["max_abs_diff"] == 0.0
    saved = data.read_json(data.RELEASE / "claims.json")["claims"]["pooled"]["C1_real_B25"]
    assert claims["h1"]["bound"] == saved["lower_bound"]
    hashes = verify.input_hashes()
    assert hashes["checked"] == hashes["matching"] == 21


def test_overview_numbers_come_from_the_exported_tables():
    o = results.overview()
    rows = {(r["left"], r["right"], r["metric"], r["scope"]): r
            for r in data.read_csv(data.TABLES / "exploratory_contrasts.csv")}
    assert o["b25"]["mean"] == float(rows[("real_B25", "no_repair", "test_raw_retained_map", "pooled")]["mean"])
    assert o["h2"]["matched"] == 31 and o["scale"]["runs"] == o["scale"]["runs_planned"] == 924
    assert len(results.hypotheses()["rows"]) == 11


def test_image_ids_are_validated():
    for bad in ("../README.md", "123.jpg", "000001.png", "000001.jpg/../../x"):
        with pytest.raises(ValueError):
            data.image_path(bad)


@pytest.fixture(scope="module")
def live_server():
    httpd = server.serve(port=0, allow_faces=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as res:
        return res.status, res.headers.get("Content-Type"), res.read()


def test_api_returns_finite_json(live_server):
    for path in server.ROUTES:
        status, kind, body = _get(live_server + path)
        assert status == 200 and kind.startswith("application/json")
        assert "NaN" not in body.decode() and "Infinity" not in body.decode()
        json.loads(body)


def test_faces_need_explicit_opt_in(live_server):
    image = retrieval.query_options("P6_high_s123_00")["target"][0]
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(f"{live_server}/face/{image}")
    assert err.value.code == 403
    for path in ("/static/../server.py", "/figures/p7_attacks.pdf"):
        with pytest.raises(urllib.error.HTTPError) as err:
            _get(live_server + path)
        assert err.value.code == 404
    if (data.IMAGES / image).exists():
        status, kind, _ = _get(f"{live_server}/face/{image}?show=1")
        assert status == 200 and kind.startswith("image/")


def test_retrieval_ranks_are_consistent(live_server):
    image = retrieval.query_options("P6_high_s123_00")["target"][0]
    _, _, body = _get(f"{live_server}/api/retrieval?cell=P6_high_s123_00&query={image}&view=raw&k=10")
    payload = json.loads(body)
    for col in payload["columns"]:
        scores = [r["score"] for r in col["results"]]
        assert scores == sorted(scores, reverse=True)
        assert [r["rank"] for r in col["results"]] == list(range(1, 11))
    assert np.isclose(payload["columns"][0]["metrics"]["ap"], 1.0)
