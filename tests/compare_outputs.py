"""Compare freshly reproduced results with the submission references."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "_reproduced_outputs"


def compare_csv(expected, actual, tolerance=1e-8):
    pd.testing.assert_frame_equal(
        pd.read_csv(expected), pd.read_csv(actual), rtol=0, atol=tolerance,
        check_exact=False,
    )


def compare_nested(reference, result):
    if isinstance(reference, dict):
        assert reference.keys() == result.keys()
        for key in reference:
            compare_nested(reference[key], result[key])
    elif isinstance(reference, list):
        assert len(reference) == len(result)
        for left, right in zip(reference, result):
            compare_nested(left, right)
    elif isinstance(reference, float):
        np.testing.assert_allclose(result, reference, rtol=1e-8, atol=1e-6)
    else:
        assert result == reference, (result, reference)


def check_models():
    checks = pd.read_csv(OUT / "smoke_tests.csv")
    expected = pd.read_csv(DATA / "upstream_derived/smoke_tests.csv")
    assert set(checks.test_id) == set(expected.test_id) and len(checks) == 42
    assert checks.status.eq("PASS").all()
    for filename in ("shear_full_profile_replay_165states.csv", "rim_false_pass_profile.csv"):
        compare_csv(DATA / "verification" / filename, OUT / "profiles" / filename)
    histories = pd.read_csv(OUT / "profiles/archive_comparison.csv")
    assert histories.run_id.nunique() == 19 and histories.max_abs_history_difference.max() < 1e-5
    expected = pd.read_csv(ROOT / "reproduction_reports/V5.1.1_paired_L4_L5_L6.csv")
    rebuilt = pd.read_csv(OUT / "paired.csv")
    ids = ["l6_run_id", "stage", "ref_case", "r0"]
    pd.testing.assert_frame_equal(expected[ids], rebuilt[ids])
    for level in (4, 5, 6):
        field = f"err_L{level}_pct"
        np.testing.assert_allclose(rebuilt[field], expected[field], rtol=0, atol=.002)
    print("42 spectral checks, 165 states, the rim profile and all ten paired parcel rows agree.")


def check_figures():
    compare_csv(DATA / "figure1_source.csv", OUT / "figure1_panels/Source_data.csv")
    compare_csv(DATA / "figure1_surface_section.csv", OUT / "figure1_panels/Surface_section.csv")
    reference = ROOT / "figures/reference"
    rebuilt = OUT / "figures"
    changed = []
    for name in [f"Fig{i}" for i in range(1, 12)] + [f"FigS{i}" for i in range(1, 7)]:
        tree = ElementTree.parse(rebuilt / "drawio" / f"{name}.drawio")
        assert tree.getroot().tag == "mxfile" and tree.find("diagram") is not None
        with pymupdf.open(reference / f"{name}.pdf") as a, pymupdf.open(rebuilt / "PDF" / f"{name}.pdf") as b:
            assert len(a) == len(b) == 1
            ra = a[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
            rb = b[0].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
            if (ra.width, ra.height, ra.samples) != (rb.width, rb.height, rb.samples):
                changed.append(name)
    for name in ("Fig1", "Graphical_Abstract"):
        expected = ElementTree.parse(ROOT / "figures/editable" / f"{name}.drawio")
        actual = ElementTree.parse(rebuilt / "drawio" / f"{name}.drawio")
        # Font-dependent text-box widths may differ on another operating system.
        for tree in (expected, actual):
            assert tree.find(".//mxGraphModel") is not None
        assert len(expected.findall(".//mxCell")) == len(actual.findall(".//mxCell"))
    with Image.open(reference / "Graphical_Abstract.jpg") as a, Image.open(rebuilt / "Graphical_Abstract.jpg") as b:
        assert a.size == b.size == (1800, 1500)
        if a.convert("RGB").tobytes() != b.convert("RGB").tobytes():
            changed.append("Graphical_Abstract")
    if changed:
        print("Visual differences from the release rendering (check fonts and plot layout):", ", ".join(changed))
    else:
        print("All 17 figures at 108 dpi and the graphical abstract match their reference pixels.")
    return changed


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_experiment():
    dest = OUT / "experiment"
    ref = read_json(DATA / "upstream_derived/bootstrap_630.json")
    run = read_json(dest / "bootstrap_630.json")
    for key in ("seed", "n_boot", "n_folds_traj_cv", "archive_verification", "per_case_bootstrap",
                "bootstrap_exponent_summary", "cv_21_validation"):
        compare_nested(ref[key], run[key])
    compare_csv(DATA / "derived/e02_paired_bootstrap_summary.csv", dest / "e02_paired_bootstrap_summary.csv")
    name = "e02_paired_bootstrap_loco.json"
    ref = read_json(DATA / "derived" / name)
    run = read_json(dest / name)
    compare_nested(ref["direct_loco_lcco_21cases"], run["direct_loco_lcco_21cases"])
    print("Experimental archive counts, 21 case fits, grouped comparisons and holdout results agree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="store_true", help="also check raw-data reanalysis")
    parser.add_argument("--exact-images", action="store_true", help="fail on any visual difference")
    parser.add_argument("--figures-only", action="store_true", help="compare the figure build without rerunning model checks")
    args = parser.parse_args()
    if not args.figures_only:
        check_models()
    changed = check_figures()
    if args.experiment:
        check_experiment()
    if args.exact_images and changed:
        raise SystemExit(1)
