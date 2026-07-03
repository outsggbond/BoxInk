"""Tests for logic.quality — QualityEngine rule checks, filtering, and summary."""


from data.annotation import Annotation
from data.image import ImageItem
from data.project import ProjectConfig
from logic.quality import QualityEngine, QAReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_project(annotations, img_w=640, img_h=480, img_name="test.jpg"):
    """Create a minimal ProjectConfig with a single image holding *annotations*."""
    img = ImageItem(
        id="test-001",
        name=img_name,
        local_path=f"images/{img_name}",
        width=img_w,
        height=img_h,
        annotations=annotations,
    )
    return ProjectConfig(
        project_name="qa_test",
        project_dir="/tmp/qa_test",
        image_list=[img],
    )


# ===========================================================================
# R01 — Empty label
# ===========================================================================

def test_r01_empty_label():
    """Empty label string should trigger an ERROR report with rule R01."""
    ann = Annotation(x1=10, y1=10, x2=100, y2=100, label="")
    project = _make_project([ann])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r01 = [r for r in reports if r.rule == "R01"]

    assert len(r01) == 1
    assert r01[0].level == "ERROR"
    assert r01[0].image_name == "test.jpg"
    assert r01[0].annotation_index == 0


def test_r01_valid_label():
    """A non-empty label should produce no R01 reports."""
    ann = Annotation(x1=10, y1=10, x2=100, y2=100, label="car")
    project = _make_project([ann])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r01 = [r for r in reports if r.rule == "R01"]

    assert len(r01) == 0


# ===========================================================================
# R02 — Extreme size
# ===========================================================================

def test_r02_too_small():
    """Annotation with area < 20 px should trigger a WARNING R02."""
    # 4 x 4 = 16 px^2
    ann = Annotation(x1=0, y1=0, x2=4, y2=4, label="dot")
    project = _make_project([ann])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r02 = [r for r in reports if r.rule == "R02" and "过小" in r.message]

    assert len(r02) == 1
    assert r02[0].level == "WARNING"


# ===========================================================================
# R03 — Abnormal aspect ratio
# ===========================================================================

def test_r03_abnormal_aspect_ratio():
    """Very tall/narrow box (w/h < 0.02) should trigger WARNING R03."""
    # w=1, h=1000  ->  ratio = 0.001
    ann = Annotation(x1=100, y1=0, x2=101, y2=1000, label="line")
    project = _make_project([ann], img_w=640, img_h=1200)
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r03 = [r for r in reports if r.rule == "R03"]

    assert len(r03) == 1
    assert r03[0].level == "WARNING"


# ===========================================================================
# R04 — IoU conflict (overlapping boxes with different labels)
# ===========================================================================

def test_r04_iou_conflict():
    """Two nearly identical boxes with different labels should trigger ERROR R04."""
    # box_a = (10,10)-(100,100)  area=8100
    # box_b = (10,10)-(101,101)  area=8281
    # intersection = 8100, union = 8281  ->  IoU ~ 0.978
    ann_a = Annotation(x1=10, y1=10, x2=100, y2=100, label="cat")
    ann_b = Annotation(x1=10, y1=10, x2=101, y2=101, label="dog")
    project = _make_project([ann_a, ann_b])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r04 = [r for r in reports if r.rule == "R04"]

    assert len(r04) >= 1
    assert r04[0].level == "ERROR"


def test_r04_same_label_no_conflict():
    """High-IoU boxes with the SAME label should NOT trigger R04."""
    ann_a = Annotation(x1=10, y1=10, x2=100, y2=100, label="cat")
    ann_b = Annotation(x1=10, y1=10, x2=101, y2=101, label="cat")
    project = _make_project([ann_a, ann_b])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r04 = [r for r in reports if r.rule == "R04"]

    assert len(r04) == 0


# ===========================================================================
# R05 — Out-of-bounds coordinates
# ===========================================================================

def test_r05_out_of_bounds():
    """Annotation extending past image dimensions should trigger ERROR R05."""
    # x2=700 > img_w=640
    ann = Annotation(x1=10, y1=10, x2=700, y2=100, label="box")
    project = _make_project([ann], img_w=640, img_h=480)
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r05 = [r for r in reports if r.rule == "R05"]

    assert len(r05) >= 1
    assert r05[0].level == "ERROR"


# ===========================================================================
# R06 — Invalid polygon
# ===========================================================================

def test_r06_invalid_polygon():
    """Polygon with fewer than 3 vertices should trigger ERROR R06."""
    ann = Annotation(
        x1=0, y1=0, x2=10, y2=10,
        label="bad",
        polygon_points=[{"x": 0, "y": 0}, {"x": 10, "y": 10}],
    )
    project = _make_project([ann])
    engine = QualityEngine(project)

    reports = engine.run_full_check()
    r06 = [r for r in reports if r.rule == "R06"]

    assert len(r06) == 1
    assert r06[0].level == "ERROR"


# ===========================================================================
# filter_by_level / get_summary
# ===========================================================================

def test_filter_by_level():
    """filter_by_level should return only reports matching the requested level."""
    reports = [
        QAReport("a.jpg", 0, "ERROR", "R01", "empty label", ""),
        QAReport("a.jpg", 1, "WARNING", "R02", "too small", "car"),
        QAReport("a.jpg", 2, "WARNING", "R03", "aspect", "car"),
        QAReport("a.jpg", 3, "INFO", "R99", "note", "dog"),
    ]
    engine = QualityEngine(_make_project([]))

    assert len(engine.filter_by_level(reports, "ERROR")) == 1
    assert len(engine.filter_by_level(reports, "WARNING")) == 2
    assert len(engine.filter_by_level(reports, "INFO")) == 1
    assert len(engine.filter_by_level(reports, "error")) == 1  # case-insensitive


def test_get_summary():
    """get_summary should count totals and per-level breakdowns correctly."""
    reports = [
        QAReport("a.jpg", 0, "ERROR", "R01", "msg", ""),
        QAReport("a.jpg", 1, "ERROR", "R05", "msg", "car"),
        QAReport("a.jpg", 2, "WARNING", "R02", "msg", "car"),
        QAReport("a.jpg", 3, "INFO", "R99", "msg", "dog"),
    ]
    engine = QualityEngine(_make_project([]))
    summary = engine.get_summary(reports)

    assert summary["total"] == 4
    assert summary["errors"] == 2
    assert summary["warnings"] == 1
    assert summary["infos"] == 1
