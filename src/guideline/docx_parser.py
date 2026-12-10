"""Parser for 2D Bounding Box annotation guidelines stored in .docx files."""

from __future__ import annotations

import io
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from src.guideline.profile import DEFAULT_ALLOWED_CLASSES, GuidelineProfile

_DOCX_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_KNOWN_CVAT_ISSUES = [
    "UNCERTAIN_CLASS",
    "UNCERTAIN_BOUNDARY",
    "UNCERTAIN_SCOPE",
    "ATTRIBUTE_CHECK",
    "LOW_VISIBILITY",
]


def _extract_docx_paragraphs_and_tables(raw_bytes: bytes) -> tuple[list[str], list[list[list[str]]]]:
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        xml_data = zf.read("word/document.xml")

    root = ET.fromstring(xml_data)
    body = root.find("w:body", _DOCX_NS)
    if body is None:
        return [], []

    paragraphs: list[str] = []
    tables: list[list[list[str]]] = []

    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text for t in child.findall(".//w:t", _DOCX_NS) if t.text).strip()
            if txt:
                paragraphs.append(txt)
        elif tag == "tbl":
            rows: list[list[str]] = []
            for tr in child.findall(".//w:tr", _DOCX_NS):
                cells: list[str] = []
                for tc in tr.findall(".//w:tc", _DOCX_NS):
                    parts = [
                        "".join(t.text or "" for t in p.findall(".//w:t", _DOCX_NS)).strip()
                        for p in tc.findall(".//w:p", _DOCX_NS)
                    ]
                    cells.append(" / ".join(p for p in parts if p))
                if any(cells):
                    rows.append(cells)
            if rows:
                tables.append(rows)
    return paragraphs, tables


def parse_guideline_docx(
    docx_source: bytes | str | Path,
) -> tuple[GuidelineProfile, dict[str, Any]]:
    """Parse a 2D BBox Guideline .docx into a GuidelineProfile + audit summary.

    Intentionally ignores Polygon/Polyline sections and semantic cross-class wording.
    """
    if isinstance(docx_source, (str, Path)):
        src_path = Path(docx_source)
        raw_bytes = src_path.read_bytes()
        doc_name = src_path.name
    else:
        raw_bytes = docx_source
        doc_name = "uploaded_guideline.docx"

    paragraphs, tables = _extract_docx_paragraphs_and_tables(raw_bytes)
    full_text = "\n".join(paragraphs)
    lower_text = full_text.lower()

    detected_classes: list[str] = []
    for tbl in tables:
        for row in tbl:
            if len(row) < 2:
                continue
            prefix = " | ".join(row[:-1]).lower()
            if "rectangle / bounding box" in prefix or (len(row) == 2 and "object instance" in prefix):
                last_cell = row[-1]
                for item in last_cell.split(","):
                    cls_name = item.strip()
                    low_c = cls_name.lower()
                    if (
                        cls_name
                        and low_c not in {"class áp dụng", "rectangle / bounding box"}
                        and "polygon" not in low_c
                        and "polyline" not in low_c
                        and not low_c.startswith("area/")
                        and not low_c.startswith("lane/")
                    ):
                        if cls_name not in detected_classes:
                            detected_classes.append(cls_name)

    if not detected_classes:
        detected_classes = list(DEFAULT_ALLOWED_CLASSES)

    # Occlusion / Truncation max threshold (e.g. "không quá 80%")
    occ_max_ratio = 0.80
    m_pct = re.search(r"không\s+quá\s+(\d{1,2})\s*%", lower_text)
    if m_pct:
        occ_max_ratio = min(0.95, max(0.50, int(m_pct.group(1)) / 100.0))

    # Minimum pixel rule? (.docx usually specifies no pixel floor)
    m_px = re.search(r"(?:tối thiểu|nhỏ hơn|>=)\s*(\d{1,3})\s*(?:px|pixel)", lower_text)
    if m_px and "1280" not in m_px.group(1) and "720" not in m_px.group(1):
        min_box_px = float(m_px.group(1))
        px_note = f"Phát hiện ngưỡng kích thước tối thiểu {min_box_px:.0f}px trong tài liệu"
    else:
        min_box_px = 0.0
        px_note = "Guideline không đặt giới hạn pixel tối thiểu (mặc định 0px — bắt mọi kích thước)"

    # Attribute rules from tables / text (strictly occluded + truncated, never outside)
    table_text_lower = " ".join(" ".join(r) for t in tables for r in t).lower()
    has_occluded = "occluded" in table_text_lower or "occluded" in lower_text or "che khuất" in lower_text
    has_truncated = "truncated" in table_text_lower or "truncated" in lower_text or "biên ảnh" in lower_text

    # In the V1 .docx, "bị cắt bởi biên ảnh" applies to all 4 edges without top-edge exemption
    trunc_edges = ["left", "right", "bottom", "top"]

    detected_issues = [
        iss for iss in _KNOWN_CVAT_ISSUES if iss.lower() in table_text_lower or iss.lower() in lower_text
    ]

    profile = GuidelineProfile(
        name=f"Import từ {doc_name}",
        description="Tự động trích xuất quy tắc 2D Bounding Box (bỏ qua Polygon/Polyline).",
        allowed_classes=detected_classes,
        min_box_px=min_box_px,
        good_boundary_iou=0.62,
        boundary_sym4_min=0.08,
        boundary_min_conf=0.56,
        duplicate_iou_threshold=0.68,
        check_occluded=has_occluded,
        occ_min_overlap_ratio=0.25,
        occ_max_annotate_ratio=occ_max_ratio,
        occ_exempt_over_80=False,
        check_truncated=has_truncated,
        trunc_edges=trunc_edges,
        trunc_margin_px=4.0,
        trunc_min_span_ratio=0.35,
        trunc_min_border_px=28.0,
        trunc_ignore_elevated=False,
        detector_conf_floor=0.60,
        class_swap_margin_floor=0.52,
        flag_low_visibility_context="low_visibility" in {i.lower() for i in detected_issues} or "thiếu sáng" in lower_text,
    )

    report = {
        "source_name": doc_name,
        "detected_bbox_classes": detected_classes,
        "occ_max_annotate_ratio": occ_max_ratio,
        "min_box_px": min_box_px,
        "min_box_px_note": px_note,
        "check_occluded": has_occluded,
        "check_truncated": has_truncated,
        "trunc_edges": trunc_edges,
        "cvat_issue_types": detected_issues,
        "ignored_sections": ["Polygon - Drivable Area", "Polyline - Lane Marking", "Cross-class semantic wording"],
    }
    return profile, report
