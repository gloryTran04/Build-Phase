"""CVAT XML 1.1 importer/exporter, Deep-Link builder, and REST API client."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

from src.config import BDD100K_CLASSES
from src.schemas import BBoxAnnotation, FrameRecord, SceneAttributes

VALID_CLASSES = set(BDD100K_CLASSES)


def parse_cvat_xml(xml_source: Path | str) -> list[FrameRecord]:
    """Parse CVAT for Images 1.1 XML file or XML string into FrameRecord objects."""
    if isinstance(xml_source, Path) or (
        isinstance(xml_source, str) and not xml_source.lstrip().startswith("<")
    ):
        tree = ET.parse(Path(xml_source))
        root = tree.getroot()
    else:
        root = ET.fromstring(xml_source)

    frames: list[FrameRecord] = []
    for idx, img_elem in enumerate(root.findall(".//image")):
        frame_id = int(img_elem.attrib.get("id", idx))
        name = str(img_elem.attrib.get("name", f"frame_{frame_id:04d}.jpg"))
        width = int(float(img_elem.attrib.get("width", 1280)))
        height = int(float(img_elem.attrib.get("height", 720)))

        weather = "clear"
        timeofday = "daytime"
        scene = "city street"
        ann_time = 24.0

        annotations: list[BBoxAnnotation] = []
        for box_idx, box_elem in enumerate(img_elem.findall("box"), start=1):
            label = str(box_elem.attrib.get("label", ""))
            if label not in VALID_CLASSES:
                continue
            xtl = float(box_elem.attrib["xtl"])
            ytl = float(box_elem.attrib["ytl"])
            xbr = float(box_elem.attrib["xbr"])
            ybr = float(box_elem.attrib["ybr"])
            occluded = box_elem.attrib.get("occluded", "0") in {"1", "true", "True"}
            truncated = False

            for attr_elem in box_elem.findall("attribute"):
                aname = attr_elem.attrib.get("name", "").lower()
                aval = (attr_elem.text or "").strip().lower()
                if aname == "occluded":
                    occluded = aval in {"true", "1", "yes"}
                elif aname == "truncated":
                    truncated = aval in {"true", "1", "yes"}

            annotations.append(
                BBoxAnnotation(
                    ann_id=box_idx,
                    category=label,
                    bbox=[xtl, ytl, xbr, ybr],
                    occluded=occluded,
                    truncated=truncated,
                )
            )

        for tag_elem in img_elem.findall("tag"):
            tlabel = tag_elem.attrib.get("label", "").lower()
            if tlabel in {"night", "daytime", "dawn/dusk"}:
                timeofday = tlabel
            elif tlabel in {"clear", "rainy", "foggy", "snowy", "overcast"}:
                weather = tlabel

        frames.append(
            FrameRecord(
                image_id=name,
                cvat_frame=frame_id,
                width=width,
                height=height,
                scene_attrs=SceneAttributes(
                    weather=weather,
                    scene=scene,
                    timeofday=timeofday,
                    brightness=50.0 if timeofday == "night" else 135.0,
                    glare_ratio=0.04 if timeofday == "night" else 0.01,
                    annotation_time_sec=ann_time,
                ),
                annotations=annotations,
                predictions=[],
            )
        )
    return frames


def export_frames_to_cvat_xml(frames: list[FrameRecord], output_path: Path | str) -> str:
    """Export FrameRecords to CVAT for Images 1.1 XML format ready for app.cvat.ai import."""
    root = ET.Element("annotations")
    version = ET.SubElement(root, "version")
    version.text = "1.1"

    for frame in frames:
        img_el = ET.SubElement(
            root,
            "image",
            {
                "id": str(frame.cvat_frame),
                "name": frame.image_id,
                "width": str(frame.width),
                "height": str(frame.height),
            },
        )
        ET.SubElement(img_el, "tag", {"label": frame.scene_attrs.timeofday})
        ET.SubElement(img_el, "tag", {"label": frame.scene_attrs.weather})

        for ann in frame.annotations:
            box_el = ET.SubElement(
                img_el,
                "box",
                {
                    "label": ann.category,
                    "occluded": "1" if ann.occluded else "0",
                    "xtl": f"{ann.bbox[0]:.2f}",
                    "ytl": f"{ann.bbox[1]:.2f}",
                    "xbr": f"{ann.bbox[2]:.2f}",
                    "ybr": f"{ann.bbox[3]:.2f}",
                    "z_order": "0",
                },
            )
            trunc_attr = ET.SubElement(box_el, "attribute", {"name": "truncated"})
            trunc_attr.text = "true" if ann.truncated else "false"

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_file, encoding="utf-8", xml_declaration=True)
    return str(out_file)


def fetch_cvat_job_annotations_rest(
    base_url: str,
    job_id: int,
    api_token: str,
    timeout_sec: int = 20,
) -> dict[str, Any]:
    """Fetch raw job annotations JSON directly from CVAT v2 REST API (app.cvat.ai compatible)."""
    clean_url = base_url.rstrip("/")
    headers = {
        "Authorization": f"Token {api_token}",
        "Accept": "application/vnd.cvat+json",
    }
    resp = requests.get(
        f"{clean_url}/api/jobs/{job_id}/annotations",
        headers=headers,
        timeout=timeout_sec,
    )
    resp.raise_for_status()
    return resp.json()
