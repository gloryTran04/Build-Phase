"""One-command helper for a teammate to upload their assigned 400-image 6-class pack to CVAT + push SpotlightQC Issues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.cvat_bridge.live_sync import BDD100K_HEX_COLORS, CVATConnectionConfig, connect_cvat_client

CLASSES_6 = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"]


def _build_6class_label_specs():
    from cvat_sdk.api_client import models

    specs = []
    for cls_name in CLASSES_6:
        specs.append(
            models.PatchedLabelRequest(
                name=cls_name,
                color=BDD100K_HEX_COLORS.get(cls_name, "#00ff88"),
                attributes=[
                    models.AttributeRequest(
                        name="occluded",
                        mutable=True,
                        input_type=models.InputTypeEnum("checkbox"),
                        values=["false", "true"],
                        default_value="false",
                    ),
                    models.AttributeRequest(
                        name="truncated",
                        mutable=True,
                        input_type=models.InputTypeEnum("checkbox"),
                        values=["false", "true"],
                        default_value="false",
                    ),
                ],
            )
        )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload member's 400-image 6-class pack + SpotlightQC Issues to CVAT")
    parser.add_argument("--member", required=True, help="e.g. bang, vinh, chau, thai, giang")
    parser.add_argument("--url", default="http://localhost:8080", help="CVAT server URL")
    parser.add_argument("--user", default="", help="CVAT username")
    parser.add_argument("--password", default="", help="CVAT password")
    parser.add_argument("--token", default="", help="CVAT API token (optional instead of user/password)")
    parser.add_argument("--push-issues", action="store_true", default=True, help="Push SpotlightQC Issues onto CVAT")
    args = parser.parse_args()

    pack_dir = REPO / "exports" / "team_6class_5members" / args.member
    if not pack_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {pack_dir}")

    img_dir = pack_dir / "images"
    xml_path = pack_dir / "annotations_cvat.xml"
    issues_path = pack_dir / "spotlight_issues.json"

    # Match exact frame order from spotlight_issues / annotations_bdd100k.json
    bdd_recs = json.loads((pack_dir / "annotations_bdd100k.json").read_text(encoding="utf-8"))
    resources = [img_dir / rec["name"] for rec in bdd_recs if (img_dir / rec["name"]).exists()]
    if not resources:
        raise RuntimeError(f"Không tìm thấy ảnh .jpg trong {img_dir}")

    from cvat_sdk.api_client import models

    conn = CVATConnectionConfig(
        base_url=args.url,
        username=args.user,
        password=args.password,
        api_token=args.token,
    )
    spec = models.TaskWriteRequest(
        name=f"BDD100K_6Class_{args.member}_{len(resources)}imgs",
        labels=_build_6class_label_specs(),
    )

    with connect_cvat_client(conn) as client:
        task = client.tasks.create_from_data(
            spec=spec,
            resources=resources,
            annotation_path=str(xml_path),
            annotation_format="CVAT 1.1",
        )
        jobs = task.get_jobs()
        job_id = int(jobs[0].id) if jobs else 0
        task_id = int(task.id)
        print(f"Created CVAT Task #{task_id} / Job #{job_id} ({len(resources)} images)")

        created_issues = 0
        if args.push_issues and job_id and issues_path.exists():
            issues_list = json.loads(issues_path.read_text(encoding="utf-8"))
            for item in issues_list:
                f_idx = int(item["cvat_frame"])
                for r in item.get("reasons", [])[:4]:
                    msg = f"[SpotlightQC | {r['issue_type']} | {r['severity']}] {r['message_vi']}"
                    bbox = r.get("bbox_hint") or [20.0, 20.0, 150.0, 70.0]
                    pos = [round(float(v), 2) for v in bbox[:4]]
                    req = models.IssueWriteRequest(frame=f_idx, job=job_id, position=pos, message=msg)
                    client.api_client.issues_api.create(req)
                    created_issues += 1
            print(f"Pushed {created_issues} SpotlightQC Issues onto Job #{job_id}")

        clean_url = conn.clean_url
        print(f"Open in CVAT: {clean_url}/tasks/{task_id}/jobs/{job_id}" if job_id else f"{clean_url}/tasks/{task_id}")


if __name__ == "__main__":
    main()
