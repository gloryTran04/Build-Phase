"""Unit tests for BDD100K parser, Parquet loader, street-scene renderer, and error simulator."""

from __future__ import annotations

from pathlib import Path

from src.data.bdd100k_parser import (
    compute_image_optical_stats,
    parse_bdd100k_json,
    save_frames_to_bdd100k_json,
    save_predictions_to_parquet,
)
from src.data.error_simulator import (
    generate_synthetic_bdd100k_benchmark,
    render_driving_scene_image,
)


def test_bdd100k_json_and_parquet_roundtrip(tmp_path: Path) -> None:
    clean_frames, noisy_frames, gts = generate_synthetic_bdd100k_benchmark(
        n_frames=40, error_frame_rate=0.30, seed=101
    )
    assert len(clean_frames) == 40
    assert len(noisy_frames) == 40
    assert len(gts) == 40

    err_count = sum(1 for g in gts if g.has_error)
    assert 5 <= err_count <= 25

    json_path = tmp_path / "labels.json"
    pq_path = tmp_path / "preds.parquet"
    img_dir = tmp_path / "imgs"
    render_driving_scene_image(clean_frames[0], img_dir / clean_frames[0].image_id)

    save_frames_to_bdd100k_json(noisy_frames, json_path)
    save_predictions_to_parquet(noisy_frames, pq_path)

    reloaded = parse_bdd100k_json(json_path, images_dir=img_dir, predictions_parquet=pq_path)
    assert len(reloaded) == 40
    assert reloaded[0].image_id == noisy_frames[0].image_id
    assert len(reloaded[0].annotations) == len(noisy_frames[0].annotations)
    assert len(reloaded[0].predictions) == len(noisy_frames[0].predictions)

    brightness, glare, blur = compute_image_optical_stats(img_dir / clean_frames[0].image_id)
    assert 5.0 <= brightness <= 250.0
    assert 0.0 <= glare <= 1.0
    assert blur > 0.0
