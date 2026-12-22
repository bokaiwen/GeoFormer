import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

ROOT = Path(r"/data/scybw5/mapping_challenge/v2.0")
TRAIN_SOURCE = ROOT / "train/annotations/annotation.json"
TRAIN_TARGET = ROOT / "train/annotations/annotation-small.json"
VAL_SOURCE = ROOT / "val/annotations/annotation.json"
VAL_TARGET = ROOT / "val/annotations/annotation-small.json"
TEST_SOURCE = ROOT / "test/annotations/annotation.json"
TEST_TARGET = ROOT / "test/annotations/annotation-small.json"
SAMPLE_RATIO = 0.15
SEED = 42


def sample_annotations(source, target):
    print(f"Loading {source}", flush=True)

    rng = Random(SEED)
    with source.open(encoding="utf-8") as file:
        data = json.load(file)

    building_counts = Counter(ann["image_id"] for ann in data["annotations"])
    original_by_image = {}
    by_density = defaultdict(list)

    for image in data["images"]:
        image_id = image["id"]
        source_id = image["augmentation_source_id"]
        original_by_image[image_id] = image_id if source_id is None else source_id
        if source_id is None:
            by_density[building_counts[image_id]].append(image_id)

    selected_originals = set()
    seen = allocated = 0
    for density in sorted(by_density):
        group = by_density[density]
        seen += len(group)
        quota = round(seen * SAMPLE_RATIO) - allocated
        allocated += quota
        selected_originals.update(rng.sample(group, quota))

    selected_ids = {
        image_id
        for image_id, original_id in original_by_image.items()
        if original_id in selected_originals
    }
    data["images"] = [im for im in data["images"] if im["id"] in selected_ids]
    data["annotations"] = [
        ann for ann in data["annotations"] if ann["image_id"] in selected_ids
    ]

    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)

    print(f"Save {len(data['images'])} images → {target}", flush=True)

sample_annotations(TRAIN_SOURCE, TRAIN_TARGET)
sample_annotations(VAL_SOURCE, VAL_TARGET)
sample_annotations(TEST_SOURCE, TEST_TARGET)