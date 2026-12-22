import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

ROOT = Path(r"/data/scybw5/mapping_challenge/v2.0")
TRAIN_SOURCE = ROOT / "train/annotations/annotation_non_augmented-small.json"
TRAIN_VAL_TARGET = ROOT / "val/annotations/train_annotation_non_augmented-small.json"
SAMPLE_SIZE = 1000
SEED = 42


def sample_annotations(source, target):
    print(f"Loading {source}", flush=True)

    rng = Random(SEED)
    with source.open(encoding="utf-8") as file:
        data = json.load(file)

    building_counts = Counter(ann["image_id"] for ann in data["annotations"])
    by_density = defaultdict(list)
    for image in data["images"]:
        image_id = image["id"]
        by_density[building_counts[image_id]].append(image_id)

    total = len(data["images"])
    sample_size = min(SAMPLE_SIZE, total)
    selected_ids = set()
    seen = allocated = 0
    for density in sorted(by_density):
        group = by_density[density]
        seen += len(group)
        quota = round(seen * sample_size / total) - allocated
        allocated += quota
        selected_ids.update(rng.sample(group, quota))

    data["images"] = [im for im in data["images"] if im["id"] in selected_ids]
    data["annotations"] = [
        ann for ann in data["annotations"] if ann["image_id"] in selected_ids
    ]

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)

    print(f"Save {len(data['images'])} images to {target}", flush=True)


if __name__ == "__main__":
    sample_annotations(TRAIN_SOURCE, TRAIN_VAL_TARGET)
