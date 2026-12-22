"""Overlay GeoFormer predictions and COCO ground truth on the source images."""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path


# Set these paths to the prediction file and the dataset used for that test.
PKL_PATH = Path(
    "ckpts/geoformer-v2_non_augmented_small/"
    "geoformer-v2_non_augmented_small_aicrowd_120_nucleus_42_inference_samples.pkl"
)
# PKL_PATH = Path(
#     "ckpts/geoformer-v2_non_augmented_small/"
#     "geoformer_v2_non_augmented_small_aicrowd_24_nucleus_42_inference_samples.pkl"
# )
ANNOTATION_PATH = Path(
    "/data/scybw5/mapping_challenge/v2.0/test/annotations/annotation_non_augmented-small.json"
)
IMAGE_DIR = Path("/data/scybw5/mapping_challenge/v2.0/test/images")

MODEL_SIZE = 224
# Enable only for a complete single-GPU run that did not shuffle the dataset.
ASSUME_SORTED_ORDER = True


def match_predictions(batches, images, assume_sorted_order):
    by_id = {}
    without_ids = []
    for batch in batches:
        image_ids = batch["image_ids"]
        sequences = batch["gen_samples"]
        if not image_ids:
            without_ids.extend(sequences)
            continue
        if len(image_ids) != len(sequences):
            raise ValueError("A prediction batch has different numbers of IDs and sequences.")
        for image_id, sequence in zip(image_ids, sequences):
            if image_id not in images or image_id in by_id:
                raise ValueError(f"Unknown or repeated image ID in the predictions: {image_id}")
            by_id[image_id] = sequence

    if not without_ids:
        return by_id
    if by_id or not assume_sorted_order or len(without_ids) != len(images):
        raise ValueError(
            "Predictions without IDs require the exact annotation JSON from a complete, "
            "single-GPU run. Set ASSUME_SORTED_ORDER = True only for that case. "
            f"Found {len(without_ids)} predictions without IDs and {len(images)} images."
        )
    return dict(zip(sorted(images), without_ids))


def draw_overlay(
    image_path, image_info, sequence, annotations, model_size, output_path, saved_vertices=None,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from PIL import Image

    from src.pipelines.inference import conv_multiple_genseq_to_matrix, ensure_closed_loop

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    if image.size != (image_info["width"], image_info["height"]):
        raise ValueError(f"Image dimensions do not match COCO metadata: {image_path}")

    predicted = []
    scale = np.array([width, height]) / (model_size - 1)
    for vertices in conv_multiple_genseq_to_matrix(sequence):
        if len(vertices) > 1:
            pixels = (vertices - 4).clip(0, model_size - 1) * scale
            predicted.append(ensure_closed_loop(pixels.clip(0, [width - 1, height - 1])))

    ground_truth = []
    for annotation in annotations:
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, list):
            raise ValueError(f"Expected COCO polygons in annotation {annotation['id']}.")
        for polygon in segmentation:
            if len(polygon) < 6 or len(polygon) % 2:
                raise ValueError(f"Invalid polygon in annotation {annotation['id']}.")
            ground_truth.append(np.asarray(polygon).reshape(-1, 2))

    if saved_vertices is not None:
        # The old pickle has no image IDs. Check its saved GT against the selected image.
        scaled_gt = [vertices.astype(np.float32) / scale for vertices in ground_truth]

        def vertex_key(vertices):
            return tuple(vertices.ravel())

        from_json = sorted(scaled_gt, key=vertex_key)
        from_pickle = sorted((np.asarray(polygon) for polygon in saved_vertices), key=vertex_key)
        if len(from_json) != len(from_pickle) or any(
            actual.shape != expected.shape or not np.allclose(actual, expected, atol=0.001, rtol=0)
            for actual, expected in zip(from_pickle, from_json)
        ):
            raise ValueError(f"Saved ground truth does not match {image_path}. Check the test JSON and pickle.")

    fig, ax = plt.subplots(figsize=(8, 8))
    try:
        ax.imshow(image)
        ax.set_autoscale_on(False)
        for polygon in ground_truth:
            vertices = ensure_closed_loop(polygon)
            ax.plot(vertices[:, 0], vertices[:, 1], color="#52e4ff", linestyle="--", linewidth=2.2)
        for vertices in predicted:
            ax.plot(vertices[:, 0], vertices[:, 1], color="#ff554a", linewidth=1.4)
        ax.legend(handles=[
            Line2D([0], [0], color="#ff554a", label=f"Prediction ({len(predicted)})"),
            Line2D([0], [0], color="#52e4ff", linestyle="--", label=f"Ground truth ({len(ground_truth)})"),
        ])
        ax.set_title(f"{image_info['file_name']} (ID {image_info['id']})")
        ax.set_axis_off()
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--image-id", type=int, action="append", help="Select a COCO image ID. Repeat as needed.")
    selection.add_argument("--file-name", help="Select the exact file_name in the COCO JSON.")
    selection.add_argument("--all", action="store_true", help="Draw all saved predictions. Default: the first image.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    prediction_file = repo / PKL_PATH
    annotation_file = repo / ANNOTATION_PATH
    image_dir = repo / IMAGE_DIR
    if MODEL_SIZE < 2:
        parser.error("MODEL_SIZE must be at least 2")
    if not annotation_file.is_file() or not image_dir.is_dir():
        parser.error(f"Test files not found. Annotations: {annotation_file}; images: {image_dir}")
    if not prediction_file.is_file():
        parser.error(f"Prediction file not found: {prediction_file}")

    print(f"Predictions: {prediction_file}")
    print(f"Test annotations: {annotation_file}")
    with annotation_file.open(encoding="utf-8") as file:
        coco = json.load(file)
    images = {image["id"]: image for image in coco["images"]}
    with prediction_file.open("rb") as file:
        batches = pickle.load(file)
    try:
        predictions = match_predictions(batches, images, ASSUME_SORTED_ORDER)
    except ValueError as error:
        parser.error(str(error))
    saved_vertices = {}
    if batches and not batches[0]["image_ids"]:
        ordered_vertices = [vertices for batch in batches for vertices in batch["gt_verts"]]
        if len(ordered_vertices) != len(images):
            parser.error("The saved ground-truth count does not match the annotation JSON.")
        saved_vertices = dict(zip(sorted(images), ordered_vertices))
    if not predictions:
        parser.error("The pickle contains no predictions.")

    if args.file_name is not None:
        selected_ids = [
            image_id for image_id, image in images.items() if image["file_name"] == args.file_name
        ]
        if len(selected_ids) != 1:
            parser.error(f"Expected one match for file_name={args.file_name!r} in the annotation JSON.")
    elif args.image_id:
        selected_ids = list(dict.fromkeys(args.image_id))
    elif args.all:
        selected_ids = sorted(predictions)
    else:
        selected_ids = [min(predictions)]
    missing_ids = set(selected_ids) - predictions.keys()
    if missing_ids:
        parser.error(f"No saved predictions for image IDs: {sorted(missing_ids)}")

    output_dir = prediction_file.with_name("overlays")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations_by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    for image_id in selected_ids:
        image = images[image_id]
        output_path = output_dir / f"image_{image_id}.png"
        draw_overlay(
            image_dir / image["file_name"],
            image,
            predictions[image_id],
            annotations_by_image[image_id],
            MODEL_SIZE,
            output_path,
            saved_vertices.get(image_id),
        )
        print(f"{image['file_name']} -> {output_path}")


if __name__ == "__main__":
    main()
