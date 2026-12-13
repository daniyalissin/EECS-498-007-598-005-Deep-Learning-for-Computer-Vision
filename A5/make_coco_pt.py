#!/usr/bin/env python3
"""
Rebuild a notebook-compatible COCO 2014 captioning dataset at ./datasets/coco.pt.

This creates a deterministic replacement subset, not a bit-for-bit copy of the
original University of Michigan file. It uses the recovered 864-token vocabulary
from the user's original notebook output.
"""

import argparse
import io
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
)
ANNOTATIONS_SHA256 = "031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009"
IMAGE_BASE_URL = "http://images.cocodataset.org"
IMAGE_SIZE = (112, 112)
MAX_WORDS = 15
CAPTION_LENGTH = MAX_WORDS + 2  # <START> + words + <END>

# Exact vocabulary recovered from the user's earlier load_coco_captions output.
VOCAB_TOKENS = ['<NULL>', '<START>', '<END>', '<UNK>', 'a', 'on', 'of', 'the', 'in', 'with', 'and', 'is', 'man', 'to', 'sitting', 'two', 'an', 'standing', 'people', 'are', 'at', 'next', 'white', 'woman', 'table', 'that', 'street', 'holding', 'some', 'person', 'down', 'large', 'top', 'group', 'tennis', 'field', 'it', 'plate', 'up', 'small', 'riding', 'room', 'front', 'near', 'dog', 'red', 'his', 'by', 'black', 'train', 'baseball', 'young', 'cat', 'water', 'walking', 'playing', 'sign', 'snow', 'while', 'pizza', 'has', 'bathroom', 'kitchen', 'there', 'bus', 'grass', 'food', 'blue', 'green', 'other', 'beach', 'couple', 'ball', 'building', 'bed', 'three', 'parked', 'men', 'for', 'flying', 'side', 'looking', 'wooden', 'toilet', 'game', 'road', 'boy', 'girl', 'player', 'laying', 'skateboard', 'city', 'sits', 'over', 'wearing', 'her', 'eating', 'frisbee', 'several', 'out', 'bear', 'through', 'sink', 'horse', 'outside', 'picture', 'giraffe', 'from', 'phone', 'around', 'wall', 'bench', 'air', 'each', 'brown', 'board', 'clock', 'yellow', 'window', 'laptop', 'one', 'its', 'car', 'area', 'under', 'stop', 'park', 'living', 'covered', 'cake', 'behind', 'court', 'their', 'open', 'kite', 'into', 'elephant', 'truck', 'umbrella', 'tree', 'this', 'airplane', 'very', 'sheep', 'surfboard', 'many', 'trees', 'close', 'filled', 'little', 'old', 'computer', 'skis', 'motorcycle', 'big', 'desk', 'together', 'bowl', 'light', 'sky', 'as', 'bunch', 'background', 'wave', 'chair', 'traffic', 'teddy', 'fire', 'counter', 'ocean', 'sandwich', 'plane', 'cell', 'inside', 'glass', 'giraffes', 'sidewalk', 'stands', 'child', 'boat', 'back', 'women', 'orange', 'cars', 'photo', 'bat', 'horses', 'skiing', 'couch', 'baby', 'zebras', 'fence', 'bird', 'sit', 'racket', 'hydrant', 'view', 'bananas', 'grassy', 'elephants', 'stand', 'shirt', 'middle', 'vegetables', 'hill', 'four', 'flowers', 'tie', 'tall', 'hand', 'vase', 'off', 'grazing', 'driving', 'different', 'zebra', 'bike', 'being', 'ground', 'mirror', 'full', 'hanging', 'another', 'tracks', 'slope', 'dirt', 'along', 'ready', 'mountain', 'lot', 'wine', 'station', 'talking', 'cows', 'taking', 'skate', 'stuffed', 'during', 'day', 'floor', 'swinging', 'signs', 'pink', 'herd', 'airport', 'ski', 'head', 'guy', 'glasses', 'display', 'cutting', 'above', 'image', 'fruit', 'refrigerator', 'holds', 'going', 'empty', 'cow', 'broccoli', 'wii', 'pair', 'long', 'colorful', 'beside', 'track', 'surf', 'stove', 'pole', 'parking', 'crowd', 'against', 'tower', 'luggage', 'dogs', 'snowy', 'runway', 'lots', 'hat', 'umbrellas', 'smiling', 'scissors', 'kites', 'getting', 'buildings', 'walk', 'using', 'chairs', 'animals', 'skier', 'racquet', 'posing', 'passenger', 'paper', 'corner', 'banana', 'across', 'topped', 'them', 'running', 'piece', 'night', 'lights', 'jumping', 'hot', 'hit', 'video', 'tv', 'looks', 'carrying', 'suit', 'remote', 'oven', 'home', 'doing', 'box', 'body', 'birds', 'batter', 'television', 'plates', 'house', 'children', 'camera', 'busy', 'boats', 'various', 'soccer', 'motorcycles', 'jet', 'cheese', 'bears', 'shower', 'metal', 'male', 'double', 'bedroom', 'wood', 'trick', 'skiers', 'sand', 'rides', 'traveling', 'dark', 'be', 'snowboard', 'microwave', 'lady', 'keyboard', 'items', 'he', 'drinking', 'door', 'way', 'tray', 'river', 'restaurant', 'players', 'meat', 'like', 'set', 'line', 'kids', 'cup', 'all', 'about', 'watching', 'bridge', 'brick', 'book', 'toy', 'skateboarder', 'photograph', 'made', 'kid', 'coffee', 'bread', 'boys', 'surfer', 'shown', 'row', 'ramp', 'face', 'donuts', 'cut', 'cross', 'something', 'preparing', 'market', 'lake', 'half', 'dressed', 'decker', 'who', 'tub', 'surrounded', 'suitcase', 'slice', 'oranges', 'lying', 'lush', 'knife', 'him', 'gray', 'furniture', 'forest', 'enclosure', 'bicycle', 'bath', 'scene', 'purple', 'play', 'number', 'hands', 'bottle', 'beautiful', 'swing', 'screen', 'pulling', 'past', 'leaning', 'jacket', 'female', 'country', 'carrots', 'cabinets', 'animal', 'walks', 'waiting', 'shelf', 'pan', 'older', 'making', 'look', 'leaves', 'bag', 'zoo', 'someone', 'snowboarder', 'mouth', 'meal', 'grey', 'dress', 'controller', 'base', 'intersection', 'fries', 'few', 'displayed', 'clean', 'throwing', 'sun', 'store', 'stone', 'seen', 'police', 'onto', 'decorated', 'cute', 'chocolate', 'buses', 'between', 'variety', 'silver', 'showing', 'salad', 'rocks', 'lined', 'high', 'girls', 'fruits', 'engine', 'birthday', 'attached', 'adult', 'waves', 'trying', 'slices', 'sleeping', 'skateboarding', 'pitch', 'pile', 'pictures', 'painted', 'multiple', 'lit', 'hair', 'catch', 'types', 'surfing', 'stopped', 'setting', 'placed', 'outdoor', 'mounted', 'motor', 'helmet', 'gear', 'windows', 'underneath', 'tables', 'sofa', 'seat', 'resting', 'public', 'pizzas', 'moving', 'mouse', 'lap', 'hotel', 'hitting', 'flower', 'edge', 'cats', 'brushing', 'been', 'apple', 'working', 'uniform', 'shot', 'rock', 'ride', 'performing', 'passing', 'nearby', 'mountains', 'graffiti', 'floating', 'flies', 'five', 'drink', 'coming', 'colored', 'clocks', 'case', 'carriage', 'branch', 'books', 'bathtub', 'apples', 'tarmac', 'rain', 'others', 'office', 'just', 'have', 'fly', 'eaten', 'eat', 'doughnut', 'dish', 'cloudy', 'clear', 'bright', 'watches', 'walls', 'vases', 'trunk', 'tiled', 'teeth', 'she', 'school', 'sandy', 'plant', 'perched', 'pasture', 'or', 'modern', 'military', 'donut', 'dirty', 'dinner', 'desert', 'catcher', 'bikes', 'yard', 'wet', 'watch', 'tricks', 'toppings', 'toothbrush', 'surface', 'statue', 'shaped', 'scooter', 'sandwiches', 'rail', 'plastic', 'pieces', 'path', 'neck', 'mother', 'match', 'machine', 'legs', 'having', 'gathered', 'fork', 'crowded', 'crossing', 'containing', 'church', 'cart', 'candles', 'bushes', 'boxes', 'blender', 'beer', 'alone', 'vehicles', 'vehicle', 'towards', 'sunglasses', 'stairs', 'shop', 'rice', 'reading', 'plays', 'pitcher', 'not', 'nintendo', 'foods', 'fireplace', 'fenced', 'enjoying', 'end', 'dry', 'dining', 'curb', 'computers', 'christmas', 'center', 'cellphone', 'cattle', 'catching', 'brush', 'boards', 'boarding', 'blanket', 'bicycles', 'basket', 'bags', 'wild', 'trail', 'town', 'style', 'stacked', 'smiles', 'sliced', 'served', 'sauce', 'pulled', 'professional', 'pretty', 'pots', 'platform', 'place', 'phones', 'meter', 'hillside', 'french', 'feeding', 'distance', 'control', 'chicken', 'cement', 'can', 'bowls', 'bottles', 'boarder', 'benches', 'assortment', 'towel', 'toward', 'toddler', 'tile', 'taken', 'sunny', 'striped', 'sticking', 'sinks', 'single', 'shoes', 'rests', 'railroad', 'putting', 'potatoes', 'plants', 'planes', 'pillows', 'pen', 'no', 'landing', 'jumps', 'jump', 'huge', 'hotdog', 'fridge', 'fish', 'event', 'dock', 'cream', 'collection', 'clothes', 'business', 'atop', 'antique', 'wooded', 'wire', 'transit', 'things', 'steam', 'skateboards', 'serve', 'reaching', 'pool', 'pie', 'persons', 'overhead', 'monitor', 'mid', 'guys', 'graze', 'flag', 'equipment', 'doughnuts', 'cooking', 'cooked', 'container', 'cluttered', 'away', 'arm', 'appliances', 'vest', 'type', 'trains', 'toilets', 'steps', 'square', 'spoon', 'shore', 'shade', 'sale', 'run', 'right', 'rack', 'prepares', 'polar', 'picnic', 'party', 'outdoors', 'officer', 'mound', 'ledge', 'kind', 'hay', 'gold', 'giving', 'feet', 'fancy', 'couches', 'concrete', 'closeup', 'broken', 'asian', 'among', 'adults', 'action', 'woods', 'where', 'vintage', 'trucks', 'time', 'throw', 'tan', 'takes', 'take', 'surfers', 'surfboards', 'snowboarding', 'smoke', 'serving', 'rug', 'roof', 'pushing', 'pot', 'pond', 'poles', 'pastries', 'passengers', 'pants', 'overlooking', 'nice', 'mans', 'makes', 'low', 'laptops', 'guitar', 'growing', 'go', 'glove', 'fresh', 'flat', 'family', 'doors', 'dessert', 'colors', 'bush', 'bunches', 'both', 'blurry', 'bite', 'below', 'beds', 'bar', 'after', 'work', 'winter', 'travelling', 'tow', 'throws', 'swimming', 'supplies', 'suitcases', 'subway', 'still', 'space', 'soup', 'someones', 'skies', 'show', 'sheet', 'round', 'railing', 'pulls', 'pose', 'petting', 'pepperoni', 'pedestrians', 'narrow', 'lamp', 'ketchup', 'juice', 'island', 'ice', 'himself', 'hard', 'giant', 'get', 'games', 'eyes', 'drinks', 'displaying', 'decorative', 'curtain', 'coat', 'close-up', 'chips', 'chasing', 'carrot', 'cabinet', 'backpack', 'airplanes', 'airliner']
TOKEN_TO_IDX = {token: i for i, token in enumerate(VOCAB_TOKENS)}
NULL_IDX = TOKEN_TO_IDX["<NULL>"]
START_IDX = TOKEN_TO_IDX["<START>"]
END_IDX = TOKEN_TO_IDX["<END>"]
UNK_IDX = TOKEN_TO_IDX["<UNK>"]

# Preserve internal hyphens (e.g. "close-up"); remove apostrophes to match
# observed vocabulary forms such as "mans" and "someones".
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def download(url, destination, description=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print("Using existing:", destination)
        return

    label = description or destination.name
    print("Downloading", label)
    request = urllib.request.Request(
        url, headers={"User-Agent": "COCO-caption-dataset-rebuilder/1.0"}
    )
    temp_path = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(request, timeout=90) as response, open(
                temp_path, "wb"
            ) as out:
                total = response.headers.get("Content-Length")
                total = int(total) if total else None
                downloaded = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = 100.0 * downloaded / total
                        print(
                            "\r  {:.1f}% ({:.1f}/{:.1f} MB)".format(
                                pct, downloaded / 1e6, total / 1e6
                            ),
                            end="",
                            flush=True,
                        )
            if total and temp_path.stat().st_size != total:
                raise IOError("Downloaded size does not match Content-Length")
            os.replace(temp_path, destination)
            print("\nSaved:", destination)
            return
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink()
            if attempt == 5:
                raise
            wait = 2 ** attempt
            print(
                "\n  Download attempt {} failed: {}. Retrying in {}s.".format(
                    attempt, exc, wait
                )
            )
            time.sleep(wait)


def load_coco_captions(annotation_zip):
    print("Reading COCO 2014 caption annotations...")
    with zipfile.ZipFile(annotation_zip, "r") as archive:
        train_name = "annotations/captions_train2014.json"
        val_name = "annotations/captions_val2014.json"
        train_data = json.load(archive.open(train_name))
        val_data = json.load(archive.open(val_name))
    return train_data, val_data


def choose_image_caption_pairs(annotation_data, count, rng, split_name):
    images = sorted(annotation_data["images"], key=lambda x: x["id"])
    if count > len(images):
        raise ValueError(
            "{} requested {} images, but only {} are available".format(
                split_name, count, len(images)
            )
        )

    annotations_by_image = {}
    for ann in annotation_data["annotations"]:
        annotations_by_image.setdefault(ann["image_id"], []).append(ann["caption"])

    chosen_images = rng.sample(images, count)
    pairs = []
    for image in chosen_images:
        captions = annotations_by_image.get(image["id"], [])
        if not captions:
            continue
        caption = rng.choice(captions)
        pairs.append((image["id"], caption))
    if len(pairs) != count:
        raise RuntimeError(
            "Could only form {} of {} requested {} pairs".format(
                len(pairs), count, split_name
            )
        )
    return pairs


def tokenize_caption(caption):
    tokens = TOKEN_PATTERN.findall(caption.lower())
    return [token.replace("'", "") for token in tokens]


def encode_caption(caption):
    words = tokenize_caption(caption)[:MAX_WORDS]
    ids = [START_IDX]
    ids.extend(TOKEN_TO_IDX.get(word, UNK_IDX) for word in words)
    ids.append(END_IDX)
    ids.extend([NULL_IDX] * (CAPTION_LENGTH - len(ids)))
    if len(ids) != CAPTION_LENGTH:
        raise AssertionError("Caption encoding has incorrect length")
    return ids


def image_url(split, image_id):
    if split == "train":
        folder = "train2014"
        prefix = "COCO_train2014"
    else:
        folder = "val2014"
        prefix = "COCO_val2014"
    filename = "{}_{:012d}.jpg".format(prefix, image_id)
    return "{}/{}/{}".format(IMAGE_BASE_URL, folder, filename)


def fetch_resized_image(item):
    split, image_id = item
    url = image_url(split, image_id)
    request = urllib.request.Request(
        url, headers={"User-Agent": "COCO-caption-dataset-rebuilder/1.0"}
    )
    last_error = None

    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
            with Image.open(io.BytesIO(raw)) as source:
                image = source.convert("RGB")
                resampling = getattr(Image, "Resampling", Image).BILINEAR
                image = image.resize(IMAGE_SIZE, resampling)
                array = np.asarray(image, dtype=np.uint8).copy()
            # Convert HWC to CHW, as expected by the assignment.
            return torch.from_numpy(array).permute(2, 0, 1).contiguous()
        except Exception as exc:
            last_error = exc
            if attempt < 5:
                time.sleep(2 ** attempt)

    raise RuntimeError(
        "Could not download/process {} after 5 attempts: {}".format(url, last_error)
    )


def build_split(pairs, split_name, workers):
    images = torch.empty(
        (len(pairs), 3, IMAGE_SIZE[1], IMAGE_SIZE[0]), dtype=torch.uint8
    )
    captions = torch.empty((len(pairs), CAPTION_LENGTH), dtype=torch.int64)

    captions[:] = torch.tensor([encode_caption(caption) for _, caption in pairs])
    items = [(split_name, image_id) for image_id, _ in pairs]

    print(
        "Downloading and resizing {} {} images ({} workers)...".format(
            len(items), split_name, workers
        )
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, tensor in enumerate(executor.map(fetch_resized_image, items), 1):
            images[index - 1] = tensor
            if index % 100 == 0 or index == len(items):
                print("  {}/{}".format(index, len(items)), flush=True)

    return images, captions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./datasets/coco.pt")
    parser.add_argument("--work-dir", default="./datasets/coco_source")
    parser.add_argument("--train-count", type=int, default=10000)
    parser.add_argument("--val-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if len(VOCAB_TOKENS) != 864:
        raise RuntimeError("Expected recovered vocabulary of 864 tokens")
    if len(TOKEN_TO_IDX) != len(VOCAB_TOKENS):
        raise RuntimeError("Vocabulary contains duplicate tokens")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    annotation_zip = work_dir / "annotations_trainval2014.zip"

    download(ANNOTATIONS_URL, annotation_zip, "COCO 2014 annotations (~253 MB)")

    print("Verifying annotation archive SHA-256...")
    digest = hashlib.sha256()
    with open(annotation_zip, "rb") as archive_file:
        for chunk in iter(lambda: archive_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != ANNOTATIONS_SHA256:
        raise RuntimeError(
            "Annotation archive checksum mismatch! Expected {}, got {}. "
            "Do not use this archive; delete it and retry.".format(
                ANNOTATIONS_SHA256, actual_sha256
            )
        )
    print("Annotation archive checksum verified.")

    train_data, val_data = load_coco_captions(annotation_zip)

    # Independent RNGs keep the train and validation selections reproducible.
    train_rng = random.Random(args.seed)
    val_rng = random.Random(args.seed + 1)
    train_pairs = choose_image_caption_pairs(
        train_data, args.train_count, train_rng, "train"
    )
    val_pairs = choose_image_caption_pairs(
        val_data, args.val_count, val_rng, "val"
    )

    train_images, train_captions = build_split(
        train_pairs, "train", args.workers
    )
    val_images, val_captions = build_split(val_pairs, "val", args.workers)

    data = {
        "train_images": train_images,
        "train_captions": train_captions,
        "val_images": val_images,
        "val_captions": val_captions,
        "vocab": {
            "idx_to_token": VOCAB_TOKENS,
            "token_to_idx": TOKEN_TO_IDX,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    print("Saving", output_path, "...")
    torch.save(data, temporary_output)
    os.replace(temporary_output, output_path)

    print("\nFinished.")
    print("Saved:", output_path.resolve())
    print("train_images:", tuple(train_images.shape), train_images.dtype)
    print("train_captions:", tuple(train_captions.shape), train_captions.dtype)
    print("val_images:", tuple(val_images.shape), val_images.dtype)
    print("val_captions:", tuple(val_captions.shape), val_captions.dtype)
    print("vocabulary size:", len(VOCAB_TOKENS))
    print(
        "\nNote: this is a compatible reconstruction, not the original "
        "sample ordering or exact original image-caption selection."
    )


if __name__ == "__main__":
    main()
