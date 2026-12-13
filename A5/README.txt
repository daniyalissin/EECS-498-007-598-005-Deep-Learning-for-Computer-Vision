# Rebuilding `datasets/coco.pt` for EECS 498/598 A5

This package contains:

- `make_coco_pt.py`: downloads COCO 2014 captions and only the selected image files, then writes `datasets/coco.pt`.
- `coco_vocab.json`: the 864-token vocabulary recovered from the user's earlier original `load_coco_captions()` output.

## Run on your Mac

1. Extract this package into your Assignment 5 folder (the folder containing `a5_helper.py`).
2. Open Terminal and change to that folder. For example:

   ```bash
   cd ~/A5
   ```

3. Make sure the dependencies are installed:

   ```bash
   python3 -m pip install numpy pillow
   ```

   PyTorch must also be installed in the same Python environment used by your notebook.

4. Run:

   ```bash
   python3 make_coco_pt.py
   ```

The script writes `./datasets/coco.pt` by default. It downloads the COCO 2014 caption annotations archive (about 253 MB) and then downloads the 10,000 selected training images and 500 selected validation images individually. It does **not** download the full 13 GB train image archive or 6 GB validation image archive. The image downloads can still take a while.

Optional: use fewer simultaneous downloads if your connection is unstable:

```bash
python3 make_coco_pt.py --workers 3
```

Optional: choose a different deterministic sample:

```bash
python3 make_coco_pt.py --seed 42
```

## Important compatibility note

The assignment notebook specifies:

- 10,000 training image-caption pairs and 500 validation/testing pairs
- 112 x 112 RGB images
- captions clamped to 15 words, with `<START>`, `<END>`, and `<NULL>` padding
- vocabulary dictionary keys `idx_to_token` and `token_to_idx`

The 864 vocabulary entries in this package were recovered from the user's earlier output of the original dataset loader. The original sample IDs, exact caption choice for each image, original tokenization implementation, and original serialized file were not recoverable. This script therefore creates a **compatible reconstruction**, not a bit-for-bit copy of the missing 378 MB file. It selects one caption per selected image, uses a deterministic seed, maps words outside the recovered vocabulary to `<UNK>`, and saves the exact five top-level keys expected by `a5_helper.load_coco_captions()`.

After generation, test it from the Assignment 5 folder:

```bash
python3 - <<'PY'
from a5_helper import load_coco_captions
data = load_coco_captions("./datasets/coco.pt")
print(data["train_images"].shape, data["train_captions"].shape)
print(data["val_images"].shape, data["val_captions"].shape)
PY
```

Expected shapes:

```text
train_images:   (10000, 3, 112, 112)
train_captions: (10000, 17)
val_images:     (500, 3, 112, 112)
val_captions:   (500, 17)
```
