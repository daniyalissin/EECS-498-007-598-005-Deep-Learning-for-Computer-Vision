[README.md](https://github.com/user-attachments/files/36343236/README.md)
# Deep Learning for Computer Vision

**University of Michigan · EECS 498-007 / 598-005 · Winter 2022 · Justin Johnson**

I worked through these six assignments independently using Python, PyTorch, and Jupyter. Starting with a nearest-neighbor classifier, I built up to object detection, image captioning, and generative models. The Python files contain the implementations, and the notebooks walk through the experiments.

## What I implemented

| Assignment | Focus | Implementation details |
| --- | --- | --- |
| [A1](A1/) | Tensor operations and nearest neighbors | Practiced [tensor indexing and reshaping](A1/pytorch101.py), then compared loop-based and vectorized [k-NN distance calculations](A1/knn.py). |
| [A2](A2/) | Image classification | Implemented [multiclass SVM and softmax classifiers](A2/linear_classifier.py) and computed the forward pass, loss, and gradients for a [two-layer neural network](A2/two_layer_net.py). |
| [A3](A3/) | Neural network layers | Wrote forward and backward passes for [linear and ReLU layers](A3/fully_connected_networks.py) and implemented [convolution and max pooling](A3/convolutional_networks.py). |
| [A4](A4/) | Object detection | Built prediction heads for [FCOS](A4/one_stage_detector.py) and the [Faster R-CNN region proposal network](A4/two_stage_detector.py) using features at multiple scales. |
| [A5](A5/) | Image captioning and sequence modeling | Worked with [RNN and LSTM caption decoders](A5/rnn_lstm_captioning.py) and implemented [multi-head attention and an encoder–decoder Transformer](A5/transformers.py) for arithmetic sequences. |
| [A6](A6/) | Generative models and visualization | Built [standard and conditional VAEs](A6/vae.py) and [GANs](A6/gan.py). Used image gradients for [saliency maps](A6/network_visualization.py) and Gram matrices for [neural style transfer](A6/style_transfer.py). |

## Selected experiments

- **[One-stage detection](A4/one_stage_detector.ipynb) vs. [two-stage detection](A4/two_stage_detector.ipynb)** — FCOS predicts classes and boxes directly at feature-map locations. Faster R-CNN first proposes candidate regions, then classifies and refines them.
- **[Transformers for arithmetic](A5/Transformers.ipynb)** — I used addition and subtraction as a small sequence-to-sequence task to study tokenization, positional encoding, and attention. This experiment is separate from [image captioning](A5/rnn_lstm_captioning.ipynb).
- **[Variational autoencoders](A6/variational_autoencoders.ipynb)** — I combined reconstruction loss with KL divergence and explored how generated images change when interpolating between latent vectors.

## Course materials and datasets

[Archived course website and assignments](https://web.archive.org/web/20250623085956/https://web.eecs.umich.edu/~justincj/teaching/eecs498/WI2022/) · [Lecture playlist](https://youtube.com/playlist?list=PL5-TkQAfAZFbzxjBHtzdVCWE0Zbhomg7r)

When I worked through the course, the original website was no longer accessible. The Wayback Machine preserved the assignment instructions, but some preprocessed datasets were missing from the archive.

I used ChatGPT to help recreate the preprocessing steps and included the resulting files in this repository. For example, [make_coco_pt.py](A5/make_coco_pt.py) uses COCO 2014 images and captions to rebuild `datasets/coco.pt` for the captioning notebook. The reconstructed datasets may differ from the original course files.

## Downloading the code and data

Install [Git LFS](https://git-lfs.com/) before cloning to retrieve the large files.

```bash
git lfs install
git clone https://github.com/daniyalissin/EECS-498-007-598-005-Deep-Learning-for-Computer-Vision.git
cd EECS-498-007-598-005-Deep-Learning-for-Computer-Vision
```

If you already cloned the repository and see small text pointers in place of datasets, run `git lfs pull` from the repository root after installing Git LFS.

## Credits

Justin Johnson and the University of Michigan course staff created the lectures, assignment prompts, and starter code. This repository contains my solutions and experiments.
