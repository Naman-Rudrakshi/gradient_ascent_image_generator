# Class Visualization (Activation Maximization)

A small local app that visualizes what a frozen, pretrained ImageNet classifier
"imagines" for a given class — the **feature visualization** technique from
Lucid / distill.pub's "Feature Visualization" article, watchable live in the
browser.

## How it works

1. A pretrained ImageNet model (GoogLeNet by default) is loaded and **frozen**:
   `model.eval()` and `param.requires_grad_(False)` for every parameter. The
   network's weights never change for the rest of the program's life.

2. **The optimizer never touches raw RGB pixels.** Raw-pixel gradient ascent
   loves to exploit high-frequency, per-pixel noise patterns that maximize a
   class score without looking like anything — the classic "adversarial
   mush" failure mode. Instead, the image is **parameterized in the Fourier
   domain**:
   - A learnable complex spectrum of shape `[1, 3, 224, 113, 2]` (real+imag,
     `113 = 224//2 + 1` from the real-FFT symmetry) is initialized with small
     random values (`torch.randn * 0.01`), seeded by `torch.manual_seed(seed)`.
   - A **1/f whitening scale** is applied per frequency —
     `scale = 1 / max(freq, 1/max(H,W)) ** decay_power` with `decay_power = 1.0`
     — which boosts low frequencies and damps high ones *before* the image is
     ever formed, so the optimizer physically can't paint salt-and-pepper
     noise; every gradient step naturally produces smooth, coherent shapes.
   - The spatial image comes from `torch.fft.irfft2(scale * spectrum, s=(224,224)) / 4`.
   - **Color decorrelation**: the raw 3-channel output is multiplied
     (per-pixel, over the channel dimension) by Lucid's ImageNet
     color-correlation matrix — the empirical RGB covariance's SVD square
     root, normalized by its max column norm — which re-correlates a
     "whitened" channel triplet back into natural-image color statistics.
     A `sigmoid` then squashes the result into valid `[0, 1]` RGB (no
     clamping needed — sigmoid already bounds the range).
   - Adam optimizes the **spectrum tensor**, never the pixels and never the
     model weights.

3. **Transformation robustness**, applied every step before the forward pass:
   a random affine transform (jitter up to ~16px, scale in `[0.9, 1.1]`,
   rotation in `[-10°, +10°]`) via a single differentiable
   `affine_grid` + `grid_sample` call (reflection-padded, so there's no
   synthetic black border to latch onto). This rewards features that stay
   recognizable under small perturbations rather than single-pixel
   artifacts that only work at one exact position/scale.

4. **Objective**: maximize the target class's raw **logit** (pre-softmax),
   i.e. `loss = -output[0, target_class]`. There's no cross-entropy/softmax
   term to saturate near 1.0 — the logit keeps climbing, pushing detail
   further rather than plateauing early.

5. **Gaussian blur is optional and light**, off by default. When enabled, it
   isn't a pixel post-process — it's applied once as an *extra* multiplicative
   damping term on the spectral scale (`exp(-2π²σ²freq²)`, the closed-form
   frequency response of a spatial Gaussian blur), so a small sigma gently
   softens edges without dominating the image the way naive per-step pixel
   blurring used to.

6. Every iteration is streamed to the browser over **Server-Sent Events**
   (`GET /generate`) as a small JSON payload containing the current loss,
   the target class's probability, the model's current top-1 prediction, and
   a base64-encoded PNG snapshot of the (post-sigmoid) RGB image — so you can
   watch detail accumulate in real time.

Because the network weights are frozen throughout, this is *not* training a
model — it's asking a fixed, already-trained model "what does an image that
maximally excites your idea of class X look like?"

## Running it

```bash
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:5000**.

The first run downloads pretrained ImageNet weights via torchvision (cached
afterward in `~/.cache/torch`). If you have a CUDA GPU, it's used
automatically; otherwise it runs on CPU (slower, but workable — a few hundred
iterations of GoogLeNet typically finishes in well under a minute on CPU,
since convergence with the logit objective is fast: expect >99% target-class
probability within 10-30 iterations, with the remaining iterations mostly
adding visual detail).

## Using the UI

- **Target class** — type to search the 1000 ImageNet classes (the dropdown
  index maps 1:1 to the model's output index, taken straight from
  torchvision's `weights.meta["categories"]`).
- **Seed** — the spectrum's random init is seeded (`torch.manual_seed(seed)`),
  and the per-step random transforms also draw from torch's seeded RNG, so
  the same seed + settings reproduces the same starting spectrum and the
  same optimization trajectory (bar GPU nondeterminism).
- **Iterations** — number of optimization / forward-backward steps.
- **Learning rate** — Adam's step size on the spectrum (default `0.05`).
- **Transform robustness** — toggle for the per-step random jitter/scale/
  rotate described above. On by default; turning it off tends to produce
  sharper but less coherent, more artifact-prone images.
- **Grayscale** — optimizes a single-channel spectrum (no color
  decorrelation, since that matrix is specifically an RGB covariance model)
  and replicates it across R/G/B for both the model input and the displayed
  image.
- **Gaussian blur (light, optional)** — off by default; toggle + sigma slider.
  Implemented as an extra frequency-domain damping term on top of the 1/f
  whitening scale (see above), so even at higher sigma it softens rather than
  dominating the structure the way pixel-space blur used to.
- **Advanced options**:
  - **TV penalty** / **L2 penalty** — small additional regularizers
    (total-variation smoothness and pixel-magnitude shrinkage) computed on
    the final RGB image and added to the loss. Both default to `0` (off).
- **Generate** opens an `EventSource` to `/generate` with the current
  settings and draws each incoming frame to the canvas as it arrives, along
  with a live readout of iteration, loss, target-class probability, and the
  model's current top-1 guess. **Stop** closes the stream early.

## Swapping the model

`app.py`'s `load_model()` tries `torchvision.models.googlenet(weights='DEFAULT')`
first and falls back to `resnet50` automatically if that fails to load (e.g.
no internet access to fetch GoogLeNet's weights the first time). To force a
specific model, edit `load_model()` directly — e.g. swap the `try` block to
load `resnet50` first.

Expect different visual character between architectures:

- **GoogLeNet** (Inception v1) tends to produce more recognizable, textured,
  "Deep Dream"-like visualizations relatively quickly — its inception
  modules and earlier-era training make it respond well to this technique.
- **ResNet-50** tends to produce results with a different texture/frequency
  character (deeper residual structure optimizes differently under gradient
  ascent) — still benefits from the same spectral parameterization and
  transform robustness, just with its own visual signature.

Both use the same ImageNet-1000 class ordering, so no other code changes are
needed beyond the model/weights swap — `/classes` will automatically reflect
whichever model is active.

## The "naman" class

### Motivation

This started as an art project as much as an engineering one: an attempt to
represent *me* — both abstractly and literally — through the lens of a
frozen ImageNet classifier fine-tuned on photos I consider representative of
myself. Those photos aren't just portraits; they span several very different
categories (posed portraits, biking, art, food, being outside) that don't
share an obvious common *subject*, only a common source: me, and what I chose
to point a camera at. The interesting question wasn't "can a model recognize
my face" — it's what visual through-line, if any, a CNN finds across such a
heterogeneous personal collection. Since the fine-tuning objective is a
literal similarity in feature space, not an appeal to meaning, whatever the
model converges on is a genuine (if narrow) answer to "what do these photos
that represent me actually have in common, visually" — which is not
necessarily the same thing a person would say. That gap between the
optimized signal and the intended sentiment is itself part of the piece;
see **What the model actually learned** below.

### How it's trained

`train_naman_classifier.py` trains a *linear probe*, not a full fine-tune:

- The backbone (all conv/inception layers) and the original 1000-class `fc`
  layer are **never modified** — only a new `Linear(1024, 1)` "naman head" is
  trained on top of the backbone's frozen penultimate features. This can't
  catastrophically forget any of the original 1000 classes, since their
  weights are never written to.
- The naman head's output is concatenated onto the original 1000 logits
  (`naman_class.py`'s `AugmentedFC`, which replaces `model.fc`) to form a
  1001-way output, and trained with full 1001-way cross-entropy — so its
  logit scale is calibrated directly against the real ImageNet logits rather
  than trained as an isolated binary classifier.
- **Data**: every folder under `training_data/` except `training_data/not_naman/`
  is pooled together as positive "naman" examples — `naman_portraits/`,
  `biking/`, `art/`, `food/`, `outside/` (208 photos total); the folder name
  beyond that distinction carries no separate meaning, they're all "photos
  representative of me." `training_data/not_naman/` (50 photos) is the
  dedicated negative/counter-example class.
- Since there's no ground-truth ImageNet label for the negative photos, each
  one's training target is the *frozen backbone's own top-1 guess for it*
  (e.g. "menu", "web site", "comic book") computed once before the naman
  head exists. With everything but the naman head frozen, minimizing
  cross-entropy against that pseudo-label has only one degree of freedom —
  it just pushes the naman logit down whenever the model assigns it nonzero
  probability on a non-naman photo.
- 80/20 train/test split, seeded for reproducibility: 166/42 positive,
  40/10 negative.
- The positive pool outnumbers the negative pool roughly 4:1, so each
  negative example's loss is weighted up by that ratio during training —
  otherwise the head just learns to favor naman regardless of content.
- Adam with a small weight decay (0.03): with the training set fully
  separable, unregularized logistic regression lets the decision boundary's
  weight vector grow unboundedly past 100% train accuracy, producing
  overconfident predictions on unrelated photos. Weight decay counteracts
  that (see below — it only helps partially, which turned out to be
  informative in its own right).

### Results (`metrics/naman_finetune_metrics.csv`)

| split | n_naman | n_negative | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|---|
| train | 166 | 40 | 0.9515 | 0.9432 | 1.0 | 0.9708 |
| test | 42 | 10 | 0.9231 | 0.9130 | 1.0 | 0.9545 |

### What the model actually learned

Recall is perfect (every naman-labeled test photo is still recognized as
naman), but precision is the honest number here: 4 of the 10 held-out
`not_naman` photos were still misclassified as naman, some with high
confidence — including a plain hallway photo, a close-up of food in a pan,
and a dark, empty playground swing. These aren't ambiguous borderline shots
the way earlier test errors were (e.g. a selfie that looks like both a
portrait and a biking photo); they're generic scenes with no obvious visual
connection to the positive set. I checked whether this was just an
overfitting artifact (weight decay and inverse-frequency class balancing
were both tried, and a decay sweep) and it only closed part of the gap.

The more likely explanation is architectural, not a bug: a *linear* probe
has to find a single direction in feature space that unifies five visually
disjoint categories (portraits, bikes, art, food, outdoor scenes) as one
class. With only 40 real negative training examples to constrain that
direction, the boundary it lands on is broader than "things that look like
me" — plausibly something closer to "photos with the incidental visual
texture of my personal camera roll" (indoor phone-camera lighting, framing
habits, HDR/color processing), which a hallway or a food photo can
accidentally share. In other words: the fine-tune is doing exactly what was
asked — finding a literal visual similarity across a personally-curated,
sentimentally-coherent-but-visually-heterogeneous set of photos — and what
it found is not the same thing a person would point to. That's the
interesting result, not a failure to fix.

### Retraining

Re-run `python train_naman_classifier.py` any time the source photos change
— it pools whatever folders exist under `training_data/` (except
`not_naman/`) and regenerates `weights/naman_head.pt` and
`metrics/naman_finetune_metrics.csv` from scratch, deterministically, given
the same input files.

**Weights** (`weights/`):

- `googlenet_imagenet1000_original.pt` — the untouched, pristine pretrained
  GoogLeNet backbone (state dict + category list), saved before any naman
  training, in case you want to roll back to a pure 1000-class model.
- `naman_head.pt` — the trained naman head (`Linear(1024, 1)` state dict) plus
  metadata (`backbone_model_name`, `feature_dim`, `naman_class_index`, and a
  copy of the original `fc` weights it was trained against).

`app.py`'s `load_model()` loads `weights/naman_head.pt` automatically if
present and its `backbone_model_name` matches the currently loaded backbone
(GoogLeNet by default); if you switch to the ResNet-50 fallback, the naman
head is skipped with a log message (it was trained on GoogLeNet's 1024-dim
features, which don't match ResNet-50's 2048-dim ones) and the app runs with
the plain 1000-class output until a ResNet-50-specific head is trained.

## Files

```
app.py                      Flask backend: model loading, naman-head wiring,
                             spectral parameterization, transform-robust
                             optimization loop, SSE streaming, API
naman_class.py               AugmentedFC: appends the trained naman head onto
                             the frozen backbone's output, shared by app.py
                             and the training script
train_naman_classifier.py    Trains the naman linear probe, writes weights/
                             and metrics/
templates/index.html        Page structure
static/styles.css           Styling
static/app.js               Frontend logic: class search, EventSource handling, canvas drawing
requirements.txt            Python dependencies
weights/                    Saved backbone + naman-head weights (see above)
metrics/                    Training/test accuracy metrics CSV
training_data/               Source photos: every folder is a positive "naman"
                             example except not_naman/, the negative class
```
