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

## Files

```
app.py                 Flask backend: model loading, spectral parameterization,
                        transform-robust optimization loop, SSE streaming, API
templates/index.html   Page structure
static/styles.css      Styling
static/app.js          Frontend logic: class search, EventSource handling, canvas drawing
requirements.txt       Python dependencies
```
