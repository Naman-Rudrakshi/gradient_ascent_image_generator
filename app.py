"""
Class visualization / activation-maximization on a frozen pretrained ImageNet model.

The model's weights never change. Rather than optimizing raw RGB pixels directly
(which produces high-frequency noise that gradient ascent loves to exploit), the
image is parameterized in the Fourier domain with a 1/f whitening prior and a
decorrelated color space — the standard "feature visualization" recipe from
Lucid / distill.pub's "Feature Visualization" article. On top of that, every
step applies a random pad/jitter/scale/rotate before the forward pass so the
optimizer is rewarded for features that are robust to small transforms rather
than single-pixel adversarial artifacts. Each step is streamed to the browser
over Server-Sent Events so the optimization can be watched live.
"""

import base64
import io
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from PIL import Image

from naman_class import attach_naman_head

app = Flask(__name__)

NAMAN_HEAD_WEIGHTS_PATH = os.path.join("weights", "naman_head.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

IMAGE_SIZE = 224
DECAY_POWER = 1.0
SPECTRUM_INIT_SD = 0.01

# Lucid's ImageNet color-correlation matrix (a whitened SVD sqrt of the
# empirical RGB covariance), normalized by its max column norm. Multiplying
# a decorrelated ("whitened") channel triplet by this matrix re-correlates
# it back into natural-image RGB statistics before the sigmoid squash.
_COLOR_CORR_SVD_SQRT = torch.tensor(
    [
        [0.26, 0.09, 0.02],
        [0.27, 0.00, -0.05],
        [0.27, -0.09, 0.03],
    ],
    dtype=torch.float32,
)
_MAX_COL_NORM = _COLOR_CORR_SVD_SQRT.norm(dim=0).max()
COLOR_CORRELATION_NORMALIZED = (_COLOR_CORR_SVD_SQRT / _MAX_COL_NORM).to(DEVICE)

MODEL_NAME = None
MODEL = None
CATEGORIES = None


def load_backbone():
    """Load a frozen pretrained ImageNet classifier with no naman head
    attached — always the pristine 1000-class model. GoogLeNet by default,
    falling back to ResNet-50 if GoogLeNet's weights can't be fetched.

    Kept separate from load_model() so callers that need a guaranteed-clean
    backbone (chiefly train_naman_classifier.py) never accidentally get one
    that already has a naman head wrapped onto its fc layer."""
    try:
        from torchvision.models import GoogLeNet_Weights, googlenet

        weights = GoogLeNet_Weights.DEFAULT
        model = googlenet(weights=weights)
        model_name = "googlenet"
        categories = list(weights.meta["categories"])
    except Exception as exc:  # noqa: BLE001 - deliberate broad fallback
        print(f"[app] Failed to load googlenet ({exc}); falling back to resnet50")
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
        model_name = "resnet50"
        categories = list(weights.meta["categories"])

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(DEVICE)

    return model, model_name, categories


def load_model():
    """Load the frozen backbone and, if available, bolt on the fine-tuned
    "naman" class. See train_naman_classifier.py / naman_class.py. The
    original 1000-class fc layer is preserved untouched inside AugmentedFC
    (wrapped, not overwritten) and the naman head is frozen too, so the
    model stays fully frozen for the activation-maximization use case."""
    global MODEL_NAME, MODEL, CATEGORIES

    model, MODEL_NAME, CATEGORIES = load_backbone()

    if os.path.exists(NAMAN_HEAD_WEIGHTS_PATH):
        checkpoint = torch.load(NAMAN_HEAD_WEIGHTS_PATH, map_location=DEVICE)
        if checkpoint.get("backbone_model_name") == MODEL_NAME:
            naman_head = attach_naman_head(
                model,
                checkpoint["feature_dim"],
                head_state_dict=checkpoint["naman_head_state_dict"],
                device=DEVICE,
            )
            for param in naman_head.parameters():
                param.requires_grad_(False)
            CATEGORIES = CATEGORIES + ["naman"]
        else:
            print(
                f"[app] naman_head.pt was trained for '{checkpoint.get('backbone_model_name')}', "
                f"but the active backbone is '{MODEL_NAME}'; skipping the naman class"
            )

    MODEL = model
    print(f"[app] Loaded {MODEL_NAME} on {DEVICE} with {len(CATEGORIES)} classes")


load_model()


# --- Spectral (Fourier) image parameterization -----------------------------


def rfft2d_freqs(h, w, device):
    """Frequency magnitude grid matching the layout of torch.fft.irfft2's
    input spectrum: full frequency range along H, half+1 (real-FFT) along W."""
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    return torch.sqrt(fy ** 2 + fx ** 2)


def make_spectral_scale(h, w, decay_power, device):
    """1/f whitening scale: boosts low frequencies, damps high ones, so
    gradient ascent on the spectrum can't just paint pixel-level noise."""
    freq = rfft2d_freqs(h, w, device)
    scale = 1.0 / torch.clamp(freq, min=1.0 / max(h, w)) ** decay_power
    scale = scale * math.sqrt(h * w)  # compensate irfft2's 1/N normalization
    return scale, freq


def gaussian_freq_response(freq, sigma):
    """Frequency-domain transfer function of a spatial Gaussian blur with the
    given pixel-space sigma. Multiplying the spectral scale by this is
    mathematically equivalent to blurring the resulting image, but it's
    applied once to the whitening scale rather than as a pixel post-process
    on every step."""
    return torch.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (freq ** 2))


def spectrum_to_rgb(spectrum, scale, grayscale):
    """spectrum: [1, C, H, W//2+1, 2] real param (last dim = real/imag).
    Returns a [1, 3, H, W] image in [0, 1]."""
    complex_spectrum = torch.view_as_complex(spectrum)
    scaled = complex_spectrum * scale
    raw = torch.fft.irfft2(scaled, s=(IMAGE_SIZE, IMAGE_SIZE))
    raw = raw / 4.0  # keeps std in a reasonable range pre-sigmoid

    if grayscale:
        return torch.sigmoid(raw).repeat(1, 3, 1, 1)

    decorrelated = torch.einsum("oc,bchw->bohw", COLOR_CORRELATION_NORMALIZED, raw)
    return torch.sigmoid(decorrelated)


# --- Transformation robustness ----------------------------------------------


def random_affine_transform(img, max_jitter_px=16.0, scale_range=(0.9, 1.1), max_rotate_deg=10.0):
    """Random pad/jitter/scale/rotate, applied as a single differentiable
    affine grid_sample. Reflection padding stands in for an explicit pad
    step, avoiding synthetic black borders the network could latch onto."""
    _, _, h, w = img.shape
    device = img.device

    angle = (torch.rand(1, device=device) * 2 - 1) * math.radians(max_rotate_deg)
    scale = scale_range[0] + torch.rand(1, device=device) * (scale_range[1] - scale_range[0])
    tx = (torch.rand(1, device=device) * 2 - 1) * (2.0 * max_jitter_px / w)
    ty = (torch.rand(1, device=device) * 2 - 1) * (2.0 * max_jitter_px / h)

    cos_a = torch.cos(angle) * scale
    sin_a = torch.sin(angle) * scale

    theta = torch.zeros(1, 2, 3, device=device, dtype=img.dtype)
    theta[0, 0, 0] = cos_a
    theta[0, 0, 1] = -sin_a
    theta[0, 0, 2] = tx
    theta[0, 1, 0] = sin_a
    theta[0, 1, 1] = cos_a
    theta[0, 1, 2] = ty

    grid = F.affine_grid(theta, img.shape, align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def total_variation(img):
    diff_h = img[:, :, 1:, :] - img[:, :, :-1, :]
    diff_w = img[:, :, :, 1:] - img[:, :, :, :-1]
    return diff_h.abs().mean() + diff_w.abs().mean()


def tensor_to_data_url(img_tensor, upscale_to=336):
    """Encode a [1,3,H,W] tensor in [0,1] as a base64 PNG data URL."""
    img = img_tensor.detach().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    img = (img * 255).round().astype(np.uint8)
    pil_img = Image.fromarray(img, mode="RGB")
    if upscale_to and upscale_to != pil_img.width:
        pil_img = pil_img.resize((upscale_to, upscale_to), Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def run_optimization(
    target_idx,
    seed,
    iterations,
    lr,
    blur_enabled,
    blur_sigma,
    transforms_enabled,
    tv_weight,
    l2_weight,
    grayscale,
):
    """Generator: runs activation maximization and yields one SSE 'data:' line
    per iteration. Model weights are never touched; the optimizer updates
    only the Fourier spectrum, never raw pixels directly."""

    torch.manual_seed(seed)

    channels = 1 if grayscale else 3
    freq_w = IMAGE_SIZE // 2 + 1

    scale, freq = make_spectral_scale(IMAGE_SIZE, IMAGE_SIZE, DECAY_POWER, DEVICE)
    if blur_enabled:
        scale = scale * gaussian_freq_response(freq, blur_sigma)

    spectrum = torch.randn(1, channels, IMAGE_SIZE, freq_w, 2, device=DEVICE) * SPECTRUM_INIT_SD
    spectrum.requires_grad_(True)

    optimizer = torch.optim.Adam([spectrum], lr=lr)

    try:
        for i in range(iterations):
            optimizer.zero_grad()

            rgb = spectrum_to_rgb(spectrum, scale, grayscale)

            working = rgb
            if transforms_enabled:
                working = random_affine_transform(working)

            normalized = (working - IMAGENET_MEAN) / IMAGENET_STD
            output = MODEL(normalized)

            loss = -output[0, target_idx]  # maximize the raw target logit

            if tv_weight > 0:
                loss = loss + tv_weight * total_variation(rgb)
            if l2_weight > 0:
                loss = loss + l2_weight * (rgb ** 2).mean()

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                probs = F.softmax(output, dim=1)[0]
                top1_prob, top1_idx = torch.max(probs, dim=0)
                target_prob = probs[target_idx].item()
                display_rgb = spectrum_to_rgb(spectrum, scale, grayscale)

            payload = {
                "iter": i + 1,
                "total_iters": iterations,
                "loss": float(loss.item()),
                "top1_name": CATEGORIES[top1_idx.item()],
                "top1_prob": float(top1_prob.item()),
                "target_prob": float(target_prob),
                "image": tensor_to_data_url(display_rgb),
            }
            yield f"data: {json.dumps(payload)}\n\n"
    except GeneratorExit:
        return


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classes")
def classes():
    return jsonify({"model": MODEL_NAME, "categories": CATEGORIES})


@app.route("/generate")
def generate():
    args = request.args

    target_idx = int(args.get("target_class_index", 0))
    target_idx = max(0, min(len(CATEGORIES) - 1, target_idx))

    seed = int(args.get("seed", 0))
    iterations = int(args.get("iterations", 300))
    iterations = max(1, min(2000, iterations))

    learning_rate = float(args.get("learning_rate", 0.05))
    learning_rate = max(1e-4, min(1.0, learning_rate))

    blur_enabled = args.get("blur_enabled", "false").lower() == "true"
    blur_sigma = float(args.get("blur_sigma", 0.5))
    blur_sigma = max(0.05, min(3.0, blur_sigma))

    transforms_enabled = args.get("transforms_enabled", "true").lower() == "true"
    tv_weight = float(args.get("tv_weight", 0.0))
    l2_weight = float(args.get("l2_weight", 0.0))
    grayscale = args.get("grayscale", "false").lower() == "true"

    generator = run_optimization(
        target_idx=target_idx,
        seed=seed,
        iterations=iterations,
        lr=learning_rate,
        blur_enabled=blur_enabled,
        blur_sigma=blur_sigma,
        transforms_enabled=transforms_enabled,
        tv_weight=tv_weight,
        l2_weight=l2_weight,
        grayscale=grayscale,
    )

    return Response(
        stream_with_context(generator),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
