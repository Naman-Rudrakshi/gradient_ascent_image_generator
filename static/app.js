(() => {
  const classInput = document.getElementById("class-input");
  const classList = document.getElementById("class-list");
  const classHint = document.getElementById("class-hint");

  const seedInput = document.getElementById("seed");
  const iterationsInput = document.getElementById("iterations");

  const lrInput = document.getElementById("lr");
  const lrValue = document.getElementById("lr-value");

  const transformsEnabled = document.getElementById("transforms-enabled");
  const grayscale = document.getElementById("grayscale");

  const blurEnabled = document.getElementById("blur-enabled");
  const blurSigma = document.getElementById("blur-sigma");
  const blurSigmaValue = document.getElementById("blur-sigma-value");

  const tvWeight = document.getElementById("tv-weight");
  const tvWeightValue = document.getElementById("tv-weight-value");
  const l2Weight = document.getElementById("l2-weight");
  const l2WeightValue = document.getElementById("l2-weight-value");

  const generateBtn = document.getElementById("generate-btn");
  const stopBtn = document.getElementById("stop-btn");
  const errorBox = document.getElementById("error-box");

  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const canvasStatus = document.getElementById("canvas-status");

  const statIter = document.getElementById("stat-iter");
  const statLoss = document.getElementById("stat-loss");
  const statTargetProb = document.getElementById("stat-target-prob");
  const statTop1 = document.getElementById("stat-top1");

  const modelNameEl = document.getElementById("model-name");

  let nameToIndex = new Map();
  let eventSource = null;

  function syncRangeLabel(input, label, decimals) {
    label.textContent = Number(input.value).toFixed(decimals);
  }

  lrInput.addEventListener("input", () => syncRangeLabel(lrInput, lrValue, 3));
  blurSigma.addEventListener("input", () => syncRangeLabel(blurSigma, blurSigmaValue, 2));
  tvWeight.addEventListener("input", () => syncRangeLabel(tvWeight, tvWeightValue, 4));
  l2Weight.addEventListener("input", () => syncRangeLabel(l2Weight, l2WeightValue, 4));

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  async function loadClasses() {
    try {
      const res = await fetch("/classes");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      data.categories.forEach((name, idx) => {
        nameToIndex.set(name, idx);
        const opt = document.createElement("option");
        opt.value = name;
        classList.appendChild(opt);
      });
      classHint.textContent = `${data.categories.length} classes loaded (${data.model})`;
      modelNameEl.textContent = `Model: ${data.model}`;
      if (data.categories.length) {
        classInput.value = data.categories[0];
      }
    } catch (err) {
      classHint.textContent = "Failed to load classes.";
      showError(`Could not load class list: ${err.message}`);
    }
  }

  function resolveClassIndex() {
    const name = classInput.value.trim();
    if (nameToIndex.has(name)) {
      return nameToIndex.get(name);
    }
    return null;
  }

  function setRunningState(isRunning) {
    generateBtn.disabled = isRunning;
    stopBtn.disabled = !isRunning;
    canvasStatus.textContent = isRunning ? "Running…" : "Idle";
  }

  function drawFrame(dataUrl) {
    const img = new Image();
    img.onload = () => {
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = dataUrl;
  }

  function startGeneration() {
    clearError();

    const targetIdx = resolveClassIndex();
    if (targetIdx === null) {
      showError("Pick a valid class from the list.");
      return;
    }

    const params = new URLSearchParams({
      target_class_index: String(targetIdx),
      seed: seedInput.value,
      iterations: iterationsInput.value,
      learning_rate: lrInput.value,
      transforms_enabled: String(transformsEnabled.checked),
      grayscale: String(grayscale.checked),
      blur_enabled: String(blurEnabled.checked),
      blur_sigma: blurSigma.value,
      tv_weight: tvWeight.value,
      l2_weight: l2Weight.value,
    });

    if (eventSource) {
      eventSource.close();
    }

    eventSource = new EventSource(`/generate?${params.toString()}`);
    setRunningState(true);

    eventSource.onmessage = (event) => {
      const data = JSON.parse(event.data);
      drawFrame(data.image);
      statIter.textContent = `${data.iter} / ${data.total_iters}`;
      statLoss.textContent = data.loss.toFixed(4);
      statTargetProb.textContent = `${(data.target_prob * 100).toFixed(2)}%`;
      statTop1.textContent = `${data.top1_name} (${(data.top1_prob * 100).toFixed(1)}%)`;

      if (data.iter >= data.total_iters) {
        stopGeneration();
      }
    };

    eventSource.onerror = () => {
      stopGeneration();
    };
  }

  function stopGeneration() {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    setRunningState(false);
  }

  generateBtn.addEventListener("click", startGeneration);
  stopBtn.addEventListener("click", stopGeneration);

  loadClasses();
})();
