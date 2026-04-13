// --- Debug logging ---
const debugLog = document.getElementById("debugLog");
function dbg(msg) {
  const ts = new Date().toLocaleTimeString();
  const line = `[${ts}] ${msg}`;
  console.log(line);
  if (debugLog) {
    debugLog.textContent += line + "\n";
    debugLog.scrollTop = debugLog.scrollHeight;
  }
}

const textEl = document.getElementById("text");
const voiceEl = document.getElementById("voice");
const rateEl = document.getElementById("rate");
const rateVal = document.getElementById("rateVal");
const speakBtn = document.getElementById("speak");
const player = document.getElementById("player");
const videoPlayer = document.getElementById("videoPlayer");
const downloadBtn = document.getElementById("download");
const downloadVideo = document.getElementById("downloadVideo");
const status = document.getElementById("status");
const imageInput = document.getElementById("imageInput");
const imageName = document.getElementById("imageName");
const clearImage = document.getElementById("clearImage");
const orientationEl = document.getElementById("orientation");
const resolutionEl = document.getElementById("resolution");
const ttsEngineEl = document.getElementById("ttsEngine");
const elVoiceEl = document.getElementById("elVoice");
const cropperArea = document.getElementById("cropperArea");
const cropImage = document.getElementById("cropImage");
const cropConfirm = document.getElementById("cropConfirm");
const cropSkip = document.getElementById("cropSkip");
const imageText = document.getElementById("imageText");
const aiQuestion = document.getElementById("aiQuestion");
const aiAnswer = document.getElementById("aiAnswer");
const askAiBtn = document.getElementById("askAiBtn");
const aiLengthMode = document.getElementById("aiLengthMode");
const aiChars = document.getElementById("aiChars");
const aiDuration = document.getElementById("aiDuration");
const aiCharsLabel = document.getElementById("aiCharsLabel");
const aiDurationLabel = document.getElementById("aiDurationLabel");

let uploadedImagePath = null;
let cropper = null;
let rawFile = null;
let currentMode = "text";

// --- Mode tabs ---
document.querySelectorAll(".mode-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".mode-tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    currentMode = tab.dataset.mode;

    document.getElementById("modeText").hidden = currentMode !== "text";
    document.getElementById("modeImage").hidden = currentMode !== "image";
    const modeAi = document.getElementById("modeAi");
    if (modeAi) modeAi.hidden = currentMode !== "ai";
    const modeCode = document.getElementById("modeCode");
    if (modeCode) modeCode.hidden = currentMode !== "code";
    const modeKernels = document.getElementById("modeKernels");
    if (modeKernels) modeKernels.hidden = currentMode !== "kernels";

    updateSpeakLabel();
    if (currentMode === "ai") loadHistory();
  });
});

// --- History ---
const historyList = document.getElementById("historyList");

async function loadHistory() {
  if (!historyList) return;
  try {
    const res = await fetch("/history");
    const items = await res.json();
    if (items.length === 0) {
      historyList.innerHTML = '<div class="history-empty">No previous questions yet.</div>';
      return;
    }
    historyList.innerHTML = items.map(item => `
      <div class="history-item" data-id="${item.id}" data-question="${item.question.replace(/"/g, '&quot;')}" data-answer="${item.answer.replace(/"/g, '&quot;')}">
        <span class="history-item-text">${item.question}</span>
        <button class="history-delete" data-id="${item.id}" title="Delete">x</button>
      </div>
    `).join("");
  } catch (e) {
    historyList.innerHTML = '<div class="history-empty">Failed to load history.</div>';
  }
}

if (historyList) {
  historyList.addEventListener("click", async (e) => {
    const delBtn = e.target.closest(".history-delete");
    if (delBtn) {
      e.stopPropagation();
      await fetch(`/history/${delBtn.dataset.id}`, { method: "DELETE" });
      loadHistory();
      return;
    }
    const item = e.target.closest(".history-item");
    if (item) {
      aiQuestion.value = item.dataset.question;
      aiAnswer.value = item.dataset.answer;
      aiAnswer.removeAttribute("readonly");
      status.textContent = "Loaded previous question. Edit and regenerate, or generate video.";
    }
  });
  loadHistory();
}

function updateSpeakLabel() {
  if ((currentMode === "image" && uploadedImagePath) || currentMode === "ai") {
    speakBtn.textContent = "Generate Video";
  } else if (currentMode === "code") {
    speakBtn.textContent = "Generate Video";
  } else {
    speakBtn.textContent = "Generate Audio";
  }
}

function getTextForSynthesis() {
  if (currentMode === "text") return textEl.value.trim();
  if (currentMode === "image") return imageText.value.trim();
  if (currentMode === "ai") return aiAnswer.value.trim();
  return "";
}

rateEl.addEventListener("input", () => (rateVal.textContent = rateEl.value));

// --- AI length toggle ---
if (aiLengthMode) {
  aiLengthMode.addEventListener("change", () => {
    const byChars = aiLengthMode.value === "characters";
    aiCharsLabel.hidden = !byChars;
    aiDurationLabel.hidden = byChars;
  });
}

// --- Ask AI ---
if (askAiBtn) {
  askAiBtn.addEventListener("click", async () => {
    const question = aiQuestion.value.trim();
    if (!question) {
      status.textContent = "Enter a question first.";
      return;
    }
    askAiBtn.disabled = true;
    aiAnswer.value = "";
    status.textContent = "Asking AI...";
    dbg(`ASK AI: question="${question.substring(0,60)}..."`);

    const body = { question };
    if (aiLengthMode.value === "characters") {
      body.target_chars = parseInt(aiChars.value, 10);
      dbg(`ASK AI: target_chars=${body.target_chars}`);
    } else {
      body.target_duration = parseInt(aiDuration.value, 10);
      dbg(`ASK AI: target_duration=${body.target_duration}s`);
    }

    try {
      const t0 = Date.now();
      dbg("ASK AI: Sending request...");
      const res = await fetch("/ask-ai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      dbg(`ASK AI: Response status=${res.status} time=${((Date.now()-t0)/1000).toFixed(1)}s`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "AI request failed");
      dbg(`ASK AI: Answer length=${data.text.length} chars`);
      aiAnswer.value = data.text;
      aiAnswer.removeAttribute("readonly");
      loadHistory();
      status.textContent = "AI answered. Edit if needed, then generate.";
    } catch (e) {
      dbg(`ASK AI ERROR: ${e.message}`);
      status.textContent = "Error: " + e.message;
    } finally {
      askAiBtn.disabled = false;
    }
  });
}

// --- Code Walkthrough (OpenCL Kernels) ---
const codeWalkthroughBtn = document.getElementById("codeWalkthroughBtn");
const codeNarration = document.getElementById("codeNarration");
const kernelFileSelect = document.getElementById("kernelFileSelect");

if (codeWalkthroughBtn) {
  codeWalkthroughBtn.addEventListener("click", async () => {
    codeWalkthroughBtn.disabled = true;
    status.textContent = "Generating OpenCL kernel walkthrough (AI narration + TTS + video)... this may take a minute.";
    downloadBtn.hidden = true;
    downloadVideo.hidden = true;

    try {
      const body = {
        el_voice_id: elVoiceEl.value,
        orientation: orientationEl.value,
        resolution: resolutionEl.value,
      };
      if (kernelFileSelect && kernelFileSelect.value) {
        body.kernel_file = kernelFileSelect.value;
      }

      const res = await fetch("/code-walkthrough", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed");

      if (codeNarration) {
        codeNarration.value = data.narration || "";
        codeNarration.removeAttribute("readonly");
      }

      downloadBtn.href = data.mp3_url;
      downloadBtn.hidden = false;

      if (data.video_url) {
        downloadVideo.href = data.video_url;
        downloadVideo.hidden = false;
        videoPlayer.src = data.video_url;
        videoPlayer.hidden = false;
        player.hidden = true;
        player.pause();
        videoPlayer.load();
        await new Promise((resolve, reject) => {
          videoPlayer.oncanplaythrough = resolve;
          videoPlayer.onerror = () => reject(new Error("Video failed to load"));
        });
        await videoPlayer.play();
      }
      status.textContent = "Kernel walkthrough ready.";
    } catch (e) {
      status.textContent = "Error: " + e.message;
    } finally {
      codeWalkthroughBtn.disabled = false;
    }
  });
}

// --- Kernel Browser ---
const kernelSourcePanel = document.getElementById("kernelSourcePanel");
const kernelSourceTitle = document.getElementById("kernelSourceTitle");
const kernelSourceCode = document.getElementById("kernelSourceCode");
const kernelExplainBtn = document.getElementById("kernelExplainBtn");
const kernelValidateBtn = document.getElementById("kernelValidateBtn");
const kernelCloseBtn = document.getElementById("kernelCloseBtn");
const kernelExplanation = document.getElementById("kernelExplanation");
const kernelValidation = document.getElementById("kernelValidation");

let currentKernelFile = null;

document.querySelectorAll(".kernel-card").forEach(card => {
  card.addEventListener("click", async () => {
    const filename = card.dataset.filename;
    currentKernelFile = filename;
    dbg(`KERNEL: Loading ${filename}...`);

    try {
      const res = await fetch(`/kernels/${filename}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load kernel");

      kernelSourceTitle.textContent = filename;
      kernelSourceCode.textContent = data.source;
      kernelSourcePanel.hidden = false;
      kernelExplanation.hidden = true;
      kernelValidation.hidden = true;
      status.textContent = `Loaded ${filename} (${data.lines} lines, ${data.functions.length} kernel functions)`;
    } catch (e) {
      status.textContent = "Error: " + e.message;
    }
  });
});

if (kernelCloseBtn) {
  kernelCloseBtn.addEventListener("click", () => {
    kernelSourcePanel.hidden = true;
    currentKernelFile = null;
  });
}

// Explain kernel with AI
if (kernelExplainBtn) {
  kernelExplainBtn.addEventListener("click", async () => {
    if (!currentKernelFile) return;
    kernelExplainBtn.disabled = true;
    status.textContent = "AI is analyzing the kernel...";
    dbg(`KERNEL EXPLAIN: ${currentKernelFile}`);

    try {
      const res = await fetch("/explain-kernel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kernel_file: currentKernelFile }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed");

      kernelExplanation.innerHTML = `<h4>AI Explanation</h4><p>${data.explanation}</p>`;
      kernelExplanation.hidden = false;
      status.textContent = "Kernel explanation ready.";
    } catch (e) {
      status.textContent = "Error: " + e.message;
    } finally {
      kernelExplainBtn.disabled = false;
    }
  });
}

// Validate kernel syntax
if (kernelValidateBtn) {
  kernelValidateBtn.addEventListener("click", async () => {
    if (!kernelSourceCode) return;
    kernelValidateBtn.disabled = true;
    status.textContent = "Validating kernel syntax...";

    try {
      const res = await fetch("/validate-kernel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: kernelSourceCode.textContent }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed");

      let html = data.valid
        ? `<p class="valid">Valid OpenCL syntax - ${data.kernel_count} kernel(s) found</p>`
        : `<p class="invalid">Issues found in kernel source</p>`;

      if (data.issues.length > 0) {
        html += data.issues.map(i => `<p class="issue">Error: ${i}</p>`).join("");
      }
      if (data.warnings.length > 0) {
        html += data.warnings.map(w => `<p class="warning">Warning: ${w}</p>`).join("");
      }
      if (data.kernels && data.kernels.length > 0) {
        html += `<p style="color:#94a3b8;margin-top:0.5rem;">Kernels: ${data.kernels.map(k => k.name).join(", ")}</p>`;
      }

      kernelValidation.innerHTML = html;
      kernelValidation.hidden = false;
      status.textContent = data.valid ? "Kernel syntax is valid." : "Kernel has syntax issues.";
    } catch (e) {
      status.textContent = "Error: " + e.message;
    } finally {
      kernelValidateBtn.disabled = false;
    }
  });
}

// --- Image upload & crop ---
imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;

  rawFile = file;
  imageName.textContent = file.name;
  clearImage.hidden = false;

  if (cropper) { cropper.destroy(); cropper = null; }
  const url = URL.createObjectURL(file);
  cropImage.src = url;
  cropperArea.hidden = false;

  cropImage.onload = () => {
    cropper = new Cropper(cropImage, {
      viewMode: 1,
      autoCropArea: 1,
      responsive: true,
    });
  };
});

async function sendImageForOCR(blob, filename) {
  status.textContent = "Extracting text from image...";
  dbg(`OCR: Uploading image "${filename}" (${blob.size} bytes)`);
  const form = new FormData();
  form.append("image", blob, filename);

  try {
    const t0 = Date.now();
    const res = await fetch("/ocr", { method: "POST", body: form });
    dbg(`OCR: Response status=${res.status} time=${((Date.now()-t0)/1000).toFixed(1)}s`);
    const text = await res.text();
    dbg(`OCR: Raw response (first 200): ${text.substring(0, 200)}`);
    let data;
    try { data = JSON.parse(text); } catch(e) {
      throw new Error(`Server returned invalid JSON: ${text.substring(0, 100)}`);
    }
    if (!res.ok) throw new Error(data.error || "OCR failed");
    dbg(`OCR: Extracted ${data.text.length} chars, image_path=${data.image_path}`);
    imageText.value = data.text;
    uploadedImagePath = data.image_path;
    updateSpeakLabel();
    status.textContent = "Text extracted from image. Edit if needed, then generate.";
    cropperArea.hidden = true;
    if (cropper) { cropper.destroy(); cropper = null; }
  } catch(e) {
    dbg(`OCR ERROR: ${e.message}`);
    status.textContent = "Error: " + e.message;
    uploadedImagePath = null;
  }
}

cropConfirm.addEventListener("click", () => {
  if (!cropper) return;
  cropper.getCroppedCanvas().toBlob(blob => {
    sendImageForOCR(blob, rawFile.name);
  }, "image/png");
});

cropSkip.addEventListener("click", () => {
  cropperArea.hidden = true;
  if (cropper) { cropper.destroy(); cropper = null; }
  sendImageForOCR(rawFile, rawFile.name);
});

clearImage.addEventListener("click", () => {
  imageInput.value = "";
  imageName.textContent = "";
  clearImage.hidden = true;
  uploadedImagePath = null;
  imageText.value = "";
  updateSpeakLabel();
  cropperArea.hidden = true;
  if (cropper) { cropper.destroy(); cropper = null; }
  rawFile = null;
});

// --- Generate ---
speakBtn.addEventListener("click", async () => {
  const text = getTextForSynthesis();
  if (!text) {
    status.textContent = currentMode === "ai"
      ? "Ask AI a question first."
      : "Enter some text first.";
    return;
  }
  speakBtn.disabled = true;
  downloadVideo.hidden = true;
  const wantsVideo = (currentMode === "image" && uploadedImagePath) || currentMode === "ai";
  status.textContent = wantsVideo ? "Generating video..." : "Synthesizing...";
  try {
    const body = {
      text,
      tts_engine: ttsEngineEl.value,
      voice_id: voiceEl.value,
      rate: parseInt(rateEl.value, 10),
    };
    if (ttsEngineEl.value === "elevenlabs") {
      body.el_voice_id = elVoiceEl.value;
    }
    if (currentMode === "image" && uploadedImagePath) {
      body.image_path = uploadedImagePath;
      body.orientation = orientationEl.value;
      body.resolution = resolutionEl.value;
    }
    if (currentMode === "ai" || currentMode === "text") {
      body.generate_text_video = true;
      body.orientation = orientationEl.value;
      body.resolution = resolutionEl.value;
    }

    dbg(`SYNTHESIZE: mode=${currentMode} engine=${body.tts_engine} voice=${body.el_voice_id || body.voice_id} text_len=${body.text.length}`);
    dbg(`SYNTHESIZE: generate_text_video=${!!body.generate_text_video} image_path=${body.image_path || "none"} orientation=${body.orientation || "default"} resolution=${body.resolution || "default"}`);
    const t0 = Date.now();
    dbg("SYNTHESIZE: Sending request...");

    const res = await fetch("/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    dbg(`SYNTHESIZE: Response status=${res.status} time=${((Date.now()-t0)/1000).toFixed(1)}s`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Failed");

    dbg(`SYNTHESIZE: Got mp3=${data.mp3_url} wav=${data.url} video=${data.video_url || "none"}`);
    downloadBtn.href = data.mp3_url;
    downloadBtn.hidden = false;

    if (data.video_url) {
      dbg("SYNTHESIZE: Loading video...");
      downloadVideo.href = data.video_url;
      downloadVideo.hidden = false;
      videoPlayer.src = data.video_url;
      videoPlayer.hidden = false;
      player.hidden = true;
      player.pause();
      videoPlayer.load();
      await new Promise((resolve, reject) => {
        videoPlayer.oncanplaythrough = resolve;
        videoPlayer.onerror = () => reject(new Error("Video failed to load"));
      });
      await videoPlayer.play();
    } else {
      videoPlayer.hidden = true;
      player.hidden = false;
      player.src = data.url;
      player.load();
      await new Promise((resolve, reject) => {
        player.oncanplaythrough = resolve;
        player.onerror = () => reject(new Error("Audio failed to load"));
      });
      await player.play();
    }
    dbg("SYNTHESIZE: Playing!");
    status.textContent = "Playing.";
  } catch (e) {
    dbg(`SYNTHESIZE ERROR: ${e.message}`);
    status.textContent = "Error: " + e.message;
  } finally {
    speakBtn.disabled = false;
  }
});
