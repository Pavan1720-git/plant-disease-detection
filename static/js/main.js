document.addEventListener("DOMContentLoaded", () => {
  // Mobile navbar toggle
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });
  }

  // Detection page logic
  const dropZone = document.getElementById("dropZone");
  const imageInput = document.getElementById("imageInput");
  const browseBtn = document.getElementById("browseBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resetBtn = document.getElementById("resetBtn");
  const dropPrompt = document.getElementById("dropPrompt");
  const previewWrapper = document.getElementById("previewWrapper");
  const previewImage = document.getElementById("previewImage");
  const fileNameBadge = document.getElementById("fileNameBadge");
  const loadingBox = document.getElementById("loadingBox");
  const errorBox = document.getElementById("errorBox");

  let selectedFile = null;
  let latestPrediction = null;

  function showError(msg) {
    if (!errorBox) return;
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    if (!errorBox) return;
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function handleFileSelect(file) {
    clearError();
    if (!file) return;
    const validTypes = ["image/jpeg", "image/png", "image/jpg"];
    const ext = file.name.split(".").pop().toLowerCase();
    if (!validTypes.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
      showError("Unsupported file type. Please choose a JPG, JPEG, or PNG image.");
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError("File exceeds 10 MB limit. Please upload a smaller image.");
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      fileNameBadge.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      dropPrompt.classList.add("hidden");
      previewWrapper.classList.remove("hidden");
      analyzeBtn.disabled = false;
      resetBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  if (dropZone && imageInput) {
    browseBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      imageInput.click();
    });

    dropZone.addEventListener("click", () => imageInput.click());

    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });

    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("drag-over");
    });

    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      if (e.dataTransfer.files.length > 0) {
        handleFileSelect(e.dataTransfer.files[0]);
      }
    });

    imageInput.addEventListener("change", () => {
      if (imageInput.files.length > 0) {
        handleFileSelect(imageInput.files[0]);
      }
    });

    resetBtn?.addEventListener("click", () => {
      selectedFile = null;
      imageInput.value = "";
      previewImage.src = "";
      previewWrapper.classList.add("hidden");
      dropPrompt.classList.remove("hidden");
      analyzeBtn.disabled = true;
      resetBtn.disabled = true;
      clearError();
    });

    analyzeBtn?.addEventListener("click", async () => {
      if (!selectedFile) return;
      clearError();
      loadingBox.classList.remove("hidden");
      analyzeBtn.disabled = true;

      const formData = new FormData();
      formData.append("image", selectedFile);

      try {
        const resp = await fetch("/api/predict", {
          method: "POST",
          body: formData,
        });
        const data = await resp.json();
        if (!resp.ok) {
          showError(data.error || "Prediction failed. Please check the server logs.");
          return;
        }
        latestPrediction = data;
        sessionStorage.setItem("latestPlantPrediction", JSON.stringify(data));
        renderLiveResult(data);
        loadHistory();
      } catch (err) {
        showError("Network error while communicating with the Flask backend.");
      } finally {
        loadingBox.classList.add("hidden");
        analyzeBtn.disabled = false;
      }
    });
  }

  function populateList(el, items) {
    if (!el) return;
    el.innerHTML = "";
    (items || []).forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      el.appendChild(li);
    });
  }

  function renderConfidenceBars(container, topPreds) {
    if (!container) return;
    container.innerHTML = "";
    (topPreds || []).forEach((p) => {
      const row = document.createElement("div");
      row.className = "pred-bar-row";
      row.innerHTML = `
        <div class="pred-bar-label">
          <span>${p.plant} — ${p.disease}</span>
          <strong>${p.confidence}%</strong>
        </div>
        <div class="pred-bar-track">
          <div class="pred-bar-fill" style="width: ${Math.min(100, p.confidence)}%"></div>
        </div>
      `;
      container.appendChild(row);
    });
  }

  function renderLiveResult(data) {
    document.getElementById("emptyResultState")?.classList.add("hidden");
    document.getElementById("liveResultContent")?.classList.remove("hidden");

    const statusBadge = document.getElementById("resStatusBadge");
    statusBadge.textContent = data.status;
    statusBadge.className = `status-badge ${data.is_healthy ? "healthy" : "diseased"}`;

    document.getElementById("resDiseaseTitle").textContent = data.disease;
    document.getElementById("resPlantName").textContent = data.plant;
    document.getElementById("resConfidenceValue").textContent = `${data.confidence}%`;

    const warnBox = document.getElementById("resWarningBox");
    if (data.warning_message) {
      warnBox.textContent = data.warning_message;
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }

    document.getElementById("resUploadedImg").src = data.image_url;
    const gradBox = document.getElementById("gradcamBox");
    if (data.gradcam_url) {
      document.getElementById("resGradcamImg").src = data.gradcam_url;
      gradBox.classList.remove("hidden");
    } else {
      gradBox.classList.add("hidden");
    }

    renderConfidenceBars(document.getElementById("topPredsBars"), data.top_predictions);
    populateList(document.getElementById("resSymptoms"), data.symptoms);
    populateList(document.getElementById("resCauses"), data.causes);
    populateList(document.getElementById("resPrevention"), data.prevention);
    populateList(document.getElementById("resTreatment"), data.treatment);
  }

  async function downloadReport(payload) {
    if (!payload) return;
    const resp = await fetch("/api/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `plant_report_${payload.id || "scan"}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  document.getElementById("downloadReportBtn")?.addEventListener("click", () => {
    downloadReport(latestPrediction);
  });

  // Load history & supported categories on detection page
  async function loadHistory() {
    const listEl = document.getElementById("historyList");
    if (!listEl) return;
    try {
      const resp = await fetch("/api/history");
      const data = await resp.json();
      const items = data.history || [];
      if (items.length === 0) {
        listEl.innerHTML = '<p class="muted-text">No predictions recorded yet.</p>';
        return;
      }
      listEl.innerHTML = "";
      items.forEach((item) => {
        const div = document.createElement("div");
        div.className = "history-item";
        div.innerHTML = `
          <img src="${item.image_url}" alt="${item.plant}" />
          <div class="history-item-meta">
            <strong>${item.plant} — ${item.disease}</strong>
            <div>${item.status} &bull; ${item.confidence}% &bull; <small>${item.timestamp}</small></div>
          </div>
        `;
        listEl.appendChild(div);
      });
    } catch {
      // ignore
    }
  }

  document.getElementById("clearHistoryBtn")?.addEventListener("click", async () => {
    await fetch("/api/history", { method: "DELETE" });
    loadHistory();
  });

  async function loadSupportedCategories() {
    const container = document.getElementById("supportedCategoriesList");
    const countBadge = document.getElementById("diseaseCountBadge");
    if (!container) return;
    try {
      const resp = await fetch("/api/diseases");
      const data = await resp.json();
      const diseases = data.diseases || [];
      if (countBadge) countBadge.textContent = `${diseases.length} Categories`;
      container.innerHTML = "";
      diseases.forEach((d) => {
        const span = document.createElement("span");
        span.className = "cat-pill";
        span.textContent = `${d.plant}: ${d.disease}`;
        container.appendChild(span);
      });
    } catch {
      if (countBadge) countBadge.textContent = "Unavailable";
    }
  }

  if (document.getElementById("historyList")) {
    loadHistory();
    loadSupportedCategories();
  }

  // Dedicated /results page hydration
  const savedDashboard = document.getElementById("savedResultDashboard");
  if (savedDashboard) {
    const raw = sessionStorage.getItem("latestPlantPrediction");
    if (raw) {
      const data = JSON.parse(raw);
      document.getElementById("noSavedResult")?.classList.add("hidden");
      savedDashboard.classList.remove("hidden");

      const badge = document.getElementById("dashStatusBadge");
      badge.textContent = data.status;
      badge.className = `status-badge ${data.is_healthy ? "healthy" : "diseased"}`;

      document.getElementById("dashDiseaseTitle").textContent = data.disease;
      document.getElementById("dashPlantName").textContent = data.plant;
      document.getElementById("dashTimestamp").textContent = data.timestamp;
      document.getElementById("dashConfidence").textContent = `${data.confidence}%`;

      const warnBox = document.getElementById("dashWarningBox");
      if (data.warning_message) {
        warnBox.textContent = data.warning_message;
        warnBox.classList.remove("hidden");
      }

      document.getElementById("dashUploadedImg").src = data.image_url;
      if (data.gradcam_url) {
        document.getElementById("dashGradcamImg").src = data.gradcam_url;
      } else {
        document.getElementById("dashGradcamBox")?.classList.add("hidden");
      }

      renderConfidenceBars(document.getElementById("dashTopPreds"), data.top_predictions);
      populateList(document.getElementById("dashSymptoms"), data.symptoms);
      populateList(document.getElementById("dashCauses"), data.causes);
      populateList(document.getElementById("dashPrevention"), data.prevention);
      populateList(document.getElementById("dashTreatment"), data.treatment);

      document.getElementById("dashDownloadBtn")?.addEventListener("click", () => {
        downloadReport(data);
      });
    }
  }
});
