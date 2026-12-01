const API_URL = "https://sentinel-api-9q4m.onrender.com/api/v1/analysis/url";
const MAX_URL_LENGTH = 2048;
const REQUEST_TIMEOUT_MS = 60000;

const currentUrlEl = document.getElementById("current-url");
const urlNoteEl = document.getElementById("url-note");
const analyzeBtn = document.getElementById("analyze-btn");
const btnSpinner = document.getElementById("btn-spinner");
const btnLabel = document.getElementById("btn-label");
const statusPanel = document.getElementById("status-panel");
const resultBadge = document.getElementById("result-badge");
const resultTitle = document.getElementById("result-title");
const resultSubtitle = document.getElementById("result-subtitle");
const probList = document.getElementById("prob-list");
const phishingProbEl = document.getElementById("phishing-prob");
const legitimateProbEl = document.getElementById("legitimate-prob");

let activeTabUrl = null;
let isAnalyzing = false;

function formatProbability(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function validateTabUrl(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) {
    return { valid: false, reason: "No active website URL is available for this tab." };
  }

  const trimmed = rawUrl.trim();
  if (trimmed.length > MAX_URL_LENGTH) {
    return { valid: false, reason: "This URL exceeds the 2,048 character limit." };
  }

  if (/[\s\u0000-\u001f\u007f]/.test(trimmed)) {
    return { valid: false, reason: "URL contains unsupported whitespace or control characters." };
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { valid: false, reason: "This tab does not have a valid HTTP or HTTPS URL." };
  }

  const protocol = parsed.protocol.toLowerCase();
  if (protocol !== "http:" && protocol !== "https:") {
    return {
      valid: false,
      reason: `Unsupported browser page (${protocol}//). Open an http:// or https:// website to analyze it.`,
    };
  }

  if (!parsed.hostname) {
    return { valid: false, reason: "URL must include a valid hostname." };
  }

  if (parsed.username || parsed.password) {
    return { valid: false, reason: "URLs containing embedded credentials are not accepted." };
  }

  return { valid: true, url: trimmed };
}

function isValidPrediction(data) {
  return (
    data &&
    (data.prediction === 0 || data.prediction === 1) &&
    (data.label === "PHISHING" || data.label === "LEGITIMATE") &&
    Number.isFinite(data.phishing_probability) &&
    data.phishing_probability >= 0 &&
    data.phishing_probability <= 1 &&
    Number.isFinite(data.legitimate_probability) &&
    data.legitimate_probability >= 0 &&
    data.legitimate_probability <= 1
  );
}

function setLoading(loading) {
  isAnalyzing = loading;
  analyzeBtn.disabled = loading || !activeTabUrl;
  btnSpinner.classList.toggle("hidden", !loading);
  btnLabel.textContent = loading ? "Analyzing…" : "Analyze Website";
}

function showError(title, message) {
  statusPanel.className = "card status-card error";
  resultBadge.textContent = "UNAVAILABLE";
  resultTitle.textContent = title;
  resultSubtitle.textContent = message;
  probList.classList.add("hidden");
  statusPanel.classList.remove("hidden");
}

function showPrediction(data) {
  const isPhishing = data.label === "PHISHING";
  statusPanel.className = `card status-card ${isPhishing ? "threat" : "clean"}`;
  resultBadge.textContent = "SENTINEL PREDICTION";
  resultTitle.textContent = data.label;
  resultSubtitle.textContent = isPhishing
    ? "Phishing indicators detected in the URL features."
    : "No strong phishing indicators detected in the URL features.";
  phishingProbEl.textContent = formatProbability(data.phishing_probability);
  legitimateProbEl.textContent = formatProbability(data.legitimate_probability);
  probList.classList.remove("hidden");
  statusPanel.classList.remove("hidden");
}

function errorMessageForStatus(status) {
  if (status === 422) {
    return "The URL was rejected by the API validation rules.";
  }
  if (status === 503) {
    return "The URL analysis model is temporarily unavailable. Please try again shortly.";
  }
  return `The analysis service returned an unexpected error (HTTP ${status}).`;
}

async function analyzeActiveUrl() {
  if (!activeTabUrl || isAnalyzing) return;

  setLoading(true);
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: activeTabUrl }),
      signal: controller.signal,
    });

    if (!response.ok) {
      showError("Analysis failed", errorMessageForStatus(response.status));
      return;
    }

    let data;
    try {
      data = await response.json();
    } catch {
      showError("Invalid response", "The Sentinel API returned an unreadable response.");
      return;
    }

    if (!isValidPrediction(data)) {
      showError("Unexpected response", "The Sentinel API returned an unexpected payload format.");
      return;
    }

    showPrediction(data);
  } catch (err) {
    if (err && err.name === "AbortError") {
      showError(
        "Request timed out",
        "The Sentinel backend took too long to respond (it may be waking from cold start). Please try again."
      );
    } else {
      showError(
        "Could not reach Sentinel API",
        "Check your internet connection or verify the backend service is online."
      );
    }
  } finally {
    clearTimeout(timeoutId);
    setLoading(false);
  }
}

function initializePopup() {
  if (!chrome?.tabs?.query) {
    currentUrlEl.textContent = "Browser tab API unavailable";
    showError("Extension error", "Unable to access the active browser tab.");
    return;
  }

  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (chrome.runtime?.lastError) {
      currentUrlEl.textContent = "Unable to read active tab";
      showError("Tab access error", chrome.runtime.lastError.message);
      return;
    }

    const tab = tabs && tabs[0];
    const rawUrl = tab?.url || "";
    currentUrlEl.textContent = rawUrl || "(No URL)";

    const validation = validateTabUrl(rawUrl);
    if (!validation.valid) {
      activeTabUrl = null;
      analyzeBtn.disabled = true;
      urlNoteEl.textContent = "Unsupported page — analysis disabled.";
      showError("Unsupported page", validation.reason);
      return;
    }

    activeTabUrl = validation.url;
    analyzeBtn.disabled = false;
  });
}

analyzeBtn.addEventListener("click", analyzeActiveUrl);
document.addEventListener("DOMContentLoaded", initializePopup);
