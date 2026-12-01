# Sentinel Browser Extension (Manifest V3)

Lightweight Chrome and Microsoft Edge extension for on-demand URL phishing analysis using the Sentinel FastAPI backend.

## Features & Privacy

- **On-demand only:** Reads the active tab's URL only after you click the Sentinel toolbar icon, and sends it to the API only when you click **Analyze Website**.
- **No background tracking:** No background service worker, no automatic tab scanning, and no browsing history collection.
- **No local persistence:** Never stores raw URLs, email content, passwords, or scan history in `chrome.storage` or `localStorage`.
- **Safe page validation:** Rejects internal/unsupported pages such as `chrome://`, `edge://`, `about:`, `file://`, and extension URLs.

## Permissions Used

- `activeTab` — Grants temporary access to the active tab's URL only when you explicitly click the extension icon.
- `https://sentinel-api-9q4m.onrender.com/*` — Required host permission to call `POST /api/v1/analysis/url` on the live Sentinel backend.

## Local Installation (Load Unpacked)

### Google Chrome

1. Open Chrome and navigate to `chrome://extensions`.
2. Enable **Developer mode** using the toggle in the top-right corner.
3. Click **Load unpacked**.
4. Select the `browser-extension` folder (`D:\Email-Phishing-URL-Detection\browser-extension`).
5. Pin **Sentinel — URL Phishing Detector** from the puzzle-piece extensions menu if desired.

### Microsoft Edge

1. Open Edge and navigate to `edge://extensions`.
2. Enable **Developer mode** using the toggle in the left sidebar (or top-right).
3. Click **Load unpacked**.
4. Select the `browser-extension` folder (`D:\Email-Phishing-URL-Detection\browser-extension`).
5. Click the Sentinel shield icon on any `http://` or `https://` website and press **Analyze Website**.

## Notes

- If the Render free-tier backend is waking from sleep, the first request may take up to ~60 seconds before returning a prediction.
- If the browser reports a CORS preflight block (`OPTIONS` rejected because `CORS_ALLOWED_ORIGINS` on Render only allows the Vercel frontend origin), check the extension's DevTools console and either verify Chrome/Edge MV3 `host_permissions` bypass or add the extension origin to `CORS_ALLOWED_ORIGINS` on Render if needed.
