const STORAGE_KEY = 'sentinel.scanHistory.v1'
const MAX_HISTORY_ENTRIES = 200

export function isValidPrediction(value) {
  return (
    value &&
    (value.prediction === 0 || value.prediction === 1) &&
    (value.label === 'PHISHING' || value.label === 'LEGITIMATE') &&
    Number.isFinite(value.legitimate_probability) &&
    value.legitimate_probability >= 0 &&
    value.legitimate_probability <= 1 &&
    Number.isFinite(value.phishing_probability) &&
    value.phishing_probability >= 0 &&
    value.phishing_probability <= 1
  )
}

function isValidStoredEntry(entry) {
  return (
    entry &&
    typeof entry === 'object' &&
    (entry.scanType === 'Email' || entry.scanType === 'URL') &&
    typeof entry.timestamp === 'string' &&
    !Number.isNaN(Date.parse(entry.timestamp)) &&
    isValidPrediction(entry)
  )
}

export function createScanEntry(scanType, responseData) {
  const id =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`

  return {
    id,
    scanType,
    timestamp: new Date().toISOString(),
    prediction: responseData.prediction,
    label: responseData.label,
    phishing_probability: responseData.phishing_probability,
    legitimate_probability: responseData.legitimate_probability,
  }
}

export function loadScanHistory() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter(isValidStoredEntry).slice(0, MAX_HISTORY_ENTRIES)
  } catch {
    return []
  }
}

export function saveScanHistory(entries) {
  try {
    const trimmed = entries.slice(0, MAX_HISTORY_ENTRIES)
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed))
    return true
  } catch {
    return false
  }
}

export function clearScanHistoryStorage() {
  try {
    window.localStorage.removeItem(STORAGE_KEY)
    return true
  } catch {
    return false
  }
}

export function buildHourlyBuckets(entries, now = new Date()) {
  const endHour = new Date(now)
  endHour.setMinutes(0, 0, 0)
  const startMs = endHour.getTime() - 23 * 3600 * 1000
  const buckets = Array.from({ length: 24 }, (_, index) => {
    const bucketDate = new Date(startMs + index * 3600 * 1000)
    return {
      hourLabel: bucketDate.toLocaleTimeString([], { hour: 'numeric' }),
      total: 0,
      phishing: 0,
      legitimate: 0,
    }
  })

  for (const entry of entries) {
    const ts = Date.parse(entry.timestamp)
    if (Number.isNaN(ts)) continue
    const offset = Math.floor((ts - startMs) / (3600 * 1000))
    if (offset >= 0 && offset < 24) {
      buckets[offset].total += 1
      if (entry.label === 'PHISHING') {
        buckets[offset].phishing += 1
      } else {
        buckets[offset].legitimate += 1
      }
    }
  }

  return buckets
}
