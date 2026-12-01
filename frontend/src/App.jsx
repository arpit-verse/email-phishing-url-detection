import { useState } from 'react'
import {
  buildHourlyBuckets,
  clearScanHistoryStorage,
  createScanEntry,
  isValidPrediction,
  loadScanHistory,
  saveScanHistory,
} from './scanStorage.js'

const navItems = [
  { id: 'overview', label: 'Overview', icon: '◫' },
  { id: 'email', label: 'Email Analysis', icon: '✉' },
  { id: 'url', label: 'URL Analysis', icon: '↗' },
  { id: 'history', label: 'Scan History', icon: '◷' },
  { id: 'settings', label: 'Settings', icon: '⚙' },
]

const configuredApiBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()
const API_BASE_URL = (configuredApiBaseUrl || 'http://127.0.0.1:8000').replace(/\/+$/, '')

function formatProbability(value) {
  return `${(value * 100).toFixed(1)}%`
}

function requestErrorMessage(status, kind) {
  if (status === 422) {
    return kind === 'email'
      ? 'The email text could not be analyzed. Check that it contains usable content and try again.'
      : 'The URL is not valid. Check its format and try again.'
  }
  if (status === 503) return 'The analysis model is temporarily unavailable. Please try again later.'
  return 'The analysis request could not be completed. Please try again.'
}

function LocalScopeNotice() {
  return (
    <div className="demo-notice" role="note">
      <span className="notice-icon">i</span>
      <span>
        <strong>Browser-local history</strong> · Statistics, charts, and scan records reflect only successful analyses saved in this browser&apos;s localStorage, not global system activity. Raw email text and full URLs are never stored.
      </span>
    </div>
  )
}

function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </div>
  )
}

function StatusPill({ tone, children }) {
  return (
    <span className={`status-pill ${tone}`}>
      <span className="status-dot" />
      {children}
    </span>
  )
}

function ActivityChart({ entries, onNavigate }) {
  const buckets = buildHourlyBuckets(entries)
  const totalInWindow = buckets.reduce((sum, bucket) => sum + bucket.total, 0)
  const maxBucket = Math.max(...buckets.map((bucket) => bucket.total), 1)

  if (totalInWindow === 0) {
    return (
      <div className="chart-empty">
        <p>No scans recorded in the last 24 hours.</p>
        <div className="empty-actions">
          <button className="button button-secondary" onClick={() => onNavigate('email')}>
            Analyze email
          </button>
          <button className="button button-secondary" onClick={() => onNavigate('url')}>
            Analyze URL
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="chart-wrap" aria-label="Hourly scan activity over the last 24 hours from local history">
      <div className="chart-bars">
        {buckets.map((bucket, index) => {
          const heightPct = bucket.total === 0 ? 0 : Math.max(10, Math.round((bucket.total / maxBucket) * 100))
          const barClass = bucket.total === 0 ? 'bar empty-bar' : bucket.phishing > 0 ? 'bar threat-bar' : 'bar'
          return (
            <span
              key={index}
              style={{ height: `${bucket.total === 0 ? 4 : heightPct}%` }}
              className={barClass}
              title={`${bucket.hourLabel}: ${bucket.total} scan(s) (${bucket.phishing} phishing, ${bucket.legitimate} legitimate)`}
            />
          )
        })}
      </div>
      <div className="chart-axis">
        <span>{buckets[0]?.hourLabel}</span>
        <span>{buckets[6]?.hourLabel}</span>
        <span>{buckets[12]?.hourLabel}</span>
        <span>{buckets[18]?.hourLabel}</span>
        <span>Now</span>
      </div>
    </div>
  )
}

function RecentScans({ rows, onViewAll, onNavigate }) {
  return (
    <section className="panel recent-panel">
      <div className="panel-heading">
        <div>
          <h2>
            Recent scans <span className="live-tag">LOCAL HISTORY</span>
          </h2>
          <p>Latest metadata-only predictions saved in this browser</p>
        </div>
        {rows.length > 0 && (
          <button className="text-button" onClick={onViewAll}>
            View all <span>→</span>
          </button>
        )}
      </div>
      {rows.length === 0 ? (
        <div className="empty-state compact-empty">
          <h3>No scans recorded yet</h3>
          <p>Run an email or URL analysis to populate your local scan history.</p>
          <div className="empty-actions">
            <button className="button button-primary" onClick={() => onNavigate('email')}>
              Analyze email
            </button>
            <button className="button button-secondary" onClick={() => onNavigate('url')}>
              Analyze URL
            </button>
          </div>
        </div>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>SCAN TYPE</th>
                <th>TIME</th>
                <th>PREDICTION</th>
                <th>PHISHING</th>
                <th>LEGITIMATE</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((scan, index) => (
                <tr key={scan.id || `${scan.timestamp}-${index}`}>
                  <td>
                    <div className="target-cell">
                      <span className={`scan-icon ${scan.scanType === 'Email' ? 'mail-icon' : 'link-icon'}`}>
                        {scan.scanType === 'Email' ? '✉' : '↗'}
                      </span>
                      <span className="target-text">{scan.scanType} analysis</span>
                    </div>
                  </td>
                  <td>{new Date(scan.timestamp).toLocaleString()}</td>
                  <td>
                    <StatusPill tone={scan.label === 'PHISHING' ? 'threat' : 'clean'}>
                      {scan.label}
                    </StatusPill>
                  </td>
                  <td>{formatProbability(scan.phishing_probability)}</td>
                  <td>{formatProbability(scan.legitimate_probability)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

function Overview({ entries, onNavigate }) {
  const totalScans = entries.length
  const threatsDetected = entries.filter((entry) => entry.label === 'PHISHING').length
  const cleanResults = entries.filter((entry) => entry.label === 'LEGITIMATE').length
  const emailChecks = entries.filter((entry) => entry.scanType === 'Email').length
  const urlChecks = entries.filter((entry) => entry.scanType === 'URL').length

  const cleanRate = totalScans > 0 ? Math.round((cleanResults / totalScans) * 100) : null
  const threatRate = totalScans > 0 ? ((threatsDetected / totalScans) * 100).toFixed(1) : null
  const cleanRatePrecise = totalScans > 0 ? ((cleanResults / totalScans) * 100).toFixed(1) : null

  const ringStyle =
    cleanRate === null
      ? { background: '#1e3041' }
      : { background: `conic-gradient(#48d2c3 0 ${cleanRate}%, #1e3041 ${cleanRate}% 100%)` }

  return (
    <>
      <SectionHeading
        eyebrow="Local session overview"
        title="Sentinel Overview"
        description="Summary of real email and URL predictions stored locally in this browser."
        action={
          <button className="button button-primary" onClick={() => onNavigate('email')}>
            <span>＋</span> New analysis
          </button>
        }
      />
      <LocalScopeNotice />
      <div className="metric-grid">
        <article className="metric-card">
          <div className="metric-top">
            <span>Total scans</span>
            <span className="metric-icon cyan-icon">⌁</span>
          </div>
          <div className="metric-value">{totalScans}</div>
          <div className="metric-foot">
            <span>{totalScans === 0 ? 'No local scans yet' : `${emailChecks} email · ${urlChecks} URL`}</span>
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-top">
            <span>Threats detected</span>
            <span className="metric-icon red-icon">⌑</span>
          </div>
          <div className="metric-value">{threatsDetected}</div>
          <div className="metric-foot">
            {threatRate !== null ? (
              <>
                <span className="trend trend-red">{threatRate}%</span>
                <span>classified phishing</span>
              </>
            ) : (
              <span>No scans recorded yet</span>
            )}
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-top">
            <span>Clean results</span>
            <span className="metric-icon green-icon">✓</span>
          </div>
          <div className="metric-value">{cleanResults}</div>
          <div className="metric-foot">
            {cleanRatePrecise !== null ? (
              <>
                <span className="trend">{cleanRatePrecise}%</span>
                <span>classified legitimate</span>
              </>
            ) : (
              <span>No scans recorded yet</span>
            )}
          </div>
        </article>
      </div>
      <div className="dashboard-grid">
        <section className="panel activity-panel">
          <div className="panel-heading">
            <div>
              <h2>Scan activity</h2>
              <p>Hourly count of local predictions over the last 24 hours</p>
            </div>
            <span className="range-select">Last 24 hours</span>
          </div>
          <ActivityChart entries={entries} onNavigate={onNavigate} />
          <div className="chart-legend">
            <span>
              <i className="legend-swatch" /> Local scans
            </span>
            <span className="legend-caption">Timestamps from this browser</span>
          </div>
        </section>
        <section className="panel posture-panel">
          <div className="panel-heading">
            <div>
              <h2>Clean-result rate</h2>
              <p>Legitimate share of local scans</p>
            </div>
          </div>
          <div className="posture-score">
            <div className="score-ring" style={ringStyle}>
              <div>
                <strong>{cleanRate !== null ? `${cleanRate}%` : '—'}</strong>
              </div>
            </div>
            <div>
              <strong className="posture-label">
                {cleanRate !== null ? `${cleanResults} of ${totalScans} clean` : 'No scans yet'}
              </strong>
              <p>
                {cleanRate !== null
                  ? 'Based only on local scan results, not an overall security score.'
                  : 'Run an email or URL scan to compute your local clean-result rate.'}
              </p>
            </div>
          </div>
          <div className="posture-divider" />
          <div className="posture-row">
            <span>
              <i className="mini-dot dot-cyan" /> Email checks
            </span>
            <strong>{emailChecks}</strong>
          </div>
          <div className="posture-row">
            <span>
              <i className="mini-dot dot-purple" /> URL checks
            </span>
            <strong>{urlChecks}</strong>
          </div>
        </section>
      </div>
      <RecentScans rows={entries.slice(0, 5)} onViewAll={() => onNavigate('history')} onNavigate={onNavigate} />
    </>
  )
}

function AnalysisPage({ kind, onPrediction }) {
  const isEmail = kind === 'email'
  const [value, setValue] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const title = isEmail ? 'Email Analysis' : 'URL Analysis'

  async function submit(event) {
    event.preventDefault()
    if (!value.trim() || isLoading) return

    setResult(null)
    setError('')
    setIsLoading(true)
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/analysis/${kind}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(isEmail ? { text: value } : { url: value }),
      })

      if (!response.ok) {
        setError(requestErrorMessage(response.status, kind))
        return
      }

      let responseData
      try {
        responseData = await response.json()
      } catch {
        setError('The analysis service returned an unreadable response. Please try again.')
        return
      }

      if (!isValidPrediction(responseData)) {
        setError('The analysis service returned an unexpected result. Please try again.')
        return
      }
      setResult(responseData)
      onPrediction(createScanEntry(isEmail ? 'Email' : 'URL', responseData))
    } catch {
      setError('Could not reach the analysis API. Check your connection and try again.')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <>
      <SectionHeading
        eyebrow="Analysis workspace"
        title={title}
        description={
          isEmail
            ? 'Analyze email text with the phishing detection model.'
            : 'Analyze a URL with the phishing detection model.'
        }
      />
      <div className="analysis-layout">
        <section className="panel form-panel">
          <div className="panel-heading">
            <div>
              <h2>{isEmail ? 'Email content' : 'Website address'}</h2>
              <p>
                {isEmail
                  ? 'Paste email text for a model prediction.'
                  : 'Enter an HTTP or HTTPS address for a model prediction.'}
              </p>
            </div>
            <span className="input-type-icon">{isEmail ? '✉' : '↗'}</span>
          </div>
          <form onSubmit={submit} aria-busy={isLoading}>
            <label htmlFor="analysis-input">{isEmail ? 'Email text' : 'URL'}</label>
            {isEmail ? (
              <textarea
                id="analysis-input"
                value={value}
                onChange={(event) => {
                  setValue(event.target.value)
                  setResult(null)
                  setError('')
                }}
                placeholder="Paste email text here…"
                rows="9"
                disabled={isLoading}
              />
            ) : (
              <input
                id="analysis-input"
                type="text"
                inputMode="url"
                value={value}
                onChange={(event) => {
                  setValue(event.target.value)
                  setResult(null)
                  setError('')
                }}
                placeholder="https://example.com/page"
                disabled={isLoading}
              />
            )}
            <div className="input-hint">
              {isEmail
                ? 'Text is sent to the analysis API and is never saved in browser history.'
                : 'The API analyzes URL features only; submitted URLs are never visited or saved in browser history.'}
            </div>
            <button className="button button-primary submit-button" type="submit" disabled={!value.trim() || isLoading}>
              {isLoading ? (
                <>
                  <span className="loading-spinner" aria-hidden="true" /> Analyzing…
                </>
              ) : (
                <>
                  {isEmail ? 'Analyze email' : 'Analyze URL'} <span>→</span>
                </>
              )}
            </button>
          </form>
        </section>
        <section className="panel result-panel">
          <div className="panel-heading">
            <div>
              <h2>Analysis result</h2>
              <p>Model API</p>
            </div>
            <span className="live-tag">MODEL API</span>
          </div>
          {isLoading ? (
            <div className="empty-state loading-state" role="status" aria-live="polite">
              <span className="loading-spinner large-spinner" aria-hidden="true" />
              <h3>Analyzing {isEmail ? 'email' : 'URL'}…</h3>
              <p>Waiting for the model response.</p>
            </div>
          ) : error ? (
            <div className="result-state error-state" role="alert">
              <div className="result-symbol">!</div>
              <h3>Analysis unavailable</h3>
              <p>{error}</p>
            </div>
          ) : result ? (
            <div
              className={`result-state prediction-result ${result.label === 'PHISHING' ? 'threat-result' : 'clean-result'}`}
              aria-live="polite"
            >
              <div className="result-symbol">{result.label === 'PHISHING' ? '!' : '✓'}</div>
              <span className="result-kicker">REAL MODEL PREDICTION</span>
              <h3>{result.label}</h3>
              <p>Prediction returned by the email and URL analysis API.</p>
              <div className="probability-list">
                <div className="probability-row">
                  <span>Phishing probability</span>
                  <strong>{formatProbability(result.phishing_probability)}</strong>
                </div>
                <div className="probability-row">
                  <span>Legitimate probability</span>
                  <strong>{formatProbability(result.legitimate_probability)}</strong>
                </div>
              </div>
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-art">
                <span className="empty-ring ring-one" />
                <span className="empty-ring ring-two" />
                <span className="empty-symbol">{isEmail ? '✉' : '↗'}</span>
              </div>
              <h3>Ready to analyze</h3>
              <p>Submit {isEmail ? 'email content' : 'a website address'} to receive a prediction from the model API.</p>
            </div>
          )}
        </section>
      </div>
    </>
  )
}

function RealScanHistory({ entries, onNavigate }) {
  return (
    <section className="panel recent-panel real-history-panel">
      <div className="panel-heading">
        <div>
          <h2>
            Recorded scans <span className="live-tag">LOCAL HISTORY</span>
          </h2>
          <p>Metadata-only predictions saved in this browser; submitted emails and URLs are not stored.</p>
        </div>
      </div>
      {entries.length === 0 ? (
        <div className="empty-state compact-empty">
          <h3>No real scans yet</h3>
          <p>Successful email and URL predictions will be saved here across refreshes in this browser.</p>
          <div className="empty-actions">
            <button className="button button-primary" onClick={() => onNavigate('email')}>
              Analyze email
            </button>
            <button className="button button-secondary" onClick={() => onNavigate('url')}>
              Analyze URL
            </button>
          </div>
        </div>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>TYPE</th>
                <th>TIME</th>
                <th>PREDICTION</th>
                <th>PHISHING</th>
                <th>LEGITIMATE</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry, index) => (
                <tr key={entry.id || `${entry.timestamp}-${index}`}>
                  <td>
                    <div className="target-cell">
                      <span className={`scan-icon ${entry.scanType === 'Email' ? 'mail-icon' : 'link-icon'}`}>
                        {entry.scanType === 'Email' ? '✉' : '↗'}
                      </span>
                      <span className="target-text">{entry.scanType} analysis</span>
                    </div>
                  </td>
                  <td>{new Date(entry.timestamp).toLocaleString()}</td>
                  <td>
                    <StatusPill tone={entry.label === 'PHISHING' ? 'threat' : 'clean'}>
                      {entry.label}
                    </StatusPill>
                  </td>
                  <td>{formatProbability(entry.phishing_probability)}</td>
                  <td>{formatProbability(entry.legitimate_probability)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

function HistoryPage({ entries, onNavigate }) {
  return (
    <>
      <SectionHeading
        eyebrow="Activity"
        title="Scan History"
        description="Real predictions stored locally in this browser."
      />
      <LocalScopeNotice />
      <RealScanHistory entries={entries} onNavigate={onNavigate} />
    </>
  )
}

function SettingsPage({ entries, onClearHistory }) {
  const [healthState, setHealthState] = useState({
    loading: false,
    data: null,
    error: '',
    checkedAt: '',
  })
  const [confirmClear, setConfirmClear] = useState(false)
  const [statusMessage, setStatusMessage] = useState('')

  async function checkApiHealth() {
    setHealthState((prev) => ({ ...prev, loading: true, error: '' }))
    try {
      const response = await fetch(`${API_BASE_URL}/health`)
      const payload = await response.json()
      if (!payload || typeof payload.status !== 'string' || !payload.models) {
        throw new Error('Unexpected health response')
      }
      setHealthState({
        loading: false,
        data: payload,
        error: response.ok ? '' : 'API responded with degraded health status.',
        checkedAt: new Date().toLocaleTimeString(),
      })
    } catch {
      setHealthState({
        loading: false,
        data: null,
        error: 'Could not reach the backend /health endpoint.',
        checkedAt: new Date().toLocaleTimeString(),
      })
    }
  }

  function exportMetadataJson() {
    if (entries.length === 0) return
    const exportPayload = {
      exported_at: new Date().toISOString(),
      scope: 'browser-localStorage',
      record_count: entries.length,
      records: entries,
    }
    const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `sentinel-scan-history-${new Date().toISOString().slice(0, 10)}.json`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    URL.revokeObjectURL(url)
    setStatusMessage(`Exported ${entries.length} metadata record(s) as JSON.`)
  }

  function handleConfirmClear() {
    onClearHistory()
    setConfirmClear(false)
    setStatusMessage('Cleared local scan history from this browser.')
  }

  return (
    <>
      <SectionHeading
        eyebrow="Workspace"
        title="Settings"
        description="Inspect backend connectivity and manage browser-local scan metadata."
      />
      <LocalScopeNotice />
      <div className="settings-grid">
        <section className="panel settings-card">
          <div className="panel-heading">
            <div>
              <h2>Backend API &amp; Model Health</h2>
              <p>Live readiness check against the configured FastAPI service</p>
            </div>
            <span className="live-tag">API HEALTH</span>
          </div>
          <div className="settings-kv">
            <div className="kv-row">
              <span>Configured API URL</span>
              <code className="code-pill">{API_BASE_URL}</code>
            </div>
            <div className="kv-row">
              <span>API status</span>
              <strong>
                {healthState.data ? (
                  <StatusPill tone={healthState.data.status === 'ok' ? 'clean' : 'review'}>
                    {healthState.data.status.toUpperCase()}
                  </StatusPill>
                ) : (
                  'Not checked yet'
                )}
              </strong>
            </div>
            <div className="kv-row">
              <span>Email model</span>
              <strong>
                {healthState.data ? (
                  <StatusPill tone={healthState.data.models.email_model_loaded ? 'clean' : 'threat'}>
                    {healthState.data.models.email_model_loaded ? 'Loaded' : 'Unavailable'}
                  </StatusPill>
                ) : (
                  '—'
                )}
              </strong>
            </div>
            <div className="kv-row">
              <span>URL model</span>
              <strong>
                {healthState.data ? (
                  <StatusPill tone={healthState.data.models.url_model_loaded ? 'clean' : 'threat'}>
                    {healthState.data.models.url_model_loaded ? 'Loaded' : 'Unavailable'}
                  </StatusPill>
                ) : (
                  '—'
                )}
              </strong>
            </div>
          </div>
          {healthState.error && <p className="settings-error">{healthState.error}</p>}
          {healthState.checkedAt && !healthState.error && (
            <p className="settings-muted">Last checked at {healthState.checkedAt}.</p>
          )}
          <div className="settings-actions">
            <button
              className="button button-primary"
              type="button"
              onClick={checkApiHealth}
              disabled={healthState.loading}
            >
              {healthState.loading ? (
                <>
                  <span className="loading-spinner" aria-hidden="true" /> Checking…
                </>
              ) : (
                'Check API health'
              )}
            </button>
          </div>
        </section>

        <section className="panel settings-card">
          <div className="panel-heading">
            <div>
              <h2>Local Scan Storage</h2>
              <p>Metadata persisted in this browser&apos;s localStorage</p>
            </div>
            <span className="placeholder-chip">BROWSER STORAGE</span>
          </div>
          <div className="settings-kv">
            <div className="kv-row">
              <span>Stored local scans</span>
              <strong>{entries.length}</strong>
            </div>
            <div className="kv-row">
              <span>Stored fields</span>
              <span>Type, timestamp, label, probabilities</span>
            </div>
            <div className="kv-row">
              <span>Excluded for privacy</span>
              <span>Raw email content &amp; full URLs</span>
            </div>
          </div>
          {statusMessage && <p className="settings-muted">{statusMessage}</p>}
          <div className="settings-actions">
            <button
              className="button button-secondary"
              type="button"
              onClick={exportMetadataJson}
              disabled={entries.length === 0}
            >
              Export metadata (JSON)
            </button>
            {!confirmClear ? (
              <button
                className="button button-danger"
                type="button"
                onClick={() => {
                  setConfirmClear(true)
                  setStatusMessage('')
                }}
                disabled={entries.length === 0}
              >
                Clear scan history
              </button>
            ) : (
              <div className="confirm-group">
                <button className="button button-danger" type="button" onClick={handleConfirmClear}>
                  Confirm clear ({entries.length})
                </button>
                <button className="button button-secondary" type="button" onClick={() => setConfirmClear(false)}>
                  Cancel
                </button>
              </div>
            )}
          </div>
        </section>
      </div>
    </>
  )
}

export default function App() {
  const [activePage, setActivePage] = useState('overview')
  const [scanHistory, setScanHistory] = useState(() => loadScanHistory())
  const activeItem = navItems.find((item) => item.id === activePage)

  function recordSuccessfulScan(entry) {
    setScanHistory((currentHistory) => {
      const nextHistory = [entry, ...currentHistory]
      saveScanHistory(nextHistory)
      return nextHistory
    })
  }

  function clearHistory() {
    clearScanHistoryStorage()
    setScanHistory([])
  }

  function navigate(page) {
    setActivePage(page)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <span />
          </div>
          <div className="brand-copy">
            <strong>Sentinel</strong>
            <span>SECURITY CONSOLE</span>
          </div>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          {navItems.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${activePage === item.id ? 'active' : ''}`}
              onClick={() => navigate(item.id)}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
              {item.id === 'history' && <span className="nav-count">{scanHistory.length}</span>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="connection-card">
            <span className="connection-indicator" />
            <div>
              <strong>Analysis API</strong>
              <span>Used for email and URL scans</span>
            </div>
          </div>
          <div className="profile">
            <div className="avatar">A</div>
            <div className="profile-copy">
              <strong>Analyst</strong>
              <span>Student project</span>
            </div>
          </div>
        </div>
      </aside>
      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Console</span>
            <span className="crumb-separator">/</span>
            <strong>{activeItem?.label}</strong>
          </div>
          <div className="topbar-right">
            <span className="environment-badge">
              <i />
              {activePage === 'email' || activePage === 'url' ? 'MODEL API' : 'LOCAL HISTORY'}
            </span>
            <span className="topbar-divider" />
            <div className="top-avatar">A</div>
          </div>
        </header>
        <div className="page-content">
          {activePage === 'overview' && <Overview entries={scanHistory} onNavigate={navigate} />}
          {(activePage === 'email' || activePage === 'url') && (
            <AnalysisPage key={activePage} kind={activePage} onPrediction={recordSuccessfulScan} />
          )}
          {activePage === 'history' && <HistoryPage entries={scanHistory} onNavigate={navigate} />}
          {activePage === 'settings' && <SettingsPage entries={scanHistory} onClearHistory={clearHistory} />}
          <footer className="page-footer">
            <span>
              Sentinel Security Console <span className="footer-dot">·</span> Local browser session
            </span>
            <span>BROWSER STORAGE</span>
          </footer>
        </div>
      </main>
    </div>
  )
}
