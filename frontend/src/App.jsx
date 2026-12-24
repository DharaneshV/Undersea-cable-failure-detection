import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Play, Square, Download, Activity, List, Info } from 'lucide-react';
import LiveCharts     from './components/LiveCharts';
import CableGraphic   from './components/CableGraphic';
import MetricsGrid    from './components/MetricsGrid';
import FaultToast     from './components/FaultToast';
import ModelInfoPanel from './components/ModelInfoPanel';

import { API_BASE } from './api';

const tabOrder = ['monitor', 'analysis', 'history', 'model'];
const BUFFER_MAX = 200;

/* ── Severity helper ────────────────────────────────────────────────────── */
function severityOf(score) {
  if (score > 0.7)  return { label: 'Critical',  cls: 'sev-critical' };
  if (score > 0.5)  return { label: 'High',      cls: 'sev-high'     };
  if (score > 0.3)  return { label: 'Medium',    cls: 'sev-medium'   };
  if (score > 0.15) return { label: 'Low',       cls: 'sev-low'      };
  if (score > 0.05) return { label: 'Degrading', cls: 'sev-warning'  };
  return                { label: 'Normal',    cls: 'sev-low'      };
}

/* ── UI Components ───────────────────────────────────────────────────────── */
function StatusPill({ label, state }) {
  const cls = state === 'ok' ? 'status-ok' : state === 'error' ? 'status-error' : 'status-warn';
  return (
    <div className={`status-pill ${cls}`}>
      <span className="status-label">{label}:</span>
      <span className="status-value">{state.toUpperCase()}</span>
    </div>
  );
}

function ProgressBar({ current, total }) {
  const pct = total > 0 ? (current / total) * 100 : 0;
  return (
    <div className="progress-wrap">
      <div className="progress-track">
        <div className="progress-fill" style={{ width: `${pct}%` }} />
      </div>
      <span className="progress-label">
        {current.toLocaleString()} / {total.toLocaleString()} samples
      </span>
    </div>
  );
}

/* ── Live UTC Clock with bioluminescent glow ─────────────────────────────── */
function LiveClock() {
  const [time, setTime] = useState('');
  useEffect(() => {
    const tick = () => {
      const d = new Date();
      const pad = n => String(n).padStart(2, '0');
      setTime(
        `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())} UTC`
      );
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);
  return <div className="hero-clock" aria-live="polite" aria-atomic="true">{time}</div>;
}




/* ── CSV Export ──────────────────────────────────────────────────────────── */
function exportCSV(faultLog, source) {
  return exportReport(faultLog, source, 'csv');
}

function exportPDF(faultLog, source) {
  return exportReport(faultLog, source, 'pdf');
}

async function exportReport(faultLog, datasetName, format) {
  try {
    const res = await fetch(`${API_BASE}/report/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fault_log: faultLog,
        metadata: { selected_dataset: datasetName },
        format
      })
    });
    if (!res.ok) throw new Error('Report generation failed');
    const { report_id } = await res.json();
    if (report_id) {
      window.dispatchEvent(new Event('report-saved'));
      const file = await fetch(API_BASE + '/report/download/' + report_id);
      if (!file.ok) throw new Error('Report download failed');
      const link = document.createElement('a');
      link.href = URL.createObjectURL(await file.blob());
      link.download = 'fault-log-' + report_id + '.' + format;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
    }
  } catch (err) {
    console.error('Failed to generate report:', err);
    alert('Failed to generate report. Check server logs.');
  }
}

/* ── Forensic Analysis Tab ──────────────────────────────────────────────── */
function ForensicAnalysisTab({ faultLog, datasetName, cableLength, onExport }) {
  if (faultLog.length === 0) {
    return (
      <div className="panel forensic-card">
        <div className="empty-log">No forensic data available. Start a stream to generate analysis.</div>
      </div>
    );
  }

  const latest = faultLog[0];
  const distM = latest.estimated_distance_m;
  const distA = distM;
  const distB = distM == null || cableLength == null ? null : cableLength - distM;
  const severityStr = latest.severity?.toUpperCase() || "UNKNOWN";
  
  return (
    <div className="panel forensic-card" style={{ marginTop: '20px' }}>
      <div className="forensic-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Activity size={20} color="var(--bio)" />
          Forensic Incident Report
        </div>
        <button className="glass-btn" onClick={onExport} style={{ fontSize: '12px', padding: '6px 12px' }}>
          <Download size={14} style={{ marginRight: '6px' }} />
          Export PDF
        </button>
      </div>
      <div className="forensic-body">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '20px', marginBottom: '24px' }}>
          <div style={{ background: 'var(--depth-2)', padding: '16px', borderRadius: '12px' }}>
            <strong style={{ color: 'var(--txt)', fontSize: '12px', textTransform: 'uppercase', letterSpacing: '1px' }}>Incident Timeline</strong><br/><br/>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
              <span style={{ color: 'var(--txt-muted)' }}>First Detected:</span> <span>{faultLog[faultLog.length-1]?.timestamp || '—'}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--txt-muted)' }}>Last Recorded:</span> <span>{latest.timestamp || '—'}</span>
            </div>
          </div>
          <div style={{ background: 'var(--depth-2)', padding: '16px', borderRadius: '12px' }}>
            <strong style={{ color: 'var(--txt)', fontSize: '12px', textTransform: 'uppercase', letterSpacing: '1px' }}>Location source - {latest.location_source}</strong><br/><br/>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
              <span style={{ color: 'var(--txt-muted)' }}>Distance from Station A:</span> <span>{distA == null ? 'Unavailable' : (distA / 1000).toFixed(2) + ' km'}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--txt-muted)' }}>Distance from Station B:</span> <span>{distB == null ? 'Unavailable' : (distB / 1000).toFixed(2) + ' km'}</span>
            </div>
          </div>
        </div>
        
        <p style={{ marginBottom: '24px', lineHeight: '1.8' }}>
          <strong>Incident diagnosis:</strong> The system identified a
          <span className={`sev-badge sev-${severityStr.toLowerCase()}`} style={{margin: '0 10px'}}>
            {latest.fault_type?.replace(/_/g, ' ')}
          </span> 
          with an anomaly score of <strong>{latest.anomaly_score?.toFixed(4)}</strong>.
          Detection evidence: <strong>{latest.xai_text}</strong>.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '20px' }}>
          <div style={{ borderLeft: `3px solid ${severityStr === 'CRITICAL' ? 'var(--danger)' : severityStr === 'HIGH' ? '#ff7b92' : 'var(--warn)'}`, padding: '12px 16px', background: 'rgba(255, 255, 255, 0.5)', borderRadius: '0 8px 8px 0' }}>
            <strong style={{ color: 'var(--txt)' }}>Risk Assessment</strong><br/>
            Replay severity is based on the anomaly score.
          </div>
          <div style={{ borderLeft: '3px solid var(--bio)', padding: '12px 16px', background: 'rgba(255, 255, 255, 0.5)', borderRadius: '0 8px 8px 0' }}>
            <strong style={{ color: 'var(--txt)' }}>Recommended Action</strong><br/>
            Verify this replay event against the original telemetry and fault log.
          </div>
        </div>
      </div>
      <div className="stat-pill-group" style={{ marginTop: '24px', paddingTop: '16px', borderTop: '1px solid var(--glass-border)' }}>
        <div className="stat-pill">Domain: {datasetName}</div>
        <div className="stat-pill">Severity: {severityStr}</div>
      </div>
    </div>
  );
}

/* ── Fault History Tab (full page) ──────────────────────────────────────── */
function SavedReports() {
  const [reports, setReports] = useState([]);
  useEffect(() => {
    const refresh = () => fetch(API_BASE + '/reports')
      .then(response => response.ok ? response.json() : [])
      .then(setReports).catch(console.error);
    refresh();
    window.addEventListener('report-saved', refresh);
    return () => window.removeEventListener('report-saved', refresh);
  }, []);
  if (!reports.length) return null;
  return (
    <section className="panel" style={{ marginTop: 16 }}>
      <div className="panel-hdr"><div className="panel-hdr-left">Saved reports</div></div>
      <div style={{ maxHeight: 280, overflowY: 'auto' }}>
        {reports.map(report => (
          <a key={report.id} className="fault-log-row" style={{ display: 'flex', justifyContent: 'space-between' }}
            href={API_BASE + '/report/download/' + report.id} target="_blank" rel="noreferrer">
            <span>{new Date(report.created).toLocaleString()}</span>
            <span>{report.source}</span><strong>{report.format.toUpperCase()}</strong>
          </a>
        ))}
      </div>
    </section>
  );
}

function FaultHistoryTab({ faultLog, selectedDS }) {
  if (faultLog.length === 0) {
    return (
      <div className="panel">
        <div className="empty-log">No faults recorded — system running nominally.</div>
      </div>
    );
  }
  return (
    <div className="panel">
      <div className="panel-hdr">
        <div className="panel-hdr-left">Detected Fault Log ({faultLog.length})</div>
        <div className="panel-hdr-right" style={{ display: 'flex', gap: '8px' }}>
          <button
            className="export-btn"
            onClick={() => exportCSV(faultLog, selectedDS)}
            disabled={faultLog.length === 0}
          >
            <Download size={12} aria-hidden="true" /> CSV
          </button>
          <button
            className="export-btn"
            style={{ borderColor: 'var(--bio)' }}
            onClick={() => exportPDF(faultLog, selectedDS)}
            disabled={faultLog.length === 0}
          >
            <Download size={12} aria-hidden="true" /> PDF Report
          </button>
        </div>
      </div>
      <div className="fault-log-header">
        <span>Time</span><span>Type</span><span>Severity</span><span>{selectedDS.startsWith('live:') ? 'Status' : 'Log (m)'}</span>
      </div>
      <div style={{maxHeight: '600px', overflowY: 'auto'}}>
        {faultLog.map((f, idx) => {
          const fs = severityOf(f.anomaly_score);
          return (
            <div key={idx} className="fault-log-row">
              <span className="log-time">
                {f.timestamp ? (f.timestamp.includes('T') ? f.timestamp.split('T')[1] : f.timestamp.split(' ')[1])?.slice(0, 8) : '—'}
              </span>
              <span className="log-type">{(f.fault_type ?? '').replace(/_/g, ' ')}</span>
              <span><span className={`sev-badge ${fs.cls}`}>{f.severity || fs.label}</span></span>
              <span className="log-dist">{f.status ?? f.estimated_distance_m ?? 'Unknown'}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ── Main App ────────────────────────────────────────────────────────────── */
export default function App() {
  const [cables, setCables] = useState([]);
  const [datasets,   setDatasets]   = useState([]);
  const [routes, setRoutes] = useState({});
  const [selectedDS, setSelectedDS] = useState('');
  const [speed,      setSpeed]      = useState('2×');
  const [wsStatus,   setWsStatus]   = useState('disconnected');
  const [apiStatus,  setApiStatus]  = useState('checking');
  const [dataBuffer, setDataBuffer] = useState([]);
  const [latestData, setLatestData] = useState(null);
  const [prevData,   setPrevData]   = useState(null);
  const [faultLog,   setFaultLog]   = useState([]);
  const [progress,   setProgress]   = useState({ current: 0, total: 0 });
  const [toasts,     setToasts]     = useState([]);
  const [activeTab,  setActiveTab]  = useState('monitor');

  const wsRef = useRef(null);
  const live = selectedDS.startsWith('live:');
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!live) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [live]);
  const stale = live && latestData && now - Date.parse(latestData.timestamp) > 30000;
  useEffect(() => {
    const refresh = () => fetch(API_BASE + '/live')
      .then(response => response.json())
      .then(data => setCables(data.cables || []))
      .catch(console.error);
    refresh();
    const interval = setInterval(refresh, 10000);
    return () => clearInterval(interval);
  }, []);

  /* ── Tab Bar Keyboard Navigation ─────────────────────────────────────── */
  useEffect(() => {
    const bar = document.querySelector('[role="tablist"]');
    if (!bar) return;
    const handler = (e) => {
      const current = tabOrder.indexOf(activeTab);
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveTab(tabOrder[(current + 1) % tabOrder.length]);
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveTab(tabOrder[(current - 1 + tabOrder.length) % tabOrder.length]);
      } else if (e.key === 'Home') {
        e.preventDefault(); setActiveTab(tabOrder[0]);
      } else if (e.key === 'End') {
        e.preventDefault(); setActiveTab(tabOrder[tabOrder.length - 1]);
      }
    };
    bar.addEventListener('keydown', handler);
    return () => bar.removeEventListener('keydown', handler);
  }, [activeTab]);

  /* ── API health check + datasets ──────────────────────────────────────── */
  useEffect(() => {
    fetch(`${API_BASE}/status`)
      .then(r => r.json())
      .then(data => setApiStatus(data.status === 'online' ? 'ok' : 'error'))
      .catch(() => setApiStatus('error'));

    fetch(`${API_BASE}/datasets`)
      .then(r => r.json())
      .then(d => {
        if (d.datasets?.length) {
          setRoutes(d.routes ?? {});
          setDatasets(d.datasets);
          const preferred = d.datasets.includes('showcase_electrical_3min.csv')
            ? 'showcase_electrical_3min.csv' : d.datasets[0];
          setSelectedDS(current => current || preferred);
        }
      })
      .catch(console.error);
  }, []);

  /* ── Toast management ─────────────────────────────────────────────────── */
  const pushToast = useCallback((fault) => {
    const id = Date.now() + Math.random(); // Ensure unique ID even for same ms
    setToasts(prev => {
      const next = [...prev, { id, fault }];
      return next.slice(-3); // Keep only the latest 3 toasts
    });
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4200);
  }, []);

  const dismissToast = useCallback((id) => {
    setToasts(prev => prev.filter(t => t.id !== id));
  }, []);

  /* ── WebSocket stream ─────────────────────────────────────────────────── */
  const startStream = () => {
    if (wsRef.current) wsRef.current.close();
    setDataBuffer([]);
    setLatestData(null);
    setPrevData(null);
    setFaultLog([]);
    setProgress({ current: 0, total: 0 });
    setToasts([]);
    setWsStatus('connecting');

    const path = live ? '/ws/live/' + selectedDS.slice(5)
      : '/ws/stream?' + new URLSearchParams({ dataset: selectedDS, speed });
    const ws = new WebSocket(API_BASE.replace(/^http/, 'ws') + path);
    ws.onopen = () => {
      if (wsRef.current === ws) setWsStatus('live');
    };

    ws.onmessage = (event) => {
      if (wsRef.current !== ws) return;
      const data = JSON.parse(event.data);
      if (data.snapshot) {
        const { readings, incidents } = data.snapshot;
        setDataBuffer(readings);
        setLatestData(readings.at(-1) ?? null);
        setPrevData(readings.at(-2) ?? null);
        setFaultLog(incidents);
        return;
      }
      if (data.done || data.error) {
        setWsStatus(data.error ? 'error' : 'connected');
        ws.close();
        return;
      }

      setLatestData(prev => { setPrevData(prev); return data; });
      setProgress({ current: data.index, total: data.total });

      setDataBuffer(prev => {
        const next = [...prev, data];
        return next.length > BUFFER_MAX ? next.slice(next.length - BUFFER_MAX) : next;
      });

      if (data.closed_fault) {
        const closed = data.closed_fault;
        setFaultLog(prev => prev.map(f => f._idx === closed._idx ? closed : f));
      }
      if (data.new_fault) {
        setFaultLog(prev => [data.new_fault, ...prev]);
        pushToast(data.new_fault);
      } else if (data.updated_fault) {
        const revision = data.updated_fault;
        setFaultLog(prev => prev.map(f => f._idx === revision._idx ? revision : f));
        setToasts(prev => prev.map(t => t.fault._idx === revision._idx ? { ...t, fault: revision } : t));
      }
    };

    ws.onerror = () => { if (wsRef.current === ws) setWsStatus('error'); };
    ws.onclose = () => {
      if (wsRef.current !== ws) return;
      setWsStatus(prev => prev === 'live' ? 'connected' : prev);
    };
    wsRef.current = ws;
  };

  const stopStream = () => {
    wsRef.current?.close();
    wsRef.current = null;
    setWsStatus('connected');
  };

  /* cleanup on unmount */
  useEffect(() => () => wsRef.current?.close(), []);

  /* ── Derived state ───────────────────────────────────────────────────── */
  const isPlaying = wsStatus === 'live' || wsStatus === 'connecting';
  const cableLength = latestData?.cable_length ?? routes[selectedDS]?.length_m;
  const lengthSource = latestData?.cable_length_source ?? routes[selectedDS]?.source;
  const sev     = latestData ? severityOf(latestData.anomaly_score) : null;
  const dotCls  = wsStatus === 'live'  ? 'green'
                : wsStatus === 'error' ? 'red' : 'yellow';

  /* ── Render ──────────────────────────────────────────────────────────── */
  return (
    <div className="app-shell">

      {/* ── Toast Container ─────────────────────────────────────────────── */}
      <div className="toast-container">
        {toasts.map(t => (
          <FaultToast key={t.id} fault={t.fault} onDismiss={() => dismissToast(t.id)} />
        ))}
      </div>

      {/* ── Header ──────────────────────────────────────────────────────── */}
      <header className="glass-card header" role="banner">
        <div className="header-left">
          {/* Sonar icon — CSS handles the ring animations */}
          <div className="header-icon">
            <svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none">
              <circle cx="12" cy="12" r="3" fill="var(--bio)" />
              <path d="M12 2a10 10 0 0 1 0 20" stroke="var(--bio)"   strokeWidth="1.5" strokeLinecap="round" fill="none" opacity="0.6" />
              <path d="M12 6a6 6 0 0 1 0 12"   stroke="var(--ocean)" strokeWidth="1.5" strokeLinecap="round" fill="none" opacity="0.5" />
            </svg>
          </div>
          <div>
            <div className="header-title">Undersea Cable Monitor</div>
            <div className="header-sub">Live monitoring and telemetry replay</div>
          </div>
        </div>

        <div className="header-right">
          <LiveClock />
          <StatusPill label="API"    state={apiStatus} />
          <StatusPill
            label={wsStatus.toUpperCase()}
            state={wsStatus === 'live' ? 'ok' : wsStatus === 'error' ? 'error' : 'warn'}
          />
          <div className="control-panel">
            <select
              id="dataset-select"
              className="control-select"
              disabled={isPlaying}
              value={selectedDS}
              onChange={e => {
                wsRef.current?.close();
                wsRef.current = null;
                setSelectedDS(e.target.value);
                setDataBuffer([]);
                setPrevData(null);
                setFaultLog([]);
                setLatestData(null);
                setProgress({ current: 0, total: 0 });
                setToasts([]);
              }}
            >
              <optgroup label="Live monitoring">
                {[...new Set(['cable-1', ...cables])].map(id =>
                  <option key={id} value={'live:' + id}>Live / {id}</option>)}
              </optgroup>
              {datasets.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
            <select
              hidden={live}
              id="speed-select"
              className="control-select"
              value={speed}
              onChange={e => setSpeed(e.target.value)}
            >
              {['0.25×', '0.5×', '1×', '2×', '5×', 'Max'].map(s =>
                <option key={s} value={s}>{s}</option>
              )}
            </select>
            {isPlaying ? (
              <button id="stop-btn" className="btn-danger" onClick={stopStream}>
                <Square size={12} aria-hidden="true" /> Stop
              </button>
            ) : (
              <button id="start-btn" className="btn-primary" onClick={startStream}>
                <Play size={12} aria-hidden="true" /> {live ? 'Monitor' : 'Start Stream'}
              </button>
            )}
            <button
              id="csv-export-btn"
              className="export-btn"
              onClick={() => exportCSV(faultLog, selectedDS)}
              disabled={faultLog.length === 0}
              title="Export fault log as CSV"
            >
              <Download size={12} aria-hidden="true" /> CSV
            </button>
            <button
              id="pdf-export-btn"
              className="export-btn"
              style={{ borderColor: 'var(--bio)' }}
              onClick={() => exportPDF(faultLog, selectedDS)}
              disabled={faultLog.length === 0}
              title="Export forensic PDF report"
            >
              <Download size={12} aria-hidden="true" /> PDF
            </button>
          </div>
        </div>
      </header>

      {/* ── Progress Bar + Samples Counter ─────────────────────────────── */}
      {!live && (isPlaying || progress.current > 0) && (
        <ProgressBar current={progress.current} total={progress.total} />
      )}

      {/* ── Stable Status Indicator ─────────────────────────────────────── */}
      <div className="status-indicator-panel glass-card">
        <div className="status-indicator-content">
          <div className={`status-dot ${!latestData || stale || latestData.warming_up ? '' : latestData.is_fault ? 'red' : latestData.is_warning ? 'yellow' : 'green'}`}
               style={{ width: 12, height: 12, display: 'inline-block', marginRight: '10px' }} />
          <span className="status-indicator-text" style={{ fontSize: '14px', fontWeight: '700', letterSpacing: '0.02em' }}>
            {!latestData ? 'Waiting for readings'
              : live && !isPlaying ? 'Monitoring paused'
              : stale ? 'No recent telemetry'
              : latestData.warming_up ? 'Collecting history / ' + latestData.warming_up + ' readings remaining'
              : latestData.is_fault ? 'Fault Active'
              : latestData.is_warning ? 'Warning: Degrading Signal' : 'Cable Operating Normally'}
          </span>
        </div>
        {latestData?.power_limit_dbm != null && (
          <span>Optical power rule - two readings below {latestData.power_limit_dbm.toFixed(1)} dBm</span>
        )}
        {latestData?.is_fault && sev && (
          <div className={`sev-badge ${sev.cls}`}>{sev.label}</div>
        )}
      </div>

      {/* ── Metrics ─────────────────────────────────────────────────────── */}
      {(latestData || isPlaying) && <MetricsGrid data={latestData} prevData={prevData} />}

      {/* ── Tab Bar ─────────────────────────────────────────────────────── */}
      <div className="tab-bar" role="tablist">
        <button
          id="tab-monitor"
          role="tab"
          aria-selected={activeTab === 'monitor'}
          tabIndex={activeTab === 'monitor' ? 0 : -1}
          className={`tab-btn ${activeTab === 'monitor' ? 'active' : ''}`}
          onClick={() => setActiveTab('monitor')}
        >
          <Activity size={12} style={{ marginRight: 6, verticalAlign: -2 }} aria-hidden="true" />
          Live Monitor
        </button>
        <button
          id="tab-analysis"
          role="tab"
          aria-selected={activeTab === 'analysis'}
          tabIndex={activeTab === 'analysis' ? 0 : -1}
          className={`tab-btn ${activeTab === 'analysis' ? 'active' : ''}`}
          onClick={() => setActiveTab('analysis')}
        >
          <Download size={12} style={{ marginRight: 6, verticalAlign: -2 }} aria-hidden="true" />
          Forensic Analysis
        </button>
        <button
          id="tab-history"
          role="tab"
          aria-selected={activeTab === 'history'}
          tabIndex={activeTab === 'history' ? 0 : -1}
          className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          <List size={12} style={{ marginRight: 6, verticalAlign: -2 }} aria-hidden="true" />
          Fault History {faultLog.length > 0 && `(${faultLog.length})`}
        </button>
        <button
          id="tab-model"
          role="tab"
          aria-selected={activeTab === 'model'}
          tabIndex={activeTab === 'model' ? 0 : -1}
          className={`tab-btn ${activeTab === 'model' ? 'active' : ''}`}
          onClick={() => setActiveTab('model')}
        >
          <Info size={12} style={{ marginRight: 6, verticalAlign: -2 }} aria-hidden="true" />
          Model Info
        </button>
      </div>

      {/* ── Tab Content ─────────────────────────────────────────────── */}
      <main id="main-content">
        {activeTab === 'monitor' && (
          <div className="main-grid">
            <div className="left-col">

              {/* Cable route panel */}
              <CableGraphic faults={faultLog} cableLength={cableLength} source={lengthSource}
                            dataset={selectedDS} playing={wsStatus === 'live'} />

              {/* Telemetry + anomaly charts */}
              {(isPlaying || latestData) && <div className="panel">
                <div className="panel-hdr">
                  <div className="panel-hdr-left">Live Telemetry &amp; Anomaly Score</div>
                </div>
                <LiveCharts data={dataBuffer} threshold={latestData?.threshold} />
              </div>}
            </div>

            {/* Right sidebar — fault log */}
            <div className="right-col" style={{ position: 'relative' }}>
              <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, display: 'flex', flexDirection: 'column' }}>
                <div className="panel" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
                  <div className="panel-hdr">
                    <div className="panel-hdr-left">Fault Log ({faultLog.length})</div>
                    <div className="panel-hdr-right" style={{ display: 'flex', gap: '4px' }}>
                      <button
                        className="export-btn"
                        onClick={() => exportCSV(faultLog, selectedDS)}
                        disabled={faultLog.length === 0}
                      >
                        <Download size={11} aria-hidden="true" /> CSV
                      </button>
                      <button
                        className="export-btn"
                        style={{ borderColor: 'var(--bio)' }}
                        onClick={() => exportPDF(faultLog, selectedDS)}
                        disabled={faultLog.length === 0}
                      >
                        <Download size={11} aria-hidden="true" /> PDF
                      </button>
                    </div>
                  </div>
                  <div className="fault-log-header">
                    <span>Time</span><span>Type</span><span>Sev.</span><span>Log dist.</span>
                  </div>
                  {faultLog.length === 0 ? (
                  <div className="empty-log">{latestData ? 'No faults logged.' : 'Waiting for readings'}</div>
                ) : (
                  <div className="fault-log-scroll" style={{ flex: 1, minHeight: '200px' }}>
                    {faultLog.slice(0, 100).map((f, idx) => {
                      const fs = severityOf(f.anomaly_score);
                      const distM = f.estimated_distance_m;
                      const distLabel = distM == null ? 'Unknown' : distM > 1000
                        ? `${(distM / 1000).toFixed(1)} km`
                        : `${distM.toFixed(0)} m`;
                      return (
                        <div key={idx} className="fault-log-row">
                          <span className="log-time">
                            {f.timestamp ? (f.timestamp.includes('T') ? f.timestamp.split('T')[1] : f.timestamp.split(' ')[1])?.slice(0, 8) : '—'}
                          </span>
                          <span className="log-type">{(f.fault_type ?? '').replace(/_/g, ' ')}</span>
                          <span><span className={`sev-badge ${fs.cls}`}>{f.severity || fs.label}</span></span>
                          <span className="log-dist">{distLabel}</span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
              </div>
            </div>
          </div>
      )}

      {/* ── Analysis Tab ────────────────────────────────────────────────── */}
      {activeTab === 'analysis' && (
        <ForensicAnalysisTab 
          faultLog={faultLog} 
          datasetName={selectedDS} 
          cableLength={cableLength}
          onExport={() => exportPDF(faultLog, selectedDS)}
        />
      )}

      {/* ── Fault History Tab ────────────────────────────────────────────── */}
      {activeTab === 'history' && (
        <>
          <FaultHistoryTab faultLog={faultLog} selectedDS={selectedDS} />
          <SavedReports />
        </>
      )}

      {/* ── Model Info Tab ───────────────────────────────────────────────── */}
      {activeTab === 'model' && (
        <div className="panel">
          <div className="panel-hdr">
            <div className="panel-hdr-left">Model Architecture &amp; Performance</div>
          </div>
          <ModelInfoPanel />
        </div>
      )}
      </main>

      {/* ── Connection Status Pill (fixed bottom-right) ──────────────────── */}
      <div className="connection-status">
        <div className={`dot ${dotCls}`} />
        {wsStatus}
      </div>
    </div>
  );
}
