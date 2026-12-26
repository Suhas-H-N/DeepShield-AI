import React, { useMemo, useState } from 'react';
import './History.css';

const escapeCsvCell = (value) => {
  const cell = value === null || value === undefined ? '' : String(value);
  const safeCell = /^[\t\r ]*[=+\-@]/.test(cell) ? `'${cell}` : cell;
  return `"${safeCell.replace(/"/g, '""')}"`;
};

export const buildHistoryCsv = (history) => {
  const columns = [
    'Filename',
    'Verdict',
    'Confidence',
    'Detected at',
    'Processing time (ms)',
    'Analyzed frames',
  ];
  const rows = history.slice().reverse().map((item) => [
    item.filename,
    item.is_deepfake ? 'Deepfake' : 'Authentic',
    `${(item.confidence * 100).toFixed(1)}%`,
    item.timestamp,
    item.processing_time_ms,
    item.frame_analysis?.analyzed_frames,
  ]);
  return [columns, ...rows]
    .map((row) => row.map(escapeCsvCell).join(','))
    .join('\r\n');
};

const History = ({ history, onClearHistory }) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [resultFilter, setResultFilter] = useState('all');

  const filteredHistory = useMemo(() => {
    const normalizedSearch = searchTerm.trim().toLowerCase();

    return history.filter((item) => {
      const matchesResult = resultFilter === 'all'
        || (resultFilter === 'deepfake' && item.is_deepfake)
        || (resultFilter === 'authentic' && !item.is_deepfake);
      const filename = (item.filename || '').toLowerCase();
      const matchesSearch = !normalizedSearch || filename.includes(normalizedSearch);

      return matchesResult && matchesSearch;
    });
  }, [history, resultFilter, searchTerm]);

  const exportVisibleHistory = () => {
    const csv = buildHistoryCsv(filteredHistory);
    const blob = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `deepshield-detections-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  if (history.length === 0) {
    return (
      <div className="history-container empty">
        <div className="empty-state">
          <div className="empty-icon">📋</div>
          <h3>No Detection History</h3>
          <p>Your detection history will appear here</p>
        </div>
      </div>
    );
  }

  const formatTimestamp = (timestamp) => {
    const date = new Date(timestamp);
    const now = new Date();
    const diffMs = now - date;
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins} minute${diffMins > 1 ? 's' : ''} ago`;
    if (diffHours < 24) return `${diffHours} hour${diffHours > 1 ? 's' : ''} ago`;
    return `${diffDays} day${diffDays > 1 ? 's' : ''} ago`;
  };

  const getResultIcon = (isDeepfake, confidence) => {
    if (isDeepfake) {
      return confidence > 0.8 ? '⛔' : '⚠️';
    }
    return confidence > 0.8 ? '✅' : '❓';
  };

  const getResultClass = (isDeepfake, confidence) => {
    if (isDeepfake) {
      return confidence > 0.8 ? 'high-risk' : 'medium-risk';
    }
    return confidence > 0.8 ? 'authentic' : 'uncertain';
  };

  return (
    <div className="history-container">
      <div className="history-header">
        <h2>Detection History</h2>
        <div className="history-header-actions">
          <button
            type="button"
            onClick={exportVisibleHistory}
            className="export-history-button"
            disabled={filteredHistory.length === 0}
          >
            Export visible CSV
          </button>
          <button type="button" onClick={onClearHistory} className="clear-history-button">
            Clear History
          </button>
        </div>
      </div>

      <div className="history-stats">
        <div className="stat-card">
          <div className="stat-number">{history.length}</div>
          <div className="stat-label">Total Scans</div>
        </div>
        <div className="stat-card">
          <div className="stat-number">
            {history.filter(h => h.is_deepfake).length}
          </div>
          <div className="stat-label">Deepfakes Detected</div>
        </div>
        <div className="stat-card">
          <div className="stat-number">
            {history.filter(h => !h.is_deepfake).length}
          </div>
          <div className="stat-label">Authentic</div>
        </div>
        <div className="stat-card">
          <div className="stat-number">
            {((history.reduce((sum, h) => sum + h.confidence, 0) / history.length) * 100).toFixed(0)}%
          </div>
          <div className="stat-label">Avg Confidence</div>
        </div>
      </div>

      <div className="history-filters">
        <label className="history-search-label" htmlFor="history-search">Search by filename</label>
        <input
          id="history-search"
          className="history-search"
          type="search"
          placeholder="Type a filename..."
          value={searchTerm}
          onChange={(event) => setSearchTerm(event.target.value)}
        />
        <label className="history-filter-label" htmlFor="history-result-filter">Result</label>
        <select
          id="history-result-filter"
          className="history-result-filter"
          value={resultFilter}
          onChange={(event) => setResultFilter(event.target.value)}
        >
          <option value="all">All results</option>
          <option value="deepfake">Deepfakes</option>
          <option value="authentic">Authentic</option>
        </select>
      </div>
      <p className="history-result-count" aria-live="polite">
        Showing {filteredHistory.length} of {history.length} detections
      </p>

      {filteredHistory.length === 0 ? (
        <div className="history-no-results" role="status">
          <p>No detections match your search and filter.</p>
          <button
            type="button"
            className="history-reset-filters"
            onClick={() => {
              setSearchTerm('');
              setResultFilter('all');
            }}
          >
            Reset filters
          </button>
        </div>
      ) : (
        <div className="history-list">
          {filteredHistory.slice().reverse().map((item, index) => (
            <div key={item.id || `${item.timestamp}-${index}`} className={`history-item ${getResultClass(item.is_deepfake, item.confidence)}`}>
              <div className="history-icon">
                {getResultIcon(item.is_deepfake, item.confidence)}
              </div>

              <div className="history-content">
                <div className="history-verdict">
                  {item.is_deepfake ? 'Deepfake Detected' : 'Authentic'}
                </div>
                <div className="history-meta">
                  {item.filename && <span className="history-filename">{item.filename}</span>}
                  <span className="history-timestamp">
                    {formatTimestamp(item.timestamp)}
                  </span>
                  {item.frame_analysis && (
                    <span className="history-detail">
                      • Video: {item.frame_analysis.analyzed_frames} frames analyzed
                    </span>
                  )}
                </div>
              </div>

              <div className="history-confidence">
                <div className="confidence-circle">
                  {(item.confidence * 100).toFixed(0)}%
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export default History;
