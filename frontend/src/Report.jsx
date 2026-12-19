import { useState } from "react";
import { downloadReportPdf } from "./reportPdf";

const VISUAL_TITLES = {
  ela_heatmap: "Error level analysis heatmap",
  copy_move_map: "Cloned regions (matched points)",
  splice_heatmap: "Possible pasted-in regions",
  frames: "Sampled frames",
  spectrogram: "Spectrogram",
};

const VISUAL_NOTES = {
  ela_heatmap:
    "Bright areas recompress differently. Look for bright patches that do not follow edges or texture.",
  copy_move_map:
    "Lines join points that appear twice in the image with the same shift (green: source, red: copy).",
  splice_heatmap:
    "A trained model's estimate of where content may have been pasted in. Red marks the most likely areas.",
  frames: "Frames sampled evenly through the clip.",
  spectrogram:
    "Time runs left to right, pitch bottom to top. Look for sudden changes in the background texture.",
};

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

function Timeline({ timeline }) {
  const values = timeline.values || [];
  if (values.length < 2) return null;
  const w = 600;
  const h = 90;
  const max = Math.max(...values, 1);
  const step = w / (values.length - 1);
  const path = values
    .map((v, i) => `${i ? "L" : "M"}${(i * step).toFixed(1)},${(h - (v / max) * (h - 6)).toFixed(1)}`)
    .join(" ");
  const total = values.length * timeline.seconds_per_point;

  return (
    <figure className="visual">
      <figcaption>{timeline.label}</figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} className="timeline" role="img" aria-label={timeline.label}>
        <path d={path} fill="none" stroke="currentColor" strokeWidth="1.5" />
        {(timeline.events || []).map((t) => (
          <line key={t} x1={(t / total) * w} x2={(t / total) * w} y1="0" y2={h} className="event" />
        ))}
      </svg>
      <p className="note">
        Spikes are abrupt changes between frames; marked lines are detected cuts
        {timeline.events?.length ? ` (${timeline.events.map((t) => `${t}s`).join(", ")})` : ""}.
      </p>
    </figure>
  );
}

function Finding({ f }) {
  const pct = Math.round(f.suspicion * 100);
  const tone = f.weight === 0 || pct === 0 ? "ok" : pct >= 60 ? "bad" : pct >= 25 ? "warn" : "ok";
  return (
    <li className={`finding ${tone}`}>
      <div className="finding-head">
        <span className="finding-label">{f.label}</span>
        <span className="finding-value">{f.value}</span>
      </div>
      {f.weight > 0 && (
        <div className="bar" aria-label={`Suspicion ${pct}%`}>
          <div style={{ width: `${Math.max(pct, 2)}%` }} />
        </div>
      )}
      <p className="note">{f.detail}</p>
    </li>
  );
}

export default function Report({ report }) {
  const [copied, setCopied] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const { analysis, file } = report;
  const visuals = analysis.visuals || {};

  const download = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `veritrace-report-${report.case_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadPdf = async () => {
    setPdfBusy(true);
    try {
      await downloadReportPdf(report);
    } finally {
      setPdfBusy(false);
    }
  };

  const copyHash = async () => {
    try {
      await navigator.clipboard.writeText(file.sha256);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable; the hash is still selectable */
    }
  };

  const props = Object.entries(analysis.properties || {}).filter(
    ([, v]) => v !== null && v !== undefined && v !== ""
  );

  return (
    <article className="report">
      <section className={`panel verdict ${analysis.level}`}>
        <div className="score">
          <span className="score-num">{Math.round(analysis.score)}</span>
          <span className="score-of">/ 100 risk</span>
        </div>
        <div className="verdict-text">
          <h2>{analysis.verdict}</h2>
          <p>
            {file.name} · {file.format} {file.media_type} · {formatBytes(file.size)}
          </p>
          <div className="meter">
            <div style={{ width: `${analysis.score}%` }} />
            <span className="tick" style={{ left: "25%" }} />
            <span className="tick" style={{ left: "55%" }} />
          </div>
        </div>
        <div className="actions no-print">
          <button className="primary-action" onClick={downloadPdf} disabled={pdfBusy}>
            {pdfBusy ? "Preparing PDF…" : "Download PDF"}
          </button>
          <button onClick={download}>Download JSON</button>
          <button onClick={() => window.print()}>Print</button>
        </div>
      </section>

      <div className="columns">
        <section className="panel">
          <h3>Findings</h3>
          <ul className="findings">
            {analysis.findings.map((f) => (
              <Finding key={f.id} f={f} />
            ))}
          </ul>
        </section>

        <section className="panel">
          <h3>Chain of custody</h3>
          <dl className="facts">
            <dt>Case ID</dt>
            <dd className="mono">{report.case_id}</dd>
            <dt>Received (UTC)</dt>
            <dd>{report.received_at}</dd>
            <dt>SHA-256</dt>
            <dd className="mono hash">
              {file.sha256}
              <button className="link no-print" onClick={copyHash}>
                {copied ? "copied" : "copy"}
              </button>
            </dd>
            <dt>MD5</dt>
            <dd className="mono">{file.md5}</dd>
            {file.original && (
              <>
                <dt>Your original file</dt>
                <dd>
                  {file.original.name}
                  {file.original.size ? ` · ${formatBytes(file.original.size)}` : ""}
                </dd>
                <dt>Original SHA-256</dt>
                <dd className="mono">{file.original.sha256}</dd>
                <dt>Conversion</dt>
                <dd>
                  {file.original.conversion}. The original was hashed in your browser before
                  conversion; the hashes above are of the converted file that was analysed.
                </dd>
              </>
            )}
            <dt>Original kept</dt>
            <dd>{report.preserved ? "Yes, stored by hash on the server" : "No (keep your original file safe)"}</dd>
          </dl>

          {props.length > 0 && (
            <>
              <h3>File properties</h3>
              <dl className="facts">
                {props.map(([k, v]) => (
                  <div key={k} className="fact-row">
                    <dt>{k.replace(/_/g, " ")}</dt>
                    <dd>{String(v)}</dd>
                  </div>
                ))}
              </dl>
            </>
          )}
        </section>
      </div>

      {(Object.keys(visuals).length > 0 || analysis.timeline) && (
        <section className="panel">
          <h3>Visual evidence</h3>
          <div className="visuals">
            {Object.entries(visuals).map(([key, src]) => (
              <figure key={key} className="visual">
                <figcaption>{VISUAL_TITLES[key] || key}</figcaption>
                <img src={src} alt={VISUAL_TITLES[key] || key} />
                <p className="note">{VISUAL_NOTES[key]}</p>
              </figure>
            ))}
            {analysis.timeline && <Timeline timeline={analysis.timeline} />}
          </div>
        </section>
      )}

      <p className="disclaimer">{report.disclaimer}</p>
    </article>
  );
}
