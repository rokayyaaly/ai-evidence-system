import { useEffect, useRef, useState } from "react";
import "./App.css";
import { analyzeFile, getHealth } from "./api";
import Report from "./Report";

const ACCEPT = "image/*,audio/*,video/*,.wav,.mp3,.flac,.ogg,.mp4,.mov,.avi,.webm,.mkv";

export default function App() {
  const [file, setFile] = useState(null);
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [maxMb, setMaxMb] = useState(null);
  const input = useRef(null);

  useEffect(() => {
    getHealth()
      .then((h) => setMaxMb(h.max_upload_mb))
      .catch(() => setMaxMb(null));
  }, []);

  const choose = (f) => {
    if (!f) return;
    setReport(null);
    setError("");
    if (maxMb && f.size > maxMb * 1024 * 1024) {
      setFile(null);
      setError(`"${f.name}" is ${(f.size / 1048576).toFixed(1)} MB; the limit is ${maxMb} MB.`);
      return;
    }
    setFile(f);
  };

  const run = async () => {
    if (!file) return;
    setBusy(true);
    setError("");
    setReport(null);
    try {
      setReport(await analyzeFile(file));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <header className="masthead">
        <div className="brand">
          <span className="logo" aria-hidden="true">◆</span>
          <div>
            <h1>Evidence Authentication</h1>
            <p>Forensic screening for images, audio and video</p>
          </div>
        </div>
      </header>

      <main>
        <section className="panel upload no-print">
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              choose(e.dataTransfer.files[0]);
            }}
            onClick={() => input.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
          >
            <input
              ref={input}
              type="file"
              accept={ACCEPT}
              hidden
              onChange={(e) => choose(e.target.files[0])}
            />
            <div className="drop-icon" aria-hidden="true">⇪</div>
            {file ? (
              <>
                <strong>{file.name}</strong>
                <span>{(file.size / 1048576).toFixed(2)} MB · click to change</span>
              </>
            ) : (
              <>
                <strong>Drop an evidence file here, or click to choose</strong>
                <span>
                  JPEG, PNG, WEBP · MP4, MOV, WEBM · WAV, MP3, FLAC
                  {maxMb ? ` · up to ${maxMb} MB` : ""}
                </span>
              </>
            )}
          </div>

          <button className="primary" onClick={run} disabled={!file || busy}>
            {busy ? "Analysing…" : "Analyse evidence"}
          </button>

          {error && <div className="error" role="alert">{error}</div>}
        </section>

        {busy && (
          <section className="panel loading no-print" aria-live="polite">
            <div className="spinner" /> Running forensic checks…
          </section>
        )}

        {report && <Report report={report} />}
      </main>

      <footer className="no-print">
        Automated screening only. Results point to areas worth examining and are not proof.
      </footer>
    </div>
  );
}
