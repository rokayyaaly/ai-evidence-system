import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { analyzeFile, getHealth } from "../api";
import { convertToWav, needsBrowserConversion } from "../audioConvert";
import { canResizeInBrowser, resizeToFit } from "../imageResize";
import Report from "../Report";
import { AudioIcon, ImageIcon, UploadIcon, VideoIcon } from "./Icons";

const ACCEPT = "image/*,audio/*,video/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.mp4,.mov,.avi,.webm,.mkv";

export const SAMPLES = [
  { file: "cloned-photo.jpg", type: "image/jpeg", label: "Photo with a cloned boat", Icon: ImageIcon },
  { file: "edited-recording.wav", type: "audio/wav", label: "Edited audio recording", Icon: AudioIcon },
  { file: "spliced-clip.mp4", type: "video/mp4", label: "Video with a hidden cut", Icon: VideoIcon },
];

function previewKind(f) {
  const t = f.type || "";
  const ext = (f.name.split(".").pop() || "").toLowerCase();
  if (t.startsWith("image/") || ["jpg", "jpeg", "png", "webp", "gif", "bmp"].includes(ext)) return "image";
  if (t.startsWith("video/") || ["mp4", "mov", "webm", "mkv", "avi"].includes(ext)) return "video";
  if (t.startsWith("audio/") || ["wav", "mp3", "flac", "ogg", "m4a", "aac"].includes(ext)) return "audio";
  return null;
}

function FilePreview({ file }) {
  const [url, setUrl] = useState(null);
  const [failed, setFailed] = useState(false);
  const kind = previewKind(file);

  useEffect(() => {
    setFailed(false);
    if (!kind) return undefined;
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file, kind]);

  if (!kind || !url) return null;
  if (failed) {
    return <div className="file-preview none">Your browser can't preview this format, but it can still be analysed.</div>;
  }
  // Clicks on the player must not open the file picker of the surrounding drop zone.
  const stop = (e) => e.stopPropagation();
  return (
    <div className={`file-preview ${kind}`} onClick={kind === "image" ? undefined : stop}>
      {kind === "image" && <img src={url} alt={`Preview of ${file.name}`} onError={() => setFailed(true)} />}
      {kind === "video" && <video src={url} controls preload="metadata" onError={() => setFailed(true)} />}
      {kind === "audio" && <audio src={url} controls preload="metadata" onError={() => setFailed(true)} />}
    </div>
  );
}

const STEPS = ["Hashing file", "Reading metadata", "Running forensic checks", "Building report"];

const Analyzer = forwardRef(function Analyzer(_, ref) {
  const [file, setFile] = useState(null);
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState(0);
  const [converting, setConverting] = useState("");
  const [notice, setNotice] = useState("");
  const [dragging, setDragging] = useState(false);
  const [maxMb, setMaxMb] = useState(null);
  const input = useRef(null);
  const reportRef = useRef(null);

  useEffect(() => {
    getHealth()
      .then((h) => setMaxMb(h.max_upload_mb))
      .catch(() => setMaxMb(null));
  }, []);

  useEffect(() => {
    if (!busy) return undefined;
    setStep(0);
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 700);
    return () => clearInterval(t);
  }, [busy]);

  useEffect(() => {
    if (report) reportRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [report]);

  const run = async (f) => {
    if (!f) return;
    setBusy(true);
    setError("");
    setReport(null);
    const limit = maxMb ? maxMb * 1024 * 1024 : Infinity;
    try {
      if (f.size > limit && canResizeInBrowser(f)) {
        setConverting("Resizing the photo in your browser");
        const resized = await resizeToFit(f, limit);
        setConverting("");
        setReport(await analyzeFile(resized.file, {
          original_name: resized.original.name,
          original_size: resized.original.size,
          original_sha256: resized.original.sha256,
          conversion: resized.conversion,
        }));
      } else if (needsBrowserConversion(f)) {
        setConverting("Converting audio in your browser");
        const converted = await convertToWav(f);
        setConverting("");
        setReport(await analyzeFile(converted.file, {
          original_name: converted.original.name,
          original_size: converted.original.size,
          original_sha256: converted.original.sha256,
          conversion: converted.conversion,
        }));
      } else {
        setReport(await analyzeFile(f));
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setConverting("");
      setBusy(false);
    }
  };

  const choose = (f) => {
    if (!f) return;
    setReport(null);
    setError("");
    setNotice("");
    if (maxMb && f.size > maxMb * 1024 * 1024) {
      const size = `${(f.size / 1048576).toFixed(1)} MB`;
      if (canResizeInBrowser(f)) {
        setNotice(`This photo is ${size}, over the ${maxMb} MB limit. It will be resized in your browser before upload; the report keeps your original's SHA-256.`);
      } else {
        setFile(null);
        setError(`"${f.name}" is ${size}; the limit is ${maxMb} MB. For video or audio, trim a short clip around the moment you want to check.`);
        return;
      }
    }
    setFile(f);
  };

  const trySample = async (sample) => {
    setError("");
    try {
      const res = await fetch(`/samples/${sample.file}`);
      if (!res.ok) throw new Error();
      const blob = await res.blob();
      const f = new File([blob], sample.file, { type: sample.type });
      setFile(f);
      await run(f);
    } catch {
      setError("Could not load the sample file.");
    }
  };

  useImperativeHandle(ref, () => ({ trySample }));

  return (
    <>
      <div className="analyzer-grid">
        <div className="panel upload">
          <div
            className={`dropzone ${dragging ? "dragging" : ""} ${file ? "has-file" : ""}`}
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
            {file ? <FilePreview file={file} /> : (
              <div className="drop-icon">
                <UploadIcon width={28} height={28} />
              </div>
            )}
            {file ? (
              <>
                <strong>{file.name}</strong>
                <span>{(file.size / 1048576).toFixed(2)} MB · click to choose another file</span>
              </>
            ) : (
              <>
                <strong>Drop your evidence here, or click to browse</strong>
                <span>
                  Photos, audio or video{maxMb ? ` · up to ${maxMb} MB` : ""}
                </span>
              </>
            )}
            <div className="formats">
              <span>JPG</span><span>PNG</span><span>WEBP</span><span>MP4</span>
              <span>MOV</span><span>WAV</span><span>MP3</span><span>M4A</span><span>FLAC</span>
            </div>
          </div>

          <button className="btn primary block" onClick={() => run(file)} disabled={!file || busy}>
            {busy ? "Analysing…" : "Analyse evidence"}
          </button>

          {notice && <div className="notice">{notice}</div>}
          {error && <div className="error" role="alert">{error}</div>}
        </div>

        <div className="panel samples">
          <h3>No file to hand?</h3>
          <p>Try one of our sample files. Each one has been tampered with in a different way.</p>
          <div className="sample-list">
            {SAMPLES.map((s) => (
              <button key={s.file} className="sample" onClick={() => trySample(s)} disabled={busy}>
                <span className="sample-icon"><s.Icon /></span>
                <span>{s.label}</span>
              </button>
            ))}
          </div>
          <p className="fineprint">
            Your files are analysed in memory and are not stored on this website.{" "}
            <a href="/privacy.html">Privacy</a>
          </p>
        </div>
      </div>

      {busy && (
        <div className="panel progress" aria-live="polite">
          <div className="spinner" />
          <div>
            <strong>{converting || STEPS[step]}…</strong>
            <div className="progress-steps">
              {STEPS.map((s, i) => (
                <span key={s} className={i <= step ? "done" : ""} />
              ))}
            </div>
          </div>
        </div>
      )}

      <div ref={reportRef}>{report && <Report report={report} />}</div>
    </>
  );
});

export default Analyzer;
