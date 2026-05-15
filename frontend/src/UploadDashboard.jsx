import { useState } from "react";
import axios from "axios";

export default function UploadDashboard() {
  const [file, setFile] = useState(null);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  const upload = async () => {
    if (!file) return alert("Please select a file first");

    setLoading(true);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await axios.post("http://127.0.0.1:8000/upload", form);
      setData(res.data);
    } catch (err) {
      alert("Upload failed");
    }

    setLoading(false);
  };

  const risk = data?.final_score || 0;
  const isFake = data?.result?.includes("Tampered");
  const percent = Math.min((risk / 100) * 100, 100);

  return (
    <div style={styles.card}>
      <h1 style={styles.title}>🧠 AI Forensic Evidence System</h1>
      <p style={styles.subtitle}>Upload image for authenticity analysis</p>

      {/* CUSTOM FILE UPLOAD */}
      <div style={styles.fileBox}>
        <input
          id="fileInput"
          type="file"
          onChange={(e) => setFile(e.target.files[0])}
          style={{ display: "none" }}
        />

        <label htmlFor="fileInput" style={styles.fileButton}>
          📁 Choose Evidence File
        </label>

        <div style={styles.fileName}>
          {file ? file.name : "No file selected"}
        </div>
      </div>

      {/* UPLOAD BUTTON */}
      <button onClick={upload} style={styles.button}>
        {loading ? "Analyzing..." : "Scan Evidence"}
      </button>

      {/* RESULT */}
      {data && (
        <div style={styles.report}>
          <h2>📄 Investigation Report</h2>

          <p><b>File:</b> {data.filename}</p>

          <div
            style={{
              ...styles.badge,
              backgroundColor: isFake ? "#dc2626" : "#16a34a",
            }}
          >
            {data.result}
          </div>

          {/* RISK BAR */}
          <div style={styles.meterBox}>
            <div style={styles.meterLabel}>
              Risk Score: {risk.toFixed(2)}
            </div>

            <div style={styles.meterBackground}>
              <div
                style={{
                  ...styles.meterFill,
                  width: `${percent}%`,
                  backgroundColor: isFake ? "#ef4444" : "#22c55e",
                }}
              />
            </div>
          </div>

          {/* DETAILS */}
          <div style={styles.grid}>
            <div>ELA: {data.ela_score}</div>
            <div>Noise: {data.noise_score}</div>
            <div>Luminance: {data.luminance_score}</div>
            <div>Metadata: {data.metadata}</div>
          </div>
        </div>
      )}
    </div>
  );
}

/* ================= STYLES ================= */

const styles = {
  card: {
    width: "480px",
    padding: "25px",
    borderRadius: "16px",
    background: "rgba(255,255,255,0.05)",
    backdropFilter: "blur(12px)",
    color: "white",
    textAlign: "center",
    boxShadow: "0 0 30px rgba(0,0,0,0.6)",
  },

  title: {
    fontSize: "20px",
    color: "#38bdf8",
  },

  subtitle: {
    fontSize: "12px",
    color: "#94a3b8",
    marginBottom: "15px",
  },

  fileBox: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    marginBottom: "15px",
  },

  fileButton: {
    background: "linear-gradient(135deg, #38bdf8, #2563eb)",
    color: "white",
    padding: "10px 15px",
    borderRadius: "10px",
    cursor: "pointer",
    fontWeight: "bold",
    boxShadow: "0 0 15px rgba(56,189,248,0.4)",
    transition: "0.3s",
  },

  fileName: {
    marginTop: "8px",
    fontSize: "12px",
    color: "#94a3b8",
  },

  button: {
    width: "100%",
    padding: "10px",
    borderRadius: "8px",
    border: "none",
    background: "#38bdf8",
    fontWeight: "bold",
    cursor: "pointer",
    marginTop: "10px",
  },

  report: {
    marginTop: "20px",
    padding: "15px",
    borderRadius: "12px",
    background: "rgba(0,0,0,0.4)",
  },

  badge: {
    marginTop: "10px",
    padding: "8px",
    borderRadius: "8px",
    fontWeight: "bold",
    color: "white",
  },

  meterBox: {
    marginTop: "15px",
    textAlign: "left",
  },

  meterLabel: {
    fontSize: "12px",
    marginBottom: "5px",
  },

  meterBackground: {
    width: "100%",
    height: "10px",
    background: "#1e293b",
    borderRadius: "5px",
  },

  meterFill: {
    height: "100%",
    borderRadius: "5px",
    transition: "0.5s",
  },

  grid: {
    marginTop: "15px",
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "10px",
    fontSize: "12px",
    textAlign: "left",
  },
};