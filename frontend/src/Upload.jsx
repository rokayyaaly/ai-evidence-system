import { useState } from "react";
import axios from "axios";

export default function Upload() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const uploadFile = async () => {
    if (!file) return alert("Select a file first");

    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await axios.post(
        "http://127.0.0.1:8000/upload",
        formData
      );

      setResult(res.data);
    } catch (err) {
      alert("Upload failed");
    }

    setLoading(false);
  };

  const isFake = result?.result?.includes("Tampered");

  return (
    <div style={styles.card}>

      <h1 style={styles.title}>
        🧠 AI Evidence Forensic System
      </h1>

      <p style={styles.subtitle}>
        Upload evidence for authenticity analysis
      </p>

      <input
        type="file"
        onChange={(e) => setFile(e.target.files[0])}
        style={styles.input}
      />

      <button onClick={uploadFile} style={styles.button}>
        {loading ? "Analyzing..." : "Analyze Evidence"}
      </button>

      {result && (
        <div style={styles.report}>

          <h2>📄 Investigation Report</h2>

          <p><b>File:</b> {result.filename}</p>

          <div style={{
            ...styles.badge,
            backgroundColor: isFake ? "#dc2626" : "#16a34a"
          }}>
            {result.result}
          </div>

          <p style={{ marginTop: "10px" }}>
            Tampering Score: <b>{result.tampering_score}</b>
          </p>

          <div style={styles.barContainer}>
            <div
              style={{
                ...styles.bar,
                width: `${Math.min(result.tampering_score * 10, 100)}%`,
                backgroundColor: isFake ? "#dc2626" : "#16a34a"
              }}
            />
          </div>

        </div>
      )}

    </div>
  );
}

const styles = {
  card: {
    width: "420px",
    padding: "25px",
    borderRadius: "15px",
    background: "rgba(255,255,255,0.05)",
    backdropFilter: "blur(10px)",
    boxShadow: "0 0 25px rgba(0,0,0,0.6)",
    color: "white",
    textAlign: "center"
  },

  title: {
    fontSize: "20px",
    color: "#38bdf8"
  },

  subtitle: {
    fontSize: "12px",
    color: "#94a3b8",
    marginBottom: "15px"
  },

  input: {
    width: "100%",
    marginBottom: "10px"
  },

  button: {
    width: "100%",
    padding: "10px",
    borderRadius: "8px",
    border: "none",
    background: "#38bdf8",
    fontWeight: "bold",
    cursor: "pointer"
  },

  report: {
    marginTop: "20px",
    padding: "15px",
    borderRadius: "12px",
    background: "rgba(0,0,0,0.4)"
  },

  badge: {
    marginTop: "10px",
    padding: "8px",
    borderRadius: "8px",
    fontWeight: "bold",
    color: "white"
  },

  barContainer: {
    height: "8px",
    width: "100%",
    background: "#1e293b",
    borderRadius: "5px",
    marginTop: "10px"
  },

  bar: {
    height: "100%",
    borderRadius: "5px"
  }
};