// Builds a printable PDF of an analysis report in the browser.
// jsPDF is loaded only when a PDF is requested, so it doesn't slow down the page.

const NAVY = [11, 26, 54];
const BLUE = [30, 86, 199];
const MUTED = [90, 106, 132];
const LINE = [226, 232, 240];
const LEVEL_COLOR = { low: [22, 163, 74], medium: [217, 119, 6], high: [220, 38, 38] };

const VISUAL_TITLES = {
  ela_heatmap: "Error level analysis heatmap",
  copy_move_map: "Cloned regions (matched points)",
  splice_heatmap: "Possible pasted-in regions",
  frames: "Sampled frames",
  spectrogram: "Spectrogram",
};

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(2)} MB`;
}

// The built-in PDF font only covers Western European characters.
const EXTRA = new Set([0x2013, 0x2014, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2026]);
const printable = (c) => c === 9 || c === 10 || c === 13 || (c >= 32 && c <= 126) || (c >= 160 && c <= 255) || EXTRA.has(c);

function clean(str) {
  const s = String(str).replace(/→/g, "->").replace(/≥/g, ">=").replace(/≤/g, "<=").replace(/≈/g, "~");
  return Array.from(s, (ch) => (printable(ch.codePointAt(0)) ? ch : "?")).join("");
}

function imageSize(src) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve([img.naturalWidth, img.naturalHeight]);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

export async function buildReportPdf(report) {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const W = doc.internal.pageSize.getWidth();
  const H = doc.internal.pageSize.getHeight();
  const M = 48;
  const inner = W - 2 * M;
  let y = 0;
  const { analysis, file } = report;

  const ensure = (h) => {
    if (y + h > H - 56) {
      doc.addPage();
      y = M;
    }
  };
  const text = (str, x, opts = {}) => {
    const { size = 10, color = NAVY, bold = false, width = inner, gap = 1.35 } = opts;
    doc.setFont("helvetica", bold ? "bold" : "normal");
    doc.setFontSize(size);
    doc.setTextColor(...color);
    const lines = doc.splitTextToSize(clean(str), width);
    for (const line of lines) {
      ensure(size * gap);
      doc.text(line, x, y + size);
      y += size * gap;
    }
  };
  const heading = (str) => {
    ensure(40);
    y += 14;
    text(str.toUpperCase(), M, { size: 9, color: BLUE, bold: true });
    doc.setDrawColor(...LINE);
    doc.line(M, y + 3, W - M, y + 3);
    y += 12;
  };

  // header band
  doc.setFillColor(...NAVY);
  doc.rect(0, 0, W, 84, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(20);
  doc.setTextColor(255, 255, 255);
  doc.text("Veri", M, 46);
  doc.setTextColor(107, 155, 255);
  doc.text("trace", M + doc.getTextWidth("Veri"), 46);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(180, 194, 220);
  doc.text("Forensic analysis report", M, 64);
  doc.text(`Case ${report.case_id}`, W - M, 46, { align: "right" });
  doc.text(`${report.received_at} UTC`, W - M, 64, { align: "right" });
  y = 112;

  // verdict
  const color = LEVEL_COLOR[analysis.level] || NAVY;
  doc.setDrawColor(...LINE);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(M, y, inner, 78, 8, 8, "FD");
  doc.setFillColor(...color);
  doc.rect(M, y, 5, 78, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(34);
  doc.setTextColor(...color);
  doc.text(String(Math.round(analysis.score)), M + 24, y + 48);
  doc.setFontSize(8.5);
  doc.setFont("helvetica", "normal");
  doc.setTextColor(...MUTED);
  doc.text("/ 100 risk", M + 24, y + 64);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(...NAVY);
  doc.text(analysis.verdict, M + 110, y + 34);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(...MUTED);
  doc.text(
    doc.splitTextToSize(`${file.name} · ${file.format} ${file.media_type} · ${formatBytes(file.size)}`, inner - 130)[0],
    M + 110,
    y + 54
  );
  y += 96;

  heading("Findings");
  for (const f of analysis.findings) {
    const pct = Math.round(f.suspicion * 100);
    const tone = f.weight === 0 || pct === 0 ? LEVEL_COLOR.low : pct >= 60 ? LEVEL_COLOR.high : pct >= 25 ? LEVEL_COLOR.medium : LEVEL_COLOR.low;
    ensure(46);
    const top = y;
    text(f.label, M + 12, { size: 10.5, bold: true, width: inner - 190 });
    const labelEnd = y;
    y = top;
    text(f.value, W - M - 170, { size: 9, color: MUTED, width: 170 });
    y = Math.max(y, labelEnd) + 2;
    text(f.detail, M + 12, { size: 8.8, color: MUTED, width: inner - 12 });
    doc.setFillColor(...tone);
    doc.rect(M, top + 1, 3, y - top - 2, "F");
    y += 10;
  }

  heading("Chain of custody");
  const facts = [
    ["Case ID", report.case_id],
    ["Received (UTC)", report.received_at],
    ["SHA-256", file.sha256],
    ["MD5", file.md5],
  ];
  if (file.original) {
    facts.push(["Your original file", `${file.original.name}${file.original.size ? ` · ${formatBytes(file.original.size)}` : ""}`]);
    facts.push(["Original SHA-256", file.original.sha256]);
    facts.push(["Conversion", file.original.conversion]);
  }
  facts.push(["Original kept", report.preserved ? "Yes, stored by hash on the server" : "No (keep your original file safe)"]);
  for (const [k, v] of facts) {
    const top = y;
    text(k, M, { size: 9, color: MUTED, width: 120 });
    const end = y;
    y = top;
    text(v, M + 130, { size: 9, width: inner - 130 });
    y = Math.max(y, end) + 3;
  }

  const props = Object.entries(analysis.properties || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
  if (props.length) {
    heading("File properties");
    for (const [k, v] of props) {
      const top = y;
      text(k.replace(/_/g, " "), M, { size: 9, color: MUTED, width: 120 });
      const end = y;
      y = top;
      text(String(v), M + 130, { size: 9, width: inner - 130 });
      y = Math.max(y, end) + 3;
    }
  }

  const visuals = Object.entries(analysis.visuals || {});
  if (visuals.length) {
    heading("Visual evidence");
    for (const [key, src] of visuals) {
      const size = await imageSize(src);
      if (!size) continue;
      const [iw, ih] = size;
      const w = inner;
      const h = Math.min((w * ih) / iw, 330);
      const drawW = (h * iw) / ih;
      ensure(h + 30);
      text(VISUAL_TITLES[key] || key, M, { size: 10, bold: true });
      y += 4;
      const fmt = src.startsWith("data:image/png") ? "PNG" : "JPEG";
      doc.addImage(src, fmt, M, y, drawW, h);
      y += h + 16;
    }
  }

  heading("Disclaimer");
  text(report.disclaimer, M, { size: 8.8, color: MUTED });

  const pages = doc.getNumberOfPages();
  for (let i = 1; i <= pages; i += 1) {
    doc.setPage(i);
    doc.setFontSize(8);
    doc.setTextColor(...MUTED);
    doc.text(`Veritrace · case ${report.case_id.slice(0, 8)}`, M, H - 28);
    doc.text(`Page ${i} of ${pages}`, W - M, H - 28, { align: "right" });
  }
  return doc;
}

export async function downloadReportPdf(report) {
  const doc = await buildReportPdf(report);
  doc.save(`veritrace-report-${report.case_id.slice(0, 8)}.pdf`);
}
