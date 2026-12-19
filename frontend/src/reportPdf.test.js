import { TextDecoder, TextEncoder } from "util";

// jsdom lacks these; browsers have them.
global.TextEncoder = global.TextEncoder || TextEncoder;
global.TextDecoder = global.TextDecoder || TextDecoder;

import { buildReportPdf } from "./reportPdf";

const report = {
  case_id: "0123456789abcdef0123456789abcdef",
  received_at: "2026-12-19T15:00:00+00:00",
  preserved: false,
  disclaimer: "Automated screening, not proof.",
  file: { name: "photo.jpg", size: 123456, media_type: "image", format: "JPEG", sha256: "a".repeat(64), md5: "b".repeat(32) },
  analysis: {
    score: 72.4,
    level: "high",
    verdict: "Likely manipulated",
    properties: { width: 800, height: 600 },
    visuals: {},
    findings: Array.from({ length: 12 }, (_, i) => ({
      id: `f${i}`, label: `Check ${i}`, value: "value → 2× ≥ 1", suspicion: i / 12, weight: 0.5,
      detail: "A long explanation of what this check measured and why it matters. ".repeat(4),
    })),
  },
};

test("builds a multi-page PDF with the report contents", async () => {
  const doc = await buildReportPdf(report);
  expect(doc.getNumberOfPages()).toBeGreaterThanOrEqual(2);
  const raw = doc.output();
  expect(raw).toContain("Likely manipulated");
  expect(raw).toContain("Chain of custody".toUpperCase());
  expect(raw).toContain("a".repeat(64));
  expect(raw).toContain("value -> 2");
});

test("embeds visual evidence images", async () => {
  // 4x2 red PNG
  const png =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAIAAADwyuo0AAAAFElEQVR4nGO8IyfHAANMcBYDAwMAG0wBHEGLozIAAAAASUVORK5CYII=";
  const RealImage = global.Image;
  global.Image = class {
    set src(v) {
      this.naturalWidth = 400;
      this.naturalHeight = 200;
      setTimeout(() => this.onload());
    }
  };
  try {
    const doc = await buildReportPdf({ ...report, analysis: { ...report.analysis, findings: [], visuals: { ela_heatmap: png } } });
    const raw = doc.output();
    expect(raw).toContain("Error level analysis heatmap");
    expect(raw).toMatch(/\/Subtype \/Image/);
  } finally {
    global.Image = RealImage;
  }
});
