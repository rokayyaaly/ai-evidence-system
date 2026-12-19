import { render, screen } from "@testing-library/react";
import Report from "./Report";

const report = {
  case_id: "0123456789abcdef",
  received_at: "2026-12-19T10:00:00+00:00",
  file: { name: "clip.mp4", size: 52514, media_type: "video", format: "MP4", sha256: "ab".repeat(32), md5: "cd".repeat(16) },
  analysis: {
    kind: "video",
    score: 64.2,
    level: "high",
    verdict: "Likely manipulated",
    findings: [
      { id: "cuts", label: "Scene cuts / splices", value: "1 found at 3.0s", suspicion: 0.5, weight: 0.6, detail: "Abrupt changes." },
      { id: "metadata", label: "Metadata", value: "none", suspicion: 0, weight: 0, detail: "Info only." },
    ],
    properties: { fps: 25, duration_s: 6 },
    visuals: { frames: "data:image/jpeg;base64,AAAA" },
    timeline: { label: "Change between consecutive frames", seconds_per_point: 0.04, values: [1, 2, 40, 1], events: [0.08] },
  },
  preserved: false,
  disclaimer: "Automated screening only.",
};

test("renders verdict, findings, custody and visuals", () => {
  render(<Report report={report} />);
  expect(screen.getByText("Likely manipulated")).toBeInTheDocument();
  expect(screen.getByText("64")).toBeInTheDocument();
  expect(screen.getByText("Scene cuts / splices")).toBeInTheDocument();
  expect(screen.getByText(/ab{1}ab/)).toBeInTheDocument();
  expect(screen.getByAltText("Sampled frames")).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /consecutive frames/ })).toBeInTheDocument();
});
