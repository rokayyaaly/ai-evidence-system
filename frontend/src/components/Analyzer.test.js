import { fireEvent, render, screen } from "@testing-library/react";
import Analyzer from "./Analyzer";

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.reject(new Error("offline")));
  URL.createObjectURL = jest.fn(() => "blob:preview");
  URL.revokeObjectURL = jest.fn();
});

test("shows a preview of the chosen image", async () => {
  const { container } = render(<Analyzer />);
  const file = new File(["x"], "photo.jpg", { type: "image/jpeg" });
  fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [file] } });
  const img = await screen.findByAltText("Preview of photo.jpg");
  expect(img).toHaveAttribute("src", "blob:preview");
});

test("shows a player for audio", async () => {
  const { container } = render(<Analyzer />);
  const file = new File(["x"], "clip.wav", { type: "audio/wav" });
  fireEvent.change(container.querySelector('input[type="file"]'), { target: { files: [file] } });
  await screen.findByText("clip.wav");
  expect(container.querySelector("audio")).toHaveAttribute("src", "blob:preview");
});
