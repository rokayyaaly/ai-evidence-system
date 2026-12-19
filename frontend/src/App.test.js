import { render, screen } from "@testing-library/react";
import App from "./App";

beforeEach(() => {
  global.fetch = jest.fn(() =>
    Promise.resolve({ ok: true, json: () => Promise.resolve({ max_upload_mb: 4 }) })
  );
  Element.prototype.scrollIntoView = jest.fn();
});

test("shows the landing page and the analyser", async () => {
  render(<App />);
  expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(/tampered with/i);
  expect(screen.getByRole("button", { name: /^analyse evidence$/i })).toBeDisabled();
  expect(screen.getByRole("button", { name: /cloned boat/i })).toBeEnabled();
  expect(screen.getByText(/Why we built this/i)).toBeInTheDocument();
  expect(await screen.findByText(/up to 4 MB/i)).toBeInTheDocument();
});
