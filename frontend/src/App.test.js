import { fireEvent, render, screen } from "@testing-library/react";
import App from "./App";

beforeEach(() => {
  global.fetch = jest.fn(() =>
    Promise.resolve({ ok: true, json: () => Promise.resolve({ max_upload_mb: 4 }) })
  );
  Element.prototype.scrollIntoView = jest.fn();
});

test("shows the landing page and the analyser", async () => {
  render(<App />);
  expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(/know what is real/i);
  expect(screen.getByRole("button", { name: /^analyse evidence$/i })).toBeDisabled();
  expect(screen.getByRole("button", { name: /cloned boat/i })).toBeEnabled();
  expect(screen.getByRole("heading", { name: /forensics that supports your judgement/i })).toBeInTheDocument();
  expect(await screen.findByText(/up to 4 MB/i)).toBeInTheDocument();
});

test("toggles between dark and light mode and remembers it", () => {
  localStorage.setItem("theme", "dark");
  render(<App />);
  const toggle = screen.getByRole("button", { name: /switch to light mode/i });
  fireEvent.click(toggle);
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(localStorage.getItem("theme")).toBe("light");
  expect(screen.getByRole("button", { name: /switch to dark mode/i })).toBeInTheDocument();
});
