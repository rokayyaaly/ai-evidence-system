import { render, screen } from "@testing-library/react";
import App from "./App";

beforeEach(() => {
  global.fetch = jest.fn(() =>
    Promise.resolve({ ok: true, json: () => Promise.resolve({ max_upload_mb: 4 }) })
  );
});

test("shows the upload area", async () => {
  render(<App />);
  expect(screen.getByText(/Evidence Authentication/i)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /analyse evidence/i })).toBeDisabled();
  expect(await screen.findByText(/up to 4 MB/i)).toBeInTheDocument();
});
