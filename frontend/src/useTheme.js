import { useEffect, useState } from "react";

const KEY = "theme";

function initialTheme() {
  const saved = typeof localStorage !== "undefined" && localStorage.getItem(KEY);
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

// Light/dark theme: follows the system setting until the visitor picks one,
// then remembers their choice.
export default function useTheme() {
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "light" ? "#f7f9fc" : "#070b16");
  }, [theme]);

  const toggle = () =>
    setTheme((t) => {
      const next = t === "light" ? "dark" : "light";
      try {
        localStorage.setItem(KEY, next);
      } catch {
        /* private mode: theme still switches for this visit */
      }
      return next;
    });

  return [theme, toggle];
}
