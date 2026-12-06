/**
 * Theme preference management using native `<meta name="color-scheme">` and CSS `light-dark()`.
 *
 * Follows the 2-state persistent toggle model:
 * - Default (no localStorage entry): follows OS `prefers-color-scheme` (`content="light dark"`).
 * - Override (`"light"` | `"dark"`): stored only when diverging from the current OS preference;
 *   toggling back to match the current OS removes the stored override so OS tracking resumes.
 */

export type ResolvedTheme = "light" | "dark";
export type StoredScheme = "light" | "dark" | null;

const STORAGE_KEY = "color-scheme";

function getSystemTheme(): ResolvedTheme {
  if (typeof window === "undefined" || !window.matchMedia) {
    return "dark";
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function readMetaScheme(): StoredScheme {
  if (typeof document === "undefined") {
    return null;
  }
  const content = document
    .querySelector<HTMLMetaElement>('meta[name="color-scheme"]')
    ?.content.trim();
  return content === "light" || content === "dark" ? content : null;
}

export function readStoredScheme(): StoredScheme {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch {
    return readMetaScheme();
  }
}

export function resolveCurrentTheme(): ResolvedTheme {
  return readStoredScheme() ?? readMetaScheme() ?? getSystemTheme();
}

export function applyColorSchemeMeta(scheme: StoredScheme): void {
  if (typeof document === "undefined") {
    return;
  }
  const meta = document.querySelector<HTMLMetaElement>(
    'meta[name="color-scheme"]',
  );
  if (meta) {
    meta.content = scheme ?? "light dark";
  }
}

/** Toggle opposite of the currently rendered theme while cleanly restoring system sync when matching OS. */
export function toggleColorScheme(): ResolvedTheme {
  const current = resolveCurrentTheme();
  const target: ResolvedTheme = current === "dark" ? "light" : "dark";
  const system = getSystemTheme();

  const nextStored: StoredScheme = target === system ? null : target;
  try {
    if (nextStored === null) {
      window.localStorage.removeItem(STORAGE_KEY);
    } else {
      window.localStorage.setItem(STORAGE_KEY, nextStored);
    }
  } catch {
    // Still apply directly to `<meta>` even when storage is unavailable
  }

  applyColorSchemeMeta(nextStored);
  return target;
}

/** Subscribe to both OS theme changes (when following system) and cross-tab storage updates. */
export function subscribeThemeChanges(
  onChange: (resolved: ResolvedTheme) => void,
): () => void {
  if (typeof window === "undefined") {
    return () => {};
  }

  const mql = window.matchMedia("(prefers-color-scheme: dark)");
  const onMediaChange = () => {
    if (readStoredScheme() === null && readMetaScheme() === null) {
      onChange(getSystemTheme());
    }
  };
  const onStorage = (ev: StorageEvent) => {
    if (ev.key === STORAGE_KEY || ev.key === null) {
      const stored = readStoredScheme();
      applyColorSchemeMeta(stored);
      onChange(stored ?? getSystemTheme());
    }
  };

  mql.addEventListener("change", onMediaChange);
  window.addEventListener("storage", onStorage);
  return () => {
    mql.removeEventListener("change", onMediaChange);
    window.removeEventListener("storage", onStorage);
  };
}
