import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  applyColorSchemeMeta,
  readStoredScheme,
  resolveCurrentTheme,
  toggleColorScheme,
} from "../theme";

function createMockEnvironment(systemDark: boolean, throwOnStorage = false) {
  const store = new Map<string, string>();
  const meta = { content: "light dark" };

  const localStorageMock = {
    getItem: vi.fn((key: string) => {
      if (throwOnStorage) throw new Error("blocked");
      return store.get(key) ?? null;
    }),
    setItem: vi.fn((key: string, val: string) => {
      if (throwOnStorage) throw new Error("blocked");
      store.set(key, val);
    }),
    removeItem: vi.fn((key: string) => {
      if (throwOnStorage) throw new Error("blocked");
      store.delete(key);
    }),
  };

  vi.stubGlobal("window", {
    localStorage: localStorageMock,
    matchMedia: vi.fn(() => ({
      matches: systemDark,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    })),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });

  vi.stubGlobal("document", {
    querySelector: vi.fn(() => meta),
  });

  return { store, meta };
}

describe("theme color-scheme management", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("follows system preference by default and removes override when toggled back", () => {
    const { store, meta } = createMockEnvironment(true);

    expect(readStoredScheme()).toBeNull();
    expect(resolveCurrentTheme()).toBe("dark");

    // 1st toggle: dark (system) -> light (diverges from system => stored literally)
    expect(toggleColorScheme()).toBe("light");
    expect(store.get("color-scheme")).toBe("light");
    expect(meta.content).toBe("light");

    // 2nd toggle: light -> dark (matches current system => removes override, restores "light dark")
    expect(toggleColorScheme()).toBe("dark");
    expect(store.has("color-scheme")).toBe(false);
    expect(meta.content).toBe("light dark");
  });

  it("applies meta sync cleanly and still toggles when localStorage throws", () => {
    const { meta } = createMockEnvironment(false, true);

    applyColorSchemeMeta("dark");
    expect(meta.content).toBe("dark");
    expect(resolveCurrentTheme()).toBe("dark");

    // Toggle back to light (matches system => meta returns to "light dark")
    expect(toggleColorScheme()).toBe("light");
    expect(meta.content).toBe("light dark");

    // Toggle to dark again cleanly even with blocked storage
    expect(toggleColorScheme()).toBe("dark");
    expect(meta.content).toBe("dark");
  });
});
