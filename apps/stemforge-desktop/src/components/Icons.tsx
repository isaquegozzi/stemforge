import type { SVGProps } from "react";
import type { StemKind } from "../types";

type IconProps = SVGProps<SVGSVGElement>;

/**
 * StemForge transparent geometric brand logo.
 * Four separated harmonic stem columns split by a clean precision diagonal.
 * Strictly transparent background — adapts cleanly to both Dark and Light surfaces.
 */
export function StemForgeLogo({ className = "h-7 w-7", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <rect x="8" y="24" width="8.5" height="24" rx="4.25" fill="var(--stem-drums)" />
      <rect x="21" y="14" width="8.5" height="38" rx="4.25" fill="var(--stem-bass)" />
      <rect x="34.5" y="8" width="8.5" height="48" rx="4.25" fill="var(--accent)" />
      <rect x="47.5" y="18" width="8.5" height="30" rx="4.25" fill="var(--stem-vocals)" />
      <path
        d="M5 42.5L59 21.5"
        stroke="var(--bg-surface)"
        strokeWidth="3.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** Custom snare drum + crossed sticks SVG (Drums stem). */
export function DrumsIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M5 4l14 6" />
      <path d="M19 4L5 10" />
      <ellipse cx="12" cy="13" rx="8" ry="3" />
      <path d="M4 13v5c0 1.66 3.58 3 8 3s8-1.34 8-3v-5" />
      <path d="M8.5 15.8v4.6" />
      <path d="M15.5 15.8v4.6" />
    </svg>
  );
}

/** Custom low-frequency bass clef / sub-wave SVG (Bass stem). */
export function BassIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M5 10.5A5.5 5.5 0 0 1 16 10c0 4.5-4.5 7.5-9.5 9.5" />
      <circle cx="8" cy="10" r="1.6" fill="currentColor" stroke="none" />
      <circle cx="19" cy="8.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="19" cy="13.5" r="1.2" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** Custom piano keys / harmonic accompaniment SVG (Other stem). */
export function OtherIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <rect x="3" y="5" width="18" height="14" rx="2.5" />
      <path d="M9 5v14" />
      <path d="M15 5v14" />
      <rect x="7.4" y="5" width="3.2" height="8" rx="0.8" fill="currentColor" stroke="none" />
      <rect x="13.4" y="5" width="3.2" height="8" rx="0.8" fill="currentColor" stroke="none" />
    </svg>
  );
}

/** Custom studio condenser microphone SVG (Vocals stem). */
export function VocalsIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <rect x="8.5" y="3" width="7" height="11" rx="3.5" />
      <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0" />
      <path d="M12 18v3.5" />
      <path d="M8.5 21.5h7" />
    </svg>
  );
}

export function StemIcon({
  kind,
  className = "h-4 w-4",
}: {
  kind: StemKind;
  className?: string;
}) {
  switch (kind) {
    case "Drums":
      return <DrumsIcon className={className} />;
    case "Bass":
      return <BassIcon className={className} />;
    case "Other":
      return <OtherIcon className={className} />;
    case "Vocals":
      return <VocalsIcon className={className} />;
  }
}

export function PlayIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className={className} {...props}>
      <path d="M7.5 4.8a1.2 1.2 0 0 1 1.82-1.03l11.2 6.7a1.2 1.2 0 0 1 0 2.06l-11.2 6.7A1.2 1.2 0 0 1 7.5 18.2V4.8Z" />
    </svg>
  );
}

export function PauseIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" className={className} {...props}>
      <rect x="6" y="4.5" width="4.2" height="15" rx="1.4" />
      <rect x="13.8" y="4.5" width="4.2" height="15" rx="1.4" />
    </svg>
  );
}

export function RestartIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M6 5v14" />
      <path d="M18 6.2 9.5 12 18 17.8V6.2Z" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function LoopIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M17 4l3 3-3 3" />
      <path d="M4 11V9a2 2 0 0 1 2-2h14" />
      <path d="M7 20l-3-3 3-3" />
      <path d="M20 13v2a2 2 0 0 1-2 2H4" />
    </svg>
  );
}

/** Classic mechanical pendulum metronome SVG. */
export function MetronomeIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M5.5 20 9.6 4.5a1.5 1.5 0 0 1 1.45-1.1h1.9a1.5 1.5 0 0 1 1.45 1.1L18.5 20a1 1 0 0 1-.97 1.25H6.47a1 1 0 0 1-.97-1.25Z" />
      <path d="M12 16.5 17 7" />
      <circle cx="15.3" cy="10.2" r="1.35" fill="currentColor" stroke="none" />
      <path d="M8.5 17h7" />
    </svg>
  );
}

export function OpenFileIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M3.5 7.5A2 2 0 0 1 5.5 5.5h4l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2v-10Z" />
    </svg>
  );
}

export function ExportIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M12 4v11" />
      <path d="M8 11.5 12 15.5l4-4" />
      <path d="M4.5 17.5v1a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-1" />
    </svg>
  );
}

export function SunIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <circle cx="12" cy="12" r="4" />
      <path d="M12 3v2M12 19v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M3 12h2M19 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
    </svg>
  );
}

export function MoonIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z" />
    </svg>
  );
}

export function CloseIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M6 6l12 12M18 6 6 18" />
    </svg>
  );
}

export function ResetIcon({ className = "h-3.5 w-3.5", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M4 12a8 8 0 1 0 2.3-5.6L4 8.7" />
      <path d="M4 4v4.7h4.7" />
    </svg>
  );
}

export function VolumeIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M11 6 6.5 9.5H3.5v5h3L11 18V6Z" />
      <path d="M15 9.2a4 4 0 0 1 0 5.6" />
      <path d="M17.8 6.8a7.4 7.4 0 0 1 0 10.4" />
    </svg>
  );
}

export function CheckCircleIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <circle cx="12" cy="12" r="9" />
      <path d="m8.5 12.2 2.3 2.3 4.7-5" />
    </svg>
  );
}

export function EngineIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <rect x="6" y="6" width="12" height="12" rx="2.5" />
      <rect x="9.5" y="9.5" width="5" height="5" rx="1" />
      <path d="M9.5 3v3M14.5 3v3M9.5 18v3M14.5 18v3M3 9.5h3M3 14.5h3M18 9.5h3M18 14.5h3" />
    </svg>
  );
}

export function AlertIcon({ className = "h-4 w-4", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M10.3 4.3 2.5 18a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 4.3a2 2 0 0 0-3.4 0Z" />
      <path d="M12 9.5v4.5" />
      <circle cx="12" cy="17.2" r="0.8" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function UploadDropIcon({ className = "h-6 w-6", ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
      {...props}
    >
      <path d="M12 16V5" />
      <path d="M8 9l4-4 4 4" />
      <path d="M4.5 15.5v2a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-2" />
    </svg>
  );
}
