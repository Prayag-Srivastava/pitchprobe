import type { IconName } from "@/lib/agents";

type Extra = "arrow" | "upload" | "doc" | "bolt" | "logout" | "send" | "copy" | "download" | "search" | "x" | "play" | "github" | "clock" | "plus";

export const PATHS: Record<IconName | Extra, string> = {
  shield: "M12 3l7 3v6c0 4.5-3 8-7 9-4-1-7-4.5-7-9V6l7-3z M9 12l2 2 4-4",
  compass: "M12 21a9 9 0 100-18 9 9 0 000 18z M15.5 8.5l-2 5-5 2 2-5 5-2z",
  chart: "M4 20V10 M10 20V4 M16 20v-7 M22 20H2",
  alert: "M12 3l9.5 17h-19L12 3z M12 10v4 M12 17.5v.01",
  users: "M9 11a3.5 3.5 0 100-7 3.5 3.5 0 000 7z M2.5 20c.8-3.5 3.4-5.5 6.5-5.5s5.7 2 6.5 5.5 M16 4.5a3.5 3.5 0 010 6.5 M18 14.5c2 .7 3.2 2.6 3.5 5.5",
  check: "M12 21a9 9 0 100-18 9 9 0 000 18z M8 12.5l2.8 2.8L16.5 9.5",
  gavel: "M14 4l6 6 M11 7l6 6 M12.5 5.5l-5 5 4.5 4.5 5-5 M9.5 13L3 19.5 M13 21h8",
  scale: "M12 3v18 M5 21h14 M4 8l-2.5 6a3.5 3.5 0 007 0L6 8 M18 8l-2.5 6a3.5 3.5 0 007 0L20 8 M4 7h16",
  hand: "M8 13V5.5a1.5 1.5 0 013 0V11 M11 10V4a1.5 1.5 0 013 0v6 M14 10.5V6a1.5 1.5 0 013 0v7c0 4.5-3 8-7 8-3 0-4.5-1.5-6-4l-2-3.5a1.5 1.5 0 012.5-1.5L8 13",
  pen: "M4 20l4-1 11-11-3-3L5 16l-1 4z M14 7l3 3",
  sparkle: "M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z M19 16l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7.7-2z",
  arrow: "M5 12h14 M13 6l6 6-6 6",
  upload: "M12 16V4 M7 9l5-5 5 5 M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3",
  doc: "M7 3h7l5 5v12a1 1 0 01-1 1H7a1 1 0 01-1-1V4a1 1 0 011-1z M14 3v5h5 M9 13h6 M9 17h6",
  bolt: "M13 2L4 14h7l-1 8 9-12h-7l1-8z",
  logout: "M15 4h4a1 1 0 011 1v14a1 1 0 01-1 1h-4 M10 17l5-5-5-5 M15 12H3",
  send: "M4 12l16-8-6 16-2.5-6.5L4 12z",
  copy: "M9 9h11v11H9z M5 15H4V4h11v1",
  download: "M12 4v12 M7 11l5 5 5-5 M4 20h16",
  search: "M11 18a7 7 0 100-14 7 7 0 000 14z M20 20l-4-4",
  x: "M6 6l12 12 M18 6L6 18",
  play: "M7 4l13 8-13 8V4z",
  github: "M9 19c-4.5 1.5-4.5-2.5-6-3 M15 22v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 00-1.3-3.2 4.2 4.2 0 00-.1-3.2s-1.1-.3-3.5 1.3a12 12 0 00-6.2 0C6.5 3.8 5.4 4.1 5.4 4.1a4.2 4.2 0 00-.1 3.2A4.6 4.6 0 004 10.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V22",
  clock: "M12 21a9 9 0 100-18 9 9 0 000 18z M12 7v5l3 2",
  plus: "M12 5v14 M5 12h14",
};

export function Icon({ name, size = 18, stroke = 1.8, className }: { name: IconName | Extra; size?: number; stroke?: number; className?: string }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={stroke} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d={PATHS[name]} />
    </svg>
  );
}

/** The mark: three committee members, joined; one of them (you) holds the final say. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <path d="M8 9L24 9L16 24Z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" />
      <circle cx="8" cy="9" r="4" fill="currentColor" />
      <circle cx="24" cy="9" r="4" fill="currentColor" />
      <circle cx="16" cy="24" r="4" fill="var(--signal)" />
    </svg>
  );
}

/** Logo plus wordmark. */
export function Wordmark({ size = 24 }: { size?: number }) {
  return (
    <span className="wordmark"><Logo size={size} /><span>PitchProbe</span></span>
  );
}
