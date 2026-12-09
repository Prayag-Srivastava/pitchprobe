import type { Metadata, Viewport } from "next";
import { TopBar } from "@/components/TopBar";
import "./globals.css";

export const metadata: Metadata = {
  title: "PitchProbe: AI startup due diligence by a team of agents",
  description:
    "Six cooperating AI agents research a startup in parallel, fact-check each other, debate bull vs bear, and write an investment memo while you watch.",
};

export const viewport: Viewport = { themeColor: "#07080d" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="bg-grid" aria-hidden />
        <TopBar />
        {children}
      </body>
    </html>
  );
}
