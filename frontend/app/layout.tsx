import type { Metadata } from "next";
import { TopBar } from "@/components/TopBar";
import "./globals.css";

export const metadata: Metadata = {
  title: "PitchProbe — AI startup due diligence",
  description: "Multi-agent startup analysis with live agent streaming and human approval.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <TopBar />
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
