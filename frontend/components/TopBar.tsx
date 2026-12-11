"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { getToken, setToken } from "@/lib/api";
import { Icon, Wordmark } from "./Icon";

export function TopBar() {
  const router = useRouter();
  const pathname = usePathname();
  const [authed, setAuthed] = useState(false);
  useEffect(() => setAuthed(!!getToken()), [pathname]);
  if (pathname === "/" || pathname === "/login") return null; // these pages draw their own chrome

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <Link href={authed ? "/dashboard" : "/"} className="brand"><Wordmark /></Link>
        <nav className="topnav">
          {authed && <Link href="/dashboard" className={pathname === "/dashboard" ? "on" : ""}>Analyses</Link>}
          <Link href="/demo" className={`hide-sm ${pathname === "/demo" ? "on" : ""}`}>Recorded run</Link>
          <a href="https://github.com/Prayag-Srivastava/pitchprobe" target="_blank" rel="noreferrer"><Icon name="github" size={15} /> <span className="hide-sm">Source</span></a>
          {authed && (
            <button className="link-btn" onClick={() => { setToken(null); router.push("/login"); }}>
              Sign out
            </button>
          )}
        </nav>
      </div>
    </header>
  );
}
