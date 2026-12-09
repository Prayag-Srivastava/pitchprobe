"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { getToken, setToken } from "@/lib/api";
import { Icon, Logo } from "./Icon";

export function TopBar() {
  const router = useRouter();
  const pathname = usePathname();
  const [authed, setAuthed] = useState(false);
  useEffect(() => setAuthed(!!getToken()), [pathname]);
  if (pathname === "/" || pathname === "/login") return null; // these pages draw their own chrome

  return (
    <header className="topbar">
      <Link href={authed ? "/dashboard" : "/"} className="brand">
        <Logo size={26} /> <span>Pitch<b>Probe</b></span>
      </Link>
      <nav className="topnav">
        {authed && <Link href="/dashboard" className={pathname === "/dashboard" ? "on" : ""}>Analyses</Link>}
        <a href="https://github.com/Prayag-Srivastava/pitchprobe" target="_blank" rel="noreferrer"><Icon name="github" size={16} /> Source</a>
        {authed && (
          <button className="btn btn-ghost sm" onClick={() => { setToken(null); router.push("/login"); }}>
            <Icon name="logout" size={15} /> Sign out
          </button>
        )}
      </nav>
    </header>
  );
}
