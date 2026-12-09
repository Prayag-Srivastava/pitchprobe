"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { getToken, setToken } from "@/lib/api";

export function TopBar() {
  const router = useRouter();
  const pathname = usePathname();
  const [authed, setAuthed] = useState(false);
  useEffect(() => setAuthed(!!getToken()), [pathname]);
  return (
    <header className="topbar">
      <Link href="/" className="brand">Pitch<span>Probe</span></Link>
      {authed && (
        <button className="btn-ghost" onClick={() => { setToken(null); router.push("/login"); }}>
          Sign out
        </button>
      )}
    </header>
  );
}
