import { useEffect, useRef, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { ArrowUpRight, LockKeyhole } from "lucide-react";
import { auth } from "./api";

export function Wave() {
  const ref = useRef<HTMLCanvasElement>(null),
    reduce = useReducedMotion();
  useEffect(() => {
    const cv = ref.current!,
      ctx = cv.getContext("2d")!;
    let t = 0,
      frame = 0,
      last = 0,
      w = 0,
      h = 0,
      x = 0.5,
      y = 0.5;
    function draw(now: number) {
      if (!reduce) frame = requestAnimationFrame(draw);
      if (now && now - last < 42) return;
      last = now;
      t += 0.009;
      ctx.clearRect(0, 0, w, h);
      const step = w < 650 ? 9 : 12;
      for (let k = 0; k < 2; k++) {
        const color = k ? "4,139,146" : "42,164,219";
        for (let j = 0; j < 36; j++) {
          const q = j / 35;
          const line = new Path2D();
          for (let i = -1; i < w / step + 2; i++) {
            const u = (i * step) / w;
            const v = k ? u : 1 - u;
            const height =
              0.56 +
              0.24 * Math.sin(v * 6.5 - 1.5 + q * 0.9 + t) +
              0.19 * q +
              0.05 * Math.sin(v * 11 + q * 3 + t + x) +
              0.04 * (y - 0.5);
            const px = i * step,
              py = height * h + (k ? 0 : -h * 0.19);
            line.lineTo(px, py);
            if (j % 2 === 0 && (i % 2 === 0 || j % 6 === 0)) {
              const accent = (i * 13 + j * 29 + k) % 137 === 0;
              ctx.fillStyle =
                "rgba(" +
                color +
                "," +
                (accent ? 0.8 : 0.21 + 0.19 * Math.sin(q * 3)) +
                ")";
              ctx.beginPath();
              ctx.arc(px, py, accent ? 3.5 : 1, 0, 7);
              ctx.fill();
            }
          }
          ctx.strokeStyle =
            "rgba(" + color + "," + (j % 6 === 0 ? 0.18 : 0.055) + ")";
          ctx.stroke(line);
        }
      }
    }
    function resize() {
      const dpr = Math.min(1.5, devicePixelRatio);
      w = cv.clientWidth;
      h = cv.clientHeight;
      cv.width = w * dpr;
      cv.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (reduce) draw(0);
    }
    function move(e: PointerEvent) {
      x = e.clientX / w;
      y = e.clientY / h;
    }
    resize();
    if (!reduce) draw(0);
    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", move);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", move);
    };
  }, [reduce]);
  return <canvas ref={ref} className="wave" aria-hidden />;
}
export function Bird({ size = 40 }: { size?: number }) {
  return (
    <img src="/finch.svg" width={size} height={size} className="bird" alt="" />
  );
}
export default function Login() {
  const [busy, set] = useState(false),
    [error, fail] = useState(
      location.hash.includes("error=")
        ? "Sign-in was interrupted. Try again."
        : "",
    );
  async function login() {
    if (!auth) return;
    set(true);
    fail("");
    try {
      sessionStorage.setItem(
        "finch-return",
        location.pathname + location.search,
      );
      const r = await auth.auth.signInWithOAuth({
        provider: "google",
        options: { redirectTo: location.origin + "/" },
      });
      if (r.error) throw r.error;
    } catch {
      fail("Could not start Google sign-in. Check the Supabase configuration.");
      set(false);
    }
  }
  return (
    <main className="login">
      <Wave />
      <div className="loginBrand">
        <Bird size={36} />
        Finch <span>Research Lab</span>
      </div>
      <motion.section
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        className="loginCard"
      >
        <div className="sigil">
          <Bird size={78} />
        </div>
        <h1>
          From hypothesis
          <br />
          to <em>evidence.</em>
        </h1>
        <p>
          Your autonomous machine learning
          <br />
          research laboratory.
        </p>
        <button className="google" disabled={busy || !auth} onClick={login}>
          <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden>
            <path
              fill="#4285F4"
              d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.09-1.92 3.27-4.75 3.27-8.1Z"
            />
            <path
              fill="#34A853"
              d="M12 23c2.97 0 5.46-.98 7.29-2.66l-3.57-2.77c-.99.66-2.25 1.06-3.72 1.06-2.86 0-5.29-1.93-6.16-4.53H2.16v2.84A11 11 0 0 0 12 23Z"
            />
            <path
              fill="#FBBC05"
              d="M5.84 14.09a6.63 6.63 0 0 1 0-4.18V7.07H2.16a11 11 0 0 0 0 9.86Z"
            />
            <path
              fill="#EA4335"
              d="M12 5.38c1.62 0 3.06.56 4.2 1.64l3.15-3.15A10.56 10.56 0 0 0 12 1a11 11 0 0 0-9.84 6.07l3.68 2.84C6.71 7.31 9.14 5.38 12 5.38Z"
            />
          </svg>
          {busy ? "Connecting…" : "Continue with Google"}
        </button>
        {!auth ? (
          <small role="status">
            Set the Supabase URL and public key in <code>.env.local</code> to
            enable sign-in.
          </small>
        ) : (
          <small>
            <LockKeyhole size={13} /> Sign in to access your research workspace
          </small>
        )}
        {error && (
          <p className="warning" role="alert">
            {error}
          </p>
        )}
      </motion.section>
      <footer>
        {[
          ["Privacy", import.meta.env.VITE_PRIVACY_URL],
          ["Terms", import.meta.env.VITE_TERMS_URL],
        ].map(([label, url]) =>
          url?.startsWith("https://") ? (
            <a key={label} href={url}>
              {label}
              <ArrowUpRight size={13} />
            </a>
          ) : null,
        )}
      </footer>
    </main>
  );
}
