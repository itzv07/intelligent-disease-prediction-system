import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  ClipboardCheck,
  Info,
  Menu,
  Moon,
  ShieldAlert,
  Stethoscope,
  Sun,
  X,
} from "lucide-react";

interface LayoutProps {
  children: ReactNode;
  selectedCount: number;
}

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: Activity },
  { to: "/assess", label: "Symptom Assessment", icon: Stethoscope },
  { to: "/review", label: "Review", icon: ClipboardCheck },
  { to: "/results", label: "Results", icon: BarChart3 },
  { to: "/model-info", label: "Model Info", icon: Info },
  { to: "/about", label: "Limitations", icon: ShieldAlert },
];

export function Layout({ children, selectedCount }: LayoutProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [isDark, setIsDark] = useState(() => {
    if (typeof window === "undefined") return false;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
  }, [isDark]);

  return (
    <div className="min-h-screen flex flex-col bg-[var(--color-bg)] text-[var(--color-fg)] transition-colors duration-200">
      {/* Persistent Educational & Medical Safety Banner */}
      <div
        role="banner"
        className="bg-[var(--color-banner-bg)] text-[var(--color-banner-fg)] border-b border-[var(--color-border)] px-4 py-2.5 text-xs sm:text-sm"
      >
        <div className="max-w-6xl mx-auto flex items-center gap-2.5">
          <AlertTriangle
            className="h-4 w-4 text-[var(--color-banner-accent)] shrink-0"
            aria-hidden="true"
          />
          <p className="leading-snug">
            <strong className="font-semibold text-[var(--color-banner-accent)]">
              Educational Research Prototype Only:
            </strong>{" "}
            Not a medical device. Outputs do not diagnose, confirm, rule out, or treat any disease.
            For urgent symptoms, seek immediate professional emergency care.
          </p>
        </div>
      </div>

      {/* Top Navigation */}
      <header className="sticky top-0 z-30 bg-[var(--color-surface)] border-b border-[var(--color-border)]">
        <div className="max-w-6xl mx-auto px-4 h-16 flex items-center justify-between gap-4">
          <NavLink
            to="/"
            className="flex items-center gap-3 font-semibold text-[var(--color-fg)] tracking-tight"
          >
            <span className="inline-flex h-8 w-8 items-center justify-center bg-[var(--color-primary)] text-[var(--color-primary-fg)]">
              <Activity className="h-4 w-4" aria-hidden="true" />
            </span>
            <span className="text-sm sm:text-base font-bold tracking-tight uppercase">
              Symptom ML{" "}
              <span className="font-normal text-[var(--color-muted-fg)]">/ Research Lab</span>
            </span>
          </NavLink>

          <nav aria-label="Main navigation" className="hidden md:flex items-center gap-1">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  `inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium border-b-2 transition-colors ${
                    isActive
                      ? "border-[var(--color-primary)] text-[var(--color-fg)]"
                      : "border-transparent text-[var(--color-muted-fg)] hover:text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)]"
                  }`
                }
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
                {to === "/review" && selectedCount > 0 && (
                  <span className="ml-0.5 inline-flex items-center justify-center bg-[var(--color-primary)] px-1.5 py-0.5 text-[11px] font-semibold tabular-nums text-[var(--color-primary-fg)]">
                    {selectedCount}
                  </span>
                )}
              </NavLink>
            ))}
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setIsDark((prev) => !prev)}
              aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
              aria-pressed={isDark}
              className="inline-flex h-10 w-10 items-center justify-center border border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)] transition-colors"
            >
              {isDark ? (
                <Sun className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Moon className="h-4 w-4" aria-hidden="true" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setMobileMenuOpen((open) => !open)}
              className="md:hidden inline-flex h-10 w-10 items-center justify-center border border-[var(--color-border)] text-[var(--color-fg)] hover:bg-[var(--color-surface-subtle)]"
              aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <nav
            aria-label="Mobile navigation"
            className="md:hidden border-t border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-3 space-y-1"
          >
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                onClick={() => setMobileMenuOpen(false)}
                className={({ isActive }) =>
                  `flex items-center justify-between px-3 py-2.5 text-sm font-medium border-l-2 ${
                    isActive
                      ? "border-[var(--color-primary)] bg-[var(--color-surface-subtle)] text-[var(--color-fg)]"
                      : "border-transparent text-[var(--color-muted-fg)] hover:bg-[var(--color-surface-subtle)]"
                  }`
                }
              >
                <span className="flex items-center gap-2">
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  {label}
                </span>
                {to === "/review" && selectedCount > 0 && (
                  <span className="bg-[var(--color-primary)] px-2 py-0.5 text-xs tabular-nums text-[var(--color-primary-fg)]">
                    {selectedCount}
                  </span>
                )}
              </NavLink>
            ))}
          </nav>
        )}
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 py-10">{children}</main>

      <footer className="border-t border-[var(--color-border)] bg-[var(--color-surface)] py-5 px-4 text-xs text-[var(--color-muted-fg)]">
        <div className="max-w-6xl mx-auto flex flex-col sm:flex-row justify-between gap-2">
          <p>
            Intelligent Disease Prediction System — Educational ML Research Prototype. Zero patient
            data stored.
          </p>
          <p>Public benchmark data is not clinically validated.</p>
        </div>
      </footer>
    </div>
  );
}
