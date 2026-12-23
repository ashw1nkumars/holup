import { DropZone } from "./components/DropZone";
import { Hero } from "./components/Hero";
import { Rules } from "./components/Rules";
import { Usage } from "./components/Usage";

const REPO = "https://github.com/ashw1nkumars/holup";

function InkFilter() {
  return (
    <svg width="0" height="0" aria-hidden focusable="false" style={{ position: "absolute" }}>
      <filter id="ink" x="-5%" y="-8%" width="110%" height="116%">
        <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="4" result="grain" />
        <feDisplacementMap in="SourceGraphic" in2="grain" scale="2.4" result="wobble" />
        <feTurbulence type="fractalNoise" baseFrequency="0.03 0.06" numOctaves="3" seed="11" result="blot" />
        <feColorMatrix
          in="blot"
          type="matrix"
          values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -2.4 2.2"
          result="mask"
        />
        <feComposite in="wobble" in2="mask" operator="in" />
      </filter>
    </svg>
  );
}

export function App() {
  return (
    <>
      <InkFilter />
      <a className="skip" href="#main">
        Skip to content
      </a>
      <header className="topbar">
        <div className="wrap topbar-inner">
          <a className="wordmark" href="#top" aria-label="holup, back to top">
            holup
          </a>
          <nav aria-label="Primary">
            <a href="#rules">rules</a>
            <a href={REPO}>GitHub</a>
          </nav>
        </div>
      </header>
      <main id="main">
        <div className="wrap" id="top">
          <Hero />
          <DropZone />
          <Rules />
          <Usage />
        </div>
      </main>
      <footer className="footer">
        <div className="wrap">
          <p>
            MIT license. holup does not inspect tensor weights, and its checks are heuristics that can flag
            harmless files and miss deliberate evasions. A clean result is not a statement that a file is safe.
          </p>
        </div>
      </footer>
    </>
  );
}
