import { useEffect, useRef, useState } from "react";
import { CheckIcon, CopyIcon, CrossIcon } from "./Icons";

async function writeClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // Insecure context or denied permission: fall back to a hidden selection.
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    area.remove();
    return ok;
  }
}

export function CopyButton({ text, label }: { text: string; label: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const timer = useRef<number>(0);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const onClick = async () => {
    const ok = await writeClipboard(text);
    setState(ok ? "copied" : "failed");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setState("idle"), 1800);
  };

  return (
    <button type="button" className="copy" onClick={onClick} aria-label={label}>
      {state === "copied" ? <CheckIcon /> : state === "failed" ? <CrossIcon /> : <CopyIcon />}
      <span className="copy-text" aria-live="polite">
        {state === "copied" ? "copied" : state === "failed" ? "select and copy" : "copy"}
      </span>
    </button>
  );
}
