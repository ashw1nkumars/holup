import workerUrl from "../worker/scan.worker.ts?worker&url";
import type { WorkerLike } from "./client";

/**
 * Start the scanner worker. It is created from a blob that imports the real script, because a
 * blob worker inherits this page's Content-Security-Policy and a plain script worker does not.
 */
export function createScannerWorker(): WorkerLike {
  const entry = new URL(workerUrl, location.href).href;
  const blob = new Blob([`import ${JSON.stringify(entry)};`], { type: "text/javascript" });
  return new Worker(URL.createObjectURL(blob), { type: "module", name: "holup-scanner" });
}
