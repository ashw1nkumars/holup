import type { FromWorker, LoadPhase, ToWorker } from "./protocol";
import type { ScanOutcome } from "./scan";
import { ScanError } from "./scan";

export interface WorkerLike {
  postMessage(message: ToWorker): void;
  terminate(): void;
  onmessage: ((event: MessageEvent<FromWorker>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
}

export interface ScanEvents {
  onLoad?: (phase: LoadPhase, detail?: string) => void;
  onReading?: (read: number, size: number) => void;
  onAnalyzing?: () => void;
}

/** The page side of the worker: one scan at a time, with a promise per scan. */
export class ScannerClient {
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private pending: {
    id: number;
    resolve: (o: ScanOutcome) => void;
    reject: (e: Error) => void;
    events: ScanEvents;
  } | null = null;
  private loadListener: ScanEvents["onLoad"];

  constructor(private readonly make: () => WorkerLike) {}

  private ensure(): WorkerLike {
    if (this.worker) return this.worker;
    const worker = this.make();
    worker.onmessage = (event) => this.receive(event.data);
    worker.onerror = () => {
      worker.terminate();
      this.worker = null;
      this.fail(new ScanError("The scanner worker stopped unexpectedly. Reload the page and try again.", "internal"));
    };
    this.worker = worker;
    return worker;
  }

  /** Start loading the runtime ahead of the first scan. */
  warm(onLoad?: ScanEvents["onLoad"]): void {
    this.loadListener = onLoad;
    this.ensure().postMessage({ type: "warm" });
  }

  scan(source: Extract<ToWorker, { type: "scan" }>["source"], events: ScanEvents = {}): Promise<ScanOutcome> {
    if (this.pending) return Promise.reject(new ScanError("A scan is already running.", "internal"));
    const worker = this.ensure();
    const id = this.nextId++;
    return new Promise<ScanOutcome>((resolve, reject) => {
      this.pending = { id, resolve, reject, events };
      worker.postMessage({ type: "scan", id, source });
    });
  }

  /** Stop the running scan by ending the worker. The runtime reloads on the next scan. */
  cancel(): void {
    this.worker?.terminate();
    this.worker = null;
    this.fail(new ScanError("Cancelled.", "input"));
  }

  private fail(error: Error): void {
    const p = this.pending;
    this.pending = null;
    p?.reject(error);
  }

  private receive(msg: FromWorker): void {
    const p = this.pending;
    if (msg.type === "load") {
      (p?.events.onLoad ?? this.loadListener)?.(msg.phase, msg.detail);
      return;
    }
    if (!p || msg.id !== p.id) {
      return;
    }
    if (msg.type === "reading") p.events.onReading?.(msg.read, msg.size);
    else if (msg.type === "analyzing") p.events.onAnalyzing?.();
    else if (msg.type === "result") {
      this.pending = null;
      p.resolve({ report: msg.report, tensors: msg.tensors, keys: msg.keys, bytesRead: msg.bytesRead, size: msg.size });
    } else {
      this.pending = null;
      p.reject(new ScanError(msg.message, msg.kind));
    }
  }
}
