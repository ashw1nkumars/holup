import { type FromWorker, type HandlerDeps, type ToWorker, handleMessage } from "../lib/protocol";
import type { Engine } from "../lib/scan";
import { loadEngine } from "./engine";

const scope = self as unknown as {
  onmessage: ((e: MessageEvent<ToWorker>) => void) | null;
  postMessage(message: FromWorker): void;
};

let loading: Promise<Engine> | null = null;

const engine: HandlerDeps["engine"] = (onLoad) => {
  loading ??= loadEngine(onLoad).catch((e: unknown) => {
    loading = null;
    throw e;
  });
  return loading;
};

scope.onmessage = (event) => {
  void handleMessage(event.data, { post: (m) => scope.postMessage(m), engine });
};
