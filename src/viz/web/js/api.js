/**
 * V4 HTTP API client with AbortController cancellation and structured errors.
 */

export class ApiClientError extends Error {
  constructor(status, code, message, payload = null) {
    super(message || `请求失败 (${status})`);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code || "http_error";
    this.payload = payload;
  }
}

let traceController = null;
let codeController = null;
let probeController = null;

export function abortInFlightTrace() {
  if (traceController) {
    traceController.abort();
    traceController = null;
  }
}

export function abortInFlightCode() {
  if (codeController) {
    codeController.abort();
    codeController = null;
  }
}

export function abortInFlightProbe() {
  if (probeController) {
    probeController.abort();
    probeController = null;
  }
}

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    cache: "no-store",
    ...options,
    headers: {
      Accept: "application/json",
      ...(options.headers || {}),
    },
  });

  let data = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }

  if (!res.ok) {
    const code = data?.code || (res.status === 409 ? "revision_stale" : "http_error");
    const msg = data?.error || `服务端返回状态 ${res.status}`;
    throw new ApiClientError(res.status, code, msg, data);
  }
  return data;
}

export function fetchCourse() {
  return requestJson("/api/course");
}

export function fetchProgress() {
  return requestJson("/api/progress");
}

export function fetchCode({ stage, doc, mode = "reference", step = null, revision = null }) {
  abortInFlightCode();
  const controller = new AbortController();
  codeController = controller;

  const params = new URLSearchParams({ stage, doc });
  if (mode && mode !== "reference") params.set("mode", mode);
  if (step) params.set("step", step);
  if (revision) params.set("revision", revision);

  return requestJson(`/api/code?${params.toString()}`, {
    signal: controller.signal,
  }).finally(() => {
    if (codeController === controller) codeController = null;
  });
}

export function fetchTrace({ stage, pick, seed, revision }) {
  abortInFlightTrace();
  const controller = new AbortController();
  traceController = controller;

  const body = { stage, pick, seed };
  if (revision) body.revision = revision;

  return requestJson("/api/trace", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: controller.signal,
  }).finally(() => {
    if (traceController === controller) traceController = null;
  });
}

export function fetchProbe({ probe_id, revision = null }) {
  abortInFlightProbe();
  const controller = new AbortController();
  probeController = controller;

  const body = { probe_id };
  if (revision) body.revision = revision;

  return requestJson("/api/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: controller.signal,
  }).finally(() => {
    if (probeController === controller) probeController = null;
  });
}
