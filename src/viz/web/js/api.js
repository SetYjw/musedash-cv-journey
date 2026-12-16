/**
 * HTTP API client with AbortController cancellation and structured errors.
 * Routes follow spec §00 R-4 (no /v3 prefix).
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

export function abortInFlightTrace() {
  if (traceController) {
    traceController.abort();
    traceController = null;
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

export function fetchSnippet({ ref, revision, signal }) {
  const params = new URLSearchParams({ ref });
  if (revision) params.set("revision", revision);
  return requestJson(`/api/snippet?${params.toString()}`, { signal });
}

export function fetchProbe({ probe_id, mode = "auto", signal }) {
  return requestJson("/api/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ probe_id, mode }),
    signal,
  });
}
