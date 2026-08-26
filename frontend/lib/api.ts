import type {
  Dataset,
  DatasetSummary,
  Experiment,
  ExperimentResults,
  Failure,
} from "./types";

const PUBLIC_API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/**
 * The API base for the context this code is running in.
 *
 * These are genuinely different addresses under Docker. Server Components fetch
 * from inside the frontend container, where `localhost` is that container and
 * the backend is reachable only by its compose service name. The browser is not
 * on the compose network and can only use the published host port.
 *
 * NEXT_PUBLIC_API_URL is inlined into the client bundle at build time, so it has
 * to be the browser's address. INTERNAL_API_URL is read at runtime on the server
 * and defaults to the public one, which is correct outside Docker where both
 * contexts share an address.
 */
export function apiBase(): string {
  if (typeof window === "undefined") {
    return process.env.INTERNAL_API_URL ?? PUBLIC_API_URL;
  }
  return PUBLIC_API_URL;
}

export const API_URL = PUBLIC_API_URL;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const base = apiBase();
  let response: Response;
  try {
    response = await fetch(`${base}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
      cache: "no-store",
    });
  } catch (cause) {
    // Name the context: "cannot reach localhost:8000" is baffling when the
    // backend is plainly up, and the reason is that this ran server-side.
    const context = typeof window === "undefined" ? "server-side" : "browser";
    throw new ApiError(
      `Cannot reach the API at ${base} (${context}). Is the backend running?`,
      0,
    );
  }

  if (!response.ok) {
    throw new ApiError(await describeError(response), response.status);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

/** FastAPI returns `detail` as either a string or a list of validation errors. */
async function describeError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    const detail = body?.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((entry) => {
          const field = Array.isArray(entry.loc)
            ? entry.loc.filter((p: unknown) => p !== "body").join(".")
            : "";
          return field ? `${field}: ${entry.msg}` : entry.msg;
        })
        .join("; ");
    }
    return JSON.stringify(body);
  } catch {
    return `${response.status} ${response.statusText}`;
  }
}

export const api = {
  listExperiments: () => request<Experiment[]>("/experiments"),

  getExperiment: (id: string) => request<Experiment>(`/experiments/${id}`),

  createExperiment: (payload: unknown) =>
    request<Experiment>("/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runExperiment: (id: string) =>
    request<{ experiment_id: string; status: string }>(
      `/experiments/${id}/run`,
      { method: "POST" },
    ),

  getResults: (id: string) =>
    request<ExperimentResults>(`/experiments/${id}/results`),

  getFailures: (id: string) => request<Failure[]>(`/experiments/${id}/failures`),

  listDatasets: () => request<DatasetSummary[]>("/datasets"),

  getDataset: (id: string) => request<Dataset>(`/datasets/${id}`),

  createDataset: (payload: unknown) =>
    request<Dataset>("/datasets", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
