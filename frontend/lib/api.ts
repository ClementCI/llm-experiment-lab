import type {
  Dataset,
  DatasetSummary,
  Experiment,
  ExperimentResults,
  Failure,
} from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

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
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
      cache: "no-store",
    });
  } catch (cause) {
    throw new ApiError(
      `Cannot reach the API at ${API_URL}. Is the backend running?`,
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
