import { api, ApiError } from "@/lib/api";
import { dateTime } from "@/lib/format";
import { DatasetUpload } from "@/components/DatasetUpload";
import type { DatasetSummary } from "@/lib/types";

export const dynamic = "force-dynamic";

export default async function DatasetsPage() {
  let datasets: DatasetSummary[] = [];
  let error: string | null = null;
  try {
    datasets = await api.listDatasets();
  } catch (cause) {
    error =
      cause instanceof ApiError ? cause.message : "Failed to load datasets.";
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Datasets</h1>
          <p className="subtitle">
            Evaluation data: each item pairs an input with its expected output.
          </p>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}

      <DatasetUpload />

      <div className="section">
        <h2>Available datasets</h2>
        {datasets.length === 0 ? (
          <div className="empty">
            <p>No datasets yet.</p>
            <p className="faint">
              Upload a JSONL file above to get started.
            </p>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Version</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((dataset) => (
                  <tr key={dataset.id}>
                    <td>
                      <strong>{dataset.name}</strong>
                      <div className="faint mono">{dataset.id}</div>
                    </td>
                    <td>
                      <span className="pill">{dataset.version}</span>
                    </td>
                    <td className="faint">{dateTime(dataset.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
