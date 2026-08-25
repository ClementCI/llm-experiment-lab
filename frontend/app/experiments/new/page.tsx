import Link from "next/link";
import { api, ApiError } from "@/lib/api";
import { NewExperimentForm } from "@/components/NewExperimentForm";

export const dynamic = "force-dynamic";

export default async function NewExperimentPage() {
  let datasets;
  try {
    datasets = await api.listDatasets();
  } catch (cause) {
    return (
      <div className="banner error">
        {cause instanceof ApiError
          ? cause.message
          : "Failed to load datasets."}
      </div>
    );
  }

  return (
    <>
      <div className="page-head">
        <div>
          <Link href="/" className="faint">
            ← Experiments
          </Link>
          <h1 style={{ marginTop: 6 }}>New experiment</h1>
          <p className="subtitle">
            Define constraints and the configurations to compare.
          </p>
        </div>
      </div>

      {datasets.length === 0 ? (
        <div className="empty">
          <p>No datasets available.</p>
          <p className="faint">
            An experiment needs a dataset to evaluate against.
          </p>
          <Link href="/datasets" className="btn primary" style={{ marginTop: 12 }}>
            Upload a dataset
          </Link>
        </div>
      ) : (
        <NewExperimentForm datasets={datasets} />
      )}
    </>
  );
}
