import Link from "next/link";
import { api, ApiError } from "@/lib/api";
import { dateTime, pct, titleCase } from "@/lib/format";
import { StatusBadge } from "@/components/StatusBadge";
import type { Experiment } from "@/lib/types";

export const dynamic = "force-dynamic";

/**
 * Best score is not on the list payload, so completed experiments are enriched
 * from their results. Fine at lab scale; revisit if the list ever paginates.
 */
async function withBestScores(experiments: Experiment[]) {
  return Promise.all(
    experiments.map(async (experiment) => {
      if (experiment.status !== "completed") {
        return { experiment, bestScore: null as number | null };
      }
      try {
        const results = await api.getResults(experiment.id);
        const scores = results.metrics.map((m) => m.quality_score);
        return {
          experiment,
          bestScore: scores.length ? Math.max(...scores) : null,
        };
      } catch {
        return { experiment, bestScore: null };
      }
    }),
  );
}

export default async function ExperimentsPage() {
  let rows: Awaited<ReturnType<typeof withBestScores>> = [];
  let error: string | null = null;

  try {
    rows = await withBestScores(await api.listExperiments());
  } catch (cause) {
    error =
      cause instanceof ApiError
        ? cause.message
        : "Something went wrong loading experiments.";
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Experiments</h1>
          <p className="subtitle">
            Benchmark configurations against a dataset and constraints.
          </p>
        </div>
        <Link href="/experiments/new" className="btn primary">
          New experiment
        </Link>
      </div>

      {error && <div className="banner error">{error}</div>}

      {!error && rows.length === 0 && (
        <div className="empty">
          <p>No experiments yet.</p>
          <p className="faint">
            Upload a dataset, then create an experiment to compare
            configurations.
          </p>
        </div>
      )}

      {rows.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Name</th>
                <th>Task</th>
                <th>Status</th>
                <th>Configs</th>
                <th>Best score</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ experiment, bestScore }) => (
                <tr key={experiment.id}>
                  <td>
                    <Link href={`/experiments/${experiment.id}`}>
                      <strong>{experiment.name}</strong>
                    </Link>
                    {experiment.description && (
                      <div className="faint">{experiment.description}</div>
                    )}
                  </td>
                  <td className="muted">{titleCase(experiment.task_type)}</td>
                  <td>
                    <StatusBadge status={experiment.status} />
                  </td>
                  <td className="num">{experiment.configurations.length}</td>
                  <td className="num">
                    {bestScore === null ? (
                      <span className="faint">—</span>
                    ) : (
                      pct(bestScore)
                    )}
                  </td>
                  <td className="faint">{dateTime(experiment.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
