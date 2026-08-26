import Link from "next/link";
import { notFound } from "next/navigation";
import { api, ApiError } from "@/lib/api";
import { dateTime, pct, seconds, titleCase, usd } from "@/lib/format";
import { StatusBadge } from "@/components/StatusBadge";
import { ClassificationReport } from "@/components/ClassificationReport";
import { ComparisonTable } from "@/components/ComparisonTable";
import { FailureAnalysis } from "@/components/FailureAnalysis";
import { RunControl } from "@/components/RunControl";
import type { Constraints } from "@/lib/types";

export const dynamic = "force-dynamic";

function constraintList(constraints: Constraints): string[] {
  const parts: string[] = [];
  if (constraints.min_quality !== undefined)
    parts.push(`quality ≥ ${pct(constraints.min_quality)}`);
  if (constraints.max_cost_per_request !== undefined)
    parts.push(`cost ≤ ${usd(constraints.max_cost_per_request)}/req`);
  if (constraints.max_p95_latency_s !== undefined)
    parts.push(`p95 ≤ ${constraints.max_p95_latency_s}s`);
  if (constraints.max_failure_rate !== undefined)
    parts.push(`failures ≤ ${pct(constraints.max_failure_rate)}`);
  return parts;
}

export default async function ExperimentDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;

  let experiment;
  try {
    experiment = await api.getExperiment(id);
  } catch (cause) {
    if (cause instanceof ApiError && cause.status === 404) notFound();
    return (
      <div className="banner error">
        {cause instanceof ApiError
          ? cause.message
          : "Failed to load the experiment."}
      </div>
    );
  }

  const [results, failures] = await Promise.all([
    api.getResults(id).catch(() => null),
    api.getFailures(id).catch(() => []),
  ]);

  const recommendation = results?.recommendation ?? null;
  const metrics = results?.metrics ?? [];
  const checks = recommendation?.metrics_snapshot?.constraint_checks ?? [];
  const winnerId = recommendation?.configuration_id ?? null;
  const winner = metrics.find((m) => m.configuration_id === winnerId);
  const constraints = constraintList(experiment.constraints);

  return (
    <>
      <div className="page-head">
        <div>
          <Link href="/" className="faint">
            ← Experiments
          </Link>
          <h1 style={{ marginTop: 6 }}>{experiment.name}</h1>
          <div className="row">
            <StatusBadge status={experiment.status} />
            <span className="muted">{titleCase(experiment.task_type)}</span>
            <span className="faint">{dateTime(experiment.created_at)}</span>
          </div>
          {experiment.description && (
            <p className="subtitle" style={{ marginTop: 8 }}>
              {experiment.description}
            </p>
          )}
        </div>
        <RunControl experimentId={experiment.id} status={experiment.status} />
      </div>

      {experiment.status === "failed" && experiment.error && (
        <div className="banner error">
          <strong>Run failed.</strong> {experiment.error}
        </div>
      )}

      {experiment.status === "created" && (
        <div className="banner info">
          This experiment has not run yet. Start a run to produce metrics and a
          recommendation.
        </div>
      )}

      <div className="section">
        <div className="card">
          <h2>Setup</h2>
          <div className="grid-3">
            <div>
              <div className="faint">Constraints</div>
              {constraints.length ? (
                <div className="stack">
                  {constraints.map((c) => (
                    <span key={c} className="mono">
                      {c}
                    </span>
                  ))}
                </div>
              ) : (
                <span className="muted">None</span>
              )}
            </div>
            <div>
              <div className="faint">Priority</div>
              <span className="mono">{experiment.priority.join(" → ")}</span>
            </div>
            <div>
              <div className="faint">Judge</div>
              <span className="mono">
                {experiment.judge_model ?? "auto (differs from generator)"}
              </span>
            </div>
          </div>
        </div>
      </div>

      {winner && (
        <div className="section">
          <div className="stat-row">
            <div className="stat">
              <div className="k">Best quality</div>
              <div className="v">{pct(winner.quality_score)}</div>
            </div>
            <div className="stat">
              <div className="k">Cost / request</div>
              <div className="v">{usd(winner.avg_cost_per_request)}</div>
            </div>
            <div className="stat">
              <div className="k">p95 latency</div>
              <div className="v">{seconds(winner.p95_latency_ms)}</div>
            </div>
            <div className="stat">
              <div className="k">Total cost</div>
              <div className="v">{usd(winner.total_cost)}</div>
            </div>
            <div className="stat">
              <div className="k">Cases</div>
              <div className="v">{winner.total_cases}</div>
            </div>
          </div>
        </div>
      )}

      {recommendation && (
        <div className="section">
          <div className={`rec ${winnerId ? "" : "none"}`}>
            <div className="rec-label">
              {winnerId ? "Recommended configuration" : "No valid configuration"}
            </div>
            {winner && <div className="rec-name">{winner.configuration_name}</div>}
            <p className="rec-reason">{recommendation.reason}</p>
          </div>
        </div>
      )}

      {metrics.length > 0 && (
        <div className="section">
          <h2>Configuration comparison</h2>
          <ComparisonTable
            metrics={metrics}
            checks={checks}
            configurations={experiment.configurations}
            winnerId={winnerId}
          />
        </div>
      )}

      <ClassificationReport metrics={metrics} />

      <div className="section">
        <h2>Failure analysis</h2>
        <FailureAnalysis
          failures={failures}
          configurations={experiment.configurations}
        />
      </div>

      <div className="section">
        <h2>Configurations</h2>
        {experiment.configurations.map((config) => (
          <div className="card" key={config.id}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <div className="row">
                <strong>{config.name}</strong>
                <span className="pill">{config.provider}</span>
                <span className="pill">{config.model}</span>
                <span className="pill">prompt {config.prompt_version}</span>
                {config.effort && (
                  <span className="pill">effort {config.effort}</span>
                )}
                {config.provider !== "anthropic" && (
                  <span className="pill">temp {config.temperature}</span>
                )}
                <span className="pill">{config.output_format}</span>
                {config.output_format === "json" && (
                  <span
                    className="pill"
                    title={
                      config.output_schema
                        ? "Structured output enforced by the provider"
                        : "JSON requested but not constrained — no field is guaranteed"
                    }
                  >
                    {config.output_schema ? "schema enforced" : "no schema"}
                  </span>
                )}
              </div>
              {config.locked && (
                <span className="faint" title="Frozen for reproducibility">
                  locked
                </span>
              )}
            </div>
            {config.system_prompt && (
              <>
                <div className="faint" style={{ marginTop: 10 }}>
                  System prompt
                </div>
                <pre className="snippet">{config.system_prompt}</pre>
              </>
            )}
            <div className="faint" style={{ marginTop: 10 }}>
              Prompt template
            </div>
            <pre className="snippet">{config.prompt_template}</pre>
          </div>
        ))}
      </div>
    </>
  );
}
