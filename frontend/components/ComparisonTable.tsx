import { compactNumber, pct, seconds, usd } from "@/lib/format";
import type {
  ConfigurationMetrics,
  ConstraintCheck,
  Configuration,
} from "@/lib/types";

interface Props {
  metrics: ConfigurationMetrics[];
  checks: ConstraintCheck[];
  configurations: Configuration[];
  winnerId: string | null;
}

export function ComparisonTable({
  metrics,
  checks,
  configurations,
  winnerId,
}: Props) {
  const checkFor = (id: string) => checks.find((c) => c.configuration_id === id);
  const configFor = (id: string) => configurations.find((c) => c.id === id);

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Configuration</th>
            <th>Model</th>
            <th>Quality</th>
            <th>Cost / req</th>
            <th>p50</th>
            <th>p95</th>
            <th title="Calls that did not complete: API error, timeout, unparseable output">
              Errors
            </th>
            <th title="Calls that completed but were flagged by an evaluator">
              Flagged
            </th>
            <th>Tokens</th>
            <th>Constraints</th>
          </tr>
        </thead>
        <tbody>
          {metrics.map((m) => {
            const check = checkFor(m.configuration_id);
            const config = configFor(m.configuration_id);
            const isWinner = m.configuration_id === winnerId;
            return (
              <tr
                key={m.configuration_id}
                className={isWinner ? "winner" : undefined}
              >
                <td>
                  <strong>{m.configuration_name}</strong>
                  {isWinner && (
                    <span className="tag-ok"> · recommended</span>
                  )}
                  {config && (
                    <div className="faint">prompt {config.prompt_version}</div>
                  )}
                </td>
                <td>
                  <span className="pill">{config?.model ?? "—"}</span>
                </td>
                <td className="num">
                  <strong>{pct(m.quality_score)}</strong>
                  {m.primary_evaluator && (
                    <div
                      className="faint"
                      title="The evaluator that produced this score"
                    >
                      {m.primary_evaluator === "llm_judge"
                        ? "judged"
                        : m.primary_evaluator.replace(/_/g, " ")}
                    </div>
                  )}
                </td>
                <td className="num">{usd(m.avg_cost_per_request)}</td>
                <td className="num">{seconds(m.p50_latency_ms)}</td>
                <td className="num">{seconds(m.p95_latency_ms)}</td>
                <td className="num">
                  {m.failure_rate > 0 ? (
                    <span className="tag-bad">{pct(m.failure_rate)}</span>
                  ) : (
                    pct(0)
                  )}
                </td>
                <td className="num">
                  {m.flagged_rate > 0 ? (
                    <span className="tag-bad">{pct(m.flagged_rate)}</span>
                  ) : (
                    pct(0)
                  )}
                </td>
                <td className="num faint">
                  {compactNumber(m.total_input_tokens)} in /{" "}
                  {compactNumber(m.total_output_tokens)} out
                </td>
                <td>
                  {!check ? (
                    <span className="faint">—</span>
                  ) : check.satisfied ? (
                    <span className="tag-ok">passes</span>
                  ) : (
                    <div className="stack">
                      {check.violations.map((v) => (
                        <span key={v} className="tag-bad faint">
                          {v}
                        </span>
                      ))}
                    </div>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
