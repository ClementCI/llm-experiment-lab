import { pct } from "@/lib/format";
import type { ConfigurationMetrics } from "@/lib/types";

/**
 * Per-class precision/recall/F1 and the confusion matrix.
 *
 * Accuracy alone says how often a configuration is right; this says which
 * classes it confuses, which is usually the part you can act on.
 */
export function ClassificationReport({
  metrics,
}: {
  metrics: ConfigurationMetrics[];
}) {
  const withReports = metrics.filter((m) => m.classification);
  if (withReports.length === 0) return null;

  return (
    <div className="section">
      <h2>Per-class performance</h2>
      {withReports.map((m) => {
        const report = m.classification!;
        const labels = report.labels.map((l) => l.label);
        return (
          <div className="card" key={m.configuration_id}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <strong>{m.configuration_name}</strong>
              <div className="row">
                <span className="pill">macro F1 {report.macro_f1.toFixed(3)}</span>
                <span className="pill">micro F1 {report.micro_f1.toFixed(3)}</span>
              </div>
            </div>

            <div className="table-wrap" style={{ marginTop: 12 }}>
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Support</th>
                    <th>Predicted</th>
                  </tr>
                </thead>
                <tbody>
                  {report.labels.map((label) => (
                    <tr key={label.label}>
                      <td>
                        <strong>{label.label}</strong>
                        {label.support === 0 && (
                          <span className="faint" title="Never appears as a true label">
                            {" "}
                            · invented
                          </span>
                        )}
                      </td>
                      <td className="num">{pct(label.precision)}</td>
                      <td className="num">{pct(label.recall)}</td>
                      <td className="num">
                        <strong>{label.f1.toFixed(3)}</strong>
                      </td>
                      <td className="num faint">{label.support}</td>
                      <td className="num faint">{label.predicted}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="faint" style={{ marginTop: 14, marginBottom: 6 }}>
              Confusion matrix — rows are the true class, columns what the model
              predicted. Off-diagonal cells are the mistakes.
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>true ↓ / predicted →</th>
                    {labels.map((label) => (
                      <th key={label}>{label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {labels.map((truth) => (
                    <tr key={truth}>
                      <td>
                        <strong>{truth}</strong>
                      </td>
                      {labels.map((predicted) => {
                        const count = report.confusion[truth]?.[predicted] ?? 0;
                        const correct = truth === predicted;
                        return (
                          <td
                            key={predicted}
                            className="num"
                            style={{
                              background: count
                                ? correct
                                  ? "var(--ok-soft)"
                                  : "var(--bad-soft)"
                                : undefined,
                            }}
                          >
                            {count || <span className="faint">·</span>}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        );
      })}
    </div>
  );
}
