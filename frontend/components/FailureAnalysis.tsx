"use client";

import { useMemo, useState } from "react";
import { asText, titleCase } from "@/lib/format";
import type { Configuration, Failure } from "@/lib/types";

export function FailureAnalysis({
  failures,
  configurations,
}: {
  failures: Failure[];
  configurations: Configuration[];
}) {
  const [category, setCategory] = useState<string>("all");
  const [configId, setConfigId] = useState<string>("all");

  const categoryCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const f of failures) {
      counts.set(f.category, (counts.get(f.category) ?? 0) + 1);
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [failures]);

  const visible = failures.filter(
    (f) =>
      (category === "all" || f.category === category) &&
      (configId === "all" || f.configuration_id === configId),
  );

  const nameFor = (id: string) =>
    configurations.find((c) => c.id === id)?.name ?? id.slice(0, 8);

  if (failures.length === 0) {
    return (
      <div className="empty">
        <p>No failures recorded.</p>
        <p className="faint">Every case produced a valid, correct output.</p>
      </div>
    );
  }

  return (
    <>
      <div className="card">
        <h2>Failure categories</h2>
        <div className="row">
          {categoryCounts.map(([name, count]) => (
            <button
              key={name}
              type="button"
              className={`btn small ${category === name ? "primary" : ""}`}
              onClick={() => setCategory(category === name ? "all" : name)}
            >
              {titleCase(name)}
              <strong>{count}</strong>
            </button>
          ))}
        </div>
        {configurations.length > 1 && (
          <div className="field" style={{ marginTop: 14, marginBottom: 0 }}>
            <label htmlFor="config-filter">Configuration</label>
            <select
              id="config-filter"
              value={configId}
              onChange={(e) => setConfigId(e.target.value)}
            >
              <option value="all">All configurations</option>
              {configurations.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      <div className="card" style={{ marginTop: 12 }}>
        <h2>
          Failed cases{" "}
          <span className="faint">
            ({visible.length} of {failures.length})
          </span>
        </h2>
        {visible.map((f, index) => (
          <details className="failure" key={`${f.run_id}-${f.category}-${index}`}>
            <summary>
              <span className="pill">{titleCase(f.category)}</span>
              <span className="muted">{nameFor(f.configuration_id)}</span>
              <span className="faint">{f.detail ?? ""}</span>
            </summary>
            <div className="diff-grid">
              <div>
                <div className="faint">Input</div>
                <pre className="snippet">{f.input}</pre>
              </div>
              <div>
                <div className="faint">Expected</div>
                <pre className="snippet">{asText(f.expected_output)}</pre>
              </div>
              <div>
                <div className="faint">Actual</div>
                <pre className="snippet">
                  {f.actual_output ?? "(no output returned)"}
                </pre>
              </div>
            </div>
          </details>
        ))}
      </div>
    </>
  );
}
