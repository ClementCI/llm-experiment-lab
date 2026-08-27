"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { api, ApiError } from "@/lib/api";
import { TASK_DEFAULTS } from "@/lib/taskDefaults";
import type { DatasetSummary, ProviderName, TaskType } from "@/lib/types";

const ANTHROPIC_MODELS = [
  "claude-haiku-4-5",
  "claude-sonnet-5",
  "claude-sonnet-4-6",
  "claude-opus-5",
];
const OPENAI_MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"];
const EFFORT_LEVELS = ["", "low", "medium", "high", "xhigh", "max"];

const DEFAULT_TASK: TaskType = "extraction";

interface ConfigDraft {
  key: number;
  name: string;
  provider: ProviderName;
  model: string;
  prompt_version: string;
  system_prompt: string;
  prompt_template: string;
  output_format: "text" | "json";
  output_schema: string;
  temperature: string;
  effort: string;
}

let nextKey = 2;

/** A config seeded from the task's defaults, using its v1 or v2 prompt. */
const configForTask = (
  task: TaskType,
  index: number,
  variant: "v1" | "v2",
): ConfigDraft => {
  const defaults = TASK_DEFAULTS[task];
  return {
    key: nextKey++,
    name: variant === "v1" ? "baseline" : "variant",
    provider: "openai",
    model: OPENAI_MODELS[0],
    prompt_version: variant,
    system_prompt: "",
    prompt_template: variant === "v1" ? defaults.promptV1 : defaults.promptV2,
    output_format: defaults.outputFormat,
    output_schema: defaults.outputSchema,
    temperature: "0",
    effort: "",
  };
};

const startingConfigs = (task: TaskType): ConfigDraft[] => [
  configForTask(task, 1, "v1"),
  configForTask(task, 2, "v2"),
];

export function NewExperimentForm({
  datasets,
}: {
  datasets: DatasetSummary[];
}) {
  const router = useRouter();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [name, setName] = useState("Invoice Extraction Benchmark");
  const [description, setDescription] = useState("");
  const [taskType, setTaskType] = useState<TaskType>(DEFAULT_TASK);
  const [datasetId, setDatasetId] = useState(datasets[0]?.id ?? "");

  const [minQuality, setMinQuality] = useState(TASK_DEFAULTS[DEFAULT_TASK].minQuality);
  const [maxCost, setMaxCost] = useState("0.03");
  const [maxLatency, setMaxLatency] = useState("10");
  const [priority, setPriority] = useState("quality,cost,latency");

  const [configs, setConfigs] = useState<ConfigDraft[]>(startingConfigs(DEFAULT_TASK));

  /**
   * Reseed the configurations when the task changes.
   *
   * Each task needs a different prompt and output format, so keeping an invoice
   * extraction prompt after switching to classification would leave a form that
   * looks configured but cannot work. The quality bar moves too: 95% is
   * reasonable for schema-constrained extraction and unrealistic for judged
   * open-ended text.
   */
  const changeTaskType = (task: TaskType) => {
    setTaskType(task);
    setConfigs(startingConfigs(task));
    setMinQuality(TASK_DEFAULTS[task].minQuality);
  };

  const allowedFormats = TASK_DEFAULTS[taskType].allowedFormats;

  const update = (key: number, patch: Partial<ConfigDraft>) =>
    setConfigs((prev) =>
      prev.map((c) => (c.key === key ? { ...c, ...patch } : c)),
    );

  const changeProvider = (key: number, provider: ProviderName) =>
    update(key, {
      provider,
      model: provider === "anthropic" ? ANTHROPIC_MODELS[0] : OPENAI_MODELS[0],
      // The knobs are mutually exclusive per provider; reset so the payload
      // never carries one the backend will reject.
      temperature: "0",
      effort: "",
    });

  /** Parses each config's schema, reporting which config is malformed. */
  const parseSchemas = (): { schemas: Map<number, unknown>; error: string | null } => {
    const schemas = new Map<number, unknown>();
    for (const [index, c] of configs.entries()) {
      if (c.output_format !== "json" || !c.output_schema.trim()) continue;
      try {
        schemas.set(c.key, JSON.parse(c.output_schema));
      } catch {
        return {
          schemas,
          error: `Configuration ${index + 1} ("${c.name}"): output schema is not valid JSON.`,
        };
      }
    }
    return { schemas, error: null };
  };

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();

    // Catch malformed JSON here rather than sending a string the API will
    // reject with a less specific message.
    const { schemas, error: schemaError } = parseSchemas();
    if (schemaError) {
      setError(schemaError);
      return;
    }

    setSubmitting(true);
    setError(null);

    const constraints: Record<string, number> = {};
    if (minQuality) constraints.min_quality = Number(minQuality);
    if (maxCost) constraints.max_cost_per_request = Number(maxCost);
    if (maxLatency) constraints.max_p95_latency_s = Number(maxLatency);

    const payload = {
      name,
      description: description || null,
      task_type: taskType,
      dataset_id: datasetId,
      constraints,
      priority: priority
        .split(",")
        .map((p) => p.trim())
        .filter(Boolean),
      configurations: configs.map((c) => ({
        name: c.name,
        provider: c.provider,
        model: c.model,
        prompt_version: c.prompt_version,
        system_prompt: c.system_prompt || null,
        prompt_template: c.prompt_template,
        output_format: c.output_format,
        output_schema: schemas.get(c.key) ?? null,
        ...(c.provider === "anthropic"
          ? c.effort
            ? { effort: c.effort }
            : {}
          : { temperature: Number(c.temperature) }),
      })),
    };

    try {
      const experiment = await api.createExperiment(payload);
      router.push(`/experiments/${experiment.id}`);
    } catch (cause) {
      setError(
        cause instanceof ApiError
          ? cause.message
          : "Failed to create the experiment.",
      );
      setSubmitting(false);
    }
  };

  return (
    <form onSubmit={submit}>
      {error && (
        <div className="banner error" style={{ marginBottom: 16 }}>
          {error}
        </div>
      )}

      <div className="card">
        <h2>Task</h2>
        <div className="field">
          <label htmlFor="name">Name</label>
          <input
            id="name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            required
          />
        </div>
        <div className="field">
          <label htmlFor="description">Description</label>
          <input
            id="description"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Optional"
          />
        </div>
        <div className="grid-2">
          <div className="field">
            <label htmlFor="task-type">Task type</label>
            <select
              id="task-type"
              value={taskType}
              onChange={(e) => changeTaskType(e.target.value as TaskType)}
            >
              {(Object.keys(TASK_DEFAULTS) as TaskType[]).map((task) => (
                <option key={task} value={task}>
                  {TASK_DEFAULTS[task].label}
                </option>
              ))}
            </select>
            <div className="hint">
              {TASK_DEFAULTS[taskType].hint} Changing this replaces the prompts
              and output settings below.
            </div>
          </div>
          <div className="field">
            <label htmlFor="dataset">Dataset</label>
            <select
              id="dataset"
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              required
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.version})
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Constraints</h2>
        <p className="hint" style={{ marginTop: -6, marginBottom: 12 }}>
          A configuration is only eligible if it satisfies every constraint.
          Leave blank to skip one.
        </p>
        <div className="grid-3">
          <div className="field">
            <label htmlFor="min-quality">Min quality (0–1)</label>
            <input
              id="min-quality"
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={minQuality}
              onChange={(e) => setMinQuality(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="max-cost">Max cost / request ($)</label>
            <input
              id="max-cost"
              type="number"
              step="0.001"
              min="0"
              value={maxCost}
              onChange={(e) => setMaxCost(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="max-latency">Max p95 latency (s)</label>
            <input
              id="max-latency"
              type="number"
              step="0.1"
              min="0"
              value={maxLatency}
              onChange={(e) => setMaxLatency(e.target.value)}
            />
          </div>
        </div>
        <div className="field" style={{ marginBottom: 0 }}>
          <label htmlFor="priority">Ranking priority</label>
          <input
            id="priority"
            value={priority}
            onChange={(e) => setPriority(e.target.value)}
          />
          <div className="hint">
            Comma-separated, most important first. Allowed: quality, cost,
            latency.
          </div>
        </div>
      </div>

      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <h2 style={{ marginBottom: 0 }}>Configurations</h2>
          <button
            type="button"
            className="btn small"
            onClick={() =>
              setConfigs((prev) => [
                ...prev,
                configForTask(taskType, prev.length + 1, "v1"),
              ])
            }
          >
            Add configuration
          </button>
        </div>

        {configs.map((config, index) => (
          <div
            key={config.key}
            style={{
              borderTop: "1px solid var(--border)",
              marginTop: 16,
              paddingTop: 16,
            }}
          >
            <div className="row" style={{ justifyContent: "space-between" }}>
              <strong className="muted">Configuration {index + 1}</strong>
              {configs.length > 1 && (
                <button
                  type="button"
                  className="btn small danger"
                  onClick={() =>
                    setConfigs((prev) =>
                      prev.filter((c) => c.key !== config.key),
                    )
                  }
                >
                  Remove
                </button>
              )}
            </div>

            <div className="grid-3" style={{ marginTop: 12 }}>
              <div className="field">
                <label>Name</label>
                <input
                  value={config.name}
                  onChange={(e) => update(config.key, { name: e.target.value })}
                  required
                />
              </div>
              <div className="field">
                <label>Provider</label>
                <select
                  value={config.provider}
                  onChange={(e) =>
                    changeProvider(config.key, e.target.value as ProviderName)
                  }
                >
                  <option value="openai">OpenAI</option>
                  <option value="anthropic">Anthropic</option>
                </select>
              </div>
              <div className="field">
                <label>Model</label>
                <select
                  value={config.model}
                  onChange={(e) => update(config.key, { model: e.target.value })}
                >
                  {(config.provider === "anthropic"
                    ? ANTHROPIC_MODELS
                    : OPENAI_MODELS
                  ).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid-3">
              <div className="field">
                <label>Prompt version</label>
                <input
                  value={config.prompt_version}
                  onChange={(e) =>
                    update(config.key, { prompt_version: e.target.value })
                  }
                />
              </div>
              <div className="field">
                <label>Output format</label>
                <select
                  value={config.output_format}
                  // Only extraction is scored against JSON. Offering it
                  // elsewhere would let you build a configuration whose output
                  // the evaluator reads as raw text, scoring near zero however
                  // good the answer is.
                  disabled={allowedFormats.length === 1}
                  onChange={(e) =>
                    update(config.key, {
                      output_format: e.target.value as "text" | "json",
                    })
                  }
                >
                  {allowedFormats.includes("json") && (
                    <option value="json">JSON</option>
                  )}
                  {allowedFormats.includes("text") && (
                    <option value="text">Text</option>
                  )}
                </select>
                {allowedFormats.length === 1 && (
                  <div className="hint">
                    {TASK_DEFAULTS[taskType].label} is scored on the model&apos;s
                    text, so JSON does not apply.
                  </div>
                )}
              </div>
              {config.provider === "anthropic" ? (
                <div className="field">
                  <label>Effort</label>
                  <select
                    value={config.effort}
                    onChange={(e) =>
                      update(config.key, { effort: e.target.value })
                    }
                  >
                    {EFFORT_LEVELS.map((level) => (
                      <option key={level} value={level}>
                        {level || "default"}
                      </option>
                    ))}
                  </select>
                  <div className="hint">
                    Anthropic has no temperature; effort is the knob.
                  </div>
                </div>
              ) : (
                <div className="field">
                  <label>Temperature</label>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    max="2"
                    value={config.temperature}
                    onChange={(e) =>
                      update(config.key, { temperature: e.target.value })
                    }
                  />
                </div>
              )}
            </div>

            <div className="field">
              <label>System prompt</label>
              <textarea
                value={config.system_prompt}
                onChange={(e) =>
                  update(config.key, { system_prompt: e.target.value })
                }
                placeholder="Optional"
                rows={2}
              />
            </div>

            <div className="field">
              <label>Prompt template</label>
              <textarea
                value={config.prompt_template}
                onChange={(e) =>
                  update(config.key, { prompt_template: e.target.value })
                }
                rows={4}
                required
              />
              <div className="hint">
                Must contain <code>{"{input}"}</code>, replaced with each
                dataset item.
              </div>
            </div>

            {config.output_format === "json" && (
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Output schema</label>
                <textarea
                  value={config.output_schema}
                  onChange={(e) =>
                    update(config.key, { output_schema: e.target.value })
                  }
                  rows={8}
                  spellCheck={false}
                  placeholder="Leave empty to request JSON without constraining it"
                />
                <div className="hint">
                  With a schema, the provider <strong>enforces</strong> the shape
                  and it is scored by the <code>schema_validity</code> evaluator.
                  Without one you only get valid JSON syntax — no guarantee any
                  field exists or has the right type.
                </div>
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="row" style={{ marginTop: 20 }}>
        <button className="btn primary" type="submit" disabled={submitting}>
          {submitting ? "Creating…" : "Create experiment"}
        </button>
        <span className="faint">
          Configurations lock once the experiment runs.
        </span>
      </div>
    </form>
  );
}
