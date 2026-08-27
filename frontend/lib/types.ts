export type TaskType =
  | "classification"
  | "extraction"
  | "generation"
  | "question_answering";

export type ExperimentStatus = "created" | "running" | "completed" | "failed";

export type ProviderName = "anthropic" | "openai" | "mock";

export type OutputFormat = "text" | "json";

export interface Configuration {
  id: string;
  experiment_id: string;
  name: string;
  provider: ProviderName;
  model: string;
  max_tokens: number;
  temperature: number;
  effort: string | null;
  prompt_version: string;
  system_prompt: string | null;
  prompt_template: string;
  output_format: OutputFormat;
  output_schema: Record<string, unknown> | null;
  locked: boolean;
  created_at: string;
}

export interface Experiment {
  id: string;
  name: string;
  description: string | null;
  task_type: TaskType;
  dataset_id: string;
  status: ExperimentStatus;
  error: string | null;
  constraints: Constraints;
  priority: string[];
  judge_provider: ProviderName | null;
  judge_model: string | null;
  created_at: string;
  configurations: Configuration[];
}

export interface Constraints {
  min_quality?: number;
  max_cost_per_request?: number;
  max_p95_latency_s?: number;
  max_failure_rate?: number;
}

export interface ConfigurationMetrics {
  configuration_id: string;
  configuration_name: string;
  total_cases: number;
  successful_cases: number;
  quality_score: number;
  /** Calls that did not complete: API error, timeout, unparseable output. */
  failure_rate: number;
  /** Calls that completed but were flagged by an evaluator. */
  flagged_rate: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_input_tokens: number;
  total_output_tokens: number;
  avg_cost_per_request: number;
  total_cost: number;
  retry_count: number;
  status_counts: Record<string, number>;
  failure_categories: Record<string, number>;
  primary_evaluator: string | null;
  classification: ClassificationReport | null;
}

export interface LabelScore {
  label: string;
  support: number;
  predicted: number;
  correct: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ClassificationReport {
  labels: LabelScore[];
  /** confusion[expected][predicted] = count */
  confusion: Record<string, Record<string, number>>;
  macro_f1: number;
  micro_f1: number;
}

export interface ConstraintCheck {
  configuration_id: string;
  satisfied: boolean;
  violations: string[];
}

export interface Recommendation {
  configuration_id: string | null;
  reason: string;
  metrics_snapshot: {
    configurations: ConfigurationMetrics[];
    ranking: string[];
    constraint_checks: ConstraintCheck[];
  };
  created_at: string;
}

export interface ExperimentResults {
  experiment_id: string;
  status: ExperimentStatus;
  metrics: ConfigurationMetrics[];
  recommendation: Recommendation | null;
}

export interface Failure {
  run_id: string;
  configuration_id: string;
  category: string;
  detail: string | null;
  input: string;
  expected_output: unknown;
  actual_output: string | null;
}

export interface DatasetSummary {
  id: string;
  name: string;
  version: string;
  created_at: string;
}

export interface DatasetItem {
  id: string;
  input: string;
  expected_output: unknown;
  item_metadata: Record<string, unknown>;
}

export interface Dataset extends DatasetSummary {
  description: string | null;
  items: DatasetItem[];
}
