import type { ExperimentStatus } from "@/lib/types";

export function StatusBadge({ status }: { status: ExperimentStatus }) {
  return <span className={`badge ${status}`}>{status}</span>;
}
