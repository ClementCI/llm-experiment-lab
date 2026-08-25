"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { api, ApiError } from "@/lib/api";
import type { ExperimentStatus } from "@/lib/types";

const POLL_MS = 2000;

export function RunControl({
  experimentId,
  status,
}: {
  experimentId: string;
  status: ExperimentStatus;
}) {
  const router = useRouter();
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // While a run is in flight the server holds the truth, so poll and let the
  // server component re-render rather than mirroring progress in client state.
  useEffect(() => {
    if (status !== "running") return;
    const timer = setInterval(() => router.refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [status, router]);

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      await api.runExperiment(experimentId);
      router.refresh();
    } catch (cause) {
      setError(
        cause instanceof ApiError ? cause.message : "Failed to start the run.",
      );
    } finally {
      setStarting(false);
    }
  };

  return (
    <div className="stack">
      <div className="row">
        <button
          className="btn primary"
          onClick={start}
          disabled={starting || status === "running"}
        >
          {status === "running"
            ? "Running…"
            : starting
              ? "Starting…"
              : status === "completed"
                ? "Run again"
                : "Run experiment"}
        </button>
        {status === "running" && (
          <span className="faint">Refreshing every {POLL_MS / 1000}s</span>
        )}
      </div>
      {error && <div className="banner error">{error}</div>}
    </div>
  );
}
