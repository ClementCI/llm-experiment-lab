"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { api, ApiError } from "@/lib/api";

interface ParsedItem {
  input: string;
  expected_output: unknown;
  metadata: Record<string, unknown>;
}

/** Parses JSONL client-side so line-level problems are reported before upload. */
function parseJsonl(text: string): { items: ParsedItem[]; errors: string[] } {
  const items: ParsedItem[] = [];
  const errors: string[] = [];

  text.split("\n").forEach((line, index) => {
    if (!line.trim()) return;
    const lineNumber = index + 1;
    let record: Record<string, unknown>;
    try {
      record = JSON.parse(line);
    } catch {
      errors.push(`Line ${lineNumber}: not valid JSON`);
      return;
    }
    if (typeof record.input !== "string" || !record.input.trim()) {
      errors.push(`Line ${lineNumber}: missing a non-empty "input"`);
      return;
    }
    if (record.expected_output === undefined) {
      errors.push(`Line ${lineNumber}: missing "expected_output"`);
      return;
    }
    items.push({
      input: record.input,
      expected_output: record.expected_output,
      metadata: (record.metadata as Record<string, unknown>) ?? {},
    });
  });

  return { items, errors };
}

export function DatasetUpload() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [version, setVersion] = useState("v1");
  const [items, setItems] = useState<ParsedItem[]>([]);
  const [parseErrors, setParseErrors] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const onFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setError(null);
    if (!name) setName(file.name.replace(/\.(jsonl|json)$/i, ""));
    const { items: parsed, errors } = parseJsonl(await file.text());
    setItems(parsed);
    setParseErrors(errors);
  };

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      await api.createDataset({ name, version, items });
      setItems([]);
      setParseErrors([]);
      setName("");
      router.refresh();
    } catch (cause) {
      setError(
        cause instanceof ApiError
          ? cause.message
          : "Failed to upload the dataset.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form className="card" onSubmit={submit}>
      <h2>Upload a dataset</h2>
      <p className="hint" style={{ marginTop: -6, marginBottom: 14 }}>
        JSONL, one object per line:{" "}
        <code>{`{"input": "...", "expected_output": {...}, "metadata": {}}`}</code>
      </p>

      {error && (
        <div className="banner error" style={{ marginBottom: 14 }}>
          {error}
        </div>
      )}

      <div className="grid-3">
        <div className="field">
          <label htmlFor="ds-file">JSONL file</label>
          <input
            id="ds-file"
            type="file"
            accept=".jsonl,.json,application/json"
            onChange={onFile}
          />
        </div>
        <div className="field">
          <label htmlFor="ds-name">Name</label>
          <input
            id="ds-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            required
          />
        </div>
        <div className="field">
          <label htmlFor="ds-version">Version</label>
          <input
            id="ds-version"
            value={version}
            onChange={(e) => setVersion(e.target.value)}
            required
          />
        </div>
      </div>

      {parseErrors.length > 0 && (
        <div className="banner error" style={{ marginBottom: 14 }}>
          <strong>
            {parseErrors.length} line
            {parseErrors.length === 1 ? "" : "s"} skipped:
          </strong>
          <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
            {parseErrors.slice(0, 5).map((message) => (
              <li key={message}>{message}</li>
            ))}
            {parseErrors.length > 5 && (
              <li>…and {parseErrors.length - 5} more</li>
            )}
          </ul>
        </div>
      )}

      <div className="row">
        <button
          className="btn primary"
          type="submit"
          disabled={submitting || items.length === 0 || !name}
        >
          {submitting ? "Uploading…" : `Upload ${items.length} items`}
        </button>
        {items.length > 0 && (
          <span className="faint">
            {items.length} valid item{items.length === 1 ? "" : "s"} parsed
          </span>
        )}
      </div>
    </form>
  );
}
