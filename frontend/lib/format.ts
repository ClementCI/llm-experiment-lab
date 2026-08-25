export const pct = (value: number): string => `${(value * 100).toFixed(1)}%`;

/** LLM costs are often well below a cent, so fixed 2dp would show every config as $0.00. */
export const usd = (value: number): string => {
  if (value === 0) return "$0";
  if (value < 0.01) return `$${value.toFixed(5)}`;
  return `$${value.toFixed(4)}`;
};

export const seconds = (ms: number): string => `${(ms / 1000).toFixed(2)}s`;

export const compactNumber = (value: number): string =>
  value >= 1000 ? `${(value / 1000).toFixed(1)}k` : String(value);

export const dateTime = (iso: string): string =>
  new Date(iso).toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });

export const titleCase = (value: string): string =>
  value.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export const asText = (value: unknown): string =>
  typeof value === "string" ? value : JSON.stringify(value, null, 2);
