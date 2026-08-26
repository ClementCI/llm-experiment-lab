export const pct = (value: number): string => `${(value * 100).toFixed(1)}%`;

/**
 * Per-request LLM costs run far below a cent, so any fixed number of decimals
 * rounds competing configurations to the same string. That is not cosmetic: the
 * recommendation ranks on cost, so a tie shown here can be the very axis the
 * winner was decided on. Significant digits keep the difference visible.
 */
export const usd = (value: number): string => {
  if (value === 0) return "$0";
  if (value < 0.01) return `$${Number(value.toPrecision(3))}`;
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
