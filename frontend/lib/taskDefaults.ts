import type { TaskType } from "./types";

/**
 * The starting configuration for each task type.
 *
 * Mirrors the demo benchmarks in `backend/scripts/seed_demo.py`, so selecting a
 * task in the form gives the same starting point the demo scripts use rather
 * than an invoice prompt that has nothing to do with the chosen task.
 *
 * Only extraction constrains its output. The others produce plain text — a
 * label, prose, an answer with inline [n] citations — and wrapping those in
 * JSON would add a parsing layer without changing what is measured.
 */
export interface TaskDefault {
  label: string;
  hint: string;
  outputFormat: "text" | "json";
  /**
   * Formats this task may use at all. Only extraction can be scored against
   * JSON; the other evaluators read the model's output as text, so JSON there
   * would be compared as raw syntax and score near zero however good it is.
   */
  allowedFormats: readonly ("text" | "json")[];
  outputSchema: string;
  promptV1: string;
  promptV2: string;
  /** Realistic bar for this task; a judged task rarely reaches 95%. */
  minQuality: string;
}

const INVOICE_SCHEMA = JSON.stringify(
  {
    type: "object",
    properties: {
      invoice_number: { type: "string" },
      total: { type: "number" },
      currency: { type: "string" },
    },
    required: ["invoice_number", "total", "currency"],
    additionalProperties: false,
  },
  null,
  2,
);

export const TASK_DEFAULTS: Record<TaskType, TaskDefault> = {
  extraction: {
    label: "Structured extraction",
    hint: "Scored on field-level accuracy and schema conformance.",
    outputFormat: "json",
    allowedFormats: ["json", "text"],
    outputSchema: INVOICE_SCHEMA,
    promptV1: "Extract the invoice details from the following document:\n\n{input}",
    promptV2: `Extract the invoice details from the document below.

Rules:
- \`total\` is the final amount actually payable, after any discount or credit note.
- \`currency\` is the currency attached to that final total, not the first currency mentioned.
- Return numbers as plain decimals with no thousands separators or currency symbols.

Document:
{input}`,
    minQuality: "0.95",
  },
  classification: {
    label: "Classification",
    hint: "Scored on accuracy, with per-class precision, recall, F1 and a confusion matrix.",
    outputFormat: "text",
    allowedFormats: ["text"],
    outputSchema: "",
    promptV1:
      "Classify this customer message as one of: CANCELLATION, BILLING, TECHNICAL, SHIPPING, PRAISE.\n\nMessage:\n{input}",
    promptV2: `Classify this customer message into exactly one intent.

Labels:
- CANCELLATION: wants to stop, pause or close the account
- BILLING: disputes a charge, invoice or amount
- TECHNICAL: something is broken or does not work
- SHIPPING: a physical delivery problem
- PRAISE: positive feedback with no request

Rules:
- Choose the customer's primary goal, not every topic they mention.
- A complaint that ends in praise is PRAISE only if nothing is being asked for.
- Reply with the label alone and nothing else.

Message:
{input}`,
    minQuality: "0.80",
  },
  generation: {
    label: "Generation",
    hint: "Headlined by the LLM judge; ROUGE, BLEU and token-F1 reported alongside.",
    outputFormat: "text",
    allowedFormats: ["text"],
    outputSchema: "",
    promptV1: "Write a short product description.\n\n{input}",
    promptV2: `Write a short product description of two sentences.

Rules:
- Lead with what the product does for the buyer, not the brand name.
- Use the given specifications; invent nothing.
- Plain declarative sentences. No marketing superlatives.

{input}`,
    minQuality: "0.75",
  },
  question_answering: {
    label: "Question answering",
    hint: "Headlined by the LLM judge; groundedness and citation F1 reported alongside.",
    outputFormat: "text",
    allowedFormats: ["text"],
    outputSchema: "",
    promptV1: "Answer the question using the context.\n\n{input}",
    promptV2: `Answer the question using only the numbered context passages.

Rules:
- Cite every passage you used by its number in square brackets, written exactly as [1] or [2]. Only that form counts; wording such as 'passage 1' does not.
- Put the citations inside the answer sentence itself, not on a separate line or in a list.
- If the context does not contain the answer, say so rather than guessing, and cite nothing.
- Reply with the answer text only. No JSON, no preamble.
- Answer in one or two sentences.

{input}`,
    minQuality: "0.75",
  },
};
