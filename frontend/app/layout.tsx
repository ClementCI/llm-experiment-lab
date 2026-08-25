import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "LLM Experiment Lab",
  description:
    "Benchmark and optimize LLM applications across models, prompts, cost, and latency.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <nav className="nav">
          <div className="nav-inner">
            <Link href="/" className="brand">
              LLM Experiment <span>Lab</span>
            </Link>
            <Link href="/" className="link">
              Experiments
            </Link>
            <Link href="/datasets" className="link">
              Datasets
            </Link>
          </div>
        </nav>
        <main>{children}</main>
      </body>
    </html>
  );
}
