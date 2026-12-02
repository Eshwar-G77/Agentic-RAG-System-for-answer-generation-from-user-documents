import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Agentic RAG — Grounded PDF Intelligence",
  description:
    "Fault-tolerant, hallucination-resistant Agentic RAG powered by open-source models, Qdrant hybrid search, and Docling.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
