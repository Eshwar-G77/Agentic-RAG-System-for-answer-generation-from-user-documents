import { NextRequest, NextResponse } from "next/server";
import { deleteDocumentById, listIndexedDocuments } from "@/lib/qdrant";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const documents = await listIndexedDocuments();
    return NextResponse.json({ documents });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return NextResponse.json(
      { documents: [], error: message },
      { status: 500 }
    );
  }
}

export async function DELETE(req: NextRequest) {
  const docId = req.nextUrl.searchParams.get("docId");
  if (!docId) {
    return NextResponse.json(
      { error: "Missing docId query parameter." },
      { status: 400 }
    );
  }

  try {
    await deleteDocumentById(docId);
    return NextResponse.json({ deleted: true, docId });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
