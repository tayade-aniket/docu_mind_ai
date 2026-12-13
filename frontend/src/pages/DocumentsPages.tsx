import { useState, type FormEvent } from "react";
import { BookOpen, RefreshCw, Trash2, UploadCloud } from "lucide-react";
import { api } from "../services/api";
import type { DocumentDetail, DocumentItem } from "../types/api";

export function DocumentLibraryPage({
  documents,
  onRefresh,
  onInspectDocument,
}: {
  documents: DocumentItem[];
  onRefresh: () => void;
  onInspectDocument: (id: string) => void;
}) {
  const [filter, setFilter] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const filtered = documents.filter((d) =>
    d.filename.toLowerCase().includes(filter.toLowerCase())
  );

  async function handleDelete(id: string) {
    setBusyId(id);
    setError(null);
    try {
      await api.deleteDocument(id);
      onRefresh();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyId(null);
    }
  }

  async function handleReindex(doc: DocumentItem) {
    setBusyId(doc.id);
    setError(null);
    try {
      await api.reindexDocument(doc.id, {
        chunk_size: doc.chunk_size,
        chunk_overlap: doc.chunk_overlap,
        chunking_strategy: doc.chunking_strategy,
      });
      onRefresh();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyId(null);
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold text-white">Document Library</h2>
          <p className="text-sm text-slate-400">
            Manage indexed PDF, DOCX, Markdown, and TXT documents.
          </p>
        </div>
        <input
          type="search"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter by filename..."
          className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-100 placeholder:text-slate-500"
        />
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">
          {error}
        </div>
      )}

      {filtered.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          No documents indexed yet. Upload documents or seed the evaluation corpus to begin.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/50">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 text-xs text-slate-400 uppercase">
              <tr>
                <th className="px-4 py-3">Document</th>
                <th className="px-4 py-3">Type</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Pages</th>
                <th className="px-4 py-3">Chunks</th>
                <th className="px-4 py-3">Config</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filtered.map((doc) => (
                <tr key={doc.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-3">
                    <div className="font-medium text-slate-100">{doc.filename}</div>
                    <div className="text-xs text-slate-500 font-mono">
                      {(doc.file_size_bytes / 1024).toFixed(1)} KB · {doc.content_hash.slice(0, 10)}
                    </div>
                  </td>
                  <td className="px-4 py-3 uppercase text-xs text-slate-300">{doc.file_type}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                        doc.status === "ready"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : doc.status === "failed"
                            ? "bg-rose-500/15 text-rose-300"
                            : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {doc.status}
                    </span>
                    {doc.error_message && (
                      <div className="text-xs text-rose-400 mt-1 max-w-xs truncate">
                        {doc.error_message}
                      </div>
                    )}
                  </td>
                  <td className="px-4 py-3 text-slate-300">{doc.page_count}</td>
                  <td className="px-4 py-3 text-slate-300">{doc.chunk_count}</td>
                  <td className="px-4 py-3 text-xs text-slate-400">
                    {doc.chunk_size}t / {doc.chunk_overlap}o ({doc.chunking_strategy})
                  </td>
                  <td className="px-4 py-3 text-right space-x-2">
                    <button
                      onClick={() => onInspectDocument(doc.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
                    >
                      <BookOpen className="h-3.5 w-3.5" /> View
                    </button>
                    <button
                      disabled={busyId === doc.id}
                      onClick={() => handleReindex(doc)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 disabled:opacity-50"
                    >
                      <RefreshCw className="h-3.5 w-3.5" /> Reindex
                    </button>
                    <button
                      disabled={busyId === doc.id}
                      onClick={() => handleDelete(doc.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-950/60 hover:bg-rose-900/70 text-xs text-rose-300 disabled:opacity-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function UploadDocumentsPage({ onUploaded }: { onUploaded: () => void }) {
  const [files, setFiles] = useState<File[]>([]);
  const [chunkSize, setChunkSize] = useState(400);
  const [chunkOverlap, setChunkOverlap] = useState(60);
  const [strategy, setStrategy] = useState<"recursive" | "fixed">("recursive");
  const [progress, setProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [logs, setLogs] = useState<Array<{ name: string; ok: boolean; msg: string }>>([]);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!files.length) return;
    setUploading(true);
    setLogs([]);

    for (const file of files) {
      setProgress(0);
      try {
        const doc = await api.uploadDocument(
          file,
          { chunkSize, chunkOverlap, strategy },
          (pct) => setProgress(pct)
        );
        setLogs((prev) => [
          ...prev,
          {
            name: file.name,
            ok: true,
            msg: `Indexed ${doc.chunk_count} chunks (${doc.page_count} pages) using ${doc.embedding_model}`,
          },
        ]);
      } catch (err) {
        setLogs((prev) => [...prev, { name: file.name, ok: false, msg: (err as Error).message }]);
      }
    }
    setUploading(false);
    onUploaded();
  }

  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-white">Upload Documents</h2>
        <p className="text-sm text-slate-400 mt-1">
          Supports PDF, DOCX, TXT, and Markdown (max 25 MB). Duplicate files are detected by SHA-256 hash.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 space-y-5"
      >
        <label className="block rounded-xl border-2 border-dashed border-slate-700 hover:border-indigo-500/60 p-8 text-center cursor-pointer transition-colors">
          <UploadCloud className="h-9 w-9 mx-auto text-indigo-400 mb-2" />
          <div className="text-sm font-medium text-slate-200">
            Select PDF, DOCX, TXT, or MD files
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {files.length ? `${files.length} file(s) selected` : "Click to choose files"}
          </div>
          <input
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.markdown"
            className="hidden"
            onChange={(e) => setFiles(Array.from(e.target.files || []))}
          />
        </label>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
          <div>
            <label className="block text-xs text-slate-400 mb-1">Chunk Size (tokens)</label>
            <input
              type="number"
              min={80}
              max={2000}
              value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Overlap (tokens)</label>
            <input
              type="number"
              min={0}
              max={500}
              value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Strategy</label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as "recursive" | "fixed")}
              className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
            >
              <option value="recursive">Recursive (Doc-Aware)</option>
              <option value="fixed">Fixed Token Window</option>
            </select>
          </div>
        </div>

        {uploading && (
          <div className="space-y-1">
            <div className="flex justify-between text-xs text-slate-400">
              <span>Uploading & embedding...</span>
              <span>{progress}%</span>
            </div>
            <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-indigo-500 transition-all"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>
        )}

        <button
          type="submit"
          disabled={!files.length || uploading}
          className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-medium text-white"
        >
          {uploading ? "Processing..." : "Upload & Index"}
        </button>
      </form>

      {logs.length > 0 && (
        <div className="space-y-2">
          {logs.map((entry, idx) => (
            <div
              key={idx}
              className={`p-3 rounded-lg border text-sm ${
                entry.ok
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-rose-500/10 border-rose-500/30 text-rose-300"
              }`}
            >
              <span className="font-medium">{entry.name}:</span> {entry.msg}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function DocumentViewerPage({
  documents,
  selectedDoc,
  onSelectDocId,
}: {
  documents: DocumentItem[];
  selectedDoc: DocumentDetail | null;
  onSelectDocId: (id: string) => void;
}) {
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold text-white">Document Viewer</h2>
          <p className="text-sm text-slate-400">
            Inspect extracted chunks, page metadata, headings, and token sizes.
          </p>
        </div>
        <select
          value={selectedDoc?.id || ""}
          onChange={(e) => e.target.value && onSelectDocId(e.target.value)}
          className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 text-sm text-slate-100"
        >
          <option value="">Select a document...</option>
          {documents.map((d) => (
            <option key={d.id} value={d.id}>
              {d.filename} ({d.chunk_count} chunks)
            </option>
          ))}
        </select>
      </div>

      {!selectedDoc ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          Select a document above or click &ldquo;View&rdquo; from the Document Library.
        </div>
      ) : (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-wrap gap-6 text-xs text-slate-300">
            <div>
              <span className="text-slate-500">Title:</span> {selectedDoc.title || selectedDoc.filename}
            </div>
            <div>
              <span className="text-slate-500">Pages:</span> {selectedDoc.page_count}
            </div>
            <div>
              <span className="text-slate-500">Chunks:</span> {selectedDoc.chunk_count}
            </div>
            <div>
              <span className="text-slate-500">Embedding Model:</span>{" "}
              {selectedDoc.embedding_model || "n/a"}
            </div>
          </div>

          <div className="space-y-3">
            {selectedDoc.chunks.map((ch) => (
              <div
                key={ch.id}
                className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-mono">
                      Chunk #{ch.chunk_index}
                    </span>
                    {ch.page_number !== null && <span>Page {ch.page_number}</span>}
                    {ch.section_heading && (
                      <span className="text-slate-300 font-medium">{ch.section_heading}</span>
                    )}
                  </div>
                  <div className="font-mono">
                    {ch.token_count} tok · {ch.char_count} chars · {ch.content_hash.slice(0, 8)}
                  </div>
                </div>
                <pre className="whitespace-pre-wrap font-sans text-sm text-slate-200 leading-relaxed">
                  {ch.content}
                </pre>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
