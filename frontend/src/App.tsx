import { useCallback, useEffect, useState } from "react";
import { Layout, type NavTab } from "./components/Layout";
import { ChatPage, CitationsViewerPage } from "./pages/ChatPages";
import { DashboardPage } from "./pages/DashboardPage";
import {
  DocumentLibraryPage,
  DocumentViewerPage,
  UploadDocumentsPage,
} from "./pages/DocumentsPages";
import {
  EvaluationDashboardPage,
  ExperimentComparisonPage,
  SystemPerformancePage,
} from "./pages/EvaluationPages";
import { RetrievalLabPage } from "./pages/ExperimentLabPage";
import { api } from "./services/api";
import type {
  CitationItem,
  ConversationSummary,
  DocumentDetail,
  DocumentItem,
  EvaluationRunItem,
  PublishedReportsResponse,
  ReadinessInfo,
  RetrievedChunk,
  SystemStats,
} from "./types/api";

export function App() {
  const [tab, setTab] = useState<NavTab>("dashboard");
  const [readiness, setReadiness] = useState<ReadinessInfo | null>(null);
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDoc, setSelectedDoc] = useState<DocumentDetail | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [evalRuns, setEvalRuns] = useState<EvaluationRunItem[]>([]);
  const [published, setPublished] = useState<PublishedReportsResponse | null>(null);
  const [activeCitations, setActiveCitations] = useState<CitationItem[]>([]);
  const [activeChunks, setActiveChunks] = useState<RetrievedChunk[]>([]);

  const refreshAll = useCallback(async () => {
    const [r, s, d, c, ev, pub] = await Promise.allSettled([
      api.getReadiness(),
      api.getSystemStats(),
      api.listDocuments(),
      api.listConversations(),
      api.listEvaluationRuns(),
      api.getPublishedReports(),
    ]);
    setReadiness(r.status === "fulfilled" ? r.value : null);
    if (s.status === "fulfilled") setStats(s.value);
    if (d.status === "fulfilled") setDocuments(d.value.items);
    if (c.status === "fulfilled") setConversations(c.value);
    if (ev.status === "fulfilled") setEvalRuns(ev.value);
    if (pub.status === "fulfilled") setPublished(pub.value);
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  async function inspectDocument(id: string) {
    const detail = await api.getDocument(id);
    setSelectedDoc(detail);
    setTab("viewer");
  }

  return (
    <Layout
      activeTab={tab}
      onSelectTab={setTab}
      readyStatus={readiness ? readiness.ready : false}
    >
      {tab === "dashboard" && (
        <DashboardPage stats={stats} published={published} onNavigate={setTab} />
      )}
      {tab === "documents" && (
        <DocumentLibraryPage
          documents={documents}
          onRefresh={refreshAll}
          onInspectDocument={inspectDocument}
        />
      )}
      {tab === "upload" && <UploadDocumentsPage onUploaded={refreshAll} />}
      {tab === "viewer" && (
        <DocumentViewerPage
          documents={documents}
          selectedDoc={selectedDoc}
          onSelectDocId={inspectDocument}
        />
      )}
      {tab === "chat" && (
        <ChatPage
          documents={documents}
          conversations={conversations}
          onConversationUpdated={refreshAll}
          onInspectEvidence={(cits, chunks) => {
            setActiveCitations(cits);
            setActiveChunks(chunks);
            setTab("citations");
          }}
        />
      )}
      {tab === "citations" && (
        <CitationsViewerPage citations={activeCitations} chunks={activeChunks} />
      )}
      {tab === "lab" && <RetrievalLabPage />}
      {tab === "evaluation" && (
        <EvaluationDashboardPage
          runs={evalRuns}
          published={published}
          onRefreshRuns={refreshAll}
        />
      )}
      {tab === "compare" && <ExperimentComparisonPage published={published} />}
      {tab === "performance" && (
        <SystemPerformancePage stats={stats} readiness={readiness} />
      )}
    </Layout>
  );
}

export default App;
