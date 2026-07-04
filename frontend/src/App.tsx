import { Routes, Route, Navigate } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { RequireAuth } from "./components/layout/RequireAuth";
import LoginPage from "./pages/LoginPage";
import DashboardPage from "./pages/DashboardPage";
import ChatPage from "./pages/ChatPage";
import DocumentsPage from "./pages/DocumentsPage";
import GapsPage from "./pages/GapsPage";
import EvaluationPage from "./pages/EvaluationPage";
import MCPPage from "./pages/MCPPage";
import RAGDebugPage from "./pages/RAGDebugPage";
import TracePage from "./pages/TracePage";
import SettingsPage from "./pages/SettingsPage";

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <AppShell />
          </RequireAuth>
        }
      >
        <Route path="/" element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard" element={<DashboardPage />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/documents" element={<DocumentsPage />} />
        <Route path="/gaps" element={<GapsPage />} />
        <Route path="/evaluation" element={<EvaluationPage />} />
        <Route path="/mcp" element={<MCPPage />} />
        <Route path="/rag-debug" element={<RAGDebugPage />} />
        <Route path="/traces" element={<TracePage />} />
        <Route path="/settings" element={<SettingsPage />} />
      </Route>
    </Routes>
  );
}
