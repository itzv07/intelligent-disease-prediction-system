import { useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AboutLimitationsPage } from "./pages/AboutLimitationsPage";
import { LandingPage } from "./pages/LandingPage";
import { ModelInfoPage } from "./pages/ModelInfoPage";
import { ResultsPage } from "./pages/ResultsPage";
import { ReviewPage } from "./pages/ReviewPage";
import { SymptomAssessmentPage } from "./pages/SymptomAssessmentPage";
import type { PredictResponse } from "./types/api";

export function AppRoutes() {
  const [selectedSymptoms, setSelectedSymptoms] = useState<string[]>([]);
  const [latestResult, setLatestResult] = useState<PredictResponse | null>(null);

  const handleToggleSymptom = (id: string) => {
    setSelectedSymptoms((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const handleRemoveSymptom = (id: string) => {
    setSelectedSymptoms((prev) => prev.filter((item) => item !== id));
  };

  return (
    <Layout selectedCount={selectedSymptoms.length}>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route
          path="/assess"
          element={
            <SymptomAssessmentPage
              selectedSymptoms={selectedSymptoms}
              onToggleSymptom={handleToggleSymptom}
              onClearSymptoms={() => setSelectedSymptoms([])}
            />
          }
        />
        <Route
          path="/review"
          element={
            <ReviewPage
              selectedSymptoms={selectedSymptoms}
              onRemoveSymptom={handleRemoveSymptom}
              onResult={setLatestResult}
            />
          }
        />
        <Route path="/results" element={<ResultsPage result={latestResult} />} />
        <Route path="/model-info" element={<ModelInfoPage />} />
        <Route path="/about" element={<AboutLimitationsPage />} />
      </Routes>
    </Layout>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
