
import { useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  Brain,
  CheckCircle2,
  Download,
  FileText,
  Lightbulb,
  LoaderCircle,
  RefreshCw,
  Sparkles,
  Target,
  AlertTriangle,
  BarChart3,
} from "lucide-react";

import AppShell from "../../components/layout/AppShell";
import Card, { CardHeader } from "../../components/common/Card";
import Button from "../../components/common/Button";

import {
  generateExplainability,
  getExplainability,
  downloadExplainabilityArtifact,
} from "../../services/training";

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return "—";
  }

  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
  });
}

function titleCase(value = "") {
  return String(value)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function normalizeRows(value) {
  if (Array.isArray(value)) return value;

  if (value && typeof value === "object") {
    return Object.entries(value).map(([label, item]) => {
      if (typeof item === "number") {
        return { label, value: item };
      }

      return {
        label,
        ...(item && typeof item === "object" ? item : {}),
      };
    });
  }

  return [];
}

function getFeatureLabel(item) {
  return (
    item.source ??
    item.feature ??
    item.feature_name ??
    item.name ??
    item.label ??
    "Unknown feature"
  );
}

function getFeatureValue(item) {
  return Number(
    item.importance ??
    item.mean_abs_shap ??
    item.mean_absolute_shap ??
    item.shap_value ??
    item.value ??
    0
  );
}

function FeatureImportance({ items }) {
  const rows = normalizeRows(items)
    .map((item) => ({
      label: getFeatureLabel(item),
      value: getFeatureValue(item),
    }))
    .filter((item) => Number.isFinite(item.value))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  const max = Math.max(1, ...rows.map((item) => Math.abs(item.value)));

  if (!rows.length) {
    return (
      <EmptyState>
        No global feature-importance data was returned.
      </EmptyState>
    );
  }

  return (
    <div className="space-y-4">
      {rows.slice(0, 15).map((item, index) => {
        const width = Math.min(
          100,
          (Math.abs(item.value) / max) * 100
        );

        return (
          <div key={`${item.label}-${index}`} className="min-w-0">
            <div className="mb-1.5 flex justify-between gap-3 text-xs">
              <span className="truncate text-ink-secondary">
                {item.label}
              </span>
              <span className="shrink-0 font-medium text-ink">
                {formatNumber(item.value)}
              </span>
            </div>

            <div className="h-2 overflow-hidden rounded-full bg-surface-page">
              <div
                className="h-full rounded-full bg-orange-500"
                style={{ width: `${width}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function EmptyState({ children }) {
  return (
    <div className="rounded-xl border border-dashed border-surface-border p-6 text-center text-sm text-ink-secondary">
      {children}
    </div>
  );
}

function StatusBadge({ status }) {
  const normalized = String(status || "not_started").toLowerCase();

  const styles = {
    completed: "bg-green-50 text-green-700 border-green-200",
    failed: "bg-red-50 text-red-700 border-red-200",
    running: "bg-blue-50 text-blue-700 border-blue-200",
    pending: "bg-amber-50 text-amber-700 border-amber-200",
  };

  return (
    <span
      className={`inline-flex rounded-full border px-3 py-1 text-xs font-medium ${
        styles[normalized] ||
        "border-border bg-surface-secondary text-ink-secondary"
      }`}
    >
      {titleCase(normalized)}
    </span>
  );
}


function LocalExplanations({ items }) {
  const rows = normalizeRows(items);

  if (!rows.length) {
    return (
      <EmptyState>
        No individual prediction explanations were returned.
      </EmptyState>
    );
  }

  return (
    <div className="space-y-4">
      {rows.slice(0, 10).map((item, index) => {
        const contributions = item.top_contributions ?? [];

        return (
          <div
            key={item.row ?? index}
            className="rounded-xl border border-surface-border p-4 sm:p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-semibold text-ink">
                  Test row {item.row ?? index + 1}
                </h3>

                <p className="mt-1 text-xs text-ink-secondary">
                  Base probability:{" "}
                  {(Number(item.base_value) * 100).toFixed(2)}%
                </p>
              </div>

              <div className="rounded-lg bg-surface-page px-3 py-2 text-sm">
                <span className="text-ink-secondary">
                  Predicted:{" "}
                </span>
                <strong className="text-ink">
                  {String(item.predicted)}
                </strong>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded-lg bg-surface-page p-3">
                <p className="text-xs text-ink-secondary">
                  Probability
                </p>
                <p className="mt-1 text-lg font-semibold text-ink">
                  {(Number(item.probability) * 100).toFixed(2)}%
                </p>
              </div>

              <div className="rounded-lg bg-surface-page p-3">
                <p className="text-xs text-ink-secondary">
                  Actual class
                </p>
                <p className="mt-1 text-lg font-semibold text-ink">
                  {String(item.actual)}
                </p>
              </div>
            </div>

            {item.predicted !== item.actual && (
              <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
                The model prediction differs from the actual class.
              </div>
            )}

            <div className="mt-5">
              <h4 className="mb-3 text-sm font-semibold text-ink">
                Top SHAP contributions
              </h4>

              {contributions.length ? (
                <div className="space-y-3">
                  {contributions.map((feature, featureIndex) => {
                    const value = Number(feature.contribution) || 0;
                    const width = Math.min(
                      100,
                      Math.abs(value) * 100 / 0.3
                    );

                    return (
                      <div key={`${feature.feature}-${featureIndex}`}>
                        <div className="mb-1 flex items-center justify-between gap-3 text-xs">
                          <div className="min-w-0">
                            <span className="font-medium text-ink">
                              {feature.feature}
                            </span>
                            <span className="ml-2 text-ink-muted">
                              Value: {formatNumber(feature.value)}
                            </span>
                          </div>

                          <span
                            className={`shrink-0 font-semibold ${
                              value >= 0
                                ? "text-green-700"
                                : "text-red-600"
                            }`}
                          >
                            {value >= 0 ? "+" : ""}
                            {formatNumber(value)}
                          </span>
                        </div>

                        <div className="h-2 overflow-hidden rounded-full bg-surface-page">
                          <div
                            className={`h-full rounded-full ${
                              value >= 0
                                ? "bg-green-500"
                                : "bg-red-500"
                            }`}
                            style={{ width: `${width}%` }}
                          />
                        </div>

                        <p className="mt-1 text-[10px] text-ink-muted">
                          Source column: {feature.source_column ?? "—"}
                        </p>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <EmptyState>
                  No feature contributions available.
                </EmptyState>
              )}
            </div>

            <p className="mt-4 text-xs text-ink-muted">
              Additivity error: {formatNumber(item.additivity_error)}
            </p>
          </div>
        );
      })}
    </div>
  );
}


export default function ExplainabilityPage() {
  const location = useLocation();
  const navigate = useNavigate();

  const [trainingRunId, setTrainingRunId] = useState(
    location.state?.trainingRunId ||
      window.sessionStorage.getItem("autoexplainai:lastTrainingRunId") ||
      ""
  );

  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("not_started");
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [downloading, setDownloading] = useState("");
  const [error, setError] = useState("");

  const explanation = result?.explainability ?? result ?? {};

  const globalImportance = explanation.global_importance ?? [];
  const sourceImportance = explanation.source_importance ?? [];
  const localExplanations = explanation.local_explanations ?? [];
  const artifacts = result?.artifacts ?? explanation.artifacts ?? [];

  const narrative = explanation.narrative;
  const warnings = explanation.warnings ?? [];
  const facts = explanation.facts ?? [];

  const canGenerate =
    Boolean(trainingRunId.trim()) && !generating && !loading;

  async function loadExistingRun(id = trainingRunId) {
    if (!id.trim()) {
      setError("Enter a training run ID first.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const response = await getExplainability(id.trim());

      setResult(response);
      setStatus(
        response?.status ??
          response?.explainability?.status ??
          "completed"
      );
    } catch (err) {
      setResult(null);
      setStatus("not_started");
      setError(err.message || "Could not retrieve explainability results.");
    } finally {
      setLoading(false);
    }
  }

  async function handleGenerate() {
    if (!trainingRunId.trim()) {
      setError("Enter a training run ID first.");
      return;
    }

    setGenerating(true);
    setError("");
    setStatus("running");
    setResult(null);

    try {
      const response = await generateExplainability(trainingRunId.trim());

      setResult(response);
      setStatus(response?.status ?? "completed");
      window.sessionStorage.setItem(
        "autoexplainai:lastTrainingRunId",
        trainingRunId.trim()
      );
    } catch (err) {
      setStatus("failed");
      setError(err.message || "Explanation generation failed.");
    } finally {
      setGenerating(false);
    }
  }

  async function handleDownload(path) {
    setDownloading(path);
    setError("");

    try {
      await downloadExplainabilityArtifact(trainingRunId, path);
    } catch (err) {
      setError(err.message || "Could not download this artifact.");
    } finally {
      setDownloading("");
    }
  }

  useEffect(() => {
    if (trainingRunId) {
      loadExistingRun(trainingRunId);
    }
    // Load once when the page is opened for this run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const reproduction = explanation.reproduction ?? {};

  const diagnosticItems = useMemo(
    () => [
      {
        label: "Explanation method",
        value: explanation.method
          ? titleCase(explanation.method)
          : "—",
      },
      {
        label: "Explained samples",
        value: explanation.n_explained ?? "—",
      },
      {
        label: "Background samples",
        value: explanation.background_size ?? "—",
      },
      {
        label: "Additivity max error",
        value: formatNumber(explanation.additivity_max_error),
      },
      {
        label: "Reproduction status",
        value:
          reproduction.status === "reproduced"
            ? "Passed — Exact match"
            : reproduction.status === "mismatch"
              ? "Failed — Mismatch"
              : reproduction.status === "unverified"
                ? "Unverified"
                : "—",
      },
    ],
    [explanation, reproduction]
  );

  return (
    <AppShell>
      <div className="mx-auto w-full max-w-7xl min-w-0 space-y-6 pb-10">
        <div>
          <button
            type="button"
            onClick={() => navigate(-1)}
            className="mb-4 inline-flex items-center gap-2 text-sm text-ink-secondary hover:text-ink"
          >
            <ArrowLeft size={16} />
            Back
          </button>

          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3">
              <div className="rounded-xl bg-surface-page p-3">
                <Lightbulb size={24} className="text-orange-500" />
              </div>

              <div>
                <h1 className="text-xl font-semibold text-ink sm:text-2xl">
                  Model explainability
                </h1>
                <p className="mt-1 text-sm text-ink-secondary">
                  Understand how your trained model makes predictions using SHAP.
                </p>
              </div>
            </div>

            <StatusBadge status={status} />
          </div>
        </div>

        <Card>
          <CardHeader
            title="Training run"
            subtitle="Choose a completed training run to explain."
          />

          <label
            htmlFor="training-run-id"
            className="mb-2 block text-xs font-medium text-ink-secondary"
          >
            Training run ID
          </label>

          <input
            id="training-run-id"
            value={trainingRunId}
            onChange={(event) => setTrainingRunId(event.target.value)}
            placeholder="Paste your training run ID"
            className="w-full rounded-lg border border-surface-border bg-white px-3 py-3 text-sm text-ink outline-none focus:border-orange-500"
          />

          <div className="mt-4 flex flex-col gap-3 sm:flex-row">
            <Button
              onClick={handleGenerate}
              disabled={!canGenerate}
            >
              {generating ? (
                <LoaderCircle size={16} className="mr-2 animate-spin" />
              ) : (
                <Sparkles size={16} className="mr-2" />
              )}
              {generating ? "Generating explanations..." : "Generate explanations"}
            </Button>

            <Button
              variant="secondary"
              onClick={() => loadExistingRun()}
              disabled={!trainingRunId.trim() || loading || generating}
            >
              {loading ? (
                <LoaderCircle size={16} className="mr-2 animate-spin" />
              ) : (
                <RefreshCw size={16} className="mr-2" />
              )}
              Load existing results
            </Button>
          </div>

          <p className="mt-3 text-xs leading-relaxed text-ink-muted">
            The page automatically uses the most recently selected training run.
            You can also paste another run ID.
          </p>
        </Card>

        {error && (
          <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            <AlertTriangle size={18} className="mt-0.5 shrink-0" />
            <span className="break-words">{error}</span>
          </div>
        )}

        {(generating || loading) && (
          <Card>
            <div className="flex items-center gap-3 py-4">
              <LoaderCircle className="animate-spin text-orange-500" size={24} />
              <div>
                <p className="font-medium text-ink">
                  {generating
                    ? "Generating SHAP explanations"
                    : "Loading explanation results"}
                </p>
                <p className="mt-1 text-xs text-ink-secondary">
                  Please wait while the backend processes your model.
                </p>
              </div>
            </div>
          </Card>
        )}

        {result && status === "completed" && (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Card>
                <div className="flex items-center gap-3">
                  <BarChart3 className="text-orange-500" size={21} />
                  <div>
                    <p className="text-xs text-ink-secondary">
                      Explanation method
                    </p>
                    <p className="mt-1 font-semibold text-ink">
                      {titleCase(explanation.method ?? "SHAP")}
                    </p>
                  </div>
                </div>
              </Card>

              <Card>
                <div className="flex items-center gap-3">
                  <Target className="text-orange-500" size={21} />
                  <div>
                    <p className="text-xs text-ink-secondary">
                      Explained samples
                    </p>
                    <p className="mt-1 font-semibold text-ink">
                      {explanation.n_explained ?? "—"}
                    </p>
                  </div>
                </div>
              </Card>

              <Card>
                <div className="flex items-center gap-3">
                  <Brain className="text-orange-500" size={21} />
                  <div>
                    <p className="text-xs text-ink-secondary">
                      Background size
                    </p>
                    <p className="mt-1 font-semibold text-ink">
                      {explanation.background_size ?? "—"}
                    </p>
                  </div>
                </div>
              </Card>

              <Card>
                <div className="flex items-center gap-3">
                  <CheckCircle2 className="text-green-600" size={21} />
                  <div>
                    <p className="text-xs text-ink-secondary">
                      Reproduction check
                    </p>
                    <p className="mt-1 font-semibold text-ink">
                      {reproduction.status === "reproduced"
                      ? "Passed"
                      : reproduction.status === "mismatch"
                        ? "Failed"
                        : "Unverified"}
                    </p>
                  </div>
                </div>
              </Card>
            </div>

            <Card>
              <CardHeader
                title="Global feature importance"
                subtitle="Features with the greatest overall contribution to model predictions."
              />
              <FeatureImportance items={globalImportance} />
            </Card>

            {sourceImportance.length > 0 && (
              <Card>
                <CardHeader
                  title="Source feature importance"
                  subtitle="Importance grouped by upstream feature provenance."
                />
                <FeatureImportance items={sourceImportance} />
              </Card>
            )}

            <Card>
              <CardHeader
                title="Individual prediction explanations"
                subtitle="Inspect the feature contributions for individual predictions."
              />
              <LocalExplanations items={localExplanations} />
            </Card>

            {narrative && (
              <Card>
                <CardHeader
                  title="Explanation narrative"
                  subtitle="Human-readable interpretation generated from the explanation results."
                />

                <div className="whitespace-pre-wrap text-sm leading-7 text-ink-secondary">
                  {typeof narrative === "string"
                    ? narrative
                    : narrative.text ?? JSON.stringify(narrative, null, 2)}
                </div>
              </Card>
            )}

            {facts.length > 0 && (
              <Card>
                <CardHeader
                  title="Evidence and findings"
                  subtitle="Structured facts extracted by the explainability engine."
                />

                <div className="space-y-3">
                  {normalizeRows(facts).map((fact, index) => (
                    <div
                      key={index}
                      className="rounded-lg bg-surface-page p-3 text-sm text-ink-secondary"
                    >
                      {typeof fact === "string"
                        ? fact
                        : fact.text ??
                          fact.description ??
                          JSON.stringify(fact)}
                    </div>
                  ))}
                </div>
              </Card>
            )}

            <Card>
              <CardHeader
                title="Model diagnostics"
                subtitle="Technical details and validation checks from the explanation run."
              />

              <div className="divide-y divide-surface-border">
                {diagnosticItems.map((item) => (
                  <div
                    key={item.label}
                    className="flex flex-wrap justify-between gap-2 py-3 text-sm"
                  >
                    <span className="text-ink-secondary">{item.label}</span>
                    <span className="font-medium text-ink">
                      {String(item.value)}
                    </span>
                  </div>
                ))}
              </div>

              {warnings.length > 0 && (
                <div className="mt-4 space-y-2">
                  {warnings.map((warning, index) => (
                    <div
                      key={index}
                      className="flex items-start gap-2 rounded-lg bg-amber-50 p-3 text-sm text-amber-900"
                    >
                      <AlertTriangle size={16} className="mt-0.5 shrink-0" />
                      <span>
                        {typeof warning === "string"
                          ? warning
                          : warning.message ?? JSON.stringify(warning)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </Card>

            {artifacts.length > 0 && (
              <Card>
                <CardHeader
                  title="Generated reports"
                  subtitle="Download the reports and visualizations saved by the backend."
                />

                <div className="space-y-2">
                  {artifacts.map((artifact, index) => {
                    const path =
                      typeof artifact === "string"
                        ? artifact
                        : artifact.relative_path ??
                          artifact.artifact_path ??
                          artifact.path ??
                          artifact.name;

                    if (!path) return null;

                    return (
                      <div
                        key={`${path}-${index}`}
                        className="flex flex-col gap-3 rounded-lg border border-surface-border p-3 sm:flex-row sm:items-center sm:justify-between"
                      >
                        <div className="flex min-w-0 items-center gap-3">
                          <FileText
                            size={19}
                            className="shrink-0 text-ink-secondary"
                          />
                          <span className="truncate text-sm font-medium text-ink">
                            {path.split("/").pop()}
                          </span>
                        </div>

                        <Button
                          variant="secondary"
                          disabled={Boolean(downloading)}
                          onClick={() => handleDownload(path)}
                        >
                          {downloading === path ? (
                            <LoaderCircle
                              size={15}
                              className="mr-2 animate-spin"
                            />
                          ) : (
                            <Download size={15} className="mr-2" />
                          )}
                          Download
                        </Button>
                      </div>
                    );
                  })}
                </div>
              </Card>
            )}
          </>
        )}

        {result && status === "failed" && (
          <Card>
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-1 text-red-500" />
              <div>
                <h2 className="font-semibold text-ink">
                  Explanation generation failed
                </h2>
                <p className="mt-2 text-sm text-ink-secondary">
                  {result.error || "The backend could not generate explanations."}
                </p>
              </div>
            </div>
          </Card>
        )}

        {!result && !generating && !loading && !error && (
          <Card>
            <div className="flex flex-col items-center py-10 text-center">
              <div className="mb-4 rounded-xl bg-surface-page p-4">
                <Lightbulb size={28} className="text-orange-500" />
              </div>

              <h2 className="font-semibold text-ink">
                Ready to explain your model
              </h2>

              <p className="mt-2 max-w-md text-sm leading-relaxed text-ink-secondary">
                Select a completed training run and generate explanations
                to understand which features influence your model's predictions.
              </p>
            </div>
          </Card>
        )}
      </div>
    </AppShell>
  );
}
