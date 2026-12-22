
import { Link } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Boxes,
  Check,
  ChevronRight,
  Database,
  FileChartColumnIncreasing,
  GitCompareArrows,
  Layers3,
  Microscope,
  ShieldCheck,
  Sparkles,
  Workflow,
  ChartNoAxesCombined,
  BrainCircuit,
} from "lucide-react";

import { ROUTES } from "../../constants/routes";
import Button from "../../components/common/Button";

const FEATURES = [
  {
    number: "01",
    icon: Database,
    title: "Understand your dataset",
    description:
      "Explore dataset structure, missing values, distributions and feature relationships before training.",
    tags: ["Profiling", "Data quality"],
  },
  {
    number: "02",
    icon: Workflow,
    title: "Build the pipeline",
    description:
      "Prepare your data with preprocessing operations and create a consistent training workflow.",
    tags: ["Preprocessing", "Automation"],
  },
  {
    number: "03",
    icon: GitCompareArrows,
    title: "Compare candidate models",
    description:
      "Train multiple algorithms, evaluate their performance and identify a suitable candidate.",
    tags: ["AutoML", "Evaluation"],
  },
  {
    number: "04",
    icon: Microscope,
    title: "Explain the predictions",
    description:
      "Use SHAP-based explanations to inspect global feature importance and individual predictions.",
    tags: ["SHAP", "Interpretability"],
  },
];

const WORKFLOW = [
  { label: "Dataset", detail: "Upload & profile", icon: Database },
  { label: "Preparation", detail: "Clean & transform", icon: Layers3 },
  { label: "Training", detail: "Select & evaluate", icon: BrainCircuit },
  { label: "Explanation", detail: "Understand results", icon: Microscope },
];

function Brand({ light = false }) {
  return (
    <Link to={ROUTES.HOME} className="inline-flex items-center gap-2.5">
      <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-orange">
        <Boxes size={17} className="text-white" strokeWidth={2.25} />
      </span>
      <span
        className={`text-[15px] font-semibold tracking-tight ${
          light ? "text-white" : "text-ink"
        }`}
      >
        AutoExplainAI
      </span>
    </Link>
  );
}

function SectionLabel({ children }) {
  return (
    <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.16em] text-orange">
      <span className="h-px w-5 bg-orange" />
      {children}
    </div>
  );
}

function ProductPreview() {
  const importance = [
    { label: "Sex", value: 92, score: "0.205" },
    { label: "Passenger class", value: 68, score: "0.124" },
    { label: "Age", value: 42, score: "0.058" },
    { label: "Fare", value: 34, score: "0.045" },
    { label: "Embarked", value: 23, score: "0.032" },
  ];

  return (
    <div className="relative w-full min-w-0">
      <div className="absolute -inset-3 rounded-2xl border border-orange/10 bg-orange/[0.025] rotate-2" />

      <div className="relative overflow-hidden rounded-xl border border-surface-border bg-white shadow-card">
        {/* Application header */}
        <div className="flex items-center justify-between gap-3 border-b border-surface-border px-4 py-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-orange/10">
              <FileChartColumnIncreasing
                size={15}
                className="text-orange"
              />
            </div>
            <div className="min-w-0">
              <p className="truncate text-xs font-semibold text-ink">
                Model explanation
              </p>
              <p className="text-[10px] text-ink-muted">
                Titanic classification · GradientBoosting
              </p>
            </div>
          </div>
          <span className="flex shrink-0 items-center gap-1.5 rounded-full bg-state-success/10 px-2 py-1 text-[10px] font-medium text-state-success">
            <Check size={11} />
            Verified
          </span>
        </div>

        <div className="p-4 sm:p-5">
          <div className="mb-5 flex items-end justify-between gap-3">
            <div>
              <p className="text-[11px] text-ink-muted">
                Global feature importance
              </p>
              <p className="mt-1 text-xl font-semibold tracking-tight text-ink">
                What drives the model?
              </p>
            </div>
            <span className="rounded-md border border-surface-border px-2 py-1 text-[10px] text-ink-muted">
              SHAP
            </span>
          </div>

          <div className="space-y-4">
            {importance.map((item, index) => (
              <div key={item.label}>
                <div className="mb-1.5 flex items-center justify-between gap-3">
                  <span className="text-xs font-medium text-ink">
                    {item.label}
                  </span>
                  <span className="font-mono text-[10px] text-ink-muted">
                    {item.score}
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-surface-page">
                  <div
                    className={`h-full rounded-full ${
                      index === 0 ? "bg-orange" : "bg-ink/25"
                    }`}
                    style={{ width: `${item.value}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-6 grid grid-cols-2 gap-3">
            <div className="rounded-lg border border-surface-border bg-surface-page/60 p-3">
              <p className="text-[10px] text-ink-muted">
                Test accuracy
              </p>
              <p className="mt-1 text-lg font-semibold tabular-nums text-ink">
                79.33%
              </p>
            </div>
            <div className="rounded-lg border border-surface-border bg-surface-page/60 p-3">
              <p className="text-[10px] text-ink-muted">
                Additivity error
              </p>
              <p className="mt-1 text-lg font-semibold tabular-nums text-ink">
                0.000
              </p>
            </div>
          </div>

          <div className="mt-4 flex items-start gap-2 rounded-lg border border-orange/15 bg-orange/[0.045] p-3">
            <Sparkles size={14} className="mt-0.5 shrink-0 text-orange" />
            <p className="text-[10px] leading-relaxed text-ink-secondary">
              Feature contributions show how the model arrived at its
              predictions. They describe model behaviour, not causation.
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-surface-border px-4 py-3 sm:px-5">
          <span className="text-[10px] text-ink-muted">
            Illustrative product preview
          </span>
          <span className="flex items-center gap-1 text-[10px] font-medium text-ink-secondary">
            Explainability report <ArrowUpRight size={12} />
          </span>
        </div>
      </div>
    </div>
  );
}

function WorkflowSection() {
  return (
    <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-surface-border bg-surface-border lg:grid-cols-4">
      {WORKFLOW.map(({ label, detail, icon: Icon }, index) => (
        <div
          key={label}
          className="group bg-white p-4 transition-colors hover:bg-surface-page sm:p-5"
        >
          <div className="mb-6 flex items-center justify-between">
            <span className="font-mono text-[10px] text-ink-muted">
              0{index + 1}
            </span>
            <Icon
              size={17}
              className="text-ink-muted transition-colors group-hover:text-orange"
            />
          </div>
          <h3 className="text-sm font-semibold text-ink">{label}</h3>
          <p className="mt-1 text-xs text-ink-secondary">{detail}</p>
        </div>
      ))}
    </div>
  );
}

export default function LandingPage() {
  return (
    <div className="min-h-screen overflow-x-hidden bg-surface-page text-ink">
      {/* Navigation */}
      <header className="sticky top-0 z-30 border-b border-surface-border/80 bg-white/95 backdrop-blur-md">
        <div className="mx-auto flex min-h-[68px] max-w-7xl items-center justify-between gap-4 px-5 sm:px-8 lg:px-12">
          <Brand />

          <nav className="hidden items-center gap-8 md:flex">
            <a
              href="#workflow"
              className="text-xs text-ink-secondary transition-colors hover:text-ink"
            >
              Workflow
            </a>
            <a
              href="#features"
              className="text-xs text-ink-secondary transition-colors hover:text-ink"
            >
              Capabilities
            </a>
            <a
              href="#about"
              className="text-xs text-ink-secondary transition-colors hover:text-ink"
            >
              About
            </a>
          </nav>

          <div className="flex shrink-0 items-center gap-2 sm:gap-4">
            <Link
              to={ROUTES.LOGIN}
              className="px-2 py-2 text-xs font-medium text-ink-secondary transition-colors hover:text-ink sm:text-sm"
            >
              Sign in
            </Link>
            <Link to={ROUTES.SIGNUP}>
              <Button size="sm">
                <span className="flex items-center gap-1.5">
                  Get started <ArrowUpRight size={14} />
                </span>
              </Button>
            </Link>
          </div>
        </div>
      </header>

      <main>
        {/* Hero */}
        <section className="relative border-b border-surface-border">
          <div className="mx-auto grid max-w-7xl items-center gap-12 px-5 py-16 sm:px-8 sm:py-20 lg:grid-cols-[0.95fr_1.05fr] lg:gap-16 lg:px-12 lg:py-24">
            <div className="min-w-0">
              <SectionLabel>
                Automated machine learning · Model interpretability
              </SectionLabel>

              <h1 className="mt-7 max-w-xl text-[clamp(2.8rem,6vw,5rem)] font-semibold leading-[1.04] tracking-[-0.055em] text-ink">
                Models make
                <br />
                predictions.
                <br />
                <span className="text-orange">Understand why.</span>
              </h1>

              <p className="mt-7 max-w-lg text-sm leading-7 text-ink-secondary sm:text-base">
                From raw tabular data to explainable machine learning.
                AutoExplainAI brings dataset profiling, automated model
                training, evaluation and SHAP explanations into one
                connected workspace.
              </p>

              <div className="mt-8 flex flex-col gap-3 min-[420px]:flex-row">
                <Link to={ROUTES.SIGNUP}>
                  <Button size="lg" icon={ArrowRight} iconPosition="right">
                    Start an experiment
                  </Button>
                </Link>
                <Link to={ROUTES.LOGIN}>
                  <Button size="lg" variant="secondary">
                    Explore workspace
                  </Button>
                </Link>
              </div>

              <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-3 border-t border-surface-border pt-6">
                <div className="flex items-center gap-2">
                  <ShieldCheck size={15} className="text-state-success" />
                  <span className="text-[11px] text-ink-secondary">
                    Evidence-grounded explanations
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <ChartNoAxesCombined
                    size={15}
                    className="text-orange"
                  />
                  <span className="text-[11px] text-ink-secondary">
                    Model diagnostics
                  </span>
                </div>
              </div>
            </div>

            <div className="min-w-0 lg:pl-2">
              <ProductPreview />
            </div>
          </div>

          <div className="absolute bottom-0 right-0 hidden h-24 w-24 border-l border-t border-surface-border lg:block" />
        </section>

        {/* Workflow */}
        <section
          id="workflow"
          className="scroll-mt-24 mx-auto max-w-7xl px-5 py-16 sm:px-8 sm:py-20 lg:px-12"
        >
          <div className="mb-9 flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
            <div>
              <SectionLabel>One connected workflow</SectionLabel>
              <h2 className="mt-4 max-w-xl text-3xl font-semibold tracking-tight sm:text-4xl">
                The entire ML journey.
                <br />
                <span className="text-ink-secondary">
                  One workspace.
                </span>
              </h2>
            </div>
            <p className="max-w-sm text-sm leading-6 text-ink-secondary">
              Move from an unprocessed dataset to a trained and interpretable
              model without jumping between disconnected tools.
            </p>
          </div>

          <WorkflowSection />
        </section>

        {/* Capabilities */}
        <section
          id="features"
          className="scroll-mt-24 border-y border-surface-border bg-white"
        >
          <div className="mx-auto max-w-7xl px-5 py-16 sm:px-8 sm:py-20 lg:px-12">
            <div className="max-w-2xl">
              <SectionLabel>Built for understanding</SectionLabel>
              <h2 className="mt-4 text-3xl font-semibold tracking-tight sm:text-4xl">
                More than model training.
              </h2>
              <p className="mt-4 text-sm leading-7 text-ink-secondary sm:text-base">
                A machine learning workflow should not end when a model
                produces a score. Understand the data, evaluate the model
                and inspect the reasoning behind its predictions.
              </p>
            </div>

            <div className="mt-12 grid grid-cols-1 gap-x-10 gap-y-0 sm:grid-cols-2">
              {FEATURES.map(({ number, icon: Icon, title, description, tags }) => (
                <article
                  key={number}
                  className="group border-t border-surface-border py-7 sm:py-8"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex items-center gap-3">
                      <span className="font-mono text-[11px] text-ink-muted">
                        {number}
                      </span>
                      <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-surface-page transition-colors group-hover:bg-orange/10">
                        <Icon
                          size={17}
                          className="text-ink-secondary transition-colors group-hover:text-orange"
                        />
                      </div>
                    </div>
                    <ArrowUpRight
                      size={16}
                      className="text-ink-muted transition-all group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-orange"
                    />
                  </div>

                  <h3 className="mt-5 text-lg font-semibold tracking-tight">
                    {title}
                  </h3>
                  <p className="mt-2 max-w-md text-sm leading-6 text-ink-secondary">
                    {description}
                  </p>

                  <div className="mt-5 flex flex-wrap gap-2">
                    {tags.map((tag) => (
                      <span
                        key={tag}
                        className="rounded-md border border-surface-border px-2.5 py-1 text-[10px] text-ink-muted"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* Philosophy */}
        <section
          id="about"
          className="scroll-mt-24 mx-auto max-w-7xl px-5 py-16 sm:px-8 sm:py-20 lg:px-12"
        >
          <div className="relative overflow-hidden rounded-xl bg-[#22221F] px-6 py-10 text-white sm:px-10 sm:py-14 lg:px-14">
            <div className="pointer-events-none absolute -right-12 -top-16 h-64 w-64 rounded-full border border-white/[0.07]" />
            <div className="pointer-events-none absolute -right-2 -top-6 h-44 w-44 rounded-full border border-white/[0.07]" />

            <div className="relative max-w-2xl">
              <SectionLabel>Our approach</SectionLabel>
              <h2 className="mt-5 text-3xl font-semibold leading-tight tracking-tight sm:text-4xl">
                Better predictions are useful.
                <br />
                <span className="text-[#E99A58]">
                  Understandable predictions are better.
                </span>
              </h2>
              <p className="mt-5 max-w-xl text-sm leading-7 text-white/65">
                AutoExplainAI combines automated machine learning with
                interpretable model analysis. The goal is not simply to
                find a model that performs well, but to make its behaviour
                easier to inspect, question and understand.
              </p>

              <Link
                to={ROUTES.SIGNUP}
                className="mt-8 inline-flex items-center gap-2 text-sm font-medium text-white transition-colors hover:text-[#E99A58]"
              >
                Build your first experiment
                <ChevronRight size={16} />
              </Link>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-surface-border bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-5 px-5 py-7 sm:flex-row sm:items-center sm:justify-between sm:px-8 lg:px-12">
          <div>
            <Brand />
            <p className="mt-2 text-[11px] text-ink-muted">
              Explainable AutoML for tabular classification.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[11px] text-ink-muted">
            <a href="#workflow" className="hover:text-ink">
              Workflow
            </a>
            <a href="#features" className="hover:text-ink">
              Capabilities
            </a>
            <Link to={ROUTES.LOGIN} className="hover:text-ink">
              Sign in
            </Link>
            <span>© 2026 AutoExplainAI</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
