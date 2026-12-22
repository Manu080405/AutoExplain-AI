
import { Link } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Boxes,
  Database,
  GitCompareArrows,
  Microscope,
  ShieldCheck,
} from "lucide-react";

import { ROUTES } from "../../constants/routes";
import Button from "../../components/common/Button";

const C = {
  paper: "#F5F2EA",
  white: "#FBFAF6",
  ink: "#292821",
  muted: "#777367",
  line: "#DED9CD",
  orange: "#C56C38",
  dark: "#292821",
  green: "#657B64",
};

function Brand() {
  return (
    <Link to={ROUTES.HOME} className="flex items-center gap-2.5">
      <div className="flex h-8 w-8 items-center justify-center rounded-md bg-[#C56C38]">
        <Boxes size={17} color="white" strokeWidth={2.2} />
      </div>
      <span className="text-[15px] font-semibold tracking-tight text-[#292821]">
        AutoExplainAI
      </span>
    </Link>
  );
}

function ImportanceChart() {
  const rows = [
    ["Sex", 100, "0.2052"],
    ["Passenger class", 60, "0.1240"],
    ["Age", 28, "0.0577"],
    ["Fare", 22, "0.0454"],
    ["Embarked", 15, "0.0315"],
  ];

  return (
    <div className="space-y-[17px]">
      {rows.map(([name, width, value], i) => (
        <div key={name}>
          <div className="mb-2 flex justify-between gap-3">
            <span className="text-[12px] text-[#39372F]">{name}</span>
            <span className="font-mono text-[10px] text-[#858073]">
              {value}
            </span>
          </div>
          <div className="h-[5px] overflow-hidden bg-[#EAE6DC]">
            <div
              className="h-full"
              style={{
                width: `${width}%`,
                background: i === 0 ? C.orange : "#77796D",
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function ProductScreen() {
  return (
    <div className="border border-[#DCD7CB] bg-[#FBFAF6] shadow-[0_18px_60px_rgba(41,40,33,0.08)]">
      <div className="flex items-center justify-between border-b border-[#E5E0D5] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-[#657B64]" />
          <span className="text-[10px] font-medium tracking-wide text-[#625F55]">
            EXPERIMENT / TITANIC
          </span>
        </div>
        <span className="font-mono text-[10px] text-[#858073]">
          RUN_6B28B8
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-[1fr_0.85fr]">
        <div className="border-b border-[#E5E0D5] p-5 sm:border-b-0 sm:border-r sm:p-6">
          <p className="text-[10px] uppercase tracking-wider text-[#858073]">
            Model performance
          </p>
          <div className="mt-3 flex items-baseline gap-2">
            <span className="font-serif text-5xl text-[#292821]">
              79.33
            </span>
            <span className="text-xs text-[#777367]">%</span>
          </div>
          <p className="mt-1 text-[11px] text-[#777367]">
            Test accuracy · GradientBoosting
          </p>

          <div className="mt-7 grid grid-cols-2 gap-4 border-t border-[#E5E0D5] pt-5">
            <div>
              <p className="text-[10px] text-[#858073]">ROC-AUC</p>
              <p className="mt-1 font-mono text-lg text-[#292821]">
                0.8043
              </p>
            </div>
            <div>
              <p className="text-[10px] text-[#858073]">F1 score</p>
              <p className="mt-1 font-mono text-lg text-[#292821]">
                0.7883
              </p>
            </div>
          </div>

          <div className="mt-6 border-t border-[#E5E0D5] pt-4">
            <div className="flex items-center justify-between">
              <span className="text-[10px] text-[#777367]">
                Reproduction check
              </span>
              <span className="text-[10px] font-medium text-[#657B64]">
                Verified
              </span>
            </div>
            <div className="mt-2 h-1 bg-[#EAE6DC]">
              <div className="h-full w-full bg-[#657B64]" />
            </div>
          </div>
        </div>

        <div className="p-5 sm:p-6">
          <p className="text-[10px] uppercase tracking-wider text-[#858073]">
            Feature importance
          </p>
          <h3 className="mb-6 mt-3 font-serif text-2xl text-[#292821]">
            What drives the model?
          </h3>
          <ImportanceChart />
          <div className="mt-6 border-t border-[#E5E0D5] pt-4">
            <p className="text-[10px] leading-5 text-[#777367]">
              Mean absolute SHAP contribution across the explained
              dataset.
            </p>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#E5E0D5] px-4 py-3 sm:px-5">
        <span className="text-[10px] text-[#777367]">
          Illustrative interface using an actual project experiment
        </span>
        <span className="font-mono text-[10px] text-[#777367]">
          179 SAMPLES
        </span>
      </div>
    </div>
  );
}

function DataFlow() {
  const nodes = [
    { title: "Raw data", detail: "CSV dataset" },
    { title: "Preparation", detail: "Transformations" },
    { title: "Training", detail: "Candidate models" },
    { title: "Interpretation", detail: "SHAP analysis" },
  ];

  return (
    <div className="grid grid-cols-2 gap-0 border-l border-t border-[#DCD7CB] sm:grid-cols-4">
      {nodes.map((node, index) => (
        <div
          key={node.title}
          className="border-b border-r border-[#DCD7CB] p-4 sm:p-5"
        >
          <div className="mb-7 flex items-center justify-between">
            <span className="font-mono text-[10px] text-[#999487]">
              {String(index + 1).padStart(2, "0")}
            </span>
            {index === 3 && (
              <Microscope size={15} color={C.orange} />
            )}
          </div>
          <h3 className="text-sm font-semibold text-[#292821]">
            {node.title}
          </h3>
          <p className="mt-1 text-[11px] text-[#777367]">
            {node.detail}
          </p>
        </div>
      ))}
    </div>
  );
}

function ContributionVisual() {
  return (
    <div className="border border-[#DCD7CB] bg-[#FBFAF6] p-5 sm:p-7">
      <div className="flex items-center justify-between border-b border-[#E5E0D5] pb-4">
        <span className="text-[11px] font-medium text-[#39372F]">
          Individual prediction
        </span>
        <span className="font-mono text-[10px] text-[#858073]">
          TEST ROW 41
        </span>
      </div>

      <div className="py-6">
        <div className="flex items-end justify-between gap-4">
          <div>
            <p className="text-[10px] text-[#777367]">
              Predicted probability
            </p>
            <p className="mt-1 font-serif text-5xl text-[#292821]">
              98.83%
            </p>
          </div>
          <div className="text-right">
            <p className="text-[10px] text-[#777367]">
              Base probability
            </p>
            <p className="mt-1 font-mono text-sm text-[#292821]">
              37.75%
            </p>
          </div>
        </div>

        <div className="mt-6 h-2 bg-[#EAE6DC]">
          <div className="h-full w-[98.83%] bg-[#C56C38]" />
        </div>
      </div>

      <div className="border-t border-[#E5E0D5] pt-4">
        <p className="mb-4 text-[10px] text-[#777367]">
          Largest contributions to this prediction
        </p>

        {[
          ["Age", "+0.2618", true],
          ["Pclass", "+0.1435", true],
          ["Sex", "+0.1097", true],
          ["Fare", "-0.0252", false],
        ].map(([name, value, positive]) => (
          <div
            key={name}
            className="flex items-center justify-between border-b border-[#EEEAE1] py-3 last:border-0"
          >
            <span className="text-xs text-[#39372F]">{name}</span>
            <span
              className={`font-mono text-xs ${
                positive ? "text-[#657B64]" : "text-[#B65E48]"
              }`}
            >
              {value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function LandingPage() {
  return (
    <div
      className="min-h-screen overflow-x-hidden"
      style={{
        background: C.paper,
        color: C.ink,
        fontFamily: "Arial, Helvetica, sans-serif",
      }}
    >
      <header className="border-b border-[#DED9CD] bg-[#F5F2EA]/95">
        <div className="mx-auto flex min-h-[70px] max-w-7xl items-center justify-between px-5 sm:px-8 lg:px-12">
          <Brand />

          <div className="flex items-center gap-3 sm:gap-6">
            <Link
              to={ROUTES.LOGIN}
              className="text-xs text-[#625F55] hover:text-[#292821] sm:text-sm"
            >
              Sign in
            </Link>
            <Link to={ROUTES.SIGNUP}>
              <Button size="sm">
                Get started <ArrowUpRight size={14} />
              </Button>
            </Link>
          </div>
        </div>
      </header>

      <main>
        {/* Hero */}
        <section className="mx-auto grid max-w-7xl items-center gap-12 px-5 pb-16 pt-16 sm:px-8 sm:pb-20 sm:pt-20 lg:grid-cols-[0.88fr_1.12fr] lg:gap-14 lg:px-12 lg:pb-28 lg:pt-24">
          <div>
            <p className="text-[11px] font-medium tracking-wide text-[#777367]">
              A WORKSPACE FOR INTERPRETABLE MACHINE LEARNING
            </p>

            <h1
              className="mt-7 max-w-xl font-serif text-[clamp(2.8rem,5.8vw,5rem)] leading-[1.12] text-[#292821]"
              style={{ letterSpacing: "-0.025em" }}
            >
              Look inside the model. Understand its decisions.
            </h1>

            <p className="mt-7 max-w-md text-sm leading-7 text-[#6D695F] sm:text-base">
              AutoExplainAI takes tabular datasets through profiling,
              preprocessing and automated model training, then opens
              up the resulting predictions with SHAP-based explanations.
            </p>

            <div className="mt-9 flex flex-wrap items-center gap-3">
              <Link to={ROUTES.SIGNUP}>
                <Button size="lg">
                  Start an experiment <ArrowRight size={15} />
                </Button>
              </Link>
              <Link
                to={ROUTES.LOGIN}
                className="px-3 py-3 text-sm text-[#625F55] hover:text-[#292821]"
              >
                Open workspace
              </Link>
            </div>

            <div className="mt-12 flex flex-wrap gap-x-7 gap-y-3 border-t border-[#DED9CD] pt-5">
              <span className="flex items-center gap-2 text-[11px] text-[#777367]">
                <Database size={14} /> Tabular data
              </span>
              <span className="flex items-center gap-2 text-[11px] text-[#777367]">
                <GitCompareArrows size={14} /> Model comparison
              </span>
              <span className="flex items-center gap-2 text-[11px] text-[#777367]">
                <Microscope size={14} /> SHAP explanations
              </span>
            </div>
          </div>

          <div className="min-w-0 lg:pl-3">
            <ProductScreen />
          </div>
        </section>

        {/* Workflow */}
        <section className="border-y border-[#DED9CD] bg-[#EEEAE0]">
          <div className="mx-auto max-w-7xl px-5 py-14 sm:px-8 sm:py-16 lg:px-12">
            <div className="mb-8 grid gap-5 sm:grid-cols-[1fr_0.65fr] sm:items-end">
              <h2 className="max-w-xl font-serif text-3xl leading-tight sm:text-4xl">
                From a dataset to a model you can examine.
              </h2>
              <p className="text-sm leading-6 text-[#777367]">
                Each stage contributes to a connected and reproducible
                machine learning experiment.
              </p>
            </div>
            <DataFlow />
          </div>
        </section>

        {/* Explanations */}
        <section className="mx-auto grid max-w-7xl gap-12 px-5 py-16 sm:px-8 sm:py-20 lg:grid-cols-[0.9fr_1.1fr] lg:items-center lg:gap-20 lg:px-12 lg:py-28">
          <div>
            <p className="text-[11px] text-[#777367]">
              BEYOND THE PREDICTED CLASS
            </p>
            <h2 className="mt-5 max-w-lg font-serif text-3xl leading-[1.2] sm:text-4xl">
              A prediction is an outcome. An explanation is the evidence.
            </h2>
            <p className="mt-6 max-w-md text-sm leading-7 text-[#777367]">
              Inspect which input features influence a model's
              predictions. Compare overall feature importance with
              individual prediction contributions, and examine
              the evidence behind each interpretation.
            </p>

            <div className="mt-8 space-y-4">
              {[
                "Global feature importance",
                "Individual prediction contributions",
                "Structured evidence and narrative",
                "Reproduction and reliability checks",
              ].map((item) => (
                <div key={item} className="flex items-center gap-3">
                  <ShieldCheck
                    size={15}
                    className="shrink-0 text-[#657B64]"
                  />
                  <span className="text-xs text-[#4E4B43]">{item}</span>
                </div>
              ))}
            </div>
          </div>

          <ContributionVisual />
        </section>

        {/* Technical statement */}
        <section className="bg-[#292821] text-[#F5F2EA]">
          <div className="mx-auto grid max-w-7xl gap-8 px-5 py-14 sm:px-8 sm:py-16 lg:grid-cols-[1fr_0.75fr] lg:items-center lg:px-12 lg:py-20">
            <h2 className="max-w-2xl font-serif text-3xl leading-tight sm:text-4xl">
              Machine learning should be evaluated, questioned and understood.
            </h2>
            <p className="max-w-md text-sm leading-7 text-[#BDB8AC]">
              Model performance is only one part of the story. AutoExplainAI
              brings evaluation, diagnostics and interpretable results
              together so that model behaviour can be examined rather than
              simply accepted.
            </p>
          </div>
        </section>

        {/* Closing */}
        <section className="mx-auto flex max-w-7xl flex-col gap-8 px-5 py-16 sm:px-8 sm:py-20 md:flex-row md:items-center md:justify-between lg:px-12 lg:py-24">
          <div className="max-w-xl">
            <h2 className="font-serif text-3xl leading-tight sm:text-4xl">
              Bring your data. Examine what the model learns.
            </h2>
            <p className="mt-4 text-sm leading-7 text-[#777367]">
              Start with a tabular dataset and follow its journey
              through training, evaluation and explainability.
            </p>
          </div>

          <Link to={ROUTES.SIGNUP} className="shrink-0">
            <Button size="lg">
              Create your workspace <ArrowUpRight size={15} />
            </Button>
          </Link>
        </section>
      </main>

      <footer className="border-t border-[#DED9CD]">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-5 py-7 sm:flex-row sm:items-center sm:justify-between sm:px-8 lg:px-12">
          <Brand />
          <p className="text-[11px] text-[#777367]">
            Explainable AutoML for tabular classification.
          </p>
          <span className="text-[11px] text-[#999487]">
            © 2026 AutoExplainAI
          </span>
        </div>
      </footer>
    </div>
  );
}
