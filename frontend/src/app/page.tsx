"use client";

import React, { useEffect, useState } from "react";
import { DriftGauge } from "@/components/DriftGauge";
import { DriftHeatmap } from "@/components/DriftHeatmap";
import { ModelMetricsChart } from "@/components/ModelMetricsChart";
import {
  mlflowApi,
  driftApi,
  deploymentApi,
  healthApi,
  AQ_SENSOR_FEATURES,
  ModelVersion,
  DriftAlert,
  ModelDeployment,
  ForecastResponse,
  forecastApi,
} from "@/lib/api";
import { format } from "date-fns";

export default function Dashboard() {
  const [loading, setLoading] = useState(true);
  const [currentModel, setCurrentModel] = useState<ModelVersion | null>(null);
  const [allModelVersions, setAllModelVersions] = useState<ModelVersion[]>([]);
  const [selectedVersion, setSelectedVersion] = useState<string>("");
  const [latestDrift, setLatestDrift] = useState<DriftAlert | null>(null);
  const [driftAlerts, setDriftAlerts] = useState<DriftAlert[]>([]);
  const [currentDeployment, setCurrentDeployment] =
    useState<ModelDeployment | null>(null);
  const [systemHealth, setSystemHealth] = useState<{ overall: string } | null>(
    null,
  );
  const [driftHistory, setDriftHistory] = useState<any[]>([]);
  const [forecastHorizon, setForecastHorizon] = useState(14);
  const [forecastResult, setForecastResult] =
    useState<ForecastResponse | null>(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [forecastError, setForecastError] = useState<string | null>(null);

  useEffect(() => {
    loadDashboardData();
  }, []);

  const loadDashboardData = async () => {
    try {
      setLoading(true);

      const [versions, drift, deployment, health, history, alerts] =
        await Promise.all([
        mlflowApi.getModelVersions("driftguard-model").catch(() => []),
        driftApi.getLatestDrift().catch(() => null),
        deploymentApi.getCurrentDeployment().catch(() => null),
        healthApi.getSystemHealth().catch(() => ({ overall: "unknown" })),
        driftApi.getDriftHistory(7).catch(() => []),
        driftApi.getDriftAlerts(10).catch(() => []),
      ]);

      setAllModelVersions(versions);

      const prodModel =
        versions.find((v) => v.current_stage === "Production") || versions[0];
      setCurrentModel(prodModel || null);
      setSelectedVersion(prodModel?.version || "");

      setLatestDrift(drift);
      setDriftAlerts(alerts);
      setCurrentDeployment(deployment);
      setSystemHealth(health);
      setDriftHistory(history);
    } catch (error) {
      console.error("Error loading dashboard data:", error);
    } finally {
      setLoading(false);
    }
  };

  const handleVersionChange = async (version: string) => {
    setSelectedVersion(version);
    const selectedModel = allModelVersions.find((v) => v.version === version);
    setCurrentModel(selectedModel || null);

    if (selectedModel) {
      try {
        const run = await mlflowApi.getRun(selectedModel.run_id);
        const metrics = run.data?.metrics || {};

        setCurrentDeployment({
          id: `deploy-${version}`,
          model_version: version,
          mlflow_run_id: selectedModel.run_id,
          git_commit_hash:
            run.data?.tags?.["mlflow.source.git.commit"] || "unknown",
          deployment_status:
            selectedModel.current_stage === "Production"
              ? "active"
              : "inactive",
          deployed_at: new Date(selectedModel.creation_timestamp).toISOString(),
          metrics: {
            rmse: metrics["val_rmse"] || 0,
            mae: metrics["val_mae"] || 0,
            r2_score: metrics["val_r2_score"] || 0,
            mape: metrics["val_mape"] || 0,
          },
        });
      } catch (error) {
        console.error("Error loading model metrics:", error);
      }
    }
  };

  const handleDismissAlert = async (alertId: string) => {
    await driftApi.acknowledgeDrift(alertId);
    setDriftAlerts((prev) => prev.filter((alert) => alert.id !== alertId));
  };

  const handleForecast = async () => {
    setForecastLoading(true);
    setForecastError(null);
    try {
      const result = await forecastApi.getForecast(forecastHorizon);
      if (!result) {
        setForecastError("Forecast request failed.");
      }
      setForecastResult(result);
    } catch (error) {
      setForecastError(String(error));
    } finally {
      setForecastLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <div className="relative w-12 h-12 mx-auto mb-4">
            <div className="absolute inset-0 rounded-full border-2 border-surface-800" />
            <div className="absolute inset-0 rounded-full border-2 border-t-moss-500 animate-sweep" />
          </div>
          <p className="text-xs font-mono text-surface-500 uppercase tracking-widest">
            Initializing sensors
          </p>
        </div>
      </div>
    );
  }

  const driftShare = latestDrift?.drift_share || 0;
  const driftThreshold = 50;

  const healthStatus = systemHealth?.overall || "unknown";
  const healthIndicatorClass =
    healthStatus === "healthy"
      ? "indicator-healthy"
      : healthStatus === "degraded"
        ? "indicator-warning"
        : "indicator-critical";

  return (
    <div className="min-h-screen relative grain">
      {/* Header bar */}
      <header className="border-b border-surface-800 bg-surface-950/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-[1400px] mx-auto px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2">
              {/* Stylized logo mark */}
              <div className="w-7 h-7 rounded bg-moss-600/20 border border-moss-600/30 flex items-center justify-center">
                <div className="w-2 h-2 rounded-full bg-moss-500 animate-pulse-slow" />
              </div>
              <h1 className="text-base font-semibold tracking-tight text-surface-100">
                DriftGuard
              </h1>
            </div>
            <div className="h-4 w-px bg-surface-800" />
            <span className="text-[10px] font-mono uppercase tracking-widest text-surface-500">
              Air Quality Station
            </span>
          </div>

          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <span className={`indicator ${healthIndicatorClass}`} />
              <span className="text-xs font-mono text-surface-400">
                {healthStatus.toUpperCase()}
              </span>
            </div>
            <div className="h-4 w-px bg-surface-800" />
            <span className="text-[10px] font-mono text-surface-500">
              C6H6 Benzene Monitor
            </span>
          </div>
        </div>
      </header>

      <main className="max-w-[1400px] mx-auto px-6 py-6">
        {driftAlerts.length > 0 && (
          <div className="mb-6 space-y-3">
            {driftAlerts.map((alert) => (
              <div
                key={alert.id}
                className="panel border border-coral-500/40 bg-surface-900/90"
              >
                <div className="panel-inner flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                  <div>
                    <p className="text-xs font-mono uppercase tracking-widest text-coral-300">
                      Drift alert
                    </p>
                    <p className="text-sm text-surface-100 mt-1">
                      {alert.number_of_drifted_columns} of {alert.total_columns} features
                      drifted. Share {alert.drift_share.toFixed(2)}.
                    </p>
                    <p className="text-[10px] font-mono text-surface-500 mt-1">
                      {format(new Date(alert.timestamp), "MMM dd HH:mm")}
                    </p>
                  </div>
                  <button
                    onClick={() => handleDismissAlert(alert.id)}
                    className="text-xs font-mono uppercase tracking-widest text-surface-300 border border-surface-700 px-3 py-2 rounded hover:border-coral-400 hover:text-coral-200 transition"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Top stat cards row */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
          {/* Model version card */}
          <div className="panel opacity-0 animate-fade-up stagger-1">
            <div className="panel-inner">
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-[10px] font-mono uppercase tracking-widest text-surface-500">
                  Active Model
                </h2>
                {allModelVersions.length > 1 && (
                  <select
                    value={selectedVersion}
                    onChange={(e) => handleVersionChange(e.target.value)}
                    className="text-xs font-mono bg-surface-800 border border-surface-700 rounded px-2 py-1 text-surface-300 focus:outline-none focus:ring-1 focus:ring-moss-600"
                  >
                    {allModelVersions.map((v) => (
                      <option key={v.version} value={v.version}>
                        v{v.version}
                        {v.current_stage === "Production" ? " [PROD]" : ""}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              {currentModel ? (
                <>
                  <p className="readout text-surface-100">
                    v{currentModel.version}
                  </p>
                  <div className="mt-2 flex items-center gap-2">
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-surface-800 text-surface-400">
                      {currentModel.current_stage || "None"}
                    </span>
                    <span className="text-[10px] font-mono text-surface-600">
                      {currentModel.run_id.substring(0, 8)}
                    </span>
                  </div>
                </>
              ) : (
                <p className="text-sm text-surface-500">No model deployed</p>
              )}
            </div>
          </div>

          {/* Drift status card */}
          <div className="panel opacity-0 animate-fade-up stagger-2">
            <div className="panel-inner">
              <h2 className="text-[10px] font-mono uppercase tracking-widest text-surface-500 mb-3">
                Drift Status
              </h2>
              {latestDrift ? (
                <>
                  <p
                    className={`readout ${
                      driftShare > driftThreshold
                        ? "text-coral-400"
                        : driftShare > driftThreshold * 0.5
                          ? "text-amber-400"
                          : "text-moss-400"
                    }`}
                  >
                    {latestDrift.drift_share.toFixed(1)}%
                  </p>
                  <div className="mt-2 flex items-center gap-3 text-[10px] font-mono">
                    <span className="text-surface-400">
                      {latestDrift.number_of_drifted_columns}/
                      {latestDrift.total_columns} features
                    </span>
                    <span className="text-surface-600">
                      {format(new Date(latestDrift.timestamp), "MMM dd HH:mm")}
                    </span>
                  </div>
                </>
              ) : (
                <p className="text-sm text-surface-500">No drift data</p>
              )}
            </div>
          </div>

          {/* Deployment card */}
          <div className="panel opacity-0 animate-fade-up stagger-3">
            <div className="panel-inner">
              <h2 className="text-[10px] font-mono uppercase tracking-widest text-surface-500 mb-3">
                Last Deployment
              </h2>
              {currentDeployment ? (
                <>
                  <p className="readout text-surface-100">
                    v{currentDeployment.model_version}
                  </p>
                  <div className="mt-2 flex items-center gap-3 text-[10px] font-mono">
                    <span
                      className={`px-1.5 py-0.5 rounded ${
                        currentDeployment.deployment_status === "active"
                          ? "bg-moss-600/15 text-moss-400"
                          : "bg-surface-800 text-surface-400"
                      }`}
                    >
                      {currentDeployment.deployment_status.toUpperCase()}
                    </span>
                    <span className="text-surface-600">
                      {format(
                        new Date(currentDeployment.deployed_at),
                        "MMM dd HH:mm",
                      )}
                    </span>
                  </div>
                </>
              ) : (
                <p className="text-sm text-surface-500">No deployments</p>
              )}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 mb-6">
          <div className="panel opacity-0 animate-fade-up stagger-6 lg:col-span-2">
            <div className="panel-inner">
              <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 mb-4">
                <div>
                  <h2 className="text-[10px] font-mono uppercase tracking-widest text-surface-500">
                    Forecast (next x days)
                  </h2>
                  <p className="text-xs text-surface-400 mt-1">
                    Uses the latest production reading when available.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={1}
                    max={90}
                    value={forecastHorizon}
                    onChange={(e) => setForecastHorizon(Number(e.target.value))}
                    className="w-24 bg-surface-800 border border-surface-700 rounded px-2 py-1 text-xs font-mono text-surface-300 focus:outline-none focus:ring-1 focus:ring-moss-600"
                  />
                  <button
                    onClick={handleForecast}
                    disabled={forecastLoading}
                    className="text-xs font-mono uppercase tracking-widest text-surface-200 border border-moss-600/50 px-3 py-2 rounded hover:border-moss-400 hover:text-moss-200 transition disabled:opacity-60"
                  >
                    {forecastLoading ? "Running" : "Generate"}
                  </button>
                </div>
              </div>

              {forecastError && (
                <p className="text-xs font-mono text-coral-300">{forecastError}</p>
              )}

              {forecastResult ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="panel bg-surface-950/50 border border-surface-800">
                    <div className="panel-inner">
                      <p className="text-[10px] font-mono uppercase tracking-widest text-surface-500">
                        Drift check
                      </p>
                      <p className="readout text-surface-100 mt-2">
                        {forecastResult.drift_detected ? "Detected" : "Stable"}
                      </p>
                      <p className="text-xs text-surface-500 mt-1">
                        Share: {forecastResult.drift_share?.toFixed(2) ?? "n/a"}
                      </p>
                    </div>
                  </div>
                  <div className="panel bg-surface-950/50 border border-surface-800">
                    <div className="panel-inner">
                      <p className="text-[10px] font-mono uppercase tracking-widest text-surface-500">
                        Model version
                      </p>
                      <p className="readout text-surface-100 mt-2">
                        v{forecastResult.model_version}
                      </p>
                      <p className="text-xs text-surface-500 mt-1">
                        {forecastResult.count} points
                      </p>
                    </div>
                  </div>
                  <div className="md:col-span-2">
                    <div className="divide-y divide-surface-800">
                      {forecastResult.forecasts.map((point) => (
                        <div
                          key={point.timestamp}
                          className="flex items-center justify-between py-2 text-xs font-mono"
                        >
                          <span className="text-surface-400">
                            {format(new Date(point.timestamp), "MMM dd")}
                          </span>
                          <span className="text-surface-100">
                            {point.prediction.toFixed(2)} ug/m3
                          </span>
                          <span className="text-surface-600">
                            {point.method}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-surface-500">
                  Generate a forecast to see the next {forecastHorizon} days.
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Gauge + Drifted features row */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-6">
          <div className="opacity-0 animate-fade-up stagger-4">
            <DriftGauge
              value={driftShare}
              threshold={driftThreshold}
              title="Drift Detection"
            />
          </div>

          <div className="panel opacity-0 animate-fade-up stagger-5">
            <div className="panel-inner">
              <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400 mb-4">
                Dataset Overview
              </h3>
              <div className="space-y-2">
                {[
                  { label: "Source", value: "UCI Machine Learning Repository" },
                  {
                    label: "Location",
                    value: "Italian city, road-level sensor",
                  },
                  { label: "Period", value: "Mar 2004 - Feb 2005" },
                  { label: "Frequency", value: "Hourly" },
                  { label: "Observations", value: "9,358" },
                  { label: "Sensors", value: "13 (5 metal-oxide)" },
                  { label: "Target", value: "C6H6(GT) Benzene ug/m3" },
                  { label: "Features", value: "Lag, rolling, temporal, RoC" },
                ].map(({ label, value }) => (
                  <div
                    key={label}
                    className="flex items-center justify-between px-3 py-2 rounded bg-surface-800/50 border border-surface-800"
                  >
                    <span className="text-[10px] font-mono uppercase tracking-wider text-surface-500">
                      {label}
                    </span>
                    <span className="text-xs font-mono text-surface-300">
                      {value}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Metrics + Traceability row */}
        {currentDeployment && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mb-6">
            <div className="panel opacity-0 animate-fade-up stagger-6">
              <div className="panel-inner">
                <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400 mb-4">
                  Model Performance
                </h3>
                <div className="grid grid-cols-2 gap-3">
                  {[
                    {
                      key: "rmse",
                      label: "RMSE",
                      val: currentDeployment.metrics.rmse,
                      color: "moss",
                    },
                    {
                      key: "mae",
                      label: "MAE",
                      val: currentDeployment.metrics.mae,
                      color: "amber",
                    },
                    {
                      key: "r2",
                      label: "R2",
                      val: currentDeployment.metrics.r2_score,
                      color: "coral",
                    },
                    {
                      key: "mape",
                      label: "MAPE",
                      val: currentDeployment.metrics.mape,
                      color: "moss",
                    },
                  ].map(({ key, label, val, color }) => (
                    <div
                      key={key}
                      className="px-3 py-3 rounded bg-surface-800/40 border border-surface-800"
                    >
                      <p className="text-[10px] font-mono uppercase tracking-wider text-surface-500 mb-1">
                        {label}
                      </p>
                      <p
                        className={`readout ${
                          color === "moss"
                            ? "text-moss-400"
                            : color === "amber"
                              ? "text-amber-400"
                              : "text-coral-400"
                        }`}
                      >
                        {key === "r2"
                          ? val.toFixed(4)
                          : key === "mape"
                            ? `${val.toFixed(1)}%`
                            : val.toFixed(2)}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="panel opacity-0 animate-fade-up stagger-7">
              <div className="panel-inner">
                <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400 mb-4">
                  Traceability
                </h3>
                <div className="space-y-2">
                  {[
                    {
                      label: "Model Version",
                      value: `v${currentDeployment.model_version}`,
                    },
                    {
                      label: "MLflow Run",
                      value: currentDeployment.mlflow_run_id.substring(0, 12),
                    },
                    {
                      label: "Git Commit",
                      value: currentDeployment.git_commit_hash.substring(0, 7),
                    },
                    { label: "Target", value: "C6H6(GT) Benzene" },
                  ].map(({ label, value }) => (
                    <div
                      key={label}
                      className="flex items-center justify-between px-3 py-2.5 rounded bg-surface-800/40 border border-surface-800"
                    >
                      <span className="text-[10px] font-mono uppercase tracking-wider text-surface-500">
                        {label}
                      </span>
                      <code className="text-xs font-mono text-surface-300">
                        {value}
                      </code>
                    </div>
                  ))}
                </div>

                <a
                  href={`${process.env.MLFLOW_TRACKING_URI}/#/experiments/1/runs/${currentDeployment.mlflow_run_id}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="mt-4 block w-full px-4 py-2 text-center text-xs font-mono uppercase tracking-wider rounded border border-moss-600/30 bg-moss-600/10 text-moss-400 hover:bg-moss-600/20 transition-colors"
                >
                  Open in MLflow
                </a>
              </div>
            </div>
          </div>
        )}

        {/* Drift heatmap */}
        {driftHistory.length > 0 && (
          <div className="mb-6 opacity-0 animate-fade-up stagger-8">
            <DriftHeatmap
              data={driftHistory}
              features={[...AQ_SENSOR_FEATURES]}
            />
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-surface-800 py-4">
        <div className="max-w-[1400px] mx-auto px-6 flex items-center justify-between">
          <span className="text-[10px] font-mono text-surface-600">
            DriftGuard MLOps Reliability Engine
          </span>
          <span className="text-[10px] font-mono text-surface-600">
            UCI Air Quality Dataset / Benzene C6H6(GT)
          </span>
        </div>
      </footer>
    </div>
  );
}
