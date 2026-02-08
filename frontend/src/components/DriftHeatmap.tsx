import React from "react";
import { format } from "date-fns";

interface DriftDataPoint {
  timestamp: string;
  feature: string;
  drift_score: number;
}

interface DriftHeatmapProps {
  data: DriftDataPoint[];
  features: string[];
  threshold?: number;
}

// Heatmap table for per-feature drift scores over time.
// Uses a green-to-red color scale with the dark theme.
export const DriftHeatmap: React.FC<DriftHeatmapProps> = ({
  data,
  features,
  threshold = 0.05,
}) => {
  const timestamps = Array.from(new Set(data.map((d) => d.timestamp))).sort();

  const getColor = (score: number): string => {
    if (score === 0) return "transparent";
    if (score < threshold * 0.5) return "rgba(90,158,96,0.25)";
    if (score < threshold) return "rgba(240,178,60,0.3)";
    if (score < threshold * 2) return "rgba(232,116,97,0.35)";
    return "rgba(217,83,60,0.5)";
  };

  const getTextColor = (score: number): string => {
    if (score === 0) return "#636159";
    if (score < threshold) return "#a3c9a8";
    if (score < threshold * 2) return "#f5c96b";
    return "#e87461";
  };

  const getValue = (feature: string, timestamp: string) => {
    const point = data.find(
      (d) => d.feature === feature && d.timestamp === timestamp,
    );
    return point?.drift_score || 0;
  };

  return (
    <div className="panel">
      <div className="panel-inner">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400">
            Feature Drift Heatmap
          </h3>
          <span className="text-xs font-mono text-surface-500">7d window</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead>
              <tr>
                <th className="px-3 py-2 text-left text-[10px] font-mono font-normal uppercase tracking-widest text-surface-500">
                  Sensor
                </th>
                {timestamps.map((ts) => (
                  <th
                    key={ts}
                    className="px-2 py-2 text-center text-[10px] font-mono font-normal text-surface-500"
                  >
                    {format(new Date(ts), "MM/dd")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {features.map((feature) => (
                <tr key={feature} className="border-t border-surface-800/50">
                  <td className="px-3 py-2 text-xs font-mono text-surface-300 whitespace-nowrap">
                    {feature}
                  </td>
                  {timestamps.map((ts) => {
                    const val = getValue(feature, ts);
                    return (
                      <td
                        key={ts}
                        className="px-2 py-2 text-center"
                        style={{ backgroundColor: getColor(val) }}
                      >
                        <span
                          className="text-[11px] font-mono tabular-nums"
                          style={{ color: getTextColor(val) }}
                        >
                          {val > 0 ? val.toFixed(3) : "-"}
                        </span>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="divider mt-4 mb-3" />

        <div className="flex items-center justify-end gap-4 text-[10px] font-mono text-surface-500">
          <div className="flex items-center gap-1.5">
            <div
              className="w-3 h-3 rounded-sm"
              style={{ backgroundColor: "rgba(90,158,96,0.25)" }}
            />
            <span>Low</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div
              className="w-3 h-3 rounded-sm"
              style={{ backgroundColor: "rgba(240,178,60,0.3)" }}
            />
            <span>Medium</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div
              className="w-3 h-3 rounded-sm"
              style={{ backgroundColor: "rgba(217,83,60,0.5)" }}
            />
            <span>High</span>
          </div>
        </div>
      </div>
    </div>
  );
};
