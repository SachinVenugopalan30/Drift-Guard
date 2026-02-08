import React from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { format } from "date-fns";

interface MetricDataPoint {
  timestamp: string;
  rmse: number;
  mae: number;
  r2_score: number;
  model_version: string;
}

interface ModelMetricsChartProps {
  data: MetricDataPoint[];
  metric: "rmse" | "mae" | "r2_score";
}

const METRIC_CONFIG = {
  rmse: { label: "RMSE", color: "#7bb380", unit: "ug/m3" },
  mae: { label: "MAE", color: "#f0b23c", unit: "ug/m3" },
  r2_score: { label: "R2", color: "#e87461", unit: "" },
};

// Line chart for model performance metrics over time.
// Styled with the dark panel aesthetic, muted grid lines, and
// color-coded traces per metric type.
export const ModelMetricsChart: React.FC<ModelMetricsChartProps> = ({
  data,
  metric,
}) => {
  const config = METRIC_CONFIG[metric];

  const formattedData = data.map((point) => ({
    ...point,
    date: format(new Date(point.timestamp), "MM/dd HH:mm"),
  }));

  return (
    <div className="panel">
      <div className="panel-inner">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400">
            {config.label} Over Time
          </h3>
          {config.unit && (
            <span className="text-[10px] font-mono text-surface-500">
              {config.unit}
            </span>
          )}
        </div>

        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={formattedData}>
            <CartesianGrid
              strokeDasharray="2 4"
              stroke="#2a2926"
              vertical={false}
            />
            <XAxis
              dataKey="date"
              tick={{
                fill: "#636159",
                fontSize: 10,
                fontFamily: "var(--font-jetbrains)",
              }}
              axisLine={{ stroke: "#2a2926" }}
              tickLine={false}
            />
            <YAxis
              tick={{
                fill: "#636159",
                fontSize: 10,
                fontFamily: "var(--font-jetbrains)",
              }}
              axisLine={false}
              tickLine={false}
              width={45}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#1a1917",
                border: "1px solid #2a2926",
                borderRadius: "6px",
                fontFamily: "var(--font-jetbrains)",
                fontSize: "11px",
                color: "#e8e8e4",
              }}
              labelStyle={{ color: "#98968b" }}
            />
            <Line
              type="monotone"
              dataKey={metric}
              stroke={config.color}
              strokeWidth={2}
              dot={{
                r: 3,
                fill: "#1a1917",
                stroke: config.color,
                strokeWidth: 2,
              }}
              activeDot={{ r: 5, fill: config.color }}
              name={config.label}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};
