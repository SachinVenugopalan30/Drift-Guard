import React from "react";

interface DriftGaugeProps {
  value: number;
  threshold: number;
  title: string;
  unit?: string;
}

// Circular gauge styled as an industrial monitoring instrument.
// The arc fills from green (moss) through amber to red (coral) based on
// how close the drift value is to the threshold.
export const DriftGauge: React.FC<DriftGaugeProps> = ({
  value,
  threshold,
  title,
  unit = "%",
}) => {
  const ratio = Math.min(value / threshold, 1);
  const percentage = ratio * 100;

  const getColor = () => {
    if (percentage < 50)
      return { main: "#5a9e60", glow: "rgba(90,158,96,0.3)" };
    if (percentage < 80)
      return { main: "#f0b23c", glow: "rgba(240,178,60,0.3)" };
    return { main: "#d9533c", glow: "rgba(217,83,60,0.3)" };
  };

  const getStatus = () => {
    if (percentage < 50) return "NOMINAL";
    if (percentage < 80) return "ELEVATED";
    return "CRITICAL";
  };

  const { main, glow } = getColor();
  const status = getStatus();

  // SVG arc parameters: 270-degree sweep starting from bottom-left
  const radius = 42;
  const circumference = 2 * Math.PI * radius;
  const arcLength = circumference * 0.75; // 270 degrees
  const filledLength = arcLength * ratio;

  return (
    <div className="panel">
      <div className="panel-inner">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-medium uppercase tracking-wider text-surface-400">
            {title}
          </h3>
          <span
            className="text-xs font-mono px-2 py-0.5 rounded-full border"
            style={{
              color: main,
              borderColor: main,
              backgroundColor: `${main}10`,
            }}
          >
            {status}
          </span>
        </div>

        <div className="relative w-44 h-44 mx-auto my-4">
          <svg viewBox="0 0 100 100" className="w-full h-full">
            {/* Background arc */}
            <circle
              cx="50"
              cy="50"
              r={radius}
              fill="none"
              stroke="#2a2926"
              strokeWidth="5"
              strokeDasharray={`${arcLength} ${circumference}`}
              strokeDashoffset={-circumference * 0.125}
              strokeLinecap="round"
              transform="rotate(0 50 50)"
            />

            {/* Tick marks around the arc */}
            {Array.from({ length: 13 }).map((_, i) => {
              const angle = 135 + (i * 270) / 12;
              const rad = (angle * Math.PI) / 180;
              const x1 = 50 + 35 * Math.cos(rad);
              const y1 = 50 + 35 * Math.sin(rad);
              const x2 = 50 + 38 * Math.cos(rad);
              const y2 = 50 + 38 * Math.sin(rad);
              return (
                <line
                  key={i}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="#4a4943"
                  strokeWidth="0.5"
                />
              );
            })}

            {/* Filled arc */}
            <circle
              cx="50"
              cy="50"
              r={radius}
              fill="none"
              stroke={main}
              strokeWidth="5"
              strokeDasharray={`${filledLength} ${circumference}`}
              strokeDashoffset={-circumference * 0.125}
              strokeLinecap="round"
              className="transition-all duration-700 ease-out"
              style={{ filter: `drop-shadow(0 0 4px ${glow})` }}
            />
          </svg>

          {/* Center readout */}
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="readout-lg" style={{ color: main }}>
              {value.toFixed(1)}
            </span>
            <span className="text-xs font-mono text-surface-400 -mt-1">
              {unit}
            </span>
          </div>
        </div>

        <div className="flex items-center justify-center gap-1.5 text-xs font-mono text-surface-500">
          <span>THRESH</span>
          <span className="text-surface-300">
            {threshold}
            {unit}
          </span>
        </div>
      </div>
    </div>
  );
};
