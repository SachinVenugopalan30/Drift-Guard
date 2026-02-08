/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        surface: {
          50: "#f4f4f2",
          100: "#e8e8e4",
          200: "#d1d0ca",
          300: "#b5b4ab",
          400: "#98968b",
          500: "#7d7b6f",
          600: "#636159",
          700: "#4a4943",
          800: "#2a2926",
          900: "#1a1917",
          950: "#0d0d0c",
        },
        moss: {
          300: "#a3c9a8",
          400: "#7bb380",
          500: "#5a9e60",
          600: "#468a4c",
          700: "#366e3b",
        },
        amber: {
          300: "#f5c96b",
          400: "#f0b23c",
          500: "#e69c1a",
          600: "#c47f0a",
        },
        coral: {
          300: "#f09e8e",
          400: "#e87461",
          500: "#d9533c",
          600: "#b8392a",
        },
      },
      fontFamily: {
        sans: ["var(--font-dm-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-jetbrains)", "Menlo", "monospace"],
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(12px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "pulse-slow": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.6" },
        },
        sweep: {
          "0%": { transform: "rotate(0deg)" },
          "100%": { transform: "rotate(360deg)" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.5s ease-out forwards",
        "pulse-slow": "pulse-slow 3s ease-in-out infinite",
        sweep: "sweep 4s linear infinite",
      },
    },
  },
  plugins: [],
};
