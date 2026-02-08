/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,

  env: {
    API_BASE_URL: process.env.API_BASE_URL || "http://localhost:8000",
    MLFLOW_TRACKING_URI:
      process.env.MLFLOW_TRACKING_URI || "http://localhost:5000",
  },
};

module.exports = nextConfig;
