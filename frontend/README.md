# DriftGuard Dashboard

Real-time MLOps monitoring dashboard for DriftGuard - visualizes drift metrics, model performance, and deployment status.

## Features

- **Real-time Drift Monitoring**: Gauge charts showing current drift levels vs thresholds
- **Feature Drift Heatmap**: 7-day heatmap of feature-level drift scores
- **Model Performance Tracking**: Historical metrics (RMSE, MAE, R²) visualization
- **Deployment Traceability**: Links to MLflow runs, Git commits, and DVC versions
- **System Health Status**: Real-time API and MLflow service health

## Tech Stack

- **Framework**: Next.js 14 (App Router)
- **Language**: TypeScript
- **Styling**: Tailwind CSS
- **Charts**: Recharts
- **API Client**: Axios

## Prerequisites

- Node.js 18+ or npm/yarn
- DriftGuard API running on `http://localhost:8000`
- MLflow server running on `http://localhost:5000`

## Installation

```bash
cd frontend

# Install dependencies
npm install
# or
yarn install
```

## Development

```bash
# Start development server
npm run dev
# or
yarn dev
```

Open [http://localhost:3000](http://localhost:3000) to view the dashboard.

## Environment Variables

Create a `.env.local` file:

```env
API_BASE_URL=http://localhost:8000
MLFLOW_TRACKING_URI=http://localhost:5000
```

## Project Structure

```
frontend/
├── src/
│   ├── app/
│   │   ├── layout.tsx          # Root layout
│   │   ├── page.tsx             # Main dashboard page
│   │   └── globals.css          # Global styles
│   ├── components/
│   │   ├── DriftGauge.tsx       # Circular gauge for drift metrics
│   │   ├── DriftHeatmap.tsx     # Feature drift heatmap
│   │   └── ModelMetricsChart.tsx # Performance metrics line chart
│   └── lib/
│       └── api.ts               # API client utilities
├── public/                      # Static assets
├── package.json
├── tsconfig.json
├── tailwind.config.js
└── next.config.js
```

## API Integration

The dashboard fetches data from:

### DriftGuard API (`http://localhost:8000`)
- `GET /api/v1/drift/alerts` - Drift alert history
- `GET /api/v1/drift/latest` - Latest drift status
- `GET /api/v1/drift/history?days=7` - Drift history for heatmap
- `GET /api/v1/deployments/current` - Current deployment info
- `GET /health` - API health status

### MLflow API (`http://localhost:5000`)
- `GET /api/2.0/mlflow/registered-models/get` - Model versions
- `GET /api/2.0/mlflow/runs/get` - Run details
- `GET /api/2.0/mlflow/runs/search` - Search runs
- `GET /health` - MLflow health status

**Note**: The DriftGuard API endpoints need to be implemented in the FastAPI backend (see Phase 6 backend tasks).

## Building for Production

```bash
# Create production build
npm run build

# Start production server
npm start
```

## Docker Deployment

```bash
# Build Docker image
docker build -t driftguard-dashboard:latest .

# Run container
docker run -p 3000:3000 \
  -e API_BASE_URL=http://api:8000 \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  driftguard-dashboard:latest
```

## Components

### DriftGauge
Circular gauge visualization showing current drift percentage against threshold.

```tsx
<DriftGauge
  value={driftShare}
  threshold={50}
  title="Drift Detection"
  unit="%"
/>
```

### DriftHeatmap
Heatmap showing feature-level drift scores over the last 7 days.

```tsx
<DriftHeatmap
  data={driftHistory}
  features={['feature1', 'feature2', 'feature3']}
  threshold={0.05}
/>
```

### ModelMetricsChart
Line chart showing model performance metrics over time.

```tsx
<ModelMetricsChart
  data={metricsHistory}
  metric="rmse"  // or 'mae', 'r2_score'
/>
```

## Customization

### Changing Drift Thresholds

Edit `src/app/page.tsx`:

```tsx
const driftThreshold = 50; // Change to your threshold
```

### Adding New Metrics

1. Update types in `src/lib/api.ts`
2. Add new API calls to fetch data
3. Create visualization component
4. Add to dashboard in `src/app/page.tsx`

### Styling

Colors and themes are configured in `tailwind.config.js`:

```js
theme: {
  extend: {
    colors: {
      primary: { ... },
      success: '#10b981',
      warning: '#f59e0b',
      danger: '#ef4444',
    },
  },
}
```

## Troubleshooting

### Dashboard shows "No data available"

**Cause**: Backend API not running or unreachable

**Solution**:
1. Ensure FastAPI server is running: `uvicorn src.api.main:app --reload`
2. Check API_BASE_URL in `.env.local`
3. Verify CORS settings in backend

### MLflow data not loading

**Cause**: MLflow server not accessible

**Solution**:
1. Start MLflow: `mlflow server --host 0.0.0.0 --port 5000`
2. Check MLFLOW_TRACKING_URI configuration
3. Verify MLflow has registered models

### Charts not rendering

**Cause**: Missing or invalid data

**Solution**:
1. Check browser console for errors
2. Verify data format matches TypeScript interfaces
3. Ensure data arrays are not empty

## Next Steps

- Add real-time updates with WebSockets or polling
- Implement user authentication
- Add alert configuration UI
- Create model comparison views
- Add export functionality for reports

## License

Part of the DriftGuard MLOps Reliability Engine project.
