import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Gauge,
  LayoutDashboard,
  Snowflake,
  Thermometer,
  Wind,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "./services/api";


const NAV_ITEMS = [
  ["overview", LayoutDashboard, "Overview"],
  ["live", Activity, "Live Sensors"],
  ["predictions", Thermometer, "Temperature Prediction"],
  ["health", Snowflake, "Cooling Health"],
  ["alerts", AlertTriangle, "Risk Alerts"],
  ["analytics", BarChart3, "Historical Analytics"],
  ["performance", Gauge, "Model Performance"],
];


function StatusBadge({ source }) {
  return (
    <span className={`badge ${source === "synthetic" ? "badge-synthetic" : "badge-real"}`}>
      {source === "synthetic" ? "SIMULATED" : "REAL"}
    </span>
  );
}


function MetricCard({ label, value, unit, icon: Icon, tone = "cyan" }) {
  return (
    <article className="metric-card">
      <div className={`metric-icon ${tone}`}>
        <Icon size={20} />
      </div>
      <div>
        <span className="metric-label">{label}</span>
        <strong>{value ?? "--"} <small>{unit}</small></strong>
      </div>
    </article>
  );
}

function DataTable({ columns, rows, emptyMessage }) {
  if (!rows.length) return <div className="empty-state">{emptyMessage}</div>;

  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead>
          <tr>{columns.map((column) => <th key={column.label}>{column.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              {columns.map((column) => <td key={column.label}>{column.render(row)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ForecastChart({ data }) {
  if (!data.length) return <div className="empty-state">No prediction history available</div>;

  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1b2a3d" />
        <XAxis dataKey="index" stroke="#718096" />
        <YAxis stroke="#718096" domain={["auto", "auto"]} />
        <Tooltip contentStyle={{ background: "#101c2d", border: "1px solid #26384d" }} />
        <Legend />
        <Line type="monotone" dataKey="temperature30" name="30 minutes" stroke="#22d3ee" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="temperature60" name="60 minutes" stroke="#a78bfa" strokeWidth={2} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function SensorHistoryChart({ data }) {
  if (!data.length) return <div className="empty-state">No sensor history available</div>;

  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1b2a3d" />
        <XAxis dataKey="index" stroke="#718096" />
        <YAxis stroke="#718096" domain={["auto", "auto"]} />
        <Tooltip contentStyle={{ background: "#101c2d", border: "1px solid #26384d" }} />
        <Legend />
        <Line type="monotone" dataKey="inlet" name="Inlet °C" stroke="#22d3ee" strokeWidth={2} dot={false} />
        <Line type="monotone" dataKey="outlet" name="Outlet °C" stroke="#a78bfa" strokeWidth={2} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function formatTimestamp(value) {
  return value ? new Date(value).toLocaleString() : "—";
}

function formatNumber(value, digits = 1) {
  return Number.isFinite(value) ? value.toFixed(digits) : "—";
}


export default function App() {
  const [active, setActive] = useState("overview");
  const [sensors, setSensors] = useState([]);
  const [predictions, setPredictions] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [metrics, setMetrics] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    let mounted = true;
    async function load() {
      try {
        const [sensorData, predictionData, alertData, metricData] = await Promise.all([
          api.sensors(),
          api.predictions(),
          api.alerts(),
          api.metrics(),
        ]);
        if (!mounted) return;
        setSensors(sensorData);
        setPredictions(predictionData);
        setAlerts(alertData);
        setMetrics(metricData);
        setError("");
      } catch (err) {
        if (mounted) setError("FastAPI is unavailable. Start the backend on port 8000.");
      }
    }
    load();
    const interval = window.setInterval(load, 5000);
    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, []);

  const latestSensor = sensors[0];
  const latestPrediction = predictions[0];
  const chartData = useMemo(
    () =>
      [...predictions]
        .reverse()
        .slice(-30)
        .map((item, index) => ({
          index: index + 1,
          temperature30: item.temperature_30m_c,
          temperature60: item.temperature_60m_c,
        })),
    [predictions],
  );
  const sensorChartData = useMemo(
    () =>
      [...sensors]
        .reverse()
        .slice(-60)
        .map((item, index) => ({
          index: index + 1,
          inlet: item.server_inlet_temperature_c,
          outlet: item.server_outlet_temperature_c,
        })),
    [sensors],
  );
  const riskClass = latestPrediction?.risk_level?.toLowerCase().replace(/\s+/g, "_") || "normal";

  const heading = NAV_ITEMS.find(([id]) => id === active)?.[2] || "Overview";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark"><Snowflake size={22} /></div>
          <div><strong>Cooling</strong><span>Intelligence</span></div>
        </div>
        <nav>
          {NAV_ITEMS.map(([id, Icon, label]) => (
            <button key={id} className={active === id ? "nav-active" : ""} onClick={() => setActive(id)}>
              <Icon size={18} /><span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="system-status"><span /> API monitoring</div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div><p>Data Center Operations</p><h1>{heading}</h1></div>
          {latestSensor && <StatusBadge source={latestSensor.data_source} />}
        </header>

        {error && <div className="error-banner">{error}</div>}

        <section className="metrics-grid">
          <MetricCard label="Current Inlet" value={latestSensor?.server_inlet_temperature_c?.toFixed(1)} unit="°C" icon={Thermometer} />
          <MetricCard label="30-Min Forecast" value={latestPrediction?.temperature_30m_c?.toFixed(1)} unit="°C" icon={Activity} tone="violet" />
          <MetricCard label="60-Min Forecast" value={latestPrediction?.temperature_60m_c?.toFixed(1)} unit="°C" icon={Gauge} tone="amber" />
          <MetricCard label="Airflow" value={latestSensor?.airflow_rate_cfm?.toFixed(0)} unit="CFM" icon={Wind} tone="green" />
        </section>

        {active === "overview" && (
          <>
            <section className="dashboard-grid">
              <article className="panel chart-panel">
                <div className="panel-heading">
                  <div><span>Forecast Trend</span><h2>Predicted temperature</h2></div>
                  <span className="live-pill"><span /> Live</span>
                </div>
                <div className="chart-wrap"><ForecastChart data={chartData} /></div>
              </article>
              <article className="panel sensor-panel">
                <div className="panel-heading"><div><span>Telemetry</span><h2>Live sensors</h2></div></div>
                {latestSensor ? (
                  <div className="sensor-list">
                    {[
                      ["Inlet", latestSensor.server_inlet_temperature_c, "°C"],
                      ["Outlet", latestSensor.server_outlet_temperature_c, "°C"],
                      ["Humidity", latestSensor.room_humidity_percent, "%"],
                      ["Cooling power", latestSensor.cooling_power_kw, "kW"],
                      ["IT power", latestSensor.it_equipment_power_kw, "kW"],
                      ["Fan speed", latestSensor.fan_speed_rpm, "RPM"],
                    ].map(([label, value, unit]) => (
                      <div className="sensor-row" key={label}><span>{label}</span><strong>{formatNumber(value)} <small>{unit}</small></strong></div>
                    ))}
                  </div>
                ) : <div className="empty-state">Waiting for sensor data</div>}
              </article>
              <article className="panel alerts-panel">
                <div className="panel-heading"><div><span>Safety</span><h2>Cooling risk alerts</h2></div></div>
                {latestPrediction ? (
                  <div className={`risk-card risk-${riskClass}`}>
                    <AlertTriangle size={22} />
                    <div><strong>{latestPrediction.risk_level}</strong><span>Current predicted cooling risk</span></div>
                  </div>
                ) : <div className="empty-state">No risk classification available</div>}
                {alerts.slice(0, 4).map((alert) => (
                  <div className="alert-row" key={alert.id}><strong>{alert.risk_level}</strong><span>{alert.message}</span></div>
                ))}
              </article>
            </section>
            {metrics.length > 0 && (
              <section className="panel metrics-panel">
                <div className="panel-heading"><div><span>Model</span><h2>Evaluation metrics</h2></div></div>
                <div className="metric-table">
                  {metrics.map((metric) => (
                    <div key={metric.id}><strong>{metric.horizon}</strong><span>MAE {formatNumber(metric.mae, 2)}</span><span>RMSE {formatNumber(metric.rmse, 2)}</span><span>R² {formatNumber(metric.r2, 3)}</span></div>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {active === "live" && (
          <section className="panel">
            <div className="panel-heading"><div><span>Telemetry</span><h2>Latest sensor readings</h2></div></div>
            <DataTable
              rows={sensors}
              emptyMessage="Waiting for sensor data"
              columns={[
                { label: "Time", render: (row) => formatTimestamp(row.timestamp) },
                { label: "Source", render: (row) => row.data_source === "synthetic" ? "SIMULATED" : "REAL" },
                { label: "Inlet °C", render: (row) => formatNumber(row.server_inlet_temperature_c) },
                { label: "Outlet °C", render: (row) => formatNumber(row.server_outlet_temperature_c) },
                { label: "Humidity %", render: (row) => formatNumber(row.room_humidity_percent) },
                { label: "Airflow CFM", render: (row) => formatNumber(row.airflow_rate_cfm, 0) },
                { label: "Cooling kW", render: (row) => formatNumber(row.cooling_power_kw) },
                { label: "IT kW", render: (row) => formatNumber(row.it_equipment_power_kw) },
                { label: "Pressure bar", render: (row) => formatNumber(row.compressor_pressure_bar, 2) },
                { label: "Fan RPM", render: (row) => formatNumber(row.fan_speed_rpm, 0) },
              ]}
            />
          </section>
        )}

        {active === "predictions" && (
          <>
            <section className="panel chart-panel">
              <div className="panel-heading"><div><span>Forecast Trend</span><h2>30- and 60-minute temperatures</h2></div></div>
              <div className="chart-wrap"><ForecastChart data={chartData} /></div>
            </section>
            <section className="panel metrics-panel">
              <div className="panel-heading"><div><span>History</span><h2>Recent predictions</h2></div></div>
              <DataTable
                rows={predictions}
                emptyMessage="No prediction history available"
                columns={[
                  { label: "Time", render: (row) => formatTimestamp(row.timestamp) },
                  { label: "30 min °C", render: (row) => formatNumber(row.temperature_30m_c) },
                  { label: "60 min °C", render: (row) => formatNumber(row.temperature_60m_c) },
                  { label: "Risk", render: (row) => row.risk_level },
                ]}
              />
            </section>
          </>
        )}

        {active === "health" && (
          <section className="dashboard-grid">
            <article className="panel">
              <div className="panel-heading"><div><span>Assessment</span><h2>Cooling risk status</h2></div></div>
              {latestPrediction ? (
                <div className={`risk-card risk-${riskClass}`}>
                  <AlertTriangle size={22} />
                  <div><strong>{latestPrediction.risk_level}</strong><span>Calculated from forecasts and the current inlet temperature</span></div>
                </div>
              ) : <div className="empty-state">A prediction is required to assess cooling risk</div>}
              <p className="health-note">Risk thresholds are configurable. Treat this demo assessment as advisory only; validate thresholds against equipment specifications before operational use.</p>
            </article>
            <article className="panel">
              <div className="panel-heading"><div><span>Latest values</span><h2>Sensor and forecast temperatures</h2></div></div>
              <div className="sensor-list">
                <div className="sensor-row"><span>Current inlet</span><strong>{formatNumber(latestSensor?.server_inlet_temperature_c)} °C</strong></div>
                <div className="sensor-row"><span>Forecast at 30 min</span><strong>{formatNumber(latestPrediction?.temperature_30m_c)} °C</strong></div>
                <div className="sensor-row"><span>Forecast at 60 min</span><strong>{formatNumber(latestPrediction?.temperature_60m_c)} °C</strong></div>
                <div className="sensor-row"><span>Risk alerts recorded</span><strong>{alerts.length}</strong></div>
              </div>
            </article>
          </section>
        )}

        {active === "alerts" && (
          <section className="panel">
            <div className="panel-heading"><div><span>Safety</span><h2>Cooling risk alerts</h2></div></div>
            <DataTable
              rows={alerts}
              emptyMessage="No risk alerts have been recorded"
              columns={[
                { label: "Time", render: (row) => formatTimestamp(row.timestamp) },
                { label: "Risk", render: (row) => row.risk_level },
                { label: "Details", render: (row) => row.message },
              ]}
            />
          </section>
        )}

        {active === "analytics" && (
          <section className="panel chart-panel">
            <div className="panel-heading"><div><span>Historical telemetry</span><h2>Server inlet and outlet temperatures</h2></div></div>
            <div className="chart-wrap"><SensorHistoryChart data={sensorChartData} /></div>
          </section>
        )}

        {active === "performance" && (
          <section className="panel">
            <div className="panel-heading"><div><span>Model evaluation</span><h2>ANN and persistence baseline</h2></div></div>
            <div className="evaluation-notice">The current ANN did not outperform the persistence baseline on the synthetic holdout. Metrics are demo-only and are not evidence of real-world forecasting performance.</div>
            {metrics.length ? (
              <div className="metric-table">
                {metrics.map((metric) => (
                  <div key={metric.id}><strong>{metric.horizon}</strong><span>MAE {formatNumber(metric.mae, 2)}</span><span>RMSE {formatNumber(metric.rmse, 2)}</span><span>R² {formatNumber(metric.r2, 3)}</span></div>
                ))}
              </div>
            ) : <div className="empty-state">No evaluation metrics available</div>}
          </section>
        )}
      </main>
    </div>
  );
}