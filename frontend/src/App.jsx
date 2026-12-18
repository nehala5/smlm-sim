import { useEffect, useState } from "react";

const DEFAULT_PARAMS = {
  structure: "ring",
  n_fluor: 200,
  jitter_nm: 0,
  ring_diam_nm: 100,
  line_sep_nm: 80,
  line_angle_deg: 0,
  fil_amp_nm: 250,
  n_frames: 300,
  p_on: 0.006,
  mean_on_frames: 1.5,
  mean_photons: 1500,
  pixel_size_nm: 100,
  psf_sigma_nm: 87.0,
  bg_photons: 10,
  read_noise_std: 2,
  seed: 42,
  frame_idx: 0,
  fit_method: "mle",
  thresh_std: 4.0,
  bin_size_nm: 10,
  enable_drift: false,
  drift_vx: 0.05,
  drift_vy: -0.03,
};

export default function App() {
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [tab, setTab] = useState("sim");
  const [simData, setSimData] = useState(null);
  const [simLoading, setSimLoading] = useState(false);
  const [recData, setRecData] = useState(null);
  const [recLoading, setRecLoading] = useState(false);
  const [experiments, setExperiments] = useState([]);

  const update = (key, value) => setParams((prev) => ({ ...prev, [key]: value }));

  const runSimulate = async (p = params) => {
    setSimLoading(true);
    try {
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(p),
      });
      setSimData(await res.json());
    } finally {
      setSimLoading(false);
    }
  };

  const runReconstruct = async () => {
    setRecLoading(true);
    try {
      const res = await fetch("/api/reconstruct", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params),
      });
      setRecData(await res.json());
    } finally {
      setRecLoading(false);
    }
  };

  useEffect(() => {
    runSimulate(DEFAULT_PARAMS);
    fetch("/api/experiments")
      .then((r) => r.json())
      .then((d) => setExperiments(d.experiments || []))
      .catch(() => {});
  }, []);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h2>SMLM Parameters</h2>

        <div className="group">
          <h3>1. Structure</h3>
          <label>
            Target Geometry
            <select value={params.structure} onChange={(e) => update("structure", e.target.value)}>
              <option value="ring">Ring (Nuclear Pore)</option>
              <option value="lines">Parallel Lines</option>
              <option value="filament">Curved Filament</option>
            </select>
          </label>
          <label>
            Fluorophores (N): {params.n_fluor}
            <input type="range" min={50} max={600} step={25} value={params.n_fluor} onChange={(e) => update("n_fluor", Number(e.target.value))} />
          </label>
          <label>
            Labeling jitter (nm): {params.jitter_nm}
            <input type="range" min={0} max={20} step={1} value={params.jitter_nm} onChange={(e) => update("jitter_nm", Number(e.target.value))} />
          </label>
          {params.structure === "ring" && (
            <label>
              Ring diameter (nm): {params.ring_diam_nm}
              <input type="range" min={40} max={300} step={10} value={params.ring_diam_nm} onChange={(e) => update("ring_diam_nm", Number(e.target.value))} />
            </label>
          )}
          {params.structure === "lines" && (
            <>
              <label>
                Line separation (nm): {params.line_sep_nm}
                <input type="range" min={20} max={300} step={10} value={params.line_sep_nm} onChange={(e) => update("line_sep_nm", Number(e.target.value))} />
              </label>
              <label>
                Line angle (deg): {params.line_angle_deg}
                <input type="range" min={0} max={90} step={5} value={params.line_angle_deg} onChange={(e) => update("line_angle_deg", Number(e.target.value))} />
              </label>
            </>
          )}
          {params.structure === "filament" && (
            <label>
              Amplitude (nm): {params.fil_amp_nm}
              <input type="range" min={50} max={400} step={25} value={params.fil_amp_nm} onChange={(e) => update("fil_amp_nm", Number(e.target.value))} />
            </label>
          )}
        </div>

        <div className="group">
          <h3>2. Blinking</h3>
          <label>
            Frames: {params.n_frames}
            <input type="range" min={50} max={1000} step={50} value={params.n_frames} onChange={(e) => update("n_frames", Number(e.target.value))} />
          </label>
          <label>
            p_on: {params.p_on.toFixed(3)}
            <input type="range" min={0.002} max={0.1} step={0.002} value={params.p_on} onChange={(e) => update("p_on", Number(e.target.value))} />
          </label>
          <label>
            Mean photons (N0): {params.mean_photons}
            <input type="range" min={100} max={5000} step={100} value={params.mean_photons} onChange={(e) => update("mean_photons", Number(e.target.value))} />
          </label>
        </div>

        <div className="group">
          <h3>3. Camera & Optics</h3>
          <label>
            Pixel size (nm): {params.pixel_size_nm}
            <input type="number" min={20} max={200} step={10} value={params.pixel_size_nm} onChange={(e) => update("pixel_size_nm", Number(e.target.value))} />
          </label>
          <label>
            PSF sigma (nm): {params.psf_sigma_nm}
            <input type="number" min={30} max={200} step={5} value={params.psf_sigma_nm} onChange={(e) => update("psf_sigma_nm", Number(e.target.value))} />
          </label>
          <label>
            Background (photons/px): {params.bg_photons}
            <input type="range" min={0} max={50} step={1} value={params.bg_photons} onChange={(e) => update("bg_photons", Number(e.target.value))} />
          </label>
          <label>
            Read noise std: {params.read_noise_std}
            <input type="range" min={0} max={10} step={0.5} value={params.read_noise_std} onChange={(e) => update("read_noise_std", Number(e.target.value))} />
          </label>
          <label>
            Seed
            <input type="number" min={0} max={99999} value={params.seed} onChange={(e) => update("seed", Number(e.target.value))} />
          </label>
        </div>

        <div className="group">
          <h3>4. Localization & Drift</h3>
          <label>
            Estimator
            <select value={params.fit_method} onChange={(e) => update("fit_method", e.target.value)}>
              <option value="mle">Poisson MLE (fixed sigma)</option>
              <option value="lsq">2D Gaussian LSQ</option>
            </select>
          </label>
          <label>
            Threshold (MAD std): {params.thresh_std}
            <input type="range" min={2.5} max={7} step={0.5} value={params.thresh_std} onChange={(e) => update("thresh_std", Number(e.target.value))} />
          </label>
          <label className="checkbox-row">
            <input type="checkbox" checked={params.enable_drift} onChange={(e) => update("enable_drift", e.target.checked)} />
            Simulate drift & RCC correction
          </label>
          {params.enable_drift && (
            <>
              <label>
                Drift vx (nm/frame): {params.drift_vx.toFixed(2)}
                <input type="range" min={-0.15} max={0.15} step={0.01} value={params.drift_vx} onChange={(e) => update("drift_vx", Number(e.target.value))} />
              </label>
              <label>
                Drift vy (nm/frame): {params.drift_vy.toFixed(2)}
                <input type="range" min={-0.15} max={0.15} step={0.01} value={params.drift_vy} onChange={(e) => update("drift_vy", Number(e.target.value))} />
              </label>
            </>
          )}
        </div>
      </aside>

      <main className="content">
        <header className="header">
          <div>
            <h1>Single-Molecule Localization Microscopy (SMLM)</h1>
            <p className="subtitle">
              Physically accurate forward simulator, Poisson MLE/LSQ localization, RCC drift correction &amp; quantitative benchmarks
            </p>
          </div>
          <nav className="tabs">
            <button className={tab === "sim" ? "active" : ""} onClick={() => setTab("sim")}>
              Stage 1: Simulator
            </button>
            <button className={tab === "rec" ? "active" : ""} onClick={() => setTab("rec")}>
              Stage 2 &amp; 4: Reconstruction
            </button>
            <button className={tab === "exp" ? "active" : ""} onClick={() => setTab("exp")}>
              Stages 3–5: Experiments
            </button>
          </nav>
        </header>

        {tab === "sim" && (
          <section className="panel">
            <div className="toolbar">
              <label className="frame-slider">
                Frame #{params.frame_idx}
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, params.n_frames - 1)}
                  value={params.frame_idx}
                  onChange={(e) => {
                    const next = { ...params, frame_idx: Number(e.target.value) };
                    setParams(next);
                    runSimulate(next);
                  }}
                />
              </label>
              <button className="primary" onClick={() => runSimulate(params)} disabled={simLoading}>
                {simLoading ? "Simulating..." : "Update Simulation"}
              </button>
            </div>
            {simData?.image_b64 && (
              <img className="plot-img" src={`data:image/png;base64,${simData.image_b64}`} alt="Stage 1 simulation" />
            )}
            {simData?.metrics && (
              <div className="metrics-grid">
                <div className="card"><span>PSF FWHM</span><strong>{simData.metrics.fwhm_nm} nm</strong></div>
                <div className="card"><span>Mean ON / frame</span><strong>{simData.metrics.mean_on_per_frame}</strong></div>
                <div className="card"><span>Signal (noiseless / true)</span><strong>{simData.metrics.noiseless_sum} / {simData.metrics.expected_sum}</strong></div>
                <div className="card"><span>Total events</span><strong>{simData.metrics.total_events}</strong></div>
              </div>
            )}
          </section>
        )}

        {tab === "rec" && (
          <section className="panel">
            <div className="toolbar">
              <button className="primary" onClick={runReconstruct} disabled={recLoading}>
                {recLoading ? `Running ${params.n_frames} frames (${params.fit_method.toUpperCase()})...` : "Run Detection & Reconstruction"}
              </button>
            </div>
            {recData?.error && <div className="error-box">{recData.error}</div>}
            {recData?.image_b64 && (
              <img className="plot-img" src={`data:image/png;base64,${recData.image_b64}`} alt="Stage 2 reconstruction" />
            )}
            {recData?.metrics && (
              <div className="metrics-grid">
                <div className="card"><span>Localizations</span><strong>{recData.metrics.n_localizations}</strong></div>
                <div className="card"><span>Median Thompson Precision</span><strong>{recData.metrics.median_precision_nm} nm</strong></div>
                <div className="card"><span>Median Photons</span><strong>{recData.metrics.median_photons}</strong></div>
                {recData.metrics.est_drift && (
                  <div className="card">
                    <span>RCC Drift Est (vx, vy)</span>
                    <strong>({recData.metrics.est_drift[0]}, {recData.metrics.est_drift[1]}) nm/fr</strong>
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {tab === "exp" && (
          <section className="panel">
            {experiments.map((exp) => (
              <details key={exp.stem} className="exp-card" open={exp.stem === "exp1_precision_vs_photons"}>
                <summary>{exp.title}</summary>
                {exp.image_url && <img className="plot-img" src={exp.image_url} alt={exp.title} />}
                {exp.rows?.length > 0 && (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          {Object.keys(exp.rows[0]).map((k) => (
                            <th key={k}>{k}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {exp.rows.map((row, i) => (
                          <tr key={i}>
                            {Object.values(row).map((v, j) => (
                              <td key={j}>{v}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </details>
            ))}
          </section>
        )}
      </main>
    </div>
  );
}
