# Project Synapse — Cross-Origin Constraint

A web-based MARL simulation harness for **"The Inevitable Calculus of Language"** — testing whether language emerges as the formalization of stabilized relational constraints under sustained multi-system coupling.

**License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — See [LICENSE](LICENSE)

## Architecture

| Layer | Technology |
|-------|-----------|
| Frontend | React + Vite + TypeScript + Tailwind CSS |
| Charts | Recharts (line/bar) + Canvas (heatmap/grid) |
| State | Zustand |
| Backend | FastAPI + WebSocket |
| Database | SQLite (Alembic-ready, Postgres-swappable) |
| Simulation | PyTorch + NumPy + SciPy |
| Reports | ReportLab (PDF) + JSON + Markdown |
| Integrity | SHA-256 hash chain |

---

## Installation

### Prerequisites

| Requirement | Minimum Version | Check with |
|-------------|-----------------|------------|
| Python | 3.11+ | `python --version` |
| pip | 21+ | `pip --version` |
| Node.js | 18+ | `node --version` |
| npm | 9+ | `npm --version` |
| Git | any | `git --version` |

PyTorch requires ~2GB of disk space. A GPU is not required — the simulation runs on CPU.

### Step 1: Clone the Repository

```bash
git clone https://github.com/btisler-DS/Cross-Origin-Constraint.git
cd Cross-Origin-Constraint
```

### Step 2: Install Backend

```bash
cd backend
pip install -r requirements.txt
```

This installs FastAPI, PyTorch, NumPy, SciPy, SQLAlchemy, ReportLab, and related packages. On first run, PyTorch may take a few minutes to download (~800MB for CPU-only).

**Verify the install:**

```bash
python -c "import torch; import fastapi; print('Backend OK')"
```

### Step 3: Install Frontend

Open a **second terminal** and run:

```bash
cd frontend
npm install
```

This installs React, Vite, Tailwind CSS, Recharts, Zustand, and related packages.

**Verify the install:**

```bash
npx vite --version
```

### Step 4: Start the Backend

From the `backend/` directory:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

You should see:

```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Leave this terminal running.

### Step 5: Start the Frontend

From the `frontend/` directory (second terminal):

```bash
npm run dev
```

You should see:

```
VITE v5.x.x  ready in XXX ms
➜  Local:   http://localhost:5173/
```

### Step 6: Open the Application

Open your browser to **http://localhost:5173**

Click **Start Run** to begin a simulation. You will see:
- Live metrics updating in real-time
- Agent trajectories on the grid
- Charts building epoch by epoch
- Signal entropy heatmap evolving

A 100-epoch run takes approximately 8-10 minutes on a modern CPU.

### Alternative: Docker

```bash
docker compose up --build
```

- Frontend: http://localhost:3000
- Backend: http://localhost:8000

### Alternative: CLI Only (No Web UI)

```bash
cd backend
python -m simulation.engine --seed 42 --epochs 20 --episodes 5
```

### Run Tests

```bash
cd backend
python -m pytest tests/ -v
```

---

## Three Agents

- **Agent A (RNN)** — Sequential processor, sees 1D distance sequence
- **Agent B (Conv3D)** — Spatial processor, sees 3D volumetric "acoustic echo" (NOT a perfect map)
- **Agent C (GNN)** — Cross-modal attention translator, decides group actions

## Three Commandments

### 1. Hardware Friction Mandate
Agent B's 3D perception is NOT a perfect voxel grid. The `get_3d_density_map()` uses a linear decay gradient ("Volumetric Echo") — obstacles appear as 1s across all Z-layers, the target as a gradient that increases as the agent approaches. This friction forces Agent C to become a translator, not a pass-through.

### 2. Landauer Limit Calibration
The `communication_tax_rate` is exposed as a tunable hyperparameter in the frontend Parameter Form. The goal is to find the "Critical Tax Rate" — the exact point where the cost of silence exceeds the cost of coordination.

### 3. Transfer Entropy Baseline
TE is recorded for all 6 directed pairs. We look for asymmetry — specifically whether Agent C (GNN) starts "listening" more to Agent B (3D map) than Agent A (1D sequence). This asymmetry is proof of "Relational Hierarchy" in the emergent protocol.

## Key Features

- Real-time WebSocket streaming of epoch metrics
- Animated grid replay with per-step agent trajectories
- Signal entropy heatmap with viridis scientific colormap
- SHA-256 hash chain for tamper-evident experiment logging
- Ablation kill switch (sever communication mid-run)
- Perturbation controls (double cost, flip axes, signal noise)
- Transfer entropy for all 6 directed agent pairs
- Zipf's law analysis on emergent signal distributions
- Energy ROI tracking (success per joule)
- Run comparison with overlay charts
- Configuration presets (Deep-Sea, Aerial, Social)
- Model weight export (.pt) for protocol inspection

## Reports

Reports are generated in three formats (PDF, JSON, Markdown) with four analysis modules:

1. **Phase Transition — The Entropy Cliff** — Detects the sharpest entropy drop and checks whether mutual information rises simultaneously, confirming the transition from noise to structured protocol.
2. **The Isomorphism Bridge — Agent C as Weaver** — Analyzes the Transfer Entropy matrix to determine if Agent C serves as a cross-modal translator between A and B.
3. **Zipf's Law Validation — Linguistic Efficiency** — Fits a power law to signal frequency distributions. An exponent near 1.0 indicates the agents developed "short codes" for frequent concepts.
4. **Perturbation Resilience** — Measures survival rate before, during, and after communication kill to prove the protocol is load-bearing.

## Hash Chain

Each epoch produces a tamper-evident hash:

```
hash_N = SHA-256( hash_{N-1} | canonical_json(epoch_N_metrics) | seed )
```

Verification endpoint: `POST /api/runs/{id}/hash-chain/verify`

## Bug Fixes Applied

Six bugs from the original proof-of-concept were fixed during the build:

1. REINFORCE loss uses `torch.stack(losses).sum()` (not int accumulation)
2. CommBuffer `.detach()` prevents gradient leakage
3. Entropy computed on normalized probabilities (not raw counts)
4. 3D density clamped to `>= 0.0`
5. Full seed management (torch/numpy/random/PYTHONHASHSEED)
6. Agent B uses `AdaptiveAvgPool3d(4)` for grid-size independence

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/runs` | Create + start a simulation |
| GET | `/api/runs` | List all runs |
| GET | `/api/runs/{id}` | Run details |
| POST | `/api/runs/{id}/stop` | Stop simulation |
| POST | `/api/runs/{id}/pause` | Pause simulation |
| POST | `/api/runs/{id}/resume` | Resume simulation |
| GET | `/api/runs/{id}/epochs` | Full epoch metrics |
| GET | `/api/runs/{id}/hash-chain` | Hash chain |
| POST | `/api/runs/{id}/hash-chain/verify` | Verify integrity |
| POST | `/api/runs/{id}/interventions` | Trigger intervention |
| GET | `/api/runs/{id}/report/pdf` | Download PDF report |
| GET | `/api/runs/{id}/report/json` | Download JSON report |
| GET | `/api/runs/{id}/report/md` | Download Markdown report |
| GET | `/api/runs/{id}/weights` | Download model weights |
| GET | `/api/presets` | List presets |
| WS | `/ws/runs/{id}/stream` | Live metrics WebSocket |

## Build Report

See [BUILD_REPORT.md](BUILD_REPORT.md) for a detailed accounting of all files, dependencies, test coverage, verified runs, and known limitations.

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License** (CC BY-NC 4.0).

You are free to share and adapt this work for non-commercial purposes with appropriate attribution. See [LICENSE](LICENSE) for full terms.
