#!/usr/bin/env bash
# run_all.sh — Start all Object Counting Demo services (Conda version)
#
# Usage: bash run_all.sh
#
# Services started (in order):
#   1. clipcount_service  — port 8001
#   2. florence2_service   — port 8002
#   3. gdino_service       — port 8003
#   4. backend_gateway     — port 8000
#   5. frontend (Streamlit) — port 8501
#
# Each service gets its own conda environment named: env_<service_name>

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
PIDS=()
PYTHON_VERSION="3.12"

# ── Initialize conda for script usage ──────────────────────────────────────
# Detect conda installation path
if [ -n "$CONDA_EXE" ]; then
    CONDA_BASE="$(dirname "$(dirname "$CONDA_EXE")")"
elif command -v conda &>/dev/null; then
    CONDA_BASE="$(conda info --base 2>/dev/null)"
else
    echo "ERROR: conda not found. Please install Anaconda/Miniconda first."
    exit 1
fi

# Source conda.sh so we can use 'conda activate' in this script
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
else
    echo "ERROR: Cannot find conda.sh at $CONDA_BASE/etc/profile.d/conda.sh"
    exit 1
fi

# ── Cleanup: kill all background processes on exit ──────────────────────────
cleanup() {
    echo ""
    echo "Shutting down all services..."
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null
            echo "  Stopped PID $pid"
        fi
    done
    wait 2>/dev/null
    echo "All services stopped."
}
trap cleanup EXIT INT TERM

# ── Helper: create conda env + install deps ─────────────────────────────────
setup_conda_env() {
    local service_dir="$1"
    local service_name="$(basename "$service_dir")"
    local env_name="env_${service_name}"

    # Create conda env if it doesn't exist
    if ! conda env list | grep -q "^${env_name} "; then
        echo "Creating conda environment '$env_name' (Python $PYTHON_VERSION) ..."
        conda create -n "$env_name" python="$PYTHON_VERSION" -y --quiet
    else
        echo "Conda environment '$env_name' already exists."
    fi

    echo "Installing dependencies for $service_name ..."
    conda run -n "$env_name" pip install --quiet --upgrade pip
    conda run -n "$env_name" pip install --quiet -r "$service_dir/requirements.txt"
}

# ── Setup conda environments ───────────────────────────────────────────────
echo "========================================="
echo " Setting up conda environments"
echo "========================================="

SERVICES=(clipcount_service florence2_service gdino_service backend_gateway frontend)

for svc in "${SERVICES[@]}"; do
    setup_conda_env "$PROJECT_ROOT/$svc"
done

echo ""
echo "========================================="
echo " Starting services"
echo "========================================="

# ── 1. ClipCount_Service (port 8001) ────────────────────────────────────────
echo "Starting clipcount_service on port 8001 ..."
(cd "$PROJECT_ROOT/clipcount_service" && \
    conda run -n env_clipcount_service \
    env PYTHONPATH="$PROJECT_ROOT" \
    python -m uvicorn main:app --host 0.0.0.0 --port 8001) &
PIDS+=($!)
sleep 2

# ── 2. Florence2_Service (port 8002) ───────────────────────────────────────
echo "Starting florence2_service on port 8002 ..."
(cd "$PROJECT_ROOT/florence2_service" && \
    conda run -n env_florence2_service \
    env PYTHONPATH="$PROJECT_ROOT" \
    python -m uvicorn main:app --host 0.0.0.0 --port 8002) &
PIDS+=($!)
sleep 2

# ── 3. GDino_Service (port 8003) ───────────────────────────────────────────
echo "Starting gdino_service on port 8003 ..."
(cd "$PROJECT_ROOT/gdino_service" && \
    conda run -n env_gdino_service \
    env PYTHONPATH="$PROJECT_ROOT" \
    python -m uvicorn main:app --host 0.0.0.0 --port 8003) &
PIDS+=($!)
sleep 2

# ── 4. Backend Gateway (port 8000) ─────────────────────────────────────────
echo "Starting backend_gateway on port 8000 ..."
(cd "$PROJECT_ROOT/backend_gateway" && \
    conda run -n env_backend_gateway \
    env PYTHONPATH="$PROJECT_ROOT" \
    python -m uvicorn main:app --host 0.0.0.0 --port 8000) &
PIDS+=($!)
sleep 1

# ── 5. Frontend — Streamlit (port 8501) ────────────────────────────────────
echo "Starting frontend on port 8501 ..."
(cd "$PROJECT_ROOT/frontend" && \
    conda run -n env_frontend \
    env PYTHONPATH="$PROJECT_ROOT" \
    streamlit run app.py --server.port 8501 --server.headless true) &
PIDS+=($!)

echo ""
echo "========================================="
echo " All services are running"
echo "========================================="
echo "  Frontend:          http://localhost:8501"
echo "  Backend Gateway:   http://localhost:8000"
echo "  ClipCount Service: http://localhost:8001"
echo "  Florence2 Service: http://localhost:8002"
echo "  GDino Service:     http://localhost:8003"
echo ""
echo "Conda environments used:"
echo "  clipcount_service  → env_clipcount_service"
echo "  florence2_service   → env_florence2_service"
echo "  gdino_service       → env_gdino_service"
echo "  backend_gateway     → env_backend_gateway"
echo "  frontend            → env_frontend"
echo ""
echo "Press Ctrl+C to stop all services."

# Wait for all background processes
wait
