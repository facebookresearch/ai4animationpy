#!/usr/bin/env bash
# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_VERSION="3.12.13"
TORCH_INDEX_URL=
TORCH_INDEX_URL="${AI4A_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
export PYTHONNOUSERSITE=1

usage() {
  cat <<EOF
Usage: $(basename "$0") <environment-name>

Create or reuse the named Conda environment and install AI4Animation in
editable mode.

Environment variables:
  AI4A_TORCH_INDEX_URL PyTorch wheel index used on Windows (default: cu128).
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$#" -eq 0 || -z "${1:-}" ]]; then
  printf 'Error: an environment name is required.\n\n' >&2
  usage >&2
  exit 2
fi
if [[ "$#" -ne 1 ]]; then
  printf 'Error: expected exactly one environment name.\n\n' >&2
  usage >&2
  exit 2
fi
ENV_NAME="$1"

if ! command -v conda >/dev/null 2>&1; then
  printf 'Conda was not found on PATH. Install Conda and rerun this script.\n' >&2
  exit 1
fi

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) PLATFORM="windows" ;;
  Linux*) PLATFORM="linux" ;;
  Darwin*) PLATFORM="macos" ;;
  *)
    printf 'Unsupported platform: %s\n' "$(uname -s)" >&2
    exit 1
    ;;
esac

run_in_env() {
  conda run -n "${ENV_NAME}" "$@"
}

if run_in_env python -c "import sys" >/dev/null 2>&1; then
  printf 'Using existing Conda environment: %s\n' "${ENV_NAME}"
else
  printf 'Creating Conda environment %s with Python %s...\n' \
    "${ENV_NAME}" "${PYTHON_VERSION}"
  conda create --yes --name "${ENV_NAME}" "python=${PYTHON_VERSION}" pip
fi

ACTUAL_PYTHON_VERSION="$(
  run_in_env python -c 'import platform; print(platform.python_version())' \
    | tr -d '\r\n'
)"
if [[ "${ACTUAL_PYTHON_VERSION}" != "${PYTHON_VERSION}" ]]; then
  cat >&2 <<EOF
Conda environment '${ENV_NAME}' uses Python ${ACTUAL_PYTHON_VERSION}, but
pyproject.toml requires Python ${PYTHON_VERSION}. Remove or rename that environment,
then rerun this installer.
EOF
  exit 1
fi

run_in_env python -m pip install --upgrade pip setuptools wheel

if [[ "${PLATFORM}" == "windows" ]]; then
  run_in_env python -m pip install "msvc-runtime==14.40.33807"
  run_in_env python -m pip install --upgrade \
    torch torchvision torchaudio \
    --index-url "${TORCH_INDEX_URL}"
  run_in_env python -m pip install \
    "nvidia-cudnn-cu12==9.3.0.75" \
    "nvidia-cuda-runtime-cu12==12.5.82" \
    "nvidia-cufft-cu12==11.2.3.61"
else
  printf 'Warning: %s is not actively supported by the core team.\n' "${PLATFORM}"
  run_in_env python -m pip install --upgrade torch torchvision torchaudio
fi

run_in_env python -m pip install \
  --editable "${PROJECT_DIR}" \
  --use-pep517

run_in_env python -m pip check
run_in_env python -c 'import ai4animation, sys; print(f"AI4Animation import succeeded with Python {sys.version.split()[0]}: {ai4animation.__file__}")'

cat <<EOF

Installation complete.
Activate the environment with:
  conda activate ${ENV_NAME}
EOF
