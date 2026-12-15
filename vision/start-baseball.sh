#!/usr/bin/env bash
# Start Baseball (Linux, Mac; on a Mac, Start Baseball.command runs this): the first time, it sets itself up (micromamba, a single-file installer, then
# Python and the AI libraries from environment.yml, all into runtime/ beside this file: about 10 minutes and
# 8 GB, nothing installed anywhere else); then it opens the games page in your browser.
set -e
cd "$(dirname "$0")"
export PYTHONUTF8=1 MAMBA_ROOT_PREFIX="$PWD/runtime/mamba"
[ "$(uname -s)" = Darwin ] && export KMP_DUPLICATE_LIB_OK=TRUE   # PyTorch and scikit-learn each bring an OpenMP
if [ ! -x runtime/env/bin/python ]; then
  echo "Setting up for the first time: downloading Python and the AI libraries (about 10 minutes and 8 GB, once)."
  mkdir -p runtime
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) plat=linux-64 ;; Linux-aarch64) plat=linux-aarch64 ;;
    Darwin-arm64) plat=osx-arm64 ;;
    Darwin-x86_64) echo "This Mac has an Intel processor: the AI libraries (PyTorch) are only made for Macs with Apple's own (M1 or later)."; exit 1 ;;
    *) echo "No setup for $(uname -s) $(uname -m)"; exit 1 ;;
  esac
  [ -x runtime/micromamba ] || curl -fL -o runtime/micromamba \
    "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$plat"
  chmod +x runtime/micromamba
  runtime/micromamba create -y -p runtime/env -f environment.yml
fi
echo "Starting. The games page opens in your browser; press Ctrl+C here to stop."
exec runtime/micromamba run -p runtime/env python app.py --open "$@"
