#!/usr/bin/env bash
# Start Baseball (Linux, Mac; on a Mac, Start Baseball.command runs this): the first time, it sets itself up (micromamba, a single-file installer, then
# Python and the AI libraries from environment.yml, all into runtime/ beside this file: about 10 minutes and
# 8 GB, nothing installed anywhere else); then the app opens in a window of its own and this one can close.
set -e
cd "$(dirname "$0")"
export PYTHONUTF8=1 MAMBA_ROOT_PREFIX="$PWD/runtime/mamba"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) plat=linux-64 ;; Linux-aarch64) plat=linux-aarch64 ;;
  Darwin-arm64) plat=osx-arm64 ;;
  Darwin-x86_64) echo "This Mac has an Intel processor: the AI libraries (PyTorch) are only made for Macs with Apple's own (M1 or later)."; exit 1 ;;
  *) echo "No setup for $(uname -s) $(uname -m)"; exit 1 ;;
esac
if [ ! -x runtime/env/bin/python ]; then
  echo "Setting up for the first time: downloading Python and the AI libraries (about 10 minutes and 8 GB, once)."
  mkdir -p runtime
  [ -x runtime/micromamba ] || curl -fL -o runtime/micromamba \
    "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$plat"
  chmod +x runtime/micromamba
  runtime/micromamba create -y -p runtime/env -f environment.yml
fi
# the app's window (an install from before it had one gets it here, once); without it the app opens in the browser
need="import webview"; [ "$(uname -s)" = Linux ] && need="import webview, gi"
if ! runtime/env/bin/python -c "$need" 2>/dev/null; then
  echo "Adding the app's window (once, a minute or two)."
  if [ "$(uname -s)" = Linux ]; then
    runtime/micromamba install -y -p runtime/env -c conda-forge pygobject webkit2gtk4.1 gst-plugins-good gst-libav || true
  fi
  runtime/micromamba run -p runtime/env python -m pip install -q pywebview || true
fi
echo "Starting."
exec runtime/micromamba run -p runtime/env python tools/launch.py "$@"
