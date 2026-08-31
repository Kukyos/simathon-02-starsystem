#!/bin/sh
# Mac / Linux launcher. Taichi only supports Python 3.10-3.12.
#
#   ./run.sh              the showcase - the real solar system
#   ./run.sh tier1        a star and three planets, Euler vs leapfrog
#   ./run.sh tier2        a system built from one number, under the real sky
#   ./run.sh --check      physics self-tests (works with a tier too)
cd "$(dirname "$0")" || exit 1

SIM=starsystem.py
case "$1" in
  tier1) SIM=star_and_planet.py; shift ;;
  tier2) SIM=real_sky.py;        shift ;;
  tier3) SIM=starsystem.py;      shift ;;
esac
echo "Running $SIM ..."

if command -v uv >/dev/null 2>&1; then
  echo "Using uv - it fetches Python 3.12, taichi and numpy automatically..."
  exec uv run --python 3.12 --with taichi --with numpy "$SIM" "$@"
fi

for v in 3.12 3.11 3.10; do
  if command -v "python$v" >/dev/null 2>&1; then
    echo "Using python$v ..."
    [ -d .venv ] || "python$v" -m venv .venv
    ./.venv/bin/python -m pip install --quiet -r requirements.txt
    exec ./.venv/bin/python "$SIM" "$@"
  fi
done

echo ""
echo "  No compatible Python found. Taichi needs 3.10 - 3.12 (3.13/3.14 will NOT work)."
echo ""
echo "  Easiest fix - install uv, then run this script again:"
echo ""
echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
echo ""
exit 1
