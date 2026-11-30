#!/bin/bash
# report/build.sh -- report.html -> report.pdf και slides.html -> slides.pdf με τον Chrome (headless).
set -euo pipefail
cd "$(dirname "$0")"
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
PROFILE=$(mktemp -d)
for f in report slides; do
  [ -f "$f.html" ] || continue
  "$CHROME" --headless --disable-gpu --no-pdf-header-footer --allow-file-access-from-files \
    --user-data-dir="$PROFILE" --virtual-time-budget=5000 --print-to-pdf="$PWD/$f.pdf" "file://$PWD/$f.html" 2>/dev/null
  echo "wrote report/$f.pdf"
done
rm -rf "$PROFILE"

# Ένα αρχείο για την υποβολή: πρώτα η αναφορά (4 σελίδες A4), μετά οι διαφάνειες (5 σελίδες 16:9).
python3 - <<'PY'
from pypdf import PdfWriter
w = PdfWriter()
for f in ["report.pdf", "slides.pdf"]:
    w.append(f)
w.write("submission.pdf")
PY
echo "wrote report/submission.pdf"
