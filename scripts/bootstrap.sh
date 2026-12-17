#!/bin/sh
# Fetch the data brickcad needs into data/: the LDraw parts library, the LDCad shadow library, and Rebrickable's
# public tables (which colours each part was made in and how many sets used it, part names and relationships; the
# themes, sets and inventories that say which sets each theme has - theme() and the skills/lego-* skills).
# LOCAL_LDRAW_ZIP / LOCAL_SHADOW / LOCAL_REBRICKABLE (a folder with rebrickable_*.csv.gz) seed from local copies
# instead of downloading; NO_REBRICKABLE=1 leaves the tables out (the tools then fall back on the part/colour
# pairs of official models shipped in src/brickcad/data, far fewer).
set -e
cd "$(dirname "$0")/.."
mkdir -p data
if [ ! -d data/ldraw/parts ]; then
  zip="${LOCAL_LDRAW_ZIP:-}"
  if [ -z "$zip" ]; then
    zip=data/complete.zip
    curl -fL -o "$zip" https://library.ldraw.org/library/updates/complete.zip
  fi
  unzip -q "$zip" -d data
fi
if [ ! -d data/shadow/parts ]; then
  if [ -n "${LOCAL_SHADOW:-}" ]; then
    cp -R "$LOCAL_SHADOW" data/shadow
  else
    git clone --depth 1 https://github.com/RolandMelkert/LDCadShadowLibrary data/shadow
  fi
fi
if [ -z "${NO_REBRICKABLE:-}" ]; then
  for t in colors elements inventory_parts part_relationships parts themes sets inventories; do
    f=data/rebrickable_$t.csv.gz
    [ -s "$f" ] && continue
    if [ -n "${LOCAL_REBRICKABLE:-}" ]; then
      cp "$LOCAL_REBRICKABLE/rebrickable_$t.csv.gz" "$f"
    else
      curl -fsSL -o "$f" "https://cdn.rebrickable.com/media/downloads/$t.csv.gz" || { rm -f "$f"; echo "could not fetch Rebrickable's $t table (the tools work without it)"; }
    fi
  done
fi
echo "LDraw: $(ls data/ldraw/parts | wc -l) part files; shadow: $(ls data/shadow/parts | wc -l) files; Rebrickable tables: $(ls data/rebrickable_*.csv.gz 2>/dev/null | wc -l) of 8"
