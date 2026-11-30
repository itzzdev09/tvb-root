#!/usr/bin/env bash
set -e

cd ..

python -m pip install --upgrade build numpy

rm -Rf dist
mkdir dist

declare -a folders2pack=("tvb_framework" "tvb_library" "tvb_contrib" "tvb_storage")

if [[ "${1:-}" != "" ]]; then
    echo "Received param: " "$1"
    folders2pack=("$1")
fi

for pipPackage in "${folders2pack[@]}"; do
    echo "============================="
    echo " Packing: " $pipPackage
    echo "============================="

    cd "$pipPackage"
    if [[ "$pipPackage" == "tvb_library" ]]; then
        # Pre-generate all 4 dfungen files (numpy-only), build and verify the
        # sdist, then build the wheel directly from the verified sdist so sdist
        # and wheel share identical pre-generated sources.
        rm -rf generated
        PYTHONPATH="$PWD" python tvb/simulator/backend/cpp_hybrid/dfungen.py \
            --strict \
            --only-supported \
            --entry-name cph_builtin_dfun \
            --out-dir generated

        python -m build --sdist

        python - <<'PY'
import glob
import json
import tarfile

sdists = glob.glob("dist/tvb_library-*.tar.gz")
assert len(sdists) == 1, sdists
expected = {
    "generated/models_gen.cpp",
    "generated/models_kernels_gen.hpp",
    "generated/models_meta_gen.cpp",
    "generated/models_gen.json",
}
found = {}
meta_bytes = None
with tarfile.open(sdists[0], "r:gz") as tf:
    for m in tf.getmembers():
        for rel in expected:
            if m.name.endswith("/" + rel):
                found[rel] = m.size
                if rel.endswith(".json"):
                    meta_bytes = tf.extractfile(m).read()
missing = sorted(expected - set(found))
assert not missing, f"tvb_library sdist missing generated files: {missing}"
for rel, sz in sorted(found.items()):
    assert sz > 0, f"tvb_library sdist generated file is empty: {rel}"
meta = json.loads(meta_bytes.decode("utf-8"))
assert len(meta) == 27 and "MontbrioPazoRoxin" in meta, len(meta)
print("Verified tvb_library sdist bundles all 4 generated files:", sorted(found))
PY

        _sdist_tmp="$(mktemp -d)"
        trap 'rm -rf "$_sdist_tmp"' EXIT
        tar -xzf dist/tvb_library-*.tar.gz -C "$_sdist_tmp"
        _sdist_root="$(find "$_sdist_tmp" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
        python -m build --wheel --outdir "$PWD/dist" "$_sdist_root"
        rm -rf "$_sdist_tmp" generated
        trap - EXIT
    else
        python -m build --sdist --wheel
    fi

    mv dist/* ../dist/
    rm -rf dist build
    cd ..
done

echo "============================="
echo " Packing: tvb-rest-client"
echo "============================="
cd tvb_framework
mv pyproject.toml pyproject_bck.toml
mv pyproject_rest_client.toml pyproject.toml
python -m build --sdist --wheel
mv pyproject.toml pyproject_rest_client.toml
mv pyproject_bck.toml pyproject.toml
mv dist/* ../dist/
rm -R dist
rm -R build
cd ..

echo "============================="
echo " Packing: tvb-bids-monitor"
echo "============================="
cd tvb_framework
mv pyproject.toml pyproject_bck.toml
mv pyproject_bids_monitor.toml pyproject.toml
python -m build --sdist --wheel
mv pyproject.toml pyproject_bids_monitor.toml
mv pyproject_bck.toml pyproject.toml
mv dist/* ../dist/
rm -R dist
rm -R build
cd ..

## After manual check, do the actual deploy on Pypi
# twine upload dist/*
