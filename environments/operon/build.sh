#!/usr/bin/env bash
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
recipe=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
mkdir -p "$scratch"/{source,prefix,wheels,downloads}
python=$(command -v python)
export CC="${CC:-gcc}" CXX="${CXX:-g++}"
export CMAKE_PREFIX_PATH="$scratch/prefix"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$python" "$recipe/fetch_sources.py" "$scratch/downloads"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$scratch/prefix" -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF)
order=(AriaCsvParser Eigen3 eve fluky vstat FastFloat pratt-parser unordered_dense cpp-sort fmt Microsoft.GSL tl-expected lbfgs Taskflow mdspan cpptrace libassert xxHash operon)
for dep in "${order[@]}"; do
    source="$scratch/source/$dep"
    mkdir -p "$source"
    archive="$scratch/downloads/$dep.tar.gz"
    if [[ "$dep" == operon ]]; then archive="$scratch/downloads/operon.tar.gz"; fi
    tar -xf "$archive" --strip-components=1 -C "$source"
    custom=()
    case "$dep" in
        Eigen3) custom=(-DEIGEN_BUILD_DOC=OFF -DEIGEN_BUILD_TESTING=OFF) ;;
        vstat) custom=(-DCPM_USE_LOCAL_PACKAGES=ON) ;;
        FastFloat) custom=(-DFASTFLOAT_TEST=OFF) ;;
        fmt) custom=(-DFMT_TEST=OFF -DBUILD_SHARED_LIBS=OFF) ;;
        Microsoft.GSL) custom=(-DGSL_INSTALL=1 -DGSL_TEST=0) ;;
        Taskflow) custom=(-DTF_BUILD_EXAMPLES=OFF -DTF_BUILD_TESTS=OFF) ;;
        mdspan) custom=(-DCMAKE_CXX_STANDARD=20 -DMDSPAN_CXX_STANDARD=20 -DMDSPAN_ENABLE_TESTS=OFF -DMDSPAN_ENABLE_BENCHMARKS=OFF) ;;
        cpptrace) custom=(-DCPPTRACE_USE_EXTERNAL_ZSTD=0 -DCPPTRACE_GET_SYMBOLS_WITH_LIBDWARF=0 -DCPPTRACE_GET_SYMBOLS_WITH_LIBDL=ON -DBUILD_SHARED_LIBS=OFF) ;;
        libassert) custom=(-DLIBASSERT_USE_EXTERNAL_CPPTRACE=1 -DBUILD_SHARED_LIBS=OFF -DCMAKE_CXX_FLAGS=-fPIC) ;;
        xxHash) source="$source/build/cmake" ;;
        operon)
            custom=(-DUSE_SINGLE_PRECISION=OFF -DBUILD_CLI_PROGRAMS=OFF -DBUILD_SHARED_LIBS=OFF
                    "-DCMAKE_CXX_FLAGS=-fsized-deallocation -fno-math-errno -march=x86-64-v3")
            ;;
    esac
    printf '%s DEPENDENCY %s\n' "$(date -Is)" "$dep"
    build="$scratch/build-$dep"
    cmake -G Ninja -S "$source" -B "$build" "${common[@]}" "${custom[@]}" > "$scratch/$dep.log" 2>&1 &&
        cmake --build "$build" >> "$scratch/$dep.log" 2>&1 &&
        cmake --install "$build" >> "$scratch/$dep.log" 2>&1 ||
        { tail -n 110 "$scratch/$dep.log"; exit 1; }
done
grep '^USE_SINGLE_PRECISION:' "$scratch/build-operon/CMakeCache.txt"
mkdir -p "$scratch/source/pyoperon"
tar -xf "$scratch/downloads/pyoperon.tar.gz" --strip-components=1 -C "$scratch/source/pyoperon"
export CXXFLAGS="-fsized-deallocation -fno-math-errno -march=x86-64-v3"
printf '%s PYOPERON_WHEEL\n' "$(date -Is)"
"$python" -m pip --disable-pip-version-check wheel --no-deps --no-build-isolation --no-index     --wheel-dir "$scratch/wheels" "$scratch/source/pyoperon" > "$scratch/bindings.log" 2>&1 ||
    { tail -n 110 "$scratch/bindings.log"; exit 1; }
wheel=$(find "$scratch/wheels" -maxdepth 1 -name 'pyoperon-0.6.1-*.whl' -print -quit)
cp "$wheel" "$out/"
printf 'Wheel written to %s\n' "$out/$(basename "$wheel")"
