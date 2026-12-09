#!/usr/bin/env bash
# Build a conda environment whose PETSc has HPDDM (block Krylov methods: KSPHPDDM bgmres/bgcrodr) from an existing
# DRAGonFLy environment, for the block tangent solves of derivative_mode='forward' (DG_windtunnel_model). conda-forge's
# PETSc is not configured with --download-hpddm (conda-forge policy), so without this the forward-mode tangent solves
# run one right-hand side at a time.
#
#   bash install_hpddm_env.sh                       # clone 'dragonfly' into 'dragonfly-hpddm'
#   SRC_ENV=dragonfly NEW_ENV=dragonfly-hpddm MAKE_NP=8 BUILD_DIR=$SCRATCH/petsc-hpddm bash install_hpddm_env.sh
#
# What it does (the source environment is never modified; the script checks its libpetsc before and after):
#   1. clone SRC_ENV (an environment installed from environment.yml) into NEW_ENV;
#   2. add conda-forge's C, C++ and Fortran compilers to NEW_ENV, at the GCC version of its libgcc (environment.yml
#      installs no compilers; PETSc's MPI wrappers mpicxx/mpifort call them);
#   3. download the source of the PETSc version installed in SRC_ENV and the HPDDM commit that version pins, and
#      apply conda-forge's patches to it (from the conda package cache, when it still holds them);
#   4. configure PETSc with exactly conda-forge's options (SRC_ENV's lib/petsc/conf/reconfigure-*.py, the prefix
#      changed to NEW_ENV) plus --download-hpddm and LIBS=-lstdc++ (conda-forge links libpetsc with the C compiler
#      and without the C++ runtime that HPDDM's C++ code needs), then build it;
#   5. install it into NEW_ENV over conda's PETSc: staged with DESTDIR and copied with --remove-destination, since
#      conda hard-links the files of an environment to its package cache and PETSc's installer would write through
#      those links (changing every other environment that uses the same package);
#   6. pin petsc in NEW_ENV (a conda update would bring back the build without HPDDM) and install this checkout of
#      DRAGonFLy in NEW_ENV in editable mode (pip install -e . --no-deps);
#   7. check: HPDDM and MUMPS available, a 2-rank block GMRES solve, dolfinx and dragonfly_sim import.
#
# petsc4py, SLEPc and dolfinx are not rebuilt: the shared library keeps conda-forge's soname and ABI, and they find
# NEW_ENV's copy by their RPATH. Use NEW_ENV's own mpirun (MPICH): `conda activate dragonfly-hpddm`, or
# $CONDA_PREFIX/bin/mpirun in batch scripts.
#
# Needs: conda on PATH (or CONDA_EXE), internet access (conda-forge, pypi.org, github.com; on a cluster run it on a
# login node), ~2.5 GB of disk in the conda environments directory and ~1.5 GB in BUILD_DIR (deleted at the end
# unless KEEP_BUILD=1). The build takes 10-30 minutes with MAKE_NP=4.
#
# Variables: SRC_ENV (dragonfly), NEW_ENV (dragonfly-hpddm), BUILD_DIR ($HOME/builds/petsc-hpddm-$NEW_ENV),
# MAKE_NP (4), FORCE=1 (remove an existing NEW_ENV first), KEEP_BUILD=1 (keep BUILD_DIR), PETSC_URL (override the
# PETSc source tarball URL), HPDDM_TARBALL (a local HPDDM tarball instead of the download).
set -euo pipefail

SRC_ENV=${SRC_ENV:-dragonfly}
NEW_ENV=${NEW_ENV:-dragonfly-hpddm}
BUILD_DIR=${BUILD_DIR:-$HOME/builds/petsc-hpddm-$NEW_ENV}
MAKE_NP=${MAKE_NP:-4}
FORCE=${FORCE:-0}
KEEP_BUILD=${KEEP_BUILD:-0}
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

say() { printf '\n=== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# --- conda and the two environments ------------------------------------------------------------------------------
CONDA=${CONDA_EXE:-$(command -v conda || true)}
[ -n "$CONDA" ] && [ -x "$CONDA" ] || die "conda not found: activate your conda installation or set CONDA_EXE"
BASE=$("$CONDA" info --base)
env_prefix() {   # the prefix of a named environment, or nothing
  "$CONDA" env list --json | "$BASE/bin/python" -I -c '
import json, os, sys
name = sys.argv[1]
for p in json.load(sys.stdin)["envs"]:
    if os.path.basename(p) == name and os.path.isdir(os.path.join(p, "conda-meta")):
        print(p)
        break' "$1"
}
SRC=$(env_prefix "$SRC_ENV")
[ -n "$SRC" ] || die "conda environment '$SRC_ENV' not found (create it first: conda env create -f environment.yml)"
NEW=$(env_prefix "$NEW_ENV")
if [ -n "$NEW" ]; then
  [ "$FORCE" = 1 ] || die "conda environment '$NEW_ENV' exists ($NEW): remove it or rerun with FORCE=1"
  say "removing the existing environment $NEW_ENV"
  "$CONDA" env remove -y -n "$NEW_ENV"
fi

# the PETSc package of the source environment
read -r PETSC_VERSION PETSC_BUILD PETSC_PKG_DIR < <("$SRC/bin/python" -I - "$SRC" <<'EOF'
import glob, json, os, sys
metas = glob.glob(os.path.join(sys.argv[1], "conda-meta", "petsc-[0-9]*.json"))
if len(metas) != 1:
    sys.exit("expected one conda petsc package in {}, found {}".format(sys.argv[1], len(metas)))
m = json.load(open(metas[0]))
print(m["version"], m["build"], m.get("extracted_package_dir") or "-")
EOF
)
[ -n "${PETSC_VERSION:-}" ] || die "could not read the PETSc package of $SRC_ENV"
RECONF=$(ls "$SRC"/lib/petsc/conf/reconfigure-*.py 2>/dev/null | head -1 || true)
[ -n "$RECONF" ] || die "no lib/petsc/conf/reconfigure-*.py in $SRC: is PETSc from conda-forge?"
PETSC_ARCH_NAME=$(basename "$RECONF" .py); PETSC_ARCH_NAME=${PETSC_ARCH_NAME#reconfigure-}
"$SRC/bin/python" -I -c "
from petsc4py import PETSc
import sys
sys.exit(0 if PETSc.Sys.hasExternalPackage('mumps') else 'the PETSc of $SRC_ENV has no MUMPS')"
SRC_LIBPETSC_SUM=$(sha256sum "$SRC"/lib/libpetsc.so.*.*.* | awk '{print $1}')
echo "source environment: $SRC (PETSc $PETSC_VERSION, build $PETSC_BUILD, PETSC_ARCH $PETSC_ARCH_NAME)"

# --- 1. clone ------------------------------------------------------------------------------------------------------
say "1/7 cloning $SRC_ENV into $NEW_ENV"
"$CONDA" create -y -n "$NEW_ENV" --clone "$SRC_ENV"
NEW=$(env_prefix "$NEW_ENV")
[ -n "$NEW" ] || die "the clone $NEW_ENV was not created"

# --- 2. compilers --------------------------------------------------------------------------------------------------
GCC_VERSION=$("$NEW/bin/python" -I - "$NEW" <<'EOF'
import glob, json, os, sys
m = json.load(open(glob.glob(os.path.join(sys.argv[1], "conda-meta", "libgcc-[0-9]*.json"))[0]))
print(".".join(m["version"].split(".")[:2]))
EOF
)
say "2/7 installing the conda-forge compilers (GCC $GCC_VERSION, the environment's libgcc)"
"$CONDA" install -y -n "$NEW_ENV" -c conda-forge --freeze-installed \
  "gcc_linux-64=$GCC_VERSION" "gxx_linux-64=$GCC_VERSION" "gfortran_linux-64=$GCC_VERSION"
for c in mpicc mpicxx mpifort; do [ -x "$NEW/bin/$c" ] || die "$c missing in $NEW"; done

# --- 3. sources ----------------------------------------------------------------------------------------------------
say "3/7 downloading PETSc $PETSC_VERSION and HPDDM into $BUILD_DIR"
mkdir -p "$BUILD_DIR/downloads" "$BUILD_DIR/src"
fetch() {   # url, file
  "$NEW/bin/python" -I -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$1" "$2"
}
PETSC_TGZ="$BUILD_DIR/downloads/petsc-$PETSC_VERSION.tar.gz"
if [ ! -s "$PETSC_TGZ" ]; then
  if [ -n "${PETSC_URL:-}" ]; then
    fetch "$PETSC_URL" "$PETSC_TGZ"
  else
    fetch "https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-$PETSC_VERSION.tar.gz" \
          "$PETSC_TGZ" 2>/dev/null \
      || fetch "https://pypi.org/packages/source/p/petsc/petsc-$PETSC_VERSION.tar.gz" "$PETSC_TGZ"
  fi
fi
PETSC_SRC="$BUILD_DIR/src/petsc-$PETSC_VERSION"
rm -rf "$PETSC_SRC"
tar -xzf "$PETSC_TGZ" -C "$BUILD_DIR/src"
[ -f "$PETSC_SRC/configure" ] || die "unexpected PETSc tarball layout (no $PETSC_SRC/configure)"
HPDDM_COMMIT=$(sed -n "s/.*self.gitcommit *= *'\([0-9a-f]*\)'.*/\1/p" "$PETSC_SRC/config/BuildSystem/config/packages/HPDDM.py")
[ -n "$HPDDM_COMMIT" ] || die "could not read the HPDDM commit pinned by PETSc $PETSC_VERSION"
if [ -z "${HPDDM_TARBALL:-}" ]; then
  HPDDM_TARBALL="$BUILD_DIR/downloads/hpddm-$HPDDM_COMMIT.tar.gz"
  [ -s "$HPDDM_TARBALL" ] || fetch "https://github.com/hpddm/hpddm/archive/$HPDDM_COMMIT.tar.gz" "$HPDDM_TARBALL"
fi
echo "HPDDM commit $HPDDM_COMMIT: $HPDDM_TARBALL"

# conda-forge's patches of the package (packaging details; the build works without them)
RECIPE="$PETSC_PKG_DIR/info/recipe"
if [ -d "$RECIPE" ] && ls "$RECIPE"/*.patch >/dev/null 2>&1; then
  for p in "$RECIPE"/*.patch; do
    echo "applying conda-forge patch $(basename "$p")"
    (cd "$PETSC_SRC" && patch -p1 --forward --silent < "$p") || echo "WARNING: patch $(basename "$p") did not apply"
  done
else
  echo "WARNING: conda-forge's PETSc patches not found ($RECIPE; the package cache was cleaned?): building without"
fi

# --- 4. configure and build ----------------------------------------------------------------------------------------
say "4/7 configuring and building PETSc $PETSC_VERSION with HPDDM (log: $BUILD_DIR/*.log)"
CONFIGURE="$BUILD_DIR/configure-hpddm.py"
"$NEW/bin/python" -I - "$RECONF" "$SRC" "$NEW" "$HPDDM_TARBALL" "$CONFIGURE" <<'EOF'
import ast, re, sys
reconf, src, new, hpddm, out = sys.argv[1:]
text = open(reconf).read()
opts = ast.literal_eval(re.search(r"configure_options = (\[.*?\])\n", text, re.S).group(1))
result, has_libs = [], False
for o in opts:
    if not o:
        continue
    o = re.sub(r" -fdebug-prefix-map=\S+", "", o)          # build-machine paths of conda-forge's build
    o = re.sub(re.escape(src) + r"(?=[/'\s]|$)", new, o)     # the prefix and every include/lib path
    if o.startswith("LIBS="):
        o, has_libs = o + " -lstdc++", True
    if o.startswith("--download-hpddm"):
        continue
    result.append(o)
if not has_libs:
    result.append("LIBS=-lstdc++")
result.append("--download-hpddm=" + hpddm)
left = [o for o in result if re.search(re.escape(src) + r"(?=[/'\s]|$)", o)]
if left:
    sys.exit("configure options still refer to the source environment: {}".format(left))
with open(out, "w") as f:
    f.write("#!/usr/bin/env python\nimport os, sys\nsys.path.insert(0, os.path.abspath('config'))\n"
            "import configure\nconfigure_options = [\n  " + ",\n  ".join(repr(o) for o in result) +
            "\n]\nif __name__ == '__main__':\n  configure.petsc_configure(configure_options)\n")
print("{} options; prefix {}".format(len(result), new))
EOF
# a clean environment: only NEW_ENV's compilers, MPI and Python (no modules, no other PETSC_DIR)
clean_env() {
  env -i HOME="$HOME" USER="${USER:-builder}" TMPDIR="${TMPDIR:-/tmp}" PATH="$NEW/bin:/usr/bin:/bin" \
    OMP_NUM_THREADS=1 FI_PROVIDER=tcp PETSC_DIR="$PETSC_SRC" PETSC_ARCH="$PETSC_ARCH_NAME" "$@"
}
(cd "$PETSC_SRC" && clean_env "$NEW/bin/python" "$CONFIGURE" > "$BUILD_DIR/configure.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/configure.log"; die "configure failed (see $BUILD_DIR/configure.log)"; }
grep -q "PETSC_HAVE_HPDDM" "$PETSC_SRC/$PETSC_ARCH_NAME/include/petscconf.h" \
  || die "configure finished without HPDDM (see $BUILD_DIR/configure.log)"
(cd "$PETSC_SRC" && clean_env make MAKE_NP="$MAKE_NP" all > "$BUILD_DIR/make.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/make.log"; die "make failed (see $BUILD_DIR/make.log)"; }

# --- 5. install over conda's PETSc ---------------------------------------------------------------------------------
say "5/7 installing into $NEW"
STAGE="$BUILD_DIR/stage"
rm -rf "$STAGE"
(cd "$PETSC_SRC" && clean_env make install DESTDIR="$STAGE" > "$BUILD_DIR/install.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/install.log"; die "make install failed (see $BUILD_DIR/install.log)"; }
SP="$STAGE$NEW"
[ -d "$SP/lib" ] || die "staged install not found at $SP"
# what conda-forge's package does not ship either
rm -rf "$SP/share/petsc/examples/src" "$SP/share/petsc/datafiles"
rm -f "$SP/lib/petsc/conf/configure-hash"
find "$SP/lib/petsc" -name '*.pyc' -delete
# --remove-destination unlinks each target first: hard links into the package cache are left untouched
cp -a --remove-destination "$SP/." "$NEW/"
[ "$(sha256sum "$SRC"/lib/libpetsc.so.*.*.* | awk '{print $1}')" = "$SRC_LIBPETSC_SUM" ] \
  || die "the libpetsc of $SRC_ENV changed: the package cache was written through (reinstall petsc in $SRC_ENV)"

# --- 6. pin PETSc, install this DRAGonFLy checkout -----------------------------------------------------------------
say "6/7 pinning petsc and installing DRAGonFLy from $REPO_DIR"
echo "petsc $PETSC_VERSION $PETSC_BUILD" >> "$NEW/conda-meta/pinned"
"$NEW/bin/python" -m pip install --no-deps -e "$REPO_DIR"

# --- 7. checks -----------------------------------------------------------------------------------------------------
say "7/7 checking the new environment"
CHECK="$BUILD_DIR/check_hpddm.py"
cat > "$CHECK" <<'EOF'
import sys
import numpy as np
from petsc4py import PETSc
import dolfinx  # noqa: F401  (loads libdolfinx against the new libpetsc)
import dragonfly_sim
from dragonfly_sim.utils.solver_utils import hpddm_available

comm = PETSc.COMM_WORLD
for name, ok in (("HPDDM", hpddm_available()), ("MUMPS", PETSc.Sys.hasExternalPackage("mumps"))):
    if not ok:
        sys.exit("{} is not available".format(name))
# a diagonally dominant 1D operator, 3 right-hand sides: block GMRES with ASM/ILU and with MUMPS LU
n, k = 200, 3
A = PETSc.Mat().createAIJ([n, n], nnz=3, comm=comm)
lo, hi = A.getOwnershipRange()
for i in range(lo, hi):
    A[i, i] = 4.0
    if i > 0:
        A[i, i - 1] = -1.0
    if i < n - 1:
        A[i, i + 1] = -1.0
A.assemble()
for pc in ("asm", "lu"):
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("hpddm")
    opts = PETSc.Options()
    opts["ksp_hpddm_type"] = "bgmres"
    opts["ksp_hpddm_variant"] = "right"     # as DRAGonFLy (right or flexible); left + ASM breaks down here
    ksp.setFromOptions()
    ksp.getPC().setType(pc)
    if pc == "lu":
        ksp.getPC().setFactorSolverType("mumps")
    ksp.setTolerances(rtol=1e-10, max_it=1000)
    ksp.setUp()
    B = PETSc.Mat().createDense([[hi - lo, n], [None, k]], comm=comm)
    B.setUp()
    B.getDenseArray()[:] = np.random.default_rng(comm.rank).random((hi - lo, k))
    B.assemble()
    X = B.duplicate()
    ksp.matSolve(B, X)
    R = A.matMult(X)
    R.axpy(-1.0, B)
    res = R.norm() / B.norm()
    if ksp.getConvergedReason() <= 0 or res > 1e-8:
        sys.exit("block GMRES ({}) failed: reason {}, relative residual {:.1e}".format(
            pc, ksp.getConvergedReason(), res))
    PETSc.Sys.Print("block GMRES with {}: {} block iterations, relative residual {:.1e}".format(
        pc, ksp.getIterationNumber(), res))
PETSc.Sys.Print("OK: PETSc {} with HPDDM and MUMPS; dragonfly_sim from {}".format(
    ".".join(map(str, PETSc.Sys.getVersion())), dragonfly_sim.__file__))
EOF
env OMP_NUM_THREADS=1 FI_PROVIDER=tcp "$NEW/bin/mpirun" -n 2 "$NEW/bin/python" "$CHECK" \
  || die "the check of the new environment failed"

if [ "$KEEP_BUILD" != 1 ]; then rm -rf "$BUILD_DIR"; fi
say "done: conda activate $NEW_ENV  (use its mpirun: \$CONDA_PREFIX/bin/mpirun)"
