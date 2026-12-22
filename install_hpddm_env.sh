#!/usr/bin/env bash
# Build a conda environment whose PETSc has HPDDM from an existing DRAGonFLy environment: the block Krylov methods
# (KSPHPDDM bgmres/bgcrodr) for the block tangent solves of derivative_mode='forward' (DG_windtunnel_model), and the
# multilevel Schwarz preconditioner PCHPDDM (GenEO / algebraic coarse spaces, which need SLEPc). conda-forge's PETSc is
# not configured with --download-hpddm (conda-forge policy), so without this the forward-mode tangent solves run one
# right-hand side at a time and PCHPDDM is missing.
#
#   bash install_hpddm_env.sh                       # clone 'dragonfly' into 'dragonfly-hpddm'
#   SRC_ENV=dragonfly NEW_ENV=dragonfly-hpddm MAKE_NP=8 BUILD_DIR=$SCRATCH/petsc-hpddm bash install_hpddm_env.sh
#
# What it does (the source environment is never modified: every file of its petsc, petsc4py, slepc and slepc4py
# packages is checksummed before the build and verified after each install step and at the end):
#   1. clone SRC_ENV (an environment installed from environment.yml) into NEW_ENV, and give NEW_ENV its own copies of
#      the files of its petsc and slepc packages: conda hard-links the files of an environment to its package cache,
#      shared with SRC_ENV, and an installer that writes into such a file would change SRC_ENV too;
#   2. add conda-forge's C, C++ and Fortran compilers to NEW_ENV, at the GCC version of its libgcc (environment.yml
#      installs no compilers; PETSc's MPI wrappers mpicxx/mpifort call them);
#   3. download the source of the PETSc version installed in SRC_ENV, the HPDDM commit that version pins and the
#      SLEPc version of SRC_ENV's slepc package, and apply conda-forge's PETSc patches (from the conda package cache,
#      when it still holds them);
#   4. configure PETSc with exactly conda-forge's options (SRC_ENV's lib/petsc/conf/reconfigure-*.py, the prefix
#      changed to NEW_ENV) plus --download-hpddm and LIBS=-lstdc++ (conda-forge links libpetsc with the C compiler
#      and without the C++ runtime that HPDDM's C++ code needs), then build it;
#   5. install it into NEW_ENV over conda's PETSc: staged with DESTDIR and copied with --remove-destination, since
#      conda hard-links the files of an environment to its package cache and PETSc's installer would write through
#      those links (changing every other environment that uses the same package);
#   6. build SLEPc against the new PETSc with conda-forge's SLEPc options plus --download-hpddm (the same HPDDM
#      tarball): SLEPc's configure compiles libhpddm_petsc, the library PCHPDDM loads at run time (PETSc's own
#      --download-slepc is not used: with a staged install it would build SLEPc into the prefix before PETSc is there)
#      and install it into NEW_ENV over conda's SLEPc (same version, so slepc4py keeps working); then relink
#      libhpddm_petsc against libslepc (SLEPc's configure links it before libslepc exists, expecting an application
#      that has loaded libslepc globally; a Python process has not, and PCHPDDM's dlopen fails on EPS symbols);
#   7. rebuild petsc4py from the PETSc source against the new PETSc (pip, with Cython from PyPI): conda-forge's
#      petsc4py was compiled without HPDDM and carries stubs of the PCHPDDM functions ("requires HPDDM") that take
#      precedence over the real ones;
#   8. pin petsc, petsc4py and slepc in NEW_ENV (a conda update would bring back the builds without HPDDM) and install
#      this checkout of DRAGonFLy in NEW_ENV in editable mode (pip install -e . --no-deps);
#   9. check: HPDDM, PCHPDDM and MUMPS available, slepc4py, a 2-rank block GMRES solve with ASM, MUMPS LU and a
#      two-level PCHPDDM, dolfinx and dragonfly_sim import.
#
# slepc4py and dolfinx are not rebuilt: the shared libraries keep conda-forge's sonames and ABI, and they find
# NEW_ENV's copies by their RPATH. Use NEW_ENV's own mpirun (MPICH): `conda activate dragonfly-hpddm`, or
# $CONDA_PREFIX/bin/mpirun in batch scripts.
#
# Needs: conda on PATH (or CONDA_EXE), internet access (conda-forge, pypi.org, github.com, slepc.upv.es or
# gitlab.com; on a cluster run it on a login node), ~2.5 GB of disk in the conda environments directory and ~2 GB in
# BUILD_DIR (deleted at the end unless KEEP_BUILD=1). The build takes 15-40 minutes with MAKE_NP=4.
#
# Variables: SRC_ENV (dragonfly), NEW_ENV (dragonfly-hpddm), BUILD_DIR ($HOME/builds/petsc-hpddm-$NEW_ENV),
# MAKE_NP (4), FORCE=1 (remove an existing NEW_ENV first), KEEP_BUILD=1 (keep BUILD_DIR), PETSC_URL (override the
# PETSc source tarball URL), HPDDM_TARBALL (a local HPDDM tarball instead of the download), SLEPC_URL (override the
# SLEPc source tarball URL).
set -euo pipefail

SRC_ENV=${SRC_ENV:-dragonfly}
NEW_ENV=${NEW_ENV:-dragonfly-hpddm}
BUILD_DIR=${BUILD_DIR:-$HOME/builds/petsc-hpddm-$NEW_ENV}
MAKE_NP=${MAKE_NP:-4}
FORCE=${FORCE:-0}
KEEP_BUILD=${KEEP_BUILD:-0}
# UCX transports for the installer's own MPI runs (PETSc/SLEPc tests, the final check; all on one node). UCX's default
# selection on InfiniBand + CUDA-library nodes gave silently wrong reductions (block GMRES breakdown at iteration 0
# on 2 ranks); shared memory is all a single node needs.
CHECK_UCX_TLS=${UCX_TLS:-self,sm}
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
PETSC4PY_BUILD=$(ls "$SRC"/conda-meta/petsc4py-[0-9]*.json 2>/dev/null | sed -n '1s/.*petsc4py-[0-9.]*-\(.*\)\.json$/\1/p')
# the SLEPc package of the source environment (if any) and its configure options
read -r SLEPC_VERSION SLEPC_BUILD < <("$SRC/bin/python" -I - "$SRC" <<'EOF'
import glob, json, os, sys
metas = glob.glob(os.path.join(sys.argv[1], "conda-meta", "slepc-[0-9]*.json"))
if metas:
    m = json.load(open(metas[0]))
    print(m["version"], m["build"])
else:
    print("- -")
EOF
)
SLEPC_OPTS=""
if [ -f "$SRC/lib/slepc/conf/slepcvariables" ]; then
  SLEPC_OPTS=$(sed -n 's/^SLEPC_CONFIGURE_OPTIONS *= *//p' "$SRC/lib/slepc/conf/slepcvariables" | sed "s#$SRC#@NEW@#g")
fi
echo "source environment: $SRC (PETSc $PETSC_VERSION, build $PETSC_BUILD, PETSC_ARCH $PETSC_ARCH_NAME; SLEPc" \
     "$SLEPC_VERSION)"

# files of conda packages in an environment: prefix, package names -> relative paths of their regular files
package_files() {
  "$SRC/bin/python" -I - "$@" <<'EOF'
import glob, json, os, sys
prefix = sys.argv[1]
for name in sys.argv[2:]:
    for meta in glob.glob(os.path.join(prefix, "conda-meta", name + "-[0-9]*.json")):
        for rel in json.load(open(meta)).get("files", []):
            p = os.path.join(prefix, rel)
            if os.path.isfile(p) and not os.path.islink(p):
                print(rel)
EOF
}
# the source environment's files that this build could conceivably write through to: checksummed now, verified later
mkdir -p "$BUILD_DIR"
SRC_SUMS="$BUILD_DIR/source-env-files.sha256"
(cd "$SRC" && package_files "$SRC" petsc petsc4py slepc slepc4py | tr '\n' '\0' | xargs -0 sha256sum) > "$SRC_SUMS"
check_source_env() {
  (cd "$SRC" && sha256sum --quiet --strict -c "$SRC_SUMS") \
    || die "files of $SRC_ENV changed ($1): the package cache was written through (reinstall petsc/slepc in $SRC_ENV)"
  echo "$SRC_ENV unchanged ($(wc -l < "$SRC_SUMS") package files verified, $1)"
}

# --- 1. clone ------------------------------------------------------------------------------------------------------
say "1/9 cloning $SRC_ENV into $NEW_ENV"
"$CONDA" create -y -n "$NEW_ENV" --clone "$SRC_ENV"
NEW=$(env_prefix "$NEW_ENV")
[ -n "$NEW" ] || die "the clone $NEW_ENV was not created"
# own copies of the petsc and slepc package files (hard links into the shared package cache otherwise)
package_files "$NEW" petsc slepc | "$NEW/bin/python" -I -c '
import os, shutil, sys
prefix, n = sys.argv[1], 0
for rel in sys.stdin.read().splitlines():
    p = os.path.join(prefix, rel)
    if os.stat(p).st_nlink > 1:
        tmp = p + ".hpddm-unlink"
        shutil.copy2(p, tmp)
        os.replace(tmp, p)
        n += 1
print("{} hard-linked petsc/slepc files of the clone replaced by copies".format(n))' "$NEW"
check_source_env "after cloning"

# --- 2. compilers --------------------------------------------------------------------------------------------------
GCC_VERSION=$("$NEW/bin/python" -I - "$NEW" <<'EOF'
import glob, json, os, sys
m = json.load(open(glob.glob(os.path.join(sys.argv[1], "conda-meta", "libgcc-[0-9]*.json"))[0]))
print(".".join(m["version"].split(".")[:2]))
EOF
)
say "2/9 installing the conda-forge compilers (GCC $GCC_VERSION, the environment's libgcc)"
"$CONDA" install -y -n "$NEW_ENV" -c conda-forge --freeze-installed \
  "gcc_linux-64=$GCC_VERSION" "gxx_linux-64=$GCC_VERSION" "gfortran_linux-64=$GCC_VERSION"
for c in mpicc mpicxx mpifort; do [ -x "$NEW/bin/$c" ] || die "$c missing in $NEW"; done

# --- 3. sources ----------------------------------------------------------------------------------------------------
say "3/9 downloading PETSc $PETSC_VERSION, HPDDM and SLEPc into $BUILD_DIR"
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
if [ "$SLEPC_VERSION" = "-" ]; then     # no conda slepc in SRC_ENV: the version this PETSc release pins
  SLEPC_VERSION=$(sed -n "s/.*self.version *= *'\([0-9.]*\)'.*/\1/p" "$PETSC_SRC/config/BuildSystem/config/packages/SLEPc.py")
  [ -n "$SLEPC_VERSION" ] || die "could not read the SLEPc version pinned by PETSc $PETSC_VERSION"
  SLEPC_OPTS="--prefix=@NEW@"
fi
SLEPC_OPTS=${SLEPC_OPTS//@NEW@/$NEW}
SLEPC_TGZ="$BUILD_DIR/downloads/slepc-$SLEPC_VERSION.tar.gz"
if [ ! -s "$SLEPC_TGZ" ]; then
  if [ -n "${SLEPC_URL:-}" ]; then
    fetch "$SLEPC_URL" "$SLEPC_TGZ"
  else
    fetch "https://slepc.upv.es/download/distrib/slepc-$SLEPC_VERSION.tar.gz" "$SLEPC_TGZ" 2>/dev/null \
      || fetch "https://gitlab.com/slepc/slepc/-/archive/v$SLEPC_VERSION/slepc-v$SLEPC_VERSION.tar.gz" "$SLEPC_TGZ"
  fi
fi
rm -rf "$BUILD_DIR"/src/slepc-*
tar -xzf "$SLEPC_TGZ" -C "$BUILD_DIR/src"
SLEPC_DIRS=("$BUILD_DIR"/src/slepc-*)      # slepc-<version> or, from gitlab, slepc-v<version>
SLEPC_SRC=${SLEPC_DIRS[0]}
[ -f "$SLEPC_SRC/configure" ] || die "unexpected SLEPc tarball layout (no $SLEPC_SRC/configure)"
echo "SLEPc $SLEPC_VERSION: $SLEPC_TGZ (configure options: $SLEPC_OPTS)"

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

# PCHPDDM fix (PETSc 3.25.6): PCHPDDMMatApply_Private rebuilt its work block V[0] only when the column count of V[1]
# changed, but KSPHPDDM can hand it a V[1] (the MatProduct container) that already has the new count, so V[0] kept
# the column count of an earlier call -> "Matrix column sizes must match" in PCHPDDMDeflate_Private during block
# GMRES. Rebuild V[0] whenever its column count differs.
"$SRC/bin/python" -I - "$PETSC_SRC/src/ksp/pc/impls/hpddm/pchpddm.cxx" <<'PYEOF' || die "the PCHPDDM fix failed"
import sys
p = sys.argv[1]
s = open(p).read()
old = """  if (ctx->V[1]) PetscCall(MatGetSize(ctx->V[1], nullptr, &prev));
  if (N != prev || !ctx->V[0]) {"""
new = """  if (ctx->V[1]) PetscCall(MatGetSize(ctx->V[1], nullptr, &prev));
  if (ctx->V[0] && N == prev) { /* local patch: V[0] may still have the column count of an earlier call when V[1] came from the MatProduct container */
    PetscInt n0;

    PetscCall(MatGetSize(ctx->V[0], nullptr, &n0));
    if (n0 != N) prev = -1;
  }
  if (N != prev || !ctx->V[0]) {"""
if "local patch: V[0]" in s:
    print("PCHPDDM fix already applied")
elif s.count(old) == 1:
    open(p, "w").write(s.replace(old, new))
    print("applied the PCHPDDM block-apply fix")
else:
    print("WARNING: PCHPDDM fix not applied (source differs: fixed upstream?)")
PYEOF

# --- 4. configure and build ----------------------------------------------------------------------------------------
say "4/9 configuring and building PETSc $PETSC_VERSION with HPDDM (log: $BUILD_DIR/*.log)"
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
    OMP_NUM_THREADS=1 FI_PROVIDER=tcp UCX_TLS="$CHECK_UCX_TLS" PETSC_DIR="$PETSC_SRC" PETSC_ARCH="$PETSC_ARCH_NAME" "$@"
}
(cd "$PETSC_SRC" && clean_env "$NEW/bin/python" "$CONFIGURE" > "$BUILD_DIR/configure.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/configure.log"; die "configure failed (see $BUILD_DIR/configure.log)"; }
grep -q "PETSC_HAVE_HPDDM" "$PETSC_SRC/$PETSC_ARCH_NAME/include/petscconf.h" \
  || die "configure finished without HPDDM (see $BUILD_DIR/configure.log)"
(cd "$PETSC_SRC" && clean_env make MAKE_NP="$MAKE_NP" all > "$BUILD_DIR/make.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/make.log"; die "make failed (see $BUILD_DIR/make.log)"; }

# --- 5. install over conda's PETSc ---------------------------------------------------------------------------------
say "5/9 installing into $NEW"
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
check_source_env "after installing PETSc"

# --- 6. SLEPc with PCHPDDM's library -------------------------------------------------------------------------------
say "6/9 building SLEPc $SLEPC_VERSION against the new PETSc, with HPDDM's PETSc interface (PCHPDDM)"
# against the installed PETSc in NEW_ENV (prefix install: PETSC_ARCH empty); SLEPc's configure compiles
# libhpddm_petsc straight into NEW_ENV/lib, its make install writes SLEPc over conda's copy (unlinked in step 1)
slepc_env() {
  env -i HOME="$HOME" USER="${USER:-builder}" TMPDIR="${TMPDIR:-/tmp}" PATH="$NEW/bin:/usr/bin:/bin" \
    OMP_NUM_THREADS=1 FI_PROVIDER=tcp UCX_TLS="$CHECK_UCX_TLS" PETSC_DIR="$NEW" PETSC_ARCH= SLEPC_DIR="$SLEPC_SRC" "$@"
}
# shellcheck disable=SC2086  # SLEPC_OPTS is a list of options
(cd "$SLEPC_SRC" && slepc_env "$NEW/bin/python" ./configure $SLEPC_OPTS --download-hpddm="$HPDDM_TARBALL" \
   > "$BUILD_DIR/slepc-configure.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/slepc-configure.log"; die "SLEPc configure failed (see $BUILD_DIR/slepc-configure.log)"; }
(cd "$SLEPC_SRC" && slepc_env make MAKE_NP="$MAKE_NP" > "$BUILD_DIR/slepc-make.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/slepc-make.log"; die "SLEPc make failed (see $BUILD_DIR/slepc-make.log)"; }
(cd "$SLEPC_SRC" && slepc_env make install > "$BUILD_DIR/slepc-install.log" 2>&1) \
  || { tail -30 "$BUILD_DIR/slepc-install.log"; die "SLEPc make install failed (see $BUILD_DIR/slepc-install.log)"; }
ls "$NEW"/lib/libhpddm_petsc.so* >/dev/null 2>&1 \
  || die "libhpddm_petsc was not built (see $BUILD_DIR/slepc-configure.log): PCHPDDM would not load"
grep -q "SLEPC_HAVE_HPDDM" "$NEW/include/slepcconf.h" || die "SLEPc was configured without HPDDM"
# relink libhpddm_petsc with -lslepc: the link command of SLEPc's configure, from its log
SLEPC_CONFLOG=$(ls "$SLEPC_SRC"/installed-*/lib/slepc/conf/configure.log 2>/dev/null | sed -n 1p)
[ -n "$SLEPC_CONFLOG" ] || die "SLEPc's configure.log not found under $SLEPC_SRC"
RELINK=$("$NEW/bin/python" -I - "$SLEPC_CONFLOG" <<'EOF'
import sys
cmd = None
for line in open(sys.argv[1]):
    if "interface/hpddm_petsc.o -o " in line and " -shared " in line:
        cmd = line.strip().split(" && ln -sf ")[0]
if cmd is None:
    sys.exit("the link command of libhpddm_petsc is not in " + sys.argv[1])
print(cmd + " -lslepc")
EOF
)
slepc_env bash -c "$RELINK" > "$BUILD_DIR/hpddm-relink.log" 2>&1 \
  || { cat "$BUILD_DIR/hpddm-relink.log"; die "relinking libhpddm_petsc against libslepc failed"; }
check_source_env "after installing SLEPc"

# --- 7. petsc4py against the new PETSc ----------------------------------------------------------------------------
say "7/9 rebuilding petsc4py $PETSC_VERSION against the new PETSc (PCHPDDM without conda-forge's stubs)"
# pip removes conda's petsc4py files (unlinking: the package cache is not written) and installs the new build
slepc_env MAKEFLAGS="-j$MAKE_NP" "$NEW/bin/python" -m pip install --no-deps --force-reinstall --no-cache-dir \
  "$PETSC_SRC/src/binding/petsc4py" > "$BUILD_DIR/petsc4py-build.log" 2>&1 \
  || { tail -30 "$BUILD_DIR/petsc4py-build.log"; die "petsc4py build failed (see $BUILD_DIR/petsc4py-build.log)"; }
check_source_env "after rebuilding petsc4py"

# --- 8. pin PETSc, install this DRAGonFLy checkout -----------------------------------------------------------------
say "8/9 pinning petsc, petsc4py and slepc and installing DRAGonFLy from $REPO_DIR"
echo "petsc $PETSC_VERSION $PETSC_BUILD" >> "$NEW/conda-meta/pinned"
[ -z "$PETSC4PY_BUILD" ] || echo "petsc4py $PETSC_VERSION $PETSC4PY_BUILD" >> "$NEW/conda-meta/pinned"
[ "$SLEPC_BUILD" = "-" ] || echo "slepc $SLEPC_VERSION $SLEPC_BUILD" >> "$NEW/conda-meta/pinned"
"$NEW/bin/python" -m pip install --no-deps -e "$REPO_DIR"

# --- 9. checks -----------------------------------------------------------------------------------------------------
say "9/9 checking the new environment"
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
from slepc4py import SLEPc  # noqa: E402  (slepc4py on the new libslepc)
try:
    PETSc.PC().create(PETSc.COMM_SELF).setType("hpddm")     # loads libhpddm_petsc
except PETSc.Error as e:
    sys.exit("PCHPDDM is not available ({}): libhpddm_petsc missing or not loadable".format(e))
# a 2D convection-diffusion operator (5-point, nonsymmetric), 3 right-hand sides. Not a 1D tridiagonal matrix: with
# exact subdomain solves (ILU(0) of a tridiagonal matrix is exact) the preconditioned operator is identity + rank 2 per
# interface, so block GMRES on 3 columns breaks down in its first Arnoldi step ("reason -5, block its 0"), depending on
# rounding: a property of that test problem, not of the build
m, k = 30, 3
n = m * m
A = PETSc.Mat().createAIJ([n, n], nnz=5, comm=comm)
lo, hi = A.getOwnershipRange()
for r in range(lo, hi):
    i, j = divmod(r, m)
    A[r, r] = 4.0
    if i > 0:
        A[r, r - m] = -1.2
    if i < m - 1:
        A[r, r + m] = -0.8
    if j > 0:
        A[r, r - 1] = -1.1
    if j < m - 1:
        A[r, r + 1] = -0.9
A.assemble()
# PCHPDDM, two levels: subdomain LU, a fully algebraic coarse space from local harmonic extensions (no Neumann
# matrices needed), MUMPS on the coarse level
HPDDM_OPTIONS = {"pc_hpddm_harmonic_overlap": 2, "pc_hpddm_levels_1_eps_nev": 4, "pc_hpddm_levels_1_sub_pc_type": "lu",
                 "pc_hpddm_levels_1_sub_pc_factor_mat_solver_type": "mumps", "pc_hpddm_coarse_pc_type": "lu",
                 "pc_hpddm_coarse_pc_factor_mat_solver_type": "mumps"}
for pc in ("asm", "lu", "hpddm"):
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("hpddm")
    ksp.setOptionsPrefix("c{}_".format(pc))
    opts = PETSc.Options()
    opts["c{}_ksp_hpddm_type".format(pc)] = "bgmres"
    opts["c{}_ksp_hpddm_variant".format(pc)] = "flexible"   # as DRAGonFLy's block tangent solves
    opts["c{}_pc_type".format(pc)] = pc
    if pc == "lu":
        opts["c{}_pc_factor_mat_solver_type".format(pc)] = "mumps"
    if pc == "hpddm":
        for key, value in HPDDM_OPTIONS.items():
            opts["c{}_{}".format(pc, key)] = value
    ksp.setFromOptions()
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
    if pc == "hpddm":
        levels = ksp.getPC().getHPDDMComplexities()
        PETSc.Sys.Print("PCHPDDM complexities (grid, operator): {}".format(levels))
PETSc.Sys.Print("OK: PETSc {} with HPDDM (KSPHPDDM, PCHPDDM) and MUMPS, SLEPc {}; dragonfly_sim from {}".format(
    ".".join(map(str, PETSc.Sys.getVersion())), ".".join(map(str, SLEPc.Sys.getVersion())), dragonfly_sim.__file__))
EOF
env OMP_NUM_THREADS=1 FI_PROVIDER=tcp UCX_TLS="$CHECK_UCX_TLS" "$NEW/bin/mpirun" -n 2 "$NEW/bin/python" "$CHECK" \
  || die "the check of the new environment failed"
check_source_env "at the end"

if [ "$KEEP_BUILD" != 1 ]; then rm -rf "$BUILD_DIR"; fi
say "done: conda activate $NEW_ENV  (use its mpirun: \$CONDA_PREFIX/bin/mpirun)"
