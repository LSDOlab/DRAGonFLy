"""
Where a run's memory goes: an opt-in log with one entry per phase of a run.

    from dragonfly_sim.utils.memory_log import memory_log
    memory_log.enable(comm, "memory.jsonl")         # off by default: mark() then does nothing
    memory_log.add_root("flow", flow_model)         # objects to itemize
    memory_log.mark("tangent operator assembled")   # collective

Every mark sums over the ranks (GiB; largest rank in brackets) and appends one JSON line on rank 0:

  rss          resident size. Counts a shared library once per rank
  pss          proportional set size: shared pages divided over the processes that map them, so the sum over the ranks
               is what the node really spends (and what a Slurm memory limit counts, page cache aside)
  peak         largest resident size since the previous mark: what the phase needed temporarily
  file         resident pages of mapped files (libraries, compiled forms) and shared memory; rss - file is private
  heap         allocated with malloc and in use (matrices, arrays, compiler data)
  heap_free    freed, but still in malloc's arenas. After malloc_trim part of it is no longer resident, so what is
               really kept is in rss - file - heap, together with what never was in the heap (Python objects, machine
               code of compiled functions, stacks)
  jax          live JAX arrays (part of heap)
  items        {name: GiB} of the PETSc matrices, preconditioner factors, numpy / scipy / JAX arrays found from the
               roots by following attributes, containers and closures; the heap that is not in the items belongs to C++
               objects (mesh, dolfinx forms and vectors, Krylov bases inside a solve), compiled code and Python itself

mark() resets the kernel's peak resident size (VmHWM), so code that reports peaks has to use peak_rss_gib() and
reset_peak_rss() of this module, which carry the peak across marks. Linux with glibc; what cannot be read is nan.
"""
import ctypes
import functools
import json
import re
import time
import types

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

_GIB = 2.0 ** 30


def _proc_kb(path, keys):
    out = dict.fromkeys(keys, float("nan"))
    try:
        with open(path) as f:
            for line in f:
                key = line.split(":", 1)[0]
                if key in out:
                    out[key] = int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return out


_carried_peak = 0.0         # largest VmHWM [GiB] that mark() reset since reset_peak_rss()


def _reset_hwm():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def rss_gib():
    """This process's resident size [GiB]."""
    return _proc_kb("/proc/self/status", ("VmRSS",))["VmRSS"]


def peak_rss_gib():
    """This process's largest resident size [GiB] since reset_peak_rss() (or since it started)."""
    return max(_proc_kb("/proc/self/status", ("VmHWM",))["VmHWM"], _carried_peak)


def reset_peak_rss():
    global _carried_peak
    _carried_peak = 0.0
    _reset_hwm()


def heap_gib():
    """(in use, freed but kept) by glibc's malloc in this process [GiB], from malloc_info; nan elsewhere."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.open_memstream.restype = ctypes.c_void_p
        buf, size = ctypes.c_char_p(), ctypes.c_size_t()
        stream = ctypes.c_void_p(libc.open_memstream(ctypes.byref(buf), ctypes.byref(size)))
        libc.malloc_info(0, stream)
        libc.fclose(stream)
        text = ctypes.string_at(buf, size.value).decode()
        libc.free(buf)
    except (OSError, AttributeError):
        return float("nan"), float("nan")
    text = text[text.rindex("</heap>"):]            # the totals over all arenas follow the last one
    total = {m[1]: int(m[2]) for m in re.finditer(r'<total type="(\w+)" count="\d+" size="(\d+)"/>', text)}
    current = int(re.search(r'<system type="current" size="(\d+)"/>', text)[1])
    free = total.get("fast", 0) + total.get("rest", 0)
    return (current - free + total.get("mmap", 0)) / _GIB, free / _GIB


def matrix_bytes(M):
    """Local bytes of an assembled PETSc matrix (allocated values, column indices, row pointers)."""
    rows, columns = M.getLocalSize()[0], M.getSize()[1]
    if "dense" in M.getType():
        return rows * columns * 8
    nz = M.getInfo(PETSc.Mat.InfoType.LOCAL)["nz_allocated"]
    bs2 = M.getBlockSize() ** 2 if "baij" in M.getType() else 1
    return int(nz * (8 + PETSc.IntType(0).nbytes / bs2) + 2 * PETSc.IntType(0).nbytes * rows)


_PACKAGES = ("dragonfly_sim", "idwarp_jax")


def _children(obj):
    """(name, object) pairs reachable from obj in one step, for objects worth looking into."""
    if isinstance(obj, dict):
        return [("[{}]".format(k) if isinstance(k, (str, int)) else "[..]", v) for k, v in list(obj.items())[:2000]]
    if isinstance(obj, (list, tuple, set)):
        return [("[{}]".format(i), v) for i, v in enumerate(list(obj)[:2000])]
    if isinstance(obj, functools.partial):
        return [(".args", obj.args), (".keywords", obj.keywords), (".func", obj.func)]
    if isinstance(obj, types.MethodType):
        return [("", obj.__self__)]
    if isinstance(obj, types.FunctionType):
        cells = []
        for name, cell in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
            try:
                cells.append(("<{}>".format(name), cell.cell_contents))
            except ValueError:
                pass                                # an empty cell
        return cells
    wrapped = getattr(obj, "__wrapped__", None)     # a jitted function
    if isinstance(wrapped, types.FunctionType):
        return [("", wrapped)]
    if (type(obj).__module__ or "").startswith(_PACKAGES) and not isinstance(obj, type):
        return [("." + k, v) for k, v in getattr(obj, "__dict__", {}).items()]
    return []


def _own_items(obj):
    """[(suffix, key that identifies the memory, bytes)] of obj itself, and its PETSc / scipy parts to look into."""
    if isinstance(obj, PETSc.Mat):
        if not obj:
            return [], []
        if obj.getType() == PETSc.Mat.Type.PYTHON:
            return [], [("", obj.getPythonContext())]
        if obj.getType() in ("nest", "shell", "transpose", "composite"):
            return [], []
        return [("", ("petsc", obj.handle), matrix_bytes(obj))], []
    if isinstance(obj, PETSc.KSP):
        if not obj:
            return [], []
        A, P = obj.getOperators()
        return [], [(".A", A), (".P", P), (".pc", obj.getPC())]
    if isinstance(obj, PETSc.PC):
        if not obj:
            return [], []
        kind = obj.getType()
        if kind == PETSc.PC.Type.KSP:
            return [], [(".inner", obj.getKSP())]
        if kind == PETSc.PC.Type.ASM:
            try:
                return [], [("", k) for k in obj.getASMSubKSP()]
            except PETSc.Error:                     # not set up yet
                return [], []
        if kind in (PETSc.PC.Type.ILU, PETSc.PC.Type.LU):
            try:
                return [], [(".factor", obj.getFactorMatrix())]
            except PETSc.Error:
                return [], []
        return [], []
    if isinstance(obj, PETSc.Vec):
        return ([("", ("petsc", obj.handle), 8 * obj.getLocalSize())], []) if obj else ([], [])
    if isinstance(obj, np.ndarray):
        while isinstance(obj.base, np.ndarray):
            obj = obj.base
        return [("", ("numpy", obj.ctypes.data), obj.nbytes)], []
    if type(obj).__module__.startswith("scipy.sparse"):
        parts = [getattr(obj, n, None) for n in ("data", "indices", "indptr", "row", "col")]
        return [], [("", p) for p in parts if isinstance(p, np.ndarray)]
    if hasattr(obj, "addressable_shards") and hasattr(obj, "nbytes"):          # a jax.Array
        return ([] if obj.is_deleted() else [("", ("jax", id(obj)), int(obj.nbytes))]), []
    return None


def itemize(roots, max_objects=200000):
    """{name: local bytes} of the matrices and arrays found from roots {name: object}, breadth first, so an object
    reachable in several ways is listed once, under its shortest name."""
    found, seen_memory, seen = {}, set(), set()
    queue = list(roots.items())
    i = 0
    while i < len(queue) and i < max_objects:
        name, obj = queue[i]
        i += 1
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, types.ModuleType)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        own = _own_items(obj)
        if own is None:
            queue += [(name + suffix, child) for suffix, child in _children(obj)]
            continue
        items, parts = own
        for suffix, key, size in items:
            if key not in seen_memory:
                seen_memory.add(key)
                found[name + suffix] = found.get(name + suffix, 0) + size
        queue += [(name + suffix, part) for suffix, part in parts]
    return found


class MemoryLog:
    """See the module docstring. `memory_log` is the one instance the package's marks go to."""

    fields = ("rss", "pss", "peak", "file", "heap", "heap_free", "jax")

    def __init__(self):
        self.comm, self.path, self.roots, self.smallest_item = None, None, {}, 0.0

    @property
    def enabled(self):
        return self.comm is not None

    def enable(self, comm, path=None, smallest_item=1e-3):
        """Start logging (every rank): entries printed on rank 0 and appended to the file `path`. smallest_item:
        items below this many GiB (summed over the ranks) are only counted, as 'small items'."""
        import jax                                  # here, so that no phase is charged for the import
        self._live_arrays = jax.live_arrays
        self.comm, self.path, self.smallest_item = comm, path, smallest_item
        self._t0 = time.time()

    def disable(self):
        self.comm, self.roots = None, {}

    def add_root(self, name, obj):
        """Itemize what obj holds in the entries from now on (kept referenced while logging)."""
        if self.enabled:
            self.roots[name] = obj

    def mark(self, label, **roots):
        """Log the memory now. roots: more objects to itemize in this entry only. Collective."""
        global _carried_peak
        if not self.enabled:
            return
        rollup = _proc_kb("/proc/self/smaps_rollup", ("Rss", "Pss", "Anonymous"))
        hwm = _proc_kb("/proc/self/status", ("VmHWM",))["VmHWM"]
        heap, heap_free = heap_gib()
        live = sum(int(a.nbytes) for a in self._live_arrays()) / _GIB
        values = np.array([rollup["Rss"], rollup["Pss"], hwm, rollup["Rss"] - rollup["Anonymous"], heap, heap_free,
                           live])
        items = itemize({**roots, **self.roots})
        _carried_peak = max(_carried_peak, hwm)
        _reset_hwm()
        total, largest = np.empty_like(values), np.empty_like(values)
        self.comm.Reduce(values, total, op=MPI.SUM, root=0)
        self.comm.Reduce(values, largest, op=MPI.MAX, root=0)
        parts = self.comm.gather(items, root=0)
        if self.comm.rank != 0:
            return
        summed = {}
        for part in parts:
            for name, size in part.items():
                summed[name] = summed.get(name, 0.0) + size / _GIB
        listed = {k: v for k, v in sorted(summed.items(), key=lambda kv: -kv[1]) if v >= self.smallest_item}
        small = sum(summed.values()) - sum(listed.values())
        if small > 0.0:
            listed["small items"] = small
        entry = dict(label=label, time=time.time() - self._t0, ranks=self.comm.size,
                     total=dict(zip(self.fields, total.tolist())), largest=dict(zip(self.fields, largest.tolist())),
                     items=listed)
        t = entry["total"]
        print("[memory] {}: rss {:.2f} ({:.2f}), pss {:.2f}, peak since last {:.2f}; file {:.2f}, heap {:.2f} + {:.2f} "
              "freed, items {:.2f} GiB".format(label, t["rss"], entry["largest"]["rss"], t["pss"], t["peak"],
                                               t["file"], t["heap"], t["heap_free"], sum(listed.values())), flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry) + "\n")


memory_log = MemoryLog()
