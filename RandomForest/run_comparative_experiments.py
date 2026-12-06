#!/usr/bin/env python3
"""Run the OpenMP and Open MPI Random Forest experiments on Ubuntu/WSL."""

import argparse
import csv
from datetime import datetime, timezone
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
IMPLEMENTATIONS = ("openmp", "mpi")
DEFAULT_UNITS = (1, 2, 4, 8, 12, 16, 32)
BASE_CFLAGS = "-O2 -std=c11 -Wall -Wextra"
DATASETS = {
    "iris": ("iris.csv", 300, 12, 5, 2, None, 30),
    "breast-cancer": ("breast-cancer.csv", 300, 6, 5, 3, "diagnosis", 30),
    "letter-recognition": ("letter-recognition.data", 300, 30, 2, 4, "0", 10),
    "covtype": ("covtype.csv", 50, 30, 2, 18, "Cover_Type", 2),
}
SEED = 42
TEST_FRAC = 0.2
GIB = 1024 ** 3
RAM_TOLERANCE_BYTES = 1024 ** 2
RUNNER_SOURCE = "run_comparative_experiments.py"
ORIGINAL_RUNNER_SHA256 = "7c8743cb090ef7132d455e6cb2bce42b995ce47914572e65a3ac726f2965424f"
PATCHED_RUNNER_SHA256 = "1796d5859e0546e83a19ef77329ba993156e9724b2c71aa95cd52cf1f7ebe31d"
PHASES = ("train_wall_s", "predict_wall_s", "external_wall_s")
METRICS = (*PHASES, "distribution_wall_s", "memory_peak_bytes")
ACCURACIES = ("train_accuracy", "test_accuracy")
RUN_FIELDS = [
    "run_index", "implementation", "dataset", "units", "block", "pos_in_block",
    "order_seed", "seed", "start_time", "trees", "max_depth", "min_samples",
    "mtry", "target", "test_frac", *ACCURACIES, *METRICS, "returncode", "status",
    "log",
]
SUMMARY_STATS = ("mean", "median", "std", "cv", "min", "max")
AFFINITY_PREFIXES = ("OMP_", "GOMP_", "KMP_", "OMPI_", "OPAL_", "ORTE_", "PRTE_", "PMI_", "PMIX_", "HWLOC_")
UNSET_ENV = ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "CPPFLAGS", "CFLAGS", "LDFLAGS",
             "LDLIBS", "CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "GCC_EXEC_PREFIX",
             "COMPILER_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT")

# This runs inside a fresh systemd scope. Its own lifetime keeps the scope and
# its peak counter available until the benchmark and all local ranks have exited.
SCOPED_RUNNER = """
import json, pathlib, subprocess, sys, time
group = pathlib.Path('/sys/fs/cgroup' + pathlib.Path('/proc/self/cgroup').read_text().strip().split(':', 2)[2])
start = time.perf_counter_ns()
result = subprocess.run(sys.argv[2:])
elapsed = (time.perf_counter_ns() - start) / 1e9
peak = int((group / 'memory.peak').read_text())
pathlib.Path(sys.argv[1]).write_text(json.dumps({
    'external_wall_s': elapsed, 'memory_peak_bytes': peak, 'returncode': result.returncode,
}))
sys.exit(result.returncode)
"""


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--implementations", nargs="+", choices=(*IMPLEMENTATIONS, "both"), default=["both"])
    parser.add_argument("--units", nargs="+", type=int, choices=(*DEFAULT_UNITS, 24), default=list(DEFAULT_UNITS))
    parser.add_argument("--include-24", action="store_true", help="Include 24 threads/ranks in the selected counts.")
    parser.add_argument("--repeats", type=int, help="Override the number of blocks per dataset.")
    parser.add_argument("--dataset-repeats", nargs="+", metavar="DATASET=N",
                        help="Override repetitions for the named datasets.")
    parser.add_argument("--dataset-units", nargs="+", metavar="DATASET=N,N",
                        help="Override threads/ranks for the named datasets, for both implementations.")
    parser.add_argument("--add-blocks", nargs="+", metavar="DATASET=N",
                        help="Append blocks to a completed campaign, with --resume.")
    parser.add_argument("--pause", type=float, default=1.0)
    parser.add_argument("--order-seed", type=int, default=20261103)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "resultados_comparativos")
    parser.add_argument("--timeout", type=float, default=1800.0, help="Seconds allowed per execution.")
    parser.add_argument("--memory", choices=("auto", "required", "off"), default="auto")
    parser.add_argument("--no-build", action="store_true", help="Use explicitly precompiled Linux binaries on a fresh run.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--aggregate-only", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--consolidate", nargs="+", type=Path, metavar="SOURCE_DIR",
                       help="Combine completed campaigns for distinct datasets into a new output directory.")
    args = parser.parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error("--pause must be finite and nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    for selection in (args.datasets, args.implementations, args.units):
        if len(selection) != len(set(selection)):
            parser.error("duplicate selection")
    if "both" in args.implementations and len(args.implementations) != 1:
        parser.error("select 'both' alone or name each implementation")
    for option in ("dataset_repeats", "dataset_units", "add_blocks"):
        overrides = {}
        for entry in getattr(args, option) or []:
            name, sep, raw = entry.partition("=")
            if not sep or name not in args.datasets or name in overrides:
                parser.error(f"--{option.replace('_', '-')} needs unique selected datasets: {entry}")
            try:
                if option == "dataset_units":
                    units = [int(token) for token in raw.split(",")]
                    if len(set(units)) != len(units) or any(p not in (*DEFAULT_UNITS, 24) for p in units):
                        raise ValueError
                    overrides[name] = sorted(units)
                else:
                    count = int(raw)
                    if count < 1:
                        raise ValueError
                    overrides[name] = count
            except ValueError:
                parser.error(f"Invalid --{option.replace('_', '-')} value: {entry}")
        setattr(args, option, overrides)
    if args.add_blocks and not args.resume:
        parser.error("--add-blocks requires --resume")
    args.output_dir = args.output_dir.resolve()
    return args


def configuration(args):
    datasets = {}
    units = sorted(set(args.units) | ({24} if args.include_24 else set()))
    for name, (filename, trees, depth, minimum, mtry, target, repeats) in DATASETS.items():
        if name in args.datasets:
            datasets[name] = dict(data=filename, trees=trees, max_depth=depth,
                                  min_samples=minimum, mtry=mtry, target=target,
                                  repeats=args.dataset_repeats.get(name, args.repeats or repeats),
                                  units=args.dataset_units.get(name, units))
    return dict(datasets=datasets, implementations=[
        name for name in IMPLEMENTATIONS if name in args.implementations or "both" in args.implementations
    ], seed=SEED, test_frac=TEST_FRAC, order_seed=args.order_seed, pause=args.pause,
        timeout=args.timeout, memory=args.memory)


def make_plan(config, extensions=()):
    plan = []
    warmups = []
    counts = {}
    combinations = {}
    parameters = {}
    for name, spec in config["datasets"].items():
        units = spec.get("units", config.get("units"))
        common = {key: spec[key] for key in ("trees", "max_depth", "min_samples", "mtry")}
        common.update(dataset=name, seed=config["seed"], test_frac=config["test_frac"],
                      order_seed=config["order_seed"], target=spec["target"] if spec["target"] is not None else "last")
        parameters[name] = common
        counts[name] = 0
        combinations[name] = [(impl, p) for impl in config["implementations"] for p in units]
        for impl in config["implementations"]:
            warmups.append(dict(common, implementation=impl, units=max(units),
                                run_index=len(warmups), block=-1, pos_in_block=-1))
    initial = {name: spec["repeats"] for name, spec in config["datasets"].items()}
    for batch in (initial, *extensions):
        for name in config["datasets"]:
            stop = counts[name] + batch.get(name, 0)
            for block in range(counts[name], stop):
                order = combinations[name].copy()
                random.Random(f"{config['order_seed']}-{name}-{block}").shuffle(order)
                for pos, (impl, units) in enumerate(order):
                    plan.append(dict(parameters[name], implementation=impl, units=units,
                                     run_index=len(plan), block=block, pos_in_block=pos))
            counts[name] = stop
    return warmups, plan


def scheduled(config, warmups, plan):
    for name in config["datasets"]:
        yield from (row for row in warmups if row["dataset"] == name)
        yield from (row for row in plan if row["dataset"] == name)


def command(row, config, output, logical_cpus):
    impl, units = row["implementation"], row["units"]
    spec = config["datasets"][row["dataset"]]
    cmd = [str(output / "bin" / impl)]
    overrides = {}
    if impl == "openmp":
        overrides.update(OMP_NUM_THREADS=str(units), OMP_DYNAMIC="false", OMP_PROC_BIND="false")
    else:
        launcher = ["mpirun", "--use-hwthread-cpus", "--bind-to", "none"]
        if units > logical_cpus:
            launcher.append("--oversubscribe")
        # An empty MCA parameter file prevents user-wide settings from changing placement.
        overrides["OMPI_MCA_mca_base_param_files"] = "/dev/null"
        cmd = [*launcher, "-np", str(units), *cmd]
    cmd.extend(["--data", str(ROOT / "data" / spec["data"])])
    for key in ("trees", "max_depth", "min_samples", "mtry", "test_frac", "seed"):
        cmd.extend(["--" + key.replace("_", "-"), str(row[key])])
    if spec["target"] is not None:
        cmd.extend(["--target", spec["target"]])
    return cmd, overrides


def capture(cmd, env=None):
    return subprocess.check_output(cmd, cwd=ROOT, env=env, text=True, timeout=15,
                                   stderr=subprocess.STDOUT).strip()


def cgroup_paths():
    mount = Path("/sys/fs/cgroup")
    entry = Path("/proc/self/cgroup").read_text().splitlines()
    for line in entry:
        if line.startswith("0::/"):
            current = mount / line.removeprefix("0::/")
            return [current, *(parent for parent in current.parents if parent.is_relative_to(mount))]
    return []


def memory_available():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        memory[key] = int(value.split()[0]) * 1024
    available = memory["MemAvailable"]
    for group in cgroup_paths():
        limit, current = group / "memory.max", group / "memory.current"
        if limit.is_file() and current.is_file():
            ceiling = limit.read_text().strip()
            if ceiling != "max":
                available = min(available, max(0, int(ceiling) - int(current.read_text())))
    return dict(total_bytes=memory["MemTotal"], available_bytes=available,
                swap_total_bytes=memory["SwapTotal"], swap_free_bytes=memory["SwapFree"])


def covtype_memory_budget(units):
    # The inputs are the dimensions of the original Covertype file and the
    # LP64 layouts of double, int and Node on the experimental x86-64 system.
    n, features, trees = 581012, 54, 50
    test = math.ceil(n * TEST_FRAC)
    train = n - test
    matrix = n * features * 8
    replicated = units * (matrix + train * 4) + matrix + (n + test) * 4
    max_node_capacity = 1 << (2 * train - 2).bit_length()
    forest = trees * max_node_capacity * 32
    # Allow a tree workspace, arena growth and MPI runtime space per rank,
    # as well as a reserve for the root CSV parser and transient allocations.
    mib = 1024 ** 2
    return replicated + forest + units * (75 + 32 + 32) * mib + GIB


def atomic_write(path, write):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def write_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, indent=2, ensure_ascii=False))


def read_csv(path, fields):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"Incompatible CSV header: {path}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Incomplete row in {path}")
    return rows


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compatible_source(path, original, current):
    if original == current:
        return True
    if path != RUNNER_SOURCE or ORIGINAL_RUNNER_SHA256 not in (original, current):
        return False
    runner = Path(__file__).read_bytes()
    if {original, current} != {ORIGINAL_RUNNER_SHA256, hashlib.sha256(runner).hexdigest()}:
        return False
    # Pin this exact patch. Exclude the digest field itself from its own hash.
    field = f'PATCHED_RUNNER_SHA256 = "{PATCHED_RUNNER_SHA256}"'.encode("ascii")
    normalized = runner.replace(field, b'PATCHED_RUNNER_SHA256 = ""', 1)
    return hashlib.sha256(normalized).hexdigest() == PATCHED_RUNNER_SHA256


def check_memory_compatibility(original, current, context):
    original_total = original["total_bytes"]
    current_total = current["total_bytes"]
    difference = abs(current_total - original_total)
    if difference > RAM_TOLERANCE_BYTES:
        raise ValueError(f"Memory configuration changed {context}: total_bytes "
                         f"(original={original_total}, current={current_total}, difference={difference} bytes)")
    if current["swap_total_bytes"] != original["swap_total_bytes"]:
        raise ValueError(f"Memory configuration changed {context}: swap_total_bytes")
    if difference:
        print(f"Warning: RAM differs {context}: original={original_total}, current={current_total}, "
              f"difference={difference} bytes (tolerance={RAM_TOLERANCE_BYTES} bytes)", file=sys.stderr)


def setup_environment(config, env, logical):
    tools = {name: capture([name, "--version"], env).splitlines()[0]
             for name in ("gcc", "make", "git")}
    if "mpi" in config["implementations"]:
        tools["mpirun"] = capture(["mpirun", "--version"], env).splitlines()[0]
        if "Open MPI" not in tools["mpirun"]:
            raise ValueError("This MPI launcher configuration requires Open MPI")
        tools["mpicc"] = capture(["mpicc", "--version"], env).splitlines()[0]
        tools["mpicc_wrapper"] = capture(["mpicc", "--showme:command"], env)
        wrapper = shlex.split(tools["mpicc_wrapper"])
        if (not wrapper or Path(shutil.which(wrapper[0]) or wrapper[0]).resolve()
                != Path(shutil.which("gcc") or "gcc").resolve()):
            raise ValueError("mpicc must wrap the same GCC as the OpenMP build")
    paths = [Path(__file__).resolve(), ROOT / "common/rf.c", ROOT / "common/rf.h"]
    for impl in config["implementations"]:
        paths.extend([ROOT / impl / "Makefile", ROOT / impl / "src/main.c"])
    paths.extend(ROOT / "data" / spec["data"] for spec in config["datasets"].values())
    name = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name")), platform.processor())
    return dict(
        git_commit=capture(["git", "rev-parse", "HEAD"], env),
        sources={str(path.relative_to(ROOT)): digest(path) for path in paths},
        tools=dict(tools, python=platform.python_version()), hostname=platform.node(),
        kernel=platform.release(), architecture=platform.machine(), cpu_model=name,
        wsl_distro=os.environ.get("WSL_DISTRO_NAME"), ubuntu=platform.freedesktop_os_release().get("PRETTY_NAME"),
        cpu_affinity=sorted(logical), memory=memory_available(),
        wsl="microsoft" in platform.release().lower(),
    )


def scoped_memory(mode):
    if mode == "off":
        return False
    if shutil.which("systemd-run") and shutil.which("systemctl"):
        probe = ("import pathlib; p = pathlib.Path('/sys/fs/cgroup' + pathlib.Path('/proc/self/cgroup')"
                 ".read_text().strip().split(':', 2)[2]); int((p / 'memory.peak').read_text())")
        try:
            capture(["systemd-run", "--user", "--scope", "--quiet", sys.executable, "-c", probe])
            return True
        except (subprocess.SubprocessError, OSError):
            pass
    if mode == "required":
        raise ValueError("Aggregate memory requires a user systemd scope with cgroup v2 memory.peak")
    print("Aggregate memory unavailable; memory_peak_bytes will be blank.", file=sys.stderr)
    return False


def build_binaries(output, implementations, env, no_build):
    (output / "bin").mkdir(exist_ok=True)
    commands = {}
    with tempfile.TemporaryDirectory(prefix="build-", dir=output) as staging:
        work = Path(staging)
        shutil.copytree(ROOT / "common", work / "common")
        for impl in implementations:
            source = ROOT / impl / "rf"
            if not no_build:
                (work / impl / "src").mkdir(parents=True)
                shutil.copy2(ROOT / impl / "Makefile", work / impl)
                shutil.copy2(ROOT / impl / "src/main.c", work / impl / "src")
                flags = BASE_CFLAGS + (" -fopenmp" if impl == "openmp" else "")
                compiler = "gcc" if impl == "openmp" else "mpicc"
                cmd = ["make", "-C", str(work / impl), f"CC={compiler}", f"CFLAGS={flags}", "rf"]
                commands[impl] = cmd
                log = output / "logs" / f"build-{impl}.log"
                with log.open("w", encoding="utf-8") as handle:
                    subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
                source = work / impl / "rf"
            with source.open("rb") as handle:
                if handle.read(4) != b"\x7fELF":
                    raise ValueError(f"{source} is not a Linux ELF binary")
            shutil.copy2(source, output / "bin" / impl)
    return commands


def stop_process(proc, scope):
    if scope:
        try:
            subprocess.run(["systemctl", "--user", "stop", scope], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=8, check=False)
        except (OSError, subprocess.SubprocessError):
            pass
    for sig, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, 0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if grace:
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
    proc.wait()


def parse_metrics(stdout, impl):
    required = (*ACCURACIES, *PHASES[:2])
    if impl == "mpi":
        required += ("distribution_wall_s",)
    parsed = {}
    for key, value in re.findall(r"(?:^|\s)([a-z_]+)=([^\s]+)", stdout):
        if key in required:
            number = float(value)
            if not math.isfinite(number) or number < 0 or (key in ACCURACIES and number > 1):
                raise ValueError(f"Invalid {key}: {value}")
            parsed[key] = value
    if set(required) - parsed.keys():
        raise ValueError("Missing metrics: " + ", ".join(sorted(set(required) - parsed.keys())))
    return parsed


def execute(row, config, output, logical_cpus, env, use_scope):
    cmd, overrides = command(row, config, output, logical_cpus)
    now = datetime.now(timezone.utc)
    prefix = "warmup" if row["block"] == -1 else "run"
    name = f"{prefix}-{row['run_index']:04d}-{time.time_ns()}"
    log = output / "logs" / f"{name}.log"
    record = dict(row, start_time=now.isoformat(timespec="milliseconds"), log=str(log.relative_to(output)))
    result_path = log.with_suffix(".json")
    scope = f"rf-{os.getpid()}-{time.monotonic_ns()}.scope" if use_scope else None
    launch = cmd if scope is None else [
        "systemd-run", "--user", "--scope", "--quiet", "--unit", scope,
        sys.executable, "-c", SCOPED_RUNNER, str(result_path), *cmd,
    ]
    env = dict(env, **overrides)
    status, detail, stdout, stderr = "ok", "", "", ""
    memory_check = ""
    returncode, elapsed = None, None
    print(f"{prefix} {row['run_index']}: {row['dataset']} {row['implementation']} {row['units']}", flush=True)
    try:
        if row["implementation"] == "mpi" and row["dataset"] == "covtype":
            budget = covtype_memory_budget(row["units"])
            available = memory_available()["available_bytes"]
            memory_check = f"Covertype memory: {available} bytes available; {budget} bytes budgeted\n"
            if available < budget:
                status = "memory_guard"
                detail = f"Available {available / GIB:.2f} GiB; estimated budget {budget / GIB:.2f} GiB"
                return dict(record, status=status)
        start = time.perf_counter_ns()
        with subprocess.Popen(launch, cwd=ROOT, env=env, start_new_session=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, errors="replace") as proc:
            try:
                stdout, stderr = proc.communicate(timeout=config["timeout"])
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                elapsed = (time.perf_counter_ns() - start) / 1e9
                status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "interrupted"
                stop_process(proc, scope)
                stdout, stderr = proc.communicate()
            returncode = proc.returncode
        if status == "ok":
            if result_path.exists():
                measurements = json.loads(result_path.read_text())
                returncode = measurements.pop("returncode")
                record.update(measurements)
            elif scope is None:
                record["external_wall_s"] = (time.perf_counter_ns() - start) / 1e9
            if returncode:
                status = "failed"
            elif scope and not result_path.exists():
                status, detail = "invalid_output", "Missing scope timing and memory result"
            else:
                try:
                    record.update(parse_metrics(stdout, row["implementation"]))
                except ValueError as exc:
                    status, detail = "invalid_output", str(exc)
        elif scope is None:
            record["external_wall_s"] = elapsed
    except OSError as exc:
        status, detail = "launch_error", str(exc)
    finally:
        result_path.unlink(missing_ok=True)
        log.write_text(f"$ {shlex.join([*(f'{k}={v}' for k, v in overrides.items()), *cmd])}\n"
                       f"status={status} returncode={returncode}\n{memory_check}{detail}\n"
                       f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}", encoding="utf-8")
        if status != "ok":
            print(f"{status}: {detail or log}", file=sys.stderr)
    return dict(record, status=status, returncode=returncode)


def summary(values):
    if not values:
        return dict.fromkeys(SUMMARY_STATS)
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else None
    return dict(mean=mean, median=statistics.median(values), std=std,
                cv=std / mean if std is not None and mean else None, min=min(values), max=max(values))


def ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def aggregate(output, config, extensions=()):
    groups, accuracies = {}, {}
    _, plan = make_plan(config, extensions)
    for impl in config["implementations"]:
        expected = [row for row in plan if row["implementation"] == impl]
        for row in previous_rows(output / f"{impl}_runs.csv", expected).values():
            key = (row["dataset"], impl, int(row["units"]))
            counts, good = groups.setdefault(key, ([], []))
            counts.append(row)
            if row["status"] == "ok":
                good.append(row)
                accuracies.setdefault(key[0], set()).add(tuple(float(row[k]) for k in ACCURACIES))
    divergent = {name for name, pairs in accuracies.items() if len(pairs) > 1}
    for name in sorted(divergent):
        print(f"Accuracy divergence in {name}: {sorted(accuracies[name])}", file=sys.stderr)
    rows = {}
    for key, (attempted, good) in sorted(groups.items()):
        name, impl, units = key
        row = dict(dataset=name, implementation=impl, units=units, n=len(good),
                   n_unsuccessful=len(attempted) - len(good),
                   accuracy_status=("divergent" if name in divergent else "consistent") if good else "unavailable")
        for metric in ACCURACIES:
            row[metric] = "|".join(sorted({r[metric] for r in good}))
        for metric in METRICS:
            for stat, value in summary([float(r[metric]) for r in good if r[metric] != ""]).items():
                row[f"{metric}_{stat}"] = value
        rows[key] = row
    speed_fields = []
    for phase in PHASES:
        stem = phase.removesuffix("_wall_s")
        speed, efficiency = f"speedup_{stem}", f"efficiency_{stem}"
        speed_fields.extend((speed, efficiency))
        for (name, impl, units), row in rows.items():
            field = f"{phase}_median"
            baseline = rows.get((name, impl, 1), {})
            row[speed] = ratio(baseline.get(field), row[field])
            row[efficiency] = ratio(row[speed], units)
    fields = ["dataset", "implementation", "units", "n", "n_unsuccessful", *ACCURACIES,
              "accuracy_status", *(f"{metric}_{stat}" for metric in METRICS for stat in SUMMARY_STATS),
              *speed_fields]
    for impl in config["implementations"]:
        write_csv(output / f"{impl}_scaling.csv", fields,
                  (row for key, row in rows.items() if key[1] == impl))
    comparisons = []
    comparison_fields = ["dataset", "units", "openmp_n", "mpi_n", "accuracy_status"]
    for phase in PHASES:
        comparison_fields.extend((f"openmp_{phase}_median", f"mpi_{phase}_median", f"openmp_over_mpi_{phase}"))
    for (name, impl, units), omp in rows.items():
        if impl != "openmp" or (name, "mpi", units) not in rows:
            continue
        mpi = rows[name, "mpi", units]
        comparison = dict(dataset=name, units=units, openmp_n=omp["n"], mpi_n=mpi["n"],
                          accuracy_status=("divergent" if name in divergent else
                                           "consistent" if omp["n"] and mpi["n"] else "unavailable"))
        for phase in PHASES:
            field = f"{phase}_median"
            comparison[f"openmp_{field}"], comparison[f"mpi_{field}"] = omp[field], mpi[field]
            comparison[f"openmp_over_mpi_{phase}"] = ratio(omp[field], mpi[field])
        comparisons.append(comparison)
    write_csv(output / "comparison.csv", comparison_fields, comparisons)


@contextmanager
def exclusive_lock(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another runner holds the lock {path}") from exc
        yield


@contextmanager
def exclusive_output(output, existing):
    if existing and not (output / "environment.json").is_file():
        raise ValueError(f"No experiment manifest in {output}")
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / ".lock"):
        if not existing and any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError(f"Output directory is not empty: {output}. Use --resume or another directory.")
        yield


def previous_rows(path, expected):
    wanted = {str(row["run_index"]): row for row in expected}
    saved = {}
    for row in read_csv(path, RUN_FIELDS):
        key = row["run_index"]
        if key in saved or key not in wanted or any(row[k] != str(v) for k, v in wanted[key].items()):
            raise ValueError(f"Unexpected or duplicate run {key} in {path}")
        saved[key] = row
    return saved


def completed_runs(output, config, plan):
    results = {}
    for impl in config["implementations"]:
        expected = [row for row in plan if row["implementation"] == impl]
        saved = previous_rows(output / f"{impl}_runs.csv", expected)
        if len(saved) != len(expected) or any(row["status"] != "ok" for row in saved.values()):
            raise ValueError(f"Complete the pending measurements in {output} before proceeding")
        results[impl] = list(saved.values())
    return results


def consolidate(output, sources):
    sources = [source.resolve() for source in sources]
    if len(sources) != len(set(sources)) or any(
        output.is_relative_to(source) or source.is_relative_to(output) for source in sources
    ):
        raise ValueError("Use distinct source directories and a separate output directory")
    datasets, fingerprints, imported = {}, {}, {}
    extensions, provenance = [], []
    source_memory = []
    reference = None
    with ExitStack() as locks:
        for source in sorted(sources):
            locks.enter_context(exclusive_output(source, existing=True))
        for source in sources:
            manifest = json.loads((source / "environment.json").read_text(encoding="utf-8"))
            if "consolidated_from" in manifest:
                raise ValueError(f"Use the original campaign directories instead of {source}")
            config = manifest["configuration"]
            environment = manifest["environment"]
            comparable = dict(
                configuration={key: value for key, value in config.items() if key not in ("datasets", "units")},
                environment={key: value for key, value in environment.items() if key not in ("sources", "memory")},
                binaries=manifest["binaries"], aggregate_memory=manifest["aggregate_memory"],
                affinity=manifest["affinity"], external_clock=manifest["external_clock"],
            )
            if reference is not None and comparable != reference:
                raise ValueError(f"Incompatible environment, protocol or binaries in {source}")
            reference = comparable
            memory_limits = {key: environment["memory"][key] for key in ("total_bytes", "swap_total_bytes")}
            for previous_source, previous_memory in source_memory:
                check_memory_compatibility(previous_memory, memory_limits, f"between {previous_source} and {source}")
            source_memory.append((source, memory_limits))
            for path, checksum in environment["sources"].items():
                if path in fingerprints and not compatible_source(path, fingerprints[path], checksum):
                    raise ValueError(f"Incompatible source or dataset {path} in {source}")
                fingerprints[path] = checksum
            for name, spec in config["datasets"].items():
                if name in datasets:
                    raise ValueError(f"Dataset {name} is present in more than one campaign")
                datasets[name] = dict(spec, units=spec.get("units", config.get("units")))
            extra = manifest.get("extensions", [])
            extensions.extend(extra)
            _, plan = make_plan(config, extra)
            for runs in completed_runs(source, config, plan).values():
                for row in runs:
                    key = (row["dataset"], row["implementation"], int(row["block"]), int(row["pos_in_block"]))
                    imported[key] = dict(row, log=str((source / row["log"]).resolve()))
            provenance.append(str(source))
    combined = dict(reference["configuration"], datasets={name: datasets[name] for name in DATASETS if name in datasets})
    _, plan = make_plan(combined, extensions)
    for impl in combined["implementations"]:
        rows = []
        for item in plan:
            if item["implementation"] == impl:
                key = (item["dataset"], impl, item["block"], item["pos_in_block"])
                rows.append(dict(imported[key], run_index=item["run_index"]))
        write_csv(output / f"{impl}_runs.csv", RUN_FIELDS, rows)
    write_json(output / "environment.json", dict(reference, configuration=combined, memory_limits=memory_limits,
               environment=dict(reference["environment"], sources=fingerprints),
               extensions=extensions, consolidated_from=provenance))
    aggregate(output, combined, extensions)


def run_experiment(args, config, warmups, plan, logical):
    output = args.output_dir
    manifest_path = output / "environment.json"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(AFFINITY_PREFIXES) and key not in UNSET_ENV}
    environment = setup_environment(config, env, logical)
    use_scope = scoped_memory(config["memory"])
    extensions = []
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "consolidated_from" in manifest:
            raise ValueError("Resume or extend the original campaign directory")
        if manifest["configuration"] != config or manifest["aggregate_memory"] != use_scope:
            raise ValueError("Configuration or memory measurement mode differs from the original run")
        original_environment = manifest["environment"]
        for key in environment.keys() - {"memory"}:
            if key == "sources":
                current_sources = environment[key]
                original_sources = original_environment[key]
                matches = current_sources.keys() == original_sources.keys() and all(
                    compatible_source(path, original_sources[path], checksum)
                    for path, checksum in current_sources.items()
                )
            else:
                matches = environment[key] == original_environment.get(key)
            if not matches:
                raise ValueError(f"Environment changed since the original run: {key}")
        check_memory_compatibility(original_environment["memory"], environment["memory"], "since the original run")
        if {impl: digest(output / "bin" / impl) for impl in config["implementations"]} != manifest["binaries"]:
            raise ValueError("Experiment binary changed since the original run")
        extensions = manifest.get("extensions", [])
        warmups, plan = make_plan(config, extensions)
        if args.add_blocks:
            completed_runs(output, config, plan)
            extensions = [*extensions, args.add_blocks]
            warmups, plan = make_plan(config, extensions)
            manifest["extensions"] = extensions
            write_json(manifest_path, manifest)
    else:
        (output / "logs").mkdir()
        build = build_binaries(output, config["implementations"], env, args.no_build)
        commands = {}
        for row in [*warmups, *plan]:
            key = f"{row['dataset']}/{row['implementation']}/{row['units']}"
            if key not in commands:
                cmd, overrides = command(row, config, output, len(logical))
                commands[key] = dict(argv=cmd, env=overrides)
        write_json(manifest_path, dict(configuration=config, environment=environment,
                   binaries={impl: digest(output / "bin" / impl) for impl in config["implementations"]},
                   build_commands=build, aggregate_memory=use_scope, commands=commands,
                   started_at=datetime.now(timezone.utc).isoformat(),
                   affinity="OpenMP OMP_PROC_BIND=false; Open MPI --bind-to none; both inherit the caller CPU mask",
                   external_clock="time.perf_counter_ns",
                   optimization=None if args.no_build else "-O2",
                   covtype_mpi_memory_budget_bytes={
                       units: covtype_memory_budget(units) for units in config["datasets"]["covtype"]["units"]
                   } if "mpi" in config["implementations"] and "covtype" in config["datasets"] else {},
                   startup_environment_removed=sorted(set(os.environ) - set(env))))

    by_impl = {impl: previous_rows(output / f"{impl}_runs.csv",
                                  [row for row in plan if row["implementation"] == impl])
               for impl in config["implementations"]}
    warm = previous_rows(output / "warmups.csv", warmups)
    for impl, rows in by_impl.items():
        write_csv(output / f"{impl}_runs.csv", RUN_FIELDS, rows.values())
    try:
        for row in scheduled(config, warmups, plan):
            impl = row["implementation"]
            is_warmup = row["block"] == -1
            key = str(row["run_index"])
            rows = warm if is_warmup else by_impl[impl]
            if rows.get(key, {}).get("status") == "ok":
                continue
            if not is_warmup:
                time.sleep(config["pause"])
            result = execute(row, config, output, len(logical), env, use_scope)
            rows[key] = result
            filename = "warmups.csv" if is_warmup else f"{impl}_runs.csv"
            write_csv(output / filename, RUN_FIELDS, (rows[k] for k in sorted(rows, key=int)))
            if result["status"] == "interrupted":
                return 130
            if result["status"] != "ok":
                return 1
    finally:
        aggregate(output, config, extensions)
    return int(any(row["status"] != "ok" for rows in by_impl.values() for row in rows.values()))


def main(argv=None):
    args = options(argv)
    config = configuration(args)
    warmups, plan = make_plan(config)
    logical = os.sched_getaffinity(0)
    if args.dry_run:
        for impl in config["implementations"]:
            print(f"{impl}: {sum(row['implementation'] == impl for row in plan)} measured")
        print(f"Total: {len(plan)} measured + {len(warmups)} warmups")
        if "mpi" in config["implementations"] and "covtype" in config["datasets"]:
            for units in config["datasets"]["covtype"]["units"]:
                print(f"Covertype MPI {units}: {covtype_memory_budget(units) / GIB:.2f} GiB budgeted")
        for row in scheduled(config, warmups, plan):
            cmd, overrides = command(row, config, args.output_dir, len(logical))
            label = "warmup" if row["block"] == -1 else f"run={row['run_index']} block={row['block']} pos={row['pos_in_block']}"
            print(label, shlex.join([*(f"{k}={v}" for k, v in overrides.items()), *cmd]))
        return 0
    try:
        with exclusive_output(args.output_dir, args.resume or args.aggregate_only):
            if args.aggregate_only:
                metadata = json.loads((args.output_dir / "environment.json").read_text(encoding="utf-8"))
                aggregate(args.output_dir, metadata["configuration"], metadata.get("extensions", []))
                return 0
            if args.consolidate:
                consolidate(args.output_dir, args.consolidate)
                return 0
            runtime = Path(f"/run/user/{os.getuid()}")
            if not runtime.is_dir() or not os.access(runtime, os.W_OK):
                runtime = Path.home()
            with exclusive_lock(runtime / ".random-forest-comparative.lock"):
                return run_experiment(args, config, warmups, plan, logical)
    except KeyboardInterrupt:
        print("Interrupted. Use --resume with the same experimental arguments.", file=sys.stderr)
        return 130
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Experiment error: {exc}. See logs/ for command output where available.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    def interrupt_on_term(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt_on_term)
    sys.exit(main())
