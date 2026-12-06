#!/usr/bin/env python3
"""Campanha energética OpenMP/MPI no Windows com binários preservados no WSL 2."""

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from python.measure_energy import EnergyReadError, JOULES_PER_PWH, RaplPackageMonitor


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "resultados_energeticos"
SOURCES = {"letter-recognition": "letter", "covtype": "covtype"}
REFERENCE = {"letter-recognition": (1.0000, 0.9617), "covtype": (0.9977, 0.9599)}
IMPLEMENTATIONS = ("openmp", "mpi")
UNITS = (1, 2, 4, 8, 12, 16, 24)
WSL = ("wsl.exe", "--distribution", "Ubuntu-24.04", "--cd", str(ROOT), "--exec")
ACCURACIES = ("train_accuracy", "test_accuracy")
INTERNAL = ("train_wall_s", "predict_wall_s", "distribution_wall_s")
METRICS = ("cpu_j", "avg_power_w", "idle_power_w", "dynamic_j", "edp_j_s", "windows_wall_s",
           *INTERNAL, *ACCURACIES)
FIELDS = ("id", "kind", "dataset", "implementation", "units", "block", "position", "session",
          "attempt", "started_at", "status", "returncode", "detail", "log", *METRICS)
SAMPLE_INTERVAL = 1.0
BASELINE_SAMPLES = 5
UNIT_TOLERANCE = 0.25
CREATE_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
ENV_PREFIXES = ("OMP_", "GOMP_", "KMP_", "OMPI_", "OPAL_", "ORTE_", "PRTE_", "PMI_", "PMIX_", "HWLOC_")
ENV_REMOVE = ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "CPPFLAGS", "CFLAGS", "LDFLAGS", "LDLIBS",
              "CPATH", "C_INCLUDE_PATH", "LIBRARY_PATH", "GCC_EXEC_PREFIX", "COMPILER_PATH",
              "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT")
MPI_STARTUP = re.compile(r"not enough slots|MPI_Init|PMI[x]?\b.*(?:error|fail)|"
                         r"(?:ORTE|PRTE).*(?:error|unable)|unable to launch|"
                         r"failed to (?:start|launch)|as root|error while loading shared libraries",
                         re.IGNORECASE)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--units", nargs="+", type=int, choices=UNITS, default=list(UNITS))
    parser.add_argument("--repeats", type=int, help="Número de blocos por dataset selecionado")
    parser.add_argument("--campaign", default="definitiva", help="Subdiretório de resultados_energeticos")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--sensor-check", action="store_true")
    args = parser.parse_args(argv)
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats deve ser positivo")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.units)) != len(args.units):
        parser.error("datasets e unidades devem ser únicos")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.campaign):
        parser.error("--campaign aceita letras ASCII, números, hífen e sublinhado")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def atomic_file(path):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with handle:
                yield handle
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path, fields, rows):
    with atomic_file(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def configuration(args):
    datasets = {}
    for name, suffix in SOURCES.items():
        if name not in args.datasets:
            continue
        source = ROOT / f"resultados_definitivos_{suffix}"
        manifest_path = source / "environment.json"
        manifest = read_json(manifest_path)
        previous = manifest["configuration"]
        spec = previous["datasets"][name]
        data = ROOT / "data" / spec["data"]
        data_sha = digest(data)
        if data_sha != manifest["environment"]["sources"][f"data/{data.name}"]:
            raise ValueError(f"Dataset diverge do SHA-256 histórico: {data}")
        commands = {}
        binaries = {}
        for impl in IMPLEMENTATIONS:
            binary = source / "bin" / impl
            with binary.open("rb") as handle:
                if handle.read(4) != b"\x7fELF":
                    raise ValueError(f"Binário fora do formato ELF: {binary}")
            binary_sha = digest(binary)
            if binary_sha != manifest["binaries"][impl]:
                raise ValueError(f"Binário diverge do SHA-256 histórico: {binary}")
            binaries[impl] = binary_sha
            for units in sorted(args.units):
                original = manifest["commands"][f"{name}/{impl}/{units}"]
                cmd = original["argv"].copy()
                data_index = cmd.index("--data")
                if (PurePosixPath(cmd[data_index - 1]).name != impl
                        or PurePosixPath(cmd[data_index + 1]).name != data.name):
                    raise ValueError(f"Comando histórico inesperado: {cmd}")
                cmd[data_index - 1] = "./" + binary.relative_to(ROOT).as_posix()
                cmd[data_index + 1] = data.relative_to(ROOT).as_posix()
                commands[f"{impl}/{units}"] = dict(argv=cmd, env=original["env"])
        datasets[name] = dict(spec, units=sorted(args.units), repeats=args.repeats or spec["repeats"],
                              binaries=binaries, data_sha256=data_sha, commands=commands,
                              source=source.name, source_manifest_sha256=digest(manifest_path),
                              seed=previous["seed"], test_frac=previous["test_frac"],
                              pause=previous["pause"], timeout=previous["timeout"],
                              order_seed=previous["order_seed"], reference=list(REFERENCE[name]))
    return dict(protocol=1, distribution="Ubuntu-24.04", datasets=datasets)


def plan(config):
    for dataset, spec in config["datasets"].items():
        for impl in IMPLEMENTATIONS:
            yield dict(id=f"{dataset}-warmup-{impl}", kind="warmup", dataset=dataset,
                       implementation=impl, units=max(spec["units"]), block=-1, position=-1)
        pairs = [(impl, units) for impl in IMPLEMENTATIONS for units in spec["units"]]
        for block in range(spec["repeats"]):
            order = pairs.copy()
            random.Random(f"{spec['order_seed']}-{dataset}-{block}").shuffle(order)
            for pos, (impl, units) in enumerate(order):
                yield dict(id=f"{dataset}-{block}-{impl}-{units}", kind="run", dataset=dataset,
                           implementation=impl, units=units, block=block, position=pos)


def capture(argv, timeout=45):
    result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    output = result.stdout + result.stderr
    encoding = "utf-16-le" if b"\x00" in output[:32] and "printenv" not in argv else "utf-8"
    if result.returncode:
        raise RuntimeError(f"{subprocess.list2cmdline(argv)} saiu com {result.returncode}: "
                           f"{output.decode(encoding, errors='replace').strip()}")
    return result.stdout.decode(encoding, errors="replace").strip()


@contextmanager
def keep_wsl_running():
    # The Linux cat remains active until the Windows side closes stdin.
    with subprocess.Popen([*WSL, "sh", "-c", "exec cat >/dev/null"], stdin=subprocess.PIPE,
                          creationflags=CREATE_PROCESS_GROUP) as keeper:
        try:
            yield keeper
        finally:
            keeper.stdin.close()
            try:
                keeper.wait(timeout=10)
            except subprocess.TimeoutExpired:
                keeper.kill()


def environment(config):
    uname = capture([*WSL, "uname", "-a"])
    os_release = capture([*WSL, "cat", "/etc/os-release"])
    if "wsl2" not in uname.lower() or 'VERSION_ID="24.04"' not in os_release:
        raise RuntimeError("A campanha requer Ubuntu 24.04 no WSL 2")
    distro_list = capture(["wsl.exe", "--list", "--verbose"])
    mpi = capture([*WSL, "mpirun", "--version"])
    uid = capture([*WSL, "id", "-u"])
    affinity = json.loads(capture([*WSL, "python3", "-c", "print(sorted(__import__('os').sched_getaffinity(0)))"]))
    if uid == "0" or "Open MPI" not in mpi or len(affinity) < max(
            max(spec["units"]) for spec in config["datasets"].values()):
        raise RuntimeError("A campanha requer Open MPI, usuário WSL não root e CPUs lógicas suficientes")
    capture([*WSL, "systemd-run", "--user", "--scope", "--quiet", "/bin/true"])
    for spec in config["datasets"].values():
        for impl in IMPLEMENTATIONS:
            binary = f"./{spec['source']}/bin/{impl}"
            capture([*WSL, "test", "-x", binary])
            if "not found" in capture([*WSL, "ldd", binary]):
                raise RuntimeError(f"Biblioteca Linux ausente para {binary}")
    names = [entry.split("=", 1)[0] for entry in capture([*WSL, "printenv", "-0"]).split("\0")]
    removed = sorted(name for name in names if name.startswith(ENV_PREFIXES) or name in ENV_REMOVE)
    wsl_config = Path.home() / ".wslconfig"
    return dict(windows=dict(version=platform.platform(), build=str(sys.getwindowsversion()),
                             python=sys.version, processor=platform.processor(), logical_cpus=os.cpu_count(),
                             power_plan=capture(["powercfg.exe", "/getactivescheme"]),
                             wsl_config=wsl_config.read_text(encoding="utf-8-sig") if wsl_config.is_file() else None),
                wsl=dict(distributions=distro_list, uname=uname, os_release=os_release, mpirun=mpi, uid=uid,
                         affinity=affinity, boot_id=capture([*WSL, "cat", "/proc/sys/kernel/random/boot_id"]),
                         cpu=capture([*WSL, "lscpu"]), memory=capture([*WSL, "free", "-b"]),
                         env_removed=removed))


def baseline(monitor):
    # Prime the rate counter with an energy-only read. The next power value
    # describes the interval ending at that collection.
    start, initial, _ = monitor.sample()
    t, energy, watt_seconds = start, initial, 0.0
    samples = []
    for _ in range(BASELINE_SAMPLES):
        time.sleep(SAMPLE_INTERVAL)
        next_t, next_energy, power = monitor.sample(include_power=True)
        watt_seconds += power * (next_t - t)
        samples.append(dict(dt_s=next_t - t, delta_j=next_energy - energy, power_w=power))
        t, energy = next_t, next_energy
    measured = (energy - initial) / (t - start)
    reference = watt_seconds / (t - start)
    relative_error = abs(measured - reference) / reference if reference > 0 else None
    result = dict(paths=monitor.paths, joules_per_pwh=JOULES_PER_PWH, elapsed_s=t - start,
                  idle_power_w=measured, power_counter_w=reference, relative_error=relative_error,
                  samples=samples)
    if measured <= 0 or relative_error is None or relative_error > UNIT_TOLERANCE:
        raise EnergyReadError(f"Validação pWh/mW rejeitada: {json.dumps(result, ensure_ascii=False)}")
    return result


class AccuracyMismatch(ValueError):
    pass


def parse_metrics(stdout, dataset, impl, units):
    required = (*ACCURACIES, *INTERNAL[:2]) + (INTERNAL[2:] if impl == "mpi" else ())
    parallel_key = "processes" if impl == "mpi" else "threads"
    if re.findall(rf"(?:^|\s){parallel_key}=([^\s]+)", stdout) != [str(units)]:
        raise ValueError(f"Saída não confirma {parallel_key}={units}")
    metrics = {}
    for key, value in re.findall(r"(?:^|\s)([a-z_]+)=([^\s]+)", stdout):
        if key in required:
            number = float(value)
            if key in metrics or not math.isfinite(number) or number < 0 or (key in ACCURACIES and number > 1):
                raise ValueError(f"Métrica inválida ou duplicada: {key}={value}")
            metrics[key] = number
    if set(required) - metrics.keys():
        raise ValueError("Métricas ausentes: " + ", ".join(sorted(set(required) - metrics.keys())))
    actual = tuple(metrics[key] for key in ACCURACIES)
    if actual != REFERENCE[dataset]:
        raise AccuracyMismatch(f"Acurácia divergente: treino/teste {actual}, referência {REFERENCE[dataset]}")
    return metrics


def cover_memory_guard(units):
    # Same Covertype LP64 budget and cgroup-v2 memory accounting as the definitive runner.
    memory_probe = """
from pathlib import Path
available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                 if line.startswith('MemAvailable:'))
mount = Path('/sys/fs/cgroup')
for line in Path('/proc/self/cgroup').read_text().splitlines():
    if line.startswith('0::/'):
        current = mount / line.removeprefix('0::/')
        for group in (current, *(parent for parent in current.parents if parent.is_relative_to(mount))):
            limit, usage = group / 'memory.max', group / 'memory.current'
            if limit.is_file() and usage.is_file() and (ceiling := limit.read_text().strip()) != 'max':
                available = min(available, max(0, int(ceiling) - int(usage.read_text())))
print(available)
"""
    available = int(capture([*WSL, "python3", "-c", memory_probe]))
    n, features, trees = 581012, 54, 50
    test = math.ceil(n * 0.2)
    train = n - test
    matrix = n * features * 8
    replicated = units * (matrix + train * 4) + matrix + (n + test) * 4
    forest = trees * (1 << (2 * train - 2).bit_length()) * 32
    budget = replicated + forest + units * (75 + 32 + 32) * 1024**2 + 1024**3
    if available < budget:
        raise ValueError(f"Covertype MPI: {available} bytes disponíveis no WSL, {budget} necessários")


def stop_scope(scope):
    try:
        capture([*WSL, "env", "LC_ALL=C", "systemctl", "--user", "stop", scope], timeout=20)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        if "not loaded" not in str(exc):
            return str(exc)
    return ""


def measured_launch(argv, timeout, monitor, stdout, stderr):
    start, initial, _ = monitor.sample()
    deadline = start + timeout + 15
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                          creationflags=CREATE_PROCESS_GROUP) as proc:
        try:
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                try:
                    code = proc.wait(timeout=min(SAMPLE_INTERVAL, remaining))
                except subprocess.TimeoutExpired:
                    monitor.sample()
                else:
                    break
            if code:
                return code, {}
            end, final, _ = monitor.sample()
        except (KeyboardInterrupt, EnergyReadError, subprocess.TimeoutExpired):
            # The caller stops the Linux scope after Popen releases its handles.
            proc.kill()
            raise
    dt, joules = end - start, final - initial
    if dt <= 0 or joules <= 0:
        raise EnergyReadError(f"Janela RAPL sem incremento positivo: {joules} J em {dt} s")
    return code, dict(windows_wall_s=dt, cpu_j=joules, avg_power_w=joules / dt, edp_j_s=joules * dt)


def execute(output, row, spec, session, monitor, idle, env_removed):
    attempt = uuid4().hex
    folder = output / "logs" / f"{row['id']}-{attempt}"
    folder.mkdir()
    scope = f"rf-energy-{attempt}.scope"
    command = spec["commands"][f"{row['implementation']}/{row['units']}"]
    clean_env = [token for name in env_removed for token in ("-u", name)]
    overrides = [f"{key}={value}" for key, value in command["env"].items()]
    argv = [*WSL, "systemd-run", "--user", "--scope", "--quiet", "--unit", scope,
            "timeout", "--kill-after=5s", f"{spec['timeout']}s", "env", *clean_env,
            *overrides, *command["argv"]]
    record = dict(row, attempt=attempt, session=session, started_at=now(), status="started",
                  log=(folder / "attempt.json").relative_to(output).as_posix(), argv=argv, scope=scope,
                  idle_power_w=idle)
    write_json(folder / "attempt.json", record)
    print(f"{row['id']} ({row['units']} unidades)", flush=True)
    launched = False
    try:
        if row["dataset"] == "covtype" and row["implementation"] == "mpi":
            cover_memory_guard(row["units"])
        if row["kind"] == "run":
            time.sleep(spec["pause"])
        with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
            launched = True
            code, metrics = measured_launch(argv, spec["timeout"], monitor, stdout, stderr)
        record["returncode"] = code
        if code == 0:
            stdout = (folder / "stdout.log").read_text(encoding="utf-8", errors="replace")
            record.update(metrics, dynamic_j=max(0.0, metrics["cpu_j"] - idle * metrics["windows_wall_s"]))
            record.update(parse_metrics(stdout, row["dataset"], row["implementation"], row["units"]))
            record["status"] = "ok"
        else:
            stderr = (folder / "stderr.log").read_text(encoding="utf-8", errors="replace")
            status = "mpi_startup_error" if row["implementation"] == "mpi" and MPI_STARTUP.search(stderr) else "failed"
            record["status"] = "timeout" if code == 124 else status
            record["detail"] = f"WSL retornou {code}. Consulte stderr.log."
    except KeyboardInterrupt:
        record.update(status="interrupted", detail="Interrompido pelo operador")
    except subprocess.TimeoutExpired as exc:
        record.update(status="timeout", detail=str(exc))
    except EnergyReadError as exc:
        record.update(status="sensor_error", detail=str(exc))
    except AccuracyMismatch as exc:
        record.update(status="accuracy_mismatch", detail=str(exc))
    except ValueError as exc:
        record.update(status="invalid_output" if launched else "memory_guard", detail=str(exc))
    except (OSError, RuntimeError) as exc:
        record.update(status="launch_error", detail=str(exc))
    finally:
        if launched and record["status"] != "ok" and record.get("returncode") != 0:
            record["scope_cleanup_error"] = stop_scope(scope)
        write_json(folder / "attempt.json", record)
    return record


@contextmanager
def campaign_lock():
    RESULTS.mkdir(exist_ok=True)
    if RESULTS.resolve().parent != ROOT or RESULTS.is_symlink():
        raise ValueError(f"Diretório de resultados redirecionado: {RESULTS}")
    with (RESULTS / ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Já há uma campanha energética ativa neste workspace") from exc
        yield


def load_attempts(output, rows):
    planned = {row["id"]: row for row in rows}
    records = []
    for path in (output / "logs").glob("*/attempt.json"):
        attempt = read_json(path)
        row = planned.get(attempt["id"])
        if row is None or any(attempt[key] != value for key, value in row.items()):
            raise ValueError(f"Tentativa diverge do plano: {path}")
        if attempt["status"] == "started" or attempt.get("scope_cleanup_error"):
            error = stop_scope(attempt["scope"])
            if error:
                raise RuntimeError(f"Não foi possível limpar o escopo da tentativa {path}: {error}")
            if attempt["status"] == "started":
                attempt.update(status="abandoned", detail="Sessão anterior terminou sem concluir a tentativa")
            attempt["scope_cleanup_error"] = ""
            write_json(path, attempt)
        records.append(attempt)
    return sorted(records, key=lambda row: (row["started_at"], row["attempt"]))


def export_results(output, config, attempts):
    valid = {}
    groups = {}
    for attempt in attempts:
        if attempt["kind"] == "run" and attempt["status"] == "ok":
            if attempt["id"] in valid:
                raise ValueError(f"Medição válida duplicada: {attempt['id']}")
            valid[attempt["id"]] = attempt
            key = attempt["dataset"], attempt["implementation"], attempt["units"]
            groups.setdefault(key, []).append(attempt)
    write_csv(output / "attempts.csv", FIELDS, attempts)
    write_csv(output / "warmups.csv", FIELDS, (row for row in attempts if row["kind"] == "warmup"))
    write_csv(output / "runs.csv", FIELDS, valid.values())
    stats = []
    for dataset, spec in config["datasets"].items():
        for impl in IMPLEMENTATIONS:
            for units in spec["units"]:
                rows = groups.get((dataset, impl, units), [])
                for metric in METRICS:
                    if impl == "openmp" and metric == "distribution_wall_s":
                        continue
                    values = [row[metric] for row in rows]
                    item = dict(dataset=dataset, implementation=impl, units=units, metric=metric,
                                n=len(values), expected=spec["repeats"])
                    if values:
                        mean = statistics.fmean(values)
                        std = statistics.stdev(values) if len(values) > 1 else None
                        item.update(mean=mean, median=statistics.median(values), std=std,
                                    cv=std / mean if std is not None and mean else None,
                                    min=min(values), max=max(values))
                    stats.append(item)
    write_csv(output / "summary.csv", ("dataset", "implementation", "units", "metric", "n", "expected",
                                      "mean", "median", "std", "cv", "min", "max"), stats)
    return valid


def run_campaign(args, config, rows):
    with campaign_lock():
        output = RESULTS / args.campaign
        if output.resolve().parent != RESULTS or output.is_symlink():
            raise ValueError(f"Diretório de campanha redirecionado: {output}")
        manifest = output / "configuration.json"
        if args.resume:
            if read_json(manifest) != config:
                raise ValueError("Plano ou artefatos diferentes. Repita os argumentos da campanha original.")
        else:
            output.mkdir()
            (output / "logs").mkdir()
            (output / "sessions").mkdir()
            write_json(manifest, config)

        with keep_wsl_running() as keeper:
            attempts = load_attempts(output, rows)
            valid = export_results(output, config, attempts)
            scheduled = [row for row in rows if row["kind"] == "run" and row["id"] not in valid]
            if not scheduled:
                print(f"Campanha concluída: {len(valid)} medições válidas em {output}")
                return 0
            session = uuid4().hex
            session_path = output / "sessions" / f"{session}.json"
            details = dict(session=session, started_at=now(), resume=args.resume, baselines={},
                           runner_sha256=digest(Path(__file__)),
                           sensor_sha256=digest(ROOT / "python" / "measure_energy.py"))
            write_json(session_path, details)
            try:
                details["environment"] = environment(config)
                with RaplPackageMonitor() as monitor:
                    for dataset, spec in config["datasets"].items():
                        pending = [row for row in scheduled if row["dataset"] == dataset]
                        if not pending:
                            continue
                        idle = baseline(monitor)
                        details["baselines"][dataset] = dict(idle, measured_at=now())
                        write_json(session_path, details)
                        warmups = [row for row in rows if row["kind"] == "warmup" and row["dataset"] == dataset]
                        for row in [*warmups, *pending]:
                            if keeper.poll() is not None:
                                raise RuntimeError("O processo de manutenção do WSL terminou")
                            result = execute(output, row, spec, session, monitor, idle["idle_power_w"],
                                             details["environment"]["wsl"]["env_removed"])
                            attempts.append(result)
                            valid = export_results(output, config, attempts)
                            if result["status"] != "ok":
                                details.update(status=result["status"], failed_attempt=result["log"])
                                print(f"{result['status']}: {result['detail']} ({output / result['log']})",
                                      file=sys.stderr)
                                return 130 if result["status"] == "interrupted" else 1
                details["status"] = "ok"
            except KeyboardInterrupt:
                details["status"] = "interrupted"
                raise
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                details.update(status="error", detail=str(exc))
                raise
            finally:
                write_json(session_path, dict(details, finished_at=now(), valid_runs=len(valid)))
        print(f"Campanha concluída: {len(valid)} medições válidas em {output}")
        return 0


def main(argv=None):
    args = options(argv)
    try:
        if args.sensor_check:
            with RaplPackageMonitor() as monitor:
                print(json.dumps(baseline(monitor), indent=2, ensure_ascii=False))
            return 0
        config = configuration(args)
        rows = list(plan(config))
        if args.dry_run:
            print(json.dumps(dict(output=str(RESULTS / args.campaign), configuration=config, plan=rows,
                                  runs=sum(row["kind"] == "run" for row in rows),
                                  warmups=sum(row["kind"] == "warmup" for row in rows)),
                             indent=2, ensure_ascii=False))
            return 0
        if sys.platform != "win32":
            raise RuntimeError("Execute a campanha com Python nativo do Windows")
        return run_campaign(args, config, rows)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
