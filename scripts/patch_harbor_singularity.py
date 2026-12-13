#!/usr/bin/env python3
"""Patch Harbor's SingularityEnvironment for aligned, rootless HPC execution on Terminal-Bench 2.1.

Fixes 6 root-cause container & verifier failures observed on rootless multi-core Slurm nodes:
  1. Host network namespace port collisions (`EADDRINUSE` on `torch.distributed` 29500, `nginx` 80/443/8443,
     `grpc`, etc. across 112 concurrent trials):
     -> Per-container isolated network namespace (`unshare -Urn`) + `slirp4netns` NAT (`10.0.2.100`, DNS `10.0.2.3`)
        + Unix domain socket IPC (`/staging/hbexec.sock`) between host Harbor and in-container `_hbexec.py`.
  2. Single-UID userns `chown` `EINVAL` (`dpkg`/`apt-get` failing with `chown to root:adm: Invalid argument` when
     `--ignore-fakeroot-command` skips glibc-locked `faked`):
     -> Raw-syscall `GLIBC_2.2.5`-only `LD_PRELOAD=/.hb_tools/lib/librootless_chown.so` inherited by both `tmux`
        agent shells and `/exec` verifier shells.
  3. Premature `VerifierTimeoutError` at 600s (`query-optimize` 1800s, `mcmc-sampling-stan` 1800s, `fix-ocaml-gc` 3600s)
     + `proc.communicate()` hanging on background daemons (`nginx`, `sshd`, `postgres`, `qemu`) holding `stdout` pipe open:
     -> Raise `_DEFAULT_HTTP_TIMEOUT` from `600` to `7200` (letting Harbor's per-task `verifier.timeout_sec` govern)
        and capture `/exec` output via `TemporaryFile` + `proc.wait()` instead of `PIPE` + `proc.communicate()`.
  4. Archived Debian 11 Bullseye `404 Not Found` (`qemu-alpine-ssh`, `qemu-startup`, `sparql-university`) & slow
     per-trial downloads of `uv` + `Python 3.13` + `pytest`:
     -> Rewrite `bullseye`/`buster` apt sources to `archive.debian.org` (`Check-Valid-Until "false"`), pre-seed
        static musl `uv`/`uvx` (`0.9.5`), and point `UV_PYTHON_INSTALL_DIR` & `UV_FIND_LINKS` at read-only `/.hb_tools`.
  5. 256-core `RLIMIT_NOFILE=1024` exhaustion (`nginx: worker_processes auto -> Too many open files`):
     -> Raise `RLIMIT_NOFILE` soft limit to `min(hard, 65536)` inside container `setup_environment()`.
  6. `AddTestsDirError` staging name collision:
     -> Unique per-call staging paths (`up_<hex>_...` / `dl_<hex>_...`) in `upload_*` / `download_*`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

NETNS_LAUNCH_PY = r'''#!/usr/bin/env python3
"""Launch Apptainer inside an isolated rootless user+net namespace with slirp4netns NAT."""

import ctypes
import os
import select
import signal
import subprocess
import sys

def _set_pdeathsig() -> None:
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)
    except Exception:
        pass


def _isolate_container_cpus_and_nice() -> None:
    """Reserve the first 12 physical cores (6 for Slot 0 SGLang + 6 for Slot 1 SGLang)
    exclusively for GPU serving daemons when >=20 physical cores are available, and run
    container workloads at nice=15 so heavy OpenMP/build jobs never starve LLM schedulers.

    When HARBOR_VERIFIER_NICE0=1, keep the container supervisor (`_hbexec.py`) at nice=0
    so it can launch agent shells (`tmux` + non-verifier `/exec`) at nice=15 while running
    verifier `/exec` microbenchmarks at nice=0 (unprivileged Linux cannot lower nice 15->0).

    When HARBOR_CPU_PREPINNED=1 (driver already pinned Harbor to disjoint cores via
    compute_harbor_driver_cpus), skip the legacy ordered_keys[12:] re-slice so pre-pinned
    cores are not silently discarded.
    """
    if str(os.environ.get("HARBOR_VERIFIER_NICE0") or "").strip() != "1":
        try:
            os.nice(15)
        except Exception:
            pass
    if os.environ.get("HARBOR_CPU_PREPINNED") == "1":
        return
    try:
        allowed = sorted(os.sched_getaffinity(0))
        groups = {}
        for c in allowed:
            sib_p = f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"
            key = c
            try:
                raw = open(sib_p, encoding="utf-8").read().strip()
                parts = []
                for tok in raw.split(","):
                    if "-" in tok:
                        a, b = tok.split("-", 1)
                        parts.extend(range(int(a), int(b) + 1))
                    else:
                        parts.append(int(tok))
                if parts:
                    key = min(parts)
            except Exception:
                pass
            groups.setdefault(key, []).append(c)
        # Prefer reserving multi-sibling full physical cores for LLM serving first
        ordered_keys = sorted(groups.keys(), key=lambda k: (-len(groups[k]), k))
        if len(ordered_keys) >= 20:
            container_cpus = {c for k in ordered_keys[12:] for c in groups[k]}
            if len(container_cpus) >= 8:
                os.sched_setaffinity(0, container_cpus)
    except Exception:
        pass


def main() -> int:
    # Die immediately if parent Harbor process dies (prevents leaked orphan containers on run abort)
    orig_ppid = os.getppid()
    _set_pdeathsig()
    if orig_ppid == 1 or os.getppid() != orig_ppid:
        return 1
    _isolate_container_cpus_and_nice()
    for _k in (
        "HARBOR_CONCURRENCY",
        "HARBOR_CONTAINER_OMP_THREADS",
        "HARBOR_CPU_PREPINNED",
        "HARBOR_VERIFIER_NICE0",
    ):
        _v = os.environ.get(_k)
        if _v:
            os.environ.setdefault(f"APPTAINERENV_{_k}", _v)
    cmd = sys.argv[1:]
    slirp_bin = "/tmp/pdw/hb-tools/bin/slirp4netns"
    if not (os.path.isfile(slirp_bin) and os.access(slirp_bin, os.X_OK) and os.path.exists("/dev/net/tun")):
        os.execvp(cmd[0], cmd)

    r_ns, w_ns = os.pipe()
    r_go, w_go = os.pipe()
    r_rdy, w_rdy = os.pipe()
    r_exit, w_exit = os.pipe()

    sh_boot = (
        f"ip link set lo up; echo OK >&{w_ns}; exec {w_ns}>&-; "
        f"read -u {r_go} _x || true; exec {r_go}<&-; "
        f'exec "$@"'
    )
    unshare_proc = subprocess.Popen(
        ["unshare", "-Urn", "bash", "-c", sh_boot, "--", *cmd],
        pass_fds=(w_ns, r_go, w_exit),
        start_new_session=True,
        preexec_fn=_set_pdeathsig,
    )
    os.close(w_ns)
    os.close(r_go)
    os.close(w_exit)

    try:
        rlist, _, _ = select.select([r_ns], [], [], 10.0)
        if rlist:
            os.read(r_ns, 16)
    finally:
        try:
            os.close(r_ns)
        except OSError:
            pass

    slirp_proc = subprocess.Popen(
        [
            slirp_bin,
            f"--userns-path=/proc/{unshare_proc.pid}/ns/user",
            "--configure",
            "--mtu=65520",
            "--disable-host-loopback",
            "--exit-fd",
            str(r_exit),
            "--ready-fd",
            str(w_rdy),
            str(unshare_proc.pid),
            "tap0",
        ],
        pass_fds=(r_exit, w_rdy),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        preexec_fn=_set_pdeathsig,
    )
    os.close(r_exit)
    os.close(w_rdy)

    def _cleanup(_sig=None, _frm=None) -> None:
        for p in (unshare_proc, slirp_proc):
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    try:
                        p.terminate()
                    except Exception:
                        pass

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    try:
        rlist, _, _ = select.select([r_rdy], [], [], 10.0)
        if rlist:
            os.read(r_rdy, 16)
    except Exception:
        pass
    finally:
        try:
            os.close(r_rdy)
        except OSError:
            pass

    try:
        os.write(w_go, b"GO\n")
    except OSError:
        pass
    finally:
        try:
            os.close(w_go)
        except OSError:
            pass

    try:
        rc = unshare_proc.wait()
    finally:
        for p in (slirp_proc, unshare_proc):
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=2)
                except Exception:
                    pass
    return rc

if __name__ == "__main__":
    sys.exit(main())
'''

STDLIB_SERVER_PY = r'''#!/usr/bin/env python3
"""Zero-dependency stdlib Unix/TCP HTTP server replacement for Harbor Singularity server.py."""

import argparse
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import resource
import shutil
import signal
import socketserver
import subprocess
import tempfile
import threading
import time


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _raise_nofile() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, 65536) if hard != resource.RLIM_INFINITY else 65536
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass


def _resolve_default_omp_threads() -> str:
    explicit = str(os.environ.get("HARBOR_CONTAINER_OMP_THREADS") or "").strip()
    if explicit:
        return explicit
    try:
        conc = int(os.environ.get("HARBOR_CONCURRENCY", "0") or 0)
    except (TypeError, ValueError):
        conc = 0
    prepinned = str(os.environ.get("HARBOR_CPU_PREPINNED") or "").strip() == "1"
    if conc >= 64:
        return "1"
    if conc >= 32 or (prepinned and conc >= 24):
        return "2"
    return "4"


def _verifier_nice0_enabled() -> bool:
    return str(os.environ.get("HARBOR_VERIFIER_NICE0") or "").strip() == "1"


def _apply_agent_nice() -> None:
    try:
        cur = os.nice(0)
        if cur < 15:
            os.nice(15 - cur)
    except Exception:
        pass


_NON_VERIFIER_CMD_PREFIXES = (
    "tmux ",
    "/usr/local/bin/tmux ",
    "mkdir -p ",
    "cp -r /staging/",
    "cp /staging/",
    "rm -rf /staging/",
    "cat /logs/verifier/",
    "test -",
    "stat ",
)


def _is_verifier_exec(command: str, req_env: dict | None = None) -> bool:
    """Return True if an `/exec` call is a Harbor verifier test run (not agent/tmux/staging)."""
    if isinstance(req_env, dict) and "_HB_VERIFIER_PHASE" in req_env:
        return str(req_env.get("_HB_VERIFIER_PHASE") or "").strip() == "1"
    cmd = str(command or "").strip()
    if not cmd or cmd.startswith(_NON_VERIFIER_CMD_PREFIXES):
        return False
    if "/tests/test.sh" in cmd or "/logs/verifier/test-stdout" in cmd:
        return True
    if "pytest" in cmd and "/tests" in cmd:
        return True
    return False


def _fix_archived_debian_apt() -> None:
    apt_files = ["/etc/apt/sources.list", *sorted(glob.glob("/etc/apt/sources.list.d/*.list"))]
    needs_archive = False
    for af in apt_files:
        if not os.path.isfile(af):
            continue
        try:
            txt = open(af, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        if ("bullseye" in txt or "buster" in txt) and "archive.debian.org" not in txt:
            needs_archive = True
            new_lines = []
            for ln in txt.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    new_lines.append(ln)
                    continue
                if "bullseye-updates" in s or "buster-updates" in s or "bullseye-backports" in s or "buster-backports" in s:
                    continue
                ln2 = (
                    ln.replace("http://deb.debian.org/debian-security", "http://archive.debian.org/debian-security")
                    .replace("https://deb.debian.org/debian-security", "http://archive.debian.org/debian-security")
                    .replace("http://security.debian.org/debian-security", "http://archive.debian.org/debian-security")
                    .replace("http://security.debian.org", "http://archive.debian.org/debian-security")
                    .replace("http://deb.debian.org/debian", "http://archive.debian.org/debian")
                    .replace("https://deb.debian.org/debian", "http://archive.debian.org/debian")
                )
                new_lines.append(ln2)
            try:
                with open(af, "w", encoding="utf-8") as wf:
                    wf.write("\n".join(new_lines) + "\n")
            except Exception:
                pass
    try:
        with open("/etc/apt/apt.conf.d/99sandbox-root", "w", encoding="utf-8") as f:
            f.write('APT::Sandbox::User "root";\n')
            if needs_archive:
                f.write('Acquire::Check-Valid-Until "false";\n')
    except Exception:
        pass


def setup_environment(workdir: str) -> None:
    _raise_nofile()
    for d in [
        workdir,
        "/tmp",
        "/var/tmp",
        "/tmp/.runtime-tmux",
        "/root",
        "/root/.cache",
        "/root/.local/bin",
        "/home",
        "/usr/local/bin",
        "/etc/apt/apt.conf.d",
        "/etc/dpkg/dpkg.cfg.d",
        "/etc/profile.d",
        "/logs",
        "/logs/agent",
        "/logs/verifier",
        "/logs/artifacts",
    ]:
        try:
            os.makedirs(d, exist_ok=True)
        except Exception:
            pass

    _fix_archived_debian_apt()

    try:
        with open("/etc/dpkg/dpkg.cfg.d/99singularity", "w", encoding="utf-8") as f:
            f.write("force-overwrite\nforce-overwrite-dir\nforce-unsafe-io\n")
    except Exception:
        pass

    sudo_path = "/usr/local/bin/sudo"
    try:
        with open(sudo_path, "w", encoding="utf-8") as f:
            f.write(
                "#!/bin/bash\n"
                "while [[ $# -gt 0 ]]; do\n"
                "  case \"$1\" in\n"
                "    -u|-g) shift 2 ;;\n"
                "    -E|-H|-n|-S|-i|-s) shift ;;\n"
                "    --) shift; break ;;\n"
                "    -*) shift ;;\n"
                "    *) break ;;\n"
                "  esac\n"
                "done\n"
                "exec \"$@\"\n"
            )
        os.chmod(sudo_path, 0o755)
    except Exception:
        pass

    # Populate /etc/hosts and /etc/resolv.conf inside writable fuse-overlayfs upperdir
    try:
        hosts_p = "/etc/hosts"
        if os.path.islink(hosts_p):
            os.unlink(hosts_p)
        with open(hosts_p, "w", encoding="utf-8") as f:
            f.write("127.0.0.1 localhost\n::1 localhost ip6-localhost\n")
        res_p = "/etc/resolv.conf"
        if os.path.islink(res_p):
            os.unlink(res_p)
        if os.path.exists("/sys/class/net/tap0"):
            with open(res_p, "w", encoding="utf-8") as f:
                f.write("nameserver 10.0.2.3\noptions timeout:2 attempts:2\n")
        elif os.path.isfile("/staging/host_resolv.conf"):
            shutil.copyfile("/staging/host_resolv.conf", res_p)
    except Exception:
        pass

    # Pre-seed static musl tmux + uv/uvx + offline Python/wheelhouse env
    os.environ["PATH"] = "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:" + os.environ.get("PATH", "")
    if shutil.which("tmux") is None and os.path.isfile("/.hb_tools/bin/tmux"):
        try:
            shutil.copy2("/.hb_tools/bin/tmux", "/usr/local/bin/tmux")
            os.chmod("/usr/local/bin/tmux", 0o755)
        except Exception:
            pass

    for tool_nm in ("uv", "uvx"):
        src_t = f"/.hb_tools/bin/{tool_nm}"
        if os.path.isfile(src_t):
            for dst_t in (f"/root/.local/bin/{tool_nm}", f"/usr/local/bin/{tool_nm}"):
                try:
                    if not os.path.exists(dst_t):
                        shutil.copy2(src_t, dst_t)
                        os.chmod(dst_t, 0o755)
                except Exception:
                    pass
    try:
        env_sh = "/root/.local/bin/env"
        if not os.path.exists(env_sh):
            with open(env_sh, "w", encoding="utf-8") as f:
                f.write('#!/bin/sh\nexport PATH="/root/.local/bin:$PATH"\n')
            os.chmod(env_sh, 0o755)
    except Exception:
        pass

    chown_so = "/.hb_tools/lib/librootless_chown.so"
    if os.path.isfile(chown_so):
        os.environ["LD_PRELOAD"] = chown_so
    if os.path.isdir("/.hb_tools/uv-python"):
        os.environ.setdefault("UV_PYTHON_INSTALL_DIR", "/.hb_tools/uv-python")
    if os.path.isdir("/.hb_tools/wheelhouse"):
        os.environ.setdefault("UV_FIND_LINKS", "/.hb_tools/wheelhouse")
        os.environ.setdefault("PIP_FIND_LINKS", "/.hb_tools/wheelhouse")

    default_omp = _resolve_default_omp_threads()
    for omp_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(omp_k, default_omp)

    shell_exports = [
        'export TAR_OPTIONS="--no-same-owner"',
        f'export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-{default_omp}}}"',
        f'export MKL_NUM_THREADS="${{MKL_NUM_THREADS:-{default_omp}}}"',
        f'export OPENBLAS_NUM_THREADS="${{OPENBLAS_NUM_THREADS:-{default_omp}}}"',
        f'export NUMEXPR_NUM_THREADS="${{NUMEXPR_NUM_THREADS:-{default_omp}}}"',
        'export PATH="/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"',
    ]
    if os.path.isfile(chown_so):
        shell_exports.append(f'export LD_PRELOAD="{chown_so}"')
    if os.path.isdir("/.hb_tools/uv-python"):
        shell_exports.append('export UV_PYTHON_INSTALL_DIR="/.hb_tools/uv-python"')
    if os.path.isdir("/.hb_tools/wheelhouse"):
        shell_exports.append('export UV_FIND_LINKS="/.hb_tools/wheelhouse"')
        shell_exports.append('export PIP_FIND_LINKS="/.hb_tools/wheelhouse"')

    for sh_path in ["/etc/profile.d/99hb_rootless.sh", "/root/.bashrc"]:
        try:
            with open(sh_path, "a", encoding="utf-8") as f:
                f.write("\n" + "\n".join(shell_exports) + "\n")
        except Exception:
            pass

    os.environ["SINGULARITY_WORKDIR"] = workdir
    os.environ["TAR_OPTIONS"] = "--no-same-owner"
    os.environ.setdefault("TMUX_TMPDIR", "/tmp/.runtime-tmux")
    tmux_path = shutil.which("tmux") or "/usr/local/bin/tmux"
    if os.path.exists(tmux_path):
        try:
            subprocess.run(
                [tmux_path, "-S", "/tmp/.runtime-tmux/default", "start-server"],
                capture_output=True,
                timeout=5,
                env=os.environ.copy(),
                preexec_fn=_apply_agent_nice if _verifier_nice0_enabled() else None,
            )
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self) -> str:
        return "uds"

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/shutdown":
            self._send_json(200, {"message": "Shutdown initiated"})

            def _bye() -> None:
                time.sleep(0.05)
                os.kill(os.getpid(), signal.SIGTERM)

            threading.Thread(target=_bye, daemon=True).start()
            return

        if self.path != "/exec":
            self._send_json(404, {"error": "not found"})
            return

        req = json.loads(raw.decode("utf-8"))
        command = req["command"]
        req_env = req.get("env") if isinstance(req.get("env"), dict) else None
        is_verifier = _is_verifier_exec(command, req_env)
        cwd = req.get("cwd") or os.environ.get("SINGULARITY_WORKDIR", "/app")
        if not os.path.isdir(cwd):
            cwd = "/"
        env = os.environ.copy()
        env["PATH"] = "/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:" + env.get("PATH", "")
        env.setdefault("HOME", "/root")
        env.setdefault("TMUX_TMPDIR", "/tmp/.runtime-tmux")
        env.setdefault("TAR_OPTIONS", "--no-same-owner")
        default_omp = _resolve_default_omp_threads()
        for omp_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(omp_k, default_omp)
        if req_env:
            for k, v in req_env.items():
                ks = str(k)
                if ks == "_HB_VERIFIER_PHASE":
                    continue
                env[ks] = str(v)

        timeout_sec = req.get("timeout_sec")
        shell_bin = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
        child_preexec = _apply_agent_nice if (_verifier_nice0_enabled() and not is_verifier) else None
        # Capture stdout/stderr in an unlinked file instead of a pipe so background daemons
        # spawned inside `command` (`nginx`, `sshd`, `postgres`, `qemu`) cannot hold EOF open
        # and hang `proc.communicate()` after `command` itself has exited!
        with tempfile.TemporaryFile(mode="w+b") as out_f:
            proc = subprocess.Popen(
                command,
                shell=True,
                executable=shell_bin,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=True,
                preexec_fn=child_preexec,
            )
            try:
                rc = proc.wait(timeout=float(timeout_sec) if timeout_sec is not None else None)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    proc.wait()
                rc = 124
            out_f.flush()
            out_f.seek(0)
            stdout = out_f.read().decode("utf-8", errors="replace")

        actual_output = stdout.strip() if stdout else None
        self._send_json(200, {"stdout": actual_output, "stderr": None, "return_code": rc})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--uds", type=str, default="")
    ap.add_argument("--workdir", type=str, default="/app")
    args = ap.parse_args()

    setup_environment(args.workdir)
    if args.uds:
        try:
            os.unlink(args.uds)
        except FileNotFoundError:
            pass
        srv = ThreadingUnixHTTPServer(args.uds, Handler)
        os.chmod(args.uds, 0o600)
        desc = f"unix:{args.uds}"
    else:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        desc = f"127.0.0.1:{args.port}"

    def _sigterm(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sigterm)
    print(f"[stdlib-hbexec] Listening on {desc} workdir={args.workdir}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
'''

FAST_BOOTSTRAP_SH = r'''#!/bin/sh
set -e
WORKDIR="${1:-/app}"
shift || true

export PATH="/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
export HOME="${HOME:-/root}"
export TMUX_TMPDIR="${TMUX_TMPDIR:-/tmp/.runtime-tmux}"
mkdir -p "$HOME" "$TMUX_TMPDIR" /tmp /var/tmp /logs/agent /logs/verifier /logs/artifacts 2>/dev/null || true

for f in "$HOME/.bashrc" "$HOME/.bash_profile"; do
  [ -f "$f" ] || touch "$f" 2>/dev/null || true
  grep -q 'TMUX_TMPDIR' "$f" 2>/dev/null || echo "export TMUX_TMPDIR=$TMUX_TMPDIR" >> "$f" 2>/dev/null || true
done

# Prefer container Python 3 (>=3.8) or fall back to read-only /.hb_tools standalone Python 3.12
PY_BIN=""
for cand in /.hb_tools/python/bin/python3 /usr/bin/python3 /usr/local/bin/python3 "$(command -v python3 2>/dev/null || true)" /opt/conda/bin/python3; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    PY_BIN="$cand"
    break
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "[bootstrap] FATAL: no python3 found in container or /.hb_tools" >&2
  exit 1
fi

if [ -f "/staging/setup.sh" ]; then
  . "/staging/setup.sh"
fi

exec "$PY_BIN" "$@"
'''


def patch_harbor(site_dir: Path) -> None:
    sing_dir = site_dir / "harbor" / "environments" / "singularity"
    assert sing_dir.is_dir(), f"Not found: {sing_dir}"

    (sing_dir / "server.py").write_text(STDLIB_SERVER_PY)
    bs = sing_dir / "bootstrap.sh"
    bs.write_text(FAST_BOOTSTRAP_SH)
    bs.chmod(0o755)
    nl = sing_dir / "netns_launch.py"
    nl.write_text(NETNS_LAUNCH_PY)
    nl.chmod(0o755)

    sing_py = sing_dir / "singularity.py"
    orig_bak = sing_dir / "singularity.py.orig"
    if not orig_bak.exists():
        orig_bak.write_text(sing_py.read_text())
    src = orig_bak.read_text()

    # 1. Short staging path (for UDS <= 108 bytes) + isolated netns + slirp4netns + UDS IPC
    staging_anchor = '        self._staging_dir = Path(tempfile.mkdtemp(prefix="singularity_staging_"))'
    assert staging_anchor in src, "Expected staging_anchor not found"
    src = src.replace(
        staging_anchor,
        '        Path("/tmp/pdw/tmp").mkdir(parents=True, exist_ok=True)\n'
        '        self._staging_dir = Path(tempfile.mkdtemp(prefix="st_", dir="/tmp/pdw/tmp"))',
        1,
    )

    target_block = '''            bootstrap_cmd = [
                "bash",
                "-c",
                'exec /staging/bootstrap.sh "$@"',
                "bash",
                self._workdir,
                "/staging/_hbexec.py",
                "--port",
                str(self._server_port),
                "--workdir",
                self._workdir,
            ]
            cmd = [
                "singularity",
                "exec",
                *no_mount_args,
                "--pwd",
                self._workdir,
                "--writable-tmpfs",
                "--fakeroot",
                "--containall",
                "--pid",
                *bind_mounts,
                str(self._sif_path),
                *bootstrap_cmd,
            ]'''
    assert target_block in src, "Expected bootstrap_cmd+cmd block not found in singularity.py"

    replacement_block = r'''            try:
                resolv_lines = [
                    x + "\n"
                    for x in Path("/etc/resolv.conf").read_text().splitlines()
                    if x.strip().startswith("nameserver ")
                ]
                (self._staging_dir / "host_resolv.conf").write_text(
                    "".join(resolv_lines) + "options timeout:2 attempts:2\n"
                )
            except Exception:
                pass

            self._uds_path = self._staging_dir / "hbexec.sock"
            self._uds_path.unlink(missing_ok=True)
            netns_src = Path(__file__).parent / "netns_launch.py"

            trial_sandbox_root = self._image_cache_dir / "sandboxes"
            trial_sandbox_root.mkdir(parents=True, exist_ok=True)
            prev_tdir = getattr(self, "_trial_sandbox_dir", None)
            if prev_tdir and Path(prev_tdir).exists():
                subprocess.run(["chmod", "-R", "u+rwX", str(prev_tdir)], capture_output=True, timeout=60)
                subprocess.run(["rm", "-rf", "--one-file-system", str(prev_tdir)], capture_output=True, timeout=60)
            self._trial_sandbox_dir = Path(
                tempfile.mkdtemp(prefix=f"tb_ovl_{self._sif_path.stem[:24]}_", dir=str(trial_sandbox_root))
            )

            hb_tools = Path("/tmp/pdw/hb-tools")
            if hb_tools.is_dir():
                bind_mounts.extend(["-B", f"{hb_tools}:/.hb_tools:ro"])

            bootstrap_cmd = [
                "bash",
                "-c",
                'exec /staging/bootstrap.sh "$@"',
                "bash",
                self._workdir,
                "/staging/_hbexec.py",
                "--uds",
                "/staging/hbexec.sock",
                "--workdir",
                self._workdir,
            ]
            use_netns = (hb_tools / "bin" / "slirp4netns").is_file() and Path("/dev/net/tun").exists()
            apptainer_flags = [
                "apptainer",
                "--silent",
                "exec",
                "--containall",
                "--no-home",
                "--cleanenv",
                *([] if use_netns else ["--fakeroot", "--ignore-fakeroot-command"]),
                "--no-mount",
                "tmp,hostfs,bind-paths",
                "--no-nv",
                "--pid",
                "--overlay",
                str(self._trial_sandbox_dir),
                "--pwd",
                self._workdir,
                *bind_mounts,
                str(self._sif_path),
                *bootstrap_cmd,
            ]
            cmd = [sys.executable, str(netns_src), *apptainer_flags] if use_netns else apptainer_flags'''

    src = src.replace(target_block, replacement_block, 1)

    # 1b. Switch httpx.AsyncClient from localhost TCP port to Unix Domain Socket `/staging/hbexec.sock`
    http_init_anchor = '''            self._http_client = httpx.AsyncClient(timeout=30.0)
            server_ready = False

            for i in range(60):
                try:
                    response = await self._http_client.get(
                        f"http://localhost:{self._server_port}/health"
                    )'''
    assert http_init_anchor in src, "Expected http_init_anchor not found"
    http_init_repl = '''            self._http_client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=str(self._uds_path)),
                base_url="http://hbexec",
                timeout=30.0,
            )
            server_ready = False

            for i in range(240):
                try:
                    if self._uds_path.exists():
                        response = await self._http_client.get("http://hbexec/health")
                    else:
                        response = None
                    if response is None:
                        raise httpx.ConnectError("UDS not created yet")'''
    src = src.replace(http_init_anchor, http_init_repl, 1)
    src = src.replace("                await asyncio.sleep(1)", "                await asyncio.sleep(0.5)", 1)

    # 1c. Switch `/exec` POST URL + raise `_DEFAULT_HTTP_TIMEOUT` from 600s to 7200s!
    exec_anchor = '''            _DEFAULT_HTTP_TIMEOUT = 600
            http_timeout = (
                (timeout_sec + 10) if timeout_sec is not None else _DEFAULT_HTTP_TIMEOUT
            )

            response = await self._http_client.post(
                f"http://localhost:{self._server_port}/exec",'''
    assert exec_anchor in src, "Expected exec_anchor not found"
    exec_repl = '''            _DEFAULT_HTTP_TIMEOUT = 7200
            http_timeout = (
                (timeout_sec + 30) if timeout_sec is not None else _DEFAULT_HTTP_TIMEOUT
            )

            response = await self._http_client.post(
                "http://hbexec/exec",'''
    src = src.replace(exec_anchor, exec_repl, 1)

    # 2. Clean up `_trial_sandbox_dir` in `stop()` (anchored with `if delete:` so we never hit an earlier helper)
    stop_anchor = '''        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)

        if delete:'''
    assert stop_anchor in src, "Expected stop_anchor (inside stop()) not found in singularity.py"
    stop_repl = '''        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)

        tdir = getattr(self, "_trial_sandbox_dir", None)
        if tdir and Path(tdir).exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(tdir)], capture_output=True, timeout=120)
            subprocess.run(["rm", "-rf", "--one-file-system", str(tdir)], capture_output=True, timeout=120)
            self._trial_sandbox_dir = None

        if delete:'''
    src = src.replace(stop_anchor, stop_repl, 1)

    # 3. Skip `su ...` wrapper in `exec()`
    su_anchor = '''        resolved_user = self._resolve_user(user)
        if resolved_user is not None:
            if isinstance(resolved_user, int):
                user_arg = f"$(getent passwd {resolved_user} | cut -d: -f1)"
            else:
                user_arg = shlex.quote(str(resolved_user))
            command = f"su {user_arg} -s /bin/bash -c {shlex.quote(command)}"'''
    assert su_anchor in src, "Expected su_anchor not found in singularity.py"
    src = src.replace(
        su_anchor,
        "        # Already uid=0 inside root-mapped Apptainer namespace; skip `su` (forbids setgroups EPERM).\n        _ = user",
        1,
    )

    # 4. Unique staging names in `upload_dir` to eliminate `AddTestsDirError`
    up_dir_anchor = '''        staging_subdir = self._staging / source.name
        if staging_subdir.exists():
            shutil.rmtree(staging_subdir)
        shutil.copytree(source, staging_subdir)

        await self.exec(f"mkdir -p {shlex.quote(target_dir)}")
        result = await self.exec(
            f"cp -r /staging/{shlex.quote(source.name)}/. {shlex.quote(target_dir)}/"
        )
        if result.return_code != 0:
            result = await self.exec(
                f"cp -r {shlex.quote('/staging/' + source.name)} {shlex.quote(target_dir)}"
            )'''
    assert up_dir_anchor in src, "Expected up_dir_anchor not found in singularity.py"
    up_dir_repl = '''        up_name = f"up_{os.urandom(4).hex()}_{source.name}"
        staging_subdir = self._staging / up_name
        shutil.copytree(source, staging_subdir)

        await self.exec(f"mkdir -p {shlex.quote(target_dir)}")
        result = await self.exec(
            f"cp -r /staging/{shlex.quote(up_name)}/. {shlex.quote(target_dir)}/"
        )
        if result.return_code != 0:
            result = await self.exec(
                f"cp -r {shlex.quote('/staging/' + up_name)} {shlex.quote(target_dir)}"
            )'''
    src = src.replace(up_dir_anchor, up_dir_repl, 1)

    # 5. Raise memory limit floor to 24 GiB and reduce `/proc` scan overhead under 112-way concurrency
    wd_anchor = '''        base_interval = 3
        fast_interval = 1'''
    assert wd_anchor in src, "Expected wd_anchor not found in singularity.py"
    src = src.replace(
        wd_anchor,
        "        self._memory_limit_bytes = max(int(self._memory_limit_bytes or 0), 24 * 1024**3)\n        base_interval = 15\n        fast_interval = 5",
        1,
    )

    if "_install_singularity_verifier_fairness_hook" not in src:
        src = src.rstrip() + "\n" + SINGULARITY_VERIFIER_FAIRNESS_HOOK_PY.lstrip("\n")

    sing_py.write_text(src)
    patch_verifier(site_dir)
    patch_terminus2(site_dir)
    patch_trial_durability(site_dir)
    print(
        f"[patch_harbor_singularity] Successfully patched {sing_dir} + verifier + terminus_2 + trial_durability "
        f"(netns+slirp4netns+UDS+chown+offline-uvx+7200s-verifier+verifier-fairness+reasoning-summarization+x-session-id+durable-result-mirror)",
        flush=True,
    )


def patch_trial_durability(site_dir: Path) -> None:
    """Mirror each scrubbed Harbor trial result.json atomically to TB21_DURABLE_DIR before TrialEvent.END."""
    trial_py = site_dir / "harbor" / "trial" / "trial.py"
    assert trial_py.is_file(), f"Not found: {trial_py}"
    orig_bak = trial_py.with_name("trial.py.orig")
    if not orig_bak.exists():
        orig_bak.write_text(trial_py.read_text())
    src = orig_bak.read_text()
    anchor = "        self._scrub_jobs_dir()\n        await self._emit(TrialEvent.END)"
    count = src.count(anchor)
    assert count == 1, f"Expected exactly 1 _finalize scrub/emit anchor in {trial_py}, found {count}"
    replacement = (
        "        self._scrub_jobs_dir()\n"
        "        if _durable_root := os.environ.get(\"TB21_DURABLE_DIR\"):\n"
        "            _src_res = self.paths.result_path\n"
        "            _dst_res = Path(_durable_root) / _src_res.parent.name / \"result.json\"\n"
        "            _dst_res.parent.mkdir(parents=True, exist_ok=True)\n"
        "            _tmp_res = _dst_res.with_name(f\".result.{os.getpid()}.tmp\")\n"
        "            _payload = _src_res.read_bytes()\n"
        "            with open(_tmp_res, \"wb\") as _fh:\n"
        "                _fh.write(_payload)\n"
        "                _fh.flush()\n"
        "                os.fsync(_fh.fileno())\n"
        "            _tmp_res.replace(_dst_res)\n"
        "        await self._emit(TrialEvent.END)"
    )
    if "import os\n" not in src:
        src = "import os\n" + src
    src = src.replace(anchor, replacement, 1)
    trial_py.write_text(src)


SINGULARITY_VERIFIER_FAIRNESS_HOOK_PY = r'''

# Fix #9: Host-side cross-process fcntl.flock verifier concurrency slot pool + verifier-phase tag.
# Opt-in via env vars:
#   - HARBOR_MAX_CONCURRENT_VERIFIERS (>0, e.g. 6): bounds concurrent host-wide verifiers across
#     all trials and dual-slot Harbor processes via non-blocking fcntl.flock slot files.
#   - HARBOR_VERIFIER_NICE0=1: server.py runs tagged verifier execs at nice=0 while keeping
#     agent tmux shells & builds at nice=15 so microbenchmark verifiers aren't CPU-starved.
def _install_singularity_verifier_fairness_hook() -> None:
    import asyncio as _asyncio
    import fcntl as _fcntl
    import functools as _functools
    import inspect as _inspect
    import os as _os
    import random as _random
    import sys as _sys

    if globals().get("_HB_VERIFIER_FAIRNESS_HOOK_INSTALLED"):
        return
    globals()["_HB_VERIFIER_FAIRNESS_HOOK_INSTALLED"] = True

    _NON_VERIFIER_PREFIXES = (
        "tmux ",
        "/usr/local/bin/tmux ",
        "mkdir -p ",
        "cp -r /staging/",
        "cp /staging/",
        "rm -rf /staging/",
        "cat /logs/verifier/",
        "test -",
        "stat ",
        "[ -",
    )

    def _in_verifier_context() -> bool:
        for _mname in ("harbor.verifier.verifier", "harbor.verifier"):
            _mod = _sys.modules.get(_mname)
            _var = getattr(_mod, "_HB_VERIFIER_PHASE_VAR", None) if _mod is not None else None
            if _var is not None:
                try:
                    if bool(_var.get()):
                        return True
                except Exception:
                    pass
        return False

    def _is_verifier_command(command: object, in_ctx: bool) -> bool:
        cmd = str(command or "").strip()
        if not cmd or cmd.startswith(_NON_VERIFIER_PREFIXES):
            return False
        if in_ctx:
            return True
        if "/tests/test.sh" in cmd or "/logs/verifier/test-stdout" in cmd:
            return True
        if "pytest" in cmd and "/tests" in cmd:
            return True
        return False

    def _get_max_concurrent_verifiers() -> int:
        raw = str(_os.environ.get("HARBOR_MAX_CONCURRENT_VERIFIERS") or "0").strip()
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    def _get_slot_poll_sec() -> float:
        raw = str(_os.environ.get("HARBOR_VERIFIER_SLOT_POLL_SEC") or "0.05").strip()
        try:
            return max(0.005, min(1.0, float(raw)))
        except ValueError:
            return 0.05

    async def _acquire_verifier_slot(max_slots: int, lock_dir: str) -> tuple[int, int]:
        _os.makedirs(lock_dir, exist_ok=True)
        poll_s = _get_slot_poll_sec()
        open_flags = _os.O_CREAT | _os.O_RDWR | getattr(_os, "O_CLOEXEC", 0)
        start_idx = _random.randrange(max_slots)
        while True:
            for offset in range(max_slots):
                slot_idx = (start_idx + offset) % max_slots
                slot_path = _os.path.join(lock_dir, f"slot_{slot_idx}.lock")
                fd = _os.open(slot_path, open_flags, 0o666)
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    return fd, slot_idx
                except BlockingIOError:
                    _os.close(fd)
                except OSError:
                    _os.close(fd)
                    raise
            await _asyncio.sleep(poll_s)

    def _release_verifier_slot(fd: int | None) -> None:
        if fd is None:
            return
        try:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            _os.close(fd)
        except Exception:
            pass

    globals()["_hb_is_verifier_command"] = _is_verifier_command
    globals()["_hb_acquire_verifier_slot"] = _acquire_verifier_slot
    globals()["_hb_release_verifier_slot"] = _release_verifier_slot

    sing_cls = globals().get("SingularityEnvironment")
    if sing_cls is None:
        return
    orig_exec = getattr(sing_cls, "exec", None)
    if callable(orig_exec) and not getattr(orig_exec, "_hb_verifier_fairness_wrapped", False):
        try:
            _orig_sig = _inspect.signature(orig_exec)
        except (TypeError, ValueError):
            _orig_sig = None

        @_functools.wraps(orig_exec)
        async def _wrapped_exec(self, *args, **kwargs):
            in_ctx = _in_verifier_context()
            bound = None
            command = kwargs.get("command")
            if command is None and args:
                command = args[0]
            if _orig_sig is not None:
                try:
                    bound = _orig_sig.bind(self, *args, **kwargs)
                    command = bound.arguments.get("command", command)
                except TypeError:
                    bound = None

            if not _is_verifier_command(command, in_ctx):
                return await orig_exec(self, *args, **kwargs)

            call_args = args
            call_kwargs = kwargs
            if bound is not None and "env" in _orig_sig.parameters:
                existing_env = bound.arguments.get("env")
                merged_env = dict(existing_env) if isinstance(existing_env, dict) else {}
                merged_env.setdefault("_HB_VERIFIER_PHASE", "1")
                bound.arguments["env"] = merged_env
                call_args = bound.args[1:]
                call_kwargs = bound.kwargs
            elif "env" in kwargs or _orig_sig is None:
                existing_env = kwargs.get("env")
                merged_env = dict(existing_env) if isinstance(existing_env, dict) else {}
                merged_env.setdefault("_HB_VERIFIER_PHASE", "1")
                call_kwargs = dict(kwargs)
                call_kwargs["env"] = merged_env

            max_slots = _get_max_concurrent_verifiers()
            slot_fd: int | None = None
            if max_slots > 0:
                lock_dir = str(
                    _os.environ.get("HARBOR_VERIFIER_LOCK_DIR")
                    or "/tmp/pdw/tmp/verifier_slots"
                ).strip()
                slot_fd, _ = await _acquire_verifier_slot(max_slots, lock_dir)
            try:
                return await orig_exec(self, *call_args, **call_kwargs)
            finally:
                _release_verifier_slot(slot_fd)

        _wrapped_exec._hb_verifier_fairness_wrapped = True
        sing_cls.exec = _wrapped_exec


_install_singularity_verifier_fairness_hook()
'''


VERIFIER_PHASE_HOOK_PY = r'''

# Fix #9b: Tag Harbor Verifier.verify() async context so SingularityEnvironment.exec()
# cleanly distinguishes verifier test runs from agent/staging commands.
def _install_verifier_phase_hook() -> None:
    import contextvars as _contextvars
    import functools as _functools

    if globals().get("_HB_VERIFIER_PHASE_HOOK_INSTALLED"):
        return
    globals()["_HB_VERIFIER_PHASE_HOOK_INSTALLED"] = True

    _phase_var = _contextvars.ContextVar("_hb_in_verifier_phase", default=False)
    globals()["_HB_VERIFIER_PHASE_VAR"] = _phase_var

    v_cls = globals().get("Verifier")
    if v_cls is None:
        return
    orig_verify = getattr(v_cls, "verify", None)
    if callable(orig_verify) and not getattr(orig_verify, "_hb_verifier_phase_wrapped", False):
        @_functools.wraps(orig_verify)
        async def _wrapped_verify(self, *args, **kwargs):
            tok = _phase_var.set(True)
            try:
                return await orig_verify(self, *args, **kwargs)
            finally:
                _phase_var.reset(tok)

        _wrapped_verify._hb_verifier_phase_wrapped = True
        v_cls.verify = _wrapped_verify


_install_verifier_phase_hook()
'''


def patch_verifier(site_dir: Path) -> bool:
    """Idempotently tag `harbor/verifier/verifier.py:Verifier.verify` with an async ContextVar."""
    v_py = site_dir / "harbor" / "verifier" / "verifier.py"
    if not v_py.is_file():
        return False
    orig_bak = v_py.with_name("verifier.py.orig")
    if not orig_bak.exists():
        orig_bak.write_text(v_py.read_text(encoding="utf-8"), encoding="utf-8")
    src = orig_bak.read_text(encoding="utf-8")
    if "_install_verifier_phase_hook" not in src:
        src = src.rstrip() + "\n" + VERIFIER_PHASE_HOOK_PY.lstrip("\n")
    v_py.write_text(src, encoding="utf-8")
    return True


TERMINUS2_SESSION_HEADER_HOOK_PY = r'''

# Fix #8: Per-trial sticky X-Session-ID header injection for DP>1 routers (e.g. local_sticky_openai_router.py).
def _install_terminus2_session_header_hook() -> None:
    import contextvars as _contextvars
    import functools as _functools
    import os as _os
    from pathlib import Path as _Path
    import sys as _sys

    if globals().get("_HB_SESSION_HEADER_HOOK_INSTALLED"):
        return
    globals()["_HB_SESSION_HEADER_HOOK_INSTALLED"] = True

    _sid_var = _contextvars.ContextVar("_hb_terminus2_x_session_id", default=None)
    globals()["_HB_TERMINUS2_SESSION_ID_VAR"] = _sid_var

    def _resolve_trial_session_id(agent, args, kwargs) -> str:
        for attr in ("logs_dir", "_logs_dir"):
            ld = getattr(agent, attr, None)
            if ld is not None:
                try:
                    p = _Path(ld)
                    cand = p.parent.name if p.name == "agent" and p.parent.name else p.name
                    if cand:
                        return str(cand)
                except Exception:
                    pass
        for obj in (kwargs.get("context"), *(args[2:3] if len(args) >= 3 else ())):
            if obj is not None:
                tn = getattr(obj, "trial_name", None)
                if tn:
                    return str(tn)
        env_sid = str(_os.environ.get("HARBOR_TRIAL_NAME") or "").strip()
        if env_sid:
            return env_sid
        return f"terminus2_{id(agent)}"

    def _inject_session_header(kw: dict) -> None:
        sid = _sid_var.get()
        if not sid:
            return
        existing = kw.get("extra_headers")
        merged = dict(existing) if isinstance(existing, dict) else {}
        if not any(str(k).lower() == "x-session-id" for k in merged):
            merged["X-Session-ID"] = sid
        kw["extra_headers"] = merged

    def _rebind_harbor_modules(attr_name: str, orig_fn, wrapped_fn) -> None:
        for _mname, _mod in list(_sys.modules.items()):
            if _mod is not None and _mname.startswith("harbor."):
                if getattr(_mod, attr_name, None) is orig_fn:
                    try:
                        setattr(_mod, attr_name, wrapped_fn)
                    except Exception:
                        pass

    def _ensure_litellm_wrapped() -> None:
        try:
            import litellm as _litellm
        except Exception:
            return
        orig_acomp = getattr(_litellm, "acompletion", None)
        if callable(orig_acomp) and not getattr(orig_acomp, "_hb_session_header_wrapped", False):
            @_functools.wraps(orig_acomp)
            async def _wrapped_acompletion(*a, **kw):
                _inject_session_header(kw)
                return await orig_acomp(*a, **kw)

            _wrapped_acompletion._hb_session_header_wrapped = True
            _litellm.acompletion = _wrapped_acompletion
            _rebind_harbor_modules("acompletion", orig_acomp, _wrapped_acompletion)
        elif callable(orig_acomp) and getattr(orig_acomp, "_hb_session_header_wrapped", False):
            orig_unwrapped = getattr(orig_acomp, "__wrapped__", None)
            if orig_unwrapped is not None:
                _rebind_harbor_modules("acompletion", orig_unwrapped, orig_acomp)

        orig_comp = getattr(_litellm, "completion", None)
        if callable(orig_comp) and not getattr(orig_comp, "_hb_session_header_wrapped", False):
            @_functools.wraps(orig_comp)
            def _wrapped_completion(*a, **kw):
                _inject_session_header(kw)
                return orig_comp(*a, **kw)

            _wrapped_completion._hb_session_header_wrapped = True
            _litellm.completion = _wrapped_completion
            _rebind_harbor_modules("completion", orig_comp, _wrapped_completion)
        elif callable(orig_comp) and getattr(orig_comp, "_hb_session_header_wrapped", False):
            orig_unwrapped = getattr(orig_comp, "__wrapped__", None)
            if orig_unwrapped is not None:
                _rebind_harbor_modules("completion", orig_unwrapped, orig_comp)

    _ensure_litellm_wrapped()

    t2_cls = globals().get("Terminus2")
    if t2_cls is None:
        return
    orig_run = getattr(t2_cls, "run", None)
    if callable(orig_run) and not getattr(orig_run, "_hb_session_header_wrapped", False):
        @_functools.wraps(orig_run)
        async def _wrapped_run(self, *args, **kwargs):
            if _os.environ.get("HARBOR_DISABLE_SESSION_HEADER") == "1":
                return await orig_run(self, *args, **kwargs)
            _ensure_litellm_wrapped()
            sid = _resolve_trial_session_id(self, args, kwargs)
            tok = _sid_var.set(sid)
            try:
                return await orig_run(self, *args, **kwargs)
            finally:
                _sid_var.reset(tok)

        _wrapped_run._hb_session_header_wrapped = True
        t2_cls.run = _wrapped_run


_install_terminus2_session_header_hook()
'''


def patch_terminus2(site_dir: Path) -> None:
    """Fix #7: Harbor Terminus-2 interleaved-thinking token counting & fallback summarization reset.

    Fixes two upstream bugs in `harbor/agents/terminus_2/terminus_2.py`:
      a) `_count_total_tokens` called `litellm.utils.token_counter(messages=chat.messages)` which ignores
         `msg['reasoning_content']` (`<think>` tokens), undercounting context by 100K+ tokens so proactive
         summarization never fired and `_unwind_messages_to_free_tokens` unwound 0 messages.
      b) When `Fallback 1` (`_summarize`) failed, `Fallback 2` (short summary) and `Fallback 3` (ultimate
         fallback) constructed `summary_prompt` without resetting `chat._messages`, appending onto an
         already-full 262K-token history and spinning in `Even fallback chat failed` until `timeout_sec`.
    """
    t2_py = site_dir / "harbor" / "agents" / "terminus_2" / "terminus_2.py"
    assert t2_py.is_file(), f"Not found: {t2_py}"
    orig_bak = t2_py.with_name("terminus_2.py.orig")
    if not orig_bak.exists():
        orig_bak.write_text(t2_py.read_text(encoding="utf-8"), encoding="utf-8")
    src = orig_bak.read_text(encoding="utf-8")

    tok_anchor = '''    def _count_total_tokens(self, chat: Chat) -> int:
        """Count total tokens across all messages in the chat."""
        from litellm.utils import token_counter

        return token_counter(model=self._model_name, messages=chat.messages)'''
    assert tok_anchor in src, "Expected _count_total_tokens anchor not found in terminus_2.py"
    tok_repl = '''    def _count_total_tokens(self, chat: Chat) -> int:
        """Count total tokens across all messages in the chat using exact Qwen3.8 BPE tokenizer (incl. reasoning_content)."""
        # _count_total_tokens_with_reasoning _count_total_tokens_qwen_exact
        import os as _os
        tok = getattr(type(self), "_QWEN_FAST_TOKENIZER", None)
        if tok is None:
            tok_path = _os.environ.get(
                "TERMINUS_QWEN_TOKENIZER_JSON",
                "/tmp/pdw/models/qwen3.8-27b/tokenizer.json",
            )
            if _os.path.isfile(tok_path):
                try:
                    from tokenizers import Tokenizer as _HFTokenizer
                    tok = _HFTokenizer.from_file(tok_path)
                    setattr(type(self), "_QWEN_FAST_TOKENIZER", tok)
                except Exception:
                    tok = False
                    setattr(type(self), "_QWEN_FAST_TOKENIZER", tok)
            else:
                tok = False
                setattr(type(self), "_QWEN_FAST_TOKENIZER", tok)
        if tok:
            total = 16
            for m in chat.messages:
                total += 12
                if isinstance(m, dict):
                    rc = m.get("reasoning_content")
                    if rc:
                        total += len(tok.encode(str(rc), add_special_tokens=False).ids) + 4
                    ct = m.get("content")
                    if ct:
                        if isinstance(ct, str):
                            total += len(tok.encode(ct, add_special_tokens=False).ids)
                        else:
                            total += len(tok.encode(str(ct), add_special_tokens=False).ids)
                else:
                    total += len(tok.encode(str(m), add_special_tokens=False).ids)
            return total

        from litellm.utils import token_counter

        augmented = []
        for m in chat.messages:
            if isinstance(m, dict) and m.get("reasoning_content"):
                mc = dict(m)
                mc["content"] = f"<think>\\n{m['reasoning_content']}\\n</think>\\n{m.get('content') or ''}"
                augmented.append(mc)
            else:
                augmented.append(m)
        return token_counter(model=self._model_name, messages=augmented)'''
    src = src.replace(tok_anchor, tok_repl, 1)

    # Guarantee _unwind_messages_to_free_tokens always unwinds at least 1 message pair when called
    # after ContextLengthExceededError, preventing zero-unwind infinite 400 retry storms.
    unwind_loop_anchor = '''        while len(chat.messages) > 1:  # Keep at least the first message
            current_tokens = self._count_total_tokens(chat)
            free_tokens = context_limit - current_tokens

            if free_tokens >= target_free_tokens:
                break'''
    assert unwind_loop_anchor in src, "Expected _unwind_messages_to_free_tokens loop anchor not found"
    unwind_loop_repl = '''        removed_pairs = 0
        while len(chat.messages) > 1:  # Keep at least the first message
            current_tokens = self._count_total_tokens(chat)
            free_tokens = context_limit - current_tokens

            if removed_pairs >= 1 and free_tokens >= target_free_tokens:
                break
            removed_pairs += 1'''
    src = src.replace(unwind_loop_anchor, unwind_loop_repl, 1)

    # Free 20,000 tokens (instead of 4,000) before 3-step subagent summarization so Step 1 summary + Step 3
    # answers subagent (`chat.messages + summary_prompt + summary_response`) never overflow 262,144!
    unwind_anchor = "            self._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)"
    assert unwind_anchor in src, "Expected _unwind_messages_to_free_tokens(4000) anchor not found"
    src = src.replace(
        unwind_anchor,
        "            self._unwind_messages_to_free_tokens(chat, target_free_tokens=20000)",
        1,
    )

    fb_anchor = '''            try:
                start_time = time.time()
                llm_response = await chat.chat(
                    summary_prompt,
                    **self._llm_call_kwargs,
                )
                end_time = time.time()
                request_time_ms = (end_time - start_time) * 1000
                self._api_request_times.append(request_time_ms)

            except Exception as e:
                self.logger.error(f"Even fallback chat failed: {e}")
                llm_response = LLMResponse(
                    content="Technical difficulties. Please continue with the task."
                )'''
    assert fb_anchor in src, "Expected fallback chat anchor not found in terminus_2.py"
    fb_repl = '''            if self._pending_handoff_prompt is None:
                # Fallback 2 / Fallback 3 path: reset chat._messages while preserving initial JSON-spec prompt!
                if chat.messages:
                    chat._messages = [
                        chat.messages[0],
                        {
                            "role": "assistant",
                            "content": '{"analysis": "Context compacted after reaching limit.", "plan": "Continue from summary.", "commands": []}',
                        },
                    ]
                else:
                    chat._messages = []
                chat.reset_response_chain()
                self._pending_handoff_prompt = summary_prompt

            try:
                start_time = time.time()
                llm_response = await chat.chat(
                    summary_prompt,
                    **self._llm_call_kwargs,
                )
                end_time = time.time()
                request_time_ms = (end_time - start_time) * 1000
                self._api_request_times.append(request_time_ms)
                self._consecutive_fallback_failures = 0

            except Exception as e:
                self.logger.error(f"Even fallback chat failed: {e}")
                cnt = int(getattr(self, "_consecutive_fallback_failures", 0)) + 1
                self._consecutive_fallback_failures = cnt
                if chat.messages:
                    chat._messages = [
                        chat.messages[0],
                        {
                            "role": "assistant",
                            "content": '{"analysis": "Resetting overlong context.", "plan": "Continue task.", "commands": []}',
                        },
                    ]
                    chat.reset_response_chain()
                if cnt >= 3:
                    raise RuntimeError(f"Terminus-2 fallback chat failed {cnt} consecutive times: {e}") from e
                llm_response = LLMResponse(
                    content='{"analysis": "Temporary context compaction error; retrying.", "plan": "Inspect workspace state.", "commands": [{"keystrokes": "pwd\\n", "duration": 1.0}]}'
                )'''
    src = src.replace(fb_anchor, fb_repl, 1)
    if "_install_terminus2_session_header_hook" not in src:
        src = src.rstrip() + "\n" + TERMINUS2_SESSION_HEADER_HOOK_PY.lstrip("\n")
    t2_py.write_text(src, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--site-packages",
        default="/tmp/pdw/venv-harbor/lib/python3.12/site-packages",
    )
    args = ap.parse_args()
    patch_harbor(Path(args.site_packages))


if __name__ == "__main__":
    main()
