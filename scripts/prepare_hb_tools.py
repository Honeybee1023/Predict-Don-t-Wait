#!/usr/bin/env python3
"""Build and verify the offline/rootless `/tmp/pdw/hb-tools` bundle for Harbor Singularity/Apptainer.

Eliminates rootless HPC container failures on Terminal-Bench 2.1:
  1. `bin/slirp4netns` (v1.3.1 static x86_64): per-container isolated network namespace (`unshare -Urn`)
     with isolated `127.0.0.1` ports (`80, 443, 5432, 8000, 8080, 8443, 29500`) + outbound NAT (`10.0.2.2/10.0.2.3`).
  2. `bin/uv` & `bin/uvx` (v0.9.5 static musl x86_64): works on any glibc/musl distro without `curl | sh`.
  3. `lib/librootless_chown.so`: raw-syscall (`GLIBC_2.2.5`-only) `LD_PRELOAD` shim turning `EINVAL`/`EPERM`
     on unmapped UIDs/GIDs in single-UID user namespaces (`chown root:adm`, `chown www-data`) into `0`,
     without spawning glibc-version-locked `faked` or altering `setuid`/`getuid` semantics.
  4. `uv-python/` (`cpython-3.11`, `cpython-3.12`, `cpython-3.13`) + `wheelhouse/` (`pytest`, `pytest-json-ctrf`,
     common verifier wheels) for instant read-only `UV_PYTHON_INSTALL_DIR` / `UV_FIND_LINKS` execution.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

SLIRP_URL = "https://github.com/rootless-containers/slirp4netns/releases/download/v1.3.1/slirp4netns-x86_64"
UV_MUSL_URL = "https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-musl.tar.gz"

ROOTLESS_CHOWN_C = r"""#define _GNU_SOURCE
#include <errno.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

static int fix_rc(long r) {
    if (r < 0) {
        int e = (int)(-r);
        if (e == EINVAL || e == EPERM) return 0;
        errno = e;
        return -1;
    }
    return 0;
}

static long raw_sc3(long n, long a1, long a2, long a3) {
    long ret;
    __asm__ volatile ("syscall" : "=a"(ret) : "a"(n), "D"(a1), "S"(a2), "d"(a3) : "rcx", "r11", "memory");
    return ret;
}

static long raw_sc5(long n, long a1, long a2, long a3, long a4, long a5) {
    long ret;
    register long r10 __asm__("r10") = a4;
    register long r8  __asm__("r8")  = a5;
    __asm__ volatile ("syscall" : "=a"(ret) : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8) : "rcx", "r11", "memory");
    return ret;
}

int chown(const char *p, uid_t o, gid_t g) { return fix_rc(raw_sc3(__NR_chown, (long)p, o, g)); }
int lchown(const char *p, uid_t o, gid_t g) { return fix_rc(raw_sc3(__NR_lchown, (long)p, o, g)); }
int fchown(int fd, uid_t o, gid_t g) { return fix_rc(raw_sc3(__NR_fchown, fd, o, g)); }
int fchownat(int dfd, const char *p, uid_t o, gid_t g, int fl) { return fix_rc(raw_sc5(__NR_fchownat, dfd, (long)p, o, g, fl)); }
"""

COMMON_VERIFIER_WHEELS_PRIMARY = [
    "pytest==8.4.1",
    "pytest-json-ctrf==0.3.5",
    "requests==2.32.4",
    "psutil==7.0.0",
    "numpy==2.3.1",
    "pandas==2.3.2",
    "pillow==11.2.1",
    "scipy==1.16.2",
]
COMMON_VERIFIER_WHEELS_EXTRA = [
    "pytest==8.4.2",
    "pytest==8.3.4",
    "requests==2.32.5",
]


def prepare_hb_tools(hb_root: Path, persist_dir: Path | None = None) -> None:
    import fcntl
    hb_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = hb_root.parent / ".prepare_hb_tools.lock"
    with lock_path.open("w") as _lf:
        fcntl.flock(_lf.fileno(), fcntl.LOCK_EX)
        _prepare_hb_tools_locked(hb_root, persist_dir)


def _prepare_hb_tools_locked(hb_root: Path, persist_dir: Path | None = None) -> None:
    if persist_dir and (persist_dir / "bin" / "slirp4netns").exists() and (persist_dir / "wheelhouse" / ".wheels_v1_ready").exists() and not (hb_root / "wheelhouse" / ".wheels_v1_ready").exists():
        hb_root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{persist_dir}/", f"{hb_root}/"], check=True)

    bin_dir = hb_root / "bin"
    lib_dir = hb_root / "lib"
    uv_py_dir = hb_root / "uv-python"
    wh_dir = hb_root / "wheelhouse"
    for d in (bin_dir, lib_dir, uv_py_dir, wh_dir):
        d.mkdir(parents=True, exist_ok=True)

    slirp = bin_dir / "slirp4netns"
    if not slirp.exists():
        subprocess.run(["curl", "-fsSL", SLIRP_URL, "-o", str(slirp)], check=True)
        slirp.chmod(0o755)

    uv_bin = bin_dir / "uv"
    if not uv_bin.exists():
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tar_p = Path(tf.name)
        try:
            subprocess.run(["curl", "-fsSL", UV_MUSL_URL, "-o", str(tar_p)], check=True)
            subprocess.run(
                ["tar", "-xzf", str(tar_p), "-C", str(bin_dir), "--strip-components=1"],
                check=True,
            )
        finally:
            tar_p.unlink(missing_ok=True)
        for nm in ("uv", "uvx"):
            (bin_dir / nm).chmod(0o755)

    c_src = lib_dir / "rootless_chown.c"
    so_dst = lib_dir / "librootless_chown.so"
    c_src.write_text(ROOTLESS_CHOWN_C)
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", str(c_src), "-o", str(so_dst)], check=True)
    so_dst.chmod(0o755)

    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(uv_py_dir)}
    subprocess.run([str(uv_bin), "python", "install", "3.11", "3.12", "3.13"], env=env, check=True)

    # Ensure `/.hb_tools/python` symlink points to cpython-3.12
    py_link = hb_root / "python"
    if not py_link.exists():
        cands = sorted(uv_py_dir.glob("cpython-3.12*"))
        if cands:
            py_link.symlink_to(cands[-1].relative_to(hb_root))

    pip_py = str(py_link / "bin" / "python3") if (py_link / "bin" / "python3").exists() else "python3"
    if Path("/tmp/pdw/venv-harbor/bin/python").exists():
        pip_py = "/tmp/pdw/venv-harbor/bin/python"

    marker = wh_dir / ".wheels_v1_ready"
    if not marker.exists():
        for pyver in ("3.11", "3.12", "3.13"):
            subprocess.run(
                [
                    pip_py,
                    "-m",
                    "pip",
                    "download",
                    "-q",
                    "-d",
                    str(wh_dir),
                    "--python-version",
                    pyver,
                    "--only-binary=:all:",
                    *COMMON_VERIFIER_WHEELS_PRIMARY,
                ],
                check=True,
            )
        for pkg in COMMON_VERIFIER_WHEELS_EXTRA:
            subprocess.run(
                [
                    pip_py,
                    "-m",
                    "pip",
                    "download",
                    "-q",
                    "--no-deps",
                    "-d",
                    str(wh_dir),
                    "--python-version",
                    "3.13",
                    "--only-binary=:all:",
                    pkg,
                ],
                check=True,
            )
        marker.write_text("ok\n")

    if persist_dir:
        persist_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{hb_root}/", f"{persist_dir}/"], check=True)

    print(
        f"[prepare_hb_tools] Ready at {hb_root}: slirp={slirp.exists()}, uv={uv_bin.exists()}, "
        f"chown_so={so_dst.exists()}, pythons={sorted(p.name for p in uv_py_dir.iterdir() if p.is_dir())}, "
        f"wheels={len(list(wh_dir.glob('*.whl')))}",
        flush=True,
    )


def verify_sifs(hb_root: Path, sif_dir: Path) -> None:
    """Verify isolated netns + slirp4netns + librootless_chown.so + archived Bullseye apt + offline uvx."""
    slirp = str(hb_root / "bin" / "slirp4netns")
    for sif_name, extra_cmd in [
        (
            "alexgshaw_qemu-alpine-ssh_20251031.sif",
            "sed -i -e 's|http://deb.debian.org/debian-security|http://archive.debian.org/debian-security|g' "
            "-e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|g' "
            "-e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|g' "
            "-e '/bullseye-updates/d' /etc/apt/sources.list && "
            "echo 'APT::Sandbox::User \"root\";\nAcquire::Check-Valid-Until \"false\";' > /etc/apt/apt.conf.d/99root && "
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl sshpass >/dev/null && "
            "which curl sshpass && "
            "UV_PYTHON_INSTALL_DIR=/.hb_tools/uv-python UV_FIND_LINKS=/.hb_tools/wheelhouse "
            "/.hb_tools/bin/uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest --version",
        ),
        (
            "alexgshaw_git-multibranch_20251031.sif",
            "echo 'APT::Sandbox::User \"root\";' > /etc/apt/apt.conf.d/99root && "
            "chown root:adm /var/log/apt 2>&1 && "
            "DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq dropbear >/dev/null && "
            "UV_PYTHON_INSTALL_DIR=/.hb_tools/uv-python UV_FIND_LINKS=/.hb_tools/wheelhouse "
            "/.hb_tools/bin/uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 pytest --version",
        ),
    ]:
        sif_p = sif_dir / sif_name
        if not sif_p.exists():
            continue
        ovl = Path(tempfile.mkdtemp(prefix="verify_ovl_", dir="/tmp/pdw/tmp"))
        r_ns, w_ns = os.pipe()
        r_go, w_go = os.pipe()
        r_rdy, w_rdy = os.pipe()
        full_inner = (
            "mkdir -p /etc /etc/apt/apt.conf.d /tmp /var/tmp && "
            "rm -f /etc/resolv.conf && echo 'nameserver 10.0.2.3' > /etc/resolv.conf && "
            + extra_cmd
        )
        proc = subprocess.Popen(
            [
                "unshare",
                "-Urn",
                "bash",
                "-c",
                f"ip link set lo up; echo OK >&{w_ns}; exec {w_ns}>&-; "
                f"read -u {r_go} _x || true; exec {r_go}<&-; "
                f"exec apptainer --silent exec --containall --no-home --cleanenv "
                f"--no-mount tmp,hostfs,bind-paths --no-nv --pid --overlay {ovl} "
                f"-B {hb_root}:/.hb_tools:ro "
                f"--env LD_PRELOAD=/.hb_tools/lib/librootless_chown.so "
                f"{sif_p} bash -c {shutil_quote(full_inner)}",
            ],
            pass_fds=(w_ns, r_go),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        os.close(w_ns)
        os.close(r_go)
        os.read(r_ns, 16)
        os.close(r_ns)
        sl = subprocess.Popen(
            [
                slirp,
                f"--userns-path=/proc/{proc.pid}/ns/user",
                "--configure",
                "--mtu=65520",
                "--disable-host-loopback",
                "--ready-fd",
                str(w_rdy),
                str(proc.pid),
                "tap0",
            ],
            pass_fds=(w_rdy,),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        os.close(w_rdy)
        rdy_bytes = os.read(r_rdy, 16)
        os.close(r_rdy)
        if not rdy_bytes:
            sl_err = sl.communicate(timeout=5)[0]
            proc.kill()
            raise RuntimeError(f"slirp4netns failed on {sif_name}: {sl_err}")
        os.write(w_go, b"GO\n")
        os.close(w_go)
        out, _ = proc.communicate(timeout=120)
        sl.terminate()
        sl.wait(timeout=5)
        subprocess.run(["chmod", "-R", "u+rwX", str(ovl)], check=False)
        shutil.rmtree(ovl, ignore_errors=True)
        print(f"[verify_sifs] {sif_name} rc={proc.returncode}:\n{out.strip()}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Verification failed on {sif_name} (rc={proc.returncode})")


def shutil_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hb-root", default="/tmp/pdw/hb-tools")
    ap.add_argument(
        "--persist-dir",
        default=os.path.join(os.environ.get("PDW_PERSIST_ROOT", os.path.expanduser("~/pdw-runs")), "hb-tools-persist"),
    )
    ap.add_argument("--verify-sifs", action="store_true")
    ap.add_argument("--sif-dir", default="/tmp/pdw/tb21-sif")
    args = ap.parse_args()

    hb = Path(args.hb_root)
    persist = Path(args.persist_dir) if args.persist_dir else None
    prepare_hb_tools(hb, persist)
    if args.verify_sifs:
        verify_sifs(hb, Path(args.sif_dir))


if __name__ == "__main__":
    main()
