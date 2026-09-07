"""Reusable SSH runner for the BGE deployment on 117.72.104.84.

Usage:
    python sshrun.py "<remote shell command>"
    python sshrun.py --file <local_script.sh>   # upload + execute a script
    python sshrun.py --put <local> <remote>      # upload a file
"""
import sys

import paramiko

HOST = "117.72.104.84"
USER = "root"
PWD = "Fkq147258"


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=PWD, timeout=30,
              banner_timeout=30, auth_timeout=30)
    return c


def run(cmd, timeout=600):
    c = client()
    try:
        chan = c.get_transport().open_session()
        chan.settimeout(timeout)
        chan.exec_command(cmd)
        out = b""
        err = b""
        while True:
            if chan.recv_ready():
                out += chan.recv(65536)
            if chan.recv_stderr_ready():
                err += chan.recv_stderr(65536)
            if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
                break
        # drain
        while chan.recv_ready():
            out += chan.recv(65536)
        while chan.recv_stderr_ready():
            err += chan.recv_stderr(65536)
        rc = chan.recv_exit_status()
        sys.stdout.write(out.decode(errors="replace"))
        if err:
            sys.stderr.write(err.decode(errors="replace"))
        print(f"\n[exit={rc}]")
        return rc
    finally:
        c.close()


def put(local, remote):
    c = client()
    try:
        sftp = c.open_sftp()
        sftp.put(local, remote)
        sftp.close()
        print(f"uploaded {local} -> {remote}")
    finally:
        c.close()


def run_script(path, timeout=1800):
    with open(path, encoding="utf-8") as f:
        _script = f.read()  # noqa: F841 - kept for debugging parity
    remote = "/tmp/_bge_stage.sh"
    put(path, remote)
    return run(f"bash {remote}", timeout=timeout)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--put":
        put(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "--file":
        sys.exit(0 if run_script(sys.argv[2]) == 0 else 1)
    elif len(sys.argv) >= 2:
        sys.exit(0 if run(sys.argv[1]) == 0 else 1)
    else:
        print(__doc__)
        sys.exit(2)
