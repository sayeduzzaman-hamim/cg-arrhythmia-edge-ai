"""Freeze and cache checks on a temporary git repository. Run: python v3/test_run_incart.py"""
import pathlib
import subprocess
import tempfile

import run_incart as R


def git(root, *a):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.autocrlf=false", *a],
                   cwd=root, check=True, capture_output=True)


def stops(fn):
    try:
        fn()
    except SystemExit:
        return True
    return False


def test_freeze():
    for name in ("v3/incart_raw_comments.txt", "v3/INCART_SHA256SUMS.txt"):
        assert name in R.FROZEN
    old = R.ROOT, R.V3
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = pathlib.Path(tmp)
        R.ROOT, R.V3 = root, root / "v3"
        try:
            for f in R.FROZEN:
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_text("a\n")
            git(root, "init", "-q")
            git(root, "config", "core.autocrlf", "false")
            git(root, "add", "-A")
            git(root, "commit", "-qm", "frozen")
            commit = R.git("rev-parse", "HEAD").stdout.strip()
            (root / "v3" / "OSF_REGISTRATION.txt").write_text(f"url=https://osf.io/x\ndate=d\ncommit={commit}\n")
            assert stops(R.check_registration)  # record not committed
            git(root, "add", "-A")
            git(root, "commit", "-qm", "record")
            assert R.check_registration()["commit"] == commit
            for name in ("v3/incart_raw_comments.txt", "v3/INCART_SHA256SUMS.txt"):
                (root / name).write_text("b\n")
                assert stops(R.check_registration)  # uncommitted change
                git(root, "commit", "-qam", "change")
                assert stops(R.check_registration)  # committed change
                (root / name).write_text("a\n")
                git(root, "commit", "-qam", "undo")
        finally:
            R.ROOT, R.V3 = old


def test_registration_record():
    old = R.ROOT, R.V3
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = pathlib.Path(tmp)
        R.ROOT, R.V3 = root, root / "v3"
        try:
            for f in R.FROZEN:
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_text("a\n")
            git(root, "init", "-q")
            git(root, "config", "core.autocrlf", "false")
            git(root, "add", "-A")
            git(root, "commit", "-qm", "frozen")
            full = R.git("rev-parse", "HEAD").stdout.strip()
            branch = R.git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            record = root / "v3" / "OSF_REGISTRATION.txt"
            for bad in (branch, "HEAD", full[:12], "0" * 40, full):
                record.write_text(f"url=https://osf.io/x\ndate=d\ncommit={bad}\n")
                git(root, "add", "-A")
                git(root, "commit", "-qm", "record")
                if bad != full:
                    assert stops(R.check_registration), bad
                    git(root, "reset", "-q", "--hard", full)
            assert R.check_registration()["commit"] == full
            target = R.FROZEN[0]
            git(root, "update-index", "--assume-unchanged", target)
            (root / target).write_text("hidden\n")
            assert stops(R.check_registration)
            (root / target).write_text("a\n")
            record.write_text(f"url=https://osf.io/y\ndate=d\ncommit={full}\n")
            git(root, "commit", "-qam", "edit record")
            assert stops(R.check_registration)
        finally:
            R.ROOT, R.V3 = old


def test_cache_cleared():
    with tempfile.TemporaryDirectory() as tmp:
        stale = pathlib.Path(tmp) / "V3_FULL_seed42.npz"
        stale.write_bytes(b"old")
        R.clear_cache(pathlib.Path(tmp))
        assert not stale.exists()


if __name__ == "__main__":
    test_freeze()
    print("PASS test_freeze")
    test_registration_record()
    print("PASS test_registration_record")
    test_cache_cleared()
    print("PASS test_cache_cleared")
