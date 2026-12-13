"""Helpers to read FrontierCS 2 evidence.tar.zst archives without extracting them to disk.
Nothing inside the archive is executed; members are read as bytes.
"""
import io, subprocess, tarfile, json


def open_trace(path):
    """Return dict member_name -> bytes for the whole archive (archives are small: median 1.6 MB)."""
    raw = subprocess.run(["zstd", "-dc", path], check=True, stdout=subprocess.PIPE).stdout
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        for m in tf:
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def inner_tar(b):
    """Members of a nested tar (bytes) -> dict name -> bytes."""
    out = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(b), mode="r:*") as tf:
            for m in tf:
                if m.isfile():
                    out[m.name] = tf.extractfile(m).read()
    except tarfile.TarError:
        pass
    return out


def jload(b):
    try:
        return json.loads(b)
    except Exception:
        return None
