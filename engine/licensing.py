r"""License gate for the engine.

A license (.kjtlic) is JSON {"payload": b64, "sig": b64}. The payload is signed by the vendor's Ed25519 key (public key
embedded below) and holds: lic_id, customer, site, machine_hash, issued, expires, features, max_people, model_id, and
wrapped_key = the model package key, AES-256-GCM encrypted with a key derived (HKDF-SHA256) from this machine's ID.
The license holds only a hash of the machine ID (machine_hash), not the ID itself: a license file copied to another
PC does not contain what is needed to unwrap the key, even with the machine check edited out of this code.

Without a license signed for this machine there is no model key, so the encrypted model package (kjt_model.kjm) cannot
be decrypted and the engine cannot run the model. Decrypted engines only ever live in memory.
"""
import base64
import ctypes
import datetime as dt
import hashlib
import hmac
import json
import os
import struct
import winreg

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

try:
    from license_pubkey import VENDOR_PUBLIC_KEY_B64  # written by vendor/kjt_license_tool.py init
except ImportError:  # no vendor key generated yet
    VENDOR_PUBLIC_KEY_B64 = None

DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "KJT")
LICENSE_PATH = os.path.join(DATA_DIR, "license.kjtlic")
STATE_PATH = os.path.join(DATA_DIR, "state.bin")
MAGIC = b"KJTMODEL1"
ROLLBACK_TOLERANCE_S = 24 * 3600


class LicenseError(Exception):
    pass


def _gpu_uuid():
    """first NVIDIA GPU's UUID via NVML (ships with the driver); '' if unavailable"""
    try:
        nv = ctypes.WinDLL("nvml.dll") if os.path.exists(r"C:\Windows\System32\nvml.dll") else None
        if nv is None:
            return ""
        nv.nvmlInit_v2()
        h = ctypes.c_void_p()
        if nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
            return ""
        buf = ctypes.create_string_buffer(96)
        if nv.nvmlDeviceGetUUID(h, buf, 96) != 0:
            return ""
        return buf.value.decode()
    except Exception:
        return ""


def _machine_guid():
    k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                       winreg.KEY_READ | winreg.KEY_WOW64_64KEY)
    return winreg.QueryValueEx(k, "MachineGuid")[0]


def machine_id():
    """stable ID of this PC (Windows MachineGuid + GPU UUID) -> 'XXXX-XXXX-XXXX-XXXX-XXXX-XXXX' (base32)"""
    d = hashlib.sha256(f"KJT-MID-v1|{_machine_guid()}|{_gpu_uuid()}".encode()).digest()
    s = base64.b32encode(d[:15]).decode()
    return "-".join(s[i:i + 4] for i in range(0, 24, 4))


def machine_hash(mid):
    """what a license stores to name its machine (the ID itself is the key material, so it is never in the file)"""
    return hashlib.sha256(b"KJT-MHASH-v1|" + mid.replace("-", "").upper().encode()).hexdigest()[:32]


def kek(mid, lic_id):
    """key-encryption key for the model key, derived from the machine ID (vendor tool uses the same)"""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=lic_id.encode(),
                info=b"KJT model key wrap v1").derive(mid.replace("-", "").encode())


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return base64.b64decode(doc["payload"]), base64.b64decode(doc["sig"])
    except Exception as e:
        raise LicenseError(f"not a SkelaToF license file ({e})")


def verify(path=LICENSE_PATH, now=None):
    """-> (info dict, model key bytes). Raises LicenseError with a readable reason."""
    if VENDOR_PUBLIC_KEY_B64 is None:
        raise LicenseError("this build has no vendor public key (run vendor/kjt_license_tool.py init)")
    if not os.path.exists(path):
        raise LicenseError("no license installed")
    payload, sig = _read(path)
    try:
        Ed25519PublicKey.from_public_bytes(base64.b64decode(VENDOR_PUBLIC_KEY_B64)).verify(sig, payload)
    except InvalidSignature:
        raise LicenseError("license signature is invalid (file modified or not issued by the vendor)")
    info = json.loads(payload)
    mid = machine_id()
    if "machine_hash" not in info:
        raise LicenseError("license is in an old format; ask for a new license for this machine")
    if info["machine_hash"] != machine_hash(mid):
        raise LicenseError(f"license is for a different machine (this machine's ID is {mid})")
    now = now or dt.datetime.now(dt.timezone.utc)
    if info.get("expires"):
        exp = dt.datetime.fromisoformat(info["expires"]).replace(tzinfo=dt.timezone.utc)
        if now > exp:
            raise LicenseError(f"license expired on {info['expires']}")
    try:
        w = base64.b64decode(info["wrapped_key"])
        key = AESGCM(kek(mid, info["lic_id"])).decrypt(w[:12], w[12:], info["lic_id"].encode())
    except (InvalidTag, KeyError, ValueError):
        raise LicenseError("license key material is invalid for this machine")
    _check_clock(key, now)
    pub = {k: v for k, v in info.items() if k != "wrapped_key"}
    return pub, key


def _check_clock(key, now):
    """refuse if the clock was moved back a long way since the last run (expiry bypass); state is MAC'd with a key
    derived from the model key, so it cannot be edited without the license"""
    mk = hashlib.sha256(b"KJT state v1" + key).digest()
    t = now.timestamp()
    last = 0.0
    try:
        raw = open(STATE_PATH, "rb").read()
        if len(raw) == 40 and hmac.compare_digest(raw[8:], hmac.new(mk, raw[:8], "sha256").digest()):
            last = struct.unpack("<d", raw[:8])[0]
    except OSError:
        pass
    if last - t > ROLLBACK_TOLERANCE_S:
        raise LicenseError("system clock is earlier than the last run; fix the date/time")
    os.makedirs(DATA_DIR, exist_ok=True)
    b = struct.pack("<d", max(t, last))
    with open(STATE_PATH, "wb") as f:
        f.write(b + hmac.new(mk, b, "sha256").digest())


def install(src):
    """copy a license file into place after verifying it -> info"""
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = LICENSE_PATH + ".new"
    with open(src, "rb") as f, open(tmp, "wb") as g:
        g.write(f.read())
    try:
        info, _ = verify(tmp)
    except Exception as e:
        os.remove(tmp)
        raise e if isinstance(e, LicenseError) else LicenseError(f"not a valid license ({e})")
    os.replace(tmp, LICENSE_PATH)
    return info


CACHE_DIR = os.path.join(DATA_DIR, "models")


def _cache_file(name, tag):
    return os.path.join(CACHE_DIR, hashlib.sha256(f"{name}|{tag}".encode()).hexdigest()[:24] + ".kjc")


def cache_save(key, name, tag, data):
    """store an engine built for this GPU, encrypted with the model key (never in plain form on disk)"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    nonce = os.urandom(12)
    p = _cache_file(name, tag)
    with open(p + ".tmp", "wb") as f:
        f.write(nonce + AESGCM(key).encrypt(nonce, data, f"{name}|{tag}".encode()))
    os.replace(p + ".tmp", p)


def cache_load(key, name, tag):
    """-> engine bytes built earlier for this GPU, or None"""
    try:
        raw = open(_cache_file(name, tag), "rb").read()
        return AESGCM(key).decrypt(raw[:12], raw[12:], f"{name}|{tag}".encode())
    except (OSError, InvalidTag, ValueError):
        return None


def open_model(path, key):
    """decrypt the model package in memory -> {name: bytes} (TensorRT engines)"""
    raw = open(path, "rb").read()
    if not raw.startswith(MAGIC):
        raise LicenseError("model package is damaged")
    hl = struct.unpack("<I", raw[len(MAGIC):len(MAGIC) + 4])[0]
    p = len(MAGIC) + 4
    header = json.loads(raw[p:p + hl])
    p += hl
    out = {}
    for f in header["files"]:
        blob = raw[p + f["offset"]:p + f["offset"] + f["size"]]
        try:
            out[f["name"]] = AESGCM(key).decrypt(blob[:12], blob[12:], f["name"].encode())
        except InvalidTag:
            raise LicenseError("model package does not match this license")
    return header, out
