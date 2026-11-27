import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
DATA = os.path.join(ROOT, "data")
BRIDGE = os.path.join(BUILD, "pipeline", "bridge.exe")
EMULATOR = os.path.join(BUILD, "riscv-emu", "rv32emu.exe")
GUEST = os.path.join(BUILD, "guest", "read_db.bin")
DB = os.path.join(DATA, "minidb")
EXPORT = os.path.join(DATA, "ai_result.bin")


def report(label, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print("[%s] %s %s" % (status, label, detail))
    if not ok:
        sys.exit(1)


def fnv1a(data):
    value = 1469598103934665603
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def run(command, env=None):
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    if result.returncode != 0:
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        raise SystemExit("command failed: %s" % " ".join(command))
    return result


def main():
    print("verification root: %s" % ROOT)
    build = run(["pwsh", "-NoProfile", "-File", os.path.join(ROOT, "scripts", "build.ps1")])
    report("build", os.path.isfile(BRIDGE) and os.path.isfile(EMULATOR) and os.path.isfile(GUEST))

    outputs = []
    exports = []
    for index in (1, 2):
        result = run([BRIDGE])
        outputs.append(result.stdout)
        with open(EXPORT, "rb") as handle:
            exports.append(handle.read())
    report("pipeline_run", all(b"PIPELINE=COMPLETE" in item for item in outputs))
    report("deterministic_output", exports[0] == exports[1],
           "bytes=%d" % len(exports[0]))
    report("stored_prompt_read", b"SOURCE=stored" in outputs[1])

    expected = exports[1]
    with open(EXPORT, "rb") as handle:
        exported = handle.read()
    report("db_export_match", expected == exported,
           "fnv1a=%016x bytes=%d" % (fnv1a(expected), len(expected)))

    manifest = os.path.join(DB, "MANIFEST")
    report("minidb_persisted", os.path.isfile(manifest),
           "manifest=%s" % os.path.basename(manifest))

    environment = os.environ.copy()
    environment["MINIDB_PATH"] = DB
    guest = run([EMULATOR, GUEST], env=environment)
    payload = guest.stdout
    begin = b"AI_RESULT_BEGIN\n"
    end = b"\nAI_RESULT_END\n"
    start = payload.find(begin)
    finish = payload.find(end)
    report("guest_markers", start >= 0 and finish > start)
    returned = payload[start + len(begin):finish]
    report("riscv_guest_match", returned == expected,
           "fnv1a=%016x bytes=%d" % (fnv1a(returned), len(returned)))
    report("guest_exit_code", guest.returncode == 0, "exit=%d" % guest.returncode)

    print("PIPELINE_VERIFICATION=PASS")
    print("payload_sha256=%s" % hashlib.sha256(expected).hexdigest())
    print("payload_fnv1a=%016x" % fnv1a(expected))
    print("payload_bytes=%d" % len(expected))
    return 0


if __name__ == "__main__":
    sys.exit(main())
