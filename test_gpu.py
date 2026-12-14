"""Tests for gpu.py against a daemon with faked measurements (a 24 GB card with 2 GB in use). Run: python test_gpu.py"""
import json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); GPU = os.path.join(HERE, "gpu.py"); PY = sys.executable
tmp = tempfile.mkdtemp(prefix="gpuq_test_"); fake = os.path.join(tmp, "fake.json")
json.dump({"vram_total_gb": 24, "vram_used_gb": 2, "commit_free_gb": 40, "ram_total_gb": 31, "avail_gb": 20}, open(fake, "w"))
open(os.path.join(tmp, "gpu.toml"), "w").write("alone_grace_s = 4\nsilent_s = 30\n")
env = dict(os.environ, GPUQ_PORT="47799", GPUQ_STATE=os.path.join(tmp, "state"), GPUQ_FAKE=fake, GPUQ_CONFIG=os.path.join(tmp, "gpu.toml"))
STAMP = "import sys,time;open(sys.argv[1],'w').write(str(time.time()));time.sleep(float(sys.argv[2]));open(sys.argv[1]+'.end','w').write(str(time.time()))"
failed = []


def run(name, secs, *opts, e=env):
    out = os.path.join(tmp, name)
    return subprocess.Popen([PY, GPU, "run", "--name", name, *opts, "--", PY, "-c", STAMP, out, str(secs)], env=e, stderr=subprocess.PIPE, text=True), out


def t(path): return float(open(path).read())
def wait(*procs): [p.wait(timeout=60) for p in procs]
def ps(): return json.loads(subprocess.run([PY, GPU, "ps", "--json"], env=env, capture_output=True, text=True).stdout)


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (f"  ({detail})" if detail and not ok else ""), flush=True)
    if not ok: failed.append(label)


daemon = subprocess.Popen([PY, GPU, "daemon"], env=env, stdout=open(os.path.join(tmp, "daemon.out"), "w"), stderr=subprocess.STDOUT)
try:
    for _ in range(50):
        time.sleep(0.2)
        if subprocess.run([PY, GPU, "ps", "--json"], env=env, capture_output=True).returncode == 0: break
    time.sleep(1)

    # 1. two heavy jobs (unknown size) take turns
    a, fa = run("heavy_a", 3); time.sleep(1); b, fb = run("heavy_b", 1); wait(a, b)
    check("two heavy jobs take turns", t(fb) >= t(fa + ".end") - 0.05, f"b started {t(fb) - t(fa + '.end'):+.2f}s after a ended")

    # 2. small jobs run together
    a, fa = run("light_a", 3, "--vram", "3"); time.sleep(0.5); b, fb = run("light_b", 1, "--vram", "3"); wait(a, b)
    check("two small jobs run together", t(fb) < t(fa + ".end"))

    # 3. card memory is a budget: 15 + 15 does not fit in 24 with 2 in use and 1 kept back
    a, fa = run("big_a", 3, "--vram", "15", "--light"); time.sleep(0.5); b, fb = run("big_b", 1, "--vram", "15", "--light"); time.sleep(1)
    q = ps(); check("a job that does not fit waits, with the reason", len(q["queue"]) == 1 and "card memory" in q["queue"][0]["reason"], str(q["queue"]))
    wait(a, b); check("and starts when the room frees", t(fb) >= t(fa + ".end") - 0.05)

    # 4. higher priority goes first
    a, fa = run("hold", 4); time.sleep(1); b, fb = run("low", 1); time.sleep(0.5); c, fc = run("high", 1, "--priority", "5"); wait(a, b, c)
    check("higher priority goes first", t(fc) < t(fb))

    # 5. dead man's switch: kill the holder's wrapper; its job dies with it and the waiter gets the card
    a, fa = run("victim", 60); time.sleep(1.5); b, fb = run("heir", 1); time.sleep(1)
    subprocess.run(["taskkill", "/PID", str(a.pid), "/F"], capture_output=True) if os.name == "nt" else a.kill()
    killed_at = time.time(); wait(b); time.sleep(1)
    check("killing a holder frees its lease", t(fb) - killed_at < 5, f"heir started {t(fb) - killed_at:.1f}s after the kill")
    check("and its job died with it", not os.path.exists(fa + ".end") and len(ps()["active"]) == 0)

    # 6. the exit code passes through, and --retries reruns a failing command
    r = subprocess.run([PY, GPU, "run", "--name", "rc", "--vram", "1", "--", PY, "-c", "import sys;sys.exit(7)"], env=env, capture_output=True)
    check("exit code passes through", r.returncode == 7, str(r.returncode))
    flag = os.path.join(tmp, "flag")
    r = subprocess.run([PY, GPU, "run", "--name", "retry", "--vram", "1", "--retries", "2", "--", PY, "-c",
                        f"import os,sys;p={flag!r};first=not os.path.exists(p);open(p,'w').close();sys.exit(1 if first else 0)"], env=env, capture_output=True)
    check("--retries reruns a failed command", r.returncode == 0, str(r.returncode))

    # 7. something outside the queue fills the card: a lone job waits a little, then starts anyway with a note
    json.dump({"vram_total_gb": 24, "vram_used_gb": 23, "commit_free_gb": 40, "ram_total_gb": 31, "avail_gb": 20}, open(fake, "w")); time.sleep(1)
    t0 = time.time(); a, fa = run("squeezed", 0.5, "--vram", "10"); wait(a); err = a.stderr.read()
    check("a lone job blocked by outsiders starts after the grace period", 3 < t(fa) - t0 < 12 and "over budget" in err, f"{t(fa) - t0:.1f}s {err!r}")
finally:
    daemon.kill(); daemon.wait()

# 8. no daemon: the command still runs
r = subprocess.run([PY, GPU, "run", "--", PY, "-c", "print('ran')"], env=dict(env, GPUQ_PORT="47798"), capture_output=True, text=True)
check("without a daemon the command still runs", r.returncode == 0 and "ran" in r.stdout and "daemon not running" in r.stderr, r.stderr)
r = subprocess.run([PY, GPU, "run", "--strict", "--", PY, "-c", "print('ran')"], env=dict(env, GPUQ_PORT="47798"), capture_output=True, text=True)
check("unless --strict", r.returncode != 0 and "ran" not in r.stdout)

print("\ndaemon log:\n" + open(os.path.join(tmp, "state", "daemon.log")).read())
shutil.rmtree(tmp, ignore_errors=True)
print("ALL PASSED" if not failed else f"{len(failed)} FAILED: {failed}"); sys.exit(1 if failed else 0)
