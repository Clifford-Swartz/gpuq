"""gpu: a one-machine orchestrator for the graphics card and system memory. One file, standard library only.

    gpu daemon                              run the daemon (Windows side; one per machine)
    gpu run [options] -- <command ...>      wait for room, run the command, give the room back when it ends
    gpu ps                                  who holds what, who is waiting and why, what is using the card outside the queue
    gpu learned                             the sizes it has learned for each job name

In Python:
    import gpu
    with gpu.lease("comfy-edit", service="comfyui"):
        ...                                 # one unit of work on the card

How it works
  * A lease is an open socket to the daemon. When the holder exits, crashes or is killed, the socket closes and the lease is gone.
  * The daemon measures real use (per process, from Windows' own counters) and admits a job when what is measured free covers what the
    job needs. Programs that never registered (a leaking desktop compositor, a stray job) are therefore still counted.
  * A job's size is whatever you declare (--vram/--ram, in GB), else what the daemon recorded the last times a job with that name ran,
    else unknown. An unknown or large job is "heavy": heavy jobs take turns on the card. Small ones run together.
  * If the daemon is not running, `gpu run` and `gpu.lease` warn and carry on. The orchestrator never stops work from happening.
  * Works from WSL: the client finds the daemon on the Windows host by itself.
"""
import argparse, json, os, signal, socket, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.environ.get("GPUQ_STATE") or os.path.join(HERE, "state")
GB = 1024 ** 3
WIN = os.name == "nt"
DEFAULTS = {"port": 47700, "vram_gb": 0, "reserve_vram_gb": 1.0, "reserve_ram_gb": 3.0, "compute_slots": 1, "heavy_above_gb": 4.0, "max_bypass_min": 10,
            "alone_grace_s": 60, "silent_s": 90, "learn_margin": 1.1, "service": {}}


def load_config():
    cfg = dict(DEFAULTS)
    path = os.environ.get("GPUQ_CONFIG") or os.path.join(HERE, "gpu.toml")
    try:
        import tomllib
        with open(path, "rb") as f: cfg.update(tomllib.load(f))
    except (ImportError, OSError): pass
    cfg["port"] = int(os.environ.get("GPUQ_PORT", cfg["port"]))
    return cfg


# ====================================================================== client
def in_wsl():
    try: return "microsoft" in open("/proc/version").read().lower()
    except OSError: return False


def _addresses(port):
    if os.environ.get("GPUQ_HOST"): return [(os.environ["GPUQ_HOST"], port)]
    out = [("127.0.0.1", port)]
    if in_wsl():                                    # the Windows host is the default gateway of a WSL2 machine
        try:
            for line in subprocess.run(["ip", "route", "show", "default"], capture_output=True, text=True).stdout.splitlines():
                p = line.split()
                if "via" in p: out.insert(0, (p[p.index("via") + 1], port))
        except OSError: pass
    return out


def _connect(port=None):
    for addr in _addresses(port or load_config()["port"]):
        try:
            s = socket.create_connection(addr, timeout=3); s.settimeout(None); return s
        except OSError: continue
    return None


def _note(text):
    print(f"[gpu] {text}", file=sys.stderr, flush=True)


class lease:
    """Hold room on the card for as long as the `with` block (or the object) lives.
    name: the job's name; sizes are learned per name.  vram/ram: GB, if you want to declare them.  heavy: True = needs the card to itself.
    service: name of a model server from gpu.toml whose memory this job is really using (e.g. "comfyui").  strict: fail if no daemon."""

    def __init__(self, name, vram=None, ram=None, heavy=None, priority=0, service=None, strict=False, quiet=False, cmd=""):
        self.req = {"op": "acquire", "name": name, "vram": vram, "ram": ram, "heavy": heavy, "priority": priority, "service": service,
                    "pid": os.getpid(), "host": "wsl" if in_wsl() else ("win" if WIN else "linux"), "cmd": cmd}
        self.strict, self.quiet, self.sock, self.granted, self.waited = strict, quiet, None, False, 0.0
        self._lock = threading.Lock()

    def _send(self, obj):
        with self._lock: self.sock.sendall((json.dumps(obj) + "\n").encode())

    def _ping(self):
        while self.sock is not None:
            time.sleep(20)
            try: self._send({"op": "ping"})
            except (OSError, AttributeError): return

    def acquire(self):
        t0 = time.time(); self.sock = _connect()
        if self.sock is None:
            if self.strict: raise RuntimeError("gpu daemon is not running")
            if not self.quiet: _note("daemon not running, carrying on without a lease")
            return self
        try:
            self._send(self.req); threading.Thread(target=self._ping, daemon=True).start()
            f = self.sock.makefile("r", encoding="utf-8"); last = None
            while True:
                line = f.readline()
                if not line: raise OSError("daemon closed the connection")
                m = json.loads(line)
                if m["status"] == "granted":
                    self.granted = True; self.waited = time.time() - t0
                    if not self.quiet and (self.waited > 2 or m.get("note")): _note(f"{self.req['name']}: go after {self.waited:.0f}s" + (f" ({m['note']})" if m.get("note") else ""))
                    return self
                if m["status"] == "queued" and m.get("reason") != last and not self.quiet:
                    last = m.get("reason"); _note(f"{self.req['name']}: waiting, {last}")
                if m["status"] == "error": raise RuntimeError(m.get("reason", "daemon refused"))
        except (OSError, ValueError) as e:              # the daemon went away mid-wait: do not hold work hostage
            if self.strict: raise
            if not self.quiet: _note(f"lost the daemon ({e}), carrying on without a lease")
            self._close(); return self

    def _close(self):
        s, self.sock = self.sock, None
        if s is not None:
            try: s.close()
            except OSError: pass

    def release(self):
        if self.sock is not None:
            try: self._send({"op": "release"})
            except OSError: pass
        self._close()

    def __enter__(self): return self.acquire()
    def __exit__(self, *exc): self.release()


def ask(op, **extra):
    """One question to the daemon (e.g. ask("ps")). Returns the reply, or None when no daemon is running."""
    s = _connect()
    if s is None: return None
    try:
        s.sendall((json.dumps({"op": op, **extra}) + "\n").encode()); return json.loads(s.makefile("r", encoding="utf-8").readline())
    except (OSError, ValueError): return None
    finally: s.close()


# ---------------------------------------------------------------------- gpu run
def _die_with_parent_win(proc):
    """Put the child in a Windows job that is killed when we die, so a killed wrapper cannot leave the job running without its lease."""
    import ctypes
    from ctypes import c_int64, c_size_t, c_uint32, c_uint64, c_void_p
    class Basic(ctypes.Structure):
        _fields_ = [("a", c_int64), ("b", c_int64), ("LimitFlags", c_uint32), ("c", c_size_t), ("d", c_size_t), ("e", c_uint32), ("f", c_size_t), ("g", c_uint32), ("h", c_uint32)]
    class Ext(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", c_uint64 * 6), ("i", c_size_t), ("j", c_size_t), ("k", c_size_t), ("l", c_size_t)]
    k = ctypes.windll.kernel32
    k.CreateJobObjectW.restype = c_void_p; k.SetInformationJobObject.argtypes = [c_void_p, ctypes.c_int, c_void_p, c_uint32]; k.AssignProcessToJobObject.argtypes = [c_void_p, c_void_p]
    job = k.CreateJobObjectW(None, None); info = Ext(); info.Basic.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)); k.AssignProcessToJobObject(job, int(proc._handle))
    return job                                                                                  # the caller keeps this handle alive


def _die_with_parent_posix():
    import ctypes
    try: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)                                     # PR_SET_PDEATHSIG
    except OSError: pass


def _kill_tree(proc):
    if WIN: subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except OSError: proc.kill()


def cmd_run(a):
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd: sys.exit("usage: gpu run [options] -- <command ...>")
    name = a.name or next((os.path.splitext(os.path.basename(x))[0] for x in cmd if x.endswith((".py", ".sh", ".ps1"))), os.path.splitext(os.path.basename(cmd[0]))[0])
    heavy = True if a.heavy else False if a.light else None
    held = lease(name, a.vram, a.ram, heavy, a.priority, a.service, a.strict, cmd=" ".join(cmd)[:200]).acquire()
    rc, tries = 1, 0
    try:
        while True:
            tries += 1
            proc = subprocess.Popen(cmd) if WIN else subprocess.Popen(cmd, preexec_fn=lambda: (os.setsid(), _die_with_parent_posix()))
            job = _die_with_parent_win(proc) if WIN else None                               # noqa: F841 (held open on purpose)
            stalled = False
            while proc.poll() is None:
                time.sleep(1)
                if a.watch and a.stall and os.path.exists(a.watch) and time.time() - os.path.getmtime(a.watch) > a.stall * 60:
                    _note(f"{name}: nothing written to {a.watch} for {a.stall:g} min, stopping it"); stalled = True; _kill_tree(proc); proc.wait(); break
            rc = 1 if stalled else proc.returncode
            if rc == 0 or tries > a.retries: break
            _note(f"{name}: exited with {rc}, restart {tries}/{a.retries}")
    except KeyboardInterrupt:
        _kill_tree(proc); rc = 130
    finally:
        held.release()
    sys.exit(rc)


# ---------------------------------------------------------------------- gpu ps
def _age(s):
    s = int(s); return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def cmd_ps(a):
    r = ask("ps")
    if r is None: sys.exit("gpu daemon is not running (start it with: gpu daemon)")
    if a.json: print(json.dumps(r, indent=1)); return
    c = r["card"]; m = r["memory"]
    if c.get("measured"):
        print(f"CARD    {c['used']:.1f} of {c['total']:.1f} GB in use  |  leases {c['leased']:.1f}  outside the queue {c['outside']:.1f}  |  room for new jobs {max(c['free'], 0):.1f} GB")
        print(f"MEMORY  {m['avail']:.1f} of {m['total']:.1f} GB RAM available  |  {m['commit_free']:.1f} GB left to allocate  |  room for new jobs {max(m['free'], 0):.1f} GB")
    else: print("CARD    no measurements yet (budgets only)")
    def row(*cols): print("  " + "  ".join(str(x).ljust(w) for x, w in zip(cols, (22, 5, 9, 15, 15, 6, 0))))
    print(f"\nRUNNING ({len(r['active'])})")
    if r["active"]: row("name", "host", "held", "card GB", "RAM GB", "heavy", "command")
    for l in r["active"]: row(l["name"], l["host"], _age(l["held"]), f"{l['m_vram']:.1f} of {l['vram']:.1f}", f"{l['m_ram']:.1f} of {l['ram']:.1f}", "yes" if l["heavy"] else "no", l["cmd"][:60])
    print(f"\nWAITING ({len(r['queue'])})")
    for l in r["queue"]: print(f"  {l['name']:<22}  {_age(l['waited']):>8}  prio {l['priority']}  needs {l['vram']:.1f} GB card, {l['ram']:.1f} GB RAM  <- {l['reason']}")
    if r["services"]:
        print("\nMODEL SERVERS")
        for s in r["services"]: print(f"  {s['name']:<22}  {'up' if s['up'] else 'down':<5}  card {s['vram']:.1f} GB  RAM {s['ram']:.1f} GB  {'in use' if s['busy'] else 'idle'}")
    if r["outside"]:
        print("\nON THE CARD, OUTSIDE THE QUEUE")
        for o in r["outside"]: print(f"  {o['name']:<22}  pid {o['pid']:<7}  {o['vram']:.1f} GB")


def cmd_learned(a):
    r = ask("learned")
    if r is None: sys.exit("gpu daemon is not running")
    for name, v in sorted(r.items()): print(f"  {name:<24}  card {v['vram']:.1f} GB  RAM {v['ram']:.1f} GB  runs {v['runs']}  about {_age(v['secs'])} each")


# ====================================================================== daemon
SAMPLER_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$vt = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' | ForEach-Object { $_.'HardwareInformation.qwMemorySize' } | Measure-Object -Maximum).Maximum
while ($true) {
  $ad = @(); $pr = @(); $mem = @()
  $c = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage','\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage').CounterSamples
  foreach ($s in $c) {
    if ($s.CookedValue -lt 1) { continue }
    $p = $s.InstanceName -split '_'; $k = if ($s.Path -like '*dedicated usage') { 'd' } else { 's' }
    if ($p[0] -eq 'luid') { $ad += ,@($p[2], $k, [int64]$s.CookedValue) }
    elseif ($s.CookedValue -gt 3e7) { $pr += ,@([int]$p[1], $p[4], $k, [int64]$s.CookedValue) }
  }
  foreach ($q in Get-Process) { if ($q.PrivateMemorySize64 -gt 1e8) { $mem += ,@($q.Id, $q.Name, $q.PrivateMemorySize64) } }
  $os = Get-CimInstance Win32_OperatingSystem
  @{ vt = [int64]$vt; ad = $ad; pr = $pr; mem = $mem; avail = [int64]$os.FreePhysicalMemory * 1024; commit_free = [int64]$os.FreeVirtualMemory * 1024; ram_total = [int64]$os.TotalVisibleMemorySize * 1024 } | ConvertTo-Json -Compress -Depth 4
  [Console]::Out.Flush(); Start-Sleep -Seconds 2
}
"""


class Sampler:
    """Latest measurements, in GB. Real: one long-lived PowerShell reading Windows' GPU and memory counters. Fake (tests): a JSON file."""

    def __init__(self, cfg, log):
        self.cfg, self.log, self.data, self.t = cfg, log, None, 0.0
        self.fake = os.environ.get("GPUQ_FAKE")
        threading.Thread(target=self._fake_loop if self.fake else self._loop, daemon=True).start()

    def _fake_loop(self):
        while True:
            try: self.data = json.load(open(self.fake)); self.t = time.time()
            except (OSError, ValueError): pass
            time.sleep(0.3)

    def _loop(self):
        if not WIN:
            self._loop_linux()
            return
        os.makedirs(STATE, exist_ok=True); script = os.path.join(STATE, "sampler.ps1")
        open(script, "w", encoding="utf-8").write(SAMPLER_PS)
        while True:
            try:
                p = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in p.stdout:
                    line = line.strip()
                    if line.startswith("{"):
                        try: self.data = self._digest(json.loads(line)); self.t = time.time()
                        except (ValueError, KeyError, TypeError) as e: self.log(f"sampler: bad line ({e})")
            except OSError as e: self.log(f"sampler: {e}")
            self.log("sampler stopped, restarting it in 5s"); time.sleep(5)

    def _loop_linux(self):
        page_sz = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        while True:
            try:
                self.data = self._sample_linux(page_sz)
                self.t = time.time()
            except Exception as e:
                self.log(f"linux sampler: {e}")
            time.sleep(2)

    def _sample_linux(self, page_sz):
        import glob
        best_card = None  # (vram_total_b, vram_used_b, gtt_used_b, pci_slot)
        want_cfg = self.cfg.get("adapter")
        for dev in glob.glob("/sys/class/drm/card[0-9]*/device"):
            try:
                vt = int(open(os.path.join(dev, "mem_info_vram_total")).read().strip())
                vu = int(open(os.path.join(dev, "mem_info_vram_used")).read().strip())
                gu_p = os.path.join(dev, "mem_info_gtt_used")
                gu = int(open(gu_p).read().strip()) if os.path.exists(gu_p) else 0
                pci = None
                for ln in open(os.path.join(dev, "uevent")):
                    if ln.startswith("PCI_SLOT_NAME="):
                        pci = ln.strip().split("=", 1)[1]
                        break
                card_name = os.path.basename(os.path.dirname(dev))
                if want_cfg and want_cfg in (card_name, pci):
                    best_card = (vt, vu, gu, pci)
                    break
                if best_card is None or vt > best_card[0]:
                    best_card = (vt, vu, gu, pci)
            except OSError:
                continue

        vt_b, vu_b, gu_b, want_pci = best_card if best_card else (0, 0, 0, None)

        # Per-process DRM VRAM via /proc/<pid>/fdinfo/<fd> for /dev/dri/* descriptors, deduplicated by drm-client-id.
        procs = {}
        mem = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            pdir = f"/proc/{entry}"
            try:
                with open(f"{pdir}/statm") as f:
                    rss_b = int(f.read().split()[1]) * page_sz
                if rss_b > 100_000_000:
                    comm = open(f"{pdir}/comm").read().strip()
                    mem[pid] = (comm, rss_b / GB)
            except (OSError, IndexError, ValueError):
                continue

            fd_dir = f"{pdir}/fd"
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            clients = {}
            for fd in fds:
                try:
                    tgt = os.readlink(f"{fd_dir}/{fd}")
                except OSError:
                    continue
                if not (tgt.startswith("/dev/dri/") or "drm" in tgt):
                    continue
                try:
                    pdev, cid = None, fd
                    vram_mem, vram_tot, vram_req, vram_purge = 0, None, None, 0
                    with open(f"{pdir}/fdinfo/{fd}") as f:
                        for ln in f:
                            if ln.startswith("drm-pdev:"):
                                pdev = ln.split(":", 1)[1].strip()
                            elif ln.startswith("drm-client-id:"):
                                cid = ln.split(":", 1)[1].strip()
                            elif ln.startswith(("drm-memory-vram:", "drm-total-vram:", "amd-requested-vram:", "drm-purgeable-vram:")):
                                key, rest = ln.split(":", 1)
                                parts = rest.split()
                                if not parts:
                                    continue
                                val = int(parts[0])
                                unit = parts[1].lower() if len(parts) > 1 else "b"
                                mult = 1024 if unit.startswith("k") else (1024 * 1024 if unit.startswith("m") else (GB if unit.startswith("g") else 1))
                                bval = val * mult
                                if key == "drm-memory-vram": vram_mem = bval
                                elif key == "drm-total-vram": vram_tot = bval
                                elif key == "amd-requested-vram": vram_req = bval
                                elif key == "drm-purgeable-vram": vram_purge = bval
                    # Subtract Mesa RADV purgeable BO cache and cap by amd-requested-vram / drm-total-vram when present
                    eff_b = max(0, vram_mem - vram_purge)
                    if vram_req is not None:
                        eff_b = min(eff_b, vram_req) if eff_b > 0 else vram_req
                    elif vram_tot is not None:
                        eff_b = min(eff_b, vram_tot)
                    if eff_b > 0 and (want_pci is None or pdev is None or pdev == want_pci):
                        clients[cid] = max(clients.get(cid, 0), eff_b)
                except (OSError, ValueError, IndexError):
                    continue
            if clients:
                v_gb = sum(clients.values()) / GB
                if v_gb > 0.02:
                    procs[pid] = v_gb

        mi = {}
        try:
            for ln in open("/proc/meminfo"):
                if ":" in ln:
                    k, rest = ln.split(":", 1)
                    mi[k.strip()] = int(rest.split()[0]) * 1024
        except OSError:
            pass
        avail_b = mi.get("MemAvailable", mi.get("MemFree", 0))
        swap_free_b = mi.get("SwapFree", 0)
        ram_tot_b = mi.get("MemTotal", 0)
        return {
            "vram_total_gb": self.cfg["vram_gb"] or (vt_b / GB),
            "vram_used_gb": vu_b / GB,
            "vram_shared_gb": gu_b / GB,
            "procs": procs,
            "mem": mem,
            "avail_gb": avail_b / GB,
            "commit_free_gb": (avail_b + swap_free_b) / GB,
            "ram_total_gb": ram_tot_b / GB,
        }

    def _digest(self, j):
        ded, shared = {}, {}
        for luid, k, v in j.get("ad") or []: (ded if k == "d" else shared)[luid] = v
        want = self.cfg.get("adapter") or (max(ded, key=ded.get) if ded else None)          # the busy adapter is the real card; an integrated chip sits near zero
        procs = {}
        for pid, luid, k, v in j.get("pr") or []:
            if luid == want and k == "d": procs[int(pid)] = procs.get(int(pid), 0) + v / GB
        return {"vram_total_gb": self.cfg["vram_gb"] or (j.get("vt") or 0) / GB, "vram_used_gb": ded.get(want, 0) / GB, "vram_shared_gb": shared.get(want, 0) / GB,
                "procs": procs, "mem": {int(pid): (name, v / GB) for pid, name, v in j.get("mem") or []},
                "avail_gb": j["avail"] / GB, "commit_free_gb": j["commit_free"] / GB, "ram_total_gb": j["ram_total"] / GB}

    def latest(self):
        return self.data if self.data is not None and time.time() - self.t < 20 else None


def process_table():
    """{pid: (parent pid, exe name lower-case without .exe)} for every process."""
    if not WIN:
        out = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                s = open(f"/proc/{entry}/stat").read()
                lp, rp = s.find("("), s.rfind(")")
                if lp > 0 and rp > lp:
                    comm = s[lp + 1 : rp].lower()
                    ppid = int(s[rp + 2 :].split()[1])
                    out[int(entry)] = (ppid, comm)
            except (OSError, ValueError, IndexError):
                continue
        return out
    import ctypes
    from ctypes import c_long, c_size_t, c_uint32, c_void_p, c_wchar
    class PE(ctypes.Structure):
        _fields_ = [("dwSize", c_uint32), ("u", c_uint32), ("pid", c_uint32), ("h", c_size_t), ("m", c_uint32), ("t", c_uint32), ("ppid", c_uint32), ("pri", c_long), ("fl", c_uint32), ("exe", c_wchar * 260)]
    k = ctypes.windll.kernel32; k.CreateToolhelp32Snapshot.restype = c_void_p
    for fn in (k.Process32FirstW, k.Process32NextW): fn.argtypes = [c_void_p, ctypes.POINTER(PE)]
    k.CloseHandle.argtypes = [c_void_p]
    snap = k.CreateToolhelp32Snapshot(2, 0); e = PE(); e.dwSize = ctypes.sizeof(PE); out = {}
    ok = k.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        out[e.pid] = (e.ppid, e.exe.lower().removesuffix(".exe")); ok = k.Process32NextW(snap, ctypes.byref(e))
    k.CloseHandle(snap); return out


def tree(table, root):
    kids = {}
    for pid, (ppid, _) in table.items(): kids.setdefault(ppid, []).append(pid)
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p in out or p not in table: continue
        out.add(p); todo += kids.get(p, [])
    return out


class Held:
    """One lease as the daemon sees it."""
    n = 0

    def __init__(self, conn, req, vram, ram, heavy):
        Held.n += 1; self.id = Held.n; self.conn = conn
        self.name, self.host, self.pid, self.service = req["name"], req.get("host", "win"), int(req.get("pid") or 0), req.get("service")
        self.priority, self.cmd = int(req.get("priority") or 0), str(req.get("cmd") or "")
        self.vram, self.ram, self.heavy = vram, ram, heavy
        self.t_queued, self.t_granted, self.reason, self.sent = time.time(), 0.0, "", None
        self.m_vram = self.m_ram = self.peak_vram = self.peak_ram = 0.0; self.shared = False

    @property
    def group(self):                      # leases whose memory shows up in the same processes are measured together
        return "wsl" if self.host == "wsl" else f"svc:{self.service}" if self.service else f"lease:{self.id}"


class Daemon:
    def __init__(self):
        self.cfg = load_config(); os.makedirs(STATE, exist_ok=True)
        self.lock = threading.RLock(); self.active, self.queue = [], []
        self.sampler = Sampler(self.cfg, self.log); self.ports, self.ports_t, self.unloaded = {}, 0.0, {}
        try: self.learned = json.load(open(os.path.join(STATE, "learned.json")))
        except (OSError, ValueError): self.learned = {}
        self.view = {"card": {"measured": False}, "memory": {}, "services": [], "outside": []}

    def log(self, text):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + text; print(line, flush=True)
        try:
            with open(os.path.join(STATE, "daemon.log"), "a", encoding="utf-8") as f: f.write(line + "\n")
        except OSError: pass

    # ---------------------------------------------------------------- network
    def serve(self):
        bound = set()
        def listen(host):
            try:
                s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) if not WIN else None; s.bind((host, self.cfg["port"])); s.listen(64)
            except OSError as e: self.log(f"cannot listen on {host}:{self.cfg['port']} ({e})"); return
            bound.add(host); self.log(f"listening on {host}:{self.cfg['port']}")
            while True:
                conn, _ = s.accept(); threading.Thread(target=self.client, args=(conn,), daemon=True).start()
        threading.Thread(target=listen, args=("127.0.0.1",), daemon=True).start()
        last_scan = 0.0
        while True:
            if WIN and time.time() - last_scan > 60:            # WSL's network adapter only exists while WSL runs, so keep looking for it
                last_scan = time.time()
                for host in self.wsl_hosts():
                    if host not in bound: bound.add(host); threading.Thread(target=listen, args=(host,), daemon=True).start()
            with self.lock: self.pump()
            time.sleep(1)

    def wsl_hosts(self):
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -like 'vEthernet (WSL*' }).IPAddress"],
                                 capture_output=True, text=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            return [x.strip() for x in out.split() if x.strip().count(".") == 3]
        except (OSError, subprocess.SubprocessError): return []

    def client(self, conn):
        held = None
        try:
            conn.settimeout(self.cfg["silent_s"]); f = conn.makefile("r", encoding="utf-8")
            req = json.loads(f.readline() or "{}"); op = req.get("op")
            if op == "ps":
                with self.lock: conn.sendall((json.dumps(self.report()) + "\n").encode())
                return
            if op == "learned":
                with self.lock: conn.sendall((json.dumps(self.learned) + "\n").encode())
                return
            if op != "acquire" or not req.get("name"):
                conn.sendall(b'{"status": "error", "reason": "unknown request"}\n'); return
            with self.lock:
                held = Held(conn, req, *self.size(req)); self.queue.append(held)
                self.log(f"queued  #{held.id} {held.name} ({held.host}) needs {held.vram:.1f} GB card, {held.ram:.1f} GB RAM{', heavy' if held.heavy else ''}")
                self.pump()
            while True:                                         # pings keep the read alive; a silent or closed socket ends the lease
                line = f.readline()
                if not line or json.loads(line).get("op") == "release": break
        except (OSError, ValueError): pass
        finally:
            if held is not None:
                with self.lock: self.drop(held)
            try: conn.close()
            except OSError: pass

    def tell(self, held, msg):
        try: held.conn.sendall((json.dumps(msg) + "\n").encode())
        except OSError: pass                                    # its reader thread will notice and drop it

    # ---------------------------------------------------------------- sizing and learning
    def size(self, req):
        """(card GB, RAM GB, heavy) for a request: what it declares, else what was learned for its name, else unknown and heavy."""
        known = self.learned.get(req["name"]); m = self.cfg["learn_margin"]
        svc = self.cfg["service"].get(req.get("service") or "", {})
        if svc.get("elastic") and req.get("vram") is None:       # the server fills whatever card memory is free, so a learned peak says nothing: it takes a turn instead
            return float(svc.get("min_vram_gb", 0)), float(svc.get("min_ram_gb", 0)), req.get("heavy") is not False
        vram = float(req["vram"]) if req.get("vram") is not None else known["vram"] * m if known else 0.0
        ram = float(req["ram"]) if req.get("ram") is not None else known["ram"] * m if known else 0.0
        heavy = req.get("heavy")
        if heavy is None: heavy = (known is None and req.get("vram") is None) or vram >= self.cfg["heavy_above_gb"]
        return vram, ram, bool(heavy)

    def drop(self, held):
        if held in self.queue: self.queue.remove(held); self.log(f"left    #{held.id} {held.name} (gave up waiting)")
        elif held in self.active:
            self.active.remove(held); ran = time.time() - held.t_granted
            self.log(f"done    #{held.id} {held.name} after {_age(ran)}, peak {held.peak_vram:.1f} GB card, {held.peak_ram:.1f} GB RAM")
            if ran >= 20 and not held.shared and (held.peak_vram or held.peak_ram):
                old = self.learned.get(held.name, {"vram": 0, "ram": 0, "runs": 0, "secs": ran})
                self.learned[held.name] = {"vram": round(max(held.peak_vram, old["vram"] * 0.9), 2), "ram": round(max(held.peak_ram, old["ram"] * 0.9), 2),
                                           "runs": old["runs"] + 1, "secs": round(0.7 * old["secs"] + 0.3 * ran)}
                try: json.dump(self.learned, open(os.path.join(STATE, "learned.json"), "w"), indent=1)
                except OSError: pass
            try:
                with open(os.path.join(STATE, "history.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": int(time.time()), "name": held.name, "host": held.host, "waited": round(held.t_granted - held.t_queued), "ran": round(ran),
                                        "vram": held.vram, "ram": held.ram, "peak_vram": round(held.peak_vram, 2), "peak_ram": round(held.peak_ram, 2)}) + "\n")
            except OSError: pass
        self.pump()

    # ---------------------------------------------------------------- measuring
    def port_pid(self, port):
        if time.time() - self.ports_t > 10:
            self.ports_t = time.time(); self.ports = {}
            if WIN:
                try:
                    for line in subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.splitlines():
                        p = line.split()
                        if len(p) >= 5 and p[3] == "LISTENING": self.ports.setdefault(int(p[1].rsplit(":", 1)[1]), int(p[4]))
                except (OSError, ValueError): pass
            else:
                inodes = {}
                for netf in ("/proc/net/tcp", "/proc/net/tcp6"):
                    try:
                        for ln in open(netf).read().splitlines()[1:]:
                            cols = ln.split()
                            if len(cols) >= 10 and cols[3] == "0A":
                                lport = int(cols[1].split(":")[1], 16)
                                inodes[cols[9]] = lport
                    except (OSError, ValueError, IndexError):
                        continue
                if inodes:
                    for entry in os.listdir("/proc"):
                        if not entry.isdigit():
                            continue
                        fd_dir = f"/proc/{entry}/fd"
                        try:
                            for fd in os.listdir(fd_dir):
                                try:
                                    tgt = os.readlink(f"{fd_dir}/{fd}")
                                    if tgt.startswith("socket:[") and tgt.endswith("]"):
                                        ino = tgt[8:-1]
                                        if ino in inodes:
                                            self.ports.setdefault(inodes[ino], int(entry))
                                except OSError:
                                    continue
                        except OSError:
                            continue
        return self.ports.get(int(port), 0)

    def measure(self, snap):
        """Measure every group of leases and every model server; returns (card GB free for new jobs, RAM GB free for new jobs)."""
        cfg = self.cfg; groups = {}
        for l in self.active: groups.setdefault(l.group, []).append(l)
        if snap is None:                                        # no measurements: fall back to adding up what was declared
            self.view = {"card": {"measured": False}, "memory": {}, "services": [], "outside": []}
            total = cfg["vram_gb"] or float("inf")
            return total - sum(l.vram for l in self.active) - cfg["reserve_vram_gb"], float("inf")
        table = process_table(); procs, mem = snap.get("procs", {}), snap.get("mem", {})
        procs = {int(k): v for k, v in procs.items()}; mem = {int(k): v for k, v in mem.items()}
        vm = {pid for pid, (_, exe) in table.items() if exe in ("vmwp", "vmmem", "vmmemwsl")} | {pid for pid, (name, _) in mem.items() if name.lower().startswith("vmmem")}
        svc_pids, services = {}, []
        for name, s in cfg["service"].items():
            root = self.port_pid(s["port"]) if s.get("port") else 0
            svc_pids[name] = tree(table, root) if root else set()
        def usage(pids): return sum(procs.get(p, 0) for p in pids), sum(mem[p][1] for p in pids if p in mem)
        counted, owed_v, owed_r, leased_v = set(), 0.0, 0.0, 0.0
        for g, members in groups.items():
            pids = set(vm) if g == "wsl" else set().union(*[tree(table, l.pid) for l in members])
            if g.startswith("svc:"): pids |= svc_pids.get(g[4:], set())
            v, r = usage(pids); counted |= pids; leased_v += v
            for l in members:
                l.m_vram, l.m_ram = v, r; l.shared = l.shared or len(members) > 1
                if not l.shared: l.peak_vram, l.peak_ram = max(l.peak_vram, v), max(l.peak_ram, r)
            owed_v += max(sum(l.vram for l in members) - v, 0); owed_r += max(sum(l.ram for l in members) - r, 0)   # promised to them but not allocated yet
        total = snap.get("vram_total_gb") or float("inf"); used = snap.get("vram_used_gb", 0)
        free_v = total - used - owed_v - cfg["reserve_vram_gb"]; free_r = snap.get("commit_free_gb", float("inf")) - owed_r - cfg["reserve_ram_gb"]
        for name, pids in svc_pids.items():
            v, r = usage(pids); services.append({"name": name, "up": bool(pids), "vram": v, "ram": r, "busy": f"svc:{name}" in groups})
        outside = sorted(({"pid": p, "name": table.get(p, (0, "?"))[1], "vram": v} for p, v in procs.items() if p not in counted and v >= 0.3), key=lambda o: -o["vram"])[:6]
        self.view = {"card": {"measured": True, "total": total if total != float("inf") else 0, "used": used, "leased": leased_v, "outside": max(used - leased_v, 0), "free": free_v},
                     "memory": {"avail": snap.get("avail_gb", 0), "total": snap.get("ram_total_gb", 0), "commit_free": snap.get("commit_free_gb", 0), "free": free_r},
                     "services": services, "outside": outside}
        return free_v, free_r

    def need(self, w):
        """Room a waiting job still needs: a job that runs inside a model server reuses what that server already holds,
        and a multi-step Python process taking sequential leases reuses any VRAM/RAM its own PID already holds."""
        v, r = w.vram, w.ram
        s = next((s for s in self.view.get("services", []) if s["name"] == w.service and not s["busy"]), None) if w.service else None
        if s:
            v, r = max(v - s["vram"], 0), max(r - s["ram"], 0)
        elif w.pid and not any(a.pid == w.pid for a in self.active):
            snap = self.sampler.latest()
            if snap:
                pids = tree(process_table(), w.pid) or {w.pid}
                own_v = sum(snap.get("procs", {}).get(p, 0) for p in pids)
                own_r = sum(snap.get("mem", {}).get(p, ("", 0))[1] for p in pids)
                v, r = max(v - own_v, 0), max(r - own_r, 0)
        return v, r

    def unload_idle(self, need, skip=None):
        """A waiting job is short of card memory: ask model servers nobody is leasing to give theirs back (not the server the job itself runs in)."""
        for s in self.view.get("services", []):
            c = self.cfg["service"][s["name"]]
            if s["name"] == skip: continue
            if s["busy"] or not s["up"] or s["vram"] < 0.5 or not c.get("unload_url") or time.time() - self.unloaded.get(s["name"], 0) < 30: continue
            self.unloaded[s["name"]] = time.time(); self.log(f"asking idle {s['name']} to unload ({s['vram']:.1f} GB on the card, a waiting job needs {need:.1f})")
            def post(url=c["unload_url"], body=c.get("unload_body", "{}")):
                import urllib.request
                try: urllib.request.urlopen(urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"}), timeout=30)
                except Exception as e: self.log(f"unload failed: {e}")
            threading.Thread(target=post, daemon=True).start()

    # ---------------------------------------------------------------- the scheduler
    def pump(self):
        cfg = self.cfg; now = time.time()
        free_v, free_r = self.measure(self.sampler.latest())
        heavy = [l for l in self.active if l.heavy]; held_up = False
        for w in sorted(self.queue, key=lambda l: (-l.priority, l.t_queued)):
            why = []
            if w.heavy and len(heavy) >= cfg["compute_slots"]: why.append("the card is busy with " + ", ".join(l.name for l in heavy))
            nv, nr = self.need(w)
            if nv > free_v: why.append(f"needs {nv:.1f} GB of card memory and {max(free_v, 0):.1f} is free"); self.unload_idle(nv, w.service)
            if nr > free_r: why.append(f"needs {nr:.1f} GB of RAM and {max(free_r, 0):.1f} is free")
            note = ""
            if why and not self.active and now - w.t_queued > cfg["alone_grace_s"]:
                note = "over budget: nothing in the queue holds the room, something outside it does"; why = []      # waiting on outsiders forever helps nobody
            elif not why and held_up: why = ["an older job is waiting for room"]
            if why:
                w.reason = "; ".join(why)
                if w.sent != w.reason: w.sent = w.reason; self.tell(w, {"status": "queued", "reason": w.reason})
                if now - w.t_queued > cfg["max_bypass_min"] * 60: held_up = True      # after this long, nobody jumps ahead of it any more
                continue
            self.queue.remove(w); self.active.append(w); w.t_granted = now; free_v -= nv; free_r -= nr
            if w.heavy: heavy.append(w)
            self.log(f"granted #{w.id} {w.name} after {_age(now - w.t_queued)}" + (f" ({note})" if note else ""))
            self.tell(w, {"status": "granted", "lease": w.id, "note": note})

    def report(self):
        now = time.time()
        return {**self.view,
                "active": [{"id": l.id, "name": l.name, "host": l.host, "held": now - l.t_granted, "vram": l.vram, "ram": l.ram, "m_vram": l.m_vram, "m_ram": l.m_ram,
                            "heavy": l.heavy, "priority": l.priority, "cmd": l.cmd} for l in self.active],
                "queue": [{"id": l.id, "name": l.name, "host": l.host, "waited": now - l.t_queued, "vram": l.vram, "ram": l.ram, "heavy": l.heavy, "priority": l.priority,
                           "reason": l.reason} for l in sorted(self.queue, key=lambda l: (-l.priority, l.t_queued))]}


def cmd_daemon(a):
    if _connect() is not None and not os.environ.get("GPUQ_FAKE"): sys.exit("a gpu daemon is already running on this port")
    d = Daemon(); d.log(f"gpu daemon starting, state in {STATE}")
    try: d.serve()
    except KeyboardInterrupt: d.log("stopped")


def cmd_autostart(a):
    """Start the daemon at login (Windows Startup folder or Linux systemd --user unit)."""
    if not WIN:
        unit_dir = os.path.expanduser("~/.config/systemd/user")
        target = os.path.join(unit_dir, "gpuq.service")
        if a.remove:
            subprocess.run(["systemctl", "--user", "disable", "--now", "gpuq.service"], check=False)
            if os.path.exists(target): os.remove(target)
            print("removed", target); return
        os.makedirs(unit_dir, exist_ok=True)
        open(target, "w").write(
            "[Unit]\nDescription=GPU Queue Daemon (gpuq)\n\n"
            f"[Service]\nExecStart={sys.executable} \"{os.path.abspath(__file__)}\" daemon\nRestart=always\nRestartSec=3\n\n"
            "[Install]\nWantedBy=default.target\n"
        )
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "enable", "--now", "gpuq.service"], check=False)
        print("wrote and enabled", target); return
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe"); target = os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs\Startup\gpu-daemon.cmd")
    if a.remove:
        if os.path.exists(target): os.remove(target)
        print("removed", target); return
    open(target, "w").write(f'@start "" "{pyw if os.path.exists(pyw) else sys.executable}" "{os.path.abspath(__file__)}" daemon\n'); print("wrote", target)


def main():
    ap = argparse.ArgumentParser(prog="gpu", description="One-machine orchestrator for the graphics card and memory.")
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run", help="wait for room, then run a command")
    r.add_argument("--name", help="job name; sizes are learned per name (default: the script's name)")
    r.add_argument("--vram", type=float, help="card memory it needs, GB"); r.add_argument("--ram", type=float, help="system memory it needs, GB")
    r.add_argument("--heavy", action="store_true", help="needs the card to itself"); r.add_argument("--light", action="store_true", help="may share the card with a heavy job")
    r.add_argument("--priority", type=int, default=0, help="higher goes first"); r.add_argument("--service", help="model server from gpu.toml whose memory this job uses")
    r.add_argument("--strict", action="store_true", help="fail when the daemon is not running, instead of running anyway")
    r.add_argument("--retries", type=int, default=0, help="rerun the command this many times if it fails")
    r.add_argument("--watch", help="a file the job writes to; with --stall, a hang detector"); r.add_argument("--stall", type=float, default=0, help="minutes of silence in --watch that count as a hang")
    r.add_argument("cmd", nargs=argparse.REMAINDER); r.set_defaults(fn=cmd_run)
    p = sub.add_parser("ps", help="show the queue"); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_ps)
    sub.add_parser("learned", help="show learned job sizes").set_defaults(fn=cmd_learned)
    sub.add_parser("daemon", help="run the daemon").set_defaults(fn=cmd_daemon)
    s = sub.add_parser("autostart", help="start the daemon at login"); s.add_argument("--remove", action="store_true"); s.set_defaults(fn=cmd_autostart)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
