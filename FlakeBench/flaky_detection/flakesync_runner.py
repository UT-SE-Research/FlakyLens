# FlakeSync steps 1-2 (concurrentfind, delaylocs) on every validated
# Async-category test (FlakeBench category 0). Google Colab, CPU runtime.
# Uses validation_all98.csv (all 98 projects). Resumable.
import os, re, glob, time, shutil, subprocess
import pandas as pd

VALID_ALL = "/content/validation_all98.csv"          # upload this first
OUT  = "/content/flakesync"
WORK = "/content/fs_work"
PLUGIN = "edu.utexas.ece:flakesync-maven-plugin:1.0-SNAPSHOT"
os.makedirs(f"{OUT}/logs", exist_ok=True)

SKIP = ("-B -Dstyle.color=never -Dmaven.javadoc.skip=true -Drat.skip=true -Dcheckstyle.skip=true "
        "-Denforcer.skip=true -Dlicense.skip=true -Dspotbugs.skip=true -Dpmd.skip=true -Djacoco.skip=true")

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
def read_log(p):
    return ANSI.sub("", open(p, errors="replace").read()) if os.path.exists(p) else ""

def sh(cmd, log, timeout=3600):
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n"); f.flush()
        try:
            return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            f.write("\n### TIMEOUT\n"); return -9

def set_java(v):
    home = {8: "/usr/lib/jvm/java-8-openjdk-amd64", 11: "/usr/lib/jvm/java-11-openjdk-amd64"}[v]
    binj = f"{home}/jre/bin/java" if v == 8 else f"{home}/bin/java"
    if not os.path.exists(binj):
        subprocess.run("apt-get -qq update >/dev/null; apt-get -qq install -y openjdk-8-jdk openjdk-11-jdk maven >/dev/null",
                       shell=True)
    subprocess.run(["update-alternatives", "--set", "java", binj], capture_output=True)
    os.environ["JAVA_HOME"] = home

def git(repo, *args):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout

# ---------- build the FlakeSync plugin once (SNAPSHOT, not on Maven Central) ----------
def build_flakesync(java=8):
    m2 = os.path.expanduser("~/.m2/repository/edu/utexas/ece/flakesync-maven-plugin/1.0-SNAPSHOT")
    if os.path.isdir(m2):
        print("FlakeSync plugin already installed"); return True
    set_java(java)
    log = f"{OUT}/logs/_build_flakesync.log"
    if not os.path.exists("/content/FlakeSync"):
        sh("git clone -q https://github.com/UT-SE-Research/FlakeSync /content/FlakeSync", log)
    sh(f"cd /content/FlakeSync && mvn install -DskipTests {SKIP}", log)
    ok = os.path.isdir(m2)
    print("FlakeSync plugin installed" if ok else f"FlakeSync build FAILED, see {log}")
    return ok

# ---------- one Async test ----------
def fq_name(root, sha, path, test_name):
    _, content = git(root, "show", f"{sha}:{path}")
    m = re.search(r"^\s*package\s+([\w.]+)\s*;", content, flags=re.M)
    cls = path.rsplit("/", 1)[-1].removesuffix(".java")
    return f"{(m.group(1) + '.') if m else ''}{cls}#{test_name.split('.')[-1]}"

def count_lines(pattern):
    files = glob.glob(pattern, recursive=True)
    n = sum(sum(1 for l in open(f, errors="replace") if l.strip()) for f in files)
    return n, files

def run_async(slug, sha, module, path, test_name, java=8, installed=None):
    name = slug.replace("/", "_")
    root = f"{WORK}/{name}"
    wd = root if module == "." else f"{root}/{module}"
    set_java(java); t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(root):
        sh(f"git clone -q https://github.com/{slug} {root}", f"{OUT}/logs/{name}_git.log")
    sh(f"git -C {root} checkout -q -f {sha}", f"{OUT}/logs/{name}_git.log")
    fq = fq_name(root, sha, path, test_name)
    tag = re.sub(r"[^\w.-]", "_", f"{name}__{fq}__j{java}")
    L = lambda step: f"{OUT}/logs/{tag}_{step}.log"
    for step in ("install", "concurrentfind", "delaylocs"):
        if os.path.exists(L(step)): os.remove(L(step))
    res = {"slug": slug, "sha": sha, "module": module, "test": fq, "java": java,
           "status": None, "concurrent_methods": None, "delay_locations": None, "minutes": None}

    key = (sha, java)
    if installed is not None and key not in installed:            # README: install the test project first
        sh(f"cd {root} && mvn clean install -DskipTests {SKIP}", L("install"))
        installed[key] = "BUILD FAILURE" not in read_log(L("install"))
    if installed is not None and not installed.get(key, True):
        res.update(status="PROJECT_BUILD_FAILED", minutes=round((time.time() - t0) / 60, 1)); return res

    pl = "" if module == "." else f"-pl {module}"
    shutil.rmtree(f"{wd}/.flakesync", ignore_errors=True)
    sh(f"cd {root} && mvn {PLUGIN}:concurrentfind '-Dflakesync.testName={fq}' {pl} {SKIP}", L("concurrentfind"))
    n_conc, _ = count_lines(f"{wd}/.flakesync/**/*ResultMethods.txt")
    if "BUILD FAILURE" in read_log(L("concurrentfind")) and n_conc == 0:
        res.update(status="CONCURRENTFIND_FAILED", concurrent_methods=0, minutes=round((time.time() - t0) / 60, 1))
        return res

    sh(f"cd {root} && mvn {PLUGIN}:delaylocs '-Dflakesync.testName={fq}' {pl} {SKIP}", L("delaylocs"), timeout=5400)
    n_loc, _ = count_lines(f"{wd}/.flakesync/**/*Locations.txt")
    if n_loc > 0:
        status = "REPRODUCED"                       # a delay location makes the test fail
    elif "BUILD FAILURE" in read_log(L("delaylocs")) or "### TIMEOUT" in read_log(L("delaylocs")):
        status = "DELAYLOCS_FAILED_OR_TIMEOUT"
    elif n_conc == 0:
        status = "NO_CONCURRENT_METHODS"
    else:
        status = "NOT_REPRODUCED"
    res.update(status=status, concurrent_methods=n_conc, delay_locations=n_loc,
               minutes=round((time.time() - t0) / 60, 1))
    # keep FlakeSync's outputs for this test
    dst = f"{OUT}/outputs/{tag}"
    if os.path.isdir(f"{wd}/.flakesync"):
        shutil.copytree(f"{wd}/.flakesync", dst, dirs_exist_ok=True)
    return res

# ---------- all validated Async tests (resumable) ----------
def run_all_async():
    if not build_flakesync():
        return
    v = pd.read_csv(VALID_ALL)
    a = v[(v["category"] == 0) & v["status"].astype(str).str.startswith(("EXACT", "REFORMATTED"))].copy()
    total_async = int((v["category"] == 0).sum())
    print(f"Async tests in FlakeBench: {total_async} | validated with a commit: {len(a)}", flush=True)

    out_csv = f"{OUT}/flakesync_results.csv"
    done = set()
    if os.path.exists(out_csv):
        r = pd.read_csv(out_csv)
        done = set(zip(r["slug"], r["sha"], r["module"], r["file"], r["test_name"]))
    k = len(done)
    for slug, grp in a.groupby("slug"):
        installed = {}
        for _, t in grp.iterrows():
            key = (t["slug"], t["sha"], t["module"], t["file"], t["test_name"])
            if key in done:
                continue
            res = run_async(t["slug"], t["sha"], t["module"], t["file"], t["test_name"], java=8, installed=installed)
            if res["status"] in ("PROJECT_BUILD_FAILED", "CONCURRENTFIND_FAILED"):
                res = run_async(t["slug"], t["sha"], t["module"], t["file"], t["test_name"], java=11, installed=installed)
            res.update(file=t["file"], test_name=t["test_name"], match_type=t["status"])
            pd.DataFrame([res]).to_csv(out_csv, mode="a", index=False, header=not os.path.exists(out_csv))
            k += 1
            print(f"[{k}/{len(a)}] {res['test']}: {res['status']} conc={res['concurrent_methods']} "
                  f"locs={res['delay_locations']} ({res['minutes']} min)", flush=True)
        shutil.rmtree(f"{WORK}/{slug.replace('/', '_')}", ignore_errors=True)

def report_async():
    r = pd.read_csv(f"{OUT}/flakesync_results.csv")
    print("Async tests run:", len(r))
    print(r["status"].value_counts().to_string())
    return r

print("FlakeSync runner loaded. Upload validation_all98.csv to /content, then call run_all_async().")
