# Task 3 runner: iDFlakies (OD) + NonDex (ID) on every validated
# (project, commit, module) combination from flakebench_validated.csv
# Google Colab, CPU runtime. Results are saved after every combination.

import os, re, json, time, shutil, subprocess
import pandas as pd

BASE = "https://raw.githubusercontent.com/UT-SE-Research/FlakyLens/main/FlakeBench/"
fb = pd.read_csv(BASE + "FlakeBench_dataset.csv")
VALIDATED = "/content/flakebench_validated.csv"      # upload this first
OUT = "/content/task3"
WORK = "/content/work"
os.makedirs(f"{OUT}/logs", exist_ok=True)

# time limits per step (seconds); a step that runs longer is stopped and recorded
TIMEOUT = {"clone": 1800, "install": 1800, "baseline": 1200, "nondex": 1800, "idflakies": 1800}

SUMMARY_COLS = ["slug", "sha", "module", "java", "status", "tests_run", "baseline_fail", "ID", "OD", "NOD",
                "idflakies_crashed", "rounds", "nondex_timeout", "idflakies_timeout", "minutes"]   # fixed column order

def rounds_for(n_tests):
    """fewer iDFlakies rounds for big modules, so one module cannot block the run for hours"""
    return 10 if n_tests <= 500 else (5 if n_tests <= 2000 else 3)

SKIP = ("-B -Dstyle.color=never -Dmaven.javadoc.skip=true -Drat.skip=true -Dcheckstyle.skip=true "
        "-Denforcer.skip=true -Dlicense.skip=true -Dspotbugs.skip=true -Dpmd.skip=true -Djacoco.skip=true")

# ---------- helpers ----------
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
def read_log(p):
    return ANSI.sub("", open(p, errors="replace").read()) if os.path.exists(p) else ""

def sh(cmd, log, timeout=2400):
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
    subprocess.run(["update-alternatives", "--set", "java", binj], capture_output=True)  # iDFlakies needs the SYSTEM default
    os.environ["JAVA_HOME"] = home

def last_summary(log):
    hits = re.findall(r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)\s*$", read_log(log), flags=re.M)
    return tuple(map(int, hits[-1])) if hits else None

def fb_labels(fbp, fq):
    fq = fq.replace("#", ".")
    cls_meth, meth = ".".join(fq.split(".")[-2:]), fq.split(".")[-1]
    hit = fbp[(fbp["test_name"] == cls_meth) | fbp["test_name"].str.endswith("." + cls_meth) |
              (fbp["test_name"].str.match(r"^[0-9a-f]{40}\.") & (fbp["test_name"].str.split(".").str[-1] == meth))]
    return sorted(set(hit["category"].astype(int)))

def verdict(cats):
    if not cats: return "NEW"
    flaky, nonflaky = any(c != 5 for c in cats), 5 in cats
    return "CONTRADICTORY (flaky+nonflaky)" if flaky and nonflaky else ("LABELLED_NONFLAKY" if nonflaky else "KNOWN_FLAKY")

# ---------- one combination ----------
def run_combo(slug, sha, module, java=8, rounds=None, installed=None):
    name = slug.replace("/", "_")
    root = f"{WORK}/{name}"
    wd = root if module == "." else f"{root}/{module}"
    tag = f"{name}__{module.replace('/', '_')}__j{java}"
    L = lambda step: f"{OUT}/logs/{tag}_{step}.log"
    for step in ("baseline", "nondex", "idflakies", "install"):
        if os.path.exists(L(step)): os.remove(L(step))
    set_java(java); t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(root):
        sh(f"git clone -q https://github.com/{slug} {root}", L("git"), timeout=TIMEOUT["clone"])
    sh(f"git -C {root} checkout -q -f {sha}", L("git"))
    summ = {"slug": slug, "sha": sha, "module": module, "java": java, "status": "OK", "tests_run": None,
            "baseline_fail": None, "ID": 0, "OD": 0, "NOD": 0, "idflakies_crashed": False,
            "rounds": None, "nondex_timeout": False, "idflakies_timeout": False, "minutes": None}
    if not os.path.isdir(wd):
        summ.update(status="MODULE_MISSING", minutes=round((time.time() - t0) / 60, 1)); return summ, None
    if not os.path.exists(f"{wd}/pom.xml"):                        # e.g. a Gradle project: Maven plugins cannot run
        summ.update(status="NOT_MAVEN", minutes=round((time.time() - t0) / 60, 1)); return summ, None
    if module != "." and installed is not None and (sha, java) not in installed:
        sh(f"cd {root} && mvn -q install -DskipTests {SKIP}", L("install"), timeout=TIMEOUT["install"])
        installed.add((sha, java))
    sh(f"cd {wd} && mvn test -Dmaven.test.failure.ignore=true {SKIP}", L("baseline"), timeout=TIMEOUT["baseline"])
    base = last_summary(L("baseline"))
    if "### TIMEOUT" in read_log(L("baseline")):
        summ.update(status="BASELINE_TIMEOUT", minutes=round((time.time() - t0) / 60, 1)); return summ, None
    if not base:
        summ.update(status="BUILD_FAILED", minutes=round((time.time() - t0) / 60, 1)); return summ, None
    summ.update(tests_run=base[0], baseline_fail=base[1] + base[2])
    if base[0] == 0 or (base[1] + base[2]) > 0.5 * base[0]:   # broken environment (e.g. needs Docker/DB): skip the tools
        summ.update(status="BASELINE_MOSTLY_FAILING", minutes=round((time.time() - t0) / 60, 1)); return summ, None

    sh(f"cd {wd} && rm -rf .nondex && mvn edu.illinois:nondex-maven-plugin:2.1.7:nondex {SKIP}", L("nondex"),
       timeout=TIMEOUT["nondex"])
    txt = read_log(L("nondex"))
    tail = txt.split("Across all seeds:")[-1].split("Test results can be found")[0] if "Across all seeds:" in txt else ""
    id_tests = [l.split("[INFO]")[-1].strip() for l in tail.splitlines() if "#" in l]

    rounds = rounds or rounds_for(base[0])
    sh(f"cd {wd} && rm -rf .dtfixingtools && mvn edu.illinois.cs:idflakies-maven-plugin:2.0.0:detect "
       f"-Ddetector.detector_type=random-class-method -Ddt.randomize.rounds={rounds} "
       f"-Ddt.detector.original_order.all_must_pass=false {SKIP}", L("idflakies"), timeout=TIMEOUT["idflakies"])
    fl = f"{wd}/.dtfixingtools/detection-results/flaky-lists.json"
    dts = json.load(open(fl)).get("dts", []) if os.path.exists(fl) else []

    fbp = fb[fb["project"] == name]
    rows = [{"slug": slug, "sha": sha, "module": module, "tool": "NonDex", "type": "ID", "test": t} for t in id_tests] + \
           [{"slug": slug, "sha": sha, "module": module, "tool": "iDFlakies", "type": d.get("type"), "test": d.get("name")}
            for d in dts]
    det = pd.DataFrame(rows, columns=["slug", "sha", "module", "tool", "type", "test"])
    if len(det):
        det["fb_categories"] = det["test"].apply(lambda t: fb_labels(fbp, t))
        det["verdict"] = det["fb_categories"].apply(verdict)
    summ.update(ID=len(id_tests), OD=sum(d.get("type") == "OD" for d in dts),
                NOD=sum(d.get("type") == "NOD" for d in dts),
                idflakies_crashed="Non-zero exit code" in read_log(L("idflakies")),
                rounds=rounds,
                nondex_timeout="### TIMEOUT" in read_log(L("nondex")),
                idflakies_timeout="### TIMEOUT" in read_log(L("idflakies")),
                minutes=round((time.time() - t0) / 60, 1))
    return summ, det

# ---------- all combinations (resumable; split across notebooks with part/parts) ----------
def run_all(part=0, parts=1):
    t2 = pd.read_csv(VALIDATED)
    pref = set(fb.loc[fb["test_name"].str.match(r"^[0-9a-f]{40}\."), "project"])
    combos = t2.groupby(["slug", "sha", "module"]).size().rename("n").reset_index()
    combos["project"] = combos["slug"].str.replace("/", "_", n=1)
    proj = combos.groupby("slug").agg(n=("n", "sum"),
                                      prefixed=("project", lambda s: s.iloc[0] in pref),
                                      single=("module", lambda m: bool((m == ".").all())))
    # order: projects with SHA-prefixed OD tests first, then single-module, then smaller first
    proj = proj.sort_values(["prefixed", "single", "n"], ascending=[False, False, True])
    slugs = list(proj.index)[part::parts]

    summary_csv, det_csv = f"{OUT}/summary_part{part}.csv", f"{OUT}/detections_part{part}.csv"
    done = set()
    if os.path.exists(summary_csv):
        s = pd.read_csv(summary_csv)
        done = set(zip(s["slug"], s["sha"], s["module"]))
    total = int(combos["slug"].isin(slugs).sum()); k = len(done)
    print(f"part {part}/{parts}: {len(slugs)} projects, {total} combinations, {len(done)} already done", flush=True)

    for slug in slugs:
        installed = set()
        for _, c in combos[combos["slug"] == slug].sort_values("n").iterrows():
            key = (c["slug"], c["sha"], c["module"])
            if key in done:
                continue
            summ, det = run_combo(*key, java=8, installed=installed)
            if summ["status"] == "BUILD_FAILED":                     # retry once with Java 11
                summ, det = run_combo(*key, java=11, installed=installed)
            pd.DataFrame([summ]).reindex(columns=SUMMARY_COLS).to_csv(summary_csv, mode="a", index=False,
                                                                       header=not os.path.exists(summary_csv))
            if det is not None and len(det):
                det.to_csv(det_csv, mode="a", index=False, header=not os.path.exists(det_csv))
            k += 1
            print(f"[{k}/{total}] {slug} {c['module']}: {summ['status']} tests={summ['tests_run']} "
                  f"ID={summ['ID']} OD={summ['OD']} NOD={summ['NOD']} ({summ['minutes']} min)", flush=True)
        shutil.rmtree(f"{WORK}/{slug.replace('/', '_')}", ignore_errors=True)   # free disk space

# ---------- combined report over all parts ----------
def report():
    import glob
    S = pd.concat([pd.read_csv(f) for f in glob.glob(f"{OUT}/summary_part*.csv")], ignore_index=True)
    dfiles = glob.glob(f"{OUT}/detections_part*.csv")
    D = pd.concat([pd.read_csv(f) for f in dfiles], ignore_index=True) if dfiles else pd.DataFrame()
    # relabel earlier BUILD_FAILED rows whose log shows there was no pom.xml (Gradle or other build tool)
    def _no_pom(r):
        tag = f"{r['slug'].replace('/', '_')}__{str(r['module']).replace('/', '_')}__j8"
        return "there is no POM in this directory" in read_log(f"{OUT}/logs/{tag}_baseline.log")
    for i in S.index[S["status"] == "BUILD_FAILED"]:
        if _no_pom(S.loc[i]):
            S.loc[i, "status"] = "NOT_MAVEN"
    # rows from before the "broken baseline" rule: more than half of the tests fail without any shuffling
    tr = pd.to_numeric(S["tests_run"], errors="coerce"); bfail = pd.to_numeric(S["baseline_fail"], errors="coerce")
    S.loc[(S["status"] == "OK") & (tr > 0) & (bfail > 0.5 * tr), "status"] = "BASELINE_MOSTLY_FAILING"
    # a single module may have been attempted with Java 8 and Java 11: keep the last attempt
    S = S.drop_duplicates(["slug", "sha", "module"], keep="last")
    ok = S[S["status"] == "OK"]
    print("combinations attempted:", len(S), "| built and ran:", len(ok),
          "| projects:", ok["slug"].nunique())
    print(S["status"].value_counts().to_string())
    print("tests executed:", int(ok["tests_run"].sum()))
    print("ID:", int(ok["ID"].sum()), "| OD:", int(ok["OD"].sum()), "| NOD:", int(ok["NOD"].sum()))
    if len(D):
        okkeys = set(zip(ok["slug"], ok["sha"], ok["module"]))
        D = D[[k in okkeys for k in zip(D["slug"], D["sha"], D["module"])]]
        D = D.drop_duplicates(["slug", "sha", "module", "tool", "test"])
        print(pd.crosstab(D["type"], D["verdict"], margins=True))
    return S, D

# ---------- re-run real build failures (after the settings.xml http fix) and chosen extra combinations ----------
def rerun(part, extra=()):
    """Removes BUILD_FAILED rows (not NOT_MAVEN) and any `extra` (slug, sha, module) keys from this part's files,
    keeps backups, then runs run_all(part) again so only those are redone."""
    S, _ = report()
    keys = set(zip(S.loc[S["status"] == "BUILD_FAILED", "slug"], S.loc[S["status"] == "BUILD_FAILED", "sha"],
                   S.loc[S["status"] == "BUILD_FAILED", "module"])) | set(extra)
    for kind in ("summary", "detections"):
        f = f"{OUT}/{kind}_part{part}.csv"
        if os.path.exists(f):
            shutil.copy(f, f"{OUT}/{kind}_part{part}_backup.csv")
            t = pd.read_csv(f)
            t[[k not in keys for k in zip(t["slug"], t["sha"], t["module"])]].to_csv(f, index=False)
    print("re-running", len(keys), "combinations")
    run_all(part=part, parts=3)

print("Task 3 runner loaded. Upload flakebench_validated.csv to /content, then call run_all().")
