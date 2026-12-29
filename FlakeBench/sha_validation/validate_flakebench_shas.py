# ============================================================
# FlakeBench SHA validation (Task 1) and validated dataset export (Task 2)
# ============================================================
import os, re, time, subprocess
import pandas as pd

BASE = "https://raw.githubusercontent.com/UT-SE-Research/FlakyLens/main/FlakeBench/"

# ---------- Load data ----------
fb  = pd.read_csv(BASE + "FlakeBench_dataset.csv")
sha = pd.read_csv(BASE + "filtered_tests_with_owner_sha.csv", header=None, names=["slug", "shas"])  # file has no header
sha["sha_list"] = sha["shas"].str.split(";")
sha["n_shas"]   = sha["sha_list"].apply(len)
sha["n_unique"] = sha["sha_list"].apply(lambda l: len(set(l)))
sha["project"]  = sha["slug"].str.replace("/", "_", n=1)
# naming inconsistency: FlakeBench uses the repo name without the owner for this one
sha.loc[sha["project"] == "commercetools_commercetools-project-sync", "project"] = "commercetools-project-sync"

overview = (sha.set_index("project")[["slug", "n_shas", "n_unique"]]
              .join(fb.groupby("project").size().rename("n_tests")))

# ---------- git helpers ----------
def git(repo, *args):
    # errors="replace": some repos contain non-UTF-8 files (e.g. xtext-core)
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout

def clone(slug, project):
    """Full clone (partial clones are far too slow for history searches)."""
    path = f"/content/repos/{project}"
    if not os.path.exists(path):
        subprocess.run(["git", "clone", "-q", "--no-checkout", f"https://github.com/{slug}", path])
    return path

def sha_exists(repo, s):
    return git(repo, "cat-file", "-e", f"{s}^{{commit}}")[0] == 0

def module_of(path):
    return path.split("/src/test/")[0] if "/src/test/" in path else "."

# ---------- code comparison ----------
def strip_code(code):
    """Remove comments, annotations and all whitespace."""
    code = re.sub(r"//[^\n]*", "", str(code))
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"@\w+(\([^)]*\))?", "", code)
    return re.sub(r"\s+", "", code)

def norm_lines(code):
    """Each line without spaces/comments; drop blank lines, annotations and lone braces."""
    code = re.sub(r"/\*.*?\*/", "", str(code), flags=re.S)
    out = []
    for l in code.splitlines():
        l = re.sub(r"\s+", "", re.sub(r"//.*", "", l))
        if l and not l.startswith("@") and l not in "{}":
            out.append(l)
    return out

def containment(fb_code, repo_code):
    """Share of FlakeBench's lines that also appear in the repo's method (0..1)."""
    a, b = norm_lines(fb_code), set(norm_lines(repo_code))
    return sum(x in b for x in a) / len(a) if a else 0.0

# ---------- locating a test ----------
def find_test(repo, s, test_name):
    cls = None
    if "." in test_name:
        cls, method = test_name.rsplit(".", 1)
        cls = cls.split(".")[-1]
        if re.fullmatch(r"[0-9a-f]{40}", cls):       # data error: SHA in place of class name
            cls = None
    else:
        method = test_name
    def grep(pathspec):
        _, out = git(repo, "grep", "-l", "-E", rf"\b{re.escape(method)}\s*\(", s, "--", pathspec)
        return [l.split(":", 1)[1] for l in out.splitlines()]
    files = grep(f"*{cls}.java") if cls else []
    if not files:                       # no class name, or the method is inherited from a parent class
        files = grep("*.java")
    return [f for f in files if "test" in f.lower()]     # any test folder: test/, tests/, itest/, androidTest/ ...

def extract_methods(text, method):
    """Every DECLARATION of `method` (any return type, all overloads), cut to its closing brace."""
    out = []
    for m in re.finditer(rf"\b{re.escape(method)}\s*\(", text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        before = text[line_start:m.start()].strip()
        if not before or before.endswith((".", "=", "(", ",", "return", "new", "!", "&&", "||")):
            continue                                   # a call, not a declaration
        k, depth = m.end(), 1                          # skip to the matching ')'
        while k < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[k], 0); k += 1
        mm = re.match(r"\s*(throws[^{;]*)?\{", text[k:k + 300])
        if not mm:
            continue                                   # abstract method or a call
        i, depth = k + mm.end() - 1, 0
        for j in range(i, len(text)):
            if text[j] == "{": depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[line_start:j + 1]); break
    return out

# ---------- validate one project ----------
def validate_project(project):
    row  = sha[sha["project"] == project].iloc[0]
    repo = clone(row["slug"], project)
    if git(repo, "rev-parse", "--git-dir")[0] != 0:          # clone failed: repo deleted/renamed/private
        return pd.DataFrame([{"project": project, "slug": row["slug"], "test_name": t["test_name"],
                              "category": t["category"], "status": "REPO_UNAVAILABLE"}
                             for _, t in fb[fb["project"] == project].iterrows()]), []
    cands   = list(dict.fromkeys(row["sha_list"]))
    missing = [s for s in cands if not sha_exists(repo, s)]
    cands   = [s for s in cands if s not in missing]
    rows = []
    for _, t in fb[fb["project"] == project].iterrows():
        method = t["test_name"].split(".")[-1]
        target = strip_code(t["full_code"])
        best = {"status": "NOT_FOUND", "sha": None, "file": None, "score": 0.0}
        for s in cands:
            for f in find_test(repo, s, t["test_name"]):
                _, content = git(repo, "show", f"{s}:{f}")
                ms = extract_methods(content, method)
                if any(strip_code(m) == target for m in ms):
                    best = {"status": "EXACT", "sha": s, "file": f, "score": 1.0}; break
                sc = round(max([containment(t["full_code"], m) for m in ms], default=0.0), 2)
                if ms and (best["status"] == "NOT_FOUND" or sc > best["score"]):
                    best = {"status": "FOUND_DIFFERENT", "sha": s, "file": f, "score": sc}
            if best["status"] == "EXACT":
                break
        is_test = bool(re.search(r"@(Test|ParameterizedTest|RepeatedTest)\b", str(t["full_code"]))) \
                  or method.startswith("test")
        cls = t["test_name"].rsplit(".", 1)[0].split(".")[-1] if "." in t["test_name"] else None
        rows.append({"project": project, "slug": row["slug"], "test_name": t["test_name"],
                     "category": t["category"], "is_test_method": is_test, **best,
                     "in_class_file": bool(best["file"] and cls and best["file"].endswith(f"/{cls}.java")),
                     "module": module_of(best["file"]) if best["file"] else None})
    return pd.DataFrame(rows), missing

# ---------- batch: resumes from the CSV, saves after every project ----------
BIG = {"apache_hadoop", "androidx_androidx", "wildfly_wildfly", "apache_pulsar",
       "neo4j_neo4j", "apache_camel", "apache_ignite-3", "elastic_elasticsearch"}

COLS = ["project", "slug", "test_name", "category", "is_test_method", "status",
        "sha", "file", "score", "in_class_file", "module", "missing_shas"]   # fixed column order

def run_batch(out_csv="validation_all.csv", skip=BIG):
    done = set(pd.read_csv(out_csv)["project"]) if os.path.exists(out_csv) else set()
    for p in overview.sort_values("n_tests").index:
        if p in done or p in skip:
            continue
        t0 = time.time()
        try:
            r, miss = validate_project(p)
            n_cands = len(set(sha[sha["project"] == p].iloc[0]["sha_list"]))
            if miss and len(miss) == n_cands:
                r["status"] = "ALL_SHAS_MISSING"
            r["missing_shas"] = len(miss)
            r.reindex(columns=COLS).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
            print(f"{p:42s} tests={len(r):4d} " + " ".join(f"{k}={n}" for k, n in r["status"].value_counts().items())
                  + f" ({time.time()-t0:.0f}s)")
        except Exception as e:
            print(f"{p:42s} ERROR: {e}")

def summary(out_csv="validation_all.csv"):
    v = pd.read_csv(out_csv)
    v["flaky"] = v["category"] != 5
    print("projects:", v["project"].nunique(), "| tests:", len(v))
    print(pd.crosstab(v["flaky"], v["status"], margins=True))
    print("\nNot real test methods:", (v["is_test_method"].astype(str) == "False").sum())
    print("Duplicate (project, test_name) rows:", v.duplicated(["project", "test_name"]).sum())
    return v

print("Setup done:", len(fb), "tests,", len(sha), "projects")


# ============================================================
# Second pass: listed SHA's PARENT commit, and reformatted code
# ============================================================
def strip_loose(code):
    """Like strip_code, but also ignores parentheses (FlakeBench code was sometimes re-printed with extra ones)."""
    return strip_code(code).replace("(", "").replace(")", "")

def recheck(row):
    """For a test that is not EXACT: try the listed SHAs and their parent commits, exact or reformatted."""
    p, repo = row["project"], f"/content/repos/{row['project']}"
    t = fb[(fb["project"] == p) & (fb["test_name"] == row["test_name"])].iloc[0]
    method = row["test_name"].split(".")[-1]
    target, loose = strip_code(t["full_code"]), strip_loose(t["full_code"])
    for s in dict.fromkeys(sha[sha["project"] == p].iloc[0]["sha_list"]):
        for label, c in (("SHA", s), ("PARENT", s + "^")):
            if git(repo, "rev-parse", "--verify", "-q", c + "^{commit}")[0] != 0:
                continue
            for f in find_test(repo, c, row["test_name"]):
                _, content = git(repo, "show", f"{c}:{f}")
                for m in extract_methods(content, method):
                    full = git(repo, "rev-parse", c)[1].strip()
                    if strip_code(m) == target:
                        return f"EXACT_{label}", full, f
                    if strip_loose(m) == loose:
                        return f"REFORMATTED_{label}", full, f
    return row["status"], row["sha"], row["file"]

def second_pass(in_csv="validation_all.csv", out_csv="validation_v2.csv"):
    v = pd.read_csv(in_csv)
    todo = v["status"].isin(["FOUND_DIFFERENT", "NOT_FOUND"])
    if todo.any():
        new = v[todo].apply(recheck, axis=1, result_type="expand")
        v.loc[todo, ["status", "sha", "file"]] = new.values
    v.loc[v["status"] == "EXACT", "status"] = "EXACT_SHA"
    v["module"] = v["file"].apply(lambda f: module_of(f) if isinstance(f, str) else None)
    v.to_csv(out_csv, index=False)
    return v

# ============================================================
# Task 2 export: slug, sha, module, fully-qualified test name
# ============================================================
_pkg = {}
def fq_test(row):
    key = (row["project"], row["sha"], row["file"])
    if key not in _pkg:
        _, content = git(f"/content/repos/{row['project']}", "show", f"{row['sha']}:{row['file']}")
        m = re.search(r"^\s*package\s+([\w.]+)\s*;", content, flags=re.M)
        _pkg[key] = m.group(1) if m else ""
    cls = row["file"].rsplit("/", 1)[-1].removesuffix(".java")
    pkg = _pkg[key]
    return f"{pkg + '.' if pkg else ''}{cls}#{row['test_name'].split('.')[-1]}"

def export_validated(v, out_csv="flakebench_validated.csv"):
    v = v.copy()
    v["flaky"] = v["category"] != 5
    ok = v["status"].astype(str).str.startswith(("EXACT", "REFORMATTED"))
    val = v[ok].copy()
    val["fq_test_name"] = val.apply(fq_test, axis=1)
    out = (val.rename(columns={"status": "match_type"})
              [["slug", "sha", "module", "fq_test_name", "test_name", "match_type", "category", "flaky"]]
              .drop_duplicates(["slug", "sha", "module", "fq_test_name"]))
    out.to_csv(out_csv, index=False)
    return out

# ------------------------------------------------------------
# Full pipeline (in Google Colab):
#   run_batch(skip=set())                       # first pass, all 98 projects -> validation_all.csv
#   v = second_pass()                           # parent commit / reformatted -> validation_v2.csv
#   export_validated(v)                         # Task 2 file -> flakebench_validated.csv
# ------------------------------------------------------------
