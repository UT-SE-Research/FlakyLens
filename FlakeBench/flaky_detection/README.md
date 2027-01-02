# Finding flaky tests in FlakeBench projects (iDFlakies, NonDex, FlakeSync)

This folder has the results of running three flaky-test tools on the FlakeBench projects.

- **iDFlakies** and **NonDex** were run on every project, commit and module that was validated in
  `FlakeBench/sha_validation/flakebench_validated.csv`.
- **FlakeSync** (its first two steps) was run on every Async test (category 0) that has a validated commit.

## Files

| File | What it is |
|---|---|
| `task3_runner.py` | The script that ran the normal tests, NonDex and iDFlakies on each module, and compared the flaky tests it found with FlakeBench (written for Google Colab) |
| `flakesync_runner.py` | The script that ran FlakeSync's first two steps on each Async test (written for Google Colab) |
| `task3_summary_all.csv` | One row for each project, commit and module: whether it ran, how many tests ran and failed normally, how many flaky tests of each type were found, and how long it took |
| `task3_detections_all.csv` | One row for each flaky test found: which tool found it, its type (ID, OD or NOD), its name, and what FlakeBench says about it |
| `flakesync_results.csv` | One row for each Async test: whether FlakeSync could reproduce the failure, and how many concurrent methods and delay locations it found |
## Setup

All runs were done on Google Colab (CPU only) with Maven.

- **Java:** each project was built with Java 8, and tried again with Java 11 if the build failed.
  Java 8 also had to be set as the system default, because iDFlakies 2.0.0 does not work with Colab's default Java 21.
- **NonDex** (version 2.1.7) was run with its default settings, which run the tests with 3 different random seeds.
- **iDFlakies** (version 2.0.0) was run in `random-class-method` mode. Large modules got fewer rounds, so that one
  module could not block the run for hours: 10 rounds for up to 500 tests, 5 rounds for up to 2,000 tests,
  and 3 rounds for larger modules.
- **FlakeSync** is not on Maven Central, so it was built from its GitHub repository. Only its first two steps were run:
  `concurrentfind` and `delaylocs`.
- **Time limits:** a step was stopped if it took too long: 20 minutes for the normal test run, 30 minutes for NonDex
  and 30 minutes for iDFlakies (60 minutes when failed builds were re-run).
- **Old repositories:** newer Maven versions refuse to download from `http://` repositories, which many old projects
  still use. This settings file (`~/.m2/settings.xml`) turns that off and sends Maven Central requests to `https://`:

```xml
<settings><mirrors>
  <mirror><id>maven-default-http-blocker</id><mirrorOf>dummy</mirrorOf><url>http://0.0.0.0/</url></mirror>
  <mirror><id>central-https</id><mirrorOf>central</mirrorOf><url>https://repo.maven.apache.org/maven2</url></mirror>
</mirrors></settings>
```

- **Broken test environments:** if more than half of a module's tests failed even without any shuffling
  (for example, tests that need Docker or a database), NonDex and iDFlakies were not run on it.

## Status values (`task3_summary_all.csv`)

| Status | Meaning |
|---|---|
| `OK` | Built, baseline ran, NonDex and iDFlakies ran |
| `NOT_MAVEN` | No `pom.xml` at that commit (e.g. Gradle), so the Maven plugins cannot run |
| `BUILD_FAILED` | Maven build failed (e.g. dependencies no longer available, native code) |
| `BASELINE_TIMEOUT` | The normal test run took longer than the limit |
| `BASELINE_MOSTLY_FAILING` | More than half of the tests fail without shuffling |

## Verdict values (`task3_detections_all.csv`)

| Verdict | Meaning |
|---|---|
| `KNOWN_FLAKY` | The test is in FlakeBench with a flaky category (0–4) |
| `LABELLED_NONFLAKY` | The test is in FlakeBench as non-flaky (category 5) |
| `CONTRADICTORY (flaky+nonflaky)` | The test appears in FlakeBench with both a flaky and the non-flaky category |
| `NEW` | The test is not in FlakeBench (FlakeBench includes only a sample of each project's tests) |

## Results: iDFlakies and NonDex

| Combinations | Count |
|---|---|
| Built and ran | 143 (49 projects) |
| Not Maven | 89 |
| Build failed | 76 |
| Baseline timeout | 7 |
| Baseline mostly failing | 3 |
| **Total** | **318** |

Tests executed: **50,440**.

| Detected flaky tests | ID (NonDex) | OD (iDFlakies) | NOD (iDFlakies) | Total |
|---|---|---|---|---|
| Known flaky in FlakeBench | 26 | 5 | 1 | 32 |
| Labelled non-flaky in FlakeBench | 33 | 8 | 0 | 41 |
| Contradictory labels in FlakeBench | 0 | 7 | 0 | 7 |
| Not in FlakeBench | 167 | 63 | 10 | 240 |
| **Total** | **226** | **83** | **11** | **320** |

Notes:
- The 7 contradictory and several labelled-non-flaky OD tests belong to projects where FlakeBench stores OD tests
  with the commit SHA in place of the class name (see `sha_validation/README.md`). In ktuukkan/marine-api,
  iDFlakies finds 8 class-mates of known OD tests that FlakeBench labels non-flaky.
- "Not in FlakeBench" does not by itself mean previously unknown; these tests have not yet been checked against
  other sources such as IDoFT.
- Detection is limited by the time limits and the reduced number of iDFlakies rounds for large modules.

## Results: FlakeSync (steps 1–2) on Async tests

76 Async tests (category 0) in FlakeBench; 30 are validated with a commit.

| Outcome | Tests |
|---|---|
| Reproduced (a delay location makes the test fail) | 4 |
| Not a Maven project at that commit | 17 |
| Project build failed (dependencies no longer available) | 9 |

Reproduced:
- `camunda-cloud/zeebe`: `io.atomix.raft.impl.PriorityElectionTimerTest#shouldHighPriorityNodeStartElectionFirst` (46 concurrent methods, 13 delay locations)
- `square/okhttp`: `okhttp3.CallTest#legalToExecuteTwiceCloning_Async` (at the parent of the listed SHA)
- `trinodb/trino`: `com.facebook.presto.jdbc.TestPrestoDriver#testQueryTimeout`
- `netty/netty`: `io.netty.util.concurrent.GlobalEventExecutorTest#testAutomaticStartStop`
  (step 1 listed no concurrent methods but step 2 found one delay location; to be checked)

Of the 13 Async tests in Maven projects, 4 were reproduced.
## How the results were produced

There were 318 project–commit–module combinations, which is too many for one Colab session. So they were split
into three groups, and each group ran in its own Colab notebook at the same time (`run_all(part=0, parts=3)`,
`part=1` and `part=2`). Results were saved after every combination, so a notebook could continue where it
stopped when Colab disconnected.

Some builds failed at first because Maven blocked old `http://` repositories. After adding the settings file
described above, the failed builds were run again (`rerun(part)`). Finally, `report()` combined the three groups,
labelled each combination (for example `NOT_MAVEN` for Gradle projects), and compared every flaky test found
with FlakeBench.
