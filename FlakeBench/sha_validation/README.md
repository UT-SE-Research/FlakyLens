# FlakeBench commit (SHA) validation

This folder validates the commit SHA for each test in `FlakeBench_dataset.csv` (8,574 tests, 98 projects)
and provides a validated dataset of project, commit, module and test name.

## Files

| File | Contents |
|---|---|
| `validate_flakebench_shas.py` | Code used to produce the results (written for Google Colab) |
| `validation_all98.csv` | One row per FlakeBench test with its validation status, matched commit, file and module |
| `flakebench_validated.csv` | Validated tests only: `slug, sha, module, fq_test_name`, plus `test_name, match_type, category, flaky` |

## Method

For each project, the repository is cloned in full. For each test and each SHA listed for its project in
`filtered_tests_with_owner_sha.csv`:

1. Check that the commit exists.
2. Find the test's class file at that commit (any test folder, e.g. `src/test`, `tests/`, `itest/`, `androidTest/`).
   If the method is not in the class's own file, search all test files (the method may be inherited).
3. Extract every declaration of the method (any return type, all overloads) and compare it with `full_code`,
   ignoring whitespace, comments and annotations.

Tests that do not match are checked again at the **parent** of each listed SHA, and with a looser comparison that
also ignores parentheses (to catch reformatted code).

## Status values (`validation_all98.csv`)

| Status | Meaning |
|---|---|
| `EXACT_SHA` | Code matches at a listed SHA |
| `EXACT_PARENT` | Code matches at the parent of a listed SHA |
| `REFORMATTED_SHA` / `REFORMATTED_PARENT` | Same code apart from formatting, at a listed SHA / its parent |
| `FOUND_DIFFERENT` | Method found, but with different code (`score` = share of FlakeBench lines found in the repository version) |
| `NOT_FOUND` | Method not found at any listed SHA or its parent |
| `ALL_SHAS_MISSING` | None of the project's listed SHAs exist in the repository |
| `REPO_UNAVAILABLE` | The repository could not be cloned |

## Results (98 projects, 8,574 tests)

| | Non-flaky (8,294) | Flaky (280) |
|---|---|---|
| Exact at listed SHA | 7,508 (90.5%) | 93 (33%) |
| Exact at parent of listed SHA | 0 | 45 |
| Reformatted (at SHA or parent) | 0 | 14 |
| **Validated** | **7,508 (90.5%)** | **152 (54%)** |
| Different code / not found | 638 | 127 |
| SHAs missing / repository unavailable | 148 | 1 |

Overall, 7,660 of 8,574 tests (89.3%) are validated with a specific commit.

Observations:
- For 50 flaky tests the listed SHA appears to be the commit that fixed the flakiness; the flaky code is in its
  parent commit. For 14 flaky tests the code appears to have been reformatted. Neither happens for non-flaky tests.
- 64 OD tests (category 4) in 11 projects have the commit SHA in place of the class name. 41 of them also appear
  in the dataset as non-flaky (category 5) with identical code.
- `ONSdigital/rm-collection-exercise-service` is no longer available; both listed SHAs of `apache/jackrabbit`
  do not exist in the repository.
- `flakebench_validated.csv` currently covers the first 92 projects checked (6,977 tests, 90 projects,
  318 project–commit–module combinations); the 6 large projects (hadoop, androidx, wildfly, pulsar, neo4j, camel)
  are validated in `validation_all98.csv` and will be added.

## How the results were produced

The results were produced over several Google Colab sessions: first the 92 smaller projects, then the 6 large ones
(hadoop, androidx, wildfly, pulsar, neo4j, camel), using the functions in `validate_flakebench_shas.py`.
The code was improved during the work (e.g. accepting all test-folder names, finding inherited test methods,
handling non-UTF-8 files); projects affected by a fix were re-run, and the parent-commit / reformatted check was
applied to all non-matching tests. Running the script from scratch on all 98 projects uses the same method.

## Reproducing

In Google Colab (CPU runtime), run `validate_flakebench_shas.py`, then:

```python
run_batch(skip=set())        # first pass, all projects   -> validation_all.csv
v = second_pass()            # parent / reformatted check -> validation_v2.csv
export_validated(v)          # validated dataset          -> flakebench_validated.csv
```
