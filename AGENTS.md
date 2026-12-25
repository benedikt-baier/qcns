<!-- BEGIN SHARED CODING sha256=920a0930bcacda0e17b5207af5edcf2ce064e3e10072f07e326089eee1939640 -->
# Coding

Follow local conventions and more specific project instructions. Apply the research sections only to scientific work and the release checklist only when preparing or checking a release.

## Establish the contract

- Inspect the working tree, README, relevant callers and tests. Trace a representative input. For defects, reproduce the failure or isolate a failing case where feasible.
- Use the toolchain, dependencies and commands established by the repository and CI. Confirm the intended host, container, mounts and working directory. Keep paths portable.
- Identify expected behavior, invariants and failure modes. Preserve APIs, defaults, file formats and existing results unless the task changes them. Document breaking changes and migration steps.
- When a task names a definition, use the requested version from `specs/` or its supplied equivalent. Keep builds and tests independent of the live research vault. Test against the pinned reference and acceptance cases without weakening them. If a version is missing or requirements conflict, report the gap or smallest counterexample and continue unaffected work.

## Design and implement

- Fix the cause with a focused change. Reuse existing components and optimized backends. Avoid unrelated cleanup. Explain the benefit of each new dependency.
- Separate core decisions and calculations from orchestration, storage and presentation. Share common execution paths across variants. Prefer composition and narrow interfaces. Introduce abstractions where implementations actually vary.
- Use descriptive names and idiomatic types. Specify inputs, outputs, units and side effects at public boundaries. Keep calculations pure where practical. Encapsulate mutable state and clarify resource ownership.
- Validate external inputs at boundaries. Reject unsupported combinations with an actionable error. Preserve failure context. Keep diagnostics separate from machine-readable output. Report incomplete work explicitly.
- Release resources on success, failure and cancellation. Bound retries, queues and caches where relevant. Isolate independent runs and guard shared state. Keep credentials out of code, fixtures, logs and outputs.
- Document defaults and expose choices through configuration or the public API. Give a runnable example for each new public capability or extension point.

## Verify and optimize

- Test changed behavior through public interfaces. Cover normal, boundary and failure cases. Add a small end-to-end check when components interact.
- Check algorithms on small instances against analytical results, exhaustive search or an independent reference. Turn counterexamples into regression tests. Justify numerical and statistical tolerances.
- For optimization, check constraints and recompute the objective independently. Distinguish feasible solutions from proven optima. Record the solver status, incumbent, bound and gap when available, including at a time limit.
- Estimate runtime and peak memory before large runs, including temporaries and workers. Profile representative workloads before optimizing. Avoid redundant copies and stream large records where practical.
- Parallelize independent work first. Bound concurrency across workers and libraries. Verify ordering and accuracy. Support speedup claims with matched before-and-after workloads, hardware, runtime and relevant memory measurements.

## Scientific code and experiments

When preparing a research repository, consult both the repository guidelines and the README template in the Research vault's `guidelines/` folder when accessible. The rules below also apply in standalone checkouts. Keep private paths out of published artifacts.

- Tie the implementation to the agreed definition or primary source. Document deviations, assumptions, units and approximation limits. Keep exact and approximate modes explicit. Never silently change the model to fit a resource budget.
- In simulations, preserve causality and reproducible event ordering. Give each agent only the observations its model permits. Keep hidden simulator state out of its decisions. Account for time, resource use and cleanup on success and failure.
- For stochastic work, derive independent random streams from a root seed and stable trial or component IDs. Worker scheduling must not select seeds. Report variation and reproducibility limits.

Use this layout for computational research repositories. Document equivalent paths in existing projects. Keep layout migrations separate from unrelated fixes.

| Location | Responsibility |
| --- | --- |
| `README.md` | Main finding, assumptions, supporting evidence and instructions to check it. |
| `inputs/` | Versioned sources and selected subset, or generator version, parameters and seeds. Include a manifest with stable instance IDs and scripts for shared preparation. Document transformations in order, formats and units. |
| `src/` | Evaluated implementation, dependencies and environment file. Link the public interface and pinned specifications. |
| `experiments/` | Commands and configurations for every method and baseline. Identify the prepared inputs each receives, trial IDs, hardware, budgets and stopping rules. Charge method-specific preprocessing, tuning and warm starts consistently. |
| `results/` | Original records keyed by instance, method and trial. Preserve effective configuration, code and model revisions, completion status and partial results, including failures and timeouts. Link external data by version and provide retrieval instructions and checksums when available. |
| `analysis/` | Scripts that regenerate metrics, tables and figures from saved records. Specify fields, units, pairing keys, order of filtering, metric calculation, normalization and aggregation, trial counts, denominators and uncertainty. |
| `LICENSE` and `CITATION.cff` | Verified reuse terms and citation metadata for the evaluated release. Flag missing information for the user. |

Prefer shared inputs and a common evaluator. State timing boundaries and how missing, failed or excluded runs affect sample sizes. Keep raw records intact. Support headless analysis directly from archived results.

## Prepare a research release

- Keep the README concise. Preserve useful installation, citation and contributor information. Lead with the problem, key idea and strongest supported finding. Expand acronyms, link detailed procedures and remove template comments and placeholders.
- Justify baselines and identify their exact versions and settings. Report the workload, shared budget, metric, measured difference and cases where the advantage vanishes or reverses. Label untested explanations as hypotheses. Narrow claims when evidence is missing.
- Match the evidence to the claim. Give a checkable input and output for a capability, assumptions and a proof for a guarantee, or the setup and observations for an effect. Distinguish measured, simulated and inferred quantities.
- Provide a quick check with an expected value, tolerance or pass condition. Give full reproduction commands with working directory, inputs, outputs, environment, runtime where known and hardware or data requirements. Show how to evaluate one new input or method under the same validity rules and metric.
- Trace one instance from source through configuration to its raw record. Link each reported number and figure to the data and analysis that produced it. Where feasible, run the quick check, recompute the headline statistic and regenerate a representative figure. Check plotted values against the source series.
- Check repository-relative links, authors, evaluated revision, release date, code and data licenses, and any version-specific archive identifier. Use searchable technical terms for the repository title and description.

## Finish the change

- Update affected examples, commands and documentation. Run relevant formatting, lint, type, build and test checks, starting with the narrowest. Inspect the final diff for unrelated edits, generated artifacts and secrets.
- Report changed behavior, how to use it, checks actually run and observed outcomes. Include the specification version when applicable. Distinguish archived results from new measurements and identify any unverified steps. Leave Git staging, commits, pushes, tags and publication to the user unless explicitly delegated.
<!-- END SHARED CODING -->
