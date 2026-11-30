# Issue Tracker: Local Markdown

Issues and specs live under `.scratch/<feature-slug>/`.

- Store the feature specification as `spec.md`.
- Store implementation tickets separately as `issues/<NN>-<slug>.md`, numbered from `01`.
- Record triage state using a `Status:` line near the top. Use the vocabulary in `triage-labels.md`.
- Append discussion under `## Comments`.
- Publishing means creating the corresponding Markdown file.
- Fetching a ticket means reading its referenced file.

## Wayfinding

- Store the effort map as `map.md`.
- Give child tickets a `Type:` of research, prototype, grilling, or task.
- Record dependencies as `Blocked by: NN, NN`.
- Claim a ticket with `Status: claimed`.
- Resolve it by adding `## Answer`, setting `Status: resolved`, and linking the result from the map.
- Choose the lowest-numbered open, unblocked, unclaimed ticket first.
- Claimed/resolved are wayfinding lifecycle states, separate from the triage vocabulary.
