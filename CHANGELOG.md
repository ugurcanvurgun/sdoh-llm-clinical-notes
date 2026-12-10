# Changes in 2.1.0

- Updated study counts, error percentages, citation and publication metadata.
- Restored all five final prompts from published Multimedia Appendix 1.
- Documented prompt provenance and differences from annotation guidelines.
- Replaced clinical-readiness labels with published study benchmarks.
- Fixed McNemar's test, same-name error extraction, invalid label handling,
  duplicate/unmatched ID checks and silent no-domain evaluation.
- Added equal-weight validation-batch summaries with explicit SD convention.
- Preserved parse/API/empty-input failures as missing predictions with statuses.
- Added CLI parsing from long raw responses to wide domain predictions.
- Added configurable inference overrides and separate patient token limits.
- Corrected plot scales, kappa bands, figure references and optional SD bars.
- Added offline regression tests and a pinned tested analysis baseline.

Original deployment identity, historical token settings and SD convention
remain unresolved; see docs/verification_notes.md. No clinical results were
recomputed and no GitHub files were changed by preparing this package.
