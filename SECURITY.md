# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes (Active) |
| `0.2.x` | Upcoming / Preview |

## Reporting a Vulnerability

Do **not** open a public issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately via GitHub Security Advisories at `https://github.com/ZipSR/zipsr-silicon/security/advisories/new`. Include:

- Affected package version and commit hash;
- Python version, OS, and optional EDA tool versions (Verilator, Yosys, SymbiYosys, Z3) if relevant;
- Minimal reproducible proof-of-concept (PoC) and impact assessment (for example, unsafe subprocess argument handling in `zipsr_silicon.eda.runner`, RTL/golden-reference bit-level divergence or NaN/Inf/subnormal corruption, supply-chain/workflow privilege escalation, or path traversal during temporary staging).

If GitHub Security Advisories is unavailable, email `security@zipsr.org` (plain text preferred; do not include credentials or private data).

### Duplicate & AI-Assisted Report Triage

- Security advisories are credited to the first valid reporter only.
- Automated or AI-assisted reports without a reproducible PoC demonstrating concrete impact against a supported version will be closed without CVE assignment.

## RTL, Formal & Subprocess Safety

- Core runtime uses Python standard library only (`dependencies = []`) with zero compiled third-party binaries or `.cpp` files in wheels.
- External EDA wrappers (`src/zipsr_silicon/eda/runner.py`) never invoke `shell=True`, always stage read-only packaged assets via `importlib.resources` into isolated temporary directories, and fail closed / skip gracefully when external tools are absent.
- All 9 packaged SystemVerilog modules pass zero-waiver `verilator --lint-only -Wall`, enforce 0-DSP / `0-$mul/$div/$mod` synthesis gates, and preserve IEEE-754 special values (`±0`, `±Inf`, signaling/quiet `±NaN`, subnormal non-flush).
- GitHub Actions workflows enforce least-privilege job-level `permissions`, strict 40-char commit SHA pinning, `zizmor --pedantic`, CodeQL, Bandit, and copyleft license auditing.
