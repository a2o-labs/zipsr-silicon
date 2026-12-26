#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 A2O Labs
#
# Portable TLA+ model checker runner for ZipSRSilicon.tla:
# 2 non-vacuous safe proofs + 10 unshadowed mutants (12 runs total).
# Discovers `tlc`/`tlasany` from PATH or falls back to `TLA2TOOLS_JAR` + `java`.
# Runs exclusively in a system temporary directory (never writes into the source tree).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SPEC="${REPO_ROOT}/src/zipsr_silicon/formal/ZipSRSilicon.tla"
JSON_OUT="${1:-}"

run_sany() {
  if command -v tlasany >/dev/null 2>&1; then
    tlasany "$1"
  elif [[ -n "${TLA2TOOLS_JAR:-}" && -f "${TLA2TOOLS_JAR}" ]] && command -v java >/dev/null 2>&1; then
    java -cp "${TLA2TOOLS_JAR}" tla2sany.SANY "$1"
  else
    echo "ERROR: neither tlasany on PATH nor TLA2TOOLS_JAR+java found" >&2
    return 2
  fi
}

run_tlc() {
  local mdir="$1" cfg="$2" spec="$3"
  if command -v tlc >/dev/null 2>&1; then
    tlc -workers 1 -deadlock -metadir "${mdir}" -config "${cfg}" "${spec}"
  elif [[ -n "${TLA2TOOLS_JAR:-}" && -f "${TLA2TOOLS_JAR}" ]] && command -v java >/dev/null 2>&1; then
    java -cp "${TLA2TOOLS_JAR}" tlc2.TLC -workers 1 -deadlock -metadir "${mdir}" -config "${cfg}" "${spec}"
  else
    echo "ERROR: neither tlc on PATH nor TLA2TOOLS_JAR+java found" >&2
    return 2
  fi
}

META_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/zipsr_tla.XXXXXX")"
chmod 0700 "${META_ROOT}"
trap 'rm -rf "${META_ROOT}"' EXIT

cp "${SPEC}" "${META_ROOT}/ZipSRSilicon.tla"
WORK_SPEC="${META_ROOT}/ZipSRSilicon.tla"

run_sany "${WORK_SPEC}" >/dev/null
echo "SANY=OK"

RESULTS_TSV="${META_ROOT}/results.tsv"
printf "cfg\texpected_rc\tactual_rc\texpected_inv\tactual_inv\tstates_generated\tdistinct_states\tstatus\n" > "${RESULTS_TSV}"

write_pipe_cfg() {
  local path="$1" mut="$2"
  cat >"${path}" <<EOF
SPECIFICATION Spec
CONSTANTS
  MODE = "pipeline"
  MUTANT = "${mut}"
  MAX_BLOCKS = 2
  WORDS_PER_BLOCK = 8
INVARIANTS
  TypeOK
  NoBeatDrop
  NoBeatDuplicate
  ExactWord392Packing
  ExactScaleAlignment
  SpecialValuePreserved
  AtomicBlockCommit
EOF
}

write_sr_cfg() {
  local path="$1" mut="$2"
  cat >"${path}" <<EOF
SPECIFICATION Spec
CONSTANTS
  MODE = "sr"
  MUTANT = "${mut}"
  MAX_BLOCKS = 2
  WORDS_PER_BLOCK = 8
INVARIANTS
  TypeOK
  CrossLaneIndependence
  UnbiasedCarryDecision
  DeterministicReplay
EOF
}

run_case() {
  local name="$1" kind="$2" mut="$3" exp_rc="$4" exp_inv="$5"
  local cfg="${META_ROOT}/${name}.cfg"
  local mdir="${META_ROOT}/${name}_meta"
  local log="${META_ROOT}/${name}.log"
  mkdir -p "${mdir}" && chmod 0700 "${mdir}"
  if [[ "${kind}" == "pipe" ]]; then write_pipe_cfg "${cfg}" "${mut}"; else write_sr_cfg "${cfg}" "${mut}"; fi

  set +e
  run_tlc "${mdir}" "${cfg}" "${WORK_SPEC}" >"${log}" 2>&1
  local rc=$?
  set -e

  local states distinct actual_inv status
  states="$(sed -n 's/^\([0-9][0-9,]*\) states generated, \([0-9][0-9,]*\) distinct states found.*/\1/p' "${log}" | tail -n 1 | tr -d ',')"
  distinct="$(sed -n 's/^\([0-9][0-9,]*\) states generated, \([0-9][0-9,]*\) distinct states found.*/\2/p' "${log}" | tail -n 1 | tr -d ',')"
  states="${states:-0}"
  distinct="${distinct:-0}"
  actual_inv="$(sed -n 's/^Error: Invariant \([A-Za-z0-9_]*\) is violated.*/\1/p' "${log}" | head -n 1)"
  actual_inv="${actual_inv:-NONE}"

  status="PASS"
  if [[ "${rc}" -ne "${exp_rc}" ]]; then status="FAIL_RC"
  elif [[ "${exp_rc}" -eq 0 && "${distinct}" -le 1 ]]; then status="FAIL_VACUOUS"
  elif [[ "${exp_rc}" -eq 12 && "${actual_inv}" != "${exp_inv}" ]]; then status="FAIL_INV"
  fi

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${name}" "${exp_rc}" "${rc}" "${exp_inv}" "${actual_inv}" "${states}" "${distinct}" "${status}" >> "${RESULTS_TSV}"
  printf "%-36s exp=%-2s got=%-2s inv=%-24s states=%-5s distinct=%-5s %s\n" "${name}" "${exp_rc}" "${rc}" "${actual_inv}" "${states}" "${distinct}" "${status}"
  if [[ "${status}" != "PASS" ]]; then cat "${log}" >&2; return 1; fi
}

FAIL=0
run_case "pipeline_safe"              "pipe" "none"                  0  "NONE"                  || FAIL=1
run_case "sr_safe"                    "sr"   "none"                  0  "NONE"                  || FAIL=1
run_case "bug_handshake_drop"         "pipe" "handshake_drop"        12 "NoBeatDrop"            || FAIL=1
run_case "bug_scale_shift_offby1"     "pipe" "scale_shift_offby1"    12 "ExactScaleAlignment"   || FAIL=1
run_case "bug_carry_truncation"       "sr"   "carry_truncation"      12 "UnbiasedCarryDecision" || FAIL=1
run_case "bug_lfsr_lane_alias"        "sr"   "lfsr_lane_alias"       12 "CrossLaneIndependence" || FAIL=1
run_case "bug_word392_cross_align"    "pipe" "word392_cross_align"   12 "ExactWord392Packing"   || FAIL=1
run_case "bug_subnormal_flush"        "pipe" "subnormal_flush"       12 "SpecialValuePreserved" || FAIL=1
run_case "bug_nan_sign_flip"          "pipe" "nan_sign_flip"         12 "SpecialValuePreserved" || FAIL=1
run_case "bug_stale_scale_tear"       "pipe" "stale_scale_tear"      12 "AtomicBlockCommit"     || FAIL=1
run_case "bug_duplicate_beat"         "pipe" "duplicate_beat"        12 "NoBeatDuplicate"       || FAIL=1
run_case "bug_replay_counter_desync"  "sr"   "replay_counter_desync" 12 "DeterministicReplay"   || FAIL=1

if [[ -n "${JSON_OUT}" ]]; then
  python3 - "${RESULTS_TSV}" "${JSON_OUT}" <<'PYEOF'
import csv, json, sys
rows = []
with open(sys.argv[1], encoding="utf-8") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        rows.append({
            "cfg": r["cfg"],
            "expected_rc": int(r["expected_rc"]),
            "actual_rc": int(r["actual_rc"]),
            "expected_inv": r["expected_inv"],
            "actual_inv": r["actual_inv"],
            "states_generated": int(r["states_generated"]),
            "distinct_states": int(r["distinct_states"]),
            "status": r["status"],
        })
payload = {
    "safe_proofs": sum(1 for r in rows if r["expected_rc"] == 0),
    "mutants": sum(1 for r in rows if r["expected_rc"] == 12),
    "killed": sum(1 for r in rows if r["expected_rc"] == 12 and r["status"] == "PASS"),
    "all_pass": all(r["status"] == "PASS" for r in rows),
    "runs": rows,
}
with open(sys.argv[2], "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2)
    fh.write("\n")
PYEOF
fi

if [[ "${FAIL}" -ne 0 ]]; then echo "TLA_SUITE=FAIL" >&2; exit 1; fi
echo "TLA_SUITE=PASS (2 safe proofs + 10 unshadowed mutants)"
