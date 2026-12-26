#!/usr/bin/env python3
# Copyright 2026 A2O Labs
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-stdlib static architecture and code-hygiene gate (`a2o-checkpatch`).

Exit codes (aligned with Linux `scripts/checkpatch.pl`):
  0: clean, or `--ratchet` matches baseline with zero new violations and zero bloat
  1: unexempted ERROR, `--ratchet` drift, or unexempted WARN under `--strict`
  2: fatal fail-closed error (config/JSON/syntax/ignore-tag validation failure)
"""

from __future__ import annotations

import argparse
import ast
import collections
import dataclasses
import datetime as dt
import io
import json
import re
import sys
import tokenize
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ALL_RULES: frozenset[str] = frozenset(
    {
        "A2O-E01",
        "A2O-E02",
        "A2O-E03",
        "A2O-E04",
        "A2O-E05",
        "A2O-E06",
        "A2O-E07",
        "A2O-E08",
        "A2O-W01",
        "A2O-W02",
        "A2O-W03",
        "A2O-W04",
    }
)
FORBIDDEN_INLINE_IGNORES: frozenset[str] = frozenset(
    {"A2O-E01", "A2O-E02", "A2O-E03", "A2O-E04", "A2O-E05"}
)
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "owner",
    "entered_on",
    "sunset_date",
    "silicon_exit_criteria",
    "promotion_target",
)
MEANINGFUL_TOKEN_TYPES: frozenset[int] = frozenset(
    {tokenize.NAME, tokenize.NUMBER, tokenize.OP, tokenize.STRING}
    | {
        getattr(tokenize, name)
        for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")
        if hasattr(tokenize, name)
    }
)
CONTROL_FLOW_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())

_IGNORE_TAG_RE = re.compile(
    r'^ignore=(?P<rule>A2O-[EW]\d{2})\s+reason="(?P<reason>[^"]+)"\s+expires=(?P<expires>\d{4}-\d{2}-\d{2})$'
)
_GENERATED_TAG = "generated"
_TAG_PREFIX = "# a2o-checkpatch:"


class CheckpatchFatalError(Exception):
    """Fail-closed fatal error mapped to exit code 2."""


@dataclasses.dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # "ERROR" | "WARN"
    path: str
    line: int
    symbol: str
    message: str

    def fingerprint(self) -> str:
        return f"{self.rule}|{self.path}|{self.symbol}"


@dataclasses.dataclass(frozen=True)
class IgnoreTag:
    rule: str
    reason: str
    expires: dt.date
    line: int


@dataclasses.dataclass
class Config:
    repo_root: Path
    package_root: Path
    package_name: str
    tests_root: Path
    public_abi_snapshot: Path | None
    staging_dir_name: str
    generated_allowlist: frozenset[str]
    layer0_dirs: tuple[str, ...]
    layer0_files: frozenset[str]
    layer1_dirs: tuple[str, ...]
    layer1_files: frozenset[str]
    layer2_dirs: tuple[str, ...]
    layer2_files: frozenset[str]
    layer3_dirs: tuple[str, ...]
    layer3_files: frozenset[str]
    allow_init_compat_staging_until: str
    core_soft_loc: int
    core_hard_loc: int
    noncore_soft_loc: int
    noncore_hard_loc: int
    max_tokens_per_line: float
    shim_max_logical_loc: int
    namespace_init_max_logical_loc: int
    max_nesting: int
    triton_max_nesting: int
    fn_soft_loc: int
    fn_hard_loc: int
    fn_soft_locals: int
    fn_hard_locals: int
    triton_fn_soft_loc: int
    triton_fn_hard_loc: int
    max_elif_chain: int
    fossil_test_regex: re.Pattern[str]


def _parse_iso_date(raw: str, ctx: str) -> dt.date:
    try:
        return dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise CheckpatchFatalError(f"Invalid YYYY-MM-DD date {raw!r} in {ctx}") from exc


def load_config(config_path: Path, repo_root: Path | None) -> Config:
    if not config_path.is_file():
        raise CheckpatchFatalError(f"Missing config file: {config_path}")
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise CheckpatchFatalError(f"Failed to parse config {config_path}: {exc}") from exc

    root = (repo_root or config_path.resolve().parent).resolve()
    pkg_rel = raw.get("package_root")
    tests_rel = raw.get("tests_root", "tests")
    if not isinstance(pkg_rel, str) or not pkg_rel:
        raise CheckpatchFatalError("Config missing required string `package_root`")
    pkg_root = (root / pkg_rel).resolve()
    if not pkg_root.is_dir():
        raise CheckpatchFatalError(f"`package_root` does not exist: {pkg_root}")
    tests_root = (root / str(tests_rel)).resolve()

    abi_rel = raw.get("public_abi_snapshot")
    abi_path: Path | None = None
    if abi_rel is not None:
        if not isinstance(abi_rel, str) or not abi_rel:
            raise CheckpatchFatalError("`public_abi_snapshot` must be a non-empty string")
        abi_path = (root / abi_rel).resolve()
        if not abi_path.is_file():
            raise CheckpatchFatalError(f"Missing public_abi_snapshot: {abi_path}")

    layers = raw.get("layers", {})
    if not isinstance(layers, dict):
        raise CheckpatchFatalError("Config `[layers]` must be a table")
    th = raw.get("thresholds", {})
    if not isinstance(th, dict):
        raise CheckpatchFatalError("Config `[thresholds]` must be a table")
    compat = raw.get("compat_exceptions", {})
    if not isinstance(compat, dict):
        raise CheckpatchFatalError("Config `[compat_exceptions]` must be a table")

    fossil_pat_raw = str(
        th.get(
            "fossil_test_regex",
            r"^test_(v\d+|m\d{2}|rc\d+|rt\d+|wave\d+|patch\d+|pr\d{3,}|p\d+_|pathA|redteam)",
        )
    )
    try:
        fossil_re = re.compile(fossil_pat_raw)
    except re.error as exc:
        raise CheckpatchFatalError(f"Invalid fossil_test_regex {fossil_pat_raw!r}: {exc}") from exc

    gen_allow = raw.get("generated_allowlist", [])
    if not isinstance(gen_allow, list) or not all(isinstance(x, str) for x in gen_allow):
        raise CheckpatchFatalError("`generated_allowlist` must be a list of strings")

    return Config(
        repo_root=root,
        package_root=pkg_root,
        package_name=pkg_root.name,
        tests_root=tests_root,
        public_abi_snapshot=abi_path,
        staging_dir_name=str(raw.get("staging_dir", "staging")),
        generated_allowlist=frozenset(gen_allow),
        layer0_dirs=tuple(layers.get("layer0_dirs", ["core"])),
        layer0_files=frozenset(layers.get("layer0_files", [])),
        layer1_dirs=tuple(layers.get("layer1_dirs", ["kernels"])),
        layer1_files=frozenset(layers.get("layer1_files", [])),
        layer2_dirs=tuple(layers.get("layer2_dirs", ["runtime", "sync", "distributed", "losses"])),
        layer2_files=frozenset(layers.get("layer2_files", [])),
        layer3_dirs=tuple(layers.get("layer3_dirs", ["integrations", "cli", "testing"])),
        layer3_files=frozenset(layers.get("layer3_files", [])),
        allow_init_compat_staging_until=str(compat.get("allow_init_compat_staging_until", "")),
        core_soft_loc=int(th.get("core_soft_loc", 400)),
        core_hard_loc=int(th.get("core_hard_loc", 600)),
        noncore_soft_loc=int(th.get("noncore_soft_loc", 600)),
        noncore_hard_loc=int(th.get("noncore_hard_loc", 800)),
        max_tokens_per_line=float(th.get("max_tokens_per_line", 14.0)),
        shim_max_logical_loc=int(th.get("shim_max_logical_loc", 60)),
        namespace_init_max_logical_loc=int(th.get("namespace_init_max_logical_loc", 40)),
        max_nesting=int(th.get("max_nesting", 3)),
        triton_max_nesting=int(th.get("triton_max_nesting", 4)),
        fn_soft_loc=int(th.get("fn_soft_loc", 60)),
        fn_hard_loc=int(th.get("fn_hard_loc", 100)),
        fn_soft_locals=int(th.get("fn_soft_locals", 10)),
        fn_hard_locals=int(th.get("fn_hard_locals", 15)),
        triton_fn_soft_loc=int(th.get("triton_fn_soft_loc", 150)),
        triton_fn_hard_loc=int(th.get("triton_fn_hard_loc", 240)),
        max_elif_chain=int(th.get("max_elif_chain", 4)),
        fossil_test_regex=fossil_re,
    )


def _docstring_token_spans(tree: ast.AST) -> set[tuple[int, int]]:
    """Collect (start_line, start_col) positions of module/class/function docstring Expr nodes."""
    positions: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                positions.add((body[0].lineno, body[0].col_offset))
    return positions


def _tokenize_metrics(
    source: str, tree: ast.AST, path_label: str
) -> tuple[dict[int, int], int, int]:
    """Return (tokens_per_line_map, logical_loc, total_meaningful_tokens)."""
    doc_starts = _docstring_token_spans(tree)
    line_counts: dict[int, int] = collections.defaultdict(int)
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except tokenize.TokenError as exc:
        raise CheckpatchFatalError(f"Tokenize error in {path_label}: {exc}") from exc
    for tok in tokens:
        if tok.type not in MEANINGFUL_TOKEN_TYPES:
            continue
        if tok.type == tokenize.STRING and tok.start in doc_starts:
            continue
        line_counts[tok.start[0]] += 1
    logical_loc = len(line_counts)
    total_tokens = sum(line_counts.values())
    return dict(line_counts), logical_loc, total_tokens


def _parse_directives(source: str, path_label: str, today: dt.date) -> tuple[list[IgnoreTag], bool]:
    """Parse `# a2o-checkpatch:` COMMENT tokens strictly (fail-closed exit 2 on invalid/expired)."""
    ignores: list[IgnoreTag] = []
    marked_generated = False
    try:
        tok_iter = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tok_iter:
            if tok.type != tokenize.COMMENT:
                continue
            comment = tok.string
            idx = comment.find(_TAG_PREFIX)
            if idx < 0:
                continue
            lineno = tok.start[0]
            payload = comment[idx + len(_TAG_PREFIX) :].strip()
            if payload == _GENERATED_TAG:
                marked_generated = True
                continue
            m = _IGNORE_TAG_RE.match(payload)
            if m is None:
                raise CheckpatchFatalError(
                    f"{path_label}:{lineno}: malformed or bare directive {_TAG_PREFIX} {payload!r}"
                )
            rule = m.group("rule")
            reason = m.group("reason").strip()
            expires_raw = m.group("expires")
            if rule not in ALL_RULES:
                raise CheckpatchFatalError(f"{path_label}:{lineno}: unknown rule ID {rule!r}")
            if rule in FORBIDDEN_INLINE_IGNORES:
                raise CheckpatchFatalError(
                    f"{path_label}:{lineno}: inline ignore forbidden for architectural rule {rule}"
                )
            if not reason:
                raise CheckpatchFatalError(f"{path_label}:{lineno}: empty ignore reason for {rule}")
            expires = _parse_iso_date(expires_raw, f"{path_label}:{lineno}")
            if expires < today:
                raise CheckpatchFatalError(
                    f"{path_label}:{lineno}: expired ignore tag for {rule} (expires={expires_raw})"
                )
            ignores.append(IgnoreTag(rule=rule, reason=reason, expires=expires, line=lineno))
    except tokenize.TokenError as exc:
        raise CheckpatchFatalError(f"Tokenize error in {path_label}: {exc}") from exc
    return ignores, marked_generated


def _is_ignored(rule: str, line: int, ignores: list[IgnoreTag]) -> bool:
    if rule in FORBIDDEN_INLINE_IGNORES:
        return False
    for tag in ignores:
        if tag.rule != rule:
            continue
        if tag.line == line or (line == 0 and tag.line <= 20):
            return True
    return False


def _iter_py_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _in_staging(rel: str, staging_dir_name: str) -> bool:
    prefix = f"{staging_dir_name}/"
    return rel == staging_dir_name or rel.startswith(prefix)


def _classify_layer(rel: str, cfg: Config) -> int | None:
    if rel == "__init__.py":
        return None
    if _in_staging(rel, cfg.staging_dir_name):
        return -1  # quarantine
    for d in cfg.layer0_dirs:
        if rel.startswith(f"{d}/"):
            return 0
    if rel in cfg.layer0_files:
        return 0
    for d in cfg.layer1_dirs:
        if rel.startswith(f"{d}/"):
            return 1
    if rel in cfg.layer1_files:
        return 1
    for d in cfg.layer2_dirs:
        if rel.startswith(f"{d}/"):
            return 2
    if rel in cfg.layer2_files:
        return 2
    for d in cfg.layer3_dirs:
        if rel.startswith(f"{d}/"):
            return 3
    if rel in cfg.layer3_files:
        return 3
    return None


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _collect_runtime_ast_nodes(tree: ast.AST) -> list[ast.AST]:
    """Walk AST skipping bodies of `if TYPE_CHECKING:` blocks."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = [tree]
    while stack:
        cur = stack.pop()
        out.append(cur)
        if isinstance(cur, ast.If) and _is_type_checking_if(cur):
            stack.extend(reversed(cur.orelse))
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(cur))))
    return out


def _module_to_relpath(module_name: str, cfg: Config) -> str | None:
    prefix = f"{cfg.package_name}."
    if module_name == cfg.package_name:
        return "__init__.py"
    if not module_name.startswith(prefix):
        return None
    parts = module_name[len(prefix) :].split(".")
    cand = cfg.package_root.joinpath(*parts)
    py_file = cand.with_suffix(".py")
    if py_file.is_file():
        return py_file.relative_to(cfg.package_root).as_posix()
    pkg_init = cand / "__init__.py"
    if pkg_init.is_file():
        return pkg_init.relative_to(cfg.package_root).as_posix()
    return None


def _resolve_relative(cur_rel: str, level: int, module: str | None, cfg: Config) -> str | None:
    pkg_parts = list(Path(cur_rel).parts[:-1])
    if level > 1:
        trim = level - 1
        if trim > len(pkg_parts):
            return None
        pkg_parts = pkg_parts[: len(pkg_parts) - trim]
    segments = [cfg.package_name, *pkg_parts]
    if module:
        segments.append(module)
    return _module_to_relpath(".".join(segments), cfg)


def _resolve_import_targets(
    cur_rel: str, node: ast.AST, cfg: Config
) -> tuple[set[str], list[tuple[str, int]]]:
    """Return (resolved_relpaths, raw_staging_string_hits)."""
    targets: set[str] = set()
    staging_strings: list[tuple[str, int]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            hit = _module_to_relpath(alias.name, cfg)
            if hit is not None:
                targets.add(hit)
            if alias.name.startswith(f"{cfg.package_name}.{cfg.staging_dir_name}"):
                staging_strings.append((alias.name, getattr(node, "lineno", 0)))
    elif isinstance(node, ast.ImportFrom):
        if node.level >= 1:
            if node.module:
                base = _resolve_relative(cur_rel, node.level, node.module, cfg)
                if base is not None:
                    targets.add(base)
                if node.module == cfg.staging_dir_name or node.module.startswith(
                    f"{cfg.staging_dir_name}."
                ):
                    staging_strings.append((node.module, getattr(node, "lineno", 0)))
                for alias in node.names:
                    sub = _resolve_relative(cur_rel, node.level, f"{node.module}.{alias.name}", cfg)
                    if sub is not None:
                        targets.add(sub)
            else:
                for alias in node.names:
                    sub = _resolve_relative(cur_rel, node.level, alias.name, cfg)
                    if sub is not None:
                        targets.add(sub)
                    if alias.name == cfg.staging_dir_name:
                        staging_strings.append((alias.name, getattr(node, "lineno", 0)))
        elif node.module and node.module.startswith(f"{cfg.package_name}."):
            base = _module_to_relpath(node.module, cfg)
            if base is not None:
                targets.add(base)
            if node.module.startswith(f"{cfg.package_name}.{cfg.staging_dir_name}"):
                staging_strings.append((node.module, getattr(node, "lineno", 0)))
            for alias in node.names:
                sub = _module_to_relpath(f"{node.module}.{alias.name}", cfg)
                if sub is not None:
                    targets.add(sub)
    elif isinstance(node, ast.Call):
        fn = node.func
        is_import_mod = (isinstance(fn, ast.Attribute) and fn.attr == "import_module") or (
            isinstance(fn, ast.Name) and fn.id == "import_module"
        )
        if is_import_mod and node.args and isinstance(node.args[0], ast.Constant):
            arg_val = node.args[0].value
            if isinstance(arg_val, str):
                if (
                    f".{cfg.staging_dir_name}." in arg_val
                    or arg_val.startswith(f".{cfg.staging_dir_name}")
                    or arg_val.startswith(f"{cfg.package_name}.{cfg.staging_dir_name}")
                ):
                    staging_strings.append((arg_val, getattr(node, "lineno", 0)))
    targets.discard("__init__.py")
    return targets, staging_strings


def _extract_dict_str_tuple_map(tree: ast.Module, name: str) -> dict[str, tuple[str, str]]:
    """Extract module-level `NAME: dict[...] = {'sym': ('mod', 'attr'), ...}`."""
    out: dict[str, tuple[str, str]] = {}
    for stmt in tree.body:
        val: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == name:
                val = stmt.value
        elif isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                val = stmt.value
        if isinstance(val, ast.Dict):
            for k, v in zip(val.keys, val.values, strict=False):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and isinstance(v, ast.Tuple)
                    and len(v.elts) == 2
                    and isinstance(v.elts[0], ast.Constant)
                    and isinstance(v.elts[1], ast.Constant)
                    and isinstance(v.elts[0].value, str)
                    and isinstance(v.elts[1].value, str)
                ):
                    out[k.value] = (v.elts[0].value, v.elts[1].value)
    return out


def _extract_list_or_tuple_of_str(tree: ast.Module, name: str) -> list[str] | None:
    for stmt in tree.body:
        val: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == name:
                val = stmt.value
        elif isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                val = stmt.value
        if isinstance(val, (ast.List, ast.Tuple)):
            items: list[str] = []
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    items.append(elt.value)
                else:
                    return None
            return items
    return None


def _extract_init_all(init_tree: ast.Module) -> set[str] | None:
    """Resolve top-level `__all__` purely from AST."""
    pub = _extract_dict_str_tuple_map(init_tree, "_PUBLIC_EXPORTS")
    for stmt in init_tree.body:
        val: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "__all__":
                val = stmt.value
        elif isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets):
                val = stmt.value
        if val is None:
            continue
        if isinstance(val, (ast.List, ast.Tuple)):
            if all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in val.elts):
                return {str(e.value) for e in val.elts if isinstance(e, ast.Constant)}
        if (
            isinstance(val, ast.Call)
            and isinstance(val.func, ast.Name)
            and val.func.id == "sorted"
            and len(val.args) == 1
            and isinstance(val.args[0], (ast.List, ast.Tuple))
        ):
            resolved: set[str] = set()
            for elt in val.args[0].elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    resolved.add(elt.value)
                elif (
                    isinstance(elt, ast.Starred)
                    and isinstance(elt.value, ast.Call)
                    and isinstance(elt.value.func, ast.Attribute)
                    and elt.value.func.attr == "keys"
                    and isinstance(elt.value.func.value, ast.Name)
                    and elt.value.func.value.id == "_PUBLIC_EXPORTS"
                    and pub
                ):
                    resolved.update(pub.keys())
                else:
                    return None
            return resolved
    return None


def _ast_canon_default(node: ast.AST | None) -> tuple[bool, str | None]:
    if node is None:
        return False, None
    if isinstance(node, ast.Constant):
        return True, repr(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return True, repr(-node.operand.value)
    if isinstance(node, ast.Tuple):
        vals = []
        for elt in node.elts:
            ok, r = _ast_canon_default(elt)
            if not ok or r is None:
                return True, "<SENTINEL>"
            try:
                vals.append(ast.literal_eval(r))
            except (ValueError, SyntaxError):
                return True, "<SENTINEL>"
        return True, repr(tuple(vals))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "torch":
            return True, f"torch.{node.attr}"
    if isinstance(node, ast.Call):
        fn = node.func
        is_field = (isinstance(fn, ast.Name) and fn.id == "field") or (
            isinstance(fn, ast.Attribute) and fn.attr == "field"
        )
        if is_field:
            for kw in node.keywords:
                if kw.arg == "default_factory":
                    return True, "<FACTORY>"
                if kw.arg == "default":
                    return _ast_canon_default(kw.value)
    if isinstance(node, ast.Name):
        if node.id in {"_UNSET", "_MISSING"}:
            return True, "<SENTINEL>"
        return True, "<CONST_REF>"
    return True, "<SENTINEL>"


def _ast_params_from_func(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, *, drop_first: bool = False
) -> list[dict[str, Any]]:
    a = fn.args
    pos_only = list(a.posonlyargs)
    reg_pos = list(a.args)
    all_pos = pos_only + reg_pos
    pad = len(all_pos) - len(a.defaults)
    pos_defaults: list[ast.AST | None] = [None] * pad + list(a.defaults)

    out: list[dict[str, Any]] = []
    for idx, arg in enumerate(all_pos):
        if drop_first and idx == 0:
            continue
        kind = "POSITIONAL_ONLY" if idx < len(pos_only) else "POSITIONAL_OR_KEYWORD"
        has_def, def_c = _ast_canon_default(pos_defaults[idx])
        out.append(
            {
                "name": arg.arg,
                "kind": kind,
                "has_default": has_def,
                "default_canonical": def_c,
            }
        )
    if a.vararg is not None:
        out.append(
            {
                "name": a.vararg.arg,
                "kind": "VAR_POSITIONAL",
                "has_default": False,
                "default_canonical": None,
            }
        )
    for kw_arg, kw_def in zip(a.kwonlyargs, a.kw_defaults, strict=True):
        has_def, def_c = _ast_canon_default(kw_def)
        out.append(
            {
                "name": kw_arg.arg,
                "kind": "KEYWORD_ONLY",
                "has_default": has_def,
                "default_canonical": def_c,
            }
        )
    if a.kwarg is not None:
        out.append(
            {
                "name": a.kwarg.arg,
                "kind": "VAR_KEYWORD",
                "has_default": False,
                "default_canonical": None,
            }
        )
    return out


def _is_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
            return True
        if isinstance(dec, ast.Call):
            if (isinstance(dec.func, ast.Name) and dec.func.id == "dataclass") or (
                isinstance(dec.func, ast.Attribute) and dec.func.attr == "dataclass"
            ):
                return True
    return False


def _ast_params_from_class(cls: ast.ClassDef) -> list[dict[str, Any]] | None:
    if _is_dataclass(cls):
        out: list[dict[str, Any]] = []
        for stmt in cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                has_def, def_c = _ast_canon_default(stmt.value)
                out.append(
                    {
                        "name": stmt.target.id,
                        "kind": "POSITIONAL_OR_KEYWORD",
                        "has_default": has_def,
                        "default_canonical": def_c,
                    }
                )
        return out
    new_fn: ast.FunctionDef | None = None
    init_fn: ast.FunctionDef | None = None
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name == "__new__":
                new_fn = stmt
            elif stmt.name == "__init__":
                init_fn = stmt
    if new_fn is not None:
        return _ast_params_from_func(new_fn, drop_first=True)
    if init_fn is not None:
        return _ast_params_from_func(init_fn, drop_first=True)
    return None


def _resolve_ast_symbol(
    rel: str,
    symbol: str,
    trees: dict[str, ast.Module],
    cfg: Config,
    seen: set[tuple[str, str]] | None = None,
) -> tuple[str, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef] | None:
    seen = seen if seen is not None else set()
    key = (rel, symbol)
    if key in seen or rel not in trees:
        return None
    seen.add(key)
    tree = trees[rel]
    for stmt in tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == symbol:
                return rel, stmt
    # Follow explicit re-exports in the file body.
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                exposed = alias.asname or alias.name
                if exposed != symbol:
                    continue
                if stmt.level >= 1:
                    tgt = _resolve_relative(rel, stmt.level, stmt.module, cfg)
                elif stmt.module:
                    tgt = _module_to_relpath(stmt.module, cfg)
                else:
                    tgt = None
                if tgt is not None:
                    res = _resolve_ast_symbol(tgt, alias.name, trees, cfg, seen)
                    if res is not None:
                        return res
    return None


def _params_match_abi(ast_params: list[dict[str, Any]], exp_params: list[dict[str, Any]]) -> bool:
    if len(ast_params) != len(exp_params):
        return False
    for got, exp in zip(ast_params, exp_params, strict=True):
        if (
            got["name"] != exp["name"]
            or got["kind"] != exp["kind"]
            or got["has_default"] != exp["has_default"]
        ):
            return False
        if got["default_canonical"] == "<CONST_REF>":
            continue
        if got["default_canonical"] != exp["default_canonical"]:
            return False
    return True


def _check_abi_e01(trees: dict[str, ast.Module], cfg: Config) -> list[Finding]:
    if cfg.public_abi_snapshot is None:
        return []
    try:
        snap = json.loads(cfg.public_abi_snapshot.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpatchFatalError(f"Corrupt PUBLIC_ABI snapshot: {exc}") from exc
    if not isinstance(snap, dict):
        raise CheckpatchFatalError("PUBLIC_ABI snapshot root must be a JSON object")

    findings: list[Finding] = []
    init_tree = trees.get("__init__.py")
    if init_tree is None:
        return [
            Finding("A2O-E01", "ERROR", "__init__.py", 1, "missing_init", "Missing top __init__.py")
        ]

    expected_all = set(snap.get("top_level_all", []))
    actual_all = _extract_init_all(init_tree)
    if actual_all is None:
        findings.append(
            Finding(
                "A2O-E01",
                "ERROR",
                "__init__.py",
                1,
                "__all__",
                "Could not statically resolve __all__",
            )
        )
    elif actual_all != expected_all:
        missing = sorted(expected_all - actual_all)
        extra = sorted(actual_all - expected_all)
        findings.append(
            Finding(
                "A2O-E01",
                "ERROR",
                "__init__.py",
                1,
                "__all__",
                f"__all__ mismatch vs PUBLIC_ABI.json (missing={missing}, extra={extra})",
            )
        )

    pub_map = _extract_dict_str_tuple_map(init_tree, "_PUBLIC_EXPORTS")
    for sym, spec in sorted(snap.get("top_level_exports", {}).items()):
        kind = spec.get("kind")
        if kind == "constant":
            continue
        if pub_map and sym in pub_map:
            mod_rel_s, attr_name = pub_map[sym]
            tgt_rel = _resolve_relative("__init__.py", 1, mod_rel_s.lstrip("."), cfg)
            resolved = (
                _resolve_ast_symbol(tgt_rel, attr_name, trees, cfg) if tgt_rel is not None else None
            )
        else:
            resolved = _resolve_ast_symbol("__init__.py", sym, trees, cfg)
        if resolved is None:
            findings.append(
                Finding(
                    "A2O-E01",
                    "ERROR",
                    "__init__.py",
                    1,
                    sym,
                    f"Could not statically resolve public export {sym!r}",
                )
            )
            continue
        def_rel, node = resolved
        if kind == "class":
            if not isinstance(node, ast.ClassDef):
                findings.append(
                    Finding("A2O-E01", "ERROR", def_rel, node.lineno, sym, f"{sym} must be a class")
                )
                continue
            params = _ast_params_from_class(node)
        else:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                findings.append(
                    Finding(
                        "A2O-E01", "ERROR", def_rel, node.lineno, sym, f"{sym} must be callable"
                    )
                )
                continue
            params = _ast_params_from_func(node, drop_first=False)
        if params is not None and not _params_match_abi(params, spec.get("params", [])):
            findings.append(
                Finding(
                    "A2O-E01",
                    "ERROR",
                    def_rel,
                    node.lineno,
                    sym,
                    f"Signature drift for public export {sym} vs docs/PUBLIC_ABI.json",
                )
            )

    # Check plugin_api frozen exports.
    papi = snap.get("plugin_api")
    if isinstance(papi, dict):
        p_rel = _module_to_relpath(str(papi["module"]), cfg)
        p_tree = trees.get(p_rel) if p_rel else None
        if p_tree is None or p_rel is None:
            findings.append(
                Finding(
                    "A2O-E01",
                    "ERROR",
                    str(papi["module"]),
                    1,
                    "plugin_api",
                    "Missing plugin_api module",
                )
            )
        else:
            p_all = set(_extract_list_or_tuple_of_str(p_tree, "__all__") or [])
            for sym in papi.get("frozen_exports", []):
                if sym not in p_all and _resolve_ast_symbol(p_rel, sym, trees, cfg) is None:
                    findings.append(
                        Finding(
                            "A2O-E01",
                            "ERROR",
                            p_rel,
                            1,
                            f"plugin_api.{sym}",
                            f"Missing frozen plugin_api export {sym!r}",
                        )
                    )

    # Check core_schema frozen constants.
    cschema = snap.get("core_schema")
    if isinstance(cschema, dict):
        s_rel = _module_to_relpath(str(cschema["module"]), cfg)
        s_tree = trees.get(s_rel) if s_rel else None
        if s_tree is None or s_rel is None:
            findings.append(
                Finding(
                    "A2O-E01",
                    "ERROR",
                    str(cschema["module"]),
                    1,
                    "core_schema",
                    "Missing core.schema",
                )
            )
        else:
            req_keys = _extract_list_or_tuple_of_str(s_tree, "REQUIRED_META_KEYS")
            if req_keys != list(cschema.get("required_meta_keys", [])):
                findings.append(
                    Finding(
                        "A2O-E01",
                        "ERROR",
                        s_rel,
                        1,
                        "REQUIRED_META_KEYS",
                        "REQUIRED_META_KEYS drift",
                    )
                )
            modes = _extract_list_or_tuple_of_str(s_tree, "SUPPORTED_MODES")
            if modes != list(cschema.get("supported_modes", [])):
                findings.append(
                    Finding(
                        "A2O-E01", "ERROR", s_rel, 1, "SUPPORTED_MODES", "SUPPORTED_MODES drift"
                    )
                )

    # Check external PR locks (lerobot#5829).
    for lock_name, lock in sorted(snap.get("external_pr_locks", {}).items()):
        gf = lock.get("grouping_function")
        if isinstance(gf, dict):
            g_rel = _module_to_relpath(str(gf["module"]), cfg)
            resolved = _resolve_ast_symbol(g_rel, str(gf["name"]), trees, cfg) if g_rel else None
            if resolved is None or not isinstance(resolved[1], ast.FunctionDef):
                findings.append(
                    Finding(
                        "A2O-E01",
                        "ERROR",
                        str(gf["module"]),
                        1,
                        f"{lock_name}.{gf['name']}",
                        f"Missing external PR locked function {gf['module']}.{gf['name']}",
                    )
                )
            elif not _params_match_abi(_ast_params_from_func(resolved[1]), gf.get("params", [])):
                findings.append(
                    Finding(
                        "A2O-E01",
                        "ERROR",
                        resolved[0],
                        resolved[1].lineno,
                        f"{lock_name}.{gf['name']}",
                        f"Signature drift on external PR locked function {gf['name']}",
                    )
                )
        lm = lock.get("lerobot_module")
        if isinstance(lm, dict):
            l_rel = _module_to_relpath(str(lm["module"]), cfg)
            l_tree = trees.get(l_rel) if l_rel else None
            if l_tree is None or l_rel is None:
                findings.append(
                    Finding(
                        "A2O-E01",
                        "ERROR",
                        str(lm["module"]),
                        1,
                        f"{lock_name}.lerobot",
                        "Missing external PR locked lerobot module",
                    )
                )
            else:
                l_all = set(_extract_list_or_tuple_of_str(l_tree, "__all__") or [])
                for sym in lm.get("required_exports", []):
                    if sym not in l_all:
                        findings.append(
                            Finding(
                                "A2O-E01",
                                "ERROR",
                                l_rel,
                                1,
                                f"{lock_name}.{sym}",
                                f"Missing required lerobot export {sym!r} in __all__",
                            )
                        )
                opt_res = _resolve_ast_symbol(l_rel, "ZipSRLeRobotOptimizer", trees, cfg)
                if opt_res is None or not isinstance(opt_res[1], ast.ClassDef):
                    findings.append(
                        Finding(
                            "A2O-E01",
                            "ERROR",
                            l_rel,
                            1,
                            f"{lock_name}.ZipSRLeRobotOptimizer",
                            "Missing ZipSRLeRobotOptimizer class",
                        )
                    )
                elif not _params_match_abi(
                    _ast_params_from_class(opt_res[1]), lm.get("optimizer_init_params", [])
                ):
                    findings.append(
                        Finding(
                            "A2O-E01",
                            "ERROR",
                            opt_res[0],
                            opt_res[1].lineno,
                            f"{lock_name}.ZipSRLeRobotOptimizer",
                            "Signature drift on ZipSRLeRobotOptimizer.__init__",
                        )
                    )
    return findings


def _check_cycles(adj: dict[str, set[str]]) -> list[Finding]:
    """Detect static module-level import cycles deterministically (canonical min-node rotation)."""
    color: dict[str, int] = {}
    stack: list[str] = []
    seen_cycles: set[tuple[str, ...]] = set()
    findings: list[Finding] = []

    def dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(adj.get(u, ())):
            c = color.get(v, 0)
            if c == 0:
                dfs(v)
            elif c == 1 and v in stack:
                idx = stack.index(v)
                cyc = stack[idx:]
                if len(cyc) >= 2:
                    min_i = min(range(len(cyc)), key=lambda i: cyc[i])
                    canon = tuple(cyc[min_i:] + cyc[:min_i])
                    if canon not in seen_cycles:
                        seen_cycles.add(canon)
                        findings.append(
                            Finding(
                                "A2O-E02",
                                "ERROR",
                                canon[0],
                                1,
                                "cycle:" + "->".join(canon),
                                "Static module import cycle: " + " -> ".join((*canon, canon[0])),
                            )
                        )
        stack.pop()
        color[u] = 2

    for node in sorted(adj):
        if color.get(node, 0) == 0:
            dfs(node)
    return findings


def _is_triton_kernel(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id in {"_triton_jit", "triton_jit"}:
            return True
        if isinstance(target, ast.Attribute) and target.attr in {"jit", "autotune"}:
            return True
    return False


def _max_nesting_depth(stmts: list[ast.stmt], *, depth: int = 0) -> int:
    best = depth
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            # Top-level simple early-return/raise guard does not increase nesting depth.
            is_guard = (
                depth == 0
                and not stmt.orelse
                and len(stmt.body) <= 2
                and isinstance(stmt.body[-1], (ast.Return, ast.Raise))
            )
            if is_guard:
                continue
            inner = _max_nesting_depth(stmt.body, depth=depth + 1)
            best = max(best, inner)
            # Flat elif chain counts at the same nesting level.
            orelse = stmt.orelse
            while len(orelse) == 1 and isinstance(orelse[0], ast.If):
                el_node = orelse[0]
                best = max(best, _max_nesting_depth(el_node.body, depth=depth + 1))
                orelse = el_node.orelse
            if orelse:
                best = max(best, _max_nesting_depth(orelse, depth=depth + 1))
        elif isinstance(stmt, CONTROL_FLOW_NODES):
            child_bodies: list[list[ast.stmt]] = []
            for attr in ("body", "orelse", "finalbody"):
                b = getattr(stmt, attr, None)
                if isinstance(b, list) and b:
                    child_bodies.append(b)
            for handler in getattr(stmt, "handlers", []) or []:
                child_bodies.append(handler.body)
            for case in getattr(stmt, "cases", []) or []:
                child_bodies.append(case.body)
            for cb in child_bodies:
                best = max(best, _max_nesting_depth(cb, depth=depth + 1))
    return best


def _count_local_vars(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    locals_set: set[str] = set()
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        # Do not descend into nested functions/classes/lambdas.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            locals_set.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            locals_set.add(node.name)
        stack.extend(ast.iter_child_nodes(node))
    return len(locals_set)


def _discriminant_name(test: ast.AST) -> str | None:
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op = test.ops[0]
        if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot, ast.In)):
            left = test.left
            if isinstance(left, ast.Name):
                return left.id
            if isinstance(left, ast.Attribute):
                return ast.unparse(left)
    return None


def _check_elif_chains(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    rel: str,
    max_branches: int,
    ignores: list[IgnoreTag],
) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        disc = _discriminant_name(node.test)
        if disc is None:
            continue
        # Only start counting at chain head (avoid double-counting inner elifs).
        count = 1
        cur = node
        same = True
        while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            nxt = cur.orelse[0]
            if _discriminant_name(nxt.test) != disc:
                same = False
                break
            count += 1
            cur = nxt
        if same and count > max_branches and not _is_ignored("A2O-W04", node.lineno, ignores):
            out.append(
                Finding(
                    "A2O-W04",
                    "WARN",
                    rel,
                    node.lineno,
                    f"{fn.name}:{disc}:{count}",
                    f"if/elif chain on `{disc}` has {count} branches (max {max_branches})",
                )
            )
    return out


def _parse_staging_manifest(manifest_path: Path, rel_dir: str, today: dt.date) -> list[Finding]:
    if not manifest_path.is_file():
        return [
            Finding(
                "A2O-E08",
                "ERROR",
                rel_dir,
                1,
                "missing_manifest",
                f"Missing STAGING_MANIFEST.md in {rel_dir}",
            )
        ]
    text = manifest_path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---", text, flags=re.DOTALL)
    fm_text = m.group(1) if m else text
    kv: dict[str, str] = {}
    for line in fm_text.splitlines():
        line_s = line.strip()
        if not line_s or line_s.startswith("#") or ":" not in line_s:
            continue
        k, v = line_s.split(":", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    findings: list[Finding] = []
    missing = [k for k in REQUIRED_MANIFEST_KEYS if not kv.get(k)]
    if missing:
        findings.append(
            Finding(
                "A2O-E08",
                "ERROR",
                manifest_path.name,
                1,
                f"{rel_dir}:missing_fields",
                f"STAGING_MANIFEST.md missing required fields: {missing}",
            )
        )
    sunset_raw = kv.get("sunset_date")
    if sunset_raw:
        try:
            sunset = dt.date.fromisoformat(sunset_raw)
        except ValueError:
            findings.append(
                Finding(
                    "A2O-E08",
                    "ERROR",
                    manifest_path.name,
                    1,
                    f"{rel_dir}:invalid_sunset_date",
                    f"Invalid sunset_date {sunset_raw!r} (expected YYYY-MM-DD)",
                )
            )
        else:
            if sunset < today:
                findings.append(
                    Finding(
                        "A2O-E08",
                        "ERROR",
                        manifest_path.name,
                        1,
                        f"{rel_dir}:expired_sunset_date",
                        f"Staging sunset_date expired: {sunset_raw} < {today.isoformat()}",
                    )
                )
    return findings


def _check_canonical_dirs(cfg: Config) -> list[Finding]:
    """A2O-E06: at most 1 `kernels/` dir and at most 1 dir across {sync, delta} under src/."""
    kernels_dirs: list[str] = []
    sync_delta_dirs: list[str] = []
    for p in sorted(cfg.package_root.rglob("*")):
        if not p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(cfg.package_root).as_posix()
        if _in_staging(rel, cfg.staging_dir_name):
            continue
        if p.name == "kernels":
            kernels_dirs.append(rel)
        elif p.name in {"sync", "delta"}:
            sync_delta_dirs.append(rel)
    findings: list[Finding] = []
    if len(kernels_dirs) > 1:
        findings.append(
            Finding(
                "A2O-E06",
                "ERROR",
                cfg.package_root.relative_to(cfg.repo_root).as_posix(),
                1,
                "duplicate_kernels:" + ",".join(kernels_dirs),
                f"Multiple canonical kernels/ directories found: {kernels_dirs}",
            )
        )
    if len(sync_delta_dirs) > 1:
        findings.append(
            Finding(
                "A2O-E06",
                "ERROR",
                cfg.package_root.relative_to(cfg.repo_root).as_posix(),
                1,
                "duplicate_sync_delta:" + ",".join(sync_delta_dirs),
                f"Multiple sync/delta directories found: {sync_delta_dirs}",
            )
        )
    return findings


def run_checks(cfg: Config, today: dt.date) -> list[Finding]:
    findings: list[Finding] = []
    trees: dict[str, ast.Module] = {}
    ignores_map: dict[str, list[IgnoreTag]] = {}
    generated_map: dict[str, bool] = {}
    metrics_map: dict[str, tuple[dict[int, int], int, int]] = {}

    for py_path in _iter_py_files(cfg.package_root):
        rel = py_path.relative_to(cfg.package_root).as_posix()
        try:
            source = py_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            raise CheckpatchFatalError(f"Syntax/read error in {rel}: {exc}") from exc
        ignores, marked_gen = _parse_directives(source, rel, today)
        line_counts, logical_loc, total_tokens = _tokenize_metrics(source, tree, rel)
        trees[rel] = tree
        ignores_map[rel] = ignores
        generated_map[rel] = marked_gen
        metrics_map[rel] = (line_counts, logical_loc, total_tokens)

    # Also validate syntax + directives across tests/.
    for test_path in _iter_py_files(cfg.tests_root):
        t_rel = test_path.relative_to(cfg.repo_root).as_posix()
        try:
            t_src = test_path.read_text(encoding="utf-8")
            ast.parse(t_src, filename=t_rel)
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            raise CheckpatchFatalError(f"Syntax/read error in {t_rel}: {exc}") from exc
        _parse_directives(t_src, t_rel, today)
        if cfg.fossil_test_regex.match(test_path.name):
            findings.append(
                Finding(
                    "A2O-E05",
                    "ERROR",
                    t_rel,
                    1,
                    test_path.name,
                    f"Fossil version/milestone/patch test filename: {test_path.name}",
                )
            )

    # A2O-E01: PUBLIC_ABI snapshot verification.
    findings.extend(_check_abi_e01(trees, cfg))

    # A2O-E06: Single canonical subsystem tree.
    findings.extend(_check_canonical_dirs(cfg))

    # A2O-E08: staging manifests.
    staging_root = cfg.package_root / cfg.staging_dir_name
    if staging_root.is_dir():
        for feat_dir in sorted(p for p in staging_root.iterdir() if p.is_dir()):
            if feat_dir.name == "__pycache__":
                continue
            rel_dir = feat_dir.relative_to(cfg.repo_root).as_posix()
            findings.extend(
                _parse_staging_manifest(feat_dir / "STAGING_MANIFEST.md", rel_dir, today)
            )

    # Per-file checks: E02, E03, E04, E07, W01, W02, W03, W04.
    import_adj: dict[str, set[str]] = {}
    for rel, tree in sorted(trees.items()):
        ignores = ignores_map[rel]
        line_counts, logical_loc, total_tokens = metrics_map[rel]
        src_layer = _classify_layer(rel, cfg)
        is_generated = generated_map[rel] and (
            rel in cfg.generated_allowlist
            or f"{cfg.package_root.relative_to(cfg.repo_root).as_posix()}/{rel}"
            in cfg.generated_allowlist
        )

        # Imports (skip TYPE_CHECKING blocks).
        runtime_nodes = _collect_runtime_ast_nodes(tree)
        targets: set[str] = set()
        for node in runtime_nodes:
            tgts, staging_strs = _resolve_import_targets(rel, node, cfg)
            targets.update(tgts)
            if rel != "__init__.py" and src_layer is not None and src_layer >= 0:
                for st_mod, st_line in staging_strs:
                    findings.append(
                        Finding(
                            "A2O-E03",
                            "ERROR",
                            rel,
                            st_line,
                            f"staging_import:{st_mod}",
                            f"Production layer {src_layer} imports staging target {st_mod!r}",
                        )
                    )
        if rel != "__init__.py" and src_layer is not None and src_layer >= 0:
            top_tgts: set[str] = set()
            for stmt in tree.body:
                if isinstance(stmt, ast.If) and _is_type_checking_if(stmt):
                    continue
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    t, _ = _resolve_import_targets(rel, stmt, cfg)
                    top_tgts.update(t)
            import_adj[rel] = {t for t in top_tgts if t != rel and t != "__init__.py"}

            for tgt in sorted(targets):
                if tgt == rel:
                    continue
                tgt_layer = _classify_layer(tgt, cfg)
                if tgt_layer == -1:
                    findings.append(
                        Finding(
                            "A2O-E03",
                            "ERROR",
                            rel,
                            1,
                            f"staging_import:{tgt}",
                            f"Production layer {src_layer} imports staging module {tgt}",
                        )
                    )
                elif tgt_layer is not None and tgt_layer > src_layer:
                    findings.append(
                        Finding(
                            "A2O-E02",
                            "ERROR",
                            rel,
                            1,
                            f"layer_up:{tgt}",
                            f"Upward DAG edge: {rel} [L{src_layer}] -> {tgt} [L{tgt_layer}]",
                        )
                    )

        # A2O-E04: internal forwarding shims.
        if rel != "__init__.py":
            top_classes = [s for s in tree.body if isinstance(s, ast.ClassDef)]
            top_defs = [
                s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            def_names = {d.name for d in top_defs}
            is_pkg_init = rel.endswith("/__init__.py")
            has_reexport_signal = any(
                isinstance(s, (ast.Import, ast.ImportFrom)) for s in tree.body
            ) or any(
                isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__all__" for t in s.targets)
                for s in tree.body
            )
            if (
                logical_loc < cfg.shim_max_logical_loc
                and not top_classes
                and def_names <= {"__getattr__", "__dir__"}
                and has_reexport_signal
            ):
                pkg_all = _extract_list_or_tuple_of_str(tree, "__all__")
                is_clean_ns_init = (
                    is_pkg_init
                    and logical_loc <= cfg.namespace_init_max_logical_loc
                    and (not def_names or bool(pkg_all))
                )
                if not is_clean_ns_init:
                    findings.append(
                        Finding(
                            "A2O-E04",
                            "ERROR",
                            rel,
                            1,
                            "forwarding_shim",
                            f"Internal forwarding shim detected ({logical_loc} logical LOC)",
                        )
                    )

        # A2O-E07 & A2O-W01: file logical LOC and token density.
        if not is_generated:
            is_core = src_layer == 0
            soft_cap = cfg.core_soft_loc if is_core else cfg.noncore_soft_loc
            hard_cap = cfg.core_hard_loc if is_core else cfg.noncore_hard_loc
            if logical_loc > hard_cap and not _is_ignored("A2O-E07", 0, ignores):
                findings.append(
                    Finding(
                        "A2O-E07",
                        "ERROR",
                        rel,
                        1,
                        "hard_loc",
                        f"Logical LOC {logical_loc} exceeds hard cap {hard_cap}",
                    )
                )
            elif logical_loc > soft_cap and not _is_ignored("A2O-W01", 0, ignores):
                findings.append(
                    Finding(
                        "A2O-W01",
                        "WARN",
                        rel,
                        1,
                        "soft_loc",
                        f"Logical LOC {logical_loc} exceeds soft cap {soft_cap}",
                    )
                )
            density = (total_tokens / logical_loc) if logical_loc else 0.0
            if density > cfg.max_tokens_per_line and not _is_ignored("A2O-E07", 0, ignores):
                findings.append(
                    Finding(
                        "A2O-E07",
                        "ERROR",
                        rel,
                        1,
                        "token_density",
                        f"Token density {density:.2f} tokens/line exceeds {cfg.max_tokens_per_line}",
                    )
                )

        # Per-function W02, W03, W04.
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            triton = _is_triton_kernel(node)
            nest = _max_nesting_depth(node.body, depth=0)
            nest_cap = cfg.triton_max_nesting if triton else cfg.max_nesting
            if nest > nest_cap and not _is_ignored("A2O-W02", node.lineno, ignores):
                findings.append(
                    Finding(
                        "A2O-W02",
                        "WARN",
                        rel,
                        node.lineno,
                        f"nesting:{node.name}",
                        f"Function `{node.name}` nesting depth {nest} > {nest_cap}",
                    )
                )

            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            fn_loc = sum(1 for ln in line_counts if node.lineno <= ln <= end_line)
            fn_soft = cfg.triton_fn_soft_loc if triton else cfg.fn_soft_loc
            fn_hard = cfg.triton_fn_hard_loc if triton else cfg.fn_hard_loc
            if fn_loc > fn_hard and not _is_ignored("A2O-W03", node.lineno, ignores):
                findings.append(
                    Finding(
                        "A2O-W03",
                        "ERROR",
                        rel,
                        node.lineno,
                        f"fn_loc_hard:{node.name}",
                        f"Function `{node.name}` logical LOC {fn_loc} > hard cap {fn_hard}",
                    )
                )
            elif fn_loc > fn_soft and not _is_ignored("A2O-W03", node.lineno, ignores):
                findings.append(
                    Finding(
                        "A2O-W03",
                        "WARN",
                        rel,
                        node.lineno,
                        f"fn_loc_soft:{node.name}",
                        f"Function `{node.name}` logical LOC {fn_loc} > soft cap {fn_soft}",
                    )
                )

            if not triton:
                n_locals = _count_local_vars(node)
                if n_locals > cfg.fn_hard_locals and not _is_ignored(
                    "A2O-W03", node.lineno, ignores
                ):
                    findings.append(
                        Finding(
                            "A2O-W03",
                            "ERROR",
                            rel,
                            node.lineno,
                            f"fn_locals_hard:{node.name}",
                            f"Function `{node.name}` local vars {n_locals} > hard cap {cfg.fn_hard_locals}",
                        )
                    )
                elif n_locals > cfg.fn_soft_locals and not _is_ignored(
                    "A2O-W03", node.lineno, ignores
                ):
                    findings.append(
                        Finding(
                            "A2O-W03",
                            "WARN",
                            rel,
                            node.lineno,
                            f"fn_locals_soft:{node.name}",
                            f"Function `{node.name}` local vars {n_locals} > soft cap {cfg.fn_soft_locals}",
                        )
                    )

            findings.extend(_check_elif_chains(node, rel, cfg.max_elif_chain, ignores))

    # Static top-level import cycle detection (A2O-E02).
    findings.extend(_check_cycles(import_adj))
    findings.sort(key=lambda f: (f.rule, f.path, f.line, f.symbol))
    return findings


def _summarize(findings: list[Finding]) -> dict[str, Any]:
    fp_counts = collections.Counter(f.fingerprint() for f in findings)
    rule_counts = collections.Counter(f.rule for f in findings)
    return {
        "schema_version": 1,
        "total_findings": len(findings),
        "rule_counts": dict(sorted(rule_counts.items())),
        "fingerprints": dict(sorted(fp_counts.items())),
    }


def _render_text(
    findings: list[Finding],
    new_fps: dict[str, int] | None = None,
    stale_fps: dict[str, int] | None = None,
) -> str:
    lines: list[str] = []
    for f in findings:
        lines.append(f"{f.severity}: {f.rule} {f.path}:{f.line} [{f.symbol}] {f.message}")
    if new_fps:
        lines.append("--- RATCHET REGRESSIONS (new violations) ---")
        for fp, delta in sorted(new_fps.items()):
            lines.append(f"  +{delta} {fp}")
    if stale_fps:
        lines.append("--- RATCHET BLOAT (shrink baseline) ---")
        for fp, delta in sorted(stale_fps.items()):
            lines.append(f"  -{delta} {fp}")
    rc = collections.Counter(f.rule for f in findings)
    summary = ", ".join(f"{k}={v}" for k, v in sorted(rc.items())) or "clean"
    lines.append(f"a2o-checkpatch summary: total={len(findings)} ({summary})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A2O Labs pure-stdlib checkpatch gate")
    parser.add_argument("--config", default=".a2o-checkpatch.toml")
    parser.add_argument("--baseline", default=".a2o-checkpatch-baseline.json")
    parser.add_argument("--root", default=None)
    parser.add_argument("--today", default=None, help="Override UTC date (YYYY-MM-DD)")
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--ratchet", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    try:
        today = (
            _parse_iso_date(args.today, "--today")
            if args.today
            else dt.datetime.now(dt.timezone.utc).date()
        )
        cfg_path = Path(args.config)
        root_opt = Path(args.root).resolve() if args.root else None
        if root_opt and not cfg_path.is_absolute():
            cfg_path = root_opt / cfg_path
        cfg = load_config(cfg_path, root_opt)
        findings = run_checks(cfg, today)
        summary = _summarize(findings)

        base_path = Path(args.baseline)
        if not base_path.is_absolute():
            base_path = cfg.repo_root / base_path

        if args.write_baseline:
            base_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            if args.format == "json":
                print(json.dumps(summary, indent=2, sort_keys=True))
            else:
                print(f"wrote baseline {base_path} (total={summary['total_findings']})")
            return 0

        new_fps: dict[str, int] = {}
        stale_fps: dict[str, int] = {}
        exit_code = 0

        if args.ratchet:
            if not base_path.is_file():
                raise CheckpatchFatalError(f"Missing baseline JSON: {base_path}")
            try:
                base_data = json.loads(base_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise CheckpatchFatalError(f"Corrupt baseline JSON {base_path}: {exc}") from exc
            if not isinstance(base_data, dict) or not isinstance(
                base_data.get("fingerprints"), dict
            ):
                raise CheckpatchFatalError(f"Invalid baseline JSON schema in {base_path}")
            cur_fps: dict[str, int] = summary["fingerprints"]
            old_fps: dict[str, int] = base_data["fingerprints"]
            for fp in sorted(set(cur_fps) | set(old_fps)):
                c = int(cur_fps.get(fp, 0))
                o = int(old_fps.get(fp, 0))
                if c > o:
                    new_fps[fp] = c - o
                elif o > c:
                    stale_fps[fp] = o - c
            if new_fps or stale_fps:
                exit_code = 1
        else:
            has_err = any(f.severity == "ERROR" for f in findings)
            has_warn = any(f.severity == "WARN" for f in findings)
            if has_err or (args.strict and has_warn):
                exit_code = 1

        if args.format == "json":
            payload = {
                **summary,
                "exit_code": exit_code,
                "findings": [dataclasses.asdict(f) for f in findings],
                "new_regressions": new_fps,
                "stale_baseline": stale_fps,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(_render_text(findings, new_fps=new_fps, stale_fps=stale_fps))
        return exit_code
    except CheckpatchFatalError as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
