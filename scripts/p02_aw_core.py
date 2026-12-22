#!/usr/bin/env python3
"""Core AST analysis, sanitization, validation, override, and metrics for P0-2 AppWorld diagnosis."""

from __future__ import annotations

import ast
import copy
import re
from collections import Counter
from math import comb
from typing import Any, Callable

API_CALL_RE = re.compile(r"apis\.([a-zA-Z_]\w*)\.([a-zA-Z_]\w*)\s*\(")
API_NAME_RE = re.compile(r"apis\.([a-zA-Z_]\w*)\.([a-zA-Z_]\w*)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b")
OUTPUT_ERROR_RE = re.compile(
    r"(?:Execution failed\.|Traceback \(most recent call last\)|"
    r"Response status code\s*(?:4\d\d|5\d\d)|"
    r'"detail"\s*:\s*"[^"]*(?:error|invalid|unauthorized|not found|incorrect|already|forbidden|failed)|'
    r"Exception:|SyntaxError:|TypeError:|KeyError:|ValueError:|AttributeError:|NameError:|IndexError:)",
    re.IGNORECASE,
)

READ_PREFIXES = (
    "show",
    "search",
    "list",
    "get",
    "read",
    "find",
    "fetch",
    "check",
    "count",
    "view",
    "download",
)

WRITE_PREFIXES = (
    "create",
    "update",
    "delete",
    "remove",
    "add",
    "send",
    "like",
    "unlike",
    "follow",
    "unfollow",
    "play",
    "pause",
    "copy",
    "write",
    "save",
    "set",
    "put",
    "post",
    "pay",
    "request",
    "transfer",
    "place",
    "cancel",
    "return",
    "reply",
    "forward",
    "approve",
    "reject",
    "accept",
    "decline",
    "review",
    "rate",
    "mark",
    "move",
    "archive",
    "star",
    "unstar",
    "edit",
    "modify",
    "rename",
    "share",
    "book",
    "order",
    "buy",
    "checkout",
    "submit",
    "register",
    "verify",
    "confirm",
    "withdraw",
    "deposit",
    "split",
    "settle",
    "remind",
    "schedule",
    "reschedule",
    "upload",
    "clear",
    "reset",
    "close",
    "reopen",
    "start",
    "stop",
    "block",
    "unblock",
    "mute",
    "unmute",
    "pin",
    "unpin",
    "flag",
    "report",
    "invite",
    "join",
    "leave",
    "assign",
    "subscribe",
    "unsubscribe",
    "make",
)

AUTH_KEYWORDS = (
    "login",
    "logout",
    "signup",
    "reset_password",
    "access_token",
    "refresh_token",
    "password",
)

VERIFICATION_CUES = ("Trigger:", "Check:", "Success condition:", "Recovery:")
COMMON_SMALL_KWARGS = {"page_index", "page_limit", "limit", "offset", "page", "app_name", "api_name"}
EXPECTED_SAFE_STRINGS = {
    "execute",
    "verify_read",
    "api_docs",
    "supervisor",
    "spotify",
    "venmo",
    "file_system",
    "phone",
    "simple_note",
    "gmail",
    "splitwise",
    "amazon",
    "todoist",
    "access_token",
    "page_index",
    "page_limit",
}


def classify_api_call(app: str, method: str) -> str:
    """Classify apis.<app>.<method> into one of 6 static categories."""
    api = f"{app}.{method}"
    if app == "api_docs":
        return "doc_query"
    if api == "supervisor.complete_task":
        return "final_submit"
    if api == "supervisor.show_account_passwords" or any(kw in method for kw in AUTH_KEYWORDS):
        return "auth_login"
    prefix = method.split("_", 1)[0]
    if prefix in READ_PREFIXES or method == "file_exists":
        return "read_business"
    if prefix in WRITE_PREFIXES:
        return "write_state_change"
    return "other_business"


def _infer_arg_type(node: ast.AST) -> str:
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "None"
        if isinstance(node.value, bool):
            return "bool"
        return type(node.value).__name__
    if isinstance(node, ast.List):
        return "list"
    if isinstance(node, ast.Dict):
        return "dict"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Set):
        return "set"
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return "var"
    if isinstance(node, ast.JoinedStr):
        return "str"
    return "expr"


def _extract_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_extract_names(elt))
        return out
    return []


def _extract_apis_call_target(func: ast.AST) -> tuple[str, str] | None:
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Attribute)
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "apis"
    ):
        return func.value.attr, func.attr
    return None


def _output_has_error(output: str | None) -> bool:
    if output is None:
        return False
    return bool(OUTPUT_ERROR_RE.search(output))


def _try_prefix_ast(code: str) -> ast.AST | None:
    lines = code.splitlines()
    for end in range(len(lines) - 1, 0, -1):
        cand = "\n".join(lines[:end])
        if not cand.strip():
            continue
        try:
            return ast.parse(cand)
        except SyntaxError:
            continue
    return None


def _extract_calls_from_tree(tree: ast.AST) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    assign_map: dict[int, list[str]] = {}
    referenced_names: set[str] = set()
    assigned_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets: list[str] = []
            for t in node.targets:
                targets.extend(_extract_names(t))
            assigned_names.update(targets)
            if isinstance(node.value, ast.Call):
                assign_map[id(node.value)] = targets
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            referenced_names.add(node.id)

    calls: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _extract_apis_call_target(node.func)
        if target is None:
            continue
        app, method = target
        kw_names = sorted(k.arg for k in node.keywords if k.arg)
        arg_types = {f"pos_{i}": _infer_arg_type(a) for i, a in enumerate(node.args)}
        for k in node.keywords:
            if k.arg:
                arg_types[k.arg] = _infer_arg_type(k.value)
        avars = assign_map.get(id(node), [])
        calls.append(
            {
                "app": app,
                "method": method,
                "api": f"{app}.{method}",
                "category": classify_api_call(app, method),
                "n_pos_args": len(node.args),
                "kwarg_names": kw_names,
                "inferred_arg_types": arg_types,
                "assigned_vars": avars,
                "regex_only": False,
                "lineno": getattr(node, "lineno", None),
            }
        )
    calls.sort(key=lambda c: (c["lineno"] or 0, c["api"]))
    return calls, assigned_names, referenced_names


def parse_code_calls(
    code: str,
    invalid: bool = False,
    output: str | None = None,
    truncation_limit: int = 800,
) -> dict[str, Any]:
    """Parse an AppWorld Python step into structured API calls and flags."""
    raw = str(code or "")
    code_truncated = len(raw) >= truncation_limit
    output_logged = output is not None
    output_failed = _output_has_error(output) if output_logged else False
    step_failed = bool(invalid) or output_failed

    tree: ast.AST | None = None
    ast_parse_mode = "empty"
    if raw.strip():
        try:
            tree = ast.parse(raw)
            ast_parse_mode = "full_ast"
        except SyntaxError:
            if code_truncated:
                tree = _try_prefix_ast(raw)
                ast_parse_mode = "truncated_prefix_ast" if tree is not None else "truncated_regex_only"
            else:
                ast_parse_mode = "syntax_error"

    calls: list[dict[str, Any]] = []
    assigned_names: set[str] = set()
    referenced_names: set[str] = set()
    if tree is not None:
        calls, assigned_names, referenced_names = _extract_calls_from_tree(tree)

    # Supplement any tail/unparsed calls via regex without duplicating already-parsed calls.
    ast_counts = Counter(c["api"] for c in calls)
    regex_counts = Counter(f"{app}.{meth}" for app, meth in API_CALL_RE.findall(raw))
    for api, rcnt in regex_counts.items():
        diff = rcnt - ast_counts.get(api, 0)
        if diff > 0:
            app, meth = api.split(".", 1)
            for _ in range(diff):
                calls.append(
                    {
                        "app": app,
                        "method": meth,
                        "api": api,
                        "category": classify_api_call(app, meth),
                        "n_pos_args": None,
                        "kwarg_names": [],
                        "inferred_arg_types": {},
                        "assigned_vars": [],
                        "regex_only": True,
                        "lineno": None,
                    }
                )

    has_pagination = any(
        tok in raw for tok in ("page_index", "page_limit", "while True", "offset")
    )
    has_pagination_guard = has_pagination and any(
        tok in raw for tok in ("break", "len(", "not ")
    )
    has_filter_agg = any(
        tok in raw for tok in ("sorted(", "max(", "min(", "sum(", "set(", "len(", "if ")
    ) or ("[" in raw and " for " in raw and "]" in raw)
    has_print_inspect = "print(" in raw or "pprint(" in raw

    return {
        "ast_parse_mode": ast_parse_mode,
        "code_truncated": code_truncated,
        "output_logged": output_logged,
        "output_failed": output_failed,
        "step_failed": step_failed,
        "step_category": "invalid_or_failed" if step_failed else "valid",
        "calls": calls,
        "assigned_names": sorted(assigned_names),
        "referenced_names": sorted(referenced_names),
        "has_pagination": has_pagination,
        "has_pagination_guard": has_pagination_guard,
        "has_filter_agg": has_filter_agg,
        "has_print_inspect": has_print_inspect,
    }


def _redact_literal_node(node: ast.AST, kw_name: str | None = None) -> str:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            val = node.value
            if kw_name in ("app_name", "api_name"):
                return repr(val)
            if val.lower() in EXPECTED_SAFE_STRINGS:
                return repr(val)
            if EMAIL_RE.search(val):
                return "'<email>'"
            if kw_name and ("pass" in kw_name.lower() or "token" in kw_name.lower()):
                return "'<secret>'"
            if kw_name == "username":
                return "'<username>'"
            if kw_name == "answer":
                return "'<answer>'"
            return "'<str>'"
        if isinstance(node.value, bool) or node.value is None:
            return repr(node.value)
        if isinstance(node.value, (int, float)):
            if kw_name in ("page_index", "page_limit", "limit", "offset", "page") and abs(node.value) <= 100:
                return repr(node.value)
            if node.value in (0, 1):
                return repr(node.value)
            return "<int>" if isinstance(node.value, int) else "<float>"
    return ast.unparse(node)


def sanitize_code_for_llm(code: str, max_chars: int = 480) -> str:
    """Replace concrete string/numeric/list literals in Python code with abstract placeholders."""
    raw = str(code or "").strip()
    if not raw:
        return ""

    class _Sanitizer(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            # Handle kwargs with context-aware placeholder names.
            new_args = [
                ast.Constant(value="<str>")
                if (isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.lower() not in EXPECTED_SAFE_STRINGS)
                else self.visit(a)
                for a in node.args
            ]
            new_kws = []
            for kw in node.keywords:
                v = kw.value
                if isinstance(v, ast.Constant):
                    txt = _redact_literal_node(v, kw.arg)
                    if txt.startswith("'") and txt.endswith("'"):
                        new_v: ast.AST = ast.Constant(value=txt[1:-1])
                    elif txt in ("<int>", "<float>"):
                        new_v = ast.Name(id=txt, ctx=ast.Load())
                    else:
                        new_v = v
                else:
                    new_v = self.visit(v)
                new_kws.append(ast.keyword(arg=kw.arg, value=new_v))
            node.args = new_args
            node.keywords = new_kws
            return node

        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, str):
                if node.value.lower() in EXPECTED_SAFE_STRINGS:
                    return node
                if EMAIL_RE.search(node.value):
                    return ast.Constant(value="<email>")
                return ast.Constant(value="<str>")
            if isinstance(node.value, bool) or node.value is None:
                return node
            if isinstance(node.value, int):
                return node if node.value in (0, 1) else ast.Name(id="<int>", ctx=ast.Load())
            if isinstance(node.value, float):
                return ast.Name(id="<float>", ctx=ast.Load())
            return node

        def visit_List(self, node: ast.List) -> ast.AST:
            if len(node.elts) > 3:
                return ast.Name(id="<list>", ctx=ast.Load())
            return self.generic_visit(node)

    try:
        tree = ast.parse(raw)
        sanitized = ast.unparse(_Sanitizer().visit(tree))
    except Exception:
        # Regex fallback for truncated/unparseable lines.
        sanitized = EMAIL_RE.sub("<email>", raw)
        sanitized = re.sub(r"(password\s*=\s*)(['\"])[^'\"]*\2", r"\1'<secret>'", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"(access_token\s*=\s*)(['\"])[^'\"]*\2", r"\1'<secret>'", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"(username\s*=\s*)(['\"])[^'\"]*\2", r"\1'<username>'", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"(answer\s*=\s*)(['\"])[^'\"]*\2", r"\1'<answer>'", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"\b\d{3,}\b", "<int>", sanitized)
    sanitized = sanitized.replace("'<email>'", "<email>").replace("'<secret>'", "<secret>")
    sanitized = sanitized.replace("'<username>'", "<username>").replace("'<answer>'", "<answer>")
    if len(sanitized) > max_chars:
        sanitized = sanitized[:max_chars] + " ..."
    return sanitized


def extract_forbidden_literals(source_row: dict[str, Any]) -> dict[str, list[str]]:
    """Extract concrete PII, passwords, usernames, phone numbers, and answers from source train row."""
    emails: set[str] = set()
    secrets: set[str] = set()
    answers: set[str] = set()
    phones: set[str] = set()
    query = str(source_row.get("query") or "")
    emails.update(m.lower() for m in EMAIL_RE.findall(query))
    phones.update(PHONE_RE.findall(query))

    for ev in source_row.get("action_events") or []:
        code = str(ev.get("code") or "")
        emails.update(m.lower() for m in EMAIL_RE.findall(code))
        phones.update(PHONE_RE.findall(code))
        # Parse keywords cleanly if possible.
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = _try_prefix_ast(code) if len(code) >= 800 else None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            val = kw.value.value.strip()
                            if not val:
                                continue
                            klow = kw.arg.lower()
                            if klow in ("password", "new_password", "access_token", "token", "secret") and len(val) >= 4:
                                secrets.add(val)
                            elif klow in ("username", "email", "user_email", "phone_number") and len(val) >= 4:
                                secrets.add(val)
                            elif klow == "answer" and len(val) >= 4:
                                answers.add(val)
        # Regex fallback for truncated lines.
        for pat, bucket in (
            (r"password\s*=\s*['\"]([^'\"]{4,})['\"]", secrets),
            (r"access_token\s*=\s*['\"]([^'\"]{4,})['\"]", secrets),
            (r"username\s*=\s*['\"]([^'\"]{4,})['\"]", secrets),
            (r"answer\s*=\s*['\"]([^'\"]{4,})['\"]", answers),
        ):
            for m in re.findall(pat, code, flags=re.IGNORECASE):
                bucket.add(m.strip())

    # Remove trivial words that could appear legitimately in generic prose.
    stop = {"password", "username", "token", "answer", "none", "null", "true", "false", "email", "test", "user"}
    return {
        "emails": sorted(e for e in emails if len(e) >= 5),
        "secrets": sorted(s for s in secrets if s.lower() not in stop and not s.startswith("<")),
        "answers": sorted(a for a in answers if a.lower() not in stop and not a.startswith("<")),
        "phones": sorted(p for p in phones if len(re.sub(r"\D", "", p)) >= 7),
    }


def check_pii_or_literal_leak(text: str, source_row: dict[str, Any]) -> list[str]:
    """Return list of leaked concrete literals/PII found in candidate text."""
    leaks: list[str] = []
    txt = str(text or "")
    tlow = txt.lower()
    if EMAIL_RE.search(txt):
        for e in EMAIL_RE.findall(txt):
            if e.lower() not in ("user@example.com", "email@example.com"):
                leaks.append(f"email:{e}")
    if PHONE_RE.search(txt):
        for p in PHONE_RE.findall(txt):
            leaks.append(f"phone:{p}")
    forb = extract_forbidden_literals(source_row)
    for cat in ("emails", "secrets", "answers", "phones"):
        for val in forb[cat]:
            if val.lower() in tlow:
                leaks.append(f"{cat}:{val[:24]}")
    return sorted(set(leaks))


def audit_train_episode(row: dict[str, Any]) -> dict[str, Any]:
    """Produce structured static-AST + execution-state audit for one train episode."""
    evs = row.get("action_events") or []
    any_output_logged = any("output" in e and e["output"] is not None for e in evs)
    truncated_step_ids: list[int] = []
    syntax_err_step_ids: list[int] = []
    valid_api_calls: list[dict[str, Any]] = []
    failed_api_calls: list[dict[str, Any]] = []
    valid_api_seq: list[dict[str, Any]] = []
    seen_seq: set[str] = set()
    apps_used: set[str] = set()
    doc_step_ids: list[int] = []
    auth_step_ids: list[int] = []
    has_pw_lookup = False
    has_login = False
    write_apps_seen: dict[str, int] = {}
    post_write_reads: list[dict[str, Any]] = []
    pagination_steps: list[dict[str, Any]] = []
    filter_agg_steps: list[int] = []
    pre_submit_checks: list[int] = []
    submit_step_id: int | None = None
    assigned_by_step: dict[str, int] = {}
    reused_vars: list[dict[str, Any]] = []
    recoveries: list[dict[str, Any]] = []
    last_failed: dict[str, Any] | None = None
    step_summaries: list[dict[str, Any]] = []

    for e in evs:
        sid = int(e.get("step", 0))
        inv = bool(e.get("invalid", False))
        out = e.get("output") if "output" in e else None
        code = str(e.get("code") or "")
        parsed = parse_code_calls(code, invalid=inv, output=out)

        if parsed["code_truncated"]:
            truncated_step_ids.append(sid)
        if parsed["ast_parse_mode"] == "syntax_error":
            syntax_err_step_ids.append(sid)

        # Variable reuse tracking across steps
        for v in parsed["referenced_names"]:
            if v in assigned_by_step and assigned_by_step[v] < sid:
                reused_vars.append({"var": v, "defined_step": assigned_by_step[v], "used_step": sid})
        for v in parsed["assigned_names"]:
            if v not in assigned_by_step:
                assigned_by_step[v] = sid

        step_cats = set()
        step_apis = []
        for c in parsed["calls"]:
            step_cats.add(c["category"])
            step_apis.append(c["api"])
            if c["app"] not in ("api_docs",):
                apps_used.add(c["app"])
            rec = {
                "step": sid,
                "api": c["api"],
                "app": c["app"],
                "method": c["method"],
                "category": c["category"],
                "n_pos_args": c["n_pos_args"],
                "kwarg_names": c["kwarg_names"],
                "inferred_arg_types": c["inferred_arg_types"],
                "regex_only": c["regex_only"],
                "assigned_vars": c["assigned_vars"],
                "observable_effect": (
                    "execution_failed"
                    if parsed["step_failed"]
                    else ("output_confirmed_ok" if parsed["output_logged"] else "unknown")
                ),
            }
            if parsed["step_failed"]:
                failed_api_calls.append(rec)
            else:
                valid_api_calls.append(rec)
                if c["category"] != "doc_query" and c["api"] not in seen_seq:
                    seen_seq.add(c["api"])
                    valid_api_seq.append(rec)
                if c["api"] == "supervisor.show_account_passwords":
                    has_pw_lookup = True
                if c["category"] == "auth_login" and "login" in c["method"]:
                    has_login = True
                if c["category"] == "write_state_change":
                    write_apps_seen.setdefault(c["app"], sid)
                elif c["category"] == "read_business" and c["app"] in write_apps_seen:
                    post_write_reads.append(
                        {"read_step": sid, "app": c["app"], "api": c["api"], "after_write_step": write_apps_seen[c["app"]]}
                    )
            if c["category"] == "final_submit" and submit_step_id is None:
                submit_step_id = sid

        if step_cats == {"doc_query"}:
            doc_step_ids.append(sid)
        if "auth_login" in step_cats and not parsed["step_failed"]:
            auth_step_ids.append(sid)
        if parsed["has_pagination"]:
            pagination_steps.append(
                {
                    "step": sid,
                    "has_guard": parsed["has_pagination_guard"],
                    "invalid": inv,
                }
            )
        if parsed["has_filter_agg"] and not parsed["step_failed"] and step_cats - {"doc_query"}:
            filter_agg_steps.append(sid)
        if not parsed["step_failed"] and parsed["has_print_inspect"] and (step_cats & {"read_business", "write_state_change"}):
            pre_submit_checks.append(sid)

        if parsed["step_failed"]:
            last_failed = {"step": sid, "apis": sorted(set(step_apis))}
        elif last_failed is not None and (step_cats - {"doc_query"}):
            recoveries.append(
                {
                    "failed_step": last_failed["step"],
                    "failed_apis": last_failed["apis"],
                    "recovery_step": sid,
                    "recovery_apis": sorted(set(step_apis)),
                }
            )
            last_failed = None

        step_summaries.append(
            {
                "step": sid,
                "invalid": inv,
                "code_truncated": parsed["code_truncated"],
                "ast_parse_mode": parsed["ast_parse_mode"],
                "apis": sorted(set(step_apis)),
                "categories": sorted(step_cats),
                "has_pagination": parsed["has_pagination"],
                "has_filter_agg": parsed["has_filter_agg"],
                "sanitized_code": sanitize_code_for_llm(code, max_chars=260) if step_cats - {"doc_query"} else "",
            }
        )

    valid_non_doc_apis = sorted({c["api"] for c in valid_api_calls if c["category"] != "doc_query"})
    valid_biz_apis = sorted(
        {c["api"] for c in valid_api_calls if c["category"] not in ("doc_query", "final_submit")}
    )
    failed_apis = sorted({c["api"] for c in failed_api_calls})
    valid_step_ids = sorted(
        int(e.get("step", 0)) for e in evs if not bool(e.get("invalid", False))
    )

    if submit_step_id is not None:
        pre_submit_checks = [s for s in pre_submit_checks if s < submit_step_id]

    verif_evidence_present = bool(
        recoveries
        or pagination_steps
        or filter_agg_steps
        or post_write_reads
        or any(c["category"] == "write_state_change" for c in valid_api_calls)
        or (not bool(row.get("correct", False)))
    )

    return {
        "task_id": str(row.get("task_id", "")),
        "task_idx": int(row.get("task_idx", -1)),
        "source_correct": bool(row.get("correct", False)),
        "source_task_completed": bool(row.get("task_completed", False)),
        "source_steps": int(row.get("steps", len(evs))),
        "output_logged": any_output_logged,
        "truncated_step_ids": truncated_step_ids,
        "syntax_err_step_ids": syntax_err_step_ids,
        "apps_used": sorted(apps_used),
        "valid_non_doc_apis": valid_non_doc_apis,
        "valid_biz_apis": valid_biz_apis,
        "failed_apis": failed_apis,
        "valid_step_ids": valid_step_ids,
        "api_call_sequence": valid_api_seq,
        "valid_api_calls_detail": valid_api_calls,
        "failed_api_calls_detail": failed_api_calls,
        "doc_step_count": len(doc_step_ids),
        "auth_flow": {
            "show_account_passwords": has_pw_lookup,
            "login_called": has_login,
            "auth_step_ids": auth_step_ids,
        },
        "pagination_patterns": pagination_steps,
        "filter_agg_step_ids": filter_agg_steps,
        "return_value_reuse_count": len(reused_vars),
        "return_value_reuse_sample": reused_vars[:6],
        "post_write_reads": post_write_reads,
        "invalid_to_valid_recoveries": recoveries,
        "pre_submit_check_step_ids": pre_submit_checks,
        "submit_step_id": submit_step_id,
        "verification_evidence_present": verif_evidence_present,
        "observable_effect_status": (
            "episode_passed_evaluation_per_call_output_unknown"
            if (not any_output_logged and bool(row.get("correct", False)))
            else (
                "episode_failed_per_call_output_unknown"
                if not any_output_logged
                else "output_logged"
            )
        ),
        "non_doc_step_summaries": [s for s in step_summaries if s["sanitized_code"] or s["invalid"]][:12],
    }


def validate_executable_rewrite(
    parsed_obj: dict[str, Any] | None,
    orig_content: str,
    source_audit: dict[str, Any],
    source_row: dict[str, Any],
    min_ratio: float = 0.72,
    max_ratio: float = 1.25,
) -> tuple[bool, list[str]]:
    """Hard validator for Mechanism E (Executable Memory) rewrites."""
    if not isinstance(parsed_obj, dict):
        return False, ["invalid_json"]
    action = parsed_obj.get("action")
    if action not in ("rewrite", "keep_original"):
        return False, [f"bad_action:{action}"]
    if action == "keep_original":
        return True, []

    revised = str(parsed_obj.get("revised_content") or "").strip()
    errs: list[str] = []
    if not revised:
        return False, ["empty_revised_content"]

    if re.search(r"apis\.<|\.\w+\*\(", revised):
        errs.append("wildcard_or_pseudo_api_syntax")

    explicit_calls = [f"{a}.{m}" for a, m in API_CALL_RE.findall(revised)]
    if not explicit_calls:
        errs.append("missing_explicit_apis_call")

    # Strict whitelist: every apis.<app>.<method> mentioned must be in valid_non_doc_apis of source episode.
    whitelist = set(source_audit.get("valid_non_doc_apis") or [])
    mentioned = [f"{a}.{m}" for a, m in API_NAME_RE.findall(revised)]
    unknown = sorted({api for api in mentioned if api not in whitelist})
    if unknown:
        errs.append(f"hallucinated_or_unverified_apis:{','.join(unknown[:5])}")

    valid_sids = set(source_audit.get("valid_step_ids") or [])
    ev_sids = parsed_obj.get("evidence_step_ids")
    if not isinstance(ev_sids, list) or not ev_sids:
        errs.append("missing_evidence_step_ids")
    else:
        bad_sids = [s for s in ev_sids if not isinstance(s, int) or s not in valid_sids]
        if bad_sids:
            errs.append(f"invalid_evidence_step_ids:{bad_sids[:5]}")

    leaks = check_pii_or_literal_leak(revised, source_row)
    if leaks:
        errs.append(f"pii_or_literal_leak:{','.join(leaks[:5])}")

    lo = int(len(orig_content) * min_ratio)
    hi = int(len(orig_content) * max_ratio)
    if not (lo <= len(revised) <= hi):
        errs.append(f"length_out_of_range:{len(revised)}_not_in_[{lo},{hi}]")
    return len(errs) == 0, errs


def validate_verification_rewrite(
    parsed_obj: dict[str, Any] | None,
    orig_content: str,
    source_audit: dict[str, Any],
    source_row: dict[str, Any],
    min_ratio: float = 0.78,
    max_ratio: float = 1.16,
) -> tuple[bool, list[str]]:
    """Hard validator for Mechanism V (Verification Memory) rewrites."""
    if not isinstance(parsed_obj, dict):
        return False, ["invalid_json"]
    action = parsed_obj.get("action")
    if action not in ("rewrite", "keep_original"):
        return False, [f"bad_action:{action}"]
    if action == "keep_original":
        return True, []

    revised = str(parsed_obj.get("revised_content") or "").strip()
    errs: list[str] = []
    if not revised:
        return False, ["empty_revised_content"]

    # Clean separation from Mechanism E: zero apis.app.method( call templates allowed.
    api_calls = API_CALL_RE.findall(revised)
    if api_calls:
        errs.append(f"forbidden_api_template_in_V:{api_calls[0][0]}.{api_calls[0][1]}")

    missing_cues = [cue for cue in VERIFICATION_CUES if cue not in revised]
    if missing_cues:
        errs.append(f"missing_cues:{','.join(missing_cues)}")

    n_steps = int(source_audit.get("source_steps") or 0)
    ev_sids = parsed_obj.get("evidence_step_ids")
    if not isinstance(ev_sids, list) or not ev_sids:
        errs.append("missing_evidence_step_ids")
    else:
        bad_sids = [s for s in ev_sids if not isinstance(s, int) or not (1 <= s <= n_steps)]
        if bad_sids:
            errs.append(f"invalid_evidence_step_ids:{bad_sids[:5]}")

    leaks = check_pii_or_literal_leak(revised, source_row)
    if leaks:
        errs.append(f"pii_or_literal_leak:{','.join(leaks[:5])}")

    lo = int(len(orig_content) * min_ratio)
    hi = int(len(orig_content) * max_ratio)
    if not (lo <= len(revised) <= hi):
        errs.append(f"length_out_of_range:{len(revised)}_not_in_[{lo},{hi}]")
    return len(errs) == 0, errs


def _fallback_format_memory(
    _hyperedges: list[dict[str, Any]],
    skills: list[dict[str, Any]],
    mistakes: list[dict[str, Any]],
) -> str:
    parts: list[str] = []
    if skills:
        lines = ["### Relevant Skills"]
        for i, sk in enumerate(skills, 1):
            lines.append(f"{i}. **{sk.get('name', '')}**: {sk.get('content', '')}")
        parts.append("\n".join(lines))
    if mistakes:
        lines = ["### Mistakes to Avoid"]
        for i, mk in enumerate(mistakes, 1):
            lines.append(f"{i}. **{mk.get('name', '')}**: {mk.get('content', '')}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def format_overridden_memory(
    orig_nodes: list[dict[str, Any]],
    content_override: dict[str, str],
    format_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]], str] | None = None,
) -> tuple[str, list[str], list[str]]:
    """Read-only content-only override preserving exact Top-K IDs and skill->mistake order."""
    fn = format_fn or _fallback_format_memory
    orig_ids = [str(n["id"]) for n in orig_nodes]
    skills = [
        {**copy.copy(n), "content": content_override.get(str(n["id"]), n["content"])}
        for n in orig_nodes
        if n.get("type") == "skill"
    ]
    mistakes = [
        {**copy.copy(n), "content": content_override.get(str(n["id"]), n["content"])}
        for n in orig_nodes
        if n.get("type") != "skill"
    ]
    out_ids = [str(n["id"]) for n in skills] + [str(n["id"]) for n in mistakes]
    if out_ids != orig_ids:
        raise AssertionError(f"Override reordered retrieval IDs: {orig_ids} != {out_ids}")
    modified = [nid for nid in orig_ids if nid in content_override]
    formatted = fn([], skills, mistakes)
    return formatted, out_ids, modified


def classify_outcome(row: dict[str, Any]) -> str:
    if bool(row.get("correct", False)):
        return "correct"
    if bool(row.get("task_completed", False)):
        return "wrong_submit"
    return "unsubmitted"


def compute_episode_metrics(row: dict[str, Any], compact_view: bool = False) -> dict[str, Any]:
    """Compute Section 9.2 (efficiency) and 9.3 (verification) metrics for one dev episode."""
    evs = row.get("action_events") or []
    any_output_logged = (not compact_view) and any("output" in e and e["output"] is not None for e in evs)

    first_doc_step: int | None = None
    first_valid_login_step: int | None = None
    first_valid_biz_step: int | None = None
    first_confirmed_biz_step: int | None = None
    doc_only_steps = 0
    doc_query_counter: Counter[tuple[str, str]] = Counter()
    invalid_calls = 0
    repeated_ops = 0
    seen_codes: set[str] = set()
    static_biz_apis: set[str] = set()
    confirmed_biz_apis: set[str] = set()

    has_result_check = False
    has_post_write_read = False
    write_apps: set[str] = set()
    write_sigs_seen: Counter[str] = Counter()
    had_failure = False
    fail_then_direct_submit = False
    recovered_after_fail = False
    last_step_failed = False

    for e in evs:
        sid = int(e.get("step", 0))
        inv = bool(e.get("invalid", False))
        code = str(e.get("code") or "")
        if compact_view:
            code = code[:800]
            out = None
        else:
            out = e.get("output") if "output" in e else None
        parsed = parse_code_calls(code, invalid=inv, output=out)

        norm_code = re.sub(r"\s+", " ", code.strip())
        if norm_code:
            if norm_code in seen_codes:
                repeated_ops += 1
            else:
                seen_codes.add(norm_code)

        if inv or parsed["output_failed"]:
            invalid_calls += 1

        step_cats = set()
        step_has_valid_biz = False
        step_has_confirmed_biz = False
        step_has_submit = False
        for c in parsed["calls"]:
            cat = c["category"]
            step_cats.add(cat)
            if cat == "doc_query":
                if first_doc_step is None:
                    first_doc_step = sid
                m_app = re.search(r"app_name\s*=\s*['\"]([^'\"]+)['\"]", code)
                m_api = re.search(r"api_name\s*=\s*['\"]([^'\"]+)['\"]", code)
                doc_query_counter[(c["method"], f"{m_app.group(1) if m_app else ''}:{m_api.group(1) if m_api else ''}")] += 1
            elif cat == "auth_login":
                if not parsed["step_failed"] and first_valid_login_step is None and ("login" in c["method"] or "password" in c["method"]):
                    first_valid_login_step = sid
            elif cat in ("read_business", "write_state_change", "other_business"):
                static_biz_apis.add(c["api"])
                if not inv:
                    step_has_valid_biz = True
                if any_output_logged and (not parsed["step_failed"]):
                    step_has_confirmed_biz = True
                    confirmed_biz_apis.add(c["api"])
                if cat == "write_state_change" and not parsed["step_failed"]:
                    write_apps.add(c["app"])
                    write_sigs_seen[f"{c['api']}|{','.join(c['kwarg_names'])}"] += 1
                elif cat == "read_business" and not parsed["step_failed"]:
                    if c["app"] in write_apps:
                        has_post_write_read = True
                    if parsed["has_print_inspect"] or parsed["has_filter_agg"]:
                        has_result_check = True
            elif cat == "final_submit":
                step_has_submit = True

        if step_cats == {"doc_query"}:
            doc_only_steps += 1
        if step_has_valid_biz and first_valid_biz_step is None:
            first_valid_biz_step = sid
        if step_has_confirmed_biz and first_confirmed_biz_step is None:
            first_confirmed_biz_step = sid

        if parsed["step_failed"]:
            had_failure = True
            last_step_failed = True
        else:
            if had_failure and (step_cats - {"doc_query", "final_submit"}):
                recovered_after_fail = True
            if step_has_submit and last_step_failed:
                fail_then_direct_submit = True
            if not step_has_submit:
                last_step_failed = False

    dup_doc_queries = sum(max(0, c - 1) for c in doc_query_counter.values())
    duplicate_write = any(c >= 2 for c in write_sigs_seen.values()) if write_sigs_seen else False
    max_steps = int(row.get("max_steps", 25))
    outcome = classify_outcome(row)

    # Honest unknown marking for output-dependent fields when output isn't logged.
    return {
        "task_id": str(row.get("task_id", "")),
        "outcome": outcome,
        "steps": int(row.get("steps", len(evs))),
        "hit_max_steps": int(row.get("steps", len(evs))) >= max_steps,
        "unsubmitted": outcome == "unsubmitted",
        "wrong_submit": outcome == "wrong_submit",
        "correct": outcome == "correct",
        "first_doc_step": first_doc_step,
        "first_valid_login_step": first_valid_login_step,
        "first_valid_biz_step": first_valid_biz_step,
        "first_confirmed_biz_step": first_confirmed_biz_step if any_output_logged else "unknown",
        "biz_by_step5": (first_valid_biz_step is not None and first_valid_biz_step <= 5),
        "biz_by_step10": (first_valid_biz_step is not None and first_valid_biz_step <= 10),
        "doc_only_steps": doc_only_steps,
        "dup_doc_queries": dup_doc_queries,
        "invalid_calls": invalid_calls,
        "repeated_ops": repeated_ops,
        "n_static_biz_apis": len(static_biz_apis),
        "n_confirmed_biz_apis": len(confirmed_biz_apis) if any_output_logged else "unknown",
        "has_result_check": has_result_check if any_output_logged else (True if has_result_check else "unknown"),
        "has_post_write_read": has_post_write_read if any_output_logged else (True if has_post_write_read else "unknown"),
        "fail_then_direct_submit": fail_then_direct_submit,
        "duplicate_write": duplicate_write if write_sigs_seen else (False if any_output_logged else "unknown"),
        "recovered_after_fail": recovered_after_fail if had_failure else False,
        "output_logged": any_output_logged,
    }


def exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> tuple[int, int, float]:
    wins = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    losses = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))
    return wins, losses, p


def scenario_clustered_stats(
    a_rows: list[dict[str, Any]],
    b_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_a: dict[str, list[int]] = {}
    by_b: dict[str, list[int]] = {}
    for ra, rb in zip(a_rows, b_rows):
        sc = str(ra.get("scenario_id") or ra["task_id"].rsplit("_", 1)[0])
        by_a.setdefault(sc, []).append(int(bool(ra["correct"])))
        by_b.setdefault(sc, []).append(int(bool(rb["correct"])))
    scs = sorted(by_a)
    w = sum(1 for sc in scs if sum(by_a[sc]) > sum(by_b[sc]))
    t = sum(1 for sc in scs if sum(by_a[sc]) == sum(by_b[sc]))
    l = sum(1 for sc in scs if sum(by_a[sc]) < sum(by_b[sc]))
    n_diff = w + l
    sign_p = (
        1.0
        if n_diff == 0
        else min(1.0, 2.0 * sum(comb(n_diff, k) for k in range(min(w, l) + 1)) / (2**n_diff))
    )
    loso_deltas: list[float] = []
    for drop in scs:
        sa = [x for sc in scs if sc != drop for x in by_a[sc]]
        sb = [x for sc in scs if sc != drop for x in by_b[sc]]
        loso_deltas.append(100.0 * (sum(sa) / len(sa) - sum(sb) / len(sb)))
    return {
        "n_scenarios": len(scs),
        "scenario_w": w,
        "scenario_t": t,
        "scenario_l": l,
        "scenario_wtl": f"{w}/{t}/{l}",
        "scenario_sign_p": round(sign_p, 5),
        "loso_min_pp": round(min(loso_deltas), 2) if loso_deltas else 0.0,
        "loso_max_pp": round(max(loso_deltas), 2) if loso_deltas else 0.0,
    }


def classify_transition(before_row: dict[str, Any], after_row: dict[str, Any]) -> str:
    b = classify_outcome(before_row)
    a = classify_outcome(after_row)
    if b == a:
        if b != "correct" and (int(after_row.get("steps", 0)) < int(before_row.get("steps", 0))):
            return "same_fail_fewer_steps"
        return f"tie_{b}"
    return f"{b}->{a}"
