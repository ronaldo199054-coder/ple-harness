# Copyright 2026 Google LLC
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

"""Pi coding agent harness (`@earendil-works/pi-coding-agent`).

Runs one headless Pi session per task. Pi runs in the serve container while the
task's files live in the task container. `task-tools.ts` replaces Pi's built-in
`read`, `write`, `edit`, and `bash` tools with versions that operate on the task
container through `taskbridge.Relay`, and the task's MCP servers are proxied
through the same relay. Pi's agent loop handles model calls, tool execution,
retries, and conversation compaction, returning its last response as the final
message.

The model is configured from the environment variables set by the evaluator in
`models.json` for each task. Claude and Gemini models use their native APIs
under Pi's built-in provider names (`anthropic` and `google`) so Pi's catalog
supplies their limits, thinking support, and image input capabilities. Any other
model uses the OpenAI-compatible `MODEL_BASE_URL` and `MODEL_API_KEY` under a
custom `model` provider with `UNKNOWN_MODEL` limits.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
# npm ci, from package-lock.json
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")
# pi's --thinking level: off, minimal, low, medium, high, xhigh or max
THINKING = "max"
# stop pi this long before the deadline (less on short tasks) so its answer
# arrives
STOP_BEFORE_SEC = 90
CATALOG_TIMEOUT_SEC = 30
# Request features the Google Cloud route for Claude refuses. pi leaves them
# out, and the Anthropic API works without them too.
COMPAT = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}
# A model pi's catalog does not know gets these limits; tune them for yours.
UNKNOWN_MODEL = {"input": ["text"], "contextWindow": 128000, "maxTokens": 16384}
NOTE = (
    "You are working on an engineering task. Your tools act on the task's Linux"
    " container, whose working directory is {workdir}; it has no internet"
    " access. Read the whole instruction and the files it points to. Before"
    " any long analysis, optimisation or exploration, list every deliverable"
    " the instruction asks for (exact path, name, format, and any record or"
    " system update such as a tracker item or a filed document) and write a"
    " first COMPLETE version of each one early, then improve it in place: the"
    " last version on disk when the run ends is what gets graded, and a"
    " missing deliverable scores zero. Never spend many steps tuning before a"
    " deliverable exists. If a tool, service or API fails, try another route"
    " (other endpoints, the MCP tools, the files on disk) instead of stopping."
    " Before you finish, re-read the instruction and check each deliverable"
    " against it: it exists at the exact path, opens, is in the requested"
    " format, and answers every point asked. Validate structured outputs"
    " with real code before finishing: for IFC files load them with"
    " ifcopenshell and run its schema validation (ifcopenshell.validate) and"
    " fix every error, declare the project length unit (an IfcUnitAssignment"
    " with a LENGTHUNIT) and keep every placement and dimension in that unit;"
    " for routed or placed elements compute real clashes in world coordinates"
    " (routes vs every other solid and vs other services) and roads vs"
    " building footprints, and fix until the count is zero; for graphs, JSON or other schema'd data check that"
    " every reference (e.g. every edge endpoint) exists, required fields are"
    " present and types match the spec; run any checker, validator or test"
    " the task provides. When the task names service entries or sources,"
    " equipment that must be served, or required points (including ones you"
    " read off drawings), also write them to /tmp/harness_requirements.json as"
    " {{\"points\": [{{\"name\", \"x\", \"y\", \"units\": \"mm\"|\"m\","
    " \"services\": [...]}}], \"equipment\": [{{\"name\", \"services\": [...],"
    " \"reach_m\"}}]}} (outside the task directory, never in a deliverable);"
    " the harness checks every routed network reaches them. Re-derive every key number from the source files"
    " (dimensions, cell sizes, loads, limits) rather than assuming them, and"
    " make sure your pass/fail conclusions follow from those numbers."
    " Do not stop until all of that"
    " holds. When you are done, reply with a short summary of what you"
    " delivered and where, the key results, and the basis you relied on."
)
RESUME = (
    "A previous attempt at this task stopped before it finished. Its work may"
    " already be in the task container under {workdir}. Inspect what exists,"
    " keep what is good, then complete every deliverable the instruction"
    " asks for and check each one against it. Make sure a complete version of"
    " every deliverable is on disk before any further refinement.\n\n"
    "The original instruction follows.\n\n"
)
MCP_DESCRIPTION = (
    "Task MCP server `{name}`: this task's project applications (documents,"
    " spreadsheets, email, CAD and the like). Find its tools with tool_search,"
    " then call them."
)
MCP_NOTE = (
    " This task also has MCP servers ({names}). When the instruction mentions"
    " one of them or its tools, or the data you need is not on disk, use"
    " tool_search to find the server's tools (named mcp__<server>__<tool>) and"
    " call them directly; their results are the source of truth."
)
MAX_ATTEMPTS = 3
MIN_RESUME_SEC = 600
# Optional extra wall-clock cap for our own CI only: GitHub Actions kills a job
# at 6 h, which includes ~45 min of setup and the verifier, so a dev run that
# uses the full task budget gets no score. The CI workflow writes this file
# into its checkout; it is not in the repo, so official runs keep the task's
# own agent_timeout_sec.
CI_CAP_FILE = HERE / "ci_max_agent_sec"


def apply_ci_cap(session: taskbridge.Session) -> None:
  """Shortens the session deadline when the CI cap file is present."""
  try:
    cap = float(CI_CAP_FILE.read_text().strip())
  except (OSError, ValueError):
    return
  if cap <= 0:
    return
  limit = time.monotonic() + cap
  if session.deadline is None or limit < session.deadline:
    session.deadline = limit
# Rate-limit / quota stops. Pi's retry treats any error whose text says "quota
# exceeded" or "billing" as permanent (pi-ai NON_RETRYABLE_PROVIDER_LIMIT_ERROR
# _PATTERN), and the Gemini free tier's per-minute 429 says both, so Pi gives up
# at once. These stops are waited out here and do not use up MAX_ATTEMPTS.
RATE_LIMIT_RE = re.compile(
    r"\b429\b|RESOURCE_EXHAUSTED|rate.?limit|too many requests|quota",
    re.IGNORECASE,
)
# Errors that waiting cannot fix: a per-day quota. (A request bigger than the
# per-minute token limit itself gets the same 429 text as a busy minute; it is
# caught by MAX_DRY_RATE_LIMITS below.)
HARD_LIMIT_RE = re.compile(r"PerDay|per day|daily", re.IGNORECASE)
RETRY_IN_RE = re.compile(r"retry in ([0-9.]+)\s*s|retryDelay\W+([0-9.]+)s")
MAX_RATE_LIMIT_RESUMES = 40
# give up waiting after this many rate-limit stops in a row with no successful
# model reply between them (the request no longer fits the per-minute limit)
MAX_DRY_RATE_LIMITS = 4
RATE_LIMIT_DEFAULT_WAIT_SEC = 65
RATE_LIMIT_MAX_WAIT_SEC = 300
CONTINUE = (
    "Your previous turn was interrupted by a temporary model API error. Carry"
    " on with the task from where you stopped; do not start over. Make sure a"
    " complete version of every deliverable is on disk."
)


def rate_limit_wait(error: str | None) -> float | None:
  """Returns seconds to wait before resuming after `error`, or None.

  None means `error` is not a rate-limit or quota stop that waiting can clear.
  """
  if not error or not RATE_LIMIT_RE.search(error):
    return None
  if HARD_LIMIT_RE.search(error):
    return None
  m = RETRY_IN_RE.search(error)
  wait = float(m.group(1) or m.group(2)) if m else RATE_LIMIT_DEFAULT_WAIT_SEC
  return min(wait + 3 + random.uniform(0, 5), RATE_LIMIT_MAX_WAIT_SEC)


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry.

  Returns:
    A tuple of `(provider_name, provider_config)`.
  """
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`.

  If the probe hangs beyond `CATALOG_TIMEOUT_SEC` or fails, returns `False` so
  the model is configured explicitly with `UNKNOWN_MODEL` limits.

  Args:
    name: Provider name (`anthropic`, `google`, or `model`).
    model: Model identifier string.
    env: Subprocess environment variables for the Pi CLI probe.

  Returns:
    `True` if `(name, model)` appears in `pi --list-models`, else `False`.
  """
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task.

  Args:
    agent_dir: Directory where Pi reads its configuration files.
    relay: Local HTTP relay for the task container and its MCP servers.
    session: Active task session.
    env: Environment dictionary passed to Pi subprocesses.

  Returns:
    A tuple of `(provider_name, model_name)`.
  """
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  # `pi --list-models` reads the provider here
  models.write_text(json.dumps({"providers": {name: config}}))
  if not in_catalog(name, model, env):
    config["models"] = [{"id": model, "name": model, **UNKNOWN_MODEL}]
    models.write_text(json.dumps({"providers": {name: config}}))
  settings = {
      "defaultProjectTrust": "never",
      "quietStartup": True,
      "cacheWarming": "off",
      "retry": {"maxRetries": 6, "maxAgentDelayMs": 60000},
  }
  (agent_dir / "settings.json").write_text(json.dumps(settings))
  # `deferred` exposure: the model finds a server's tools with `tool_search`
  # and then calls them directly. Pi's default (`codemode`) needs the model to
  # write a script to reach them, which smaller models often skip.
  servers = {
      s["name"]: {
          "url": relay.mcp_url(s["name"]),
          "timeout": 300,
          "exposure": "deferred",
          "description": MCP_DESCRIPTION.format(name=s["name"]),
      }
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return name, model

# --- enforced verification (harness-side, not prompt-only) ---
# After pi says it is done, the harness itself checks every file pi created or
# changed in the task container, and runs one adversarial review turn. Failures
# are fed back into the same pi conversation and pi must fix them.
MAX_REVIEW_ROUNDS = 3
MIN_REVIEW_SEC = 900  # need this much time left to start a review round
VERIFY_TIMEOUT_SEC = 300
MARK = "/tmp/.harness_start_mark"
# IFC2X3/IFC4/IFC4X3_ADD2 attribute counts, IfcElement and IfcRoot subtypes
# (zlib+base64 JSON, generated from ifcopenshell 0.9 schema wrappers)
IFC_SCHEMA_BLOB = (
    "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"
    "VP5ROYlfMPnwHXIK//nn/wHSvH1D"
)
VERIFY_PY = r"""
import os, sys, json, zipfile, subprocess, tempfile, py_compile, io, time
wd = sys.argv[1]; mark = sys.argv[2]
import base64
try: INSTR = base64.b64decode(sys.argv[3]).decode('utf-8', 'replace') if len(sys.argv) > 3 else ''
except Exception: INSTR = ''
since = os.path.getmtime(mark) if os.path.exists(mark) else 0
SKIP = ('node_modules', '.git', '__pycache__', '.cache', 'site-packages')
fails, oks, changed = [], [], []
import time as _time
DEADLINE = _time.time() + 250
def step_parse(text):
    # Minimal ISO-10303-21 reader: returns {id: (TYPE, args)} plus problems.
    probs = []
    head = text.lstrip()[:200].upper()
    if not head.startswith('ISO-10303-21'):
        probs.append('file does not start with ISO-10303-21;')
    up = text.upper()
    for tok in ('HEADER;', 'FILE_SCHEMA', 'DATA;', 'END-ISO-10303-21'):
        if tok not in up: probs.append(f'missing {tok}')
    i = up.find('DATA;'); body = text[i + 5:] if i >= 0 else text
    recs, buf, q, n = [], [], False, len(body)
    j = 0
    while j < n:
        c = body[j]
        if q:
            buf.append(c)
            if c == "'":
                if j + 1 < n and body[j + 1] == "'": buf.append("'"); j += 1
                else: q = False
        elif c == "'": q = True; buf.append(c)
        elif c == ';': recs.append(''.join(buf).strip()); buf = []
        elif c == '/' and j + 1 < n and body[j + 1] == '*':
            k = body.find('*/', j + 2); j = n if k < 0 else k + 1
        else: buf.append(c)
        j += 1
    ents, dup = {}, []
    def args_of(s):
        pos = [0]
        def val():
            while pos[0] < len(s) and s[pos[0]] in ' \r\n\t': pos[0] += 1
            c = s[pos[0]]
            if c == '(':
                pos[0] += 1; out = []
                while True:
                    while s[pos[0]] in ' \r\n\t,': pos[0] += 1
                    if s[pos[0]] == ')': pos[0] += 1; return out
                    out.append(val())
            if c == "'":
                k = pos[0] + 1; o = []
                while True:
                    if s[k] == "'":
                        if k + 1 < len(s) and s[k + 1] == "'": o.append("'"); k += 2; continue
                        break
                    o.append(s[k]); k += 1
                pos[0] = k + 1; return ('S', ''.join(o))
            if c == '#':
                k = pos[0] + 1
                while k < len(s) and s[k].isdigit(): k += 1
                r = int(s[pos[0] + 1:k]); pos[0] = k; return ('R', r)
            if c == '.':
                k = s.index('.', pos[0] + 1); e = s[pos[0] + 1:k]; pos[0] = k + 1; return ('E', e)
            if c in '$*': pos[0] += 1; return None
            k = pos[0]
            while k < len(s) and s[k] not in ',()': k += 1
            tok = s[pos[0]:k].strip(); pos[0] = k
            if k < len(s) and s[k] == '(':
                pos[0] += 1; inner = []
                while True:
                    while s[pos[0]] in ' \r\n\t,': pos[0] += 1
                    if s[pos[0]] == ')': pos[0] += 1; break
                    inner.append(val())
                return ('T', tok.upper(), inner)
            try: return float(tok)
            except ValueError: return ('X', tok)
        return val()
    for r in recs:
        if not r.startswith('#') or '=' not in r: continue
        a, b = r.split('=', 1)
        try:
            eid = int(a.strip()[1:])
        except ValueError:
            probs.append(f'bad entity id {a[:20]}'); continue
        b = b.strip(); k = b.find('(')
        if k < 0: probs.append(f'#{eid}: no argument list'); continue
        try:
            args = args_of(b[k:])
        except Exception:
            probs.append(f'#{eid}: cannot parse arguments'); continue
        if eid in ents: dup.append(eid)
        ents[eid] = (b[:k].strip().upper(), args)
    if dup: probs.append(f'{len(dup)} duplicate entity id(s), e.g. {["#%d" % d for d in dup[:6]]}')
    missing = set()
    def refs(v):
        if isinstance(v, tuple):
            if v[0] == 'R': yield v[1]
            elif v[0] == 'T':
                for x in v[2]: yield from refs(x)
        elif isinstance(v, list):
            for x in v: yield from refs(x)
    for eid, (t, a) in ents.items():
        for r in refs(a):
            if r not in ents: missing.add((eid, r))
    if missing:
        ex = sorted(missing)[:6]
        probs.append(f'{len(missing)} reference(s) to undefined entities, e.g. ' + ', '.join(f'#{a}->#{b}' for a, b in ex))
    return ents, probs

UNIT_SCALE = {'MILLI': 1e-3, 'CENTI': 1e-2, 'DECI': 1e-1, 'KILO': 1e3, None: 1.0}
def step_units(ents):
    # Returns (scale_to_metre or None, description, problems).
    def g(v):
        return ents.get(v[1]) if isinstance(v, tuple) and v[0] == 'R' else None
    projs = [a for t, a in ents.values() if t == 'IFCPROJECT']
    if len(projs) != 1:
        return None, '', [f'expected exactly one IfcProject, found {len(projs)}']
    p = projs[0]
    ua = g(p[8]) if len(p) > 8 else None
    if not ua or ua[0] != 'IFCUNITASSIGNMENT':
        return None, '', ['IfcProject.UnitsInContext is missing (no IfcUnitAssignment): add one with a LENGTHUNIT']
    for u in ua[1][0] if ua[1] and isinstance(ua[1][0], list) else []:
        e = g(u)
        if not e: continue
        t, a = e
        if t == 'IFCSIUNIT' and len(a) >= 4 and a[1] == ('E', 'LENGTHUNIT'):
            pre = a[2][1] if isinstance(a[2], tuple) else None
            return UNIT_SCALE.get(pre, 1.0), f"{(pre or '').lower()}metre", []
        if t == 'IFCCONVERSIONBASEDUNIT' and len(a) >= 2 and a[1] == ('E', 'LENGTHUNIT'):
            return None, f'conversion-based {a[2][1] if isinstance(a[2], tuple) else "?"}', []
    return None, '', ['the IfcUnitAssignment has no LENGTHUNIT (IfcSIUnit(*,.LENGTHUNIT.,$,.METRE.) or MILLI): graders reject IFC without a length unit']

# --- schema-level STEP checks (pure Python; task containers may lack ifcopenshell) ---
import base64 as _b64, zlib as _zlib, re as _re
_SCH = json.loads(_zlib.decompress(_b64.b64decode('__SCHEMA_BLOB__')))
_GUIDC = set('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$')
def step_schema_name(text):
    m = _re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text[:5000], _re.I)
    s = (m.group(1) if m else '').upper()
    if s.startswith('IFC4X3'): return 'IFC4X3_ADD2'
    if s.startswith('IFC4'): return 'IFC4'
    if s.startswith('IFC2X3'): return 'IFC2X3'
    return None
def _s(v):
    return v[1] if isinstance(v, tuple) and v[0] == 'S' else None
def _r(v):
    return v[1] if isinstance(v, tuple) and v[0] == 'R' else None
def _rl(v):
    return [x[1] for x in v if isinstance(x, tuple) and x[0] == 'R'] if isinstance(v, list) else []
def step_semantics(ents, schema, label):
    # Attribute counts, GlobalIds, spatial structure (storeys) and containment.
    if not schema or schema not in _SCH['n']:
        return
    cnt, elem, roots = _SCH['n'][schema], set(_SCH['e'][schema]), set(_SCH['r'][schema])
    badn, unknown = {}, {}
    for eid, (t, a) in ents.items():
        if not t.startswith('IFC'): continue
        if t not in cnt:
            unknown.setdefault(t, []).append(eid); continue
        if len(a) != cnt[t]:
            badn.setdefault((t, len(a), cnt[t]), []).append(eid)
    for (t, n, want), ids in list(badn.items())[:10]:
        fails.append(f'{label}: {len(ids)} {t} instance(s) (e.g. #{ids[0]}) have {n} attributes but {schema} defines {want}: every attribute after the first extra/missing one is read in the wrong slot (e.g. a storey Elevation or a building address becomes unset). Write exactly the schema attribute list (use ifcopenshell.api / create_entity with keyword arguments instead of hand-written STEP).')
    if unknown:
        fails.append(f'{label}: entity type(s) not instantiable in {schema}: ' + ', '.join(f'{t} (#{v[0]})' for t, v in list(unknown.items())[:8]))
    # GlobalId: 22 chars of the IFC base64 alphabet, first char 0-3, unique
    seen, badg, dupg = {}, [], []
    for eid, (t, a) in ents.items():
        if t not in roots or not a: continue
        g = _s(a[0])
        if g is None or len(g) != 22 or any(c not in _GUIDC for c in g) or g[0] not in '0123':
            badg.append((eid, t, g))
        elif g in seen: dupg.append((eid, seen[g]))
        else: seen[g] = eid
    if badg:
        fails.append(f'{label}: {len(badg)} invalid GlobalId(s) (must be 22 chars of 0-9A-Za-z_$ with first char 0-3, i.e. a compressed 128-bit UUID; use ifcopenshell.guid.new()), e.g. ' + ', '.join(f'#{e} {t} {g!r}' for e, t, g in badg[:4]))
    if dupg:
        fails.append(f'{label}: {len(dupg)} duplicate GlobalId(s), e.g. ' + ', '.join(f'#{a}=#{b}' for a, b in dupg[:5]))
    # spatial structure
    parent, children = {}, {}
    contained, decomposed = {}, set()
    for eid, (t, a) in ents.items():
        if t in ('IFCRELAGGREGATES', 'IFCRELNESTS') and len(a) >= 6:
            p = _r(a[4])
            for c in _rl(a[5]):
                parent[c] = p; children.setdefault(p, []).append(c); decomposed.add(c)
        elif t == 'IFCRELCONTAINEDINSPATIALSTRUCTURE' and len(a) >= 6:
            s = _r(a[5])
            for c in _rl(a[4]): contained[c] = s
    T = lambda i: ents.get(i, ('?', []))[0]
    nm = lambda i: _s(ents[i][1][2]) if i in ents and len(ents[i][1]) > 2 and _s(ents[i][1][2]) else f'#{i}'
    storeys = [i for i, (t, a) in ents.items() if t == 'IFCBUILDINGSTOREY']
    orphan = [i for i in storeys if T(parent.get(i)) not in ('IFCBUILDING', 'IFCBUILDINGSTOREY')]
    if orphan:
        fails.append(f'{label}: {len(orphan)} IfcBuildingStorey not aggregated into an IfcBuilding: {[nm(i) for i in orphan[:6]]}')
    by_b = {}
    for i in storeys:
        by_b.setdefault(parent.get(i), []).append(i)
    nst, noel = 0, []
    for b, sts in by_b.items():
        el, names = {}, {}
        for i in sts:
            a = ents[i][1]
            e = a[9] if len(a) == cnt.get('IFCBUILDINGSTOREY', 10) and len(a) > 9 else None
            if not isinstance(e, float):
                noel.append(f'{nm(i)} (#{i}, attribute 10 = {a[9] if len(a) > 9 else "missing"!s:.20})')
                continue
            el.setdefault(round(e, 4), []).append(nm(i)); names.setdefault(nm(i), []).append(i)
        bn = nm(b) if b else '(no building)'
        for e, ns in el.items():
            if len(ns) > 1:
                fails.append(f'{label}: building {bn}: storeys {ns} share the same Elevation {e}: each storey of a building needs a distinct elevation')
        for n, ids in names.items():
            if len(ids) > 1:
                fails.append(f'{label}: building {bn}: {len(ids)} storeys share the name {n!r}')
        nst += len(sts)
    if noel:
        fails.append(f'{label}: {len(noel)} storey(s) have no readable Elevation, so graders see duplicate/undefined storey levels: {noel[:8]}; set IfcBuildingStorey.Elevation (10th attribute) to each storey level in project length units')
    # containment: every physical element must sit in the spatial structure
    loose, in_bld = [], []
    for eid, (t, a) in ents.items():
        if t not in elem: continue
        if eid in contained:
            if storeys and T(contained[eid]) == 'IFCBUILDING': in_bld.append(eid)
            continue
        p, k = eid, 0
        while p in parent and p not in contained and k < 20: p = parent[p]; k += 1
        if p in contained or T(p) in ('IFCBUILDINGSTOREY', 'IFCBUILDING', 'IFCSITE', 'IFCSPACE', 'IFCFACILITY', 'IFCFACILITYPART', 'IFCBRIDGE', 'IFCROAD', 'IFCRAILWAY', 'IFCMARINEFACILITY'):
            continue
        loose.append(eid)
    if loose:
        fails.append(f'{label}: {len(loose)} element(s) are in no spatial container (no IfcRelContainedInSpatialStructure to a storey/site/space, and not part of a contained assembly), e.g. ' + ', '.join(f'{T(i)} {nm(i)}' for i in loose[:6]))
    if in_bld:
        oks.append(f'{label}: WARNING {len(in_bld)} element(s) are contained directly in an IfcBuilding although storeys exist; check the required spatial structure')
    oks.append(f'{label}: {schema} schema-level checks done: {len(ents)} entities, {nst} storeys in {len(by_b)} building(s)')

# --- requirement points / equipment named in the task's own inputs ---
_PT = _re.compile(r'(?i)\b(entry|entries|entrance|source|feed(?:er)?|point of connection|poc|service connection|riser|supply point|tie[- ]in)\b[^.\n]{0,80}?\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)(?:\s*,\s*(-?\d+(?:\.\d+)?))?\s*\)')
_EQ = _re.compile(r'\b([A-Z]{2,6}-[A-Z]?\d{1,3}[A-Z]?)\b')
def task_requirements(wd, since, instr_text):
    pts, eqs, srcs = [], set(), []
    texts = [('instruction', instr_text or '')]
    for root, dirs, files in os.walk(wd):
        dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith('.') and d not in ('output', 'outputs', 'submission')]
        for fn in files:
            p = os.path.join(root, fn)
            if not fn.lower().endswith(('.json', '.csv', '.txt', '.md', '.yaml', '.yml', '.tsv')): continue
            try:
                if os.path.getmtime(p) > since or os.path.getsize(p) > 2_000_000: continue
                texts.append((os.path.relpath(p, wd), open(p, encoding='utf-8', errors='replace').read()))
            except OSError: pass
    for src, tx in texts:
        for m in _PT.finditer(tx):
            pts.append({'name': f'{m.group(1)} ({src})', 'xy': (float(m.group(2)), float(m.group(3))), 'decl': False})
        if src != 'instruction':
            eqs.update(_EQ.findall(tx))
    try:
        rq = json.load(open('/tmp/harness_requirements.json'))
        for p in rq.get('points', []) or []:
            sc = 0.001 if str(p.get('units', 'm')).lower().startswith('mm') else 1.0
            pts.append({'name': str(p.get('name', 'declared point')), 'xy': (float(p['x']) * sc, float(p['y']) * sc), 'decl': True, 'services': p.get('services'), 'reach': float(p.get('reach_m', 2.5)), 'scaled': True})
        for e in rq.get('equipment', []) or []:
            if isinstance(e, dict): eqs.add(str(e.get('name'))); srcs.append(e)
            else: eqs.add(str(e))
    except Exception:
        pass
    return pts[:20], sorted(eqs)[:400], srcs
REQ = None
def req_geom_checks(boxes, info, groups, label):
    import numpy as np
    global REQ
    if REQ is None:
        REQ = task_requirements(wd, since, INSTR)
    pts, eqs, srcs = REQ
    names = {}
    for i, (c, n, o) in info.items(): names.setdefault(n.upper(), i)
    fam = {n.split('-')[0] for n in names if '-' in n}
    miss = [e for e in eqs if e.split('-')[0] in fam and e.upper() not in names]
    if miss:
        fails.append(f'{label}: {len(miss)} item(s) listed in the task inputs are not in the model by name although the model has others of the same kind: {miss[:12]} (model every listed item, named as in the inputs, and connect it)')
    G = {g: np.array([boxes[i] for i in gi]) for g, gi in groups.items()}
    def dist(b, B):
        d = np.maximum(0, np.maximum(B[:, :3] - b[3:], b[:3] - B[:, 3:]))
        return float(np.sqrt((d ** 2).sum(1)).min())
    def svc_ok(g, want):
        return not want or any(str(w).lower() in g.lower() for w in want)
    for e in srcs:
        i = names.get(str(e.get('name')).upper())
        if i is None: continue
        reach = float(e.get('reach_m', 2.5))
        for g, B in G.items():
            if not e.get('services') or not svc_ok(g, e.get('services')): continue
            d = dist(boxes[i], B)
            if d > reach: fails.append(f'{label}: {e.get("name")} is {d:.2f} m from the nearest {g} element (declared reach {reach} m): it is not served')
    if not pts or not G: return
    allB = np.concatenate(list(G.values()))
    lo, hi = allB[:, :2].min(0) - 3, allB[:, :2].max(0) + 3
    for p in pts:
        cand = [1.0] if p.get('scaled') else [1.0, 0.001]
        xy = None
        for sc in cand:
            q = np.array(p['xy']) * sc
            if (q >= lo).all() and (q <= hi).all(): xy = q; break
        if xy is None:
            oks.append(f'{label}: point {p["name"]} {p["xy"]} lies outside the routed extent in both m and mm readings; check it'); continue
        res = []
        for g, B in G.items():
            if p.get('services') and not svc_ok(g, p['services']): continue
            d = np.maximum(0, np.maximum(B[:, :2] - xy, xy - B[:, 3:5]))
            dd = float(np.sqrt((d ** 2).sum(1)).min())
            res.append((g, dd))
        far = [(g, d) for g, d in res if d > p.get('reach', 2.5)]
        msg = ', '.join(f'{g} {d:.2f} m' for g, d in res)
        if far:
            fails.append(f'{label}: required point {p["name"]} at {tuple(round(v, 3) for v in xy)} m: plan distance to nearest element per service: {msg}; services farther than {p.get("reach", 2.5)} m ({[g for g, _ in far]}) are not fed from it. Extend each network to that point (or state why the point does not apply).')
        else:
            oks.append(f'{label}: required point {p["name"]}: {msg}')

def _num(v):
    return float(v) if isinstance(v, float) else 0.0
def step_footprints(ents):
    # World XY footprint polygons of products whose body is an extruded profile.
    def g(v):
        return ents.get(v[1]) if isinstance(v, tuple) and v[0] == 'R' else None
    def coords(v):
        e = g(v)
        return [_num(x) for x in e[1][0]] if e and e[0] == 'IFCCARTESIANPOINT' else [0.0, 0.0, 0.0]
    def axis(v):
        # (origin(x,y), cos, sin) of an IfcAxis2Placement2D/3D, rotation about Z only
        e = g(v)
        if not e: return (0.0, 0.0, 1.0, 0.0)
        a = e[1]; o = coords(a[0]) + [0, 0]
        rd = g(a[2]) if e[0] == 'IFCAXIS2PLACEMENT3D' and len(a) > 2 else (g(a[1]) if len(a) > 1 else None)
        c, s = 1.0, 0.0
        if rd and rd[0] == 'IFCDIRECTION':
            d = [_num(x) for x in rd[1][0]] + [0, 0]
            L = (d[0] ** 2 + d[1] ** 2) ** 0.5 or 1.0; c, s = d[0] / L, d[1] / L
        return (o[0], o[1], c, s)
    def comp(T, pts):
        x0, y0, c, s = T
        return [(x0 + c * x - s * y, y0 + s * x + c * y) for x, y in pts]
    def placement(v, depth=0):
        e = g(v)
        if not e or e[0] != 'IFCLOCALPLACEMENT' or depth > 30: return []
        return [axis(e[1][1])] + placement(e[1][0], depth + 1)
    def profile(v):
        e = g(v)
        if not e: return None
        t, a = e
        if t == 'IFCRECTANGLEPROFILEDEF':
            X, Y = _num(a[3]) / 2, _num(a[4]) / 2
            pts = [(-X, -Y), (X, -Y), (X, Y), (-X, Y)]
            return comp(axis(a[2]), pts) if a[2] else pts
        if t in ('IFCARBITRARYCLOSEDPROFILEDEF', 'IFCARBITRARYPROFILEDEFWITHVOIDS'):
            cv = g(a[2])
            if not cv: return None
            if cv[0] == 'IFCPOLYLINE':
                return [tuple(coords(p)[:2]) for p in cv[1][0]]
            if cv[0] == 'IFCINDEXEDPOLYCURVE':
                pl = g(cv[1][0])
                if pl and pl[0].startswith('IFCCARTESIANPOINTLIST'):
                    return [(_num(p[0]), _num(p[1])) for p in pl[1][0]]
        return None
    out = []
    for eid, (t, a) in ents.items():
        if len(a) < 7 or not isinstance(a[6], tuple) or a[6][0] != 'R': continue
        pds = g(a[6])
        if not pds or pds[0] != 'IFCPRODUCTDEFINITIONSHAPE': continue
        name = a[2][1] if isinstance(a[2], tuple) and a[2][0] == 'S' else f'#{eid}'
        for rv in pds[1][2] or []:
            rep = g(rv)
            if not rep or rep[0] != 'IFCSHAPEREPRESENTATION': continue
            for iv in rep[1][3] or []:
                it = g(iv)
                if not it or it[0] != 'IFCEXTRUDEDAREASOLID': continue
                pts = profile(it[1][0])
                if not pts or len(pts) < 3: continue
                if pts[0] == pts[-1]: pts = pts[:-1]
                pts = comp(axis(it[1][1]), pts) if it[1][1] else pts
                for T in placement(a[5]):
                    pts = comp(T, pts)
                out.append((name, t, pts))
    return out

def _pip(x, y, poly):
    ins = False
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: ins = not ins
    return ins
def _dseg(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay; L = dx * dx + dy * dy
    t = 0 if L == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / L))
    return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5
def _dpoly(px, py, poly):
    return min(_dseg(px, py, *poly[i], *poly[(i + 1) % len(poly)]) for i in range(len(poly)))

ROADY = ('road', 'drive', 'street', 'access', 'lane', 'path', 'fire_lane', 'aisle')
PTKEYS = ('geom', 'geometry', 'coordinates', 'points', 'polyline', 'path', 'vertices', 'centerline', 'centreline', 'line')
def _poly_of(d):
    for k in PTKEYS:
        v = d.get(k)
        if isinstance(v, dict): v = v.get('coordinates') or v.get('points')
        if isinstance(v, list) and len(v) >= 2 and all(isinstance(p, (list, tuple)) and len(p) >= 2 and all(isinstance(c, (int, float)) for c in p[:2]) for p in v):
            return [(float(p[0]), float(p[1])) for p in v]
    return None
def walk_json(o, fn, depth=0):
    if depth > 12: return
    fn(o)
    if isinstance(o, dict):
        for v in o.values(): walk_json(v, fn, depth + 1)
    elif isinstance(o, list):
        for v in o[:5000]: walk_json(v, fn, depth + 1)

def graph_checks(obj, label):
    # Dangling node/edge references in any nested graph; network 'via' ids.
    found = []
    def fn(o):
        if not isinstance(o, dict): return
        nodes = o.get('nodes') if 'nodes' in o else o.get('vertices')
        edges = o.get('edges') if 'edges' in o else o.get('links')
        if isinstance(nodes, list) and isinstance(edges, list): found.append((nodes, edges))
    walk_json(obj, fn)
    lines = set()
    def fl(o):
        if isinstance(o, dict) and o.get('id') is not None and _poly_of(o): lines.add(str(o['id']))
    walk_json(obj, fl)
    for nodes, edges in found:
        ids = set()
        for n in nodes:
            if isinstance(n, dict):
                for k in ('id', 'name', 'key'):
                    if k in n: ids.add(str(n[k])); break
            else: ids.add(str(n))
        bad, via, deg = [], [], {i: 0 for i in ids}
        for e in edges:
            if isinstance(e, dict):
                for k in ('source', 'target', 'from', 'to', 'u', 'v', 'start', 'end'):
                    if k in e and not isinstance(e[k], (dict, list)):
                        s = str(e[k])
                        if s not in ids: bad.append(f'{k}={e[k]}')
                        else: deg[s] += 1
                for k in ('via', 'route', 'network', 'line', 'path_id'):
                    if k in e and isinstance(e[k], (str, int)) and lines and str(e[k]) not in lines: via.append(f'{k}={e[k]}')
            elif isinstance(e, (list, tuple)) and len(e) >= 2:
                for x in e[:2]:
                    if not isinstance(x, (dict, list)) and str(x) not in ids: bad.append(str(x))
                    elif str(x) in deg: deg[str(x)] += 1
        if bad: fails.append(f'{label}: {len(bad)} graph edge endpoint(s) reference missing nodes, e.g. {bad[:6]}')
        if via: fails.append(f'{label}: {len(via)} graph edge(s) name a route/network id that does not exist, e.g. {via[:6]}')
        iso = [i for i, d in deg.items() if d == 0]
        oks.append(f'{label}: graph has {len(ids)} nodes, {len(edges)} edges' + (f'; nodes with no edge: {iso[:10]} (check the task requires them to be connected)' if iso else ''))

def site_checks(obj, foot, label):
    # Roads/linear networks vs building footprints, and road network continuity.
    roads = []
    def fn(o):
        if not isinstance(o, dict): return
        pl = _poly_of(o)
        if not pl: return
        kind = ' '.join(str(o.get(k, '')) for k in ('type', 'kind', 'class', 'category', 'network', 'layer')).lower()
        rid = str(o.get('id') or o.get('name') or '?')
        if any(w in kind for w in ROADY) or (not kind.strip() and 'road' in rid.lower()):
            w = 0.0
            for k in ('width_m', 'width', 'w'):
                if isinstance(o.get(k), (int, float)): w = float(o[k]); break
            roads.append((rid, pl, w))
    walk_json(obj, fn)
    if not roads: return
    n_bad, warn = 0, []
    for rid, pl, w in roads:
        for name, cls, poly in foot:
            hit, corr = False, 0.0
            for (ax, ay), (bx, by) in zip(pl, pl[1:]):
                L = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
                k = max(2, min(4000, int(L / 0.25) + 2))
                for i in range(k):
                    x = ax + (bx - ax) * i / (k - 1); y = ay + (by - ay) * i / (k - 1)
                    d = _dpoly(x, y, poly)
                    if _pip(x, y, poly) or d <= 0.05: hit = True
                    if w > 0: corr = max(corr, w / 2 - d if not _pip(x, y, poly) else w / 2 + d)
                if hit: break
            if hit:
                n_bad += 1; fails.append(f'{label}: road "{rid}" centreline enters or touches the footprint of {cls} "{name}" (roads must stay clear of building/structure footprints; stop spurs short of the footprint edge, with any required clearance)')
            elif corr > 0.1:
                warn.append(f'{rid} vs {name} by {corr:.2f}')
    # continuity: union-find on shared vertices / vertex on another road
    par = list(range(len(roads)))
    def fd(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, (_, a, _) in enumerate(roads):
        for j, (_, b, _) in enumerate(roads):
            if j <= i: continue
            touch = any(_dseg(px, py, *b[k], *b[k + 1]) < 0.5 for px, py in a for k in range(len(b) - 1)) or \
                    any(_dseg(px, py, *a[k], *a[k + 1]) < 0.5 for px, py in b for k in range(len(a) - 1))
            if touch: par[fd(i)] = fd(j)
    comps = {}
    for i, r in enumerate(roads): comps.setdefault(fd(i), []).append(r[0])
    msg = f'{label}: {len(roads)} road polyline(s) checked against {len(foot)} footprint(s): {n_bad} conflict(s); road network has {len(comps)} connected component(s)'
    if warn: msg += f'; WARNING road width (centreline +/- width/2) overlaps footprints: {warn[:8]}, check the task\'s setback/clearance rules'
    if len(comps) > 1: msg += f' {list(comps.values())[:6]} (a continuous network usually must be one component)'
    oks.append(msg)

def step_check(text, label):
    ents, probs = step_parse(text)
    for p in probs: fails.append(f'{label}: STEP: {p}')
    if not ents: return
    scale, desc, up = step_units(ents)
    for p in up: fails.append(f'{label}: units: {p}')
    if desc: oks.append(f'{label}: length unit {desc}')
    try:
        step_semantics(ents, step_schema_name(text), label)
    except Exception as e:
        oks.append(f'{label}: schema-level checks could not run: {e!s:.160}')
    try:
        foot = step_footprints(ents)
    except Exception as e:
        foot = []; oks.append(f'{label}: footprint extraction skipped: {e!s:.120}')
    if scale and scale != 1.0:
        foot = [(n, c, [(x * scale, y * scale) for x, y in p]) for n, c, p in foot]
    # JSON payloads embedded in string attributes (property sets etc.)
    for eid, (t, a) in ents.items():
        stack = list(a)
        while stack:
            v = stack.pop()
            if isinstance(v, list): stack.extend(v)
            elif isinstance(v, tuple) and v[0] == 'T': stack.extend(v[2])
            elif isinstance(v, tuple) and v[0] == 'S' and v[1][:1] in '{[' and len(v[1]) > 20:
                s = v[1].replace('\\X2\\', '').replace('\\X0\\', '')
                try: obj = json.loads(s)
                except Exception:
                    fails.append(f'{label}: #{eid} {t} holds a JSON-looking string that does not parse'); continue
                graph_checks(obj, f'{label}#{eid} JSON')
                if foot: site_checks(obj, foot, f'{label}#{eid} JSON')

def ifc_geom_checks(f, label):
    # World-space clash / stacking / connectivity checks for routed elements.
    import time
    import numpy as np
    import ifcopenshell.geom
    t0 = time.time()
    SKIPC = ('IfcSpatialElement', 'IfcSpatialStructureElement', 'IfcOpeningElement', 'IfcVirtualElement', 'IfcAnnotation', 'IfcGrid', 'IfcSpace', 'IfcFeatureElement', 'IfcSpatialZone')
    s = ifcopenshell.geom.settings(); s.set('use-world-coords', True)
    it = ifcopenshell.geom.iterator(s, f, 1)
    boxes, tris, boxy, info = {}, {}, {}, {}
    if not it.initialize():
        oks.append(f'{label}: no geometry could be generated for clash checks'); return
    partial = False
    while True:
        sh = it.get()
        try:
            el = f.by_id(sh.id)
            v = np.asarray(sh.geometry.verts, dtype=float).reshape(-1, 3)
            fc = np.asarray(sh.geometry.faces, dtype=int).reshape(-1, 3)
            if len(v) and not any(el.is_a(c) for c in SKIPC):
                lo, hi = v.min(0), v.max(0)
                boxes[sh.id] = np.concatenate([lo, hi]); tris[sh.id] = v[fc]
                T = v[fc]; vol = abs(np.einsum('ij,ij->i', T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) / 6
                bv = float(np.prod(np.maximum(hi - lo, 1e-9)))
                boxy[sh.id] = vol >= 0.97 * bv
                info[sh.id] = (el.is_a(), el.Name or f'#{sh.id}', el.ObjectType or str(getattr(el, 'PredefinedType', '') or ''))
        except Exception:
            pass
        if time.time() > DEADLINE - 120: partial = True; break
        if not it.next(): break
    if not boxes: return
    ids = list(boxes); B = np.array([boxes[i] for i in ids])
    lo, hi = B[:, :3].min(0), B[:, 3:].max(0)
    oks.append(f'{label}: world extent {hi[0]-lo[0]:.2f} x {hi[1]-lo[1]:.2f} x {hi[2]-lo[2]:.2f} m over {len(ids)} elements (check this matches the real size; a 1000x error means placements and units disagree)')
    # stacking: many elements of one class at (almost) the same spot
    from collections import defaultdict
    byc = defaultdict(list)
    for k, i in enumerate(ids): byc[info[i][0]].append(k)
    for c, ks in byc.items():
        if len(ks) >= 10:
            C = (B[ks, :3] + B[ks, 3:]) / 2
            spread = C.max(0) - C.min(0)
            if spread.max() < 0.1:
                fails.append(f'{label}: all {len(ks)} {c} elements sit within {spread.max()*1000:.0f} mm of each other in 3D: placements are wrong (often placement coordinates written in metres while the project length unit is millimetres, or vice versa)')
    route = [i for i in ids if f.by_id(i).is_a('IfcFlowSegment') or f.by_id(i).is_a('IfcFlowFitting')]
    if not route: return
    rset = set(route)
    other = [i for i in ids if i not in rset]
    TOL = 0.002
    def tri_box(Tr, b):
        # SAT test: does any triangle intersect the open box b (lo,hi)?
        if len(Tr) == 0: return False
        c = (b[:3] + b[3:]) / 2; h = (b[3:] - b[:3]) / 2
        V = Tr - c
        tmin, tmax = V.min(1), V.max(1)
        m = np.all((tmin < h) & (tmax > -h), axis=1)
        if not m.any(): return False
        V = V[m]
        E = [V[:, 1] - V[:, 0], V[:, 2] - V[:, 1], V[:, 0] - V[:, 2]]
        n = np.cross(E[0], E[1])
        d = np.einsum('ij,ij->i', n, V[:, 0]); r = np.abs(n) @ h
        ok = np.abs(d) < r
        I = np.eye(3)
        for e in E:
            for a in I:
                ax = np.cross(a, e)
                p = np.einsum('ikj,j->ik', V, ax)
                rr = np.abs(ax) @ h
                ok &= ~((p.min(1) >= rr) | (p.max(1) <= -rr))
        return bool(ok.any())
    def clash(a, b):
        ba, bb = boxes[a], boxes[b]
        p = np.minimum(ba[3:], bb[3:]) - np.maximum(ba[:3], bb[:3])
        if p.min() <= TOL: return 0.0
        if boxy[a] and boxy[b]: return float(p.min())
        if boxy[a]:
            sh = ba.copy(); sh[:3] += TOL; sh[3:] -= TOL
            return float(p.min()) if tri_box(tris[b], sh) else 0.0
        if boxy[b]:
            sh = bb.copy(); sh[:3] += TOL; sh[3:] -= TOL
            return float(p.min()) if tri_box(tris[a], sh) else 0.0
        return float(p.min())  # both non-box: bounding-box approximation
    OB = np.array([boxes[i] for i in other]) if other else np.zeros((0, 6))
    hard = []
    for r in route:
        if time.time() > DEADLINE - 60: partial = True; break
        b = boxes[r]
        if len(OB):
            pen = np.minimum(OB[:, 3:], b[3:]) - np.maximum(OB[:, :3], b[:3])
            for k in np.nonzero(pen.min(1) > TOL)[0]:
                d = clash(r, other[k])
                if d > 0: hard.append((r, other[k], d))
    svc = lambda i: f'{info[i][0]}:{info[i][2]}'
    RB = np.array([boxes[i] for i in route])
    rr = []
    for k, a in enumerate(route):
        if time.time() > DEADLINE - 40: partial = True; break
        pen = np.minimum(RB[k + 1:, 3:], boxes[a][3:]) - np.maximum(RB[k + 1:, :3], boxes[a][:3])
        for j in np.nonzero(pen.min(1) > TOL)[0]:
            b = route[k + 1 + j]
            if svc(a) != svc(b):
                d = clash(a, b)
                if d > 0: rr.append((a, b, d))
    from collections import Counter
    if hard:
        cnt = Counter(info[o][0] for _, o, _ in hard)
        ex = '; '.join(f'{info[r][1]} x {info[o][0]} {info[o][1]} ({d*1000:.0f} mm)' for r, o, d in sorted(hard, key=lambda x: -x[2])[:8])
        fails.append(f'{label}: {len(hard)} hard clash(es) between routed segments/fittings and other solids (overlap > 2 mm), by obstacle class {dict(cnt.most_common(8))}; worst: {ex}. Move or re-tier the routes until this count is 0.')
    if rr:
        cnt = Counter(tuple(sorted((svc(a), svc(b)))) for a, b, _ in rr)
        ex = '; '.join(f'{info[a][1]} x {info[b][1]} ({d*1000:.0f} mm)' for a, b, d in rr[:6])
        fails.append(f'{label}: {len(rr)} clash(es) between routes of different services {dict(cnt.most_common(6))}; e.g. {ex}')
    # connectivity per service (segments touching within 25 mm)
    groups = defaultdict(list)
    for r in route: groups[svc(r)].append(r)
    comp = []
    for g, gi in groups.items():
        par = {i: i for i in gi}
        def fd(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        G = np.array([boxes[i] for i in gi])
        for k, a in enumerate(gi):
            pen = np.minimum(G[k + 1:, 3:], boxes[a][3:]) - np.maximum(G[k + 1:, :3], boxes[a][:3])
            for j in np.nonzero(pen.min(1) > -0.025)[0]: par[fd(a)] = fd(gi[k + 1 + j])
        n = len({fd(i) for i in gi})
        comp.append(f'{g} {len(gi)} elements in {n} connected group(s)')
    try:
        req_geom_checks(boxes, info, groups, label)
    except Exception as e:
        oks.append(f'{label}: requirement checks could not run: {e!s:.160}')
    oks.append(f'{label}: clash check {len(route)} routed vs {len(other)} other elements: {len(hard)} hard, {len(rr)} cross-service' + (' (PARTIAL: time budget hit)' if partial else '') + '; connectivity: ' + '; '.join(comp) + ' (a service that must be one network should be 1 group; then check every required target is reached and covered)')
def ifc_check(path, label):
    try:
        if os.path.getsize(path) <= 40_000_000:
            step_check(open(path, encoding='utf-8', errors='replace').read(), label)
    except Exception as e:
        oks.append(f'{label}: STEP text checks skipped: {e!s:.200}')
    try:
        import ifcopenshell
    except Exception as e:
        oks.append(label + ': ifcopenshell not importable, IFC schema and clash geometry not checked (text-level checks above still apply)'); return
    try:
        f = ifcopenshell.open(path)
    except Exception as e:
        fails.append(f'{label}: IFC cannot be opened by ifcopenshell: {e!s:.300}'); return
    try:
        import ifcopenshell.validate
        log = ifcopenshell.validate.json_logger()
        try:
            ifcopenshell.validate.validate(f, log, express_rules=True)
        except TypeError:
            ifcopenshell.validate.validate(f, log)
        st = log.statements
        hard = [x for x in st if not (isinstance(x, dict) and str(x.get('type', '')).endswith('rule'))]
        soft = [x for x in st if x not in hard]
        if hard:
            msgs = '; '.join(str(x.get('message', x) if isinstance(x, dict) else x)[:160] for x in hard[:8])
            fails.append(f'{label}: IFC schema validation reports {len(hard)} schema error(s): {msgs}')
        if soft:
            msgs = '; '.join(str(x.get('attribute') or x.get('message'))[:120] for x in soft[:6])
            oks.append(f'{label}: WARNING {len(soft)} express rule violation(s) (fix if the task requires express_rules=True to pass): {msgs}')
        if not st:
            oks.append(f'{label}: IFC valid, {len(list(f))} entities')
    except ImportError as e:
        oks.append(f'{label}: ifcopenshell.validate unavailable ({e!s:.80}), schema not checked; opens with {len(list(f))} entities')
    except Exception as e:
        fails.append(f'{label}: IFC schema validation failed to run: {e!s:.300}')
    if time.time() < DEADLINE - 150:
        try:
            ifc_geom_checks(f, label)
        except Exception as e:
            oks.append(f'{label}: clash/geometry checks could not run: {e!s:.200}')
    else:
        oks.append(f'{label}: clash/geometry checks skipped (verify time budget used)')
def json_check(data, label):
    try:
        obj = json.loads(data)
    except Exception as e:
        fails.append(f'{label}: invalid JSON: {e!s:.200}'); return
    oks.append(f'{label}: JSON parses')
    try:
        graph_checks(obj, label)
    except Exception as e:
        oks.append(f'{label}: graph checks could not run: {e!s:.200}')
def file_check(path, label, data=None):
    low = label.lower()
    try:
        if data is None and os.path.getsize(path) == 0:
            fails.append(f'{label}: file is empty'); return
        if low.endswith('.ifc'):
            if data is not None:
                t = tempfile.NamedTemporaryFile(suffix='.ifc', delete=False); t.write(data); t.close(); path = t.name
            ifc_check(path, label)
        elif low.endswith('.json'):
            json_check(data if data is not None else open(path, 'rb').read(), label)
        elif low.endswith(('.zip', '.docx', '.xlsx', '.pptx')):
            z = zipfile.ZipFile(io.BytesIO(data) if data is not None else path)
            bad = z.testzip()
            if bad: fails.append(f'{label}: corrupt member {bad}'); return
            names = z.namelist()
            if low.endswith('.zip'):
                if not names: fails.append(f'{label}: zip is empty'); return
                oks.append(f'{label}: zip ok, {len(names)} files: {names[:15]}')
                for n in names:
                    if not n.endswith('/'): file_check(None, f'{label}::{n}', z.read(n))
            else:
                oks.append(f'{label}: opens')
        elif low.endswith('.py') and data is None:
            py_compile.compile(path, doraise=True)
            oks.append(f'{label}: compiles')
            if os.path.basename(path).startswith('solution'):
                out = os.path.join(tempfile.mkdtemp(), 'model.ifc')
                r = subprocess.run([sys.executable, path, out], cwd=os.path.dirname(path), capture_output=True, text=True, timeout=180)
                if r.returncode != 0:
                    fails.append(f'{label}: `python {os.path.basename(path)} OUT` exits {r.returncode}: {(r.stderr or r.stdout)[-400:]}')
                elif os.path.exists(out):
                    ifc_check(out, f'{label} -> generated IFC')
    except subprocess.TimeoutExpired:
        fails.append(f'{label}: running it timed out after 180 s')
    except Exception as e:
        fails.append(f'{label}: check failed: {e!s:.300}')
for root, dirs, files in os.walk(wd):
    dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith('.')]
    for fn in files:
        p = os.path.join(root, fn)
        try:
            if os.path.getmtime(p) > since: changed.append(p)
        except OSError: pass
for p in sorted(changed)[:200]:
    file_check(p, os.path.relpath(p, wd))
print(json.dumps({'changed': [os.path.relpath(p, wd) for p in changed][:200], 'fails': fails, 'oks': oks[:60]}))
"""
VERIFY_PY = VERIFY_PY.replace("__SCHEMA_BLOB__", IFC_SCHEMA_BLOB)
REVIEW = (
    "The harness has independently checked your work. Do NOT stop yet.\n\n"
    "{findings}\n\n"
    "Now do a skeptical reviewer pass, as if a strict grader with hidden"
    " tests will re-check everything:\n"
    "1. Fix every FAILED item above first, gate failures before anything else"
    " (file/schema/IFC validity, units, storeys and containment, clashes,"
    " connectivity and required entry points/equipment, missing deliverables):"
    " a single gate failure scores zero, so do not polish or optimise until"
    " each one is cleared; re-run the same check until it passes.\n"
    "2. Re-read the instruction line by line. For every requirement, write down"
    " the evidence on disk that it is met. Anything without evidence is not met;"
    " fix it.\n"
    "3. For every pass/fail, 'no clashes', 'all connected', 'within limit' or"
    " similar claim you made, write a NEW independent check from the spec"
    " (do not reuse your earlier checker; use the strictest reading of the"
    " rule, e.g. any geometric overlap or touching counts as a clash, every"
    " required endpoint must be reached). If it disagrees with your claim, the"
    " claim is wrong: fix the deliverable.\n"
    "4. Re-derive each key input number (dimensions, grid/cell size, loads,"
    " ratings, limits) directly from the source files and confirm your"
    " deliverable uses it.\n"
    "5. Never say a check passes unless you ran it and saw it pass in this"
    " turn. State plainly anything you could not verify.\n"
    "Keep every deliverable complete on disk at all times. Finish with the full"
    " final summary again (deliverables and paths, key results, basis)."
)


class Run:
  """Tracks JSON stream events from a single Pi subprocess run."""

  def __init__(self, session: taskbridge.Session, model: str):
    self.session, self.model, self.replies = session, model, 0
    self.last_stop = None
    self.last_error = None
    self.ok_replies = 0

  async def on_event(self, event: dict[str, Any]) -> None:
    """Processes a parsed JSON event from Pi, updating final message and usage.

    Args:
      event: Decoded JSON event dictionary from Pi's stdout stream.
    """
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      )
      if text.strip():
        self.session.final_message = text.strip()
      self.last_stop = message.get("stopReason")
      self.last_error = message.get("errorMessage")
      if self.last_stop != "error":
        self.ok_replies += 1
      if message.get("stopReason") == "error":
        await self.session.log(
            f"pi: model error: {message.get('errorMessage')}"
        )
      # input_tokens counts cached prompt tokens too
      u = message.get("usage") or {}
      await self.session.usage(
          self.model,
          input_tokens=u.get("input", 0)
          + u.get("cacheRead", 0)
          + u.get("cacheWrite", 0),
          output_tokens=u.get("output", 0),
          cache_read_tokens=u.get("cacheRead", 0),
      )
    elif kind == "tool_execution_start":
      await self.session.log(
          f"pi: {event.get('toolName')} {json.dumps(event.get('args'))[:300]}"
      )
    elif kind in ("auto_retry_start", "compaction_start"):
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")

  async def on_line(self, line: bytes) -> None:
    """Parses a raw stdout line from Pi as JSON and forwards it to `on_event`.

    Args:
      line: Raw line bytes emitted by Pi.
    """
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)


async def verify(session: taskbridge.Session) -> tuple[str, bool] | None:
  """Checks files pi changed in the task container; returns (findings, failed)."""
  instr_b64 = base64.b64encode((session.instruction or "")[:16000].encode()).decode()
  cmd = (
      "PY=$(command -v python3 || command -v python) || exit 0\n"
      f"$PY - {json.dumps(session.workdir)} {MARK} {instr_b64} <<'HARNESS_VERIFY'\n"
      + VERIFY_PY + "\nHARNESS_VERIFY\n"
  )
  try:
    r = await session.exec(cmd, timeout_sec=VERIFY_TIMEOUT_SEC)
  except taskbridge.Cancelled:
    raise
  except Exception as e:  # pylint: disable=broad-except
    await session.log(f"verify: exec failed: {e}")
    return None
  data = None
  for line in reversed((r.get("output") or "").strip().splitlines()):
    try:
      data = json.loads(line)
      break
    except ValueError:
      continue
  if not isinstance(data, dict):
    await session.log(f"verify: no result: {(r.get('output') or '')[-300:]}")
    return None
  fails = data.get("fails", [])
  oks = data.get("oks", [])
  changed = data.get("changed", [])
  await session.log(f"verify: {len(changed)} changed, {len(fails)} failed")
  parts = []
  if not changed:
    parts.append(
        "FAILED: no file in the task directory was created or changed. Every"
        " deliverable the instruction asks for must be written to disk."
    )
  parts += [f"FAILED: {f}" for f in fails]
  parts += [f"ok: {o}" for o in oks]
  return "\n".join(parts), bool(fails or not changed)


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on a single task and returns the final response.

  Creates an isolated temporary agent home, configures tools and MCP servers to
  communicate through `taskbridge.Relay`, and feeds the task instruction on
  standard input.

  Args:
    session: Active task session.

  Returns:
    The final message produced by Pi.

  Raises:
    RuntimeError: If Pi exits before the model produces any assistant reply.
  """
  apply_ci_cap(session)
  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir, work, sessions = (
        pathlib.Path(scratch) / "agent",
        pathlib.Path(scratch) / "work",
        pathlib.Path(scratch) / "sessions",
    )
    agent_dir.mkdir()
    work.mkdir()
    sessions.mkdir()
    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )
      argv = [
          PI,
          "--print",
          "--mode",
          "json",
          # keep the conversation so a resume after a rate-limit stop can
          # continue it (`--continue`) instead of starting over
          "--session-dir",
          str(sessions),
          "-nc",
          "-ns",
          "-np",
          "-na",
          "-e",
          str(HERE / "task-tools.ts"),
          "--provider",
          name,
          "--model",
          model,
          "--thinking",
          THINKING,
          "--append-system-prompt",
          NOTE.format(workdir=session.workdir)
          + (
              MCP_NOTE.format(
                  names=", ".join(s["name"] for s in session.mcp_servers)
              )
              if session.mcp_servers
              else ""
          ),
      ]
      try:
        await session.exec(f"touch {MARK}", timeout_sec=30)
      except taskbridge.Cancelled:
        raise
      except Exception:  # pylint: disable=broad-except
        pass
      replies = 0
      run = None
      attempt = 0
      rate_limited = 0
      dry = 0
      cont = False
      while attempt < MAX_ATTEMPTS:
        if cont:
          prompt, args = CONTINUE, argv + ["--continue"]
        else:
          prompt, args = session.instruction, argv
          if attempt or rate_limited:
            prompt = RESUME.format(workdir=session.workdir) + prompt
        run = Run(session, model)
        done = await taskbridge.run_process(
            args,
            session,
            env=env,
            cwd=str(work),
            on_line=run.on_line,
            stdin=prompt.encode(),
            stop_before_sec=STOP_BEFORE_SEC,
            log_prefix="pi: ",
        )
        replies += run.replies
        left = session.time_left()
        finished = run.last_stop in ("stop", "end_turn", "endTurn")
        if done.stopped or finished or session.cancelled.is_set():
          break
        wait = (
            rate_limit_wait(run.last_error)
            if run.last_stop == "error"
            else None
        )
        dry = 0 if run.ok_replies else dry + 1
        if (
            wait is not None
            and rate_limited < MAX_RATE_LIMIT_RESUMES
            and dry <= MAX_DRY_RATE_LIMITS
        ):
          if left is not None and left < wait + MIN_RESUME_SEC:
            break
          rate_limited += 1
          # continue the saved conversation when Pi got far enough to save one
          cont = run.ok_replies > 0 or cont
          await session.log(
              f"pi: rate limited ({rate_limited}/{MAX_RATE_LIMIT_RESUMES});"
              f" waiting {wait:.0f}s, then {'continuing' if cont else 'restarting'}"
          )
          await asyncio.sleep(wait)
          continue
        if left is not None and left < MIN_RESUME_SEC:
          break
        attempt += 1
        cont = False
        await session.log(
            f"pi: attempt {attempt} ended (code {done.code}, last stop"
            f" {run.last_stop}); resuming"
        )
      # enforced verification + reviewer turns, continuing pi's conversation
      rounds = 0
      while (
          replies
          and rounds < MAX_REVIEW_ROUNDS
          and not session.cancelled.is_set()
          and (session.time_left() is None or session.time_left() > MIN_REVIEW_SEC)
      ):
        res = await verify(session)
        findings, failed = res if res else ("", False)
        # round 1 always runs (adversarial review); later rounds only on failures
        if rounds and not failed:
          break
        rounds += 1
        await session.log(
            f"review: round {rounds} ({'failures' if failed else 'clean'})"
        )
        run = Run(session, model)
        done = await taskbridge.run_process(
            argv + ["--continue"],
            session,
            env=env,
            cwd=str(work),
            on_line=run.on_line,
            stdin=REVIEW.format(
                findings=findings
                or "(automatic file checks found nothing to report)"
            ).encode(),
            stop_before_sec=STOP_BEFORE_SEC,
            log_prefix="pi: ",
        )
        replies += run.replies
        if done.stopped or run.last_stop == "error":
          break
  if not replies:
    raise RuntimeError(
        f"pi exited with {done.code} before the model answered:"
        f" {done.stderr[-2000:]}"
    )
  return session.final_message or "(pi stopped without a final message)"
