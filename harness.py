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
    " the task provides. Re-derive every key number from the source files"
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
VERIFY_PY = r"""
import os, sys, json, zipfile, subprocess, tempfile, py_compile, io, time
wd = sys.argv[1]; mark = sys.argv[2]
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
            if max(spread[0], spread[1]) < 0.1:
                fails.append(f'{label}: all {len(ks)} {c} elements sit within {max(spread[0], spread[1])*1000:.0f} mm of each other in plan: placements are wrong (often placement coordinates written in metres while the project length unit is millimetres, or vice versa)')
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
        if st:
            msgs = '; '.join(str(x.get('message', x) if isinstance(x, dict) else x)[:160] for x in st[:8])
            fails.append(f'{label}: IFC schema validation reports {len(st)} issue(s): {msgs}')
        else:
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
REVIEW = (
    "The harness has independently checked your work. Do NOT stop yet.\n\n"
    "{findings}\n\n"
    "Now do a skeptical reviewer pass, as if a strict grader with hidden"
    " tests will re-check everything:\n"
    "1. Fix every FAILED item above first; re-run the same check until it passes.\n"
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
  cmd = (
      "PY=$(command -v python3 || command -v python) || exit 0\n"
      f"$PY - {json.dumps(session.workdir)} {MARK} <<'HARNESS_VERIFY'\n"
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
