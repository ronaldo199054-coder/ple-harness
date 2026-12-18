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
    " fix every error; for graphs, JSON or other schema'd data check that"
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
import os, sys, json, zipfile, subprocess, tempfile, py_compile, io
wd = sys.argv[1]; mark = sys.argv[2]
since = os.path.getmtime(mark) if os.path.exists(mark) else 0
SKIP = ('node_modules', '.git', '__pycache__', '.cache', 'site-packages')
fails, oks, changed = [], [], []
def ifc_check(path, label):
    try:
        import ifcopenshell, ifcopenshell.validate
    except Exception as e:
        oks.append(label + ': ifcopenshell not importable, IFC schema not checked'); return
    try:
        f = ifcopenshell.open(path)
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
    except Exception as e:
        fails.append(f'{label}: IFC cannot be opened/validated: {e!s:.300}')
def json_check(data, label):
    try:
        obj = json.loads(data)
    except Exception as e:
        fails.append(f'{label}: invalid JSON: {e!s:.200}'); return
    if isinstance(obj, dict):
        nodes = obj.get('nodes') or obj.get('vertices')
        edges = obj.get('edges') or obj.get('links')
        if isinstance(nodes, list) and isinstance(edges, list):
            ids = set()
            for n in nodes:
                if isinstance(n, dict):
                    for k in ('id', 'name', 'key'):
                        if k in n: ids.add(str(n[k])); break
                else: ids.add(str(n))
            bad = []
            for e in edges:
                if isinstance(e, dict):
                    for k in ('source', 'target', 'from', 'to', 'u', 'v', 'start', 'end'):
                        if k in e and not isinstance(e[k], (dict, list)) and str(e[k]) not in ids: bad.append(f'{k}={e[k]}')
            if bad:
                fails.append(f'{label}: {len(bad)} edge endpoint(s) reference missing nodes, e.g. {bad[:6]}')
    oks.append(f'{label}: JSON parses')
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
