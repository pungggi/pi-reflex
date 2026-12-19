/**
 * pi 1.0 alignment (feat/pi-1.0-alignment):
 * - PI_REFLEX_EXPOSURE accepts `deferred` next to `codemode`; the default flipped
 *   to `codemode` in 0.5.0 (unknown values warn and fall back to codemode)
 * - startup banner is on by default; PI_REFLEX_QUIET=1 silences it
 * - `deferred` exposure enforces its own contract on session_start: without an
 *   active tool_search it warns — and when nothing could reach the tools at all
 *   (no codemode either), it activates tool_search if the host registered it
 * - tool failures return isError results with structured recovery payloads
 *   (codemode scripts read structuredContent) instead of throwing
 * - pi < 0.99 hosts (no registerVirtualModel / registerMcpServer): the extension
 *   still loads with the decision tools; the skipped surfaces are reported
 */
import { describe, expect, it, vi } from "vitest";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Engine } from "../src/engine/engine.js";
import type { SystemOneResult } from "../src/core/types.js";
import type { EngineName } from "../src/engine/download.js";
import activate, { type ExtensionDeps } from "../src/extension/index.js";

function fakeEngine(): Engine {
  return {
    name: "fake",
    async systemOne(_state: unknown, questions: Parameters<Engine["systemOne"]>[1]): Promise<SystemOneResult> {
      const answers: SystemOneResult["answers"] = {};
      for (const qid of Object.keys(questions)) {
        (answers as Record<string, unknown>)[qid] = { type: "noul", noul: 0.5, confidence: 0.8, action: { act_probability: 0.5 } };
      }
      return { model: "fake", answers, usage: { input_tokens: 1, output_tokens: 0 } };
    },
    async batchQuestion() {
      return [];
    },
  } as unknown as Engine;
}

interface CapturedTool {
  name: string;
  exposure?: string;
  execute: (id: string, params: Record<string, unknown>) => Promise<{
    content: { type: string; text: string }[];
    structuredContent?: Record<string, unknown>;
    isError?: boolean;
  }>;
}

interface Notification {
  message: string;
  level: string;
}

interface ActivateOpts {
  /** Tools declared to the model (pi.getActiveTools). */
  activeTools?: string[];
  /** All registered tools (pi.getAllTools); defaults to just tool_search. */
  allToolNames?: string[] | null;
  /** Simulate a pi ≥ 0.99 host without the tool introspection APIs. */
  noIntrospection?: boolean;
  /** Simulate a pi < 0.99 host: no virtual models, MCP registration or tool renderers. */
  legacyHost?: boolean;
  /** Test seam: home dir for the dedupe-nudge harness-in-use check. */
  homeDir?: string;
  /** Test seam: state file path for the dedupe nudge. */
  nudgeStatePath?: string;
}

function activateCapturing(env: Record<string, string | undefined>, loadEngine?: ExtensionDeps["loadEngine"], opts: ActivateOpts = {}) {
  const tools: CapturedTool[] = [];
  const handlers = new Map<string, (event: unknown, ctx: unknown) => Promise<unknown>>();
  const commands = new Map<string, { handler: (args: string, ctx: unknown) => Promise<void> }>();
  const activeTools = opts.activeTools ?? [];
  const allToolNames = opts.allToolNames === null ? [] : (opts.allToolNames ?? ["tool_search"]);
  const setActiveCalls: string[][] = [];
  const providers: string[] = [];
  const virtualModels: unknown[] = [];
  const mcpServers: string[] = [];
  const pi: Record<string, unknown> = {
    registerProvider: (name: string) => providers.push(name),
    registerVirtualModel: (model: unknown) => virtualModels.push(model),
    registerTool: (def: CapturedTool) => tools.push(def),
    registerCommand: (name: string, def: { handler: (args: string, ctx: unknown) => Promise<void> }) => commands.set(name, def),
    registerMcpServer: (name: string) => mcpServers.push(name),
    registerToolRenderer: () => {},
    on: (event: string, handler: (event: unknown, ctx: unknown) => Promise<unknown>) => handlers.set(event, handler),
  };
  if (opts.legacyHost) {
    for (const api of ["registerVirtualModel", "registerMcpServer", "registerToolRenderer"]) delete pi[api];
  }
  if (!opts.noIntrospection) {
    pi.getActiveTools = () => [...activeTools];
    pi.getAllTools = () => allToolNames.map((name) => ({ name }));
    pi.setActiveTools = (names: string[]) => setActiveCalls.push([...names]);
  }
  activate(pi as never, { env, loadEngine, homeDir: opts.homeDir, nudgeStatePath: opts.nudgeStatePath });
  return { tools, handlers, commands, setActiveCalls, providers, virtualModels, mcpServers };
}

describe("PI_REFLEX_EXPOSURE (codemode default since 0.5.0; direct/deferred opt-outs)", () => {
  it.each(["codemode", "deferred"] as const)("accepts %s for all four tools", (value) => {
    const { tools } = activateCapturing({ PI_REFLEX_EXPOSURE: value });
    expect(tools.map((t) => t.name)).toEqual(["reflex_decide", "reflex_judge", "reflex_rate", "reflex_route"]);
    expect(tools.map((t) => t.exposure)).toEqual([value, value, value, value]);
  });

  it("defaults to codemode on all four tools and falls back to it on unknown values", () => {
    expect(activateCapturing({}).tools.map((t) => t.exposure)).toEqual(["codemode", "codemode", "codemode", "codemode"]);
    expect(activateCapturing({ PI_REFLEX_EXPOSURE: "hidden" }).tools.every((t) => t.exposure === "codemode")).toBe(true);
  });

  it("warns on unrecognized values (stderr); direct is the silent explicit no-op", () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      activateCapturing({ PI_REFLEX_EXPOSURE: "hidden" });
      expect(err).toHaveBeenCalledTimes(1);
      expect(String(err.mock.calls[0]![0])).toMatch(/PI_REFLEX_EXPOSURE='hidden'.*codemode \| deferred \| direct/);
      expect(String(err.mock.calls[0]![0])).toMatch(/using codemode/);
      err.mockClear();
      activateCapturing({ PI_REFLEX_EXPOSURE: "model-only" });
      expect(err).toHaveBeenCalledTimes(1); // any unsupported value warns, not just 'hidden'
      err.mockClear();
      activateCapturing({ PI_REFLEX_EXPOSURE: "direct" });
      activateCapturing({ PI_REFLEX_EXPOSURE: "codemode" });
      activateCapturing({ PI_REFLEX_EXPOSURE: "deferred" });
      expect(err).not.toHaveBeenCalled(); // recognized values stay silent
    } finally {
      err.mockRestore();
    }
  });
});

describe("startup banner (on by default; PI_REFLEX_QUIET=1 silences)", () => {
  async function sessionNotifications(env: Record<string, string | undefined>, opts: ActivateOpts = {}): Promise<Notification[]> {
    const { handlers } = activateCapturing(env, undefined, opts);
    const calls: Notification[] = [];
    const handler = handlers.get("session_start");
    expect(handler).toBeDefined();
    await handler!(undefined, { ui: { notify: (message: string, level = "info") => calls.push({ message, level }) } });
    return calls;
  }

  it("is shown by default and with PI_REFLEX_QUIET=0", async () => {
    for (const env of [{ PI_REFLEX_DEDUPE_NUDGE_DAYS: "0" }, { PI_REFLEX_QUIET: "0", PI_REFLEX_DEDUPE_NUDGE_DAYS: "0" }]) {
      const calls = await sessionNotifications(env);
      expect(calls).toHaveLength(1);
      expect(calls[0]!.message).toMatch(/pi-reflex ready/);
      expect(calls[0]!.level).toBe("info");
    }
  });

  it("is silenced with PI_REFLEX_QUIET=1", async () => {
    expect(await sessionNotifications({ PI_REFLEX_QUIET: "1" })).toEqual([]);
  });
});

describe("dedupe-corpus nudge (session_start, throttled)", () => {
  async function nudgeCalls(
    env: Record<string, string | undefined>,
    home: string,
    statePath: string,
    opts: { hasUI?: boolean } = {},
  ): Promise<Notification[]> {
    const { handlers } = activateCapturing(env, undefined, { homeDir: home, nudgeStatePath: statePath });
    const calls: Notification[] = [];
    const handler = handlers.get("session_start");
    expect(handler).toBeDefined();
    const ctx: Record<string, unknown> = { ui: { notify: (message: string, level = "info") => calls.push({ message, level }) } };
    if (opts.hasUI !== undefined) ctx.hasUI = opts.hasUI;
    await handler!(undefined, ctx);
    return calls;
  }
  async function withHarnessHome(addState: boolean): Promise<{ home: string; statePath: string; cleanup: () => Promise<void> }> {
    const home = await mkdtemp(join(tmpdir(), "nudge-home-"));
    if (addState) {
      await mkdir(join(home, ".pi", "agent"), { recursive: true });
      await writeFile(join(home, ".pi", "agent", "harness-state.md"), "# harness\n", "utf8");
    }
    const stateDir = await mkdtemp(join(tmpdir(), "nudge-state-"));
    return {
      home,
      statePath: join(stateDir, "dedupe-nudge.json"),
      cleanup: async () => {
        await rm(home, { recursive: true, force: true });
        await rm(stateDir, { recursive: true, force: true });
      },
    };
  }

  it("fires once when due + harness in use, then throttles on a 10-day interval", async () => {
    const { home, statePath, cleanup } = await withHarnessHome(true);
    try {
      const first = await nudgeCalls({}, home, statePath);
      expect(first).toHaveLength(2); // banner + nudge
      expect(first[0]!.message).toMatch(/pi-reflex ready/);
      expect(first[1]!.message).toContain("/refine --proposer dedupe");
      expect(first[1]!.level).toBe("warning");

      const second = await nudgeCalls({}, home, statePath);
      expect(second).toHaveLength(1); // banner only — nudge throttled by the state stamp
      expect(second[0]!.message).toMatch(/pi-reflex ready/);
    } finally {
      await cleanup();
    }
  });

  it("stays silent when the harness is not in use (no durable state)", async () => {
    const { home, statePath, cleanup } = await withHarnessHome(false);
    try {
      const calls = await nudgeCalls({}, home, statePath);
      expect(calls).toHaveLength(1); // banner only
    } finally {
      await cleanup();
    }
  });

  it("headless sessions (hasUI false) never consume the reminder", async () => {
    const { home, statePath, cleanup } = await withHarnessHome(true);
    try {
      // pi print/JSON modes: notify is a no-op — the nudge must not stamp lastShown,
      // or it would suppress the next interactive reminder for the whole interval.
      const headless = await nudgeCalls({}, home, statePath, { hasUI: false });
      expect(headless).toHaveLength(1); // banner attempt only (no-op notify in real headless)
      const interactive = await nudgeCalls({}, home, statePath);
      expect(interactive).toHaveLength(2); // the reminder is still due for interactive sessions
      expect(interactive[1]!.message).toContain("/refine --proposer dedupe");
    } finally {
      await cleanup();
    }
  });

  it("respects PI_REFLEX_QUIET=1 and PI_REFLEX_DEDUPE_NUDGE_DAYS=0", async () => {
    const { home, statePath, cleanup } = await withHarnessHome(true);
    try {
      expect(await nudgeCalls({ PI_REFLEX_QUIET: "1" }, home, statePath)).toEqual([]);
      const calls = await nudgeCalls({ PI_REFLEX_DEDUPE_NUDGE_DAYS: "0" }, home, statePath);
      expect(calls).toHaveLength(1); // banner only
    } finally {
      await cleanup();
    }
  });
});

describe("deferred exposure without tool_search (session_start guard)", () => {
  const QUIET = { PI_REFLEX_EXPOSURE: "deferred", PI_REFLEX_QUIET: "1" };

  it("no warning when tool_search is active", async () => {
    const { handlers, setActiveCalls } = activateCapturing({ ...QUIET }, undefined, { activeTools: ["tool_search"] });
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } });
    expect(calls).toEqual([]);
    expect(setActiveCalls).toEqual([]);
  });

  it("warns (no self-heal) when codemode is active but tool_search is not", async () => {
    const { handlers, setActiveCalls } = activateCapturing({ ...QUIET }, undefined, { activeTools: ["codemode"] });
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } });
    expect(calls).toHaveLength(1);
    expect(calls[0]!.level).toBe("warning");
    expect(calls[0]!.message).toMatch(/already know their names/);
    expect(calls[0]!.message).toMatch(/\+tool_search/);
    expect(setActiveCalls).toEqual([]);
  });

  it("activates tool_search when nothing could reach the tools", async () => {
    const { handlers, setActiveCalls } = activateCapturing({ ...QUIET });
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } });
    expect(setActiveCalls).toEqual([["tool_search"]]);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.level).toBe("warning");
    expect(calls[0]!.message).toMatch(/unreachable this session/);
    expect(calls[0]!.message).toMatch(/Activated tool_search/);
  });

  it("warns without self-heal when the tool_search builtin is disabled", async () => {
    const { handlers, setActiveCalls } = activateCapturing({ ...QUIET }, undefined, { allToolNames: null });
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } });
    expect(setActiveCalls).toEqual([]);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.level).toBe("warning");
    expect(calls[0]!.message).toMatch(/unreachable this session/);
  });

  it("stays silent without deferred exposure (default codemode)", async () => {
    const { handlers, setActiveCalls } = activateCapturing({ PI_REFLEX_QUIET: "1" }, undefined, {});
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } });
    expect(calls).toEqual([]);
    expect(setActiveCalls).toEqual([]);
  });

  it("skips the check on hosts without tool introspection (pi ≥ 0.99)", async () => {
    const { handlers } = activateCapturing({ ...QUIET }, undefined, { noIntrospection: true });
    const calls: Notification[] = [];
    await expect(
      handlers.get("session_start")!(undefined, { ui: { notify: (m: string, l: string) => calls.push({ message: m, level: l }) } }),
    ).resolves.toBeUndefined();
    expect(calls).toEqual([]);
  });
});

describe("isError results with structured recovery (pi ≥ 1.0 codemode contract)", () => {
  it("engine failure returns isError + { type: 'error', recovery } instead of throwing", async () => {
    const { tools } = activateCapturing({}, (async (_name: EngineName) => {
      throw new Error("no artifacts");
    }) as ExtensionDeps["loadEngine"]);
    const judge = tools.find((t) => t.name === "reflex_judge")!;
    const res = await judge.execute("id", { state: "x", question: "y?" });
    expect(res.isError).toBe(true);
    expect(res.structuredContent).toMatchObject({ type: "error" });
    expect(String(res.structuredContent?.error)).toMatch(/no artifacts/);
    expect(String(res.structuredContent?.recovery)).toMatch(/PI_REFLEX_ARTIFACTS/);
    expect(res.content[0]?.text).toContain("no artifacts");
  });

  it("malformed params surface as isError results (rate < 2 levels)", async () => {
    const { tools } = activateCapturing({}, async () => fakeEngine());
    const rate = tools.find((t) => t.name === "reflex_rate")!;
    const res = await rate.execute("id", { state: "x", instructions: "y", levels: ["only"] });
    expect(res.isError).toBe(true);
    expect(res.structuredContent).toMatchObject({ type: "error", error: expect.stringMatching(/at least 2 levels/) });
  });

  it("success path still returns structuredContent without isError", async () => {
    const { tools } = activateCapturing({}, async () => fakeEngine());
    const judge = tools.find((t) => t.name === "reflex_judge")!;
    const res = await judge.execute("id", { state: "x", question: "y?" });
    expect(res.isError).toBeUndefined();
    expect(res.structuredContent).toMatchObject({ type: "bool", probability: 0.5 });
  });
});

describe("pi 1.1 latency telemetry (tool_execution_end.durationMs)", () => {
  async function refLexStatus(events: unknown[]): Promise<string> {
    const { handlers, commands } = activateCapturing({ PI_REFLEX_QUIET: "1" });
    const onEnd = handlers.get("tool_execution_end");
    expect(onEnd).toBeDefined();
    for (const e of events) await onEnd!(e, undefined);
    const messages: string[] = [];
    const cmd = commands.get("reflex");
    expect(cmd).toBeDefined();
    const ui = { notify: (m: string) => messages.push(m) };
    await cmd!.handler("", { ui });
    return messages.join("\n");
  }

  it("aggregates p50/p95/count per reflex tool and ignores other tools", async () => {
    const events = [
      { type: "tool_execution_end", toolName: "reflex_judge", durationMs: 40 },
      { type: "tool_execution_end", toolName: "reflex_judge", durationMs: 60 },
      { type: "tool_execution_end", toolName: "reflex_judge", durationMs: 200 },
      { type: "tool_execution_end", toolName: "reflex_decide", durationMs: 55 },
      { type: "tool_execution_end", toolName: "bash", durationMs: 999 },
      { type: "tool_execution_end", toolName: "mcp__reflex__reflex_judge", durationMs: 70 }, // MCP twin counts too
      { type: "tool_execution_end", toolName: "reflex_judge" }, // pre-1.1/no-run: skipped
    ];
    const status = await refLexStatus(events);
    expect(status).toMatch(/latency: reflex_judge: 4 calls · p50 70ms · p95 200ms \(last 70ms\)/);
    expect(status).toMatch(/reflex_decide: 1 call · p50 55ms · p95 55ms \(last 55ms\)/);
    expect(status).not.toContain("bash");
  });

  it("reports no calls yet before any reflex tool ran", async () => {
    const status = await refLexStatus([]);
    expect(status).toMatch(/latency: no calls yet/);
  });
});

describe("pi < 0.99 host: a missing newer API must not fail the whole extension", () => {
  // pi before 0.99 aborts startup when a factory throws ("Failed to load extension:
  // ... is not a function"), so one unguarded call made pi itself unstartable
  // while pi-reflex was installed.
  const TOOL_NAMES = ["reflex_decide", "reflex_judge", "reflex_rate", "reflex_route"];

  async function reflexStatus(env: Record<string, string | undefined>, opts: ActivateOpts = {}): Promise<string> {
    const { commands } = activateCapturing(env, undefined, opts);
    const messages: string[] = [];
    await commands.get("reflex")!.handler("", { ui: { notify: (m: string) => messages.push(m) } });
    return messages.join("\n");
  }

  it("registers the decision tools and /reflex, skips the model-registry surfaces, warns once", () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { tools, commands, providers, virtualModels, mcpServers } = activateCapturing({}, undefined, { legacyHost: true });
      expect(tools.map((t) => t.name)).toEqual(TOOL_NAMES);
      expect(commands.has("reflex")).toBe(true);
      // Classifier models ride on the same pi ≥ 0.99 registry as virtual models: on an
      // older host the provider would list three models it cannot run.
      expect(providers).toEqual([]);
      expect(virtualModels).toEqual([]);
      expect(mcpServers).toEqual([]);
      expect(err).toHaveBeenCalledTimes(1);
      const warning = String(err.mock.calls[0]![0]);
      expect(warning).toMatch(/pi ≥ 0\.99/);
      expect(warning).toMatch(/no registerVirtualModel on this host/);
      expect(warning).toMatch(/classifier models \(reflex\/\*\)/);
      expect(warning).toMatch(/reflex\/auto router/);
      expect(warning).not.toMatch(/MCP/); // PI_REFLEX_MCP is off: not a gap
    } finally {
      err.mockRestore();
    }
  });

  it("banner and /reflex report what was skipped instead of claiming it", async () => {
    const { handlers } = activateCapturing({ PI_REFLEX_DEDUPE_NUDGE_DAYS: "0" }, undefined, { legacyHost: true });
    const calls: Notification[] = [];
    await handlers.get("session_start")!(undefined, {
      ui: { notify: (message: string, level = "info") => calls.push({ message, level }) },
    });
    expect(calls).toHaveLength(1);
    expect(calls[0]!.message).toBe(
      "pi-reflex ready: decision tools (engine loads on first use); not registered on this pi host: classifier models (reflex/*) and reflex/auto router: no registerVirtualModel on this host (pi ≥ 0.99)",
    );

    const status = await reflexStatus({}, { legacyHost: true });
    expect(status).toMatch(/classifier: unavailable .*registerVirtualModel/);
    expect(status).toMatch(/router: unavailable .*registerVirtualModel/);
    expect(status).not.toContain("reflex/auto tiers");
    expect(status).not.toMatch(/router backend/);
  });

  it("PI_REFLEX_MCP=1 without registerMcpServer warns instead of throwing", async () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      expect(activateCapturing({ PI_REFLEX_MCP: "1" }, undefined, { legacyHost: true }).mcpServers).toEqual([]);
      expect(String(err.mock.calls[0]![0])).toMatch(/MCP server \(PI_REFLEX_MCP=1\): no registerMcpServer on this host/);
      const status = await reflexStatus({ PI_REFLEX_MCP: "1" }, { legacyHost: true });
      expect(status).toMatch(/mcp: unavailable .*registerMcpServer/);
    } finally {
      err.mockRestore();
    }
  });

  it("a host with the full API registers everything and stays silent", async () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { providers, virtualModels, mcpServers } = activateCapturing({ PI_REFLEX_MCP: "1" });
      expect(providers).toEqual(["reflex"]);
      expect(virtualModels).toHaveLength(1);
      expect(mcpServers).toEqual(["reflex"]);
      expect(err).not.toHaveBeenCalled();
      const status = await reflexStatus({ PI_REFLEX_MCP: "1" });
      expect(status).toMatch(/mcp: registered/);
      expect(status).toMatch(/router backend/);
    } finally {
      err.mockRestore();
    }
  });
});
