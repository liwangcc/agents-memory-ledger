// The OpenCode plugin as installed, loaded beside a stand-in for OpenCode 2's plugin context: hooks are kept and run
// as OpenCode runs them, and permission.assert works like OpenCode's (rules allow what none names, evaluate hooks may
// ask instead, then the person or auto mode answers). Prints what the plugin did as JSON.
//   node opencode_plugin_check.mjs <server.js> <phase>   (env: ASK, CHANGE, OTHER: synthetic input)
import { pathToFileURL } from "node:url"

const [pluginFile, phase] = process.argv.slice(2)
const hooks = {}, servers = {}, puts = [], prompts = []
let answer = "once"
const register = (domain) => async (name, fn) => {
  ;(hooks[`${domain}.${name}`] ??= []).push(fn)
  return { dispose() {} }
}
const ctx = {
  mcp: { transform: async (fn) => (fn({ set: (name, config) => (servers[name] = config) }), { dispose() {} }) },
  session: {
    hook: register("session"),
    get: async ({ sessionID }) => ({ id: sessionID, ...(sessionID === "ses-child" ? { parentID: "ses-1" } : {}) }),
    instructions: { entry: { put: async (entry) => puts.push(entry) } },
  },
  tool: { hook: register("tool") },
  permission: {
    hook: register("permission"),
    assert: async (input) => {
      const event = { ...input, effect: "allow" }
      for (const fn of hooks["permission.evaluate"] ?? []) await fn(event)
      if (event.effect !== "ask") return
      prompts.push({ action: input.action, message: event.message, save: input.save ?? null })
      if (answer !== "once") throw new Error("The user rejected permission")
    },
  },
}
const run = async (name, event) => {
  for (const fn of hooks[name] ?? []) await fn(event)
  return event
}
const plugin = (await import(pathToFileURL(pluginFile).href)).default
await plugin.setup(ctx)
const report = { id: plugin.id, servers }
const change = JSON.parse(process.env.CHANGE ?? "{}")
const call = { tool: "agents_memory_ledger_fact_store", codemode: false, sessionID: "ses-1", agent: "build",
  messageID: "msg-3", id: "call-1", input: change }

if (phase === "turn") {
  await run("session.prompt", { sessionID: "ses-1", messageID: "msg-1", prompt: { text: process.env.ASK }, delivery: "steer" })
  await run("session.prompt", { sessionID: "ses-child", messageID: "msg-2", prompt: { text: process.env.ASK }, delivery: "steer" })
  await run("tool.execute.before", call)
  answer = "reject"
  try {
    await run("tool.execute.before", { ...call, id: "call-2", input: { ...change, content: process.env.OTHER } })
    report.rejected = false
  } catch {
    report.rejected = true
  }
  answer = "once"
  await run("tool.execute.before", { ...call, id: "call-3", input: { action: "search", query: "umbrella" } })
  Object.assign(report, { puts, prompts })
} else {
  const done = { ...call, id: "call-4", tool: "shell" }
  report.failed = "result" in (await run("tool.execute.after", { ...done, status: "error", error: "no" }))
  report.after = (await run("tool.execute.after", {
    ...done, status: "completed", result: { output: "ok", content: [{ type: "text", text: "ok" }] } })).result
}
console.log(JSON.stringify(report))
