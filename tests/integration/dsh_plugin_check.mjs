// The DeepSeek Harness plugin as installed, applied to a stand-in for dsh 0.2.2's Cordis context: listeners run as dsh
// runs its waterfalls (each gets `next`; the last `next` is dsh's own: allow, the tool body, accept), one execution
// object goes through a call's pre-execute, execute and post-execute, and the approval service answers as scripted
// after its session policy (`never` asks no one and refuses). Prints what the plugin did as JSON.
//   node dsh_plugin_check.mjs <index.js> <phase>   (env: DATA_DIR, ASK, CHANGE, HALLWAY, GARAGE, ATTIC: synthetic)
import { pathToFileURL } from "node:url"

const [pluginFile, phase] = process.argv.slice(2)
const listeners = {}, asked = [], agents = new Map()
let policy = "ask", answer = "allowed-once", calls = 0
const approval = {
  effectivePolicy: () => policy,
  request: async (request) => {
    if (policy === "never") return "rejected"
    asked.push({ toolName: request.toolName, callId: request.callId, shown: request.displayReason?.en ?? null })
    return answer
  },
}
const ctx = {
  on: (event, listener) => ((listeners[event] ??= []).push(listener), () => {}),
  get: (service) => ({ approval, agents: { get: (id) => agents.get(id) } })[service],
}
const waterfall = (event, args, last) => {
  const all = listeners[event] ?? []
  const run = (index) => (index < all.length ? all[index](...args, () => run(index + 1)) : last())
  return run(0)
}
const plugin = await import(pathToFileURL(pluginFile).href)
plugin.apply(ctx, { dataDir: process.env.DATA_DIR })
const agent = { session: { header: { id: "ses-1" } } }
const other = { session: { header: { id: "ses-2" } } }
const child = { session: { header: { id: "ses-child" } } }
const said = (text) => ({ role: "user", content: [{ type: "text", text }], source: { kind: "user" } })
const enter = (step) => waterfall("agent/pre-step", [step], () => ({ kind: "enter", messages: step.messages }))
const change = JSON.parse(process.env.CHANGE ?? "{}")
const body = { content: [{ type: "text", text: "ran by dsh" }] } // dsh's own tool body: for ours, the MCP server
const tool = (args, name = "fact_store") =>
  ({ name: `mcp__agents_memory_ledger__${name}`, arguments: args, callId: `call-${++calls}`, agent })
const report = { name: plugin.name }

// One call as dsh runs it: the decision; allowed, who ran it, what the model gets, and what joined the result after.
async function run(exec) {
  const decision = await waterfall("tools/pre-execute", [exec], () => ({ kind: "allow" }))
  if (decision.kind !== "allow") return { decision }
  let by = "plugin"
  const result = await waterfall("tools/execute", [exec], () => {
    by = "dsh"
    return { isError: false, value: body, content: body.content }
  })
  const after = await waterfall("tools/post-execute", [exec, result], () => ({ kind: "accept" }))
  return { decision, by, text: result.content[0].text, error: result.isError,
    told: (after.additionalContexts ?? []).map((one) => one.content[0].text) }
}

if (phase === "turn") {
  agents.set("child-1", child)
  for (const listener of listeners["subagent/start"] ?? []) listener({ id: "child-1" })
  const hostMessages = [{ ...said(process.env.ASK), role: "system" }, { ...said(process.env.ASK), role: "assistant" },
    { ...said(process.env.ASK), source: { kind: "agents-memory-ledger" } }]
  report.host = (await enter({ agent, messages: hostMessages, turn: 1 })).messages.length
  const mine = await enter({ agent, messages: [said(process.env.ASK)], turn: 1 })
  report.recalled = mine.messages.slice(1).map((one) => ({ text: one.content[0].text, source: one.source.kind,
    role: one.role }))
  report.subagent = (await enter({ agent: child, messages: [said(process.env.ASK)], turn: 1 })).messages.length
  report.empty = (await enter({ agent, messages: [], turn: 1 })).messages.length
  await enter({ agent: other, messages: [said(process.env.ASK)], turn: 1 }) // the agent's latest message: another's
  report.allowed = await run(tool({ ...change, content: process.env.HALLWAY }))
  report.otherTold = (await run({ name: "bash", arguments: {}, callId: "bash-1", agent: other })).told
  const expect = JSON.parse(report.allowed.text).revs // the revision the rewrite made
  answer = "rejected"
  report.rejected = await run(tool({ ...change, expect, content: process.env.GARAGE }))
  report.read = await run(tool({ action: "search", query: "umbrella" }))
  report.other = await run({ name: "bash", arguments: { command: "dir" }, callId: "bash-2", agent })
  policy = "never"
  report.never = await run(tool({ ...change, expect, content: process.env.ATTIC }))
  report.recall = await run(tool({ prompt: process.env.ASK }, "recall"))
  report.asked = asked
} else {
  report.after = await run({ name: "bash", arguments: {}, callId: "bash-3", agent })
}
console.log(JSON.stringify(report))
