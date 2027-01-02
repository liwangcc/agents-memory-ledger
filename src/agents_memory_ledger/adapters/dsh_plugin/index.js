// Agents' Memory Ledger in DeepSeek Harness (dsh 0.2.2): recalls for each message before the agent's step, tells of
// changed facts after each tool, and runs the memory tools that keep a session's state (the engine's three and recall)
// itself, under the id of the session that called: dsh's MCP calls carry none, so through the MCP server they would
// count for the agent's latest session. A rewrite or deletion goes to dsh's own approval first; a session whose
// approval policy is `never` asks no one, so the write runs unasked instead of being refused. A Cordis plugin, mounted
// by the cordis.patch.yml lines `agents-memory-ledger agents install dsh` writes out (config.dataDir); the MCP server
// those lines register lists the tools, starts the service and runs the other tools.
import { randomUUID } from "node:crypto"
import { readFileSync } from "node:fs"
import http from "node:http"
import path from "node:path"

export const name = "agents-memory-ledger"
const AGENT = "dsh"
const PREFIX = "mcp__agents_memory_ledger__" // dsh names an MCP tool mcp__<server>__<tool>
const ENGINE_TOOLS = new Set(["fact_store", "fact_feedback", "fact_experience"])
const RECALL = "recall"
const SESSION = "_memory_session" // the MCP server's session argument: a model's word, never the calling session's
const SOURCE = Object.freeze({ kind: "agents-memory-ledger" })
const NOT_APPROVED = "The shared memory operation was not approved. Do not retry."
const UNASKED = "Nothing was written: the change needs approval and none was asked for. Ask for the change again."
const FAILED = "Shared memory could not complete the operation."
const REFUSED = "Shared memory refused the operation."
const RUN_TIMEOUT = 30000 // a tool's own request, as long as the MCP server gives it, inside dsh's 60 s for a call
const instance = `${AGENT}-plugin-${randomUUID()}`

// One request to the service of the data directory as it published itself. null: nothing reached it (none published
// or none listening; the MCP server starts it); status 0: no usable answer came back. node:http, not fetch: a proxy
// set in the environment must not take loopback traffic.
function call(dataDir, method, route, body, timeout = 7000) {
  return new Promise((resolve) => {
    let service
    try {
      service = JSON.parse(readFileSync(path.join(dataDir, "service.json"), "utf8"))
      service.token = readFileSync(service.token_file, "ascii")
    } catch {
      return resolve(null)
    }
    const failed = { status: 0, body: {} }
    const data = body === undefined ? undefined : Buffer.from(JSON.stringify(body), "utf8")
    const headers = { Authorization: `Bearer ${service.token}`, "X-Agent-Id": AGENT, "X-Agent-Instance": instance }
    if (data) Object.assign(headers, { "Content-Type": "application/json", "Content-Length": data.length })
    const request = http.request(service.url + route, { method, headers, timeout }, (response) => {
      const chunks = []
      response.on("data", (chunk) => chunks.push(chunk))
      response.on("error", () => resolve(failed))
      response.on("end", () => {
        try {
          resolve({ status: response.statusCode, body: JSON.parse(Buffer.concat(chunks).toString("utf8")) })
        } catch {
          resolve(failed)
        }
      })
    })
    request.on("timeout", () => request.destroy(new Error("timed out")))
    request.on("error", (error) => resolve(error.code === "ECONNREFUSED" ? null : failed))
    request.end(data)
  })
}

// A user-role context message, frozen as @deepseek-ai/dsh-llm's createUserMessage makes one.
const message = (text) =>
  Object.freeze({ role: "user", content: Object.freeze([Object.freeze({ type: "text", text })]), source: SOURCE,
    id: randomUUID() })

// A tool's result as dsh makes one of the MCP server's: the answer as JSON text; a failure as of a body that throws.
function result(value, failure = false) {
  const text = JSON.stringify(value)
  return failure ? { isError: true, error: { message: text }, content: [{ type: "text", text: `Error: ${text}` }] }
    : { isError: false, value: { content: [{ type: "text", text }] }, content: [{ type: "text", text }] }
}

// The service's answer to a memory tool, worded for the model as the MCP server words it.
function answered(answer) {
  const out = answer.body.result
  if (answer.status === 200) return result(out, typeof out === "object" && out !== null && "error" in out)
  return result({ error: answer.status === 0 ? FAILED : answer.body.message ?? REFUSED }, true)
}

// The arguments the MCP server would be handed (dsh gives it {} for a value that is not an object), less SESSION.
function argsOf(exec) {
  const given = exec.arguments
  const { [SESSION]: _ignored, ...args } = typeof given === "object" && given !== null ? given : {}
  return args
}

// The calling session's id; without one (a call outside an agent) the call is left to the MCP server.
function sessionOf(exec) {
  const id = exec.agent?.session?.header?.id
  return typeof id === "string" && id.length > 0 && id.length <= 128 ? id : undefined
}

export function apply(ctx, config) {
  const service = (method, route, body, timeout) => call(config.dataDir, method, route, body, timeout)
  const subagents = new WeakSet() // their tasks are written by the parent's model: recalled for by nobody
  const approved = new WeakMap() // a call's execution (one object through all its stages) -> its approval to run
  const own = (exec) => (exec.name.startsWith(PREFIX) ? exec.name.slice(PREFIX.length) : "")

  ctx.on("subagent/start", (info) => {
    const child = ctx.get("agents")?.get(info.id)
    if (child) subagents.add(child)
  })

  ctx.on("agent/pre-step", async ({ agent, messages, turn }, next) => {
    if (messages.length === 0) return next()
    let found = null
    try { // whatever fails here, the step goes on without recalled memory
      const prompt = messages.filter((one) => one.role === "user" && (!one.source || one.source.kind === "user"))
        .flatMap((one) => one.content).filter((block) => block.type === "text")
        .map((block) => block.text).join("")
      if (!prompt.trim()) return next()
      // dsh does not say who wrote a message; input steered into a running step keeps its turn and recalls nothing.
      // unheard: this plugin never hands in what the agent said last, which the message may answer
      found = await service("POST", "/v1/recall", { prompt, session_id: agent.session.header.id, turn_id: String(turn),
        source: subagents.has(agent) ? "background" : "unverified", within: 7, unheard: true })
    } catch {}
    const downstream = await next()
    const recalled = found?.status === 200 ? found.body.context : ""
    if (!recalled || downstream.kind !== "enter") return downstream
    return { ...downstream, messages: [...downstream.messages, message(recalled)] }
  })

  ctx.on("tools/post-execute", async (exec, result, next) => {
    let notice = ""
    try { // a failure leaves the tool's result as it is
      const told = await service("POST", "/v1/updates", { session_id: exec.agent?.session.header.id ?? "", within: 5 }, 5000)
      notice = told?.status === 200 ? told.body.notice : ""
    } catch {}
    const downstream = await next()
    if (!notice) return downstream
    return { ...downstream, additionalContexts: [message(notice), ...(downstream.additionalContexts ?? [])] }
  })

  // Before it runs, a rewrite or deletion is put to dsh's approval, the gate dsh shows, times and cancels.
  ctx.on("tools/pre-execute", async (exec, next) => {
    const tool = own(exec), session = sessionOf(exec)
    if (!ENGINE_TOOLS.has(tool) || !session) return next()
    const preview = await service("POST", "/v1/approvals/preview", { tool, args: argsOf(exec), session_id: session })
    // nothing to approve; refused, or no answer: running it says why
    if (preview?.status !== 200 || !preview.body.required) return next()
    const approval = ctx.get("approval")
    if (preview.body.ask !== false && approval?.effectivePolicy?.(exec.agent.session) !== "never") {
      let outcome = "unavailable" // and with no approval service, refused, as dsh refuses whatever it would ask about
      try {
        outcome = await approval.request({ agent: exec.agent, toolName: exec.name, callId: exec.callId,
          reason: preview.body.message, displayReason: { en: preview.body.message }, signal: exec.signal })
      } catch {}
      if (outcome !== "allowed-once") return { kind: "deny", reason: NOT_APPROVED }
    }
    approved.set(exec, preview.body.approval_token)
    return next()
  })

  // The tools that keep a session's state run here, under the calling session, instead of in the MCP server.
  ctx.on("tools/execute", async (exec, next) => {
    const tool = own(exec), session = sessionOf(exec)
    if (!session || (tool !== RECALL && !ENGINE_TOOLS.has(tool))) return next()
    const args = argsOf(exec)
    if (tool === RECALL) { // a read the model asks for, answered as the MCP server's recall tool answers it
      const found = typeof args.prompt !== "string" ? { status: 0, body: {} } : await service("POST", "/v1/recall",
        { prompt: args.prompt, session_id: session, source: "explicit" }, RUN_TIMEOUT)
      if (found === null) return next()
      const recalled = found.status === 200 ? found.body : {}
      return result({ context: recalled.context ?? "", count: recalled.count ?? 0 })
    }
    const token = approved.get(exec)
    const [route, body] = token ? ["/v1/approvals/execute", { approval_token: token, decided_by: "host_policy" }]
      : ["/v1/tools/call", { tool, args, session_id: session }]
    const answer = await service("POST", route, body, RUN_TIMEOUT)
    if (answer === null) return next() // nothing reached the service: the MCP server, which starts it, runs the call
    // it came to need an approval after its preview (or the preview got no answer): never run unasked
    if (answer.status === 409 && answer.body.code === "approval_required") return result({ error: UNASKED }, true)
    return answered(answer)
  })
}
