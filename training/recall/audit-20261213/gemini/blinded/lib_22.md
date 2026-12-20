# lib_22 (Blinded Audit Material)

## Facts (24)

- **a1**: The backend services are written in Go and built as single static binaries. | *KW*: backend language, service stack, server code, microservice language, build output, binaries
- **a2**: The web frontend is written in TypeScript with React and Vite. | *KW*: frontend, web app, client code, UI framework, bundler, browser app
- **a3**: Schema changes go through goose migration files reviewed by Priya, and nothing is run by hand on production. Each migration must include a down script and be tested on staging first. Large table changes run only in the low-traffic window from 2 to 4 a.m. UTC. | *KW*: database changes, migrations, schema, DDL, production database, table changes
- **a4**: Hot read queries are cached in Redis for ten minutes by default. | *KW*: caching, slow queries, hot reads, cache TTL, read speed, memory cache
- **a5**: Full-text search is handled by OpenSearch, and we never use LIKE queries for search. | *KW*: search, full text, search feature, find by name, lookup, query search
- **a6**: Deployments run on Kubernetes, and every release goes to a canary first. | *KW*: deploys, containers, cluster, rollout, release path, infrastructure
- **a7**: Production releases ship on Tuesdays and Thursdays between 10 and 12 UTC, and never on Fridays. A canary receives five percent of traffic for thirty minutes before the full rollout. Hotfixes can skip the window with Priya's approval and a written incident note. If the error rate rises above 0.1 percent during rollout, the release rolls back automatically. | *KW*: release window, deploy schedule, hotfix, rollback, canary, shipping days
- **a8**: Branches are short-lived, named after the ticket ID with a feat/ prefix. | *KW*: branch naming, git branches, ticket id, feature branch, naming rules, branch convention
- **a9**: Every pull request needs two approvals, and the author cannot merge their own change. Changes to billing or auth need an approval from Priya in addition to the usual reviewers. Reviewers should respond within one business day, and stale pull requests get a reminder bot message. Small docs-only changes can merge with one approval. | *KW*: code review, approvals, merge rules, PR review, reviewers, review policy
- **a10**: Unit test coverage must stay at or above 80 percent for every service. | *KW*: test coverage, coverage gate, unit tests, quality bar, coverage threshold, testing standard
- **a11**: The QA lead is Sam Ortiz, who owns the end-to-end test suite. | *KW*: QA, end-to-end tests, test owner, e2e, testing lead, test suite
- **a12**: Logs are structured JSON and include a trace ID on every line. | *KW*: logging, log format, log lines, tracing, observability, debug logs
- **a13**: Errors are reported to Sentry, and any error that fires more than fifty times in an hour opens an incident ticket. Logs must never contain customer email addresses or card numbers, so use the redaction helper. Engineers may raise the log level to DEBUG while investigating, but must reset it within one hour. Error messages returned to clients use the stable error codes listed in the API docs. | *KW*: error tracking, alerts, exceptions, PII logging, redaction, debugging
- **a14**: Public endpoints are REST with JSON, while internal calls use gRPC. | *KW*: public API, internal calls, protocol, endpoints, service communication, API style
- **a15**: Priya leads engineering and sets technical direction, working in UTC+1. | *KW*: tech lead, leader, who decides, eng manager, timezone, decision maker
- **a16**: Tomas is the SRE on-call coordinator and works US Pacific hours. | *KW*: SRE, ops, on-call coordinator, infrastructure lead, availability, working hours
- **a17**: Dana leads the frontend team and reviews all design system changes. | *KW*: frontend lead, design system, UI reviews, web team, client team, design review
- **a18**: On-call rotates weekly, and the primary has fifteen minutes to acknowledge a page before it escalates to the secondary. Handoffs happen on Monday mornings with a written summary of open issues. Pages that wake someone up must be logged in the on-call tracker. Anyone who is on call for a whole week gets a day off the following Monday. | *KW*: on-call, pager, escalation, rotation, handoff, night pages
- **a19**: API docs are generated from the OpenAPI spec and published at /docs. | *KW*: API documentation, swagger, reference docs, spec, endpoint docs, docs page
- **a20**: Secrets are stored in a managed vault, and no credentials may be committed to the repository, even in test files. Each service gets its own scoped token, rotated every ninety days. If a secret leaks, the on-call engineer rotates it within one hour and posts in the security channel. Local development uses a sample env file that contains only dummy values. | *KW*: secrets management, credentials, keys, config secrets, env variables, credential storage
- **a21**: Dependency updates are batched monthly, and Dependabot opens the pull requests. | *KW*: dependencies, package updates, library upgrades, version bumps, bot PRs, upgrade cadence
- **a22**: Rate limits are set at three hundred requests per minute per API key, and clients must back off exponentially on 429 responses. Rate limit rules live in the gateway config, and changing them needs two approvals. Before a big launch, the team raises the limits a week early and tells Tomas. Internal service accounts are exempt, but they still emit metrics. | *KW*: throttling, request quota, API limits, gateway, retry policy, launch prep
- **a23**: The health check endpoint is /healthz and is used by Kubernetes probes. | *KW*: health check, liveness, readiness, probe, service status, heartbeat
- **a24**: Every new service needs a design doc reviewed by Priya and Tomas before a repo is created. The doc covers API sketches, data models, and failure handling. New engineers may not push to main during their first week, and they submit changes to a feature branch for their mentor. Design docs are archived in the engineering wiki after approval. | *KW*: design doc, new service, RFC, project kickoff, onboarding, technical design

## Messages (36)

- **[0]**: What language are the backend services written in?
- **[1]**: Which framework does the web frontend use?
- **[2]**: Is there a cache TTL for hot reads?
- **[3]**: Where do the API docs get published?
- **[4]**: What's the required unit test coverage?
- **[5]**: How many approvals does a pull request need?
- **[6]**: What's the health check path?
- **[7]**: How many requests per minute per API key?
- **[8]**: When do production releases go out?
- **[9]**: Who is the QA lead?
- **[10]**: Who's the eng lead, and who coordinates on-call?
- **[11]**: Do new services need a design doc, and do PRs need approvals?
- **[12]**: What's the migration process, and how are secrets handled?
- **[13]**: What's the logging format, and what's the error tracking tool?
- **[14]**: Users keep typing in the search box and it's slow. What should I build on?
- **[15]**: A customer's integration keeps hitting limits. What's the rule?
- **[16]**: I got paged at 3 a.m. What's the timeline for acknowledging it?
- **[17]**: My new service needs a repo. What must I do first?
- **[18]**: Add a new public endpoint for listing invoices.
- **[19]**: Write a migration that adds a column to the accounts table.
- **[20]**: Add a feature flag for the new dashboard and plan the rollout.
- **[21]**: Put the new API key in the config for the worker service.
- **[22]**: Set up a health probe for the billing worker.
- **[23]**: Create a feature branch for ticket ENG-412.
- **[24]**: How many engineers are on the team?
- **[25]**: What's Priya's favorite coffee?
- **[26]**: How much did we pay for cloud hosting last month?
- **[27]**: Which cloud region is the database in?
- **[28]**: Does Dana like Rust?
- **[29]**: When is the next company offsite?
- **[30]**: Hey Priya!
- **[31]**: Thanks, will do.
- **[32]**: Morning, Tomas.
- **[33]**: Got it, pushing now.
- **[34]**: Dana's new UI looks sharp, nice work.
- **[35]**: Have a good one, see you Monday.
