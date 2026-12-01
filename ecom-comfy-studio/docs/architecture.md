# Architecture and operational boundaries

## Runtime flow

1. **Preflight:** the Typer CLI parses the catalog, resolves image paths, loads API-format workflows and checks their node-link references.
2. **Consent (optional fail-fast):** when `--require-consent` is used, every catalog/workflow pair is checked against the supplied registry before any generation starts. The purpose is derived from the workflow name.
3. **Execution:** a bounded async worker set uploads source images, patches dynamic values and submits prompt graphs to ComfyUI. The client tracks WebSocket progress, checks execution history and downloads generated assets.
4. **QA:** campaign relocation can use pixel-space metrics only when a validated external garment mask is supplied. The heuristic fallback is diagnostic and forces human review. Avatar and motion workflows always require human review until dedicated semantic and temporal validators exist; the motion evaluator currently samples only a representative frame.
5. **Evidence:** each output gets a QA JSON report and a provenance JSON manifest containing source/output/workflow hashes, the exact patched workflow snapshot, the ComfyUI version, the consent-registry snapshot hash (when supplied), and each uploaded auxiliary input's source path, remote filename and SHA-256 digest. Model-weight hashes and custom-node revisions still need to be recorded by a deployment-specific lockfile.
6. **Release:** a QA PASS remains awaiting human approval. The repository does not publish to a CDN.

## Signed human review

`ecom-comfy review-asset` appends an HMAC-SHA256 reviewer decision to the provenance manifest. The signature covers the reviewer id, decision, rationale, timestamp, output SHA-256 and a canonical hash of the immutable provenance evidence. Approval is refused unless registry-backed consent is verified and QA is PASS. `ecom-comfy verify-approval` rechecks the reviewer signature, current output bytes and evidence hash.

This is a local signed audit mechanism, not an identity provider. The deployment must store a unique high-entropy secret per reviewer in a secret manager and expose the relevant key map only to authorized processes. The CLI does not provide SSO, MFA, revocation workflows, centralized access control, or an immutable remote event store. A production release service should verify the signature server-side and independently enforce policy.

## Trust boundaries

- The consent registry is an input supplied by the deploying organization. A string identifier or a JSON file is not, by itself, proof that a real-world consent process is lawful or sufficient.
- The sample registry is synthetic, intentionally scoped to the sample SKUs and purposes, and marked as demo-only.
- ComfyUI custom nodes and checkpoints are executable third-party code/model artifacts. Pin versions and verify licenses before deploying them.
- Prompt strings and source-image paths are customer-controlled inputs; sanitize, authorize and restrict them in a multi-user service.
- SHA-256 provides integrity evidence for exact bytes. It does not certify the legality, truth or quality of the input record.

## Failure behavior

| Failure | Expected behavior |
| --- | --- |
| Consent record missing/expired/revoked/out of scope | Block before generation when `--require-consent` is enabled |
| Consent registry not supplied | Verification is false; fail-fast mode rejects the batch |
| ComfyUI transient server/transport issue | Safe/idempotent requests retry within the configured limit. Generation submission is not automatically retried because the server may have accepted a prompt before a response was lost; an operator should inspect the prompt/history before resubmitting. |
| QA says RETRY | Batch runner may re-run with a different seed; only eligible campaign-workflow policies should produce RETRY |
| QA says HUMAN_REVIEW | Keep the result in review status; do not treat as release eligible |
| Heuristic mask or unsupported workflow QA | Force HUMAN_REVIEW; diagnostic pixel metrics cannot authorize an automated verdict |
| QA PASS but no human approval | Release gate remains blocked |
| Malformed workflow or unresolved node link | Preflight rejects the workflow before generation |

## Monitoring model

Before batch work begins, the runner requests ComfyUI `/object_info` and checks every selected workflow's node classes against the live server's registered node types; the response is cached for the run. This catches missing custom-node packs before any SKU is queued, but does not validate node input semantics, model files or image quality. The batch summary captures job totals, assets, failures, QA decision counts and per-asset retry attempts. A fixed-size producer/consumer queue bounds both worker tasks and queued job records for large catalogs. The client uses a unique ComfyUI client identity and upload filename per live execution, checks history for fast completions, and attempts history recovery after WebSocket disconnects. The next production increment should add measured per-workflow wall time, queue wait time, GPU memory/utilization, throughput under representative concurrency and alerting. Those measurements must come from the target ComfyUI host; this repository does not fabricate benchmark numbers.
