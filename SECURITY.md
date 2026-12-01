# Security policy

## Project status

Ecom Comfy Studio is a 0.x portfolio/reference project. It is not currently offered as a supported production service and no formal security response SLA is promised.

## Reporting a vulnerability

Please do not publish credentials, personal information, consent records, customer images, private model assets or exploit details in a public issue.

Use GitHub's private vulnerability reporting feature for this repository when it is enabled. If private reporting is unavailable, contact the repository owner privately through their GitHub profile before sharing technical details publicly.

Please include the affected commit or version, a concise impact description, reproducible steps and any suggested mitigation. Redact tokens, private URLs and personal data.

## Security assumptions and boundaries

- Treat ComfyUI custom nodes, checkpoints and workflow JSON as executable/supply-chain inputs. Install only reviewed and version-pinned dependencies.
- Bind any live ComfyUI server to a trusted network. Do not expose an unauthenticated ComfyUI endpoint directly to the public internet.
- Keep consent registries, source images, generated media and evidence references in access-controlled storage.
- The demo consent registry is synthetic test data and must never be treated as real-world permission evidence.
- The graph-level human-approval Boolean is a workflow guardrail, not an authenticated authorization system.
- SHA-256 hashes establish byte-level integrity only; they do not prove consent validity, content rights or image quality.
