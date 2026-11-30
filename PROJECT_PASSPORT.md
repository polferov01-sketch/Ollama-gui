# Ollama GUI — Project Passport

> **Document status:** Initial project context / planning baseline. This document records the goals and constraints supplied for the project. It is not an audit of the current implementation. Confirm all technical details against the repository before relying on them as implemented facts.

## 1. Project purpose

Ollama GUI is intended to be a local desktop/web application for working with Ollama and local language models, documents, a knowledge base, and intelligent search.

Core principles:
- Local processing and local data storage.
- Autonomous operation without mandatory cloud services.
- Reliable handling and preservation of user data.
- Integration of chat, document workflows, indexing, retrieval, and generation.
- Maintainable and extensible architecture.

## 2. Operating environments

The project has two expected operating scenarios.

### Internet-connected preparation environment

Internet access may be available to:
- Download the application and required dependencies.
- Obtain local language models and supporting assets.
- Prepare and validate a portable deployment package.

### Offline target environment

The application must be able to run without internet access:
- Ollama and required models are available locally.
- Databases and documents remain local.
- Document ingestion, indexing, retrieval, and generation do not depend on external services.
- No mandatory remote API calls or hidden network requests are introduced.

The offline package must include or clearly account for all required dependencies, model files, tokenizers, OCR assets, configuration, and other runtime resources. Offline readiness must be verified, not assumed.

## 3. Reference hardware

Planning baseline:
- CPU: Intel Core i7-12700.
- RAM: 32 GB.
- GPU: NVIDIA RTX 3060 Ti, 8 GB VRAM.

Model, embedding, reranking, OCR, and RAG choices should account for this hardware. Avoid arbitrary resource restrictions, but monitor RAM/VRAM/CPU usage and contention between concurrent workloads. Handle insufficient memory and unavailable GPU resources gracefully.

## 4. Expected technology areas

The following technologies and components have been identified as likely or intended areas, **not as verified facts about the current codebase**:

- Python application/backend.
- SQLite persistence.
- HTML, CSS, and JavaScript frontend.
- Ollama local inference.
- Retrieval-Augmented Generation (RAG).
- SQLite FTS5 or other full-text retrieval.
- BGE-M3 embeddings.
- BAAI/bge-reranker-v2-m3 reranking.
- OCR, document chunking, and indexing.

Before implementation or dependency changes, inspect the repository, manifests, installed versions, database schema, and actual integration code. Do not assume every listed technology is already present or that these exact models are mandatory.

## 5. Functional scope

The intended functional areas include:
- Chat and dialogue management.
- Ollama service and local model management.
- Document ingestion and processing.
- Document indexing and knowledge-base management.
- Full-text and semantic search.
- RAG context retrieval and answer generation.
- Optional reranking.
- Offline operation and portable deployment.

This list describes project scope and does not assert that each capability is currently implemented.

## 6. Architecture and integration expectations

New functionality must:
- Fit the architecture established by the actual source code.
- Reuse existing services, data models, and interfaces where appropriate.
- Avoid duplicate subsystems and unnecessary dependencies.
- Preserve existing behavior and backward compatibility.
- Be local-first and compatible with offline operation.
- Include appropriate error handling, resource management, and documentation.
- Be tested against relevant existing workflows.

Prefer minimal, localized changes. Broader architectural changes require a clear technical reason and an assessment of impact.

## 7. Data integrity

User data is a high-priority asset. Database and storage changes must be based on inspection of the real schema and existing data.

Use safe migrations, transactions for related changes, backward-compatible formats, and rollback procedures where feasible. Do not perform destructive changes without explicit approval. Consider concurrent access and interrupted operations.

## 8. Document processing and RAG quality

Treat document extraction, OCR, normalization, chunking, indexing, retrieval, reranking, context assembly, and generation as one connected pipeline.

Preserve provenance from retrieved information to the source document and passage/chunk wherever supported. Clearly distinguish source facts, deterministic processing output, model inference, and generated answers. Do not substitute model interpretation for document content.

## 9. Performance expectations

Avoid:
- Unbounded memory or background-task growth.
- Resource leaks.
- Blocking the user interface during long operations.
- Unnecessary repeated embeddings or indexing.
- Duplicated expensive computation.
- Unmanaged contention between LLM inference, embeddings, reranking, and OCR.

Use background/asynchronous execution where appropriate and optimize demonstrated bottlenecks. Maintain graceful behavior when local resources are insufficient.

## 10. Source of truth and project status

The current source code, configuration, dependency manifests, database schema, and documentation for the checked-out version define what the application actually does.

Requirements and this passport describe intended direction. If they differ from the implementation, report the discrepancy and base technical decisions on verified repository state.

At the time this passport was drafted, the repository had not yet been audited. Therefore, no claims are made here about the current directory structure, implemented features, database schema, dependency versions, test coverage, or release status.

## 11. Development workflow

For substantial changes:
1. Inspect the relevant source and connected components.
2. Verify interfaces, dependencies, persistence, and integration points.
3. Assess compatibility, data-migration risks, and side effects.
4. Define the smallest safe implementation.
5. Implement without removing or weakening existing functionality.
6. Run relevant tests and inspect the final changes.
7. Report completed work, verification, limitations, and remaining risks.

## 12. Priorities

Project decision priorities, in order:
1. Correctness.
2. User-data preservation.
3. Stability.
4. Security.
5. Compatibility.
6. Offline/autonomous operation.
7. Performance.
8. Usability.
9. Visual quality.
10. Maintainability and simplicity.

Do not trade reliability or data safety for a faster implementation or a more attractive demonstration.
