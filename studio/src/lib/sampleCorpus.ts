import { DocumentInput } from "./types";

/**
 * Realistic multi-document Enterprise Microservices & Incident Knowledge Base:
 * - Architecture specifications (AuthTokenService, SessionMeshProxy, CheckoutPaymentService)
 * - Incident post-mortems (INC-2026-114 cascading failure & mitigation)
 * - Structured JSON API changelogs (/api/v4/keys/rotate)
 * - Semantic distractor document (BatchWarehouseExporter S3 key rotation) that trips Naive Vector RAG
 */
export const ENTERPRISE_SAMPLE_CORPUS: DocumentInput[] = [
  {
    doc_id: "arch-auth-token-spec",
    title: "AuthTokenService Architecture Spec",
    doc_type: "markdown",
    filename: "arch-auth-token-spec.md",
    timestamp: "2026-11-26T10:00:00Z",
    metadata: {
      source_type: "official_spec",
      authority: 0.98,
      team: "identity-platform",
    },
    content: `# AuthTokenService Key Lifecycle Specification
## Asymmetric Signing & Mesh Validation
AuthTokenService mints short-lived Ed25519 bearer tokens for internal zero-trust RPC calls.
SessionMeshProxy depends on AuthTokenService JWKS endpoints to validate token key IDs on every ingress request.
When keys rotate without a grace period, ERR_JWKS_KID_MISMATCH is caused by AuthTokenService retiring the previous public key while in-flight tokens are still active.
Rotation-induced signature rejection is mitigated by DualKeyGraceWindow, which serves both current and retiring public keys for 300 seconds.`,
  },
  {
    doc_id: "arch-payment-topology",
    title: "Downstream Payment Mesh Topology",
    doc_type: "markdown",
    filename: "arch-payment-topology.md",
    timestamp: "2026-11-27T14:30:00Z",
    metadata: {
      source_type: "architecture_spec",
      authority: 0.96,
      team: "payments-core",
    },
    content: `# Payment Settlement Service Dependencies
## Tier-0 Payment Capture Pipeline
CheckoutPaymentService is the primary downstream payment service responsible for card authorization and Stripe capture commits.
CheckoutPaymentService depends on SessionMeshProxy to introspect caller bearer tokens over mTLS before executing ledger transfers.
If SessionMeshProxy rejects upstream requests with ERR_JWKS_KID_MISMATCH, CheckoutPaymentService immediately fails active checkouts with ERR_PAYMENT_GATEWAY_503.
LedgerAuditWorker depends on CheckoutPaymentService settlement events to reconcile merchant payouts.`,
  },
  {
    doc_id: "inc-2026-114-postmortem",
    title: "Post-Mortem INC-2026-114: Payment Outage",
    doc_type: "markdown",
    filename: "inc-2026-114-postmortem.md",
    timestamp: "2026-11-28T01:15:00Z",
    metadata: {
      source_type: "postmortem",
      authority: 0.92,
      severity: "SEV-1",
    },
    content: `# Incident Post-Mortem INC-2026-114
## Cascading Checkout Outage Summary
CheckoutPaymentService experienced 14 minutes of elevated ERR_PAYMENT_GATEWAY_503 failures affecting downstream payment capture.
ERR_PAYMENT_GATEWAY_503 was caused by ERR_JWKS_KID_MISMATCH inside SessionMeshProxy after an emergency key rollover skipped the overlap window.
The outage in CheckoutPaymentService was mitigated by DualKeyGraceWindow enforcement and CanaryKeyRollout preflight gates.`,
  },
  {
    doc_id: "changelog-auth-v4-json",
    title: "Auth API v4.4 Changelog",
    doc_type: "json",
    filename: "changelog-auth-v4.json",
    timestamp: "2026-11-20T09:00:00Z",
    metadata: {
      source_type: "rfc",
      authority: 0.88,
    },
    content: JSON.stringify(
      {
        service: "AuthTokenService",
        endpoint: "/api/v4/keys/rotate",
        version: "4.4.0",
        parameters: {
          grace_period_seconds: 300,
          force_immediate_eviction: false,
        },
        warning:
          "Invoking /api/v4/keys/rotate with grace_period_seconds=0 rotates keys without a grace period and evicts prior JWKS entries immediately.",
      },
      null,
      2
    ),
  },
  {
    doc_id: "ops-warehouse-rotation",
    title: "Nightly Analytics KMS Rotation Notes",
    doc_type: "markdown",
    filename: "ops-warehouse-rotation.md",
    timestamp: "2026-06-12T03:00:00Z",
    metadata: {
      source_type: "notes",
      authority: 0.45,
      team: "data-warehousing",
    },
    content: `# Offline Warehouse Key Rotation
BatchParquetExporter rotates S3 envelope encryption keys without a grace period every Sunday at 02:00 UTC.
Because offline analytics jobs do not process live user traffic or payment transactions, rotating batch keys without a grace period causes zero service disruption.`,
  },
];

export const PRESET_BENCHMARK_QUERIES: Array<{
  label: string;
  query: string;
  badge: string;
}> = [
  {
    label: "2-Hop Payment Cascade",
    badge: "2-Hop Graph",
    query:
      "Which downstream payment service breaks if AuthTokenService rotates keys without a grace period?",
  },
  {
    label: "Exact Error Code + Mitigation",
    badge: "BM25 + Graph",
    query:
      "What caused ERR_PAYMENT_GATEWAY_503 in CheckoutPaymentService and how was it mitigated?",
  },
  {
    label: "API Endpoint Breaking Change",
    badge: "JSON + Hybrid",
    query:
      "What happens when /api/v4/keys/rotate is called with grace_period_seconds=0 on AuthTokenService?",
  },
];
