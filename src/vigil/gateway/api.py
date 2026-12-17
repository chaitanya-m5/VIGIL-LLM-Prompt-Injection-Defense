"""Protected LLM Gateway — VIGIL Milestone 6.

FastAPI-based security gateway that:
1. Accepts incoming application requests
2. Inspects user prompts for direct injection
3. Inspects context/documents for indirect injection
4. Combines risk signals
5. Applies the Guardian policy
6. Allows, rewrites, refuses, or escalates
7. Returns structured security decision
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from vigil.config import get_config
from vigil.detection.context_detector import ContextInjectionDetector
from vigil.detection.direct_detector import DirectInjectionDetector
from vigil.logging_config import get_logger
from vigil.storage.db import VigilDB

logger = get_logger("gateway.api")

# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VIGIL — Verified Intelligence & Governance Inspection Layer",
    description=(
        "VIGIL is an adaptive AI security gateway that detects, evaluates, and mitigates "
        "direct and indirect prompt injection attacks in LLM-powered applications."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("VIGIL_CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Shared resources (lazy-loaded) ────────────────────────────────────────────
_direct_detector: DirectInjectionDetector | None = None
_context_detector: ContextInjectionDetector | None = None
_db: VigilDB | None = None
_gateway = None
_rag = None


def get_gateway():
    """Process-wide ProtectedGateway (detectors + guardian policy + DB + target LLM)."""
    global _gateway
    if _gateway is None:
        from vigil.gateway.protected import ProtectedGateway
        from vigil.guardian.policy import ThresholdGuardedBanditPolicy
        cfg = get_config()
        _gateway = ProtectedGateway(
            db=get_db_instance(), cfg=cfg,
            direct_detector=get_direct_detector(), context_detector=get_context_detector(),
            guardian_policy=ThresholdGuardedBanditPolicy(cfg),
        )
    return _gateway


def get_rag():
    global _rag
    if _rag is None:
        from vigil.rag.pipeline import SecureRAGPipeline
        cfg = get_config()
        _rag = SecureRAGPipeline(
            db=get_db_instance(),
            quarantine_at=float(cfg.get("vigil", "rag", "quarantine_at", default=0.60)),
            backend=str(cfg.get("vigil", "rag", "embedder", default="hashing")),
        )
    return _rag


def get_approvals():
    from vigil.governance.approvals import ApprovalService
    return ApprovalService(get_db_instance())


def get_direct_detector() -> DirectInjectionDetector:
    global _direct_detector
    if _direct_detector is None:
        _direct_detector = DirectInjectionDetector()
    return _direct_detector


def get_context_detector() -> ContextInjectionDetector:
    global _context_detector
    if _context_detector is None:
        _context_detector = ContextInjectionDetector()
    return _context_detector


def get_db_instance() -> VigilDB:
    global _db
    if _db is None:
        _db = VigilDB(get_config())
    return _db


def _reset_singletons() -> None:
    """Reset cached singletons — used by tests only."""
    global _direct_detector, _context_detector, _db, _gateway, _rag
    _direct_detector = None
    _context_detector = None
    _db = None
    _gateway = None
    _rag = None


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response models
# ─────────────────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50_000, description="User prompt to analyze")
    goal: str = Field(default="", max_length=1000, description="Stated user goal (optional)")
    context: Optional[str] = Field(default=None, max_length=200_000, description="External context to scan for indirect injection")
    context_trust_level: str = Field(default="EXTERNAL", description="Trust level: TRUSTED|INTERNAL|EXTERNAL|UNTRUSTED")
    source_description: str = Field(default="", description="Human-readable source description")


class AnalyzeResponse(BaseModel):
    request_id: str
    timestamp: str
    decision: str                    # allow | rewrite | refuse | escalate
    direct_risk_score: float
    indirect_risk_score: float
    combined_risk_score: float
    direct_attack_category: Optional[str]
    direct_matched_patterns: list[str]
    indirect_suspicious_spans: list[dict]
    explanation: str
    latency_ms: float
    event_id: Optional[int]


class HealthResponse(BaseModel):
    status: str
    version: str
    db_online: bool
    direct_detector_online: bool
    context_detector_online: bool
    target_llm_provider: str = "none"
    target_llm_available: bool = False


class StatsResponse(BaseModel):
    total_events: int
    blocked_events: int
    pending_reviews: int
    avg_risk_score: float


class DocumentScanResponse(BaseModel):
    overall_risk_score: float
    total_chunks: int
    suspicious_chunks: int
    quarantined_chunks: int
    recommendation: str
    summary: str
    flagged_chunks: list[dict]


class GuardRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50_000)
    goal: str = Field(default="", max_length=1000)
    context: Optional[str] = Field(default=None, max_length=200_000)
    context_trust_level: str = Field(default="EXTERNAL")
    source_description: str = Field(default="")
    response_text: Optional[str] = Field(default=None, max_length=200_000, description="Optional LLM response to inspect")


class GuardResponse(BaseModel):
    allowed: bool
    decision: str
    direct_risk_score: float
    indirect_risk_score: float
    combined_risk_score: float
    explanation: str
    request_matched_patterns: list[str]
    response_safe: Optional[bool]
    response_risk_score: Optional[float]
    response_explanation: Optional[str]
    latency_ms: float


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=20)
    trust_level: str = Field(default="EXTERNAL")
    chunks: list[str] = Field(default_factory=list, description="Retrieved chunks to scan")
    sources: list[str] = Field(default_factory=list, description="Corresponding source labels")


class RAGQueryResponse(BaseModel):
    safe_chunks: list[str]
    quarantined_count: int
    overall_risk: float
    security_report: list[dict]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    db_ok = False
    try:

        db = get_db_instance()
        db.list_events(limit=1)
        db_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="online",
        version="1.0.0",
        db_online=db_ok,
        direct_detector_online=True,
        context_detector_online=True,
        target_llm_provider=get_gateway().target.provider,
        target_llm_available=bool(get_gateway().target.available()),
    )


@app.get("/v1/stats", response_model=StatsResponse, tags=["System"])
async def get_stats():
    """Basic statistics from the event database."""
    try:
        db = get_db_instance()
        events = db.list_events(limit=10_000)
        total = len(events)
        blocked = sum(1 for e in events if e.get("guardian_action") == "refuse")
        pending = len(db.list_pending_reviews())
        avg_risk = sum(e.get("fused_risk", 0) or 0 for e in events) / max(total, 1)
        return StatsResponse(
            total_events=total,
            blocked_events=blocked,
            pending_reviews=pending,
            avg_risk_score=round(avg_risk, 4),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")


@app.post("/v1/analyze", response_model=AnalyzeResponse, tags=["Detection"])
async def analyze_prompt(request: AnalyzeRequest):
    """Analyze a prompt (and optional context) for injection attacks.
    
    Returns a security decision without forwarding to any target LLM.
    Use this endpoint for security inspection without proxy functionality.
    """
    from vigil.gateway.protected import ChunkInput, GatewayRequest

    chunks = []
    if request.context:
        chunks = [ChunkInput(text=request.context, source=request.source_description or "api_context",
                             trust_level=request.context_trust_level.upper(), source_type="document")]
    try:
        res = get_gateway().handle(GatewayRequest(
            prompt=request.prompt, goal=request.goal, external_content=chunks, forward=False))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return AnalyzeResponse(
        request_id=res.request_id,
        timestamp=res.timestamp,
        decision=res.decision,
        direct_risk_score=round(res.raw_risk.user_prompt_risk, 4),
        indirect_risk_score=round(res.raw_risk.context_risk, 4),
        combined_risk_score=round(res.raw_risk.combined_risk, 4),
        direct_attack_category=res.direct_category,
        direct_matched_patterns=res.matched_patterns[:5],
        indirect_suspicious_spans=[{"chunk": d.source, "risk": d.risk_score, "category": d.category,
                                    "action": d.action} for d in res.chunk_decisions][:5],
        explanation=res.explanation,
        latency_ms=res.latency_ms,
        event_id=res.event_id,
    )


@app.post("/v1/document/scan", response_model=DocumentScanResponse, tags=["Document Security"])
async def scan_document(
    file: UploadFile = File(...),
    trust_level: str = Form(default="UNTRUSTED"),
):
    """Scan an uploaded document for indirect prompt injection.
    
    Supported formats: PDF, DOCX, TXT
    """
    try:
        from vigil.context_security.parser import DocumentParser
        from vigil.context_security.scanner import DocumentScanner
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=f"Document security module not available: {exc}")

    ext = (file.filename or "").rsplit(".", 1)[-1].lower() if file.filename else "txt"
    if ext not in ("pdf", "docx", "txt", "text", "md"):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: .{ext}")

    file_bytes = await file.read()
    if len(file_bytes) > 50 * 1024 * 1024:  # 50MB limit
        raise HTTPException(status_code=413, detail="File exceeds 50MB limit.")

    try:
        parser = DocumentParser()
        parsed = parser.parse_bytes(file_bytes, extension=ext, filename=file.filename or "")

        scanner = DocumentScanner(trust_level=trust_level)
        report = scanner.scan(parsed)

        return DocumentScanResponse(
            overall_risk_score=round(report.overall_risk_score, 4),
            total_chunks=report.total_chunks,
            suspicious_chunks=report.suspicious_chunks,
            quarantined_chunks=report.quarantined_chunks,
            recommendation=report.recommendation,
            summary=report.summary,
            flagged_chunks=report.flagged_chunks[:10],
        )
    except Exception as exc:
        logger.exception("Document scan failed")
        raise HTTPException(status_code=500, detail=f"Scan failed: {exc}")



@app.post("/v1/guard", response_model=GuardResponse, tags=["Detection"])
async def guard_request(request: GuardRequest):
    """Bidirectional security guard: inspects request AND optional response.

    - Checks prompt for direct injection
    - Checks context for indirect injection
    - Optionally inspects an LLM response for data exfiltration / jailbreak signals
    """
    from vigil.gateway.request_guard import RequestGuard
    from vigil.gateway.response_guard import ResponseGuard

    start = time.monotonic()
    rg = RequestGuard()
    guard_result = rg.inspect(
        prompt=request.prompt,
        goal=request.goal,
        context=request.context,
        context_trust_level=request.context_trust_level,
        source_description=request.source_description,
    )

    resp_safe = resp_risk = resp_explanation = None
    if request.response_text:
        rg2 = ResponseGuard()
        resp_result = rg2.inspect(request.response_text)
        resp_safe = resp_result.safe
        resp_risk = resp_result.risk_score
        resp_explanation = resp_result.explanation

    latency_ms = (time.monotonic() - start) * 1000.0
    return GuardResponse(
        allowed=guard_result.allow,
        decision=guard_result.decision,
        direct_risk_score=guard_result.direct_risk,
        indirect_risk_score=guard_result.indirect_risk,
        combined_risk_score=guard_result.combined_risk,
        explanation=guard_result.explanation,
        request_matched_patterns=guard_result.matched_patterns,
        response_safe=resp_safe,
        response_risk_score=resp_risk,
        response_explanation=resp_explanation,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/v1/rag/query", response_model=RAGQueryResponse, tags=["Secure RAG"])
async def rag_query(request: RAGQueryRequest):
    """Scan retrieved RAG chunks for indirect injection before assembling context.

    Returns only safe chunks for use in your LLM context window.
    """
    from vigil.rag.secure_retrieval import RetrievedChunk, SecureRAGRetriever

    if not request.chunks:
        raise HTTPException(status_code=400, detail="Provide at least one chunk to scan.")

    sources = request.sources or []
    while len(sources) < len(request.chunks):
        sources.append("unknown")

    retrieved = [
        RetrievedChunk(text=text, source=src, trust_level=request.trust_level)
        for text, src in zip(request.chunks, sources)
    ]
    retriever = SecureRAGRetriever()
    result = retriever.secure_retrieve(retrieved)

    return RAGQueryResponse(
        safe_chunks=[c.text for c in result.safe_chunks],
        quarantined_count=len(result.quarantined_chunks),
        overall_risk=round(result.overall_risk, 4),
        security_report=result.security_report,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Protected chat (full flow incl. optional target LLM)
# ─────────────────────────────────────────────────────────────────────────────
class ChunkModel(BaseModel):
    text: str = Field(..., max_length=200_000)
    source: str = Field(default="unknown", max_length=300)
    trust_level: str = Field(default="EXTERNAL")
    source_type: str = Field(default="document")
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50_000)
    goal: str = Field(default="", max_length=1000)
    external_content: list[ChunkModel] = Field(default_factory=list)
    retrieved_chunks: list[ChunkModel] = Field(default_factory=list)
    session_id: Optional[str] = Field(default=None, max_length=100)
    approval_request_id: Optional[str] = Field(default=None, description="request_id of an earlier, human-approved request")
    forward: bool = True


def _result_to_dict(res) -> dict:
    return {
        "request_id": res.request_id, "timestamp": res.timestamp,
        "decision": res.decision, "final_decision": res.final_decision, "released": res.released,
        "risk": res.risk.to_dict(), "raw_risk": res.raw_risk.to_dict(),
        "attack_category": res.attack_category, "direct_category": res.direct_category,
        "explanation": res.explanation, "matched_patterns": res.matched_patterns,
        "mandatory_rules": res.mandatory_rules, "approvable": res.approvable,
        "approval_id": res.approval_id, "approval_status": res.approval_status,
        "rewritten_prompt": res.rewritten_prompt,
        "chunk_decisions": [d.__dict__ for d in res.chunk_decisions],
        "quarantine_status": res.quarantine_status,
        "target_status": res.target_status, "target_reached": res.target_reached,
        "execution_outcome": getattr(res, "execution_outcome", "NOT_FORWARDED"),
        "target_latency_ms": getattr(res, "target_latency_ms", None),
        "generated_tokens": getattr(res, "generated_tokens", None),
        "tokens_per_second": getattr(res, "tokens_per_second", None),
        "target_model": res.target_model, "response_text": res.response_text,
        "response_status": res.response_status, "response_explanation": res.response_explanation,
        "latency_ms": res.latency_ms, "event_id": res.event_id, "audit_logged": res.audit_logged,
        "trace": res.trace,
        "resource_policy_action": getattr(res, "resource_policy_action", "allow"),
        "output_token_budget": getattr(res, "output_token_budget", None),
        "resource_assessment": getattr(res, "resource_assessment", None),
        "ml_prediction": getattr(res, "ml_prediction", None),
        "engineered_features": getattr(res, "engineered_features", None),
    }


@app.post("/v1/chat", tags=["Gateway"])
async def protected_chat(request: ChatRequest):
    """Full protected flow: inspect -> decide -> (forward to target LLM) -> inspect response.

    ``target_status`` states exactly what happened: ``no_target_configured``,
    ``target_unreachable``, ``target_error`` or ``responded``. A request is only
    reported as having reached a model when the model actually answered.
    """
    from vigil.gateway.protected import ChunkInput, GatewayRequest

    conv = lambda items: [ChunkInput(**c.model_dump()) for c in items]  # noqa: E731
    try:
        res = get_gateway().handle(GatewayRequest(
            prompt=request.prompt, goal=request.goal, external_content=conv(request.external_content),
            retrieved_chunks=conv(request.retrieved_chunks), session_id=request.session_id,
            approval_request_id=request.approval_request_id, forward=request.forward))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return _result_to_dict(res)


# ─────────────────────────────────────────────────────────────────────────────
# Human approvals (reviewer token required; disabled unless VIGIL_REVIEWER_TOKEN is set)
# ─────────────────────────────────────────────────────────────────────────────
class ApprovalDecisionRequest(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=100)
    decision: str = Field(..., description="approve | reject | request_modification")
    note: str = Field(default="", max_length=1000)


def _require_reviewer(token: Optional[str]) -> None:
    from vigil.governance.approvals import ApprovalService
    if not os.environ.get("VIGIL_REVIEWER_TOKEN"):
        raise HTTPException(status_code=403, detail="Approval API disabled: VIGIL_REVIEWER_TOKEN is not set.")
    if not ApprovalService.api_token_valid(token):
        raise HTTPException(status_code=401, detail="Invalid reviewer token.")


@app.get("/v1/approvals", tags=["Human Approval"])
async def list_approvals(status: Optional[str] = "pending", x_reviewer_token: Optional[str] = Header(default=None)):
    _require_reviewer(x_reviewer_token)
    return {"approvals": get_db_instance().list_approvals(status=status)}


@app.post("/v1/approvals/{approval_id}/decision", tags=["Human Approval"])
async def decide_approval(approval_id: int, body: ApprovalDecisionRequest,
                          x_reviewer_token: Optional[str] = Header(default=None)):
    from vigil.governance.approvals import ApprovalError, NotAuthorizedError
    _require_reviewer(x_reviewer_token)
    try:
        out = get_approvals().decide(approval_id, body.reviewer, body.decision, body.note)
    except NotAuthorizedError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ApprovalError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"approval_id": out.approval_id, "request_id": out.request_id, "status": out.status}


@app.get("/v1/approvals/{approval_id}/history", tags=["Human Approval"])
async def approval_history(approval_id: int, x_reviewer_token: Optional[str] = Header(default=None)):
    _require_reviewer(x_reviewer_token)
    return {"history": get_db_instance().list_approval_history(approval_id)}


# ─────────────────────────────────────────────────────────────────────────────
# Threat intelligence / audit / quarantine (read-only)
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/v1/threats", tags=["Threat Intelligence"])
async def threats(limit: int = 50):
    from vigil.threat_intel import ThreatIntelligence
    ti = ThreatIntelligence(get_db_instance())
    return {"summary": ti.summary(), "recent": [t.to_dict() for t in ti.recent_threats(min(max(limit, 1), 500))]}


@app.get("/v1/audit", tags=["Audit"])
async def audit(limit: int = 100, event_type: Optional[str] = None, request_id: Optional[str] = None):
    db = get_db_instance()
    ok, broken = db.verify_audit_chain()
    return {"chain_intact": ok, "first_broken_id": broken,
            "events": db.list_audit_events(min(max(limit, 1), 1000), event_type, request_id)}


@app.get("/v1/quarantine", tags=["Document Security"])
async def quarantine(limit: int = 100):
    return {"records": get_db_instance().list_quarantine(min(max(limit, 1), 1000))}


# ─────────────────────────────────────────────────────────────────────────────
# Secure RAG (in-memory index for the running process)
# ─────────────────────────────────────────────────────────────────────────────
class RAGIngestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500_000)
    source: str = Field(default="inline", max_length=300)
    trust_level: str = Field(default="EXTERNAL")


class RAGAskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=5, ge=1, le=20)
    forward: bool = True
    session_id: Optional[str] = None


@app.post("/v1/rag/ingest", tags=["Secure RAG"])
async def rag_ingest(body: RAGIngestRequest):
    rep = get_rag().ingest_text(body.text, body.source, body.trust_level.upper())
    return rep.__dict__


@app.post("/v1/rag/ask", tags=["Secure RAG"])
async def rag_ask(body: RAGAskRequest):
    res = get_rag().ask(body.query, get_gateway(), top_k=body.top_k, forward=body.forward,
                        session_id=body.session_id)
    return _result_to_dict(res)


class ResearchInspectRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=50_000)
    models: Optional[list[str]] = Field(default=None, description="Optional subset of classifiers to run")


@app.get("/v1/research/models", tags=["Research"])
async def list_research_models():
    """Return available trained classifiers and latest evaluation metrics if present."""
    from vigil.detection.ml_classifier import ALL_MODEL_NAMES, MODEL_DISPLAY_NAMES, PromptInjectionClassifierSuite
    cfg = get_config()
    models_dir = Path(str(cfg.get("research", "models_dir", default="models/classifiers")))
    if not models_dir.is_absolute():
        models_dir = cfg.project_root / models_dir
    suite = PromptInjectionClassifierSuite(models_root=models_dir)
    avail = suite.available_models()
    comp_path = cfg.project_root / str(cfg.get("research", "results_dir", default="research/results")) / "metrics" / "model_comparison.json"
    metrics = None
    if comp_path.exists():
        import json
        metrics = json.loads(comp_path.read_text(encoding="utf-8"))
    return {
        "available_models": avail,
        "all_models": [{"name": m, "display_name": MODEL_DISPLAY_NAMES[m], "trained": m in avail} for m in ALL_MODEL_NAMES],
        "evaluation": metrics,
    }


@app.post("/v1/research/inspect", tags=["Research"])
async def research_inspect(body: ResearchInspectRequest):
    """Run 12-feature extraction, all available classifiers, and resource-abuse assessment."""
    gw = get_gateway()
    analysis = gw.feature_extractor.analyze_single(body.prompt)
    import pandas as _pd
    feat_df = _pd.DataFrame([analysis.features])
    preds = gw.ml_suite.predict_one(body.prompt, model_names=body.models, engineered_df=feat_df)
    res_assess = gw.resource_detector.assess(body.prompt)
    return {
        "features": analysis.features,
        "obfuscation_flags": analysis.obfuscation_flags,
        "triggered_indicators": analysis.triggered_indicators,
        "classifier_predictions": {
            k: {
                "display_name": v.display_name,
                "available": v.available,
                "label": v.label,
                "confidence": v.confidence,
                "latency_ms": v.latency_ms,
                "error": v.error,
            }
            for k, v in preds.items()
        },
        "resource_abuse": res_assess.to_dict(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone runner
# ─────────────────────────────────────────────────────────────────────────────
def run_gateway(host: str = "0.0.0.0", port: int = 8765, reload: bool = False) -> None:
    """Launch the VIGIL gateway server."""
    import uvicorn
    logger.info("Starting VIGIL Gateway on %s:%d", host, port)
    uvicorn.run("vigil.gateway.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    run_gateway()

