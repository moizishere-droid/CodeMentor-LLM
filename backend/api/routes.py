"""
API Routes for CodeMentor-LLM
Defines all API endpoints.
"""
"""
It is the bridge between:
1) Frontend / user request
2) Your AI model
3) Your database
"""

import json
import time
from datetime import datetime, timedelta
from typing import Literal
from uuid import uuid4
from sqlalchemy import or_, func
from pydantic import BaseModel
from fastapi import APIRouter, Depends, Query, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from api.auth import current_user
from api.database import User
from api.schemas import GenerateRequest, GenerateResponse, HealthResponse, LogsResponse, LogEntry, TurnEntry
from api.database import get_db, log_inference, InferenceLog, SessionLocal
from api.model_loader import generate_response, stream_generate_response

router = APIRouter() # Create a router for API endpoints, allows us to organize routes and include them in the main app.


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Check API health status."""
    return HealthResponse(
        status="healthy",
        model="Abdulmoiz123/codementor-llm-merged",
        version="1.0.0"
    )


def conversation_history(db, user_id, conversation_id):
    """Only the current user's successful prior turns; preserve a bounded recent context."""
    if not conversation_id:
        return []
    rows = (db.query(InferenceLog).filter(InferenceLog.user_id == user_id,
            InferenceLog.conversation_id == conversation_id, InferenceLog.success.is_(True))
            .order_by(InferenceLog.id.desc()).limit(4).all())
    history=[]; remaining=6000
    for row in rows:
        question=row.prompt[:2048]
        answer=row.response[:max(0,remaining-len(question))]
        if not answer or len(question)+len(answer)>remaining: break
        history[0:0]=[{"role":"user","content":question},{"role":"assistant","content":answer}]
        remaining-=len(question)+len(answer)
    return history


@router.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """
    Generate response for a coding prompt.
    Args:
        request: GenerateRequest with prompt and max_new_tokens
        db     : database session
    Returns:
        GenerateResponse with response, latency_ms, success
    """

    conversation_id=request.conversation_id or uuid4().hex
    history=conversation_history(db,user.id,conversation_id)
    result = generate_response(prompt=request.prompt,max_new_tokens=request.max_new_tokens,
                               **({"history":history} if history else {}))

    # Log to database
    log_inference(
        db=db,
        user_id=user.id,
        conversation_id=conversation_id,
        prompt=request.prompt,
        response=result["response"],
        latency_ms=result["latency_ms"],
        success=result["success"]
    )

    return GenerateResponse(
        response=result["response"],
        latency_ms=result["latency_ms"],
        success=result["success"]
    )


@router.post("/generate/stream")
def generate_stream(request: GenerateRequest, user: User = Depends(current_user)):
    """Stream generated text to the frontend using server-sent events."""
    conversation_id=request.conversation_id or uuid4().hex
    def event_stream():
        started_at = time.time()
        chunks = []
        db = SessionLocal()
        owner_id = user.id
        try:
            history=conversation_history(db,owner_id,conversation_id)
            for text_chunk in stream_generate_response(
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                **({"history":history} if history else {}),
            ):
                chunks.append(text_chunk)
                yield f"data: {json.dumps({'token': text_chunk})}\n\n"

            full_response = "".join(chunks)
            log_inference(
                db=db,
                user_id=owner_id,
                conversation_id=conversation_id,
                prompt=request.prompt,
                response=full_response,
                latency_ms=(time.time() - started_at) * 1000,
                success=True,
            )
            yield "data: [DONE]\n\n"
        except Exception as exc:
            log_inference(
                db=db,
                user_id=owner_id,
                conversation_id=conversation_id,
                prompt=request.prompt,
                response=f"Error: {exc}",
                latency_ms=(time.time() - started_at) * 1000,
                success=False,
            )
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            db.close()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/logs", response_model=LogsResponse)
def get_logs(limit: int = Query(default=50, ge=1, le=100), offset: int = Query(default=0, ge=0),
             search: str = Query(default="", max_length=500), period: Literal["all", "today", "week", "month", "starred"] = "all",
             sort: Literal["newest", "oldest"] = "newest", conversation_id: str | None = Query(default=None, max_length=40), db: Session = Depends(get_db), user: User = Depends(current_user)):
    """
    Retrieve recent inference logs.
    Args:
        limit: number of logs per page (default 50, maximum 100)
        offset: number of logs to skip for pagination
        db   : database session
    Returns:
        LogsResponse with list of logs and total count
    """
    base=db.query(InferenceLog).filter(InferenceLog.user_id==user.id)
    query=base
    if search.strip():
        term = "%" + search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        query=query.filter(or_(InferenceLog.prompt.ilike(term,escape="\\"),InferenceLog.response.ilike(term,escape="\\")))
    now=datetime.utcnow()
    dates={"today":now.replace(hour=0,minute=0,second=0,microsecond=0),
           "week":now-timedelta(days=7),"month":now-timedelta(days=30)}
    if period=="starred":query=query.filter(InferenceLog.starred.is_(True))
    elif period in dates:query=query.filter(InferenceLog.timestamp>=dates[period])
    # Group before pagination; matching any turn includes the entire conversation.
    key=func.coalesce(InferenceLog.conversation_id,func.printf("legacy-%d",InferenceLog.id))
    if conversation_id is not None:
        query = query.filter(key == conversation_id)
    latest=func.max(InferenceLog.timestamp)
    matching=query.with_entities(key.label("conversation_key"),latest.label("latest")).group_by(key)
    total=matching.count()
    page=matching.order_by(latest.desc() if sort=="newest" else latest.asc(),key).offset(offset).limit(limit).all()
    keys=[row.conversation_key for row in page]
    grouped={k:[] for k in keys}
    if keys:
        for log in base.filter(key.in_(keys)).order_by(InferenceLog.id.asc()).all():
            grouped[log.conversation_id or f"legacy-{log.id}"].append(log)
    logs=[]
    for k in keys:
        turns=grouped[k]
        first,last=turns[0],turns[-1]
        logs.append(LogEntry(id=first.id,prompt=first.prompt,response=first.response,
                     latency_ms=sum(t.latency_ms for t in turns),timestamp=last.timestamp,
                     success=last.success,starred=any(t.starred for t in turns),
                     conversation_id=k,messages=[TurnEntry.model_validate(t) for t in turns],message_count=2*len(turns)))
    def count(q):return q.with_entities(key).distinct().count()
    counts={"all":count(base),"starred":count(base.filter(InferenceLog.starred.is_(True)))}
    counts.update({name:count(base.filter(InferenceLog.timestamp>=since)) for name,since in dates.items()})
    return LogsResponse(logs=logs,total=total,counts=counts)


class StarRequest(BaseModel):
    starred: bool


@router.patch("/logs/{log_id}/star")
def star_log(log_id: int, data: StarRequest, db: Session = Depends(get_db), user: User = Depends(current_user)):
    record = db.query(InferenceLog).filter(InferenceLog.id == log_id, InferenceLog.user_id == user.id).first()
    if record is None:
        raise HTTPException(404, "Response not found")
    if record.conversation_id:
        db.query(InferenceLog).filter(InferenceLog.user_id==user.id,InferenceLog.conversation_id==record.conversation_id).update({"starred":data.starred})
    else:record.starred=data.starred
    db.commit()
    return {"id": record.id, "starred": record.starred}
