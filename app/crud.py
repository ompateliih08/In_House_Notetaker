from sqlalchemy.orm import Session
from app.models import User, Meeting, Recording
from datetime import datetime, timezone


# ─── User ─────────────────────────────────────────────────────────────────────

def create_or_update_user(db: Session, email, name, token):
    user = db.query(User).filter(User.email == email).first()

    if user:
        user.access_token = token
    else:
        user = User(email=email, name=name, access_token=token)
        db.add(user)

    db.commit()
    db.refresh(user)
    return user


# ─── Meeting ──────────────────────────────────────────────────────────────────

def create_meeting_record(db: Session, user_id: int, meet_link: str, title: str = None):
    meeting = Meeting(
        user_id=user_id,
        meet_link=meet_link,
        title=title
    )
    db.add(meeting)
    db.commit()
    db.refresh(meeting)
    return meeting


# ─── Recording ────────────────────────────────────────────────────────────────

def create_recording(db: Session, meeting_id: int, file_path: str):
    """Create a new Recording row when bot starts recording."""
    recording = Recording(
        meeting_id=meeting_id,
        file_path=file_path,
        status="recording",
    )
    db.add(recording)
    db.commit()
    db.refresh(recording)
    return recording


def get_recording_by_meeting(db: Session, meeting_id: int):
    """Fetch Recording row for a given meeting."""
    return db.query(Recording).filter(Recording.meeting_id == meeting_id).first()


# def mark_recording_stopped(db: Session, meeting_id: int):
#     """Set status=stopped and stamp stopped_at."""
#     recording = get_recording_by_meeting(db, meeting_id)
#     if recording:
#         recording.status = "stopped"
#         recording.stopped_at = datetime.now(timezone.utc)
#         db.commit()
#         db.refresh(recording)
#     return recording



#new changes for response and status not the claude one :

def mark_meeting_completed(db: Session, meeting_id: int):
    """Mark meeting as completed."""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting and meeting.status not in TERMINAL_MEETING_STATUSES:
        meeting.status = "processing"
        db.commit()
        db.refresh(meeting)
    return meeting

TERMINAL_MEETING_STATUSES = {"not_admitted", "abort"}

def mark_meeting_abort(db: Session, meeting_id: int):
    """Mark meeting as abort."""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()

    if meeting:
        meeting.status = "abort"
        db.commit()
        db.refresh(meeting)

    return meeting

def mark_recording_stopped(db: Session, meeting_id: int):
    """Stop recording and mark meeting completed, unless status is terminal."""
    recording = get_recording_by_meeting(db, meeting_id)
    if recording:
        recording.status = "stopped"
        recording.stopped_at = datetime.now(timezone.utc)

    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting and meeting.status not in TERMINAL_MEETING_STATUSES:
        meeting.status = "processing"

    db.commit()
    if recording:
        db.refresh(recording)
    return recording


#last for status

def mark_meeting_live(db: Session, meeting_id: int):
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting:
        meeting.status = "live"
        db.commit()
        db.refresh(meeting)
    return meeting

def mark_meeting_processing(db: Session, meeting_id: int):
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting and meeting.status not in TERMINAL_MEETING_STATUSES:
        meeting.status = "processing"
        db.commit()
        db.refresh(meeting)
    return meeting

def mark_meeting_not_admitted(db: Session, meeting_id: int):
    """Mark meeting as not_admitted when host explicitly denies the bot."""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting:
        meeting.status = "not_admitted"
        db.commit()
        db.refresh(meeting)
    return meeting

#new transcribe

import json

# ─── Transcript ───────────────────────────────────────────────────────────────

def create_transcript(db: Session, meeting_id: int):
    from app.models import Transcript
    # Avoid duplicate
    existing = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
    if existing:
        return existing
    transcript = Transcript(meeting_id=meeting_id, status="pending")
    db.add(transcript)
    db.commit()
    db.refresh(transcript)
    return transcript


def get_transcript_by_meeting(db: Session, meeting_id: int):
    from app.models import Transcript
    return db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()

def update_transcript_result(db: Session, meeting_id: int, result: dict):
    from app.models import Transcript
    from datetime import datetime, timezone
    transcript = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
    if not transcript:
        return None
    if result.get("error") == "too_short":
        transcript.status = "too_short"
        transcript.error_message = result["message"]
        transcript.duration_seconds = result.get("duration_seconds")
        # Mark meeting as completed even for too_short
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if meeting:
            meeting.status = "too_short"
    elif result.get("error"):
        transcript.status = "failed"
        transcript.error_message = str(result["error"])
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if meeting:
            meeting.status = "completed"
    else:
        transcript.status = "done"
        transcript.language = result.get("language")
        transcript.duration_seconds = result.get("duration_seconds")
        transcript.participants = json.dumps(result.get("participants", []))
        transcript.speaker_map = json.dumps(result.get("speaker_map", {}))
        transcript.transcript_json = json.dumps(result.get("transcript", []))
        transcript.full_text = result.get("full_text")
        transcript.completed_at = datetime.now(timezone.utc)
        # Mark meeting as completed when transcript is done
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if meeting:
            meeting.status = "completed"
    db.commit()
    db.refresh(transcript)
    return transcript

