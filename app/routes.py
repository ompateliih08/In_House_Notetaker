import os
import shutil
import tempfile
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
import requests
from fastapi import APIRouter, Depends, BackgroundTasks, HTTPException, status, UploadFile, File, Body
from fastapi.responses import RedirectResponse, FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from urllib.parse import quote

from app.auth import verify_token, create_access_token
from app.database import SessionLocal
from app import crud
from app.models import User, Meeting, Recording
from app.bot import join_meet_bot, stop_audio_recording
from app.schemas import MeetingCreate, RecordingResponse

router = APIRouter()

def resolve_recording_file_path(file_path: str | None) -> str | None:
    if not file_path:
        return None

    candidate_paths = [file_path]
    if file_path.endswith(".wav"):
        candidate_paths.append(file_path[:-4] + "_converted.wav")

    for candidate in candidate_paths:
        if os.path.exists(candidate):
            return candidate

    return file_path

# ─── Google config ────────────────────────────────────────────────────────────

CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")
REDIRECT_URI = os.environ.get("GOOGLE_REDIRECT_URI", "http://localhost:8000/auth/callback")

# ─── DB dependency ────────────────────────────────────────────────────────────
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ─── Auth dependency ──────────────────────────────────────────────────────────
security = HTTPBearer()

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
):
    token = credentials.credentials
    payload = verify_token(token)

    if payload is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    user_id = payload.get("user_id")
    if user_id is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token payload")

    user = db.query(User).filter(User.id == user_id).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    return user


# ─── Participant helpers ───────────────────────────────────────────────────────

def fetch_meeting_participants(access_token: str, meet_link: str) -> list:
    """Fetch participant names from Google Calendar for this meet link."""
    try:
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        time_min = (now - timedelta(days=7)).isoformat()
        time_max = (now + timedelta(days=1)).isoformat()

        stored_code = meet_link.strip("/").split("/")[-1].split("?")[0].lower()
        print(f"[participants] Looking for meet code: {stored_code}")

        cal_list_resp = requests.get(
            "https://www.googleapis.com/calendar/v3/users/me/calendarList",
            headers={"Authorization": f"Bearer {access_token}"}
        )
        calendars = cal_list_resp.json().get("items", [])
        calendar_ids = [c["id"] for c in calendars] or ["primary"]
        print(f"[participants] Searching {len(calendar_ids)} calendars")

        for cal_id in calendar_ids:
            try:
                response = requests.get(
                    f"https://www.googleapis.com/calendar/v3/calendars/{requests.utils.quote(cal_id)}/events",
                    headers={"Authorization": f"Bearer {access_token}"},
                    params={
                        "timeMin": time_min,
                        "timeMax": time_max,
                        "singleEvents": True,
                        "orderBy": "startTime",
                        "maxResults": 50,
                        "q": stored_code
                    }
                )
                events = response.json().get("items", [])

                for event in events:
                    hangout = event.get("hangoutLink", "")
                    event_code = hangout.strip("/").split("/")[-1].split("?")[0].lower()

                    if stored_code and event_code and stored_code == event_code:
                        attendees = event.get("attendees", [])
                        names = []
                        for a in attendees:
                            name = a.get("displayName") or a.get("email", "").split("@")[0]
                            if name:
                                names.append(name)
                        print(f"[participants] ✅ Found: {names}")
                        return names
            except Exception as e:
                print(f"[participants] Error searching calendar {cal_id}: {e}")
                continue

        print(f"[participants] ❌ No matching event found for: {stored_code}")
        return []

    except Exception as e:
        print(f"[participants] Error: {e}")
        return []


# ─── Login ────────────────────────────────────────────────────────────────────
@router.get("/login")
def login():
    url = (
        "https://accounts.google.com/o/oauth2/v2/auth"
        "?response_type=code"
        f"&client_id={CLIENT_ID}"
        f"&redirect_uri={REDIRECT_URI}"
        "&scope=openid email profile https://www.googleapis.com/auth/calendar"
        "&access_type=offline"
        "&prompt=consent"
    )
    return RedirectResponse(url)


# ─── OAuth Callback ───────────────────────────────────────────────────────────
@router.get("/auth/callback")
def auth_callback(code: str, db: Session = Depends(get_db)):
    token_url = "https://oauth2.googleapis.com/token"

    data = {
        "code": code,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "redirect_uri": REDIRECT_URI,
        "grant_type": "authorization_code",
    }

    token_response = requests.post(token_url, data=data)
    token_json = token_response.json()
    print("TOKEN RESPONSE:", token_json)
    access_token = token_json.get("access_token")

    if not access_token:
        return {"error": "Token not generated", "full_response": token_json}

    user_info = requests.get(
        "https://www.googleapis.com/oauth2/v1/userinfo",
        headers={"Authorization": f"Bearer {access_token}"}
    ).json()
    print("USER INFO:", user_info)

    email = user_info.get("email")
    name = user_info.get("name")

    user = crud.create_or_update_user(db, email, name, access_token)
    jwt_token = create_access_token({"user_id": user.id})
    frontend_url = "http://192.168.1.181:3001/auth/callback"

    return RedirectResponse(
        url=f"{frontend_url}?token={jwt_token}&email={quote(user.email)}&user_id={user.id}"
    )


# ─── Create Meeting ───────────────────────────────────────────────────────────
@router.post("/create-meeting")
def create_meeting(current_user: User = Depends(get_current_user)):
    access_token = current_user.access_token
    start_time = datetime.utcnow()
    end_time = start_time + timedelta(minutes=30)

    event_url = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}

    data = {
        "summary": "Instant Meeting",
        "description": "Auto-created meeting",
        "start": {"dateTime": start_time.isoformat() + "Z", "timeZone": "UTC"},
        "end": {"dateTime": end_time.isoformat() + "Z", "timeZone": "UTC"},
        "conferenceData": {
            "createRequest": {
                "requestId": str(start_time.timestamp()),
                "conferenceSolutionKey": {"type": "hangoutsMeet"}
            }
        }
    }

    response = requests.post(event_url, headers=headers, json=data, params={"conferenceDataVersion": 1})
    result = response.json()

    return {"meet_link": result.get("hangoutLink"), "full_response": result}

@router.get("/me")
def get_me(
    current_user: User = Depends(get_current_user),
):
    return {
        "success": True,
        "data": {
            "id": current_user.id,
            "email": current_user.email,
            "name": current_user.name,
            "role": current_user.role,
        },
    }
    
# ─── Add Meeting ──────────────────────────────────────────────────────────────
@router.post("/add-meeting")
def add_meeting(
    payload: MeetingCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        meeting = crud.create_meeting_record(
            db,
            user_id=current_user.id,
            meet_link=payload.meet_link,
            title=payload.title
        )
        return {
            "success": True,
            "message": "Meeting stored successfully",
            "data": {
                "meeting_id": meeting.id,
                "meet_link": meeting.meet_link,
                "title": meeting.title
            }
        }
    except Exception as e:
        return {"success": False, "message": str(e), "data": {}}


# ─── Start Bot ────────────────────────────────────────────────────────────────
@router.post("/start-bot/{meeting_id}")
def start_bot(
    meeting_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if not meeting:
            return {"success": False, "message": "Meeting not found", "data": {}}

        background_tasks.add_task(join_meet_bot, meeting.meet_link, meeting.id)
        meeting.status = "in_lobby"
        db.commit()

        return {
            "success": True,
            "message": "Bot is joining the meeting",
            "data": {"meeting_id": meeting.id}
        }
    except Exception as e:
        return {"success": False, "message": str(e), "data": {}}


# ─── Stop Recording ───────────────────────────────────────────────────────────
@router.post("/stop-recording/{meeting_id}")
def stop_recording(
    meeting_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    import traceback
    from app.bot import leave_meet_bot, stop_audio_recording

    try:
        print(f"[stop-recording] Hit for meeting_id={meeting_id} by user={current_user.id}")

        meeting = db.query(Meeting).filter(
            Meeting.id == meeting_id,
            Meeting.user_id == current_user.id
        ).first()

        if not meeting:
            return {"success": False, "message": "Meeting not found or not owned by you", "data": {}}

        recording = crud.get_recording_by_meeting(db, meeting_id)
        if not recording:
            return {"success": False, "message": "No recording found. Has the bot joined yet?", "data": {}}

        if recording.status == "stopped":
            return {"success": False, "message": "Recording already stopped.", "data": {"meeting_id": meeting_id}}

        signalled = leave_meet_bot(meeting_id)
        print(f"[stop-recording] leave_meet_bot returned: {signalled}")

        if not signalled:
            print(f"[stop-recording] Bot already exited, stopping manually")
            stop_audio_recording(meeting_id)
            crud.mark_recording_stopped(db, meeting_id)

        return {
            "success": True,
            "message": "Bot is leaving the meeting. Recording will stop within 5 seconds.",
            "data": {
                "meeting_id": meeting_id,
                "file_path": recording.file_path,
                "stopped_at": str(recording.stopped_at)
            }
        }

    except Exception as e:
        traceback.print_exc()
        return {"success": False, "message": f"Internal error: {str(e)}", "data": {}}


# ─── Recording Status ─────────────────────────────────────────────────────────
@router.get("/recording-status/{meeting_id}", response_model=RecordingResponse)
def get_recording_status(
    meeting_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    recording = crud.get_recording_by_meeting(db, meeting_id)
    if not recording:
        raise HTTPException(status_code=404, detail="No recording found for this meeting")
    return recording


# ─── List All Meetings ────────────────────────────────────────────────────────
@router.get("/list-meetings")
def list_meetings(
        page: int = 1,
        limit: int = 10,
        status: str | None = None,
        db: Session = Depends(get_db),
        current_user: User = Depends(get_current_user)
):
    if page < 1: page = 1
    if limit < 1: limit = 10

    offset = (page - 1) * limit

    # 1. Join with Recording to access its fields
    query = (
        db.query(Meeting)
        .outerjoin(Recording)
        .filter(Meeting.user_id == current_user.id)
    )

    if status:
        query = query.filter(Meeting.status == status)

    total = query.count()
    meetings = query.order_by(Meeting.id.desc()).offset(offset).limit(limit).all()

    response_data = []
    for m in meetings:
        # Check if a recording exists for this meeting
        recording = db.query(Recording).filter(Recording.meeting_id == m.id).first()

        duration_seconds = 0
        started_at = None
        stopped_at = None

        if recording and recording.started_at and recording.stopped_at:
            started_at = recording.started_at
            stopped_at = recording.stopped_at
            # Calculate duration
            duration = stopped_at - started_at
            duration_seconds = int(duration.total_seconds())

        response_data.append({
            "meeting_id": m.id,
            "title": m.title,
            "meet_link": m.meet_link,
            "status": m.status,
            "created_at": m.created_at,
            "recording_details": {
                "started_at": started_at,
                "stopped_at": stopped_at,
                "duration_seconds": duration_seconds,
                "duration_formatted": str(timedelta(seconds=duration_seconds)) if duration_seconds else "0:00:00"
            }
        })

    return {
        "success": True,
        "pagination": {
            "page": page,
            "limit": limit,
            "total": total,
            "total_pages": (total + limit - 1) // limit
        },
        "data": response_data
    }



# ─── Transcript Status ────────────────────────────────────────────────────────
@router.get("/transcript-status/{meeting_id}")
def get_transcript_status(
    meeting_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    import json

    meeting = db.query(Meeting).filter(
        Meeting.id == meeting_id,
        Meeting.user_id == current_user.id
    ).first()

    if not meeting:
        return {"success": False, "message": "Meeting not found", "data": {}}

    transcript = crud.get_transcript_by_meeting(db, meeting_id)
    recording = crud.get_recording_by_meeting(db, meeting_id)

    if not transcript:
        return {
            "success": False,
            "message": "Transcription not started yet. Bot may still be in meeting.",
            "data": {}
        }

    response_data = {
        "transcript_id": transcript.id,
        "meeting_id": meeting_id,
        "status": transcript.status,
        "language": transcript.language,
        "duration_seconds": transcript.duration_seconds,
        "error_message": transcript.error_message,
        "created_at": str(transcript.created_at),
        "completed_at": str(transcript.completed_at) if transcript.completed_at else None,
        "audio": None,
    }

    if recording and recording.file_path:
        resolved_audio_path = resolve_recording_file_path(recording.file_path)
        audio_exists = bool(resolved_audio_path and os.path.exists(resolved_audio_path))
        response_data["audio"] = {
            "recording_id": recording.id,
            "status": recording.status,
            "file_name": os.path.basename(resolved_audio_path) if resolved_audio_path else None,
            "file_path": resolved_audio_path,
            "original_file_path": recording.file_path,
            "content_type": "audio/wav",
            "available": audio_exists,
            "download_url": f"/recording-audio/{meeting_id}" if audio_exists else None,
        }

    if transcript.status == "done":
        response_data["participants"] = json.loads(transcript.participants or "[]")
        response_data["speaker_map"] = json.loads(transcript.speaker_map or "{}")
        response_data["transcript"] = json.loads(transcript.transcript_json or "[]")
        response_data["full_text"] = transcript.full_text

    return {"success": True, "data": response_data}


@router.get("/recording-audio/{meeting_id}")
def get_recording_audio(
    meeting_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    meeting = db.query(Meeting).filter(
        Meeting.id == meeting_id,
        Meeting.user_id == current_user.id
    ).first()

    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    recording = crud.get_recording_by_meeting(db, meeting_id)
    if not recording or not recording.file_path:
        raise HTTPException(status_code=404, detail="Recording not found")

    resolved_audio_path = resolve_recording_file_path(recording.file_path)

    if not resolved_audio_path or not os.path.exists(resolved_audio_path):
        raise HTTPException(status_code=404, detail="Recording file not found on disk")

    return FileResponse(
        path=resolved_audio_path,
        media_type="audio/wav",
        filename=os.path.basename(resolved_audio_path),
    )


# ─── Correct Speaker Names ────────────────────────────────────────────────────
@router.post("/correct-speaker/{meeting_id}")
def correct_speaker(
    meeting_id: int,
    payload: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Let user manually correct speaker-to-name mapping.
    Payload: {"speaker_map": {"SPEAKER_00": "Raj Shah", "SPEAKER_01": "Om Patel"}}
    Same as Fireflies 'edit speaker' feature.
    """
    import json
    from app.models import Transcript

    meeting = db.query(Meeting).filter(
        Meeting.id == meeting_id,
        Meeting.user_id == current_user.id
    ).first()

    if not meeting:
        return {"success": False, "message": "Meeting not found", "data": {}}

    transcript = crud.get_transcript_by_meeting(db, meeting_id)
    if not transcript or transcript.status != "done":
        return {"success": False, "message": "Transcript not found or not completed", "data": {}}

    new_speaker_map = payload.get("speaker_map", {})
    if not new_speaker_map:
        return {"success": False, "message": "speaker_map is required", "data": {}}

    transcript.speaker_map = json.dumps(new_speaker_map)

    transcript_data = json.loads(transcript.transcript_json or "[]")
    for turn in transcript_data:
        label = turn.get("speaker_label")
        if label and label in new_speaker_map:
            turn["speaker"] = new_speaker_map[label]

    transcript.transcript_json = json.dumps(transcript_data)
    transcript.full_text = " ".join(t["text"] for t in transcript_data)

    db.commit()

    return {
        "success": True,
        "message": "Speaker names corrected successfully",
        "data": {
            "speaker_map": new_speaker_map,
            "transcript": transcript_data
        }
    }


@router.post("/transcribe-file")
async def transcribe_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    from app.transcriber import transcribe_with_diarization

    suffix = ".mp3" if file.filename.endswith(".mp3") else ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        shutil.copyfileobj(file.file, tmp)
    finally:
        tmp.close()

    result = transcribe_with_diarization(
        file_path=tmp.name,
        participants=None,        # ← None = auto-detect speaker count
        speaker_timeline=[],
    )

    os.remove(tmp.name)

    if "error" in result:
        return {"success": False, "message": result.get("message", result["error"]), "data": {}}

    raw_map = result.get("speaker_map", {})
    normalised_map = {label: f"Speaker {i+1}" for i, label in enumerate(sorted(raw_map.keys()))}

    transcript = result.get("transcript", [])
    for turn in transcript:
        turn["speaker"] = normalised_map.get(turn.get("speaker_label", ""), turn["speaker"])

    return {
        "success": True,
        "data": {
            "status": "done",
            "language": result.get("language"),
            "duration_seconds": result.get("duration_seconds"),
            "participants": list(normalised_map.values()),
            "speaker_map": normalised_map,
            "transcript": transcript,
            "full_text": " ".join(t["text"] for t in transcript),
        }
    }

@router.post("/meeting/abort/{meeting_id}")
def abort_meeting(
    meeting_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        meeting = crud.mark_meeting_abort(db, meeting_id)

        if not meeting:
            return {
                "success": False,
                "message": "Meeting not found",
                "data": {}
            }

        return {
            "success": True,
            "message": "Meeting marked as abort",
            "data": {
                "meeting_id": meeting.id,
                "status": meeting.status
            }
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e),
            "data": {}
        }
