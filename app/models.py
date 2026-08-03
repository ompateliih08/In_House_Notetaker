from sqlalchemy import Column, Integer, String, ForeignKey, DateTime, Date
from sqlalchemy.sql import func
from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True)
    name = Column(String)
    access_token = Column(String)
    role = Column(String, nullable=False, default="user", server_default="user")


class Meeting(Base):
    __tablename__ = "meetings"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=True)
    meet_link = Column(String)
    user_id = Column(Integer, ForeignKey("users.id"))
    status = Column(String, default="pending")
    created_at = Column(Date, server_default=func.current_date())

class Recording(Base):
    __tablename__ = "recordings"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), unique=True)
    file_path = Column(String, nullable=True)           # path on disk e.g. /tmp/recordings/meeting_1.wav
    status = Column(String, default="recording")        # recording | stopped | error
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    stopped_at = Column(DateTime(timezone=True), nullable=True)


class Transcript(Base):
    __tablename__ = "transcripts"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), unique=True)
    status = Column(String, default="pending")       # pending | processing | done | failed | too_short
    language = Column(String, nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    participants = Column(String, nullable=True)      # JSON string
    speaker_map = Column(String, nullable=True)       # JSON string
    transcript_json = Column(String, nullable=True)   # JSON string
    full_text = Column(String, nullable=True)
    error_message = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)