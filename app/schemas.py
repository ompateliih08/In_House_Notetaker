from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class UserResponse(BaseModel):
    email: str
    name: str


class MeetingCreate(BaseModel):
    meet_link: str
    title: str | None = None


class RecordingResponse(BaseModel):
    id: int
    meeting_id: int
    file_path: Optional[str]
    status: str
    started_at: Optional[datetime]
    stopped_at: Optional[datetime]

    class Config:
        from_attributes = True