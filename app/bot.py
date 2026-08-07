#last code new chat claude by you 
import time
import subprocess
import signal
import os
import threading
from playwright.sync_api import sync_playwright

CHROME_PROFILE = "/home/user/meet-bot-profile"

# ─── Recording setup ──────────────────────────────────────────────────────────
HOME_DIR = os.path.expanduser("~")
RECORDINGS_DIR = os.path.join(HOME_DIR, "meeting_recordings")
os.makedirs(RECORDINGS_DIR, exist_ok=True)

# Maps meeting_id → subprocess.Popen (ffmpeg process)
_recording_processes: dict[int, subprocess.Popen] = {}
_registry_lock = threading.Lock()

# Maps meeting_id → threading.Event (set this to signal bot to leave)
_stop_flags: dict[int, threading.Event] = {}
_stop_flags_lock = threading.Lock()

# Maps meeting_id → list of participant names scraped from Meet UI
_meeting_participants: dict[int, list] = {}
_participants_lock = threading.Lock()

# Maps meeting_id → list of active speaker timeline events
_speaker_timeline: dict[int, list] = {}
_timeline_lock = threading.Lock()

# Maps meeting_id → stable participant_id -> display name mapping
_participant_name_map: dict[int, dict] = {}
_participant_name_map_lock = threading.Lock()


# ─── Recording helpers ────────────────────────────────────────────────────────

def start_audio_recording(meeting_id: int) -> str | None:
    file_path = os.path.join(RECORDINGS_DIR, f"meeting_{meeting_id}.wav")
    pulse_source = os.environ.get("PULSE_RECORD_SOURCE", "default.monitor")

    cmd = [
        "ffmpeg", "-y",
        "-f", "pulse",
        "-i", pulse_source,
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        file_path,
    ]

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        with _registry_lock:
            _recording_processes[meeting_id] = proc
        print(f"[recording] Started ffmpeg pid={proc.pid} → {file_path}")
        return file_path
    except Exception as exc:
        print(f"[recording] Failed to start ffmpeg: {exc}")
        return None


def stop_audio_recording(meeting_id: int) -> bool:
    with _registry_lock:
        proc = _recording_processes.pop(meeting_id, None)

    if proc is None:
        print(f"[recording] No active recording for meeting_id={meeting_id}")
        return False

    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
        print(f"[recording] Stopped ffmpeg pid={proc.pid} for meeting_id={meeting_id}")
        return True
    except subprocess.TimeoutExpired:
        proc.kill()
        print(f"[recording] ffmpeg pid={proc.pid} force-killed")
        return True
    except Exception as exc:
        print(f"[recording] Error stopping ffmpeg: {exc}")
        return False


def leave_meet_bot(meeting_id: int) -> bool:
    with _stop_flags_lock:
        flag = _stop_flags.get(meeting_id)

    if flag is None:
        print(f"[bot] No active stop flag for meeting_id={meeting_id}")
        return False

    flag.set()
    print(f"[bot] Stop signal sent for meeting_id={meeting_id}")
    return True


# ─── Kill existing Chrome (safe) ──────────────────────────────────────────────

def kill_chrome_profile():
    try:
        subprocess.run(["pkill", "-f", CHROME_PROFILE], check=False)
        print(f"Killed Chrome processes using profile: {CHROME_PROFILE}")
        time.sleep(2)
    except Exception as e:
        print("Error killing Chrome:", e)


# ─── Participant scraping ──────────────────────────────────────────────────────

def scrape_participants_from_page(page) -> list:
    """
    Scrape real participant names directly from Google Meet DOM.
    Called while bot is still in the meeting.
    """
    names = []

    SKIP_WORDS = [
        "admit", "deny", "mute", "pin", "remove", "message", "more",
        "host", "present", "reframe", "background", "effect", "visual",
        "option", "settings", "audio", "video", "camera", "keyboard",
        "arrow", "others", "might", "still", "see", "your", "full",
        "frame_person", "more_vert", "videocam", "mic", "call_end",
        "ai bot", "bot","show in a tile"
    ]

    def is_valid_name(text: str) -> bool:
        text = text.strip()
        if not text or len(text) < 2 or len(text) > 60:
            return False
        if "\n" in text:
            return False
        text_lower = text.lower()
        if any(w in text_lower for w in SKIP_WORDS):
            return False
        if "_" in text:
            return False
        if text.isdigit():
            return False
        return True

    try:
        # Open participants panel
        panel_candidates = [
            page.locator("button[aria-label='People']"),
            page.locator("button[aria-label='Show everyone']"),
            page.locator("button[data-tooltip='People']"),
            page.locator("[data-panel-id='participants']"),
        ]
        for btn in panel_candidates:
            try:
                if btn.first.is_visible(timeout=2000):
                    btn.first.click()
                    print("[participants] Opened participants panel")
                    time.sleep(1)
                    break
            except Exception:
                continue

        # Try selectors in order — best ones first
        selectors = [
            "[data-participant-id] [data-self-name]",
            "[data-requested-participant-id] span",
            "div[role='listitem'] span[jsname]",
            ".cxdMu",
            ".KV1GEc",
            ".zWGUib",
            ".KF4T6b",
        ]

        for selector in selectors:
            try:
                elements = page.locator(selector).all()
                found = []
                for el in elements:
                    raw = el.inner_text().strip()
                    name = raw.split("\n")[0].strip()
                    if is_valid_name(name) and name not in found:
                        found.append(name)
                if found:
                    print(f"[participants] Scraped via '{selector}': {found}")
                    names = found
                    break
            except Exception:
                continue

    except Exception as e:
        print(f"[participants] Scrape error: {e}")

    print(f"[participants] Final scraped names: {names}")
    return names


def snapshot_participant_name_map(page) -> dict:
    """
    Capture the current Meet participant map from the page context.
    Expected shape: {participant_id: display_name, ...}
    """
    try:
        participant_map = page.evaluate(
            "() => window.participantMap ? JSON.parse(JSON.stringify(window.participantMap)) : {}"
        )
        if isinstance(participant_map, dict):
            cleaned = {}
            for participant_id, name in participant_map.items():
                if participant_id and name:
                    cleaned[str(participant_id)] = str(name).strip()
            return cleaned
    except Exception as exc:
        print(f"[participants] Failed to snapshot participant map: {exc}")
    return {}


# ─── Active speaker tracker ───────────────────────────────────────────────────

# ─── Transcription helpers ────────────────────────────────────────────────────

def _trigger_transcription(meeting_id: int, file_path: str, meeting_obj):
    """
    Auto-triggered after recording stops.
    Checks duration — if < 2 min, saves too_short. Else starts background transcription.
    Covers BOTH scenarios: host removes bot AND frontend stop-recording call.
    """
    from app.database import SessionLocal
    from app import crud
    from app.transcriber import get_audio_duration

    try:
        duration = get_audio_duration(file_path)
        print(f"[transcription] Duration check: {duration:.1f}s for meeting_id={meeting_id}")

        # ── Too short ─────────────────────────────────────────────────────
        # if duration < 120:
        #     print(f"[transcription] Skipping — only {int(duration)}s for meeting_id={meeting_id}")
        #     db_t = SessionLocal()
        #     try:
        #         crud.create_transcript(db_t, meeting_id)
        #         crud.update_transcript_result(db_t, meeting_id, {
        #             "error": "too_short",
        #             "message": f"Not able to transcript as only less than 2 minutes bot were present in meeting (actual: {int(duration)}s)",
        #             "duration_seconds": int(duration)
        #         })
        #     finally:
        #         db_t.close()
        #     with _participants_lock:
        #         _meeting_participants.pop(meeting_id, None)
        #     with _timeline_lock:
        #         _speaker_timeline.pop(meeting_id, None)
        #     return
        # ?? Too short ?????????????????????????????????????????????????????
        if duration < 30:
            print(f"[transcription] Skipping — only {int(duration)}s for meeting_id={meeting_id}")

            # Delete the audio file from disk
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"[transcription] Deleted short audio file: {file_path}")
            except Exception as e:
                print(f"[transcription] Could not delete short audio file: {e}")

            db_t = SessionLocal()
            try:
                # Clear file_path from recording row since file is deleted
                from app.models import Recording
                recording = db_t.query(Recording).filter(Recording.meeting_id == meeting_id).first()
                if recording:
                    recording.file_path = None
                    db_t.commit()

                crud.create_transcript(db_t, meeting_id)
                crud.update_transcript_result(db_t, meeting_id, {
                    "error": "too_short",
                    "message": f"Not able to transcript as only less than 2 minutes bot were present in meeting (actual: {int(duration)}s)",
                    "duration_seconds": int(duration)
                })
            finally:
                db_t.close()
            with _participants_lock:
                _meeting_participants.pop(meeting_id, None)
            with _timeline_lock:
                _speaker_timeline.pop(meeting_id, None)
            return
        # ── Get scraped participant names ─────────────────────────────────
        with _participants_lock:
            participants = _meeting_participants.pop(meeting_id, [])
        print(f"[transcription] Participants from Meet UI scrape: {participants}")

        with _participant_name_map_lock:
            participant_name_map = _participant_name_map.pop(meeting_id, {})
        print(f"[transcription] Participant ID map entries: {len(participant_name_map)}")

        # ── Get active speaker timeline ────────────────────────────────────
        with _timeline_lock:
            speaker_timeline = _speaker_timeline.pop(meeting_id, [])
        print(f"[transcription] Speaker timeline events: {len(speaker_timeline)}")
        if not speaker_timeline:
            print(
                "[transcription] WARNING: speaker timeline is empty. "
                "The bot did not observe active-speaker changes, so transcript speaker mapping will fall back."
            )

        # ── Fallback to calendar API if scraping got nothing ──────────────
        if not participants:
            print(f"[transcription] Scrape empty, trying calendar API...")
            from app.models import User
            db_p = SessionLocal()
            try:
                user = db_p.query(User).filter(User.id == meeting_obj.user_id).first()
                if user and user.access_token:
                    from app.routes import fetch_meeting_participants
                    participants = fetch_meeting_participants(user.access_token, meeting_obj.meet_link)
                    print(f"[transcription] Participants from calendar: {participants}")
            finally:
                db_p.close()

        # ── Create transcript row as pending ──────────────────────────────
        db_t = SessionLocal()
        try:
            crud.create_transcript(db_t, meeting_id)
        finally:
            db_t.close()

        # ── Start background thread ───────────────────────────────────────
        t = threading.Thread(
            target=_run_transcription_background,
            args=(meeting_id, file_path, participants, speaker_timeline, participant_name_map),
            daemon=True
        )
        t.start()
        print(f"[transcription] Background thread started for meeting_id={meeting_id}")

    except Exception as e:
        print(f"[transcription] Error triggering for meeting_id={meeting_id}: {e}")


def _run_transcription_background(
    meeting_id: int,
    file_path: str,
    participants: list,
    speaker_timeline: list = None,
    participant_name_map: dict | None = None,
):
    """Daemon thread — runs transcription and saves result to DB."""
    from app.database import SessionLocal
    from app import crud
    from app.transcriber import transcribe_with_diarization

    db = SessionLocal()
    try:
        transcript = crud.get_transcript_by_meeting(db, meeting_id)
        if transcript:
            transcript.status = "processing"
            db.commit()

        print(f"[transcription] Running for meeting_id={meeting_id}")
        print(f"[transcription] Participants: {participants}")
        print(f"[transcription] Timeline events: {len(speaker_timeline or [])}")

        result = transcribe_with_diarization(
            file_path,
            participants,
            speaker_timeline,
            participant_name_map or {},
        )
        crud.update_transcript_result(db, meeting_id, result)
        print(f"[transcription] Completed for meeting_id={meeting_id}")

    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"[transcription] FAILED for meeting_id={meeting_id}:\n{error_detail}")
        crud.update_transcript_result(db, meeting_id, {"error": str(e)})
    finally:
        db.close()


# ─── Main bot function ────────────────────────────────────────────────────────

def join_meet_bot(meet_link: str, meeting_id: int):
    from app.database import SessionLocal
    from app import crud

    kill_chrome_profile()

    context = None

    try:
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                user_data_dir=CHROME_PROFILE,
                channel="chrome",
                headless=False,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--start-maximized",
                    "--ozone-platform=x11"
                ],
                no_viewport=True
            )

            page = context.new_page()

            print(f"Opening meeting: {meet_link}")
            page.goto(meet_link, wait_until="domcontentloaded")
            page.wait_for_load_state("networkidle")
            time.sleep(5)

            print("Page title:", page.title())
            print("Current URL:", page.url)

            try:
                print("VISIBLE BUTTONS:", page.locator("button").all_inner_texts())
            except:
                pass

            # ─── Turn off Mic + Camera ────────────────────────────────────
            try:
                controls = page.locator("div.VYBDae-Bz112c-RLmnJb").all()
                if len(controls) >= 1:
                    controls[0].click()
                    print("Mic turned off")
                if len(controls) >= 2:
                    controls[1].click()
                    print("Camera turned off")
            except Exception as e:
                print("Mic/Camera controls not found:", e)

            time.sleep(2)

            # ─── Join button ──────────────────────────────────────────────
            joined = False
            join_candidates = [
                page.locator("button:has-text('Ask to join')"),
                page.locator("button:has-text('Join now')"),
                page.locator("button:has-text('Request to join')"),
                page.locator("button:has-text('Knock')"),
                page.locator("span.UywwFc-RLmnJb").locator(".."),
            ]

            for btn in join_candidates:
                try:
                    if btn.first.is_visible():
                        btn.first.click()
                        print("Clicked join button")
                        joined = True
                        break
                except:
                    continue

            if joined:
                print(f"Bot requested to join meeting_id={meeting_id}")
            else:
                print("Join button not found")

            # ─── Register stop flag ───────────────────────────────────────
            stop_flag = threading.Event()
            with _stop_flags_lock:
                _stop_flags[meeting_id] = stop_flag

            # ─── Lobby wait loop ──────────────────────────────────────────
            lobby_texts = [
                "please wait until a meeting host brings you into the call",
                "waiting to be admitted",
                "your request to join has been sent",
                "ask to join",
                "waiting in lobby",
            ]

            denied_texts = [
                "you weren't let in",
                "you were not let in",
                "your request to join was denied",
                "the host didn't let you in",
                "host didn't let you in",
                "wasn't let into the meeting",
                "not let into the meeting",
                "you can't join this call",
                "you cannot join this call",
                "denied",
                "no one can join a meeting unless invited",
                "returning to home screen"
            ]

            print(f"[bot] Checking lobby state for meeting_id={meeting_id}...")
            lobby_wait_max = 120
            lobby_elapsed = 0
            in_lobby = True
            denied = False

            while lobby_elapsed < lobby_wait_max:
                if stop_flag.is_set():
                    print(f"[bot] Stop requested while in lobby for meeting_id={meeting_id}")
                    return

                try:
                    body_text = page.locator("body").inner_text().lower()

                    if lobby_elapsed % 10 == 0:
                        print(f"[bot] Page body snapshot ({lobby_elapsed}s): {body_text[:300]}")

                    if any(t in body_text for t in denied_texts):
                        print(f"[bot] DENIED by host for meeting_id={meeting_id} | matched text in: {body_text[:200]}")
                        denied = True
                        break

                    if any(t in body_text for t in lobby_texts):
                        if lobby_elapsed % 10 == 0:
                            print(f"[bot] Still in lobby... ({lobby_elapsed}s elapsed)")
                        time.sleep(2)
                        lobby_elapsed += 2

                    elif len(body_text.strip()) < 50:
                        print(f"[bot] Page body too short ({len(body_text.strip())} chars), waiting...")
                        time.sleep(2)
                        lobby_elapsed += 2

                    else:
                        in_lobby = False
                        print(f"[bot] Bot admitted to meeting after {lobby_elapsed}s")
                        break

                except Exception:
                    time.sleep(2)
                    lobby_elapsed += 2

            # ── Handle denial ─────────────────────────────────────────────
            if denied:
                print(f"[bot] Marking meeting as not_admitted for meeting_id={meeting_id}")
                db_denied = SessionLocal()
                try:
                    crud.mark_meeting_not_admitted(db_denied, meeting_id)
                finally:
                    db_denied.close()
                return

            # ── Handle timeout ────────────────────────────────────────────
            if in_lobby:
                print(f"[bot] Timeout — never admitted for meeting_id={meeting_id}")
                db_timeout = SessionLocal()
                try:
                    crud.mark_meeting_not_admitted(db_timeout, meeting_id)
                finally:
                    db_timeout.close()
                return

            # ─── Mark meeting as LIVE ─────────────────────────────────────
            db_live = SessionLocal()
            try:
                crud.mark_meeting_live(db_live, meeting_id)
                print(f"[bot] Meeting status set to 'live' for meeting_id={meeting_id}")
            finally:
                db_live.close()

            # ─── Start recording ──────────────────────────────────────────
            file_path = start_audio_recording(meeting_id)

            db = SessionLocal()
            try:
                if file_path:
                    crud.create_recording(db, meeting_id=meeting_id, file_path=file_path)
                    print(f"[recording] DB row created for meeting_id={meeting_id}")
                else:
                    from app.models import Recording
                    from datetime import datetime, timezone
                    rec = Recording(
                        meeting_id=meeting_id,
                        file_path=None,
                        status="error",
                        stopped_at=datetime.now(timezone.utc),
                    )
                    db.add(rec)
                    db.commit()
            finally:
                db.close()

            # ─── Scrape participants once admitted ────────────────────────
            time.sleep(3)
            scraped = scrape_participants_from_page(page)
            with _participants_lock:
                _meeting_participants[meeting_id] = scraped
            print(f"[participants] Stored for meeting_id={meeting_id}: {scraped}")

            participant_name_map = snapshot_participant_name_map(page)
            if participant_name_map:
                with _participant_name_map_lock:
                    _participant_name_map[meeting_id] = participant_name_map
                print(f"[participants] Stored ID map for meeting_id={meeting_id}: {participant_name_map}")

            # ─── Start active speaker tracker setup ───────────────────────
            recording_start_time = time.time()
            print(f"[speaker-track] Started inline for meeting_id={meeting_id}")
            
            current_speaker = None
            current_speaker_id = None
            current_start = 0.0
            SKIP_NAMES = {"ai bot", "bot", ""}
            
            def handle_speaker_event(speaker_id, name):
                nonlocal current_speaker, current_speaker_id, current_start
                elapsed = time.time() - recording_start_time
                speaker_id = str(speaker_id).strip() if speaker_id else None
                if name:
                    name = name.strip()
                    if name.lower() in SKIP_NAMES:
                        name = None

                if speaker_id != current_speaker_id or name != current_speaker:
                    if current_speaker:
                        with _timeline_lock:
                            _speaker_timeline[meeting_id].append({
                                "start": current_start,
                                "end": elapsed,
                                "speaker_id": current_speaker_id,
                                "name": current_speaker
                            })
                        print(
                            f"[speaker-track] {current_speaker_id} / {current_speaker}: "
                            f"{current_start:.1f}s → {elapsed:.1f}s"
                        )
                    
                    current_speaker = name
                    current_speaker_id = speaker_id
                    current_start = elapsed

            page.expose_function("onSpeakerEvent", handle_speaker_event)

            js_script = """
            () => {
                window.participantMap = {};
                window.currentSpeakerId = null;
                window.currentSpeakerName = null;
                window.tileBaselineStyles = {};
                window.tileSpeakerScores = {};

                const STYLE_PROPS = [
                    'boxShadow',
                    'outline',
                    'outlineColor',
                    'outlineWidth',
                    'outlineStyle',
                    'borderColor',
                    'borderWidth',
                    'borderStyle',
                    'filter',
                    'transform',
                    'backgroundColor'
                ];
                const SPEAKER_SCORE_THRESHOLD = 2;
                let baselineReady = false;
                let lastSpeakerChangeAt = 0;
                let lastMutedCycles = 0;

                function updateParticipantMap() {
                    document.querySelectorAll('[data-participant-id]').forEach(el => {
                        const id = el.getAttribute('data-participant-id');
                        let name = null;
                        
                        const nameEl = el.querySelector('[data-self-name]');
                        if(nameEl) name = nameEl.textContent;
                        
                        if(!name) {
                            const listitem = el.closest('[role="listitem"]');
                            if(listitem) name = listitem.getAttribute('aria-label');
                        }
                        
                        if(!name) name = el.innerText.split('\\n')[0].trim();
                        
                        if(name && name.length > 1) {
                            window.participantMap[id] = name;
                        }
                    });
                }

                function getTileRoot(el) {
                    if (!el) return null;
                    if (el.matches && el.matches('[data-participant-id]')) return el;
                    if (el.closest) {
                        const root = el.closest('[data-participant-id]');
                        if (root) return root;
                    }
                    return el;
                }

                function collectTiles() {
                    const seen = new Map();
                    document.querySelectorAll('[data-participant-id]').forEach(el => {
                        const root = getTileRoot(el);
                        const id = root && root.getAttribute ? root.getAttribute('data-participant-id') : null;
                        if (id && !seen.has(id)) {
                            seen.set(id, root);
                        }
                    });
                    return Array.from(seen.entries()).map(([id, el]) => ({ id, el }));
                }

                function resolveSpeaker(el) {
                    const root = getTileRoot(el);
                    const id = root && root.getAttribute ? root.getAttribute('data-participant-id') : null;
                    const name = (id && window.participantMap[id]) || (root && root.innerText ? root.innerText.split('\\n')[0].trim() : '');
                    return { id, name };
                }

                function captureStyle(el) {
                    const s = window.getComputedStyle(el);
                    const snapshot = {};
                    STYLE_PROPS.forEach(prop => {
                        snapshot[prop] = s[prop];
                    });
                    return snapshot;
                }

                function styleDiffScore(base, current) {
                    if (!base || !current) return 0;
                    let score = 0;
                    STYLE_PROPS.forEach(prop => {
                        if ((base[prop] || '') !== (current[prop] || '')) {
                            score += 1;
                        }
                    });
                    return score;
                }

                function ensureBaseline() {
                    const tiles = collectTiles();
                    if (!tiles.length) return false;

                    let changed = false;
                    tiles.forEach(({ id, el }) => {
                        if (!window.tileBaselineStyles[id] && el) {
                            window.tileBaselineStyles[id] = captureStyle(el);
                            changed = true;
                        }
                    });

                    if (Object.keys(window.tileBaselineStyles).length) {
                        baselineReady = true;
                    }
                    return changed;
                }

                function findActiveSpeaker() {
                    const tiles = collectTiles();
                    let best = null;

                    tiles.forEach(({ id, el }) => {
                        if (!id || !el) return;
                        const currentStyle = captureStyle(el);
                        const baseStyle = window.tileBaselineStyles[id] || currentStyle;
                        const score = styleDiffScore(baseStyle, currentStyle);
                        window.tileSpeakerScores[id] = score;

                        if (!best || score > best.score) {
                            best = {
                                id,
                                name: resolveSpeaker(el).name,
                                score
                            };
                        }
                    });

                    if (!best || best.score < SPEAKER_SCORE_THRESHOLD) {
                        return null;
                    }

                    return best;
                }

                const observer = new MutationObserver(() => {
                    updateParticipantMap();
                    ensureBaseline();

                    const active = findActiveSpeaker();
                    if (active) {
                        lastMutedCycles = 0;
                        if (active.id !== window.currentSpeakerId || active.name !== window.currentSpeakerName) {
                            window.currentSpeakerId = active.id;
                            window.currentSpeakerName = active.name;
                            lastSpeakerChangeAt = Date.now();
                            window.onSpeakerEvent(active.id, active.name);
                        }
                    }
                });

                observer.observe(document.body, { 
                    attributes: true, 
                    childList: true, 
                    subtree: true,
                    attributeFilter: ['class', 'style', 'aria-label']
                });
                
                setInterval(() => {
                    updateParticipantMap();
                    ensureBaseline();

                    const active = findActiveSpeaker();
                    if (active) {
                        lastMutedCycles = 0;
                        if (active.id !== window.currentSpeakerId || active.name !== window.currentSpeakerName) {
                            window.currentSpeakerId = active.id;
                            window.currentSpeakerName = active.name;
                            lastSpeakerChangeAt = Date.now();
                            window.onSpeakerEvent(active.id, active.name);
                        }
                    } else {
                        lastMutedCycles += 1;
                        if (lastMutedCycles >= 4 && (window.currentSpeakerId || window.currentSpeakerName)) {
                            window.currentSpeakerId = null;
                            window.currentSpeakerName = null;
                            window.onSpeakerEvent(null, null);
                        }
                    }
                }, 500);
            }
            """
            page.evaluate(js_script)
            
            with _timeline_lock:
                _speaker_timeline[meeting_id] = []
                
            # ─── Stay in meeting ──────────────────────────────────────────
            max_seconds = 300
            last_rescrap_time = recording_start_time
            last_check_removed_time = recording_start_time
            
            removed_texts = [
                "you've been removed",
                "you have been removed",
                "removed from the meeting",
                "left the meeting",
                "you left the meeting",
                "return to home screen",
                "rejoin"
            ]

            while True:
                current_time = time.time()
                elapsed = current_time - recording_start_time
                
                if elapsed >= max_seconds:
                    break

                # ── Re-scrape every 60s to catch late joiners ─────────────
                if current_time - last_rescrap_time >= 60:
                    updated = scrape_participants_from_page(page)
                    if updated:
                        with _participants_lock:
                            existing = _meeting_participants.get(meeting_id, [])
                            merged_names = list(dict.fromkeys(existing + updated))
                            _meeting_participants[meeting_id] = merged_names
                        print(f"[participants] Updated for meeting_id={meeting_id}: {merged_names}")

                    participant_name_map = snapshot_participant_name_map(page)
                    if participant_name_map:
                        with _participant_name_map_lock:
                            existing_map = _participant_name_map.get(meeting_id, {})
                            _participant_name_map[meeting_id] = {**existing_map, **participant_name_map}
                        print(f"[participants] Updated ID map for meeting_id={meeting_id}: {participant_name_map}")

                    last_rescrap_time = current_time

                # ── Track Active Speaker ──────────────────────────────────
                # Active speaker tracking is now handled by the injected MutationObserver JavaScript.
                # Sleeping to prevent high CPU usage in this while True loop.
                time.sleep(0.1)

                # ── Stop signal from /stop-recording API ──────────────────
                if stop_flag.is_set():
                    print(f"[bot] Stop signal received, leaving meeting_id={meeting_id}")
                    # Save final speaker segment
                    if current_speaker:
                        with _timeline_lock:
                            _speaker_timeline[meeting_id].append({
                                "start": current_start,
                                "end": elapsed,
                                "speaker_id": current_speaker_id,
                                "name": current_speaker
                            })

                    db_proc = SessionLocal()
                    try:
                        crud.mark_meeting_processing(db_proc, meeting_id)
                        print(f"[bot] Meeting status set to 'processing' for meeting_id={meeting_id}")
                    finally:
                        db_proc.close()

                    try:
                        leave_candidates = [
                            page.locator("button[aria-label='Leave call']"),
                            page.locator("button[aria-label='Leave meeting']"),
                            page.locator("button[data-tooltip='Leave call']"),
                            page.locator("[data-panel-id='hangup']"),
                        ]
                        left = False
                        for btn in leave_candidates:
                            try:
                                if btn.first.is_visible(timeout=2000):
                                    btn.first.click()
                                    print(f"[bot] Clicked leave button for meeting_id={meeting_id}")
                                    time.sleep(2)
                                    left = True
                                    break
                            except Exception:
                                continue

                        if not left:
                            page.goto("about:blank")
                            print(f"[bot] Navigated away for meeting_id={meeting_id}")

                    except Exception as e:
                        print(f"[bot] Error during leave: {e}")

                    break

                # ── Check if bot was removed by host (every 5s) ───────────
                if current_time - last_check_removed_time >= 5:
                    try:
                        page_text = page.locator("body").inner_text().lower()
                        if any(text in page_text for text in removed_texts):
                            print(f"Bot removed/left meeting_id={meeting_id}")
                            
                            # Save final speaker segment
                            if current_speaker:
                                with _timeline_lock:
                                    _speaker_timeline[meeting_id].append({
                                        "start": current_start,
                                        "end": elapsed,
                                        "speaker_id": current_speaker_id,
                                        "name": current_speaker
                                    })

                            db_proc2 = SessionLocal()
                            try:
                                crud.mark_meeting_processing(db_proc2, meeting_id)
                                print(f"[bot] Meeting status set to 'processing' for meeting_id={meeting_id}")
                            finally:
                                db_proc2.close()

                            break
                    except Exception:
                        pass
                    last_check_removed_time = current_time

            final_participant_map = snapshot_participant_name_map(page)
            if final_participant_map:
                with _participant_name_map_lock:
                    existing_map = _participant_name_map.get(meeting_id, {})
                    _participant_name_map[meeting_id] = {**existing_map, **final_participant_map}

    except Exception as e:
        print("Bot execution error:", e)
        try:
            from app.database import SessionLocal
            from app import crud
            db_err = SessionLocal()
            crud.mark_meeting_processing(db_err, meeting_id)
            db_err.close()
        except Exception:
            pass

    finally:
        # ─── Unregister stop flag ─────────────────────────────────────────
        with _stop_flags_lock:
            _stop_flags.pop(meeting_id, None)

        # ─── Auto-stop recording on exit ──────────────────────────────────
        from app.database import SessionLocal
        from app import crud
        from app.models import Meeting as MeetingModel

        db2 = SessionLocal()
        try:
            meeting_obj = db2.query(MeetingModel).filter_by(id=meeting_id).first()
            current_status = meeting_obj.status if meeting_obj else None

            TERMINAL_STATUSES = {"not_admitted"}

            if current_status in TERMINAL_STATUSES:
                print(f"[bot] Skipping finally update — status already '{current_status}' for meeting_id={meeting_id}")
                with _participants_lock:
                    _meeting_participants.pop(meeting_id, None)
                with _timeline_lock:
                    _speaker_timeline.pop(meeting_id, None)

            elif meeting_id in _recording_processes:
                stopped = stop_audio_recording(meeting_id)
                if stopped:
                    recording = crud.mark_recording_stopped(db2, meeting_id)
                    print(f"[recording] Auto-stopped and meeting completed for meeting_id={meeting_id}")
                    if recording and recording.file_path:
                        _trigger_transcription(meeting_id, recording.file_path, meeting_obj)
                    else:
                        with _participants_lock:
                            _meeting_participants.pop(meeting_id, None)
                        with _timeline_lock:
                            _speaker_timeline.pop(meeting_id, None)
                else:
                    crud.mark_meeting_completed(db2, meeting_id)
                    print(f"Meeting completed without active recording for meeting_id={meeting_id}")
                    with _participants_lock:
                        _meeting_participants.pop(meeting_id, None)
                    with _timeline_lock:
                        _speaker_timeline.pop(meeting_id, None)

            else:
                crud.mark_meeting_completed(db2, meeting_id)
                print(f"Meeting completed because bot exited for meeting_id={meeting_id}")
                with _participants_lock:
                    _meeting_participants.pop(meeting_id, None)
                with _timeline_lock:
                    _speaker_timeline.pop(meeting_id, None)

        finally:
            db2.close()

        # ─── Safe context cleanup ─────────────────────────────────────────
        try:
            if context:
                context.close()
                print("Context closed safely")
        except Exception as e:
            print("Context already closed or crashed:", e)
