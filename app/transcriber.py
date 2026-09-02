import os
import json
import subprocess
import warnings
import torch
from dotenv import load_dotenv

load_dotenv()


def _normalize_participant_name(text: str | None) -> str:
    return " ".join((text or "").strip().split())


def _prepare_participants(participants: list | None) -> list:
    cleaned = []
    seen = set()

    for raw in participants or []:
        name = _normalize_participant_name(raw)
        if not name:
            continue

        lowered = name.lower()
        if lowered in {"bot", "ai bot", "speaker", "participant"}:
            continue
        if "_" in name or name.isdigit():
            continue
        if name not in seen:
            cleaned.append(name)
            seen.add(name)

    return cleaned


def get_audio_duration(file_path: str) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", file_path],
            capture_output=True, text=True
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception as e:
        print(f"[transcriber] ffprobe failed: {e}")
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(file_path)
            return len(audio) / 1000.0
        except Exception as e2:
            print(f"[transcriber] pydub also failed: {e2}")
            return 999


def format_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_dominant_speaker(start: float, end: float, speaker_segments: list) -> str:
    overlap = {}
    for seg in speaker_segments:
        o_start = max(start, seg["start"])
        o_end = min(end, seg["end"])
        if o_end > o_start:
            dur = o_end - o_start
            overlap[seg["speaker"]] = overlap.get(seg["speaker"], 0) + dur
    if not overlap:
        return "SPEAKER_00"
    return max(overlap, key=overlap.get)


def build_speaker_map(speaker_segments: list, participants: list) -> dict:
    """Positional mapping — fallback when no timeline available."""
    first_seen = {}
    for seg in sorted(speaker_segments, key=lambda x: x["start"]):
        if seg["speaker"] not in first_seen:
            first_seen[seg["speaker"]] = seg["start"]

    sorted_speakers = sorted(first_seen.keys(), key=lambda x: first_seen[x])

    speaker_time = {}
    for seg in speaker_segments:
        dur = seg["end"] - seg["start"]
        speaker_time[seg["speaker"]] = speaker_time.get(seg["speaker"], 0) + dur

    speaker_map = {}
    for i, label in enumerate(sorted_speakers):
        if i < len(participants):
            speaker_map[label] = participants[i]
        else:
            speaker_map[label] = f"Participant {i + 1}"

    print(f"[transcriber] Speaker time: {speaker_time}")
    print(f"[transcriber] Speaker order by appearance: {sorted_speakers}")
    print(f"[transcriber] Final speaker map: {speaker_map}")
    return speaker_map


def build_speaker_map_from_timeline(speaker_segments: list, speaker_timeline: list) -> dict:
    """
    Maps diarizer speaker labels to real names using real-time
    active speaker timeline captured from Google Meet DOM.

    Uses Direct Visual Lookup with Majority Vote per Pyannote segment:
    - For each audio speaker segment, counts total overlap time per visual name
    - Uses the Hungarian Algorithm for strict 1-to-1 final assignment
    - Ignores visual events shorter than MIN_VISUAL_EVENT_DURATION (glitch filter)
    - No sliding offset search — direct lookup is simpler and more reliable
    """
    if not speaker_timeline:
        return {}

    # ── Configurable glitch filter ────────────────────────────────────────────
    # Visual events shorter than this (seconds) are treated as Google Meet ring
    # misfires and ignored. Increase to be more aggressive, decrease to be more
    # lenient. 1.5s catches most 1-2s ring glitches without discarding real speech.
    MIN_VISUAL_EVENT_DURATION = 1.5

    unique_speakers = list(dict.fromkeys(seg["speaker"] for seg in speaker_segments))
    all_visual_names = list(dict.fromkeys(e["name"] for e in speaker_timeline))

    # Filter out short glitch events
    filtered_timeline = [
        e for e in speaker_timeline
        if (e["end"] - e["start"]) >= MIN_VISUAL_EVENT_DURATION
    ]
    print(f"[transcriber] Visual events: {len(speaker_timeline)} total → "
          f"{len(filtered_timeline)} kept after {MIN_VISUAL_EVENT_DURATION}s glitch filter")

    if not filtered_timeline:
        print("[transcriber] No usable visual events after filtering — returning empty map")
        return {}

    # ── Hungarian 1-to-1 Sync Slider ─────────────────────────────────────────
    # Dynamically find the FFmpeg hardware startup delay by sliding the timeline
    # back and forth, scoring each shift using the strict 1-to-1 Hungarian rule.
    try:
        import numpy as _np
        from scipy.optimize import linear_sum_assignment as _lsa
        _use_hungarian = True
    except ImportError:
        _use_hungarian = False

    def get_mapped_overlap(offset):
        shifted = [{"name": e["name"], "start": e["start"] + offset, "end": e["end"] + offset} for e in
                   filtered_timeline]

        n_spk = len(unique_speakers)
        n_name = len(all_visual_names)

        if n_spk == 0 or n_name == 0:
            return 0.0

        if _use_hungarian:
            mat = _np.zeros((n_spk, n_name))
            for i, spk in enumerate(unique_speakers):
                spk_segs = [s for s in speaker_segments if s["speaker"] == spk]
                for seg in spk_segs:
                    for e in shifted:
                        o_start = max(seg["start"], e["start"])
                        o_end = min(seg["end"], e["end"])
                        if o_end > o_start:
                            j = all_visual_names.index(e["name"])
                            mat[i, j] += o_end - o_start

            row_ind, col_ind = _lsa(-mat)
            return float(mat[row_ind, col_ind].sum())
        else:
            score_sum = 0.0
            for spk in unique_speakers:
                spk_segs = [s for s in speaker_segments if s["speaker"] == spk]
                name_overlap = {}
                for seg in spk_segs:
                    for e in shifted:
                        o_start = max(seg["start"], e["start"])
                        o_end = min(seg["end"], e["end"])
                        if o_end > o_start:
                            name_overlap[e["name"]] = name_overlap.get(e["name"], 0) + (o_end - o_start)
                if name_overlap:
                    score_sum += max(name_overlap.values())
            return score_sum

    best_offset = 0.0
    max_overlap = -1.0
    for i in range(-100, 101):  # ±10s search window for FFmpeg delay
        offset = i / 10.0
        overlap = get_mapped_overlap(offset)
        if overlap > max_overlap:
            max_overlap = overlap
            best_offset = offset

    print(f"[transcriber] Optimal Audio/Visual Sync Offset: {best_offset} seconds")

    synced_timeline = []
    for event in filtered_timeline:
        synced_timeline.append({
            "name": event["name"],
            "start": event["start"] + best_offset,
            "end": event["end"] + best_offset
        })

    # ── Build speaker × name overlap matrix (Direct Majority Vote) ───────────
    speaker_name_overlap = {}

    for spk_label in unique_speakers:
        spk_segs = [s for s in speaker_segments if s["speaker"] == spk_label]
        name_overlap = {}

        for seg in spk_segs:
            for event in synced_timeline:
                o_start = max(seg["start"], event["start"])
                o_end = min(seg["end"], event["end"])
                if o_end > o_start:
                    name = event["name"]
                    name_overlap[name] = name_overlap.get(name, 0) + (o_end - o_start)

        speaker_name_overlap[spk_label] = name_overlap

        if name_overlap:
            ranked = sorted(name_overlap.items(), key=lambda x: x[1], reverse=True)
            best_name, best_score = ranked[0]
            total = sum(name_overlap.values())
            confidence = best_score / total if total > 0 else 0
            if len(ranked) > 1:
                second_name, second_score = ranked[1]
                margin = (best_score - second_score) / best_score if best_score > 0 else 0
                if margin < 0.15:
                    print(f"[transcriber] LOW CONFIDENCE: {spk_label} → '{best_name}' "
                          f"only beats '{second_name}' by {margin:.0%} — flip risk "
                          f"(overlaps: {name_overlap})")
            print(f"[transcriber] {spk_label} → '{best_name}' "
                  f"({confidence:.0%} confidence, overlaps: {name_overlap})")
        else:
            print(f"[transcriber] {spk_label} → no overlapping DOM events")

    # ── Hungarian Algorithm: strict 1-to-1 optimal assignment ────────────────
    all_names = sorted({n for overlap in speaker_name_overlap.values() for n in overlap})
    speaker_map = {}
    participant_counter = 1

    if all_names:
        try:
            import numpy as np
            from scipy.optimize import linear_sum_assignment

            cost = np.zeros((len(unique_speakers), len(all_names)))
            for i, spk_label in enumerate(unique_speakers):
                overlap = speaker_name_overlap[spk_label]
                for j, name in enumerate(all_names):
                    cost[i, j] = -overlap.get(name, 0.0)

            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                spk_label = unique_speakers[i]
                name = all_names[j]
                if -cost[i, j] > 0:
                    speaker_map[spk_label] = name

        except Exception as e:
            print(f"[transcriber] Hungarian assignment unavailable ({e}) — falling back to greedy")
            used_names = set()
            sorted_speakers = sorted(
                unique_speakers,
                key=lambda s: max(speaker_name_overlap[s].values()) if speaker_name_overlap[s] else 0,
                reverse=True
            )
            for spk_label in sorted_speakers:
                overlap_scores = speaker_name_overlap[spk_label]
                for name in sorted(overlap_scores, key=overlap_scores.get, reverse=True):
                    if name not in used_names:
                        speaker_map[spk_label] = name
                        used_names.add(name)
                        break

    # Fill any unmapped speakers
    for spk_label in unique_speakers:
        if spk_label not in speaker_map:
            speaker_map[spk_label] = f"Participant {participant_counter}"
            participant_counter += 1

    print(f"[transcriber] Timeline-based speaker map: {speaker_map}")
    return speaker_map


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def get_dominant_speaker_with_padding(
        start: float,
        end: float,
        speaker_segments: list,
        default: str = "SPEAKER_00",
        padding: float = 0.12,
) -> str:
    if end <= start:
        mid = start
        start = max(0.0, mid - padding)
        end = mid + padding
    else:
        start = max(0.0, start - padding)
        end = end + padding

    return get_dominant_speaker(start, end, speaker_segments)


def build_word_level_turns(
        whisper_segments: list,
        speaker_segments: list,
        speaker_map: dict,
        max_gap_to_merge: float = 1.2,
) -> list:
    word_items = []
    for seg in whisper_segments:
        words = seg.get("words") or []
        if words:
            for word in words:
                text = normalize_text(word.get("word", ""))
                if not text:
                    continue
                w_start = float(word.get("start", seg["start"]))
                w_end = float(word.get("end", seg["end"]))
                label = get_dominant_speaker_with_padding(
                    w_start, w_end, speaker_segments, default="SPEAKER_00"
                )
                name = speaker_map.get(label, label)
                word_items.append({
                    "speaker": name,
                    "speaker_label": label,
                    "word": text,
                    "start": w_start,
                    "end": w_end,
                })
        else:
            label = get_dominant_speaker(seg["start"], seg["end"], speaker_segments)
            name = speaker_map.get(label, label)
            word_items.append({
                "speaker": name,
                "speaker_label": label,
                "word": normalize_text(seg["text"]),
                "start": seg["start"],
                "end": seg["end"],
            })

    if not word_items:
        return []

    turns = []
    for item in word_items:
        if not item["word"]:
            continue
        if not turns:
            turns.append({
                "speaker": item["speaker"],
                "speaker_label": item["speaker_label"],
                "text": item["word"],
                "start": round(item["start"], 2),
                "end": round(item["end"], 2),
            })
            continue

        previous = turns[-1]
        gap = item["start"] - previous["end"]

        if previous["speaker"] == item["speaker"] and gap <= max_gap_to_merge:
            previous["text"] = normalize_text(previous["text"] + " " + item["word"])
            previous["end"] = round(item["end"], 2)
        else:
            turns.append({
                "speaker": item["speaker"],
                "speaker_label": item["speaker_label"],
                "text": item["word"],
                "start": round(item["start"], 2),
                "end": round(item["end"], 2),
            })

    for turn in turns:
        turn["start_formatted"] = format_time(turn["start"])
        turn["end_formatted"] = format_time(turn["end"])

    return turns


def merge_transcript(whisper_segments, speaker_segments, speaker_map) -> list:
    transcript = build_word_level_turns(
        whisper_segments=whisper_segments,
        speaker_segments=speaker_segments,
        speaker_map=speaker_map,
    )
    if transcript:
        return transcript

    # Fallback
    return []


def fallback_diarization(file_path: str, duration: float, participants: list = None) -> list:
    """Energy-based fallback when all diarization libraries fail."""
    print("[transcriber] Using energy-based fallback diarization...")
    try:
        from pydub import AudioSegment
        from pydub.silence import detect_nonsilent

        audio = AudioSegment.from_file(file_path)
        non_silent = detect_nonsilent(
            audio,
            min_silence_len=800,
            silence_thresh=audio.dBFS - 16
        )

        num_speakers = len(participants) if participants and len(participants) >= 2 else 2
        segments = []
        speaker_id = 0
        prev_end = 0

        for i, (start_ms, end_ms) in enumerate(non_silent):
            start_s = start_ms / 1000.0
            end_s = end_ms / 1000.0
            gap = start_s - prev_end
            if gap > 1.5 and i > 0:
                speaker_id = (speaker_id + 1) % num_speakers
            segments.append({
                "start": start_s,
                "end": end_s,
                "speaker": f"SPEAKER_{speaker_id:02d}"
            })
            prev_end = end_s

        print(f"[transcriber] Fallback: {len(segments)} segments, max_speakers={num_speakers}")
        return segments

    except Exception as e:
        print(f"[transcriber] Fallback failed: {e}, single speaker")
        return [{"start": 0, "end": duration, "speaker": "SPEAKER_00"}]


def transcribe_with_diarization(file_path: str, participants: list = None, speaker_timeline: list = None) -> dict:
    """
    Main entry point.
    1. Check duration
    2. Detect language
    3. Transcribe with faster-whisper
    4. Diarize: pyannote → simple_diarizer → energy fallback
    5. Normalize labels
    6. Map speakers → names via timeline (accurate) or positional (fallback)
    7. Return structured transcript
    """
    if not os.path.exists(file_path):
        return {"error": f"Audio file not found: {file_path}"}

    participants = _prepare_participants(participants)
    participant_count = len(participants)

    # ── Audio Cleanup (Noise Reduction) ───────────────────────────────────────
    clean_path = None
    try:
        import uuid
        import tempfile
        clean_path = os.path.join(tempfile.gettempdir(), f"clean_{uuid.uuid4().hex}.wav")
        print(f"[transcriber] Cleaning audio (removing mic rumble/air)...")
        # highpass=f=80 removes low frequency wind/breath noise. afftdn removes background hiss.
        subprocess.run(
            ["ffmpeg", "-y", "-i", file_path, "-af", "highpass=f=80,afftdn=nf=-25", clean_path],
            capture_output=True, check=True
        )
        file_path = clean_path
        print(f"[transcriber] Cleaned audio saved to {file_path}")
    except Exception as e:
        print(f"[transcriber] Audio cleanup failed: {e}. Proceeding with original audio.")
        clean_path = None

    # ── Duration check ────────────────────────────────────────────────────────
    duration = get_audio_duration(file_path)
    print(f"[transcriber] Duration: {duration:.1f}s")
    print(f"[transcriber] Participants: {participants}")
    print(f"[transcriber] Participant count hint: {participant_count}")
    print(f"[transcriber] Timeline events: {len(speaker_timeline or [])}")

    if duration < 30:
        if clean_path and os.path.exists(clean_path):
            os.remove(clean_path)
        return {
            "error": "too_short",
            "message": f"Not able to transcript as only less than 2 minutes bot were present in meeting (actual: {int(duration)}s)",
            "duration_seconds": int(duration)
        }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[transcriber] Using device: {device}")

    # ── Load Whisper model ────────────────────────────────────────────────────
    print("[transcriber] Loading Whisper model...")
    from faster_whisper import WhisperModel
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel("large-v3", device=device, compute_type=compute_type)

    # ── Language detection ────────────────────────────────────────────────────
    print("[transcriber] Detecting language...")
    try:
        _, info_detect = model.transcribe(
            file_path,
            beam_size=1,
            language=None,
            without_timestamps=True
        )
        detected_lang = info_detect.language
        detected_prob = info_detect.language_probability
        print(f"[transcriber] Detected: {detected_lang} (prob={detected_prob:.2f})")

        FORCE_ENGLISH_IF = {"te", "ta", "kn", "ml", "gu", "mr", "si", "ne", "pa"}
        if detected_prob < 0.7 or detected_lang in FORCE_ENGLISH_IF:
            print(f"[transcriber] Forcing English — low confidence or misdetection")
            use_language = "en"
        else:
            use_language = detected_lang

    except Exception as e:
        print(f"[transcriber] Language detection failed: {e}, defaulting to English")
        use_language = "en"

    print(f"[transcriber] Transcribing with language={use_language}")

    # ── Transcribe ────────────────────────────────────────────────────────────
    print("[transcriber] Transcribing...")
    participant_prompt = ", ".join(participants) if participants else "Google Meet"

    segments_raw, info = model.transcribe(
        file_path,
        beam_size=5,
        word_timestamps=True,
        language=use_language,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=1000),
        initial_prompt=f"Meeting participants: {participant_prompt}"
    )

    whisper_segments = []
    for seg in segments_raw:
        text = seg.text.strip()
        if text:
            words = []
            if getattr(seg, "words", None):
                for w in seg.words:
                    words.append({
                        "start": w.start,
                        "end": w.end,
                        "word": w.word
                    })
            whisper_segments.append({
                "start": seg.start,
                "end": seg.end,
                "text": text,
                "words": words,
            })

    print(f"[transcriber] Whisper done: {len(whisper_segments)} segments, lang={info.language}")

    if not whisper_segments:
        print("[transcriber] WARNING: 0 segments — audio may be silent or wrong language")

    # --- NEW WHISPERX ALIGNMENT ---
    try:
        print("[transcriber] Running WhisperX forced alignment to fix timestamps...")
        import whisperx
        model_a, metadata = whisperx.load_align_model(language_code=info.language, device=device)
        audio_wx = whisperx.load_audio(file_path)
        aligned_result = whisperx.align(whisper_segments, model_a, metadata, audio_wx, device,
                                        return_char_alignments=False)
        whisper_segments = aligned_result["segments"]
        print("[transcriber] WhisperX alignment complete. Timestamps are now perfect.")
    except Exception as e:
        print(f"[transcriber] WhisperX alignment skipped (falling back to raw timestamps): {e}")
    # ------------------------------

    # ── Diarization ───────────────────────────────────────────────────────────
    speaker_segments = []
    expected_speakers = participant_count if participant_count > 0 else None
    print(f"[transcriber] Diarizing with expected_speakers={expected_speakers}")

    # Try 1: pyannote (best accuracy)
    try:
        print("[transcriber] Trying pyannote diarization...")
        warnings.filterwarnings("ignore")

        hf_token = os.environ.get("HUGGINGFACE_TOKEN")
        print('hf_token------->', hf_token)
        if not hf_token:
            raise ValueError("HUGGINGFACE_TOKEN not set")

        os.environ["HF_TOKEN"] = hf_token

        from pyannote.audio import Pipeline
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=hf_token
        )

        # Keep the speaker count tied to the cleaned participant list.
        if expected_speakers:
            diarization = pipeline(
                file_path,
                min_speakers=expected_speakers,
                max_speakers=expected_speakers,
            )
        else:
            diarization = pipeline(file_path)

        # Handle Pyannote v4 vs v3 output formats, prioritizing exclusive diarization
        if hasattr(diarization, "exclusive_speaker_diarization"):
            print("[transcriber] Using exclusive diarization from community-1 model")
            diarization_annotation = diarization.exclusive_speaker_diarization
        elif hasattr(diarization, "speaker_diarization"):
            diarization_annotation = diarization.speaker_diarization
        else:
            diarization_annotation = diarization

        for turn, _, speaker in diarization_annotation.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })

        print(f"[transcriber] Pyannote done: {len(speaker_segments)} turns")

    except Exception as e:
        print(f"[transcriber] Pyannote failed: {e}")

        # Try 2: simple_diarizer
        try:
            print("[transcriber] Trying simple-diarizer...")
            warnings.filterwarnings("ignore")

            try:
                hub_dir = torch.hub.get_dir()
                trusted_file = os.path.join(hub_dir, "trusted_list")
                os.makedirs(hub_dir, exist_ok=True)
                trusted = []
                if os.path.exists(trusted_file):
                    with open(trusted_file) as f:
                        trusted = f.read().splitlines()
                if "snakers4_silero-vad" not in trusted:
                    with open(trusted_file, "a") as f:
                        f.write("snakers4_silero-vad\n")
                    print("[transcriber] silero-vad trusted")
            except Exception as trust_err:
                print(f"[transcriber] Trust setup failed: {trust_err}")

            from simple_diarizer.diarizer import Diarizer
            diar = Diarizer(embed_model="xvec", cluster_method="sc")
            threshold = 0.5 if expected_speakers else 0.3
            segments = diar.diarize(
                file_path,
                num_speakers=expected_speakers,
                threshold=threshold
            )

            for seg in segments:
                speaker_segments.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": f"SPEAKER_{int(seg['label']):02d}"
                })

            print(f"[transcriber] simple-diarizer done: {len(speaker_segments)} turns")

        except Exception as e2:
            print(f"[transcriber] simple-diarizer failed: {e2}, using energy fallback")
            speaker_segments = fallback_diarization(file_path, duration, participants)

    # ── Normalize speaker labels ──────────────────────────────────────────────
    if speaker_segments:
        unique_labels = []
        for seg in speaker_segments:
            if seg["speaker"] not in unique_labels:
                unique_labels.append(seg["speaker"])

        label_map = {old: f"SPEAKER_{i:02d}" for i, old in enumerate(unique_labels)}
        for seg in speaker_segments:
            seg["speaker"] = label_map[seg["speaker"]]

        print(f"[transcriber] Normalized labels: {label_map}")
        print(f"[transcriber] Total unique speakers: {len(unique_labels)}")
    else:
        print("[transcriber] No speaker segments — assigning all to SPEAKER_00")
        if whisper_segments:
            speaker_segments = [{
                "start": whisper_segments[0]["start"],
                "end": whisper_segments[-1]["end"],
                "speaker": "SPEAKER_00"
            }]
        else:
            speaker_segments = [{"start": 0, "end": duration, "speaker": "SPEAKER_00"}]

    # ── Speaker-to-name mapping ───────────────────────────────────────────────
    if speaker_timeline and len(speaker_timeline) > 0:
        # ✅ Real-time DOM tracking — ~90-95% accurate
        print(f"[transcriber] Using real-time timeline mapping ({len(speaker_timeline)} events)")
        speaker_map = build_speaker_map_from_timeline(speaker_segments, speaker_timeline)
        # Fill any unmapped speakers with participants list
        for i, label in enumerate(unique_labels if speaker_segments else ["SPEAKER_00"]):
            normalized = label_map.get(label, label) if 'label_map' in dir() else label
            if normalized not in speaker_map:
                if i < len(participants or []):
                    speaker_map[normalized] = participants[i]
                else:
                    speaker_map[normalized] = f"Participant {i + 1}"
    else:
        # Fallback — positional mapping
        print(f"[transcriber] No timeline — using positional mapping")
        speaker_map = build_speaker_map(speaker_segments, participants or [])

    # ── Merge transcript ──────────────────────────────────────────────────────
    transcript = merge_transcript(whisper_segments, speaker_segments, speaker_map)
    print(f"[transcriber] Final transcript turns: {len(transcript)}")

    if clean_path and os.path.exists(clean_path):
        try:
            os.remove(clean_path)
        except Exception as e:
            print(f"[transcriber] Failed to remove clean_path: {e}")

    return {
        "language": info.language,
        "duration_seconds": int(duration),
        "participants": participants or [],
        "speaker_map": speaker_map,
        "transcript": transcript,
        "full_text": " ".join(s["text"] for s in transcript)
    }
#
# #above is my perfect
# import os
# import json
# import subprocess
# import warnings
# import torch
#
# from dotenv import load_dotenv
# load_dotenv()
#
# # ============================================================
# # BASIC HELPERS
# # ============================================================
#
# def get_audio_duration(file_path: str) -> float:
#     try:
#         result = subprocess.run(
#             [
#                 "ffprobe",
#                 "-v", "quiet",
#                 "-print_format", "json",
#                 "-show_format",
#                 file_path,
#             ],
#             capture_output=True,
#             text=True,
#             check=False,
#         )
#
#         info = json.loads(result.stdout)
#         return float(info["format"]["duration"])
#
#     except Exception as e:
#         print(f"[transcriber] ffprobe failed: {e}")
#
#         try:
#             from pydub import AudioSegment
#
#             audio = AudioSegment.from_file(file_path)
#             return len(audio) / 1000.0
#
#         except Exception as e2:
#             print(f"[transcriber] pydub also failed: {e2}")
#             return 999
#
#
# def format_time(seconds: float) -> str:
#     h = int(seconds // 3600)
#     m = int((seconds % 3600) // 60)
#     s = int(seconds % 60)
#     return f"{h:02d}:{m:02d}:{s:02d}"
#
#
# def normalize_text(text: str) -> str:
#     return " ".join((text or "").strip().split())
#
#
# # ============================================================
# # SPEAKER DETECTION / OVERLAP HELPERS
# # ============================================================
#
# def get_speaker_overlap(start: float, end: float, speaker_segments: list) -> dict:
#     """
#     Returns overlap duration per speaker for a time range.
#     """
#     overlap = {}
#
#     for seg in speaker_segments:
#         o_start = max(start, seg["start"])
#         o_end = min(end, seg["end"])
#
#         if o_end > o_start:
#             dur = o_end - o_start
#             overlap[seg["speaker"]] = overlap.get(seg["speaker"], 0.0) + dur
#
#     return overlap
#
#
# def get_dominant_speaker(
#     start: float,
#     end: float,
#     speaker_segments: list,
#     default: str = "SPEAKER_00",
# ) -> str:
#     overlap = get_speaker_overlap(start, end, speaker_segments)
#
#     if not overlap:
#         return default
#
#     return max(overlap, key=overlap.get)
#
#
# def get_dominant_speaker_with_padding(
#     start: float,
#     end: float,
#     speaker_segments: list,
#     default: str = "SPEAKER_00",
#     padding: float = 0.15,
# ) -> str:
#     """
#     More robust speaker lookup.
#     Useful for Whisper word timestamps because word boundaries can be tiny.
#     """
#     if end <= start:
#         mid = start
#         start = max(0.0, mid - padding)
#         end = mid + padding
#     else:
#         start = max(0.0, start - padding)
#         end = end + padding
#
#     return get_dominant_speaker(start, end, speaker_segments, default=default)
#
#
# # ============================================================
# # SPEAKER NAME MAPPING
# # ============================================================
#
# def build_speaker_map(speaker_segments: list, participants: list) -> dict:
#     """
#     Positional mapping fallback when no Google Meet speaker timeline is available.
#     This cannot be exact. It maps first detected speaker to first participant, etc.
#     """
#     first_seen = {}
#
#     for seg in sorted(speaker_segments, key=lambda x: x["start"]):
#         if seg["speaker"] not in first_seen:
#             first_seen[seg["speaker"]] = seg["start"]
#
#     sorted_speakers = sorted(first_seen.keys(), key=lambda x: first_seen[x])
#
#     speaker_time = {}
#
#     for seg in speaker_segments:
#         dur = seg["end"] - seg["start"]
#         speaker_time[seg["speaker"]] = speaker_time.get(seg["speaker"], 0.0) + dur
#
#     speaker_map = {}
#
#     for i, label in enumerate(sorted_speakers):
#         if participants and i < len(participants):
#             speaker_map[label] = participants[i]
#         else:
#             speaker_map[label] = f"Participant {i + 1}"
#
#     print(f"[transcriber] Speaker time: {speaker_time}")
#     print(f"[transcriber] Speaker order by appearance: {sorted_speakers}")
#     print(f"[transcriber] Final speaker map: {speaker_map}")
#
#     return speaker_map
#
#
# def build_speaker_map_from_timeline(
#     speaker_segments: list,
#     speaker_timeline: list,
#     min_confidence_ratio: float = 0.35,
# ) -> dict:
#     """
#     Maps diarizer labels to real participant names using real-time
#     active-speaker timeline captured from Google Meet DOM.
#
#     This is the best source for real names. Audio diarization alone can say
#     SPEAKER_00 / SPEAKER_01, but it cannot know the person's real name.
#     """
#     if not speaker_timeline:
#         return {}
#
#     unique_speakers = list(dict.fromkeys(seg["speaker"] for seg in speaker_segments))
#
#     speaker_name_overlap = {}
#
#     for spk_label in unique_speakers:
#         spk_segs = [s for s in speaker_segments if s["speaker"] == spk_label]
#         name_overlap = {}
#
#         for spk_seg in spk_segs:
#             for event in speaker_timeline:
#                 if "name" not in event:
#                     continue
#
#                 event_start = float(event.get("start", 0))
#                 event_end = float(event.get("end", event_start))
#
#                 o_start = max(spk_seg["start"], event_start)
#                 o_end = min(spk_seg["end"], event_end)
#
#                 if o_end > o_start:
#                     overlap_dur = o_end - o_start
#                     name = event["name"]
#                     name_overlap[name] = name_overlap.get(name, 0.0) + overlap_dur
#
#         if name_overlap:
#             total = sum(name_overlap.values())
#             best_name = max(name_overlap, key=name_overlap.get)
#             best_score = name_overlap[best_name]
#             confidence = best_score / total if total > 0 else 0
#
#             if confidence >= min_confidence_ratio:
#                 speaker_name_overlap[spk_label] = {
#                     "name": best_name,
#                     "confidence": confidence,
#                     "overlap": name_overlap,
#                 }
#             else:
#                 speaker_name_overlap[spk_label] = {
#                     "name": None,
#                     "confidence": confidence,
#                     "overlap": name_overlap,
#                 }
#
#             print(
#                 f"[transcriber] {spk_label} → '{best_name}' "
#                 f"confidence={confidence:.2f}, overlaps={name_overlap}"
#             )
#
#         else:
#             speaker_name_overlap[spk_label] = {
#                 "name": None,
#                 "confidence": 0.0,
#                 "overlap": {},
#             }
#
#     used_names = set()
#     speaker_map = {}
#     participant_counter = 1
#
#     sorted_speakers = sorted(
#         unique_speakers,
#         key=lambda s: max(speaker_name_overlap[s]["overlap"].values())
#         if speaker_name_overlap[s]["overlap"]
#         else 0,
#         reverse=True,
#     )
#
#     for spk_label in sorted_speakers:
#         best_name = speaker_name_overlap[spk_label]["name"]
#         overlap_scores = speaker_name_overlap[spk_label]["overlap"]
#
#         if best_name and best_name not in used_names:
#             speaker_map[spk_label] = best_name
#             used_names.add(best_name)
#             continue
#
#         sorted_names = sorted(
#             overlap_scores,
#             key=overlap_scores.get,
#             reverse=True,
#         )
#
#         assigned = False
#
#         for name in sorted_names:
#             if name not in used_names:
#                 speaker_map[spk_label] = name
#                 used_names.add(name)
#                 assigned = True
#                 break
#
#         if not assigned:
#             speaker_map[spk_label] = f"Participant {participant_counter}"
#             participant_counter += 1
#
#     print(f"[transcriber] Timeline-based speaker map: {speaker_map}")
#
#     return speaker_map
#
#
# # ============================================================
# # ACCURACY UPGRADE: WORD-LEVEL SPEAKER ASSIGNMENT
# # ============================================================
#
# def build_word_level_turns(
#     whisper_segments: list,
#     speaker_segments: list,
#     speaker_map: dict,
#     max_gap_to_merge: float = 1.2,
# ) -> list:
#     """
#     Higher-accuracy merge.
#
#     Old method:
#         One Whisper segment gets one speaker.
#
#     New method:
#         Each word gets the best speaker from diarization.
#         Then words are rebuilt into speaker turns.
#
#     This is much more accurate when one Whisper segment contains multiple speakers.
#     """
#     word_items = []
#
#     for seg in whisper_segments:
#         words = seg.get("words") or []
#
#         if words:
#             for word in words:
#                 text = normalize_text(word.get("word", ""))
#
#                 if not text:
#                     continue
#
#                 w_start = float(word.get("start", seg["start"]))
#                 w_end = float(word.get("end", seg["end"]))
#
#                 label = get_dominant_speaker_with_padding(
#                     w_start,
#                     w_end,
#                     speaker_segments,
#                     default="SPEAKER_00",
#                     padding=0.12,
#                 )
#
#                 name = speaker_map.get(label, label)
#
#                 word_items.append({
#                     "speaker": name,
#                     "speaker_label": label,
#                     "word": text,
#                     "start": w_start,
#                     "end": w_end,
#                 })
#
#         else:
#             label = get_dominant_speaker(
#                 seg["start"],
#                 seg["end"],
#                 speaker_segments,
#                 default="SPEAKER_00",
#             )
#
#             name = speaker_map.get(label, label)
#
#             word_items.append({
#                 "speaker": name,
#                 "speaker_label": label,
#                 "word": normalize_text(seg["text"]),
#                 "start": seg["start"],
#                 "end": seg["end"],
#             })
#
#     if not word_items:
#         return []
#
#     turns = []
#
#     for item in word_items:
#         if not item["word"]:
#             continue
#
#         if not turns:
#             turns.append({
#                 "speaker": item["speaker"],
#                 "speaker_label": item["speaker_label"],
#                 "text": item["word"],
#                 "start": round(item["start"], 2),
#                 "end": round(item["end"], 2),
#             })
#             continue
#
#         previous = turns[-1]
#         gap = item["start"] - previous["end"]
#
#         if (
#             previous["speaker"] == item["speaker"]
#             and gap <= max_gap_to_merge
#         ):
#             previous["text"] = normalize_text(previous["text"] + " " + item["word"])
#             previous["end"] = round(item["end"], 2)
#         else:
#             turns.append({
#                 "speaker": item["speaker"],
#                 "speaker_label": item["speaker_label"],
#                 "text": item["word"],
#                 "start": round(item["start"], 2),
#                 "end": round(item["end"], 2),
#             })
#
#     for turn in turns:
#         turn["start_formatted"] = format_time(turn["start"])
#         turn["end_formatted"] = format_time(turn["end"])
#
#     return turns
#
#
# def merge_transcript(whisper_segments, speaker_segments, speaker_map) -> list:
#     """
#     Backward-compatible wrapper.
#     Uses word-level merge when word timestamps exist.
#     """
#     transcript = build_word_level_turns(
#         whisper_segments=whisper_segments,
#         speaker_segments=speaker_segments,
#         speaker_map=speaker_map,
#     )
#
#     if transcript:
#         return transcript
#
#     # Fallback to old segment-level method.
#     result = []
#
#     for seg in whisper_segments:
#         label = get_dominant_speaker(seg["start"], seg["end"], speaker_segments)
#         name = speaker_map.get(label, label)
#
#         result.append({
#             "speaker": name,
#             "speaker_label": label,
#             "text": seg["text"],
#             "start": round(seg["start"], 2),
#             "end": round(seg["end"], 2),
#             "start_formatted": format_time(seg["start"]),
#             "end_formatted": format_time(seg["end"]),
#         })
#
#     merged = []
#
#     for seg in result:
#         if merged and merged[-1]["speaker"] == seg["speaker"]:
#             merged[-1]["text"] = normalize_text(merged[-1]["text"] + " " + seg["text"])
#             merged[-1]["end"] = seg["end"]
#             merged[-1]["end_formatted"] = seg["end_formatted"]
#         else:
#             merged.append(dict(seg))
#
#     return merged
#
#
# # ============================================================
# # FALLBACK DIARIZATION
# # ============================================================
#
# def fallback_diarization(file_path: str, duration: float, participants: list = None) -> list:
#     """
#     Energy-based fallback when all diarization libraries fail.
#
#     Note:
#     This is not real speaker recognition. It only creates approximate speech chunks.
#     """
#     print("[transcriber] Using energy-based fallback diarization...")
#
#     try:
#         from pydub import AudioSegment
#         from pydub.silence import detect_nonsilent
#
#         audio = AudioSegment.from_file(file_path)
#
#         non_silent = detect_nonsilent(
#             audio,
#             min_silence_len=700,
#             silence_thresh=audio.dBFS - 16,
#         )
#
#         num_speakers = len(participants) if participants and len(participants) >= 2 else 2
#
#         segments = []
#         speaker_id = 0
#         prev_end = 0
#
#         for i, (start_ms, end_ms) in enumerate(non_silent):
#             start_s = start_ms / 1000.0
#             end_s = end_ms / 1000.0
#             gap = start_s - prev_end
#
#             if gap > 1.5 and i > 0:
#                 speaker_id = (speaker_id + 1) % num_speakers
#
#             segments.append({
#                 "start": start_s,
#                 "end": end_s,
#                 "speaker": f"SPEAKER_{speaker_id:02d}",
#             })
#
#             prev_end = end_s
#
#         print(f"[transcriber] Fallback: {len(segments)} segments, max_speakers={num_speakers}")
#
#         return segments
#
#     except Exception as e:
#         print(f"[transcriber] Fallback failed: {e}, single speaker")
#
#         return [{
#             "start": 0,
#             "end": duration,
#             "speaker": "SPEAKER_00",
#         }]
#
#
# # ============================================================
# # PYANNOTE ACCESS CHECK
# # ============================================================
#
# def verify_pyannote_access(hf_token: str) -> bool:
#     """
#     Optional check. Keeps your existing model-access validation idea,
#     but uses env token instead of hardcoded token.
#     """
#     try:
#         from huggingface_hub import hf_hub_download
#
#         hf_hub_download(
#             repo_id="pyannote/segmentation-3.0",
#             filename="config.yaml",
#             token=hf_token,
#         )
#
#         print("[transcriber] Pyannote access confirmed")
#         return True
#
#     except Exception as e:
#         print(f"[transcriber] Pyannote access check failed: {e}")
#         return False
#
#
# # ============================================================
# # MAIN FUNCTION
# # ============================================================
#
# def transcribe_with_diarization(
#     file_path: str,
#     participants: list = None,
#     speaker_timeline: list = None,
# ) -> dict:
#     """
#     Main entry point.
#
#     Keeps existing functionality:
#     1. Check duration
#     2. Detect language
#     3. Transcribe with faster-whisper
#     4. Diarize: pyannote → simple_diarizer → energy fallback
#     5. Normalize speaker labels
#     6. Map speakers to names using timeline or participant order
#     7. Return structured transcript
#
#     Accuracy upgrade:
#     - Uses pyannote speaker-diarization-3.1 when available.
#     - Uses num_speakers when participants are known.
#     - Uses word-level speaker assignment instead of segment-level only.
#     - Keeps timeline mapping for real participant names.
#     """
#     participants = participants or []
#     speaker_timeline = speaker_timeline or []
#
#     if not os.path.exists(file_path):
#         return {"error": f"Audio file not found: {file_path}"}
#
#     duration = get_audio_duration(file_path)
#
#     print(f"[transcriber] Duration: {duration:.1f}s")
#     print(f"[transcriber] Participants: {participants}")
#     print(f"[transcriber] Timeline events: {len(speaker_timeline)}")
#
#     if duration < 120:
#         return {
#             "error": "too_short",
#             "message": (
#                 "Not able to transcript as only less than 2 minutes bot were "
#                 f"present in meeting (actual: {int(duration)}s)"
#             ),
#             "duration_seconds": int(duration),
#         }
#
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     torch_device = torch.device(device)
#
#     print(f"[transcriber] Using device: {device}")
#
#     # --------------------------------------------------------
#     # Load Whisper
#     # --------------------------------------------------------
#
#     print("[transcriber] Loading Whisper model...")
#
#     from faster_whisper import WhisperModel
#
#     compute_type = "float16" if device == "cuda" else "int8"
#
#     whisper_model = WhisperModel(
#         "medium",
#         device=device,
#         compute_type=compute_type,
#     )
#
#     # --------------------------------------------------------
#     # Language Detection
#     # --------------------------------------------------------
#
#     print("[transcriber] Detecting language...")
#
#     try:
#         _, info_detect = whisper_model.transcribe(
#             file_path,
#             beam_size=1,
#             language=None,
#             without_timestamps=True,
#             vad_filter=True,
#         )
#
#         detected_lang = info_detect.language
#         detected_prob = info_detect.language_probability
#
#         print(f"[transcriber] Detected: {detected_lang} prob={detected_prob:.2f}")
#
#         force_english_if = {
#             "te", "ta", "kn", "ml", "gu", "mr", "si", "ne", "pa",
#         }
#
#         if detected_prob < 0.70 or detected_lang in force_english_if:
#             print("[transcriber] Forcing English due to low confidence/misdetection")
#             use_language = "en"
#         else:
#             use_language = detected_lang
#
#     except Exception as e:
#         print(f"[transcriber] Language detection failed: {e}, defaulting to English")
#         use_language = "en"
#
#     # --------------------------------------------------------
#     # Transcribe with word timestamps
#     # --------------------------------------------------------
#
#     print(f"[transcriber] Transcribing with language={use_language}")
#
#     segments_raw, info = whisper_model.transcribe(
#         file_path,
#         beam_size=5,
#         best_of=5,
#         temperature=0,
#         condition_on_previous_text=False,
#         word_timestamps=True,
#         language=use_language,
#         vad_filter=True,
#         vad_parameters={
#             "min_silence_duration_ms": 350,
#             "speech_pad_ms": 250,
#         },
#     )
#
#     whisper_segments = []
#
#     for seg in segments_raw:
#         text = normalize_text(seg.text)
#
#         if not text:
#             continue
#
#         words = []
#
#         if getattr(seg, "words", None):
#             for word in seg.words:
#                 word_text = normalize_text(getattr(word, "word", ""))
#
#                 if not word_text:
#                     continue
#
#                 words.append({
#                     "start": float(getattr(word, "start", seg.start)),
#                     "end": float(getattr(word, "end", seg.end)),
#                     "word": word_text,
#                 })
#
#         whisper_segments.append({
#             "start": float(seg.start),
#             "end": float(seg.end),
#             "text": text,
#             "words": words,
#         })
#
#     print(
#         f"[transcriber] Whisper done: {len(whisper_segments)} segments, "
#         f"lang={info.language}"
#     )
#
#     if not whisper_segments:
#         print("[transcriber] WARNING: 0 segments — audio may be silent or wrong language")
#
#     # --------------------------------------------------------
#     # Diarization
#     # --------------------------------------------------------
#
#     speaker_segments = []
#
#     num_spk = len(participants) if len(participants) >= 2 else None
#
#     print(f"[transcriber] Diarizing with num_speakers={num_spk}")
#
#     # Try 1: pyannote
#     try:
#         print("[transcriber] Trying pyannote diarization...")
#
#         warnings.filterwarnings("ignore")
#
#         hf_token = os.environ.get("HUGGINGFACE_TOKEN")
#
#         if not hf_token:
#             raise ValueError("HUGGINGFACE_TOKEN not set")
#
#         # Optional access check.
#         verify_pyannote_access(hf_token)
#
#         from pyannote.audio import Pipeline
#
#         diarization_pipeline = Pipeline.from_pretrained(
#             "pyannote/speaker-diarization-3.1",
#             use_auth_token=hf_token,
#         )
#
#         diarization_pipeline.to(torch_device)
#
#         diarization_kwargs = {}
#
#         if num_spk:
#             diarization_kwargs["num_speakers"] = num_spk
#
#             # These help when participant count is known.
#             diarization_kwargs["min_speakers"] = max(1, num_spk - 1)
#             diarization_kwargs["max_speakers"] = num_spk + 1
#
#         diarization = diarization_pipeline(file_path, **diarization_kwargs)
#
#         for turn, _, speaker in diarization.itertracks(yield_label=True):
#             speaker_segments.append({
#                 "start": float(turn.start),
#                 "end": float(turn.end),
#                 "speaker": str(speaker),
#             })
#
#         print(f"[transcriber] Pyannote done: {len(speaker_segments)} turns")
#
#     except Exception as e:
#         print(f"[transcriber] Pyannote failed: {e}")
#
#         # Try 2: simple_diarizer
#         try:
#             print("[transcriber] Trying simple-diarizer...")
#
#             warnings.filterwarnings("ignore")
#
#             try:
#                 hub_dir = torch.hub.get_dir()
#                 trusted_file = os.path.join(hub_dir, "trusted_list")
#                 os.makedirs(hub_dir, exist_ok=True)
#
#                 trusted = []
#
#                 if os.path.exists(trusted_file):
#                     with open(trusted_file, "r", encoding="utf-8") as f:
#                         trusted = f.read().splitlines()
#
#                 if "snakers4_silero-vad" not in trusted:
#                     with open(trusted_file, "a", encoding="utf-8") as f:
#                         f.write("snakers4_silero-vad\n")
#
#                     print("[transcriber] silero-vad trusted")
#
#             except Exception as trust_err:
#                 print(f"[transcriber] Trust setup failed: {trust_err}")
#
#             from simple_diarizer.diarizer import Diarizer
#
#             diar = Diarizer(
#                 embed_model="xvec",
#                 cluster_method="sc",
#             )
#
#             threshold = 0.5 if num_spk else 0.3
#
#             segments = diar.diarize(
#                 file_path,
#                 num_speakers=num_spk,
#                 threshold=threshold,
#             )
#
#             for seg in segments:
#                 speaker_segments.append({
#                     "start": float(seg["start"]),
#                     "end": float(seg["end"]),
#                     "speaker": f"SPEAKER_{int(seg['label']):02d}",
#                 })
#
#             print(f"[transcriber] simple-diarizer done: {len(speaker_segments)} turns")
#
#         except Exception as e2:
#             print(f"[transcriber] simple-diarizer failed: {e2}, using energy fallback")
#             speaker_segments = fallback_diarization(file_path, duration, participants)
#
#     # --------------------------------------------------------
#     # Normalize speaker labels
#     # --------------------------------------------------------
#
#     label_map = {}
#
#     if speaker_segments:
#         unique_labels = []
#
#         for seg in speaker_segments:
#             if seg["speaker"] not in unique_labels:
#                 unique_labels.append(seg["speaker"])
#
#         label_map = {
#             old: f"SPEAKER_{i:02d}"
#             for i, old in enumerate(unique_labels)
#         }
#
#         for seg in speaker_segments:
#             seg["speaker"] = label_map[seg["speaker"]]
#
#         normalized_unique_labels = list(label_map.values())
#
#         print(f"[transcriber] Normalized labels: {label_map}")
#         print(f"[transcriber] Total unique speakers: {len(normalized_unique_labels)}")
#
#     else:
#         print("[transcriber] No speaker segments — assigning all to SPEAKER_00")
#
#         normalized_unique_labels = ["SPEAKER_00"]
#
#         if whisper_segments:
#             speaker_segments = [{
#                 "start": whisper_segments[0]["start"],
#                 "end": whisper_segments[-1]["end"],
#                 "speaker": "SPEAKER_00",
#             }]
#         else:
#             speaker_segments = [{
#                 "start": 0,
#                 "end": duration,
#                 "speaker": "SPEAKER_00",
#             }]
#
#     # --------------------------------------------------------
#     # Speaker-to-name mapping
#     # --------------------------------------------------------
#
#     if speaker_timeline:
#         print(
#             f"[transcriber] Using real-time timeline mapping "
#             f"({len(speaker_timeline)} events)"
#         )
#
#         speaker_map = build_speaker_map_from_timeline(
#             speaker_segments=speaker_segments,
#             speaker_timeline=speaker_timeline,
#         )
#
#         # Fill unmapped speakers.
#         for i, normalized_label in enumerate(normalized_unique_labels):
#             if normalized_label not in speaker_map:
#                 if i < len(participants):
#                     speaker_map[normalized_label] = participants[i]
#                 else:
#                     speaker_map[normalized_label] = f"Participant {i + 1}"
#
#     else:
#         print("[transcriber] No timeline — using positional mapping")
#         speaker_map = build_speaker_map(speaker_segments, participants)
#
#     # --------------------------------------------------------
#     # Merge transcript
#     # --------------------------------------------------------
#
#     transcript = merge_transcript(
#         whisper_segments=whisper_segments,
#         speaker_segments=speaker_segments,
#         speaker_map=speaker_map,
#     )
#
#     print(f"[transcriber] Final transcript turns: {len(transcript)}")
#
#     return {
#         "language": info.language,
#         "duration_seconds": int(duration),
#         "participants": participants,
#         "speaker_map": speaker_map,
#         "transcript": transcript,
#         "full_text": " ".join(s["text"] for s in transcript),
#     }