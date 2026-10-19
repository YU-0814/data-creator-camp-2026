"""발화 시간과 화자 번호를 이용한 신고자 음성 정제."""
import json
import math
from pathlib import Path
import numpy as np
import soundfile as sf

def interval_mask(intervals, length):
    mask = np.zeros(length, dtype=bool)
    for start, end in intervals:
        mask[start:end] = True
    return mask

def mask_intervals(mask):

    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return edges.reshape(-1, 2).tolist()

# 지운 뒤 남는 길이가 너무 짧으면 지우지 않는다.
def remove_mask(mask, cuts, minimum):
    kept = mask & ~cuts

    fallback = bool((mask & cuts).any() and np.count_nonzero(kept) < minimum)
    return (mask if fallback else kept), fallback

def read_input(wav_path, json_path):
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if not len(audio) or sr <= 0 or not np.isfinite(audio).all():
        raise ValueError("빈 음성 또는 유효하지 않은 파형/샘플레이트")
    channels = audio.shape[1]
    audio = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    annotation = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(annotation.get("utterances"), list):
        raise ValueError("utterances 목록이 없습니다")
    allowed = [{key: u.get(key) for key in ("startAt", "endAt", "speaker")}
               if isinstance(u, dict) else {} for u in annotation["utterances"]]
    return audio, int(sr), channels, allowed

def prepare_intervals(utterances, sr, n_samples):
    by_speaker = {0: [], 1: []}
    counts = dict(invalid_annotations=0, clipped_annotations=0)
    for u in utterances:
        try:
            speaker = u["speaker"]
            if type(speaker) is not int or speaker not in by_speaker:
                raise ValueError("unknown speaker")
            start_ms, end_ms = float(u["startAt"]), float(u["endAt"])
            if not math.isfinite(start_ms) or not math.isfinite(end_ms) or end_ms <= start_ms:
                raise ValueError("invalid time")
            start, end = math.floor(start_ms * sr / 1000), math.floor(end_ms * sr / 1000)

            bounded = (max(0, min(n_samples, start)), max(0, min(n_samples, end)))
            counts["clipped_annotations"] += int(bounded != (start, end))
            if bounded[1] <= bounded[0]:
                raise ValueError("empty interval")
            by_speaker[speaker].append(bounded)
        except (KeyError, TypeError, ValueError, OverflowError):
            counts["invalid_annotations"] += 1
    return by_speaker, counts

# 주파수 피크, 대역 집중도, 음량 변동으로 마스킹음인지 판단한다.
def tone_stats(segment, sr, cfg):
    if len(segment) < math.ceil(sr * cfg["tone_min_ms"] / 1000): return None
    signal = segment.astype(np.float64)
    signal -= signal.mean()
    power = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    if (total := power.sum()) <= 1e-18: return None
    frequencies = np.fft.rfftfreq(len(signal), 1 / sr)
    peak_hz = float(frequencies[np.argmax(power)])
    half_band = max(cfg["tone_band_hz"], 2 * sr / len(signal))
    purity = float(power[np.abs(frequencies - peak_hz) <= half_band].sum() / total)
    block = max(1, round(sr * 0.025))
    usable = len(signal) // block * block
    rms = np.sqrt(np.mean(signal[:usable].reshape(-1, block) ** 2, axis=1))
    cv = float(rms.std() / max(rms.mean(), 1e-12))
    detected = (cfg["tone_hz_min"] <= peak_hz <= cfg["tone_hz_max"]
                and purity >= cfg["tone_min_purity"] and cv <= cfg["tone_max_rms_cv"])
    return dict(detected=bool(detected), peak_hz=peak_hz, band_purity=purity, rms_cv=cv)

def frame_rms(signal, sr, frame_ms=20, hop_ms=10):
    if not len(signal): return np.array([], dtype=int), np.array([], dtype=float), 0
    width = min(len(signal), max(1, round(sr * frame_ms / 1000)))
    hop = max(1, round(sr * hop_ms / 1000))
    starts = np.append(np.arange(0, len(signal) - width, hop, dtype=int), len(signal) - width)
    energy = np.r_[0.0, np.cumsum(signal.astype(np.float64) ** 2)]
    rms = np.sqrt(np.maximum(0, (energy[starts + width] - energy[starts]) / width))
    return starts, rms, width

def long_silence_intervals(audio, intervals, sr, cfg):
    cuts = []
    margin = round(sr * cfg["vad_margin_ms"] / 1000)
    minimum = round(sr * cfg["vad_min_silence_ms"] / 1000)
    for start, end in intervals:
        starts, rms, width = frame_rms(audio[start:end], sr, cfg["vad_frame_ms"], cfg["vad_hop_ms"])
        if not len(rms):
            continue
        threshold = max(1e-10, min(float(np.percentile(rms, 90)) * 10 ** (-cfg["vad_below_reference_db"] / 20),
                                   10 ** (cfg["vad_max_threshold_dbfs"] / 20)))
        for first, stop in mask_intervals(rms <= threshold):
            left, right = int(starts[first]), int(starts[stop - 1] + width)
            if right - left >= minimum and right - left > 2 * margin:
                cuts.append((start + left + margin, start + right - margin))
    return cuts

# 평균 음량을 목표 dBFS로 맞추되 조정 폭과 피크를 제한한다.
def normalize_gain(audio, sr, cfg):
    _, rms, _ = frame_rms(audio, sr)
    reference = float(np.percentile(rms, 90)) if len(rms) else 0.0
    active = rms[rms >= max(1e-10, reference * 0.1)]
    dbfs = float(20 * np.log10(np.sqrt(np.mean(active ** 2)))) if len(active) else None
    gain_db, reason = 0.0, "disabled"
    if cfg["normalize_loudness"]:

        reason = "too_quiet" if dbfs is None or dbfs < cfg["normalization_floor_dbfs"] else "normalized"
        if reason == "normalized":
            gain_db = float(np.clip(cfg["target_rms_dbfs"] - dbfs, -cfg["max_gain_db"], cfg["max_gain_db"]))
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak:

            ceiling_db = 20 * np.log10(cfg["peak_ceiling"] / peak)
            if ceiling_db < gain_db:
                gain_db, reason = float(ceiling_db), reason + ";peak_limited"
    output = (audio * 10 ** (gain_db / 20)).astype(np.float32)
    return output, dict(active_rms_dbfs_before=dbfs, gain_db=gain_db, normalization=reason)

# 마스킹음, 겹침, 긴 무음을 차례로 지우고 음량을 맞춘다.
def preprocess_audio(audio, sr, utterances, cfg):
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("유효한 모노 파형이 필요합니다")
    if not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("유효한 샘플레이트가 필요합니다")
    speakers, counts = prepare_intervals(utterances, sr, len(audio))

    caller, dispatcher = (interval_mask(speakers[k], len(audio)) for k in (1, 0))
    if not caller.any():
        raise ValueError(f"유효한 신고자 구간 없음: {counts}")
    tones = []
    if cfg["remove_tones"]:
        for start, end in sorted(set(speakers[1])):
            stats = tone_stats(audio[start:end], sr, cfg)
            if stats and stats["detected"]:
                tones.append(dict(source_start=start, source_end=end, **stats))
    tone_mask = interval_mask([(t["source_start"], t["source_end"]) for t in tones], len(audio))

    after_tone = caller & ~tone_mask

    overlap = after_tone & dispatcher & cfg["remove_overlap"]
    after_overlap, overlap_fallback = remove_mask(after_tone, overlap, cfg["min_remaining_sec"] * sr)
    cuts = long_silence_intervals(audio, mask_intervals(after_overlap), sr, cfg) if cfg["remove_long_silence"] else []
    silence = interval_mask(cuts, len(audio))

    keep, vad_fallback = remove_mask(after_overlap, silence,
        max(cfg["min_remaining_sec"] * sr, cfg["vad_min_keep_ratio"] * np.count_nonzero(after_overlap)))

    output, gain = normalize_gain(audio[keep].astype(np.float32), sr, cfg)
    peak = float(np.max(np.abs(output))) if len(output) else 0.0
    stages = dict(caller=caller, after_tone=after_tone, after_overlap=after_overlap, retained=keep)
    audit = {name+"_intervals": mask_intervals(mask) for name, mask in stages.items()}

    mapping, offset = [], 0
    for start, end in audit["retained_intervals"]:
        mapping.append(dict(source_start=start, source_end=end, output_start=offset, output_end=offset+end-start))
        offset += end-start
    audit.update(interval_unit="samples", interval_convention="[start, end)", mapping=mapping,
        tones=tones, tone_intervals=mask_intervals(tone_mask), silence_candidates=mask_intervals(silence),
        applied_overlap_cuts=mask_intervals(after_tone & ~after_overlap),
        applied_silence_cuts=mask_intervals(after_overlap & ~keep))
    sizes = dict(source=len(audio), caller=np.count_nonzero(caller), output=len(output),
        duplicate_caller=sum(b-a for a,b in speakers[1])-np.count_nonzero(caller),
        tone_removed=np.count_nonzero(caller & ~after_tone), overlap_candidate=np.count_nonzero(overlap),
        overlap_removed=np.count_nonzero(after_tone & ~after_overlap), vad_candidate=np.count_nonzero(silence),
        vad_removed=np.count_nonzero(after_overlap & ~keep))
    summary = {name+"_seconds": size/sr for name,size in sizes.items()}
    summary.update(status="empty_after_cleaning" if not len(output) else "silent_output" if peak <= 1e-8 else "ok",
        sample_rate=int(sr), source_samples=len(audio), output_samples=len(output), output_peak=peak,
        tone_count=len(tones), overlap_fallback=overlap_fallback, vad_fallback=vad_fallback,
        short_output=len(output) < cfg["min_remaining_sec"]*sr, **counts, **gain)
    return output, summary, audit
