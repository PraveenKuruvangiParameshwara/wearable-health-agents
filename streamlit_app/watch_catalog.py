"""Watch-model gallery data: original schematic SVG renderings (not
Apple product photography) plus the full feature catalog with per-model
availability and a plain-language description of each feature's
"nature" — what it senses, how it's computed, and why it matters.
"""
from __future__ import annotations

from config.settings import DEVICE_FEATURES

WATCH_VISUALS = {
    "Apple Watch SE 3": {"case": "#8e8e93", "band": "#c7c7cc", "accent": "#5ac8fa", "price": "$229"},
    "Apple Watch Series 12": {"case": "#d6d2c4", "band": "#1c1c1e", "accent": "#ff9f0a", "price": "$329"},
    "Apple Watch Ultra 4": {"case": "#b8883d", "band": "#2c2c2e", "accent": "#ff453a", "price": "$799"},
}

WATCH_TAGLINES = {
    "Apple Watch SE 3": "Core essentials at a lower price — no ECG, Blood Oxygen, or hypertension alerts.",
    "Apple Watch Series 12": "Balanced everyday flagship with the full diagnostic sensor suite.",
    "Apple Watch Ultra 4": "Endurance & adventure build — satellite connectivity, 50h battery, dive-rated.",
}

FEATURE_CATALOG = {
    "hrv_tracking": {"label": "HRV Tracking", "category": "Health & Wellness", "icon": "📈",
        "nature": "Measures beat-to-beat variation in heart rate (SDNN) via the optical sensor during sleep. Rising/falling trend vs. a personal 30-day baseline reflects autonomic recovery, not a single absolute number."},
    "irregular_rhythm_alerts": {"label": "Irregular Rhythm Alerts", "category": "Health & Wellness", "icon": "💓",
        "nature": "Passively analyzes pulse pattern regularity in the background; surfaces a notification after repeated detections of a pattern suggestive of AFib. Informational, not diagnostic."},
    "wrist_temperature": {"label": "Wrist Temperature Sensing", "category": "Health & Wellness", "icon": "🌡️",
        "nature": "Infrared sensor tracks overnight wrist-skin temperature deviation from a nightly baseline, used for retrospective ovulation estimation and cycle-phase tracking."},
    "sleep_apnea_notifications": {"label": "Sleep Apnea Notifications", "category": "Health & Wellness", "icon": "😴",
        "nature": "Detects patterns of repeated shallow-breathing-related wrist disturbances over 30 nights and flags signs consistent with moderate-to-severe sleep apnea for clinical follow-up."},
    "readiness_score": {"label": "0-10 Readiness Score", "category": "Health & Wellness", "icon": "⚡",
        "nature": "A composite 0-10 score blending last night's sleep, today's HRV/resting-HR vs. baseline, and recent training load — a same-day guide for how hard to train, recomputed daily."},
    "ecg": {"label": "ECG App", "category": "Advanced Diagnostics", "icon": "🫀",
        "nature": "Electrodes in the Digital Crown and back crystal capture a 30-second single-lead waveform, classified as Sinus Rhythm, AFib, Inconclusive, or Low/High Heart Rate."},
    "blood_oxygen": {"label": "Blood Oxygen App", "category": "Advanced Diagnostics", "icon": "🩸",
        "nature": "Red and infrared LEDs measure light absorption through wrist blood vessels to estimate SpO2 (blood oxygen saturation) on demand or periodically in the background."},
    "hypertension_notifications": {"label": "Hypertension Notifications", "category": "Advanced Diagnostics", "icon": "🩺",
        "nature": "Analyzes optical heart-sensor signal patterns over time (not a single cuff reading) to flag signs consistent with chronic high blood pressure, prompting a validated follow-up measurement."},
    "sleep_stages": {"label": "Sleep Stages", "category": "Health & Wellness", "icon": "🌙",
        "nature": "Motion + heart-rate signals during a sleep session are classified into Awake / REM / Core / Deep stages each night, rolled up into a 0-100 sleep score."},
    "cycle_insights": {"label": "Cycle Tracking & Insights", "category": "Health & Wellness", "icon": "🌸",
        "nature": "Combines logged cycle data with wrist temperature deviation to estimate cycle phase and retrospective ovulation window."},
    "activity_rings": {"label": "Activity Rings", "category": "Everyday Controls & Extras", "icon": "⭕",
        "nature": "Three concentric daily goals — Move (active calories), Exercise (minutes at brisk effort), Stand (hours with 1+ min standing) — closed when each ring reaches 100%."},
    "workouts": {"label": "Workout Tracking", "category": "Everyday Controls & Extras", "icon": "🏃",
        "nature": "Per-session GPS pace/route, heart-rate zones, and calorie estimation across 80+ workout types, auto-detected or manually started."},
    "mobility_metrics": {"label": "Mobility Metrics", "category": "Health & Wellness", "icon": "🚶",
        "nature": "Walking speed, step length, double-support time, and walking asymmetry are derived from accelerometer/gyroscope data during normal walking — early indicators of fall risk."},
    "vo2_max": {"label": "VO2 Max (Cardio Fitness)", "category": "Health & Wellness", "icon": "🫁",
        "nature": "Estimated from outdoor walk/run GPS pace combined with heart-rate response, classified as Low/Below Average/Above Average/High relative to age and sex norms."},
    "fall_detection": {"label": "Fall Detection", "category": "Safety & Connectivity", "icon": "🆘",
        "nature": "Accelerometer + gyroscope detect the signature of a hard fall; if the wearer stays immobile afterward, the watch can auto-dial emergency services and alert contacts."},
    "crash_detection": {"label": "Crash Detection", "category": "Safety & Connectivity", "icon": "🚗",
        "nature": "Uses motion sensors and (on iPhone-paired models) microphone/barometer data to detect severe vehicle-crash dynamics and trigger an emergency call."},
    "emergency_sos": {"label": "Emergency SOS", "category": "Safety & Connectivity", "icon": "🚨",
        "nature": "Manually triggered by a side-button press sequence; dials local emergency services and shares location with emergency contacts."},
    "satellite": {"label": "Satellite Connectivity", "category": "Safety & Connectivity", "icon": "🛰️",
        "nature": "Ultra 4 only: connects directly to satellites for SOS, Messages, and Find My when there's no cellular or Wi-Fi coverage — built for off-grid use."},
    "check_in": {"label": "Check In", "category": "Safety & Connectivity", "icon": "📍",
        "nature": "Automatically notifies a trusted contact if the wearer hasn't reached an expected destination by an expected time, sharing location/battery/signal if they don't respond."},
    "always_on_display": {"label": "Always-On Retina Display", "category": "Everyday Controls & Extras", "icon": "🔆",
        "nature": "Dims rather than blanks the display when the wrist lowers, so the watch face and complications stay glanceable; brightness scales with ambient light up to the model's peak nits."},
    "double_tap_gesture": {"label": "Double-Tap & Wrist-Flip Gestures", "category": "Everyday Controls & Extras", "icon": "👆",
        "nature": "The in-package accelerometer, gyroscope, and optical heart sensor detect a thumb-and-index double tap or a wrist flip to scroll, answer calls, control media, or dismiss alerts hands-free."},
    "siri_ai": {"label": "Siri AI & Audio Intelligence", "category": "Everyday Controls & Extras", "icon": "🗣️",
        "nature": "On-device + cloud AI handles natural-language requests and can summarize notifications or transcribe/translate nearby audio via Audio Intelligence."},
    "health_age": {"label": "Health Age", "category": "Health & Wellness", "icon": "🧬",
        "nature": "The redesigned Health app (rolling out late 2026) estimates a 'health age' from longitudinal activity, sleep, and vitals trends — a single number meant to motivate behavior change, not a clinical biomarker."},
    "ai_summaries": {"label": "AI Health Summaries", "category": "Health & Wellness", "icon": "🧠",
        "nature": "Generates a natural-language weekly/monthly summary of trends across sleep, activity, and vitals, highlighting what changed and why it might matter."},
}


def feature_available(feature_key: str, device_model: str) -> bool:
    tier_gated = {
        "ecg": "ecg", "blood_oxygen": "blood_oxygen",
        "hypertension_notifications": "hypertension_notifications",
        "satellite": "satellite", "always_on_display": "always_on_display",
    }
    if feature_key in tier_gated:
        return DEVICE_FEATURES[device_model][tier_gated[feature_key]]
    return True


def features_for_model(device_model: str) -> list[str]:
    return [k for k in FEATURE_CATALOG if feature_available(k, device_model)]


def watch_svg(device_model: str, width: int = 170) -> str:
    v = WATCH_VISUALS[device_model]
    is_ultra = "Ultra" in device_model
    case_rx = 34 if is_ultra else 44
    return f"""
    <svg width="{width}" height="{width*1.25:.0f}" viewBox="0 0 170 210" xmlns="http://www.w3.org/2000/svg">
      <rect x="55" y="2" width="60" height="22" rx="8" fill="{v['band']}"/>
      <rect x="55" y="186" width="60" height="22" rx="8" fill="{v['band']}"/>
      <rect x="15" y="20" width="140" height="170" rx="{case_rx}" fill="{v['case']}" stroke="{v['accent']}" stroke-width="{5 if is_ultra else 2}"/>
      <rect x="30" y="35" width="110" height="140" rx="{case_rx-14}" fill="#0b0b0c"/>
      <circle cx="85" cy="105" r="38" fill="none" stroke="{v['accent']}" stroke-width="6" opacity="0.9"/>
      <circle cx="85" cy="105" r="26" fill="none" stroke="#30d158" stroke-width="5" opacity="0.8"/>
      <circle cx="85" cy="105" r="15" fill="none" stroke="#0a84ff" stroke-width="4" opacity="0.8"/>
      <circle cx="150" cy="95" r="7" fill="{v['accent']}"/>
      {'<circle cx="150" cy="115" r="5" fill="#ff453a"/>' if is_ultra else ''}
    </svg>
    """
