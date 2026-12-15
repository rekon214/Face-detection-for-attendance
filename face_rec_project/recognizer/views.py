import base64
import csv
import json
import math
from decimal import Decimal, InvalidOperation

from django.contrib import messages
from django.core.files.base import ContentFile
from django.db.models import Q
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import AttendanceRecord, FaceProfile
from .opencv_recognizer import recognize_face_from_bytes

MIN_CONFIDENCE = Decimal("60.00")
MIN_COSINE_SIMILARITY = 0.55


def _parse_request_data(request):
    if request.content_type and "application/json" in request.content_type:
        try:
            return json.loads(request.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
    return request.POST


def _decode_base64_image(image_data):
    """Accepts a raw base64 string or a 'data:image/...;base64,...' data URL."""
    if not image_data or not isinstance(image_data, str):
        return None
    if "," in image_data:
        _, encoded = image_data.split(",", 1)
    else:
        encoded = image_data
    try:
        raw_bytes = base64.b64decode(encoded, validate=True)
        return ContentFile(raw_bytes, name="face_capture.jpg")
    except Exception:
        return None


def _sanitize_csv_cell(value):
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


def _cosine_similarity(vec_a, vec_b):
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return None
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return dot / (norm_a * norm_b)


def _match_profile_by_encoding(query_vector):
    """Finds the best-matching active FaceProfile for a face embedding vector."""
    best_profile = None
    best_score = -1.0

    for profile in FaceProfile.objects.filter(is_active=True):
        stored_vec = profile.get_encoding()
        sim = _cosine_similarity(query_vector, stored_vec)
        if sim is not None and sim > best_score:
            best_score = sim
            best_profile = profile

    if best_profile and best_score >= MIN_COSINE_SIMILARITY:
        confidence_pct = max(0.0, min(100.0, best_score * 100.0))
        return best_profile, Decimal(f"{confidence_pct:.2f}")
    return None, None


def _record_face_attendance(profile, source, confidence):
    """Records attendance strictly for a verified, active FaceProfile."""
    if not profile or not profile.is_active:
        return None, False

    today = timezone.localdate()
    existing = (
        AttendanceRecord.objects.filter(
            Q(date=today) & (Q(profile=profile) | Q(person_name__iexact=profile.name))
        )
        .order_by("-marked_at")
        .first()
    )
    if existing:
        return existing, False

    record = AttendanceRecord.objects.create(
        profile=profile,
        person_name=profile.name,
        status="Present",
        source=(source or "OpenCV Face Recognition")[:80],
        confidence=confidence,
    )
    return record, True


def attendance_dashboard(request):
    today = timezone.localdate()
    profiles = list(FaceProfile.objects.filter(is_active=True).order_by("name"))
    records_today = list(
        AttendanceRecord.objects.filter(date=today)
        .select_related("profile")
        .order_by("-marked_at")[:100]
    )
    recent_records = list(
        AttendanceRecord.objects.select_related("profile")
        .order_by("-date", "-marked_at")[:50]
    )

    context = {
        "today_date": today,
        "profiles": profiles,
        "records_today": records_today,
        "recent_records": recent_records,
    }
    return render(request, "recognizer/attendance_dashboard.html", context)


@require_POST
def enroll_face_profile(request):
    data = _parse_request_data(request)
    name = str(data.get("name", "")).strip()
    role_or_id = str(
        data.get("role_or_id") or data.get("employee_or_roll_id") or ""
    ).strip()
    encoding_raw = data.get("face_encoding", "")

    if not name:
        if request.content_type and "application/json" in request.content_type:
            return JsonResponse({"ok": False, "error": "Name is required."}, status=400)
        messages.error(request, "Please enter a person's name to enroll.")
        return redirect("attendance_dashboard")

    profile, created = FaceProfile.objects.get_or_create(
        name=name,
        defaults={"role_or_id": role_or_id, "is_active": True},
    )
    if not created:
        if role_or_id:
            profile.role_or_id = role_or_id
        profile.is_active = True

    if isinstance(encoding_raw, (list, tuple)):
        profile.set_encoding(encoding_raw)
    elif isinstance(encoding_raw, str) and encoding_raw.strip():
        try:
            parsed = json.loads(encoding_raw)
            if isinstance(parsed, list):
                profile.set_encoding(parsed)
            else:
                profile.face_encoding = encoding_raw.strip()
        except json.JSONDecodeError:
            profile.face_encoding = encoding_raw.strip()

    uploaded_file = request.FILES.get("face_image")
    if uploaded_file:
        profile.face_image = uploaded_file
    else:
        decoded_img = _decode_base64_image(data.get("image_base64"))
        if decoded_img:
            profile.face_image.save(
                f"{profile.pk or 'face'}_{timezone.now().strftime('%Y%m%d%H%M%S')}.jpg",
                decoded_img,
                save=False,
            )

    profile.save()

    if request.content_type and "application/json" in request.content_type:
        return JsonResponse({
            "ok": True,
            "created": created,
            "profile_id": profile.pk,
            "name": profile.name,
            "message": f"Face profile {'enrolled' if created else 'updated'} for {profile.name}.",
        })

    messages.success(
        request,
        f"Face profile {'enrolled' if created else 'updated'} for {profile.name}.",
    )
    return redirect("attendance_dashboard")


@require_POST
def recognize_and_mark_attendance(request):
    """
    Marks attendance ONLY when a face is recognized against an active FaceProfile.
    Supports:
      1. `query_encoding` (embedding vector) matched against active FaceProfile encodings.
      2. Frame/image (`face_image`, `snapshot`, `image_base64`, `snapshot_base64`) matched via OpenCV.
      3. Verified recognition payload (`face_verified=True` + `confidence` >= MIN_CONFIDENCE
         + `profile_id` or `person_name` matching an active FaceProfile).
    """
    data = _parse_request_data(request)
    source = str(data.get("source") or "OpenCV Face Recognition").strip()
    face_verified = bool(
        data.get("face_verified") is True
        or str(data.get("face_verified", "")).lower() == "true"
    )

    raw_conf = data.get("confidence", "0.00")
    try:
        confidence = Decimal(str(raw_conf)).quantize(Decimal("0.01"))
    except InvalidOperation:
        confidence = Decimal("0.00")

    matched_profile = None
    matched_confidence = None

    # 1. Match embedding vector if provided
    query_encoding = data.get("query_encoding")
    if isinstance(query_encoding, str) and query_encoding.strip():
        try:
            query_encoding = json.loads(query_encoding)
        except json.JSONDecodeError:
            query_encoding = None

    if isinstance(query_encoding, list) and query_encoding:
        matched_profile, matched_confidence = _match_profile_by_encoding(query_encoding)
        if not matched_profile:
            return JsonResponse(
                {"ok": False, "error": "Face not recognized. Attendance not marked."},
                status=403,
            )

    # 2. Match image/frame via OpenCV if provided
    if not matched_profile:
        img_file = (
            request.FILES.get("face_image")
            or request.FILES.get("snapshot")
            or _decode_base64_image(
                data.get("image_base64") or data.get("snapshot_base64")
            )
        )
        if img_file:
            if hasattr(img_file, "seek"):
                img_file.seek(0)
            raw_bytes = img_file.read()
            matched_profile, op_conf, op_err = recognize_face_from_bytes(raw_bytes)
            if not matched_profile:
                return JsonResponse(
                    {
                        "ok": False,
                        "error": op_err or "Face not recognized by OpenCV. Attendance not marked.",
                    },
                    status=403,
                )
            matched_confidence = Decimal(str(op_conf))

    # 3. Require explicit face_verified=True + active profile + confidence threshold
    if not matched_profile:
        if not face_verified:
            return JsonResponse(
                {
                    "ok": False,
                    "error": "Face recognition required. Attendance is only marked when a face is recognized.",
                },
                status=403,
            )
        if confidence < MIN_CONFIDENCE:
            return JsonResponse(
                {
                    "ok": False,
                    "error": f"Recognition confidence ({confidence}%) below minimum threshold ({MIN_CONFIDENCE}%).",
                },
                status=403,
            )

        profile_id = data.get("profile_id")
        person_name = str(data.get("person_name") or data.get("name") or "").strip()

        if profile_id:
            matched_profile = FaceProfile.objects.filter(pk=profile_id, is_active=True).first()
        elif person_name:
            matched_profile = FaceProfile.objects.filter(
                name__iexact=person_name, is_active=True
            ).first()

        matched_confidence = confidence

    if not matched_profile:
        return JsonResponse(
            {
                "ok": False,
                "error": "No matching enrolled face profile found. Attendance not marked.",
            },
            status=404,
        )

    record, newly_created = _record_face_attendance(
        profile=matched_profile,
        source=source,
        confidence=matched_confidence,
    )
    if not record:
        return JsonResponse(
            {"ok": False, "error": "Unable to record attendance."},
            status=400,
        )

    local_time = timezone.localtime(record.marked_at).strftime("%I:%M:%S %p")
    msg = (
        f"Face recognized: {record.person_name} ({record.confidence}%). Attendance marked at {local_time}."
        if newly_created
        else f"Face recognized: {record.person_name}. Attendance already marked today at {local_time}."
    )

    return JsonResponse({
        "ok": True,
        "newly_created": newly_created,
        "already_marked": not newly_created,
        "record_id": record.pk,
        "person_name": record.person_name,
        "attendance_date": str(record.date),
        "recognized_at": local_time,
        "source": record.source,
        "confidence": str(record.confidence),
        "message": msg,
    })


def today_attendance_api(request):
    today = timezone.localdate()
    qs = (
        AttendanceRecord.objects.filter(date=today)
        .select_related("profile")
        .order_by("-marked_at")[:100]
    )
    items = [
        {
            "id": r.pk,
            "person_name": r.person_name,
            "attendance_date": str(r.date),
            "recognized_at": timezone.localtime(r.marked_at).strftime("%I:%M:%S %p"),
            "source": r.source,
            "confidence": str(r.confidence),
        }
        for r in qs
    ]
    return JsonResponse({"ok": True, "date": str(today), "records": items})


def export_today_attendance_csv(request):
    today = timezone.localdate()
    records = (
        AttendanceRecord.objects.filter(date=today)
        .select_related("profile")
        .order_by("-marked_at")
    )

    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="attendance_{today}.csv"'

    writer = csv.writer(response)
    writer.writerow([
        "Person Name",
        "Role / ID",
        "Date",
        "Time Marked",
        "Status",
        "Source",
        "Confidence (%)",
    ])

    for rec in records:
        role_or_id = rec.profile.role_or_id if rec.profile else ""
        marked_time = timezone.localtime(rec.marked_at).strftime("%H:%M:%S")
        writer.writerow([
            _sanitize_csv_cell(rec.person_name),
            _sanitize_csv_cell(role_or_id),
            rec.date.isoformat(),
            marked_time,
            _sanitize_csv_cell(rec.status),
            _sanitize_csv_cell(rec.source),
            rec.confidence,
        ])

    return response


@require_POST
def delete_face_profile(request, pk):
    profile = get_object_or_404(FaceProfile, pk=pk)
    name = profile.name
    profile.delete()
    messages.info(request, f"Removed face profile for {name}.")
    return redirect("attendance_dashboard")