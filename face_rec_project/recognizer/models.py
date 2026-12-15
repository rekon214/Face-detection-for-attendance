import json
from decimal import Decimal

from django.conf import settings
from django.db import models
from django.utils import timezone


class FaceProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="face_profile",
    )
    name = models.CharField(max_length=150)
    role_or_id = models.CharField(max_length=60, blank=True)
    face_image = models.ImageField(upload_to="faces/", blank=True, null=True)
    face_encoding = models.TextField(
        blank=True,
        help_text="JSON-serialized face encoding or landmark vector",
    )
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    @property
    def employee_or_roll_id(self):
        return self.role_or_id

    @employee_or_roll_id.setter
    def employee_or_roll_id(self, value):
        self.role_or_id = value

    def set_encoding(self, vector):
        self.face_encoding = json.dumps([float(x) for x in vector])

    def get_encoding(self):
        if not self.face_encoding:
            return []
        try:
            return json.loads(self.face_encoding)
        except json.JSONDecodeError:
            return []

    def __str__(self):
        return self.name


class AttendanceRecord(models.Model):
    STATUS_CHOICES = [
        ("Present", "Present"),
        ("Late", "Late"),
        ("Excused", "Excused"),
    ]

    profile = models.ForeignKey(
        FaceProfile,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="attendance_records",
    )
    person_name = models.CharField(max_length=150, default="Unknown")
    date = models.DateField(default=timezone.localdate, db_index=True)
    marked_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="Present")
    source = models.CharField(max_length=80, default="Live Facecam")
    confidence = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        default=Decimal("95.00"),
    )

    class Meta:
        ordering = ["-date", "-marked_at"]

    @property
    def face_profile(self):
        return self.profile

    @face_profile.setter
    def face_profile(self, value):
        self.profile = value

    @property
    def attendance_date(self):
        return self.date

    @property
    def recognized_at(self):
        return self.marked_at

    def __str__(self):
        return f"{self.person_name} — {self.date} ({self.status})"