from django.contrib import admin

from .models import AttendanceRecord, FaceProfile


@admin.register(FaceProfile)
class FaceProfileAdmin(admin.ModelAdmin):
    list_display = ("name", "user", "role_or_id", "is_active", "created_at")
    list_filter = ("is_active", "created_at")
    search_fields = ("name", "role_or_id", "user__username", "user__email")
    readonly_fields = ("created_at", "updated_at")
    ordering = ("name",)


@admin.register(AttendanceRecord)
class AttendanceRecordAdmin(admin.ModelAdmin):
    list_display = ("person_name", "profile", "source", "date", "marked_at", "status", "confidence")
    list_filter = ("date", "status", "source")
    search_fields = ("person_name", "profile__name", "profile__role_or_id")
    autocomplete_fields = ("profile",)
    readonly_fields = ("marked_at",)
    date_hierarchy = "date"
    ordering = ("-date", "-marked_at")