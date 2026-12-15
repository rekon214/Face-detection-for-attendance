from django.urls import path
from . import views

urlpatterns = [
    path("", views.attendance_dashboard, name="attendance_dashboard"),
    path("enroll/", views.enroll_face_profile, name="enroll_face_profile"),
    path("api/recognize/", views.recognize_and_mark_attendance, name="recognize_and_mark_attendance"),
    path("api/attendance/today/", views.today_attendance_api, name="today_attendance_api"),
    path("attendance/today/export.csv", views.export_today_attendance_csv, name="export_today_attendance_csv"),
    path("profiles/<int:pk>/delete/", views.delete_face_profile, name="delete_face_profile"),
]