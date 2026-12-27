from django.urls import path

from transcriber import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/jobs", views.create_job, name="create_job"),
    path("api/jobs/<str:job_id>", views.job, name="job"),
    path("api/jobs/<str:job_id>/<str:fmt>", views.download, name="download"),
    path("up", views.up, name="up"),
]
