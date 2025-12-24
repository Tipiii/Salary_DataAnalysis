from django.urls import path
from .views import predict_salary

urlpatterns = [
    path("", predict_salary, name="predict_salary"),
]