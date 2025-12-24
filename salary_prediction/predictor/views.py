from django.shortcuts import render
from pyspark.sql import Row
from pyspark.sql.functions import col, when, lit
from .spark import get_model, spark
import math

# --- DANH SÁCH TOP JOB/LOCATION ---
TOP_JOBS = ['Data Engineer', 'Data Scientist', 'Data Analyst', 'Machine Learning Engineer', 'Research Scientist', 'Applied Scientist', 'Data Architect', 'Analytics Engineer', 'Research Engineer', 'Data Science', 'Business Intelligence Engineer', 'Data Manager', 'ML Engineer', 'Business Intelligence Analyst', 'Machine Learning Scientist', 'Research Analyst', 'Data Science Manager', 'AI Engineer', 'Business Intelligence', 'BI Developer']
TOP_LOCS = ['US', 'GB', 'CA', 'ES', 'DE', 'FR', 'IN', 'AU', 'NL', 'PT']


def predict_salary(request):
    context = {}

    if request.method == "POST":
        try:
            # 1. Nhận dữ liệu
            # Lưu ý: work_year cần ép kiểu số thực (float) giống lúc train
            input_data = {
                "work_year": request.POST.get("work_year", 2024),
                "job_title": request.POST.get("job_title"),
                "experience_level": request.POST.get("experience_level"),
                "company_size": request.POST.get("company_size"),
                "employment_type": request.POST.get("employment_type"),
                "remote_ratio": request.POST.get("remote_ratio", 0),
                "company_location": request.POST.get("company_location", "US"),
                "employee_residence": request.POST.get("employee_residence", "US")
            }

            # Chuyển input_data thành Row để tạo DataFrame (Lưu ý ép kiểu đúng)
            row = Row(
                work_year=float(input_data["work_year"]),
                job_title=input_data["job_title"],
                experience_level=input_data["experience_level"],
                company_size=input_data["company_size"],
                employment_type=input_data["employment_type"],
                remote_ratio=float(input_data["remote_ratio"]),
                company_location=input_data["company_location"],
                employee_residence=input_data["employee_residence"]
            )

            # 2. Tạo DataFrame
            df = spark.createDataFrame([row])

            # 3. TIỀN XỬ LÝ (FEATURE ENGINEERING) - BẮT BUỘC PHẢI CÓ
            # Logic này copy từ Notebook SparkSQLAnalysis1.ipynb

            # Xử lý Job Title (Gom nhóm Top 20)
            df = df.withColumn("job_title_opt",
                               when(col("job_title").isin(TOP_JOBS), col("job_title"))
                               .otherwise("Other"))

            # Xử lý Location (Gom nhóm Top 10)
            df = df.withColumn("location_opt",
                               when(col("company_location").isin(TOP_LOCS), col("company_location"))
                               .otherwise("Other"))

            # Chấm điểm kinh nghiệm (Experience Score)
            df = df.withColumn("exp_score",
                               when(col("experience_level") == "EN", 1)
                               .when(col("experience_level") == "MI", 2)
                               .when(col("experience_level") == "SE", 3)
                               .when(col("experience_level") == "EX", 4)
                               .otherwise(1))

            # Chấm điểm quy mô công ty (Size Score)
            df = df.withColumn("size_score",
                               when(col("company_size") == "S", 1)
                               .when(col("company_size") == "M", 2)
                               .when(col("company_size") == "L", 3)
                               .otherwise(2))

            # Ép kiểu dữ liệu số cho khớp với VectorAssembler
            df = df.withColumn("work_year", col("work_year").cast("double")) \
                .withColumn("remote_ratio", col("remote_ratio").cast("double"))

            # 4. DỰ ĐOÁN
            model = get_model()
            predictions = model.transform(df)

            # Lấy giá trị dự đoán (đang ở dạng Logarit)
            log_prediction = predictions.select("prediction").collect()[0][0]

            # 5. CHUYỂN ĐỔI NGƯỢC: Log -> USD thực tế
            # Công thức: salary = exp(prediction) - 1
            real_salary = math.exp(log_prediction) - 1

            context["salary"] = f"{int(real_salary):,}"
            context["input_details"] = input_data
            context["success"] = True

            print(f"✅ Dự đoán thành công: {context['salary']} USD")

        except Exception as e:
            print("❌ Lỗi khi dự đoán:", e)
            context["error"] = str(e)

    # Trả kết quả về template
    return render(request, "predict.html", context)