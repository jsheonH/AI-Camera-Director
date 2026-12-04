FROM python:3.11-slim
WORKDIR /app
COPY ai_camera_director/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
WORKDIR /app/ai_camera_director
ENV DIRECTOR_HOSTED=1 DIRECTOR_DATA_DIR=/data
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
