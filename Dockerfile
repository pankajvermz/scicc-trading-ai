FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV SCICC_DB=/data/scicc.db
VOLUME /data
EXPOSE 8000
CMD ["python","main.py","serve"]
