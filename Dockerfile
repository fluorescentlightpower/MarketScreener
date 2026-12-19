FROM python:3.13-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential
RUN pip wheel --no-deps -w /wheels uwsgi==2.0.31

FROM python:3.13-slim
WORKDIR /app
COPY --from=build /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir /wheels/*.whl -r requirements.txt
COPY app/ app/
COPY worker/ worker/
COPY src/ src/
COPY uwsgi.ini .
EXPOSE 3031
CMD ["uwsgi", "--ini", "uwsgi.ini"]
