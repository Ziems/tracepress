# TracePress from this checkout, running `tracepress serve`. Built by docker-compose.yml.
FROM python:3.13-slim
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
EXPOSE 7700
CMD ["tracepress", "serve", "--host", "0.0.0.0", "--port", "7700"]
