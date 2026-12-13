# Small official Python image (the same Python version as the GitHub Actions workflow)
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/user

# Hugging Face Spaces run Docker containers as the user with id 1000, so create it and use its home folder
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Install the dependencies first (this layer is cached as long as requirements.txt does not change)
COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt

# Copy the app
COPY --chown=user app.py .
USER user

# Streamlit listens on port 8501 (declared as app_port in the README.md of the Space)
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
