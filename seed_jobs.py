"""Run this AFTER the server is up (`python -m uvicorn backend.main:app --reload`)
to pre-load the sample job postings from data/sample_jobs.json.

Usage:
    python seed_jobs.py
"""
import json
import requests

with open("data/sample_jobs.json") as f:
    jobs = json.load(f)

for job in jobs:
    r = requests.post("http://localhost:8000/api/jobs", json=job)
    print(job["title"], "->", r.status_code)
