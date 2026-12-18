#!/bin/bash
# Jalankan dashboard dari folder app/
cd "$(dirname "$0")" && python3 -m pip install -r requirements.txt && streamlit run app.py
