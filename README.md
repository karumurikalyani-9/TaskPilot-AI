# TaskPilot AI

An AI-powered research agent built for the Edvinci AI Hackathon 2026 — Open Innovation Track.

## Problem
Researching a topic manually requires searching multiple websites, checking information, comparing sources and preparing reports.

## Solution
TaskPilot AI accepts a natural-language research request and performs a multi-step research workflow.

## Features
- Natural-language task input
- AI-generated execution plan
- Parallel web searches using Tavily
- Research analysis using Google Gemini
- Source-linked research reports
- Evidence excerpt matching
- Citation consistency self-check
- Background task execution and progress updates

## Technology
- Python
- Flask
- Google Gemini API
- Tavily Search API
- HTML, CSS and JavaScript

## Setup
1. Clone the repository.
2. Create a virtual environment using: python -m venv venv
3. Activate it: .\venv\Scripts\Activate.ps1
4. Install dependencies: python -m pip install -r requirements.txt
5. Create a .env file using .env.example as a template.
6. Add your Gemini and Groq API keys (at least one AI provider) and your Tavily API key to .env.
7. Start the application: python app.py
8. Open http://127.0.0.1:5000

## Accuracy and Limitations
Evidence matching checks whether excerpts appear in retrieved text. Citation self-check checks citation consistency. Neither independently proves that a claim is true. Always consult original sources for important decisions.

## Security
API keys are stored in environment variables. Never publish your .env file or API keys.

## Intended Users
Students, researchers and anyone who needs help with multi-step web research.
