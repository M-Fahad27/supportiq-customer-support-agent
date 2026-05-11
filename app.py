import os
import re
import uuid
import json
import hmac
import requests
import pandas as pd
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import streamlit.components.v1 as components

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "supportiq_kb")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

AUTH_USERNAME = os.getenv("AUTH_USERNAME")
AUTH_PASSWORD = os.getenv("AUTH_PASSWORD")


# --------------------------------------------------
# Streamlit page setup
# --------------------------------------------------

st.set_page_config(
    page_title="SupportIQ",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Premium UI Styling
# --------------------------------------------------


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(0, 255, 255, 0.16), transparent 32%),
                radial-gradient(circle at top right, rgba(124, 58, 237, 0.22), transparent 35%),
                radial-gradient(circle at bottom left, rgba(14, 165, 233, 0.14), transparent 28%),
                linear-gradient(135deg, #020617 0%, #07111f 45%, #020617 100%);
            color: #f8fafc;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 4rem;
            max-width: 1550px;
        }

        section[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(15, 23, 42, 0.98), rgba(2, 6, 23, 0.98));
            border-right: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 12px 0 35px rgba(0, 0, 0, 0.35);
        }

        section[data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        .supportiq-hero {
            position: relative;
            overflow: hidden;
            padding: 34px 36px;
            border-radius: 30px;
            background:
                linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.62)),
                radial-gradient(circle at 20% 20%, rgba(56, 189, 248, 0.25), transparent 35%),
                radial-gradient(circle at 85% 30%, rgba(168, 85, 247, 0.24), transparent 35%);
            border: 1px solid rgba(148, 163, 184, 0.24);
            box-shadow:
                0 28px 70px rgba(0, 0, 0, 0.45),
                inset 0 1px 0 rgba(255, 255, 255, 0.08);
            margin-bottom: 26px;
        }

        .supportiq-hero::before {
            content: "";
            position: absolute;
            width: 360px;
            height: 360px;
            right: -120px;
            top: -120px;
            background: conic-gradient(from 180deg, #22d3ee, #8b5cf6, #ec4899, #22d3ee);
            opacity: 0.18;
            filter: blur(18px);
            animation: rotateGlow 9s linear infinite;
        }

        .supportiq-hero::after {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px),
                linear-gradient(90deg, rgba(148, 163, 184, 0.06) 1px, transparent 1px);
            background-size: 34px 34px;
            mask-image: linear-gradient(to bottom, black, transparent);
            pointer-events: none;
        }

        @keyframes rotateGlow {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }

        .hero-content {
            position: relative;
            z-index: 2;
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 8px 14px;
            border-radius: 999px;
            background: rgba(34, 211, 238, 0.10);
            color: #67e8f9;
            border: 1px solid rgba(103, 232, 249, 0.25);
            font-size: 13px;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 18px;
        }

        .hero-title {
            font-size: clamp(38px, 5vw, 76px);
            line-height: 0.95;
            font-weight: 900;
            letter-spacing: -0.06em;
            margin: 0;
            background: linear-gradient(90deg, #ffffff, #67e8f9, #a78bfa, #ffffff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            max-width: 920px;
            color: #cbd5e1;
            font-size: 18px;
            line-height: 1.65;
            margin-top: 18px;
            margin-bottom: 26px;
        }

        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }

        .hero-badge {
            padding: 9px 13px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #e2e8f0;
            font-size: 13px;
            font-weight: 700;
            backdrop-filter: blur(16px);
        }

        .glass-card {
            background:
                linear-gradient(145deg, rgba(15, 23, 42, 0.72), rgba(30, 41, 59, 0.42));
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 24px;
            padding: 22px;
            box-shadow:
                0 20px 50px rgba(0, 0, 0, 0.28),
                inset 0 1px 0 rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(20px);
            transition: all 0.25s ease;
        }

        .glass-card:hover {
            transform: translateY(-3px);
            border-color: rgba(103, 232, 249, 0.36);
            box-shadow:
                0 24px 60px rgba(0, 0, 0, 0.36),
                0 0 35px rgba(34, 211, 238, 0.08);
        }

        .status-card {
            min-height: 132px;
        }

        .status-icon {
            width: 42px;
            height: 42px;
            border-radius: 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, rgba(34, 211, 238, 0.22), rgba(139, 92, 246, 0.20));
            border: 1px solid rgba(103, 232, 249, 0.24);
            font-size: 22px;
            margin-bottom: 14px;
        }

        .status-label {
            color: #94a3b8;
            font-size: 13px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .status-value {
            color: #f8fafc;
            font-size: 23px;
            font-weight: 900;
            margin-top: 4px;
            letter-spacing: -0.03em;
            overflow-wrap: anywhere;
        }

        .status-note {
            color: #94a3b8;
            font-size: 13px;
            margin-top: 6px;
        }

        .section-title {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: 26px 0 14px 0;
            font-size: 24px;
            font-weight: 900;
            letter-spacing: -0.03em;
            color: #f8fafc;
        }

        .section-title span {
            background: linear-gradient(135deg, rgba(34, 211, 238, 0.18), rgba(139, 92, 246, 0.18));
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 14px;
            padding: 8px 10px;
        }

        .pipeline {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 22px;
        }

        .pipeline-step {
            position: relative;
            padding: 18px;
            min-height: 112px;
            border-radius: 20px;
            background: rgba(15, 23, 42, 0.64);
            border: 1px solid rgba(148, 163, 184, 0.18);
            overflow: hidden;
            box-shadow: 0 16px 35px rgba(0,0,0,0.18);
        }

        .pipeline-step::after {
            content: "";
            position: absolute;
            inset: auto -20px -40px auto;
            width: 110px;
            height: 110px;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.18), transparent 65%);
        }

        .pipeline-number {
            color: #67e8f9;
            font-size: 12px;
            font-weight: 900;
            letter-spacing: 0.12em;
            margin-bottom: 8px;
        }

        .pipeline-title {
            color: #f8fafc;
            font-size: 16px;
            font-weight: 900;
            margin-bottom: 6px;
        }

        .pipeline-desc {
            color: #94a3b8;
            font-size: 13px;
            line-height: 1.45;
        }

        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.70);
            border: 1px solid rgba(148, 163, 184, 0.20);
            padding: 18px;
            border-radius: 20px;
            box-shadow: 0 16px 35px rgba(0, 0, 0, 0.20);
        }

        div[data-testid="stMetric"] label {
            color: #94a3b8 !important;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f8fafc !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 20px;
            padding: 8px;
            backdrop-filter: blur(14px);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 15px;
            padding: 12px 16px;
            color: #cbd5e1;
            font-weight: 800;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(34, 211, 238, 0.20), rgba(139, 92, 246, 0.22));
            color: #ffffff !important;
            border: 1px solid rgba(103, 232, 249, 0.30);
        }

        div[data-testid="stChatMessage"] {
            background: rgba(15, 23, 42, 0.62);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 22px;
            padding: 14px;
            margin-bottom: 14px;
            box-shadow: 0 14px 30px rgba(0, 0, 0, 0.18);
        }

        div[data-testid="stChatInput"] {
            background: rgba(15, 23, 42, 0.92);
            border-radius: 20px;
            border: 1px solid rgba(103, 232, 249, 0.20);
        }

        textarea, input {
            border-radius: 16px !important;
        }

        .stButton > button {
            border-radius: 15px;
            border: 1px solid rgba(103, 232, 249, 0.28);
            background:
                linear-gradient(135deg, rgba(34, 211, 238, 0.16), rgba(139, 92, 246, 0.18));
            color: #f8fafc;
            font-weight: 800;
            padding: 0.65rem 1rem;
            transition: all 0.22s ease;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            border-color: rgba(103, 232, 249, 0.60);
            box-shadow: 0 0 28px rgba(34, 211, 238, 0.18);
            color: #ffffff;
        }

        .stDownloadButton > button {
            border-radius: 15px;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.20), rgba(34, 211, 238, 0.16));
            border: 1px solid rgba(52, 211, 153, 0.28);
            color: #ffffff;
            font-weight: 800;
        }

        div[data-testid="stDataFrame"] {
            border-radius: 22px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 20px 45px rgba(0,0,0,0.25);
        }

        .sidebar-brand {
            padding: 18px;
            border-radius: 22px;
            background:
                radial-gradient(circle at top left, rgba(34, 211, 238, 0.22), transparent 45%),
                linear-gradient(135deg, rgba(15, 23, 42, 0.95), rgba(30, 41, 59, 0.78));
            border: 1px solid rgba(148, 163, 184, 0.20);
            margin-bottom: 18px;
        }

        .sidebar-brand-title {
            font-size: 25px;
            font-weight: 900;
            letter-spacing: -0.05em;
            background: linear-gradient(90deg, #fff, #67e8f9, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .sidebar-brand-sub {
            color: #94a3b8;
            font-size: 13px;
            margin-top: 5px;
        }

        .pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 800;
            margin: 3px 4px 3px 0;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #e2e8f0;
        }

        .pill.green {
            color: #86efac;
            border-color: rgba(134, 239, 172, 0.28);
            background: rgba(34, 197, 94, 0.10);
        }

        .pill.cyan {
            color: #67e8f9;
            border-color: rgba(103, 232, 249, 0.28);
            background: rgba(34, 211, 238, 0.10);
        }

        .pill.purple {
            color: #c4b5fd;
            border-color: rgba(196, 181, 253, 0.28);
            background: rgba(139, 92, 246, 0.12);
        }

        @media (max-width: 1100px) {
            .pipeline {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 700px) {
            .pipeline {
                grid-template-columns: 1fr;
            }
            .supportiq-hero {
                padding: 26px 22px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_login_css():
    st.markdown(
        """
        <style>
        .login-screen {
            min-height: 78vh;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            overflow: hidden;
            padding: 30px 0;
        }

        .login-bg-orb {
            position: absolute;
            border-radius: 999px;
            filter: blur(8px);
            opacity: 0.45;
            animation: floatOrb 8s ease-in-out infinite;
            pointer-events: none;
        }

        .orb-one {
            width: 280px;
            height: 280px;
            left: 5%;
            top: 8%;
            background: radial-gradient(circle, rgba(34, 211, 238, 0.36), transparent 65%);
        }

        .orb-two {
            width: 360px;
            height: 360px;
            right: 4%;
            top: 18%;
            background: radial-gradient(circle, rgba(139, 92, 246, 0.34), transparent 65%);
            animation-delay: -2s;
        }

        .orb-three {
            width: 230px;
            height: 230px;
            bottom: 5%;
            left: 38%;
            background: radial-gradient(circle, rgba(236, 72, 153, 0.22), transparent 65%);
            animation-delay: -4s;
        }

        @keyframes floatOrb {
            0%, 100% {
                transform: translateY(0px) translateX(0px) scale(1);
            }
            50% {
                transform: translateY(-22px) translateX(16px) scale(1.06);
            }
        }

        .login-shell {
            position: relative;
            z-index: 3;
            width: min(1120px, 96%);
            display: grid;
            grid-template-columns: 1.1fr 0.9fr;
            gap: 24px;
            align-items: stretch;
        }

        .login-left-panel {
            position: relative;
            overflow: hidden;
            border-radius: 34px;
            padding: 38px;
            min-height: 560px;
            background:
                linear-gradient(145deg, rgba(15, 23, 42, 0.82), rgba(30, 41, 59, 0.42)),
                radial-gradient(circle at 20% 18%, rgba(34, 211, 238, 0.24), transparent 34%),
                radial-gradient(circle at 82% 28%, rgba(139, 92, 246, 0.24), transparent 38%);
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow:
                0 35px 90px rgba(0, 0, 0, 0.45),
                inset 0 1px 0 rgba(255, 255, 255, 0.08);
        }

        .login-left-panel::before {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(148, 163, 184, 0.07) 1px, transparent 1px),
                linear-gradient(90deg, rgba(148, 163, 184, 0.07) 1px, transparent 1px);
            background-size: 38px 38px;
            mask-image: linear-gradient(to bottom, black 40%, transparent);
            pointer-events: none;
        }

        .login-left-panel::after {
            content: "";
            position: absolute;
            width: 420px;
            height: 420px;
            right: -160px;
            bottom: -160px;
            background: conic-gradient(from 180deg, #22d3ee, #8b5cf6, #ec4899, #22d3ee);
            opacity: 0.16;
            filter: blur(16px);
            animation: loginSpin 10s linear infinite;
        }

        @keyframes loginSpin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }

        .login-content {
            position: relative;
            z-index: 2;
        }

        .login-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            padding: 9px 14px;
            border-radius: 999px;
            background: rgba(34, 211, 238, 0.10);
            color: #67e8f9;
            border: 1px solid rgba(103, 232, 249, 0.25);
            font-size: 13px;
            font-weight: 900;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            margin-bottom: 22px;
        }

        .login-title {
            font-size: clamp(44px, 6vw, 82px);
            line-height: 0.92;
            font-weight: 950;
            letter-spacing: -0.075em;
            margin: 0;
            background: linear-gradient(90deg, #ffffff, #67e8f9, #a78bfa, #ffffff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .login-subtitle {
            max-width: 670px;
            margin-top: 22px;
            color: #cbd5e1;
            font-size: 18px;
            line-height: 1.7;
        }

        .ai-console {
            margin-top: 34px;
            border-radius: 24px;
            padding: 20px;
            background: rgba(2, 6, 23, 0.58);
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
        }

        .console-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
        }

        .console-dots {
            display: flex;
            gap: 7px;
        }

        .console-dot {
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: #22d3ee;
            box-shadow: 0 0 16px rgba(34, 211, 238, 0.8);
        }

        .console-dot:nth-child(2) {
            background: #a78bfa;
            box-shadow: 0 0 16px rgba(167, 139, 250, 0.8);
        }

        .console-dot:nth-child(3) {
            background: #34d399;
            box-shadow: 0 0 16px rgba(52, 211, 153, 0.8);
        }

        .console-label {
            color: #94a3b8;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .scanner-box {
            position: relative;
            height: 155px;
            border-radius: 20px;
            overflow: hidden;
            background:
                radial-gradient(circle at center, rgba(34, 211, 238, 0.11), transparent 50%),
                linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(2, 6, 23, 0.92));
            border: 1px solid rgba(103, 232, 249, 0.16);
        }

        .scanner-grid {
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(rgba(103, 232, 249, 0.08) 1px, transparent 1px),
                linear-gradient(90deg, rgba(103, 232, 249, 0.08) 1px, transparent 1px);
            background-size: 22px 22px;
        }

        .scanner-line {
            position: absolute;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, transparent, #67e8f9, transparent);
            box-shadow: 0 0 28px rgba(103, 232, 249, 0.95);
            animation: scanLine 2.6s ease-in-out infinite;
        }

        @keyframes scanLine {
            0% { top: 0%; opacity: 0; }
            10% { opacity: 1; }
            50% { top: 96%; opacity: 1; }
            90% { opacity: 1; }
            100% { top: 0%; opacity: 0; }
        }

        .scanner-core {
            position: absolute;
            inset: 35px;
            border-radius: 18px;
            border: 1px solid rgba(103, 232, 249, 0.22);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #e2e8f0;
            font-size: 15px;
            font-weight: 900;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            background: rgba(15, 23, 42, 0.48);
        }

        .login-feature-row {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 22px;
        }

        .login-feature {
            padding: 9px 12px;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid rgba(148, 163, 184, 0.20);
            color: #e2e8f0;
            font-size: 13px;
            font-weight: 800;
        }

        .login-card-frame {
            border-radius: 34px;
            padding: 2px;
            background:
                linear-gradient(135deg, rgba(34, 211, 238, 0.52), rgba(139, 92, 246, 0.45), rgba(236, 72, 153, 0.35));
            box-shadow:
                0 35px 90px rgba(0, 0, 0, 0.48),
                0 0 45px rgba(34, 211, 238, 0.10);
        }

        .login-card {
            border-radius: 32px;
            padding: 32px;
            min-height: 560px;
            background:
                linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(2, 6, 23, 0.94));
            border: 1px solid rgba(255, 255, 255, 0.06);
        }

        .login-card-title {
            font-size: 31px;
            font-weight: 950;
            letter-spacing: -0.05em;
            color: #f8fafc;
            margin-bottom: 8px;
        }

        .login-card-subtitle {
            color: #94a3b8;
            font-size: 14px;
            line-height: 1.55;
            margin-bottom: 24px;
        }

        .security-status {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 22px;
        }

        .security-item {
            padding: 14px;
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .security-item-label {
            color: #94a3b8;
            font-size: 12px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        .security-item-value {
            color: #f8fafc;
            font-size: 15px;
            font-weight: 900;
            margin-top: 4px;
        }

        .login-footer-note {
            margin-top: 22px;
            padding: 14px;
            border-radius: 18px;
            background: rgba(34, 211, 238, 0.08);
            border: 1px solid rgba(103, 232, 249, 0.16);
            color: #a5f3fc;
            font-size: 13px;
            line-height: 1.55;
        }

        .login-card input {
            background: rgba(15, 23, 42, 0.82) !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            color: #f8fafc !important;
        }

        .login-card label {
            color: #cbd5e1 !important;
            font-weight: 800 !important;
        }

        @media (max-width: 1050px) {
            .login-shell {
                grid-template-columns: 1fr;
            }

            .login-left-panel {
                min-height: auto;
            }

            .login-card {
                min-height: auto;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="supportiq-hero">
            <div class="hero-content">
                <div class="eyebrow">⚡ AI Support Operations Console</div>
                <h1 class="hero-title">SupportIQ</h1>
                <div class="hero-subtitle">
                    A futuristic customer-support agent powered by Groq, Qdrant, Ollama embeddings,
                    RAG retrieval, AI routing, ticket escalation, and human handoff summaries.
                </div>
                <div class="hero-badges">
                    <div class="hero-badge">🧠 Groq Reasoning</div>
                    <div class="hero-badge">🔎 Qdrant RAG</div>
                    <div class="hero-badge">🧬 Ollama Embeddings</div>
                    <div class="hero-badge">🎫 Ticket Automation</div>
                    <div class="hero-badge">🧭 AI Routing</div>
                    <div class="hero-badge">📝 Human Handoff</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline():
    st.markdown(
        """
        <div class="section-title"><span>🚀</span> Agent Workflow</div>
        <div class="pipeline">
            <div class="pipeline-step">
                <div class="pipeline-number">STEP 01</div>
                <div class="pipeline-title">Customer Message</div>
                <div class="pipeline-desc">The user asks a support question inside the chat interface.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-number">STEP 02</div>
                <div class="pipeline-title">AI Routing</div>
                <div class="pipeline-desc">Groq classifies intent, sentiment, priority, ticket, and escalation.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-number">STEP 03</div>
                <div class="pipeline-title">RAG Retrieval</div>
                <div class="pipeline-desc">Ollama embeddings search company knowledge inside Qdrant.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-number">STEP 04</div>
                <div class="pipeline-title">Tool Execution</div>
                <div class="pipeline-desc">The agent checks orders, creates tickets, and escalates cases.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-number">STEP 05</div>
                <div class="pipeline-title">Final Answer</div>
                <div class="pipeline-desc">Groq generates a polished support response with grounded context.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_cards():
    tickets_count = len(st.session_state.get("tickets", []))
    messages_count = len(st.session_state.get("messages", []))
    intent = st.session_state.get("last_intent") or "Waiting"
    priority = st.session_state.get("last_priority") or "N/A"

    st.markdown(
        '<div class="section-title"><span>📡</span> Live System Status</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="glass-card status-card">
                <div class="status-icon">💬</div>
                <div class="status-label">Conversation</div>
                <div class="status-value">{messages_count} Messages</div>
                <div class="status-note">Session memory active</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="glass-card status-card">
                <div class="status-icon">🎫</div>
                <div class="status-label">Tickets</div>
                <div class="status-value">{tickets_count} Created</div>
                <div class="status-note">Auto-escalation enabled</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""
            <div class="glass-card status-card">
                <div class="status-icon">🧭</div>
                <div class="status-label">Last Intent</div>
                <div class="status-value">{intent}</div>
                <div class="status-note">Groq routing layer</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            f"""
            <div class="glass-card status-card">
                <div class="status-icon">⚠️</div>
                <div class="status-label">Priority</div>
                <div class="status-value">{priority}</div>
                <div class="status-note">Safety backup active</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_brand():
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">SupportIQ</div>
            <div class="sidebar-brand-sub">AI-native support command center</div>
            <div style="margin-top: 14px;">
                <span class="pill green">● Online</span>
                <span class="pill cyan">RAG</span>
                <span class="pill purple">Agentic</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(icon, title):
    st.markdown(
        f'<div class="section-title"><span>{icon}</span>{title}</div>',
        unsafe_allow_html=True,
    )


inject_custom_css()
inject_login_css()


# --------------------------------------------------
# Authentication
# --------------------------------------------------


def show_login_screen():
    left_panel_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                font-family: 'Inter', sans-serif;
                background: transparent;
                color: #f8fafc;
            }

            .login-hero-box {
                position: relative;
                overflow: hidden;
                padding: 42px;
                border-radius: 32px;
                min-height: 620px;
                background:
                    linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.55)),
                    radial-gradient(circle at 20% 20%, rgba(34, 211, 238, 0.30), transparent 36%),
                    radial-gradient(circle at 85% 35%, rgba(139, 92, 246, 0.32), transparent 42%);
                border: 1px solid rgba(148, 163, 184, 0.24);
                box-shadow: 0 35px 90px rgba(0, 0, 0, 0.50);
            }

            .login-hero-box::before {
                content: "";
                position: absolute;
                inset: 0;
                background-image:
                    linear-gradient(rgba(148, 163, 184, 0.07) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(148, 163, 184, 0.07) 1px, transparent 1px);
                background-size: 38px 38px;
                mask-image: linear-gradient(to bottom, black 55%, transparent);
                pointer-events: none;
            }

            .login-glow {
                position: absolute;
                width: 430px;
                height: 430px;
                right: -155px;
                bottom: -155px;
                background: conic-gradient(from 180deg, #22d3ee, #8b5cf6, #ec4899, #22d3ee);
                opacity: 0.18;
                filter: blur(18px);
                animation: loginSpin 9s linear infinite;
            }

            @keyframes loginSpin {
                from { transform: rotate(0deg); }
                to { transform: rotate(360deg); }
            }

            .orb {
                position: absolute;
                border-radius: 999px;
                filter: blur(12px);
                opacity: 0.55;
                animation: floatOrb 7s ease-in-out infinite;
            }

            .orb.one {
                width: 220px;
                height: 220px;
                left: -40px;
                bottom: 80px;
                background: radial-gradient(circle, rgba(34, 211, 238, 0.32), transparent 65%);
            }

            .orb.two {
                width: 260px;
                height: 260px;
                right: 20px;
                top: 40px;
                background: radial-gradient(circle, rgba(167, 139, 250, 0.28), transparent 65%);
                animation-delay: -2s;
            }

            @keyframes floatOrb {
                0%, 100% {
                    transform: translateY(0px) translateX(0px) scale(1);
                }
                50% {
                    transform: translateY(-24px) translateX(18px) scale(1.06);
                }
            }

            .login-content {
                position: relative;
                z-index: 3;
            }

            .login-eyebrow {
                display: inline-flex;
                padding: 10px 15px;
                border-radius: 999px;
                background: rgba(34, 211, 238, 0.12);
                color: #67e8f9;
                border: 1px solid rgba(103, 232, 249, 0.28);
                font-size: 13px;
                font-weight: 900;
                letter-spacing: 0.10em;
                text-transform: uppercase;
                margin-bottom: 26px;
                box-shadow: 0 0 30px rgba(34, 211, 238, 0.12);
            }

            .login-title {
                font-size: clamp(44px, 6vw, 78px);
                line-height: 0.95;
                font-weight: 950;
                letter-spacing: -0.075em;
                margin: 0;
                background: linear-gradient(90deg, #ffffff, #67e8f9, #a78bfa, #ffffff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .login-subtitle {
                max-width: 680px;
                margin-top: 26px;
                color: #cbd5e1;
                font-size: 18px;
                line-height: 1.75;
            }

            .scanner-box {
                position: relative;
                height: 170px;
                border-radius: 24px;
                margin-top: 36px;
                overflow: hidden;
                background:
                    radial-gradient(circle at center, rgba(34, 211, 238, 0.13), transparent 52%),
                    linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(2, 6, 23, 0.96));
                border: 1px solid rgba(103, 232, 249, 0.20);
                box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
            }

            .scanner-box::before {
                content: "";
                position: absolute;
                inset: 0;
                background-image:
                    linear-gradient(rgba(103, 232, 249, 0.08) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(103, 232, 249, 0.08) 1px, transparent 1px);
                background-size: 22px 22px;
            }

            .scanner-line {
                position: absolute;
                left: 0;
                right: 0;
                height: 3px;
                background: linear-gradient(90deg, transparent, #67e8f9, transparent);
                box-shadow: 0 0 30px rgba(103, 232, 249, 1);
                animation: scanLine 2.6s ease-in-out infinite;
            }

            @keyframes scanLine {
                0% { top: 0%; opacity: 0; }
                10% { opacity: 1; }
                50% { top: 96%; opacity: 1; }
                90% { opacity: 1; }
                100% { top: 0%; opacity: 0; }
            }

            .scanner-core {
                position: absolute;
                inset: 40px;
                border-radius: 18px;
                border: 1px solid rgba(103, 232, 249, 0.24);
                display: flex;
                align-items: center;
                justify-content: center;
                color: #e2e8f0;
                font-size: 15px;
                font-weight: 900;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                background: rgba(15, 23, 42, 0.56);
                backdrop-filter: blur(10px);
            }

            .login-feature-row {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
                margin-top: 26px;
            }

            .login-feature {
                padding: 10px 13px;
                border-radius: 999px;
                background: rgba(15, 23, 42, 0.76);
                border: 1px solid rgba(148, 163, 184, 0.22);
                color: #e2e8f0;
                font-size: 13px;
                font-weight: 800;
                box-shadow: 0 8px 22px rgba(0,0,0,0.20);
            }
        </style>
    </head>
    <body>
        <div class="login-hero-box">
            <div class="login-glow"></div>
            <div class="orb one"></div>
            <div class="orb two"></div>

            <div class="login-content">
                <div class="login-eyebrow">🔐 Neural Access Gateway</div>

                <h1 class="login-title">
                    SupportIQ<br>
                    Command Center
                </h1>

                <div class="login-subtitle">
                    Enter the secure AI support workspace where Groq reasoning, Qdrant retrieval,
                    Ollama embeddings, ticket automation, and human escalation work together in real time.
                </div>

                <div class="scanner-box">
                    <div class="scanner-line"></div>
                    <div class="scanner-core">AI Access Verification</div>
                </div>

                <div class="login-feature-row">
                    <div class="login-feature">🧠 Groq AI Routing</div>
                    <div class="login-feature">🔎 Qdrant RAG</div>
                    <div class="login-feature">🧬 Ollama Embeddings</div>
                    <div class="login-feature">🎫 Ticket Automation</div>
                    <div class="login-feature">⚡ Human Handoff</div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """

    st.markdown(
        """
        <style>
        div[data-testid="stForm"] {
            min-height: 620px;
            padding: 34px !important;
            border-radius: 32px;
            background:
                linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(2, 6, 23, 0.96)) !important;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow:
                0 35px 90px rgba(0, 0, 0, 0.48),
                0 0 45px rgba(34, 211, 238, 0.10);
        }

        div[data-testid="stForm"] input {
            background: rgba(15, 23, 42, 0.82) !important;
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            color: #f8fafc !important;
        }

        div[data-testid="stForm"] label {
            color: #e2e8f0 !important;
            font-weight: 800 !important;
        }

        .login-form-title {
            font-size: 34px;
            font-weight: 950;
            letter-spacing: -0.05em;
            color: #f8fafc;
            margin-bottom: 8px;
        }

        .login-form-subtitle {
            color: #94a3b8;
            font-size: 14px;
            line-height: 1.55;
            margin-bottom: 28px;
        }

        .security-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 28px;
        }

        .security-item {
            padding: 14px;
            border-radius: 18px;
            background: rgba(15, 23, 42, 0.74);
            border: 1px solid rgba(148, 163, 184, 0.18);
        }

        .security-label {
            color: #94a3b8;
            font-size: 12px;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        .security-value {
            color: #f8fafc;
            font-size: 15px;
            font-weight: 900;
            margin-top: 4px;
        }

        .login-note {
            margin-top: 24px;
            padding: 14px;
            border-radius: 18px;
            background: rgba(34, 211, 238, 0.08);
            border: 1px solid rgba(103, 232, 249, 0.16);
            color: #a5f3fc;
            font-size: 13px;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.25, 0.85], gap="large")

    with col_left:
        components.html(left_panel_html, height=650, scrolling=False)

    with col_right:
        with st.form("supportiq_login_form"):
            st.markdown(
                """
                <div class="login-form-title">Welcome Back</div>
                <div class="login-form-subtitle">
                    Authenticate to access the AI-native support operations dashboard.
                </div>
                """,
                unsafe_allow_html=True,
            )

            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input(
                "Password", placeholder="Enter your password", type="password"
            )
            remember_session = st.checkbox(
                "Keep me signed in for this session", value=True
            )

            submitted = st.form_submit_button(
                "Enter SupportIQ Console", use_container_width=True
            )

            st.markdown(
                """
                <div class="security-grid">
                    <div class="security-item">
                        <div class="security-label">System</div>
                        <div class="security-value">Online</div>
                    </div>
                    <div class="security-item">
                        <div class="security-label">Mode</div>
                        <div class="security-value">Secure</div>
                    </div>
                    <div class="security-item">
                        <div class="security-label">Vector DB</div>
                        <div class="security-value">Qdrant</div>
                    </div>
                    <div class="security-item">
                        <div class="security-label">LLM</div>
                        <div class="security-value">Groq</div>
                    </div>
                </div>

                
                """,
                unsafe_allow_html=True,
            )

            if submitted:
                username_ok = hmac.compare_digest(username, AUTH_USERNAME)
                password_ok = hmac.compare_digest(password, AUTH_PASSWORD)

                if username_ok and password_ok:
                    st.session_state.authenticated = True
                    st.session_state.logged_in_user = username
                    st.session_state.remember_session = remember_session
                    st.success("Access granted. Launching SupportIQ Console...")
                    st.rerun()
                else:
                    st.error("Access denied. Invalid username or password.")


def require_authentication():
    if not AUTH_USERNAME or not AUTH_PASSWORD:
        st.error(
            "Authentication credentials are missing. Please set AUTH_USERNAME and AUTH_PASSWORD in your .env file."
        )
        st.stop()

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if "logged_in_user" not in st.session_state:
        st.session_state.logged_in_user = None

    if not st.session_state.authenticated:
        show_login_screen()
        st.stop()


require_authentication()


# --------------------------------------------------
# Clients
# --------------------------------------------------

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is missing from your .env file.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I’m SupportIQ, your AI customer support assistant. How can I help you today?",
        }
    ]

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "last_context" not in st.session_state:
    st.session_state.last_context = ""

if "last_order_tool_result" not in st.session_state:
    st.session_state.last_order_tool_result = None

if "tickets" not in st.session_state:
    st.session_state.tickets = []

if "last_ticket" not in st.session_state:
    st.session_state.last_ticket = None

if "last_intent" not in st.session_state:
    st.session_state.last_intent = None

if "last_sentiment" not in st.session_state:
    st.session_state.last_sentiment = None

if "last_priority" not in st.session_state:
    st.session_state.last_priority = None

if "last_escalation" not in st.session_state:
    st.session_state.last_escalation = False

if "last_should_create_ticket" not in st.session_state:
    st.session_state.last_should_create_ticket = False

if "last_routing_reason" not in st.session_state:
    st.session_state.last_routing_reason = None

if "last_routing_raw" not in st.session_state:
    st.session_state.last_routing_raw = None

if "conversation_summary" not in st.session_state:
    st.session_state.conversation_summary = ""

if "summary_generated_at" not in st.session_state:
    st.session_state.summary_generated_at = None


# --------------------------------------------------
# Ollama embedding helper
# --------------------------------------------------


def get_ollama_embedding(text: str):
    url = f"{OLLAMA_URL}/api/embed"

    payload = {"model": OLLAMA_EMBED_MODEL, "input": text}

    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()

    embeddings = data.get("embeddings")

    if embeddings and len(embeddings) > 0:
        return embeddings[0]

    embedding = data.get("embedding")

    if embedding:
        return embedding

    raise ValueError(f"No embeddings returned from Ollama: {data}")


# --------------------------------------------------
# Knowledge base helpers
# --------------------------------------------------


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100):
    text = text.strip()
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def load_knowledge_base():
    kb_folder = "Knowledge"
    documents = []

    if not os.path.exists(kb_folder):
        os.makedirs(kb_folder)

    for filename in os.listdir(kb_folder):
        if filename.endswith(".txt"):
            path = os.path.join(kb_folder, filename)

            with open(path, "r", encoding="utf-8") as file:
                text = file.read()

            chunks = chunk_text(text)

            for i, chunk in enumerate(chunks):
                documents.append({"source": filename, "chunk_id": i, "text": chunk})

    return documents


def qdrant_collection_exists():
    collections = qdrant_client.get_collections()
    collection_names = [collection.name for collection in collections.collections]

    return QDRANT_COLLECTION in collection_names


def recreate_qdrant_collection(vector_size: int):
    try:
        if qdrant_collection_exists():
            qdrant_client.delete_collection(collection_name=QDRANT_COLLECTION)
    except Exception:
        pass

    qdrant_client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def index_knowledge_base():
    documents = load_knowledge_base()

    if not documents:
        raise ValueError("No .txt files found in the Knowledge folder.")

    first_embedding = get_ollama_embedding(documents[0]["text"])
    vector_size = len(first_embedding)

    recreate_qdrant_collection(vector_size)

    points = []

    for doc in documents:
        embedding = get_ollama_embedding(doc["text"])

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "source": doc["source"],
                "chunk_id": doc["chunk_id"],
                "text": doc["text"],
            },
        )

        points.append(point)

    qdrant_client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    return len(points), vector_size


def search_knowledge_base(query: str, top_k: int = 3):
    if not qdrant_collection_exists():
        return []

    query_embedding = get_ollama_embedding(query)

    results = qdrant_client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
    )

    retrieved = []

    for point in results.points:
        payload = point.payload or {}

        retrieved.append(
            {
                "score": point.score,
                "source": payload.get("source", "unknown"),
                "text": payload.get("text", ""),
            }
        )

    return retrieved


def build_context(retrieved_chunks):
    if not retrieved_chunks:
        return "No relevant knowledge base context found."

    context_parts = []

    for item in retrieved_chunks:
        context_parts.append(f"Source: {item['source']}\nContent:\n{item['text']}")

    return "\n\n---\n\n".join(context_parts)


# --------------------------------------------------
# Order lookup tool
# --------------------------------------------------


def extract_order_id(message: str):
    pattern = r"\bORD-\d{4,}\b"
    match = re.search(pattern, message.upper())

    if match:
        return match.group(0)

    return None


def load_orders():
    orders_path = os.path.join("Sample", "orders.csv")

    if not os.path.exists(orders_path):
        return None

    return pd.read_csv(orders_path)


def lookup_order(order_id: str):
    orders_df = load_orders()

    if orders_df is None:
        return {
            "found": False,
            "message": "Order database file was not found. Please create Sample/orders.csv.",
        }

    if "order_id" not in orders_df.columns:
        return {
            "found": False,
            "message": "orders.csv does not contain an order_id column.",
        }

    orders_df["order_id"] = orders_df["order_id"].astype(str)

    result = orders_df[orders_df["order_id"].str.upper() == order_id.upper()]

    if result.empty:
        return {"found": False, "message": f"No order found with ID {order_id}."}

    order = result.iloc[0].to_dict()

    return {
        "found": True,
        "order_id": order.get("order_id"),
        "customer_name": order.get("customer_name"),
        "email": order.get("email"),
        "status": order.get("status"),
        "delivery_date": order.get("delivery_date"),
        "total_amount": order.get("total_amount"),
    }


def detect_order_request(message: str):
    keywords = [
        "order",
        "shipment",
        "shipping status",
        "delivery",
        "tracking",
        "where is my order",
        "late",
        "delayed",
        "arrive",
        "package",
    ]

    message_lower = message.lower()

    return any(keyword in message_lower for keyword in keywords)


# --------------------------------------------------
# Rule-based backup routing
# --------------------------------------------------


def classify_intent(message: str):
    message_lower = message.lower()

    billing_keywords = [
        "charged twice",
        "double charge",
        "duplicate charge",
        "payment",
        "billing",
        "invoice",
        "refund",
        "money",
        "transaction",
        "paid",
        "card",
    ]

    human_keywords = [
        "human",
        "agent",
        "representative",
        "real person",
        "manager",
        "supervisor",
        "talk to someone",
        "speak to someone",
    ]

    complaint_keywords = [
        "angry",
        "furious",
        "upset",
        "frustrated",
        "bad service",
        "terrible",
        "unacceptable",
        "not helping",
        "complaint",
    ]

    technical_keywords = [
        "password",
        "login",
        "account",
        "reset",
        "sign in",
        "cannot access",
        "not working",
    ]

    if any(keyword in message_lower for keyword in human_keywords):
        return "human_agent_request"

    if any(keyword in message_lower for keyword in billing_keywords):
        return "billing_issue"

    if detect_order_request(message):
        return "order_status"

    if any(keyword in message_lower for keyword in complaint_keywords):
        return "complaint"

    if any(keyword in message_lower for keyword in technical_keywords):
        return "technical_issue"

    return "faq_question"


def detect_sentiment(message: str):
    message_lower = message.lower()

    urgent_keywords = [
        "urgent",
        "immediately",
        "right now",
        "asap",
        "emergency",
        "critical",
    ]

    angry_keywords = [
        "angry",
        "furious",
        "mad",
        "upset",
        "frustrated",
        "annoyed",
        "terrible",
        "unacceptable",
        "worst",
        "not helping",
    ]

    positive_keywords = [
        "thanks",
        "thank you",
        "great",
        "good",
        "helpful",
        "appreciate",
    ]

    if any(keyword in message_lower for keyword in urgent_keywords):
        return "urgent"

    if any(keyword in message_lower for keyword in angry_keywords):
        return "angry"

    if any(keyword in message_lower for keyword in positive_keywords):
        return "positive"

    return "neutral"


def determine_priority(intent: str, sentiment: str, order_tool_result):
    if sentiment in ["angry", "urgent"]:
        return "High"

    if intent in [
        "billing_issue",
        "refund_request",
        "human_agent_request",
        "complaint",
    ]:
        return "High"

    if order_tool_result and order_tool_result.get("found"):
        status = str(order_tool_result.get("status", "")).lower()

        if "delayed" in status or "cancelled" in status:
            return "Medium"

    if intent in ["order_status", "technical_issue"]:
        return "Medium"

    return "Low"


def should_escalate(intent: str, sentiment: str, order_tool_result):
    if sentiment in ["angry", "urgent"]:
        return True

    if intent in [
        "billing_issue",
        "refund_request",
        "human_agent_request",
        "complaint",
    ]:
        return True

    if order_tool_result and order_tool_result.get("found"):
        status = str(order_tool_result.get("status", "")).lower()

        if "delayed" in status or "cancelled" in status:
            return True

    return False


def should_create_ticket(intent: str, sentiment: str, order_tool_result):
    if should_escalate(intent, sentiment, order_tool_result):
        return True

    if intent in ["billing_issue", "refund_request", "technical_issue"]:
        return True

    if order_tool_result and order_tool_result.get("found"):
        status = str(order_tool_result.get("status", "")).lower()

        if "delayed" in status or "cancelled" in status:
            return True

    return False


# --------------------------------------------------
# Groq AI routing classifier
# --------------------------------------------------


def extract_json_from_text(text: str):
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    return None


def normalize_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in ["true", "yes", "1"]

    if isinstance(value, int):
        return value == 1

    return False


def groq_route_message(message: str):
    routing_prompt = f"""
You are an AI routing classifier for a customer support agent.

Classify the customer message into JSON only.

Allowed intent values:
- faq_question
- order_status
- refund_request
- billing_issue
- technical_issue
- complaint
- human_agent_request
- unknown

Allowed sentiment values:
- positive
- neutral
- frustrated
- angry
- urgent

Allowed priority values:
- Low
- Medium
- High

Customer message:
{message}

Return JSON only in this exact format:
{{
  "intent": "one_allowed_intent",
  "sentiment": "one_allowed_sentiment",
  "priority": "Low_or_Medium_or_High",
  "should_create_ticket": true,
  "should_escalate": false,
  "reason": "short explanation"
}}

Routing rules:
- Billing issues, duplicate charges, payment failures, and refund problems usually require a ticket.
- Angry, urgent, or frustrated customers should usually be escalated.
- Requests for a human agent should be escalated.
- Delayed, cancelled, or missing orders may require a ticket.
- Simple FAQ questions usually do not require a ticket.
- Normal shipped/delivered order status questions do not require escalation.
"""

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict JSON classifier. Return valid JSON only. Do not use markdown.",
                },
                {"role": "user", "content": routing_prompt},
            ],
            temperature=0,
            max_tokens=350,
        )

        raw_output = response.choices[0].message.content
        parsed = extract_json_from_text(raw_output)

        if not parsed:
            raise ValueError(f"Could not parse routing JSON: {raw_output}")

        intent = parsed.get("intent", "unknown")
        sentiment = parsed.get("sentiment", "neutral")
        priority = parsed.get("priority", "Medium")

        allowed_intents = [
            "faq_question",
            "order_status",
            "refund_request",
            "billing_issue",
            "technical_issue",
            "complaint",
            "human_agent_request",
            "unknown",
        ]

        allowed_sentiments = ["positive", "neutral", "frustrated", "angry", "urgent"]

        allowed_priorities = ["Low", "Medium", "High"]

        if intent not in allowed_intents:
            intent = "unknown"

        if sentiment not in allowed_sentiments:
            sentiment = "neutral"

        if priority not in allowed_priorities:
            priority = "Medium"

        return {
            "intent": intent,
            "sentiment": sentiment,
            "priority": priority,
            "should_create_ticket": normalize_bool(
                parsed.get("should_create_ticket", False)
            ),
            "should_escalate": normalize_bool(parsed.get("should_escalate", False)),
            "reason": parsed.get("reason", "Groq classified the message."),
            "raw_output": raw_output,
        }

    except Exception as e:
        fallback_intent = classify_intent(message)
        fallback_sentiment = detect_sentiment(message)
        fallback_priority = determine_priority(
            fallback_intent, fallback_sentiment, None
        )
        fallback_ticket = should_create_ticket(
            fallback_intent, fallback_sentiment, None
        )
        fallback_escalation = should_escalate(fallback_intent, fallback_sentiment, None)

        return {
            "intent": fallback_intent,
            "sentiment": fallback_sentiment,
            "priority": fallback_priority,
            "should_create_ticket": fallback_ticket,
            "should_escalate": fallback_escalation,
            "reason": f"Fallback rule-based routing used because Groq routing failed: {str(e)}",
            "raw_output": None,
        }


# --------------------------------------------------
# Ticket logic
# --------------------------------------------------


def create_support_ticket(
    customer_message: str,
    intent: str,
    sentiment: str,
    priority: str,
    escalated: bool,
    order_tool_result,
):
    ticket_number = len(st.session_state.tickets) + 1
    ticket_id = f"TCK-{ticket_number:04d}"

    order_id = None

    if order_tool_result and order_tool_result.get("found"):
        order_id = order_tool_result.get("order_id")

    ticket = {
        "ticket_id": ticket_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "intent": intent,
        "sentiment": sentiment,
        "priority": priority,
        "status": "Open",
        "escalated": "Yes" if escalated else "No",
        "order_id": order_id,
        "customer_message": customer_message,
    }

    st.session_state.tickets.append(ticket)
    st.session_state.last_ticket = ticket

    return ticket


def tickets_to_dataframe():
    if not st.session_state.tickets:
        return pd.DataFrame(
            columns=[
                "ticket_id",
                "created_at",
                "intent",
                "sentiment",
                "priority",
                "status",
                "escalated",
                "order_id",
                "customer_message",
            ]
        )

    return pd.DataFrame(st.session_state.tickets)


def save_tickets_to_csv():
    os.makedirs("tickets", exist_ok=True)

    df = tickets_to_dataframe()
    output_path = os.path.join("tickets", "tickets.csv")
    df.to_csv(output_path, index=False)

    return output_path


# --------------------------------------------------
# Human agent conversation summary
# --------------------------------------------------


def build_conversation_transcript(chat_history, max_messages: int = 20):
    recent_messages = chat_history[-max_messages:]
    transcript_lines = []

    for message in recent_messages:
        role = message.get("role", "")

        if role == "user":
            speaker = "Customer"
        elif role == "assistant":
            speaker = "SupportIQ"
        else:
            speaker = role.title()

        content = message.get("content", "")
        transcript_lines.append(f"{speaker}: {content}")

    return "\n\n".join(transcript_lines)


def get_latest_ticket():
    if st.session_state.tickets:
        return st.session_state.tickets[-1]

    return None


def generate_human_agent_summary():
    transcript = build_conversation_transcript(st.session_state.messages)
    latest_ticket = get_latest_ticket()

    routing_info = {
        "intent": st.session_state.last_intent,
        "sentiment": st.session_state.last_sentiment,
        "priority": st.session_state.last_priority,
        "should_create_ticket": st.session_state.last_should_create_ticket,
        "escalated": st.session_state.last_escalation,
        "routing_reason": st.session_state.last_routing_reason,
    }

    summary_prompt = f"""
You are creating a handoff summary for a human customer support agent.

Use only the provided information.
Do not invent missing details.
Be concise, structured, and practical.

Conversation transcript:
{transcript}

Latest routing information:
{json.dumps(routing_info, indent=2, default=str)}

Latest order lookup result:
{json.dumps(st.session_state.last_order_tool_result, indent=2, default=str)}

Latest ticket:
{json.dumps(latest_ticket, indent=2, default=str)}

Create a human support handoff summary with these sections:

1. Customer Issue
2. Customer Sentiment
3. Ticket / Escalation Status
4. Order Details, if available
5. Actions Already Taken
6. Recommended Next Action for Human Agent
7. Important Notes

Keep it short and useful.
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You generate concise customer support handoff summaries for human agents.",
            },
            {"role": "user", "content": summary_prompt},
        ],
        temperature=0.2,
        max_tokens=700,
    )

    summary = response.choices[0].message.content.strip()

    st.session_state.conversation_summary = summary
    st.session_state.summary_generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return summary


# --------------------------------------------------
# Groq final support response
# --------------------------------------------------

SYSTEM_PROMPT = """
You are SupportIQ, a professional AI customer support assistant.

Rules:
- Be polite, calm, and helpful.
- Use the provided knowledge base context when answering company policy questions.
- Use the order lookup tool result when answering order-related questions.
- Use the ticket creation result when a ticket has been created.
- Do not invent company policies.
- Do not invent order information.
- Do not invent ticket IDs.
- If the customer asks about an order but no order ID is provided, ask for the order ID.
- If the knowledge base does not contain enough information, say you need more information.
- If the customer is angry or frustrated, apologize and reassure them.
- If escalation is true, clearly tell the customer their issue has been escalated to a human support agent.
- Keep responses short, professional, and customer-support focused.
- Use 2 to 5 sentences maximum unless the user asks for details.
- Do not repeat the ticket ID more than once.
- Do not say "I'll be in touch" because you are an AI assistant. Say "A human support agent will review this."
"""


def get_groq_response(user_message: str, chat_history):
    retrieved_chunks = search_knowledge_base(user_message, top_k=3)

    if not retrieved_chunks:
        context = """
        The knowledge base has not been indexed yet, or no relevant context was found.
        If the customer asks about company policy, politely say that more information may be needed.
        """
    else:
        context = build_context(retrieved_chunks)

    st.session_state.last_sources = retrieved_chunks
    st.session_state.last_context = context

    routing_result = groq_route_message(user_message)

    intent = routing_result.get("intent", "unknown")
    sentiment = routing_result.get("sentiment", "neutral")
    ai_priority = routing_result.get("priority", "Medium")
    ai_should_create_ticket = routing_result.get("should_create_ticket", False)
    ai_should_escalate = routing_result.get("should_escalate", False)
    routing_reason = routing_result.get("reason", "")

    st.session_state.last_intent = intent
    st.session_state.last_sentiment = sentiment
    st.session_state.last_routing_reason = routing_reason
    st.session_state.last_routing_raw = routing_result.get("raw_output")

    order_tool_result = None

    if intent == "order_status" or detect_order_request(user_message):
        order_id = extract_order_id(user_message)

        if order_id:
            order_tool_result = lookup_order(order_id)
        else:
            order_tool_result = {
                "found": False,
                "message": "The customer appears to be asking about an order, but no order ID was provided.",
            }

    st.session_state.last_order_tool_result = order_tool_result

    rule_priority = determine_priority(intent, sentiment, order_tool_result)
    rule_should_escalate = should_escalate(intent, sentiment, order_tool_result)
    rule_should_create_ticket = should_create_ticket(
        intent, sentiment, order_tool_result
    )

    priority_rank = {"Low": 1, "Medium": 2, "High": 3}

    if priority_rank.get(rule_priority, 2) > priority_rank.get(ai_priority, 2):
        priority = rule_priority
    else:
        priority = ai_priority

    escalated = ai_should_escalate or rule_should_escalate
    create_ticket_decision = ai_should_create_ticket or rule_should_create_ticket

    st.session_state.last_priority = priority
    st.session_state.last_escalation = escalated
    st.session_state.last_should_create_ticket = create_ticket_decision

    ticket_result = None

    if create_ticket_decision:
        ticket_result = create_support_ticket(
            customer_message=user_message,
            intent=intent,
            sentiment=sentiment,
            priority=priority,
            escalated=escalated,
            order_tool_result=order_tool_result,
        )
    else:
        st.session_state.last_ticket = None

    order_tool_result_text = json.dumps(order_tool_result, indent=2, default=str)
    ticket_result_text = json.dumps(ticket_result, indent=2, default=str)
    routing_result_text = json.dumps(routing_result, indent=2, default=str)

    messages_for_groq = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": f"Knowledge base context:\n\n{context}"},
        {
            "role": "system",
            "content": f"""
Groq routing classifier result:

{routing_result_text}

Final routing decision after safety backup:
Intent: {intent}
Sentiment: {sentiment}
Priority: {priority}
Create ticket: {create_ticket_decision}
Escalated: {escalated}
Reason: {routing_reason}
""",
        },
        {
            "role": "system",
            "content": f"""
Order lookup tool result:

{order_tool_result_text}

Instructions:
- If order_tool_result contains an order, use it to answer the customer.
- If the customer is asking about an order but no order ID was provided, politely ask for the order ID.
- If order_tool_result is null, do not mention order lookup.
- Do not invent order status, delivery date, customer name, or payment amount.
""",
        },
        {
            "role": "system",
            "content": f"""
Ticket creation result:

{ticket_result_text}

Instructions:
- If ticket_result contains a ticket, mention the exact ticket_id once.
- Mention priority only if useful.
- If escalated is true, tell the user it has been escalated to a human support agent.
- If ticket_result is null, do not claim that a ticket was created.
""",
        },
    ]

    recent_history = chat_history[-10:]

    for message in recent_history:
        messages_for_groq.append(
            {"role": message["role"], "content": message["content"]}
        )

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL, messages=messages_for_groq, temperature=0.3, max_tokens=700
    )

    return response.choices[0].message.content


# --------------------------------------------------
# Premium app header
# --------------------------------------------------

render_hero()
render_pipeline()
render_status_cards()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:
    render_sidebar_brand()

    st.success(f"Logged in as: {st.session_state.logged_in_user}")

    if st.button("Logout"):
        st.session_state.authenticated = False
        st.session_state.logged_in_user = None
        st.rerun()

    st.divider()

    section_header("⚙️", "Control Panel")

    st.write("**LLM Provider:** Groq")
    st.write("**Groq Model:**", GROQ_MODEL)
    st.write("**Vector DB:** Qdrant")
    st.write("**Collection:**", QDRANT_COLLECTION)
    st.write("**Embedding Provider:** Ollama")
    st.write("**Embedding Model:**", OLLAMA_EMBED_MODEL)

    st.divider()

    section_header("📚", "Knowledge Base")

    if st.button("Index Knowledge Base"):
        with st.spinner("Embedding documents and storing them in Qdrant..."):
            try:
                total_points, vector_size = index_knowledge_base()
                st.success(f"Indexed {total_points} chunks into Qdrant.")
                st.info(f"Embedding vector size: {vector_size}")
            except Exception as e:
                st.error("Indexing failed.")
                st.code(str(e))

    try:
        if qdrant_collection_exists():
            st.success("Qdrant collection exists")
        else:
            st.warning("Qdrant collection not indexed yet")
    except Exception as e:
        st.error("Could not check Qdrant collection")
        st.code(str(e))

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hello! I’m SupportIQ, your AI customer support assistant. How can I help you today?",
            }
        ]
        st.session_state.last_sources = []
        st.session_state.last_context = ""
        st.session_state.last_order_tool_result = None
        st.session_state.last_ticket = None
        st.session_state.last_intent = None
        st.session_state.last_sentiment = None
        st.session_state.last_priority = None
        st.session_state.last_escalation = False
        st.session_state.last_should_create_ticket = False
        st.session_state.last_routing_reason = None
        st.session_state.last_routing_raw = None
        st.session_state.conversation_summary = ""
        st.session_state.summary_generated_at = None
        st.rerun()

    if st.button("Clear Tickets"):
        st.session_state.tickets = []
        st.session_state.last_ticket = None
        st.rerun()

    st.divider()

    section_header("🧠", "Features")

    st.markdown(
        """
        <span class="pill green">Streamlit UI</span>
        <span class="pill green">Groq Chat</span>
        <span class="pill green">Ollama Embeddings</span>
        <span class="pill green">Qdrant RAG</span>
        <span class="pill green">Order Lookup</span>
        <span class="pill green">AI Routing</span>
        <span class="pill green">Tickets</span>
        <span class="pill green">Escalation</span>
        <span class="pill green">Human Summary</span>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    section_header("🧭", "Last Routing")

    if st.session_state.last_intent:
        st.write("**Intent:**", st.session_state.last_intent)
        st.write("**Sentiment:**", st.session_state.last_sentiment)
        st.write("**Priority:**", st.session_state.last_priority)
        st.write("**Create Ticket:**", st.session_state.last_should_create_ticket)
        st.write("**Escalated:**", st.session_state.last_escalation)

        if st.session_state.last_routing_reason:
            st.caption(st.session_state.last_routing_reason)
    else:
        st.caption("No routing decision yet.")

    st.divider()

    section_header("🔍", "Last Sources")

    if st.session_state.last_sources:
        for source in st.session_state.last_sources:
            st.write(f"**{source['source']}**")
            st.caption(f"Score: {source['score']:.4f}")
    else:
        st.caption("No sources retrieved yet.")

    st.divider()

    section_header("📦", "Last Order")

    if st.session_state.last_order_tool_result:
        st.json(st.session_state.last_order_tool_result)
    else:
        st.caption("No order lookup used yet.")

    st.divider()

    section_header("🎫", "Latest Ticket")

    if st.session_state.last_ticket:
        st.json(st.session_state.last_ticket)
    else:
        st.caption("No ticket created yet.")


# --------------------------------------------------
# Main UI
# --------------------------------------------------

(
    tab_chat,
    tab_context,
    tab_routing,
    tab_orders,
    tab_tickets,
    tab_summary,
    tab_analytics,
) = st.tabs(
    [
        "💬 Chat",
        "🔎 RAG Debug",
        "🧭 Routing Debug",
        "📦 Orders",
        "🎫 Tickets",
        "📝 Human Summary",
        "📊 Analytics",
    ]
)


with tab_chat:
    section_header("💬", "AI Support Chat")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    user_input = st.chat_input("Ask a customer support question...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner(
                "Searching knowledge base, routing request, checking tools, and generating answer..."
            ):
                try:
                    assistant_response = get_groq_response(
                        user_message=user_input, chat_history=st.session_state.messages
                    )
                except Exception as e:
                    assistant_response = (
                        f"Sorry, I could not generate a response.\n\nError: {str(e)}"
                    )

                st.write(assistant_response)

        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_response}
        )

        st.rerun()


with tab_context:
    section_header("🔎", "Retrieved Knowledge Base Context")

    if st.session_state.last_context:
        st.text_area(
            "Context sent to Groq", value=st.session_state.last_context, height=430
        )
    else:
        st.info("Ask a question first to see retrieved context.")


with tab_routing:
    section_header("🧭", "AI Routing Debug")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Intent", st.session_state.last_intent or "N/A")

    with col2:
        st.metric("Sentiment", st.session_state.last_sentiment or "N/A")

    with col3:
        st.metric("Priority", st.session_state.last_priority or "N/A")

    st.write("**Create Ticket:**", st.session_state.last_should_create_ticket)
    st.write("**Escalated:**", st.session_state.last_escalation)

    if st.session_state.last_routing_reason:
        st.write("**Reason:**")
        st.info(st.session_state.last_routing_reason)

    if st.session_state.last_routing_raw:
        st.write("**Raw Groq Classifier Output:**")
        st.code(st.session_state.last_routing_raw, language="json")


with tab_orders:
    section_header("📦", "Sample Orders Database")

    orders_df = load_orders()

    if orders_df is not None:
        st.dataframe(orders_df, use_container_width=True)
    else:
        st.warning("Sample/orders.csv not found.")
        st.write("Create this file:")
        st.code("Sample/orders.csv")


with tab_tickets:
    section_header("🎫", "Support Tickets")

    tickets_df = tickets_to_dataframe()

    if tickets_df.empty:
        st.info("No support tickets created yet.")
    else:
        st.dataframe(tickets_df, use_container_width=True)

        csv_data = tickets_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Tickets CSV",
            data=csv_data,
            file_name="supportiq_tickets.csv",
            mime="text/csv",
        )

        if st.button("Save Tickets to tickets/tickets.csv"):
            output_path = save_tickets_to_csv()
            st.success(f"Tickets saved to {output_path}")


with tab_summary:
    section_header("📝", "Human Agent Handoff Summary")

    st.write(
        "Generate a concise summary that a human support agent can quickly read before taking over the case."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Generate Human Summary"):
            with st.spinner("Generating handoff summary..."):
                try:
                    generate_human_agent_summary()
                    st.success("Human handoff summary generated.")
                except Exception as e:
                    st.error("Could not generate summary.")
                    st.code(str(e))

    with col2:
        if st.button("Clear Summary"):
            st.session_state.conversation_summary = ""
            st.session_state.summary_generated_at = None
            st.rerun()

    if st.session_state.summary_generated_at:
        st.caption(f"Generated at: {st.session_state.summary_generated_at}")

    if st.session_state.conversation_summary:
        st.markdown(st.session_state.conversation_summary)

        st.download_button(
            label="Download Summary as TXT",
            data=st.session_state.conversation_summary,
            file_name="human_agent_summary.txt",
            mime="text/plain",
        )
    else:
        st.info(
            "No summary generated yet. Click the button above after a customer conversation."
        )


with tab_analytics:
    section_header("📊", "SupportIQ Analytics")

    total_messages = len(st.session_state.messages)
    total_tickets = len(st.session_state.tickets)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Messages", total_messages)

    with col2:
        st.metric("Tickets", total_tickets)

    with col3:
        escalated_count = sum(
            1 for ticket in st.session_state.tickets if ticket.get("escalated") == "Yes"
        )
        st.metric("Escalated", escalated_count)

    with col4:
        high_priority_count = sum(
            1 for ticket in st.session_state.tickets if ticket.get("priority") == "High"
        )
        st.metric("High Priority", high_priority_count)

    if st.session_state.tickets:
        tickets_df = tickets_to_dataframe()

        st.divider()
        section_header("⚠️", "Tickets by Priority")
        priority_counts = tickets_df["priority"].value_counts()
        st.bar_chart(priority_counts)

        section_header("🧭", "Tickets by Intent")
        intent_counts = tickets_df["intent"].value_counts()
        st.bar_chart(intent_counts)
    else:
        st.info("Analytics will appear after tickets are created.")
